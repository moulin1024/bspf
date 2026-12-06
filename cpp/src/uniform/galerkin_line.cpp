// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/galerkin_line.hpp"

#include <fftw3.h>

#include <cmath>
#include <complex>
#include <algorithm>
#include <limits>
#include <mutex>
#include <random>

#include <Eigen/SVD>
#include <Eigen/Sparse>
#include <stdexcept>
#include <vector>

#include "bspf/core/bspline.hpp"
#include "bspf/core/quadrature.hpp"
#include "line_data.hpp"
#include "../core/parallel.hpp"

namespace bspf::uniform {

using core::basis_matrix;
using core::endpoint_scaled_knots;
using core::open_knots;
using core::primitive_coefficients;
using core::spline_primitive;

namespace {

using cd = std::complex<double>;
using Index = Eigen::Index;
using ComplexVector = Eigen::VectorXcd;

// Setup evaluates trigonometric rows by transforming one folded spectrum at a time.
class ForwardFFT {
public:
    explicit ForwardFFT(Index n) : input(n), output(n) {
        std::lock_guard<std::mutex> lock(detail::planner_mutex());
        plan_ = fftw_plan_dft_1d(static_cast<int>(n), reinterpret_cast<fftw_complex*>(input.data()),
                                 reinterpret_cast<fftw_complex*>(output.data()), FFTW_FORWARD,
                                 FFTW_ESTIMATE | FFTW_UNALIGNED);
        if (!plan_) throw std::runtime_error("FFTW planning failed");
    }
    ~ForwardFFT() {
        std::lock_guard<std::mutex> lock(detail::planner_mutex());
        fftw_destroy_plan(plan_);
    }
    ForwardFFT(const ForwardFFT&) = delete;
    ForwardFFT& operator=(const ForwardFFT&) = delete;

    void execute() const { fftw_execute(plan_); }
    ComplexVector input, output;

private:
    fftw_plan plan_;
};

#ifdef BSPF_HAVE_CBLAS
extern "C" void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a,
                            int lda, const double* b, int ldb, double beta, double* c, int ldc);
#endif

// C = A B + beta C for contiguous column-major operands (C sized by the caller
// when beta != 0). Uses an optimized BLAS when available.
void gemm(const Matrix& A, const Matrix& B, Matrix& C, double beta) {
#ifdef BSPF_HAVE_CBLAS
    if (beta == 0.0) C.resize(A.rows(), B.cols());
    if (A.rows() && B.cols() && A.cols())
        cblas_dgemm(102, 111, 111, static_cast<int>(A.rows()), static_cast<int>(B.cols()), static_cast<int>(A.cols()), 1.0,
                    A.data(), static_cast<int>(A.rows()), B.data(), static_cast<int>(B.rows()), beta, C.data(),
                    static_cast<int>(C.rows()));
    else if (beta == 0.0) C.setZero();
#else
    if (beta == 0.0) C.noalias() = A * B;
    else C.noalias() += A * B;
#endif
}

using RowBlock = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ComplexRowBlock = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void row_gemm(const RowBlock& A, const RowBlock& B, double* c_data, Index ldc, double beta) {
#ifdef BSPF_HAVE_CBLAS
    if (A.rows() && B.cols() && A.cols())
        cblas_dgemm(101, 111, 111, static_cast<int>(A.rows()), static_cast<int>(B.cols()), static_cast<int>(A.cols()), 1.0,
                    A.data(), static_cast<int>(A.cols()), B.data(), static_cast<int>(B.cols()), beta, c_data,
                    static_cast<int>(ldc));
    else if (beta == 0.0) {
        for (Index i = 0; i < A.rows(); ++i) std::fill_n(c_data + i * ldc, B.cols(), 0.0);
    }
#else
    Eigen::Map<RowBlock, 0, Eigen::OuterStride<>> C(c_data, A.rows(), B.cols(), Eigen::OuterStride<>(ldc));
    if (beta == 0.0) C.noalias() = A * B;
    else C.noalias() += A * B;
#endif
}

cd i_power(double w, int k) {
    cd value(1.0, 0.0);
    for (int i = 0; i < k; ++i) value *= cd(0.0, w);
    return value;
}

// Gauss-Legendre nodes and weights on [-1, 1] from bspf::core.
void gauss_legendre(int q, Vector& nodes, Vector& weights) {
    const core::Quadrature rule = core::gauss_legendre_symmetric(q);
    nodes = rule.nodes;
    weights = rule.weights;
}

}  // namespace

struct GalerkinLine::Data {
    Line line;
    std::shared_ptr<const detail::LineData> line_data;
    Index n = 0, nb = 0, q = 0, p = 0;
    double dx = 0.0;
    detail::FFT real_fft;
    // Quadrature of the setup products: Q Gauss points per sample cell at fixed
    // offsets s_q (so the trigonometric part is a circulant map, applied by FFT),
    // and cells that contain a knot split at the knots (direct "extra" points).
    Index quadrature = 0;
    std::vector<ComplexVector> shift[2];  // per offset: (i w)^k exp(i w s dx) / N, half spectrum
    std::vector<Vector> cell_weights;     // per offset: Gauss weights; 0 on split cells and at j = N-1
    std::vector<Eigen::SparseMatrix<double>> spline_at[2];     // per offset: B^(k)(x_j + s dx) (N, n_basis), row N-1 zero
    Matrix extra_trig[2];                 // (T r)^(k) at the extra points (n_extra, N)
    Matrix extra_spline[2];               // B^(k) at the extra points (n_extra, n_basis)
    Vector extra_weights;
    Vector points, weights;
    std::vector<std::vector<Index>> sample_rows;
    Eigen::Matrix2d wall_schur_inverse;
    Matrix U;                  // low-rank interior mass: M_II = dx (I + U diag(s) U^T)
    Vector mass_s;             // s (r,): eigenvalues of M_II / dx - I
    Vector shrink;             // s / (1 + s)
    Matrix M_IB;               // (N - 2, 2)
    Matrix extension_walls;    // M_II^{-1} M_IB (N - 2, 2): E u = u_I + this * u_B
    Vector periodic_multiplier;  // -w^2 / N on the half spectrum
    Eigen::VectorXf periodic_multiplier_f;
    Matrix basis_second;       // B'' at the grid (N, n_basis)
    detail::Banded basis_second_banded;
    Matrix P, Qt;              // W - (D_strong)_I ~ P Qt, (N - 2, s) and (s, N)
    RowBlock P_row, Qt_row;    // row-major copies for zero-alloc block kernel
    double amplification = 0;  // max |F|: rough samples' rounding is amplified by this

    struct Workspace {
        RowBlock x, y, diff, g, projected, c, z;
        ComplexRowBlock spectrum;
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> x_f;
        Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> spectrum_f;
    };

    explicit Data(const Line& l, std::shared_ptr<const detail::LineData> ld)
        : line(l), line_data(std::move(ld)), real_fft(l.size()) {}

    // c = F u: the constrained fit with estimated jets, kept as separate factors.
    Matrix fit(const Matrix& u) const {
        Matrix c = line.fit_samples() * u;
        if (q) {
            Matrix g(2 * q, u.cols());
            g.topRows(q) = line.boundary_blocks().left * u.topRows(p);
            g.bottomRows(q) = line.boundary_blocks().right * u.bottomRows(p);
            c.noalias() += line.fit_jets() * g;
        }
        return c;
    }

    // F^T c.
    Matrix fit_transpose(const Matrix& c) const {
        Matrix u = line.fit_samples().transpose() * c;
        if (q) {
            const Matrix g = line.fit_jets().transpose() * c;
            u.topRows(p).noalias() += line.boundary_blocks().left.transpose() * g.topRows(q);
            u.bottomRows(p).noalias() += line.boundary_blocks().right.transpose() * g.bottomRows(q);
        }
        return u;
    }

    Matrix evaluate(const Matrix& u, int k) const {
        const Matrix c = fit(u);
        const Matrix r = u - line.basis() * c;
        const ComplexMatrix R = real_fft.forward(r);
        Matrix result(points.size(), u.cols());
        for (Index qi = 0; qi < quadrature; ++qi) {
            Matrix v = real_fft.backward(shift[k][qi].asDiagonal() * R);
            v.noalias() += spline_at[k][qi] * c;
            for (Index j = 0; j < n; ++j)
                if (sample_rows[qi][j] >= 0) result.row(sample_rows[qi][j]) = v.row(j);
        }
        if (extra_weights.size()) {
            result.bottomRows(extra_weights.size()).noalias() = extra_trig[k] * r;
            result.bottomRows(extra_weights.size()).noalias() += extra_spline[k] * c;
        }
        return result;
    }

    Matrix project(const Matrix& values, int k) const {
        const Index m = values.cols();
        ComplexMatrix adjoint = ComplexMatrix::Zero(n / 2 + 1, m);
        Matrix spline = Matrix::Zero(nb, m);
        for (Index qi = 0; qi < quadrature; ++qi) {
            Matrix v = Matrix::Zero(n, m);
            for (Index j = 0; j < n; ++j)
                if (sample_rows[qi][j] >= 0)
                    v.row(j) = cell_weights[qi](j) * values.row(sample_rows[qi][j]);
            spline.noalias() += spline_at[k][qi].transpose() * v;
            adjoint += shift[k][qi].conjugate().asDiagonal() * real_fft.forward(v);
        }
        Matrix t = real_fft.backward(std::move(adjoint));
        if (extra_weights.size()) {
            const Matrix v = extra_weights.asDiagonal() * values.bottomRows(extra_weights.size());
            t.noalias() += extra_trig[k].transpose() * v;
            spline.noalias() += extra_spline[k].transpose() * v;
        }
        spline.noalias() -= line.basis().transpose() * t;
        return t + fit_transpose(spline);
    }

    // The Galerkin product (M for k = 0, K for k = 1) of columns u, by quadrature
    // of the trial field itself: with c = F u and r = u - B c,
    //     Phi u   = B_P^(k) c + T_k r              (values of u_h^(k) at the points)
    //     Phi^T y = T_k^T y + F^T (B_P^(k)T y - B^T T_k^T y)
    // and K u = Phi^T W Phi u. Every intermediate is O(1) (u_h is bounded), so the
    // fit's large endpoint-jet factors amplify rounding once (eps |F|), not twice.
    // The rule is exact to rounding: 16 Gauss points per cell, split at knots.
    Matrix product(const Matrix& u, int k) const {
        const Index m = u.cols();
        const Matrix c = fit(u);
        Matrix r = u;
        r.noalias() -= line.basis() * c;
        const ComplexMatrix R = real_fft.forward(r);
        ComplexMatrix adjoint = ComplexMatrix::Zero(R.rows(), m);
        Matrix spline = Matrix::Zero(nb, m);
        for (Index q0 = 0; q0 < quadrature; ++q0) {
            Matrix v = real_fft.backward(shift[k][q0].asDiagonal() * R);  // T_k r at x_j + s dx
            v.noalias() += spline_at[k][q0] * c;
            v = cell_weights[q0].asDiagonal() * v;
            spline.noalias() += spline_at[k][q0].transpose() * v;
            adjoint += shift[k][q0].conjugate().asDiagonal() * real_fft.forward(v);
        }
        Matrix t = real_fft.backward(std::move(adjoint));
        if (extra_weights.size()) {
            Matrix v = extra_trig[k] * r;
            v.noalias() += extra_spline[k] * c;
            v = extra_weights.asDiagonal() * v;
            t.noalias() += extra_trig[k].transpose() * v;
            spline.noalias() += extra_spline[k].transpose() * v;
        }
        spline.noalias() -= line.basis().transpose() * t;
        return t + fit_transpose(spline);
    }

    // M_II^{-1} x = (x - U diag(s / (1 + s)) U^T x) / dx.
    Matrix mass_solve(const Matrix& x) const {
        Matrix y = x;
        if (U.cols()) y.noalias() -= U * (shrink.asDiagonal() * (U.transpose() * x));
        return y / dx;
    }

    Matrix full_mass_solve(const Matrix& rhs) const {
        Matrix result(n, rhs.cols());
        const Matrix z = mass_solve(rhs.middleRows(1, n - 2));
        Matrix boundary(2, rhs.cols());
        boundary.row(0) = rhs.row(0);
        boundary.row(1) = rhs.row(n - 1);
        boundary.noalias() -= M_IB.transpose() * z;
        const Matrix walls = wall_schur_inverse * boundary;
        result.row(0) = walls.row(0);
        result.row(n - 1) = walls.row(1);
        result.middleRows(1, n - 2) = z - extension_walls * walls;
        return result;
    }

    Matrix interior_mass(const Matrix& x) const {  // M_II x for interior vectors x
        Matrix full = Matrix::Zero(n, x.cols());
        full.middleRows(1, n - 2) = x;
        return product(full, 0).middleRows(1, n - 2);
    }

    // Exact interior operator W u = -M_II^{-1} (K u)_I and its transpose
    // W^T y = -K [0; M_II^{-1} y; 0] (M and K are symmetric).
    Matrix exact_second_derivative(const Matrix& u) const { return -mass_solve(product(u, 1).middleRows(1, n - 2)); }

    Matrix exact_transpose(const Matrix& y) const {
        Matrix full = Matrix::Zero(n, y.cols());
        full.middleRows(1, n - 2) = mass_solve(y);
        return -product(full, 1);
    }

    // The periodic spectral second derivative irfft(-w^2 rfft(u)) (N, m): symmetric circulant.
    Matrix periodic(const Matrix& u) const {
        ComplexMatrix R = real_fft.forward(u);
        R = periodic_multiplier.asDiagonal() * R;
        return real_fft.backward(std::move(R));
    }

    // The strong (collocation) BSPF second derivative D u = B'' c + D_per r, with
    // c = F u and r = u - B c, and its exact transpose
    // D^T y = F^T B''^T y + (I - F^T B^T) D_per y (D_per is symmetric).
    void strong_into(const Matrix& u, Matrix& y) const {
        Matrix cc;
        gemm(line.fit_samples(), u, cc, 0.0);
        if (q) {
            Matrix g(2 * q, u.cols());
            g.topRows(q) = line.boundary_blocks().left * u.topRows(p);
            g.bottomRows(q) = line.boundary_blocks().right * u.bottomRows(p);
            gemm(line.fit_jets(), g, cc, 1.0);
        }
        Matrix r = u;
        Matrix bc;
        gemm(line.basis(), cc, bc, 0.0);
        r -= bc;
        y = periodic(r);
        gemm(basis_second, cc, y, 1.0);
    }

    Matrix strong_transpose(const Matrix& y) const {
        const Matrix t = periodic(y);
        Matrix a = basis_second.transpose() * y;
        a.noalias() -= line.basis().transpose() * t;
        return t + fit_transpose(a);
    }

    // Applied form on row-major block x (n, b), reusing x for the residual and
    // inverse FFT output, and keeping all temporaries in `ws` (zero heap allocs).
    void second_derivative_block(RowBlock& x, RowBlock& y, Workspace& ws) const {
        const detail::LineData& ld = *line_data;
        const Index b = x.cols();
        if (P_row.cols()) {
            ws.z.resize(Qt_row.rows(), b);
            row_gemm(Qt_row, x, ws.z.data(), b, 0.0);
        }
        if (q) {
            ws.g.resize(2 * q, b);
            ws.g.row(0) = x.row(0);
            ws.g.row(q) = x.row(n - 1);
            if (q > 1) {
                ws.diff = x.topRows(p).rowwise() - x.row(0);
                ws.g.middleRows(1, q - 1).noalias() = ld.blocks.left.bottomRows(q - 1) * ws.diff;
                ws.diff = x.bottomRows(p).rowwise() - x.row(n - 1);
                ws.g.bottomRows(q - 1).noalias() = ld.blocks.right.bottomRows(q - 1) * ws.diff;
            }
        }
        ws.projected.resize(nb, b);
        ld.projection.apply(x.data(), ws.projected.data(), b, 1.0, false);
        ws.c.noalias() = ld.fit_inverse * ws.projected;
        if (q) ws.c.noalias() += ld.fit_jets * ws.g;

        y.resize(n, b);
        basis_second_banded.apply(ws.c.data(), y.data(), b, 1.0, false);
        ld.basis_banded.apply(ws.c.data(), x.data(), b, -1.0, true);
        if (ld.mixed_precision_fft) {
            const double scale = x.cwiseAbs().maxCoeff();
            if (scale > 0.0) {
                const double inv_scale = 1.0 / scale;
                ws.x_f = (x * inv_scale).cast<float>();
                ws.spectrum_f.resize(n / 2 + 1, b);
                ld.fft->forward_float(ws.x_f.data(), ws.spectrum_f.data(), b, true);
                ws.spectrum_f = periodic_multiplier_f.asDiagonal() * ws.spectrum_f;
                ld.fft->backward_float(ws.spectrum_f.data(), ws.x_f.data(), b, true);
                y.noalias() += scale * ws.x_f.cast<double>();
            }
        } else {
            ws.spectrum.resize(n / 2 + 1, b);
            ld.fft->forward(x.data(), ws.spectrum.data(), b, true);
            ws.spectrum = periodic_multiplier.asDiagonal() * ws.spectrum;
            ld.fft->backward(ws.spectrum.data(), x.data(), b, true);
            y += x;
        }
        if (P_row.cols()) row_gemm(P_row, ws.z, y.data() + b, b, 1.0);
    }

    Index block_size() const {
        Index block = 8;
        while (block < 128 && 2 * block * n <= 8192) block *= 2;
        return block;
    }

    // Applied form: W u = (D_strong u)_I + P (Q^T u), using the banded zero-alloc kernel.
    void second_derivative_into(const Matrix& u, Matrix& y) const {
        const Index m = u.cols();
        y.resize(n, m);
        if (m == 0) return;
        Workspace ws;
        const Index block = block_size();
        for (Index l0 = 0; l0 < m; l0 += block) {
            const Index b = std::min(block, m - l0);
            ws.x = u.middleCols(l0, b);
            second_derivative_block(ws.x, ws.y, ws);
            y.middleCols(l0, b) = ws.y;
        }
    }

    void apply_second_derivative(const double* in, Index before, Index after, double* out, bool accumulate) const {
        if (before == 0 || after == 0) return;
        using Stride = Eigen::OuterStride<>;
        const Index block = block_size();
        const Index volume = before * n * after;
        constexpr Index parallel_threshold = 32768;

        auto run_contiguous_range = [&](Index b0, Index b1) {
            Workspace ws;
            for (Index bi = b0; bi < b1; ++bi) {
                const Index l0 = bi * block;
                const Index b = std::min(block, before - l0);
                ws.x = Eigen::Map<const Matrix>(in + l0 * n, n, b);
                second_derivative_block(ws.x, ws.y, ws);
                Eigen::Map<Matrix> dest(out + l0 * (n - 2), n - 2, b);
                if (accumulate) dest += ws.y.middleRows(1, n - 2);
                else dest = ws.y.middleRows(1, n - 2);
            }
        };

        if (after == 1) {
            const Index num_blocks = (before + block - 1) / block;
            if (volume >= parallel_threshold && num_blocks > 1) core::detail::parallel_for(num_blocks, run_contiguous_range);
            else run_contiguous_range(0, num_blocks);
            return;
        }

        auto run_single_slab_blocks = [&](Index slab, Index b0, Index b1) {
            Workspace ws;
            for (Index bi = b0; bi < b1; ++bi) {
                const Index t0 = bi * block;
                const Index b = std::min(block, after - t0);
                ws.x = Eigen::Map<const RowBlock, 0, Stride>(in + slab * n * after + t0, n, b, Stride(after));
                second_derivative_block(ws.x, ws.y, ws);
                Eigen::Map<RowBlock, 0, Stride> dest(out + slab * (n - 2) * after + t0, n - 2, b, Stride(after));
                if (accumulate) dest += ws.y.middleRows(1, n - 2);
                else dest = ws.y.middleRows(1, n - 2);
            }
        };

        if (before == 1) {
            const Index num_blocks = (after + block - 1) / block;
            if (volume >= parallel_threshold && num_blocks > 1)
                core::detail::parallel_for(num_blocks, [&](Index b0, Index b1) { run_single_slab_blocks(0, b0, b1); });
            else run_single_slab_blocks(0, 0, num_blocks);
            return;
        }

        auto run_slabs = [&](Index s0, Index s1) {
            Workspace ws;
            for (Index l = s0; l < s1; ++l) {
                for (Index t0 = 0; t0 < after; t0 += block) {
                    const Index b = std::min(block, after - t0);
                    ws.x = Eigen::Map<const RowBlock, 0, Stride>(in + l * n * after + t0, n, b, Stride(after));
                    second_derivative_block(ws.x, ws.y, ws);
                    Eigen::Map<RowBlock, 0, Stride> dest(out + l * (n - 2) * after + t0, n - 2, b, Stride(after));
                    if (accumulate) dest += ws.y.middleRows(1, n - 2);
                    else dest = ws.y.middleRows(1, n - 2);
                }
            }
        };

        if (volume >= parallel_threshold && before > 1) core::detail::parallel_for(before, run_slabs);
        else run_slabs(0, before);
    }

    Matrix second_derivative(const Matrix& u) const {
        Matrix y;
        second_derivative_into(u, y);
        return y.middleRows(1, n - 2);
    }

    Matrix extension(const Matrix& u) const {
        Matrix out = u.middleRows(1, n - 2);
        out.noalias() += extension_walls.col(0) * u.row(0);
        out.noalias() += extension_walls.col(1) * u.row(n - 1);
        return out;
    }
};

GalerkinLine::GalerkinLine(const Line& line, const GalerkinOptions& options) {
    if (line.is_periodic())
        throw std::invalid_argument("GalerkinLine requires a non-periodic Line (use Line::derivative(2) for periodic axes)");
    auto d = std::make_shared<Data>(line, line.d_);
    const Index n = line.size(), degree = line.degree();
    if (n < 4) throw std::invalid_argument("the Galerkin line needs at least 4 points");
    if (options.quadrature_order < 4) throw std::invalid_argument("quadrature_order must be at least 4");
    d->n = n;
    d->nb = line.n_basis();
    d->q = line.constraint_order();
    d->p = line.boundary_points();
    d->dx = line.spacing();
    const double x0 = line.x()(0), length = line.x()(n - 1) - x0;
    // Quadrature for the setup products. Cells [x_j, x_{j+1}] holding a knot are
    // split there (the spline pieces have kinks); all others use 16 Gauss points
    // at common offsets, so their trigonometric values come from one FFT pair each.
    const Vector& t = line.knots();
    const int Q = options.quadrature_order;
    Vector gn, gw;
    gauss_legendre(Q, gn, gw);
    d->quadrature = Q;
    std::vector<std::vector<double>> breaks(n - 1);
    for (Index i = 0; i < t.size(); ++i) {
        const double pos = (t(i) - x0) / d->dx;
        if (!(pos > 0 && pos < n - 1)) continue;
        const Index j = static_cast<Index>(std::floor(pos));
        const double frac = pos - static_cast<double>(j);
        if (frac < 1e-12 || frac > 1 - 1e-12) continue;  // a knot on a sample needs no split
        if (breaks[j].empty() || breaks[j].back() != t(i)) breaks[j].push_back(t(i));
    }
    for (int k = 0; k <= 1; ++k) {
        d->shift[k].resize(Q);
        d->spline_at[k].resize(Q);
    }
    d->cell_weights.resize(Q);
    d->sample_rows.assign(Q, std::vector<Index>(n, -1));
    std::vector<double> sample_points, sample_weights;
    for (Index qi = 0; qi < Q; ++qi) {
        const double s = (gn(qi) + 1) / 2;  // offset within the cell
        Vector w = Vector::Constant(n, d->dx * gw(qi) / 2);
        w(n - 1) = 0.0;
        for (Index j = 0; j + 1 < n; ++j)
            if (!breaks[j].empty()) w(j) = 0.0;
        d->cell_weights[qi] = w;
        for (Index j = 0; j < n; ++j) {
            if (w(j) == 0) continue;
            d->sample_rows[qi][j] = static_cast<Index>(sample_points.size());
            sample_points.push_back(x0 + (static_cast<double>(j) + s) * d->dx);
            sample_weights.push_back(w(j));
        }
        Vector points(n);
        for (Index j = 0; j < n; ++j) points(j) = std::min(x0 + (static_cast<double>(j) + s) * d->dx, x0 + length);
        for (int k = 0; k <= 1; ++k) {
            Matrix spline = basis_matrix(t, points, static_cast<int>(degree), k);
            spline.row(n - 1).setZero();
            // Keep compact support in all evaluation/projection kernels. No
            // nonzero entries are dropped; this matters when n_basis grows.
            d->spline_at[k][qi] = spline.sparseView(0.0, 0.0);
            ComplexVector shift(n / 2 + 1);
            for (Index j = 0; j <= n / 2; ++j) {
                const double w_j = 2 * M_PI * static_cast<double>(j) / (n * d->dx);
                // The Nyquist term R cos(w xi) (real part of the full sum) shifts to
                // (-1)^j R w^k cos(pi s + k pi / 2).
                shift(j) = (n % 2 == 0 && j == n / 2) ? cd(std::pow(w_j, k) * std::cos(M_PI * s + k * M_PI / 2), 0.0)
                                                      : i_power(w_j, k) * std::exp(cd(0.0, w_j * s * d->dx));
            }
            d->shift[k][qi] = shift / static_cast<double>(n);
        }
    }
    std::vector<double> extra_points, extra_weights;
    for (Index j = 0; j + 1 < n; ++j) {
        if (breaks[j].empty()) continue;
        std::vector<double> edges{x0 + static_cast<double>(j) * d->dx};
        std::vector<double> inner = breaks[j];
        std::sort(inner.begin(), inner.end());
        edges.insert(edges.end(), inner.begin(), inner.end());
        edges.push_back(x0 + static_cast<double>(j + 1) * d->dx);
        for (size_t e = 0; e + 1 < edges.size(); ++e)
            for (Index qi = 0; qi < Q; ++qi) {
                extra_points.push_back(edges[e] + (edges[e + 1] - edges[e]) * (gn(qi) + 1) / 2);
                extra_weights.push_back((edges[e + 1] - edges[e]) * gw(qi) / 2);
            }
    }
    d->extra_weights = Eigen::Map<const Vector>(extra_weights.data(), static_cast<Index>(extra_weights.size()));
    const Vector extra = Eigen::Map<const Vector>(extra_points.data(), static_cast<Index>(extra_points.size()));
    sample_points.insert(sample_points.end(), extra_points.begin(), extra_points.end());
    sample_weights.insert(sample_weights.end(), extra_weights.begin(), extra_weights.end());
    d->points = Eigen::Map<const Vector>(sample_points.data(), static_cast<Index>(sample_points.size()));
    d->weights = Eigen::Map<const Vector>(sample_weights.data(), static_cast<Index>(sample_weights.size()));
    for (int k = 0; k <= 1; ++k) {
        d->extra_spline[k] = basis_matrix(t, extra, static_cast<int>(degree), k);
        d->extra_trig[k].resize(extra.size(), n);
    }
    if (extra.size()) {
        // Split the even-N Nyquist term equally over the two signed frequencies.
        const Index K = n / 2;
        Vector frequencies(2 * K + 1);
        for (Index m = -K; m <= K; ++m)
            frequencies(m + K) = 2 * M_PI * static_cast<double>(m) / (n * d->dx);
        ForwardFFT fft(n);
        for (int k = 0; k <= 1; ++k) {
            for (Index i = 0; i < extra.size(); ++i) {
                fft.input.setZero();
                for (Index m = -K; m <= K; ++m) {
                    const double w = frequencies(m + K);
                    const double weight = (n % 2 == 0 && std::abs(m) == K) ? 0.5 : 1.0;
                    fft.input(m < 0 ? m + n : m) += weight * i_power(w, k) * std::exp(cd(0.0, w * (extra(i) - x0)));
                }
                fft.execute();
                d->extra_trig[k].row(i) = fft.output.real().transpose() / static_cast<double>(n);
            }
        }
    }

    // The fit F = fit_samples + fit_jets J amplifies rounding on rough samples by
    // about max |F|, which grows like (N / n_basis)^(q-1) with the endpoint jets.
    // Directions below that noise floor cannot be resolved: the randomized
    // solvers below truncate there instead of fitting noise.
    d->amplification = (line.fit_samples() + line.fit_jets() * line.jet_map()).cwiseAbs().maxCoeff();
    const double noise = 4 * std::numeric_limits<double>::epsilon() * d->amplification;

    // Low-rank interior mass about dx I: randomized eigensolver of Z = M_II / dx - I,
    // driven by fast mass products only (M is symmetric).
    const Index ni = n - 2;
    auto Z = [&](const Matrix& x) { return Matrix(d->interior_mass(x) / d->dx - x); };
    std::mt19937_64 rng(20261103);
    std::normal_distribution<double> normal;
    for (Index probes = std::min<Index>(ni, 64);; probes = std::min<Index>(ni, 2 * probes)) {
        Matrix omega(ni, probes);
        for (Index i = 0; i < omega.size(); ++i) omega.data()[i] = normal(rng);
        Eigen::HouseholderQR<Matrix> qr(Z(omega));
        Matrix Q = qr.householderQ() * Matrix::Identity(ni, probes);
        Eigen::HouseholderQR<Matrix> qr2(Z(Q));  // one power iteration
        Q = qr2.householderQ() * Matrix::Identity(ni, probes);
        const Matrix ZQ = Z(Q);
        Eigen::SelfAdjointEigenSolver<Matrix> eig(Q.transpose() * ZQ);
        std::vector<Index> keep;
        for (Index i = 0; i < probes; ++i)
            if (std::abs(eig.eigenvalues()(i)) > std::max(options.mass_tolerance, noise)) keep.push_back(i);
        if (static_cast<Index>(keep.size()) < probes || probes == ni) {
            d->U.resize(ni, static_cast<Index>(keep.size()));
            d->mass_s.resize(static_cast<Index>(keep.size()));
            d->shrink.resize(static_cast<Index>(keep.size()));
            const Matrix vectors = Q * eig.eigenvectors();
            for (size_t i = 0; i < keep.size(); ++i) {
                const double s = eig.eigenvalues()(keep[i]);
                if (!(1 + s > 0)) throw std::runtime_error("Galerkin mass is not positive definite");
                d->U.col(static_cast<Index>(i)) = vectors.col(keep[i]);
                d->mass_s(static_cast<Index>(i)) = s;
                d->shrink(static_cast<Index>(i)) = s / (1 + s);
            }
            break;
        }
    }

    // Wall coupling of the mass: (M e_0)_I and (M e_{N-1})_I.
    Matrix walls = Matrix::Zero(n, 2);
    walls(0, 0) = walls(n - 1, 1) = 1.0;
    const Matrix wall_mass = d->product(walls, 0);
    d->M_IB = wall_mass.middleRows(1, ni);
    d->extension_walls = d->mass_solve(d->M_IB);
    Eigen::Matrix2d wall_block;
    wall_block.row(0) = wall_mass.row(0);
    wall_block.row(1) = wall_mass.row(n - 1);
    Eigen::Matrix2d schur = wall_block - d->M_IB.transpose() * d->extension_walls;
    schur = (0.5 * (schur + schur.transpose())).eval();
    Eigen::LLT<Eigen::Matrix2d> wall_factor(schur);
    if (wall_factor.info() != Eigen::Success) throw std::runtime_error("Galerkin wall mass Schur complement is not positive definite");
    d->wall_schur_inverse = wall_factor.solve(Eigen::Matrix2d::Identity());

    // Compress L = W - (D_strong)_I by a randomized SVD with power iterations,
    // using only fast products with L and L^T. Its rank is bounded in N;
    // singular values below operator_tolerance * w_max^2 are dropped.
    d->periodic_multiplier.resize(n / 2 + 1);
    for (Index j = 0; j <= n / 2; ++j) {
        const double w = 2 * M_PI * static_cast<double>(j) / (n * d->dx);
        d->periodic_multiplier(j) = -w * w / static_cast<double>(n);
    }
    d->periodic_multiplier_f = d->periodic_multiplier.cast<float>();
    d->basis_second = basis_matrix(t, line.x(), static_cast<int>(degree), 2);
    d->basis_second_banded = *detail::Banded::from(d->basis_second, degree + 1);
    const double scale = std::pow(M_PI / d->dx, 2);
    auto L = [&](const Matrix& x) {
        Matrix strong;
        d->strong_into(x, strong);
        return Matrix(d->exact_second_derivative(x) - strong.middleRows(1, ni));
    };
    auto Lt = [&](const Matrix& y) {
        Matrix full = Matrix::Zero(n, y.cols());
        full.middleRows(1, ni) = y;
        return Matrix(d->exact_transpose(y) - d->strong_transpose(full));
    };
    auto orth = [](const Matrix& a) {
        Eigen::HouseholderQR<Matrix> qr(a);
        return Matrix(qr.householderQ() * Matrix::Identity(a.rows(), std::min(a.rows(), a.cols())));
    };
    for (Index probes = std::min<Index>(ni, 64);; probes = std::min<Index>(ni, 2 * probes)) {
        Matrix omega(n, probes);
        for (Index i = 0; i < omega.size(); ++i) omega.data()[i] = normal(rng);
        Matrix Y = L(omega);
        for (int iteration = 0; iteration < 2; ++iteration) Y = L(orth(Lt(orth(Y))));
        const Matrix Q = orth(Y);                         // (ni, k)
        const Matrix B = Lt(Q).transpose();               // (k, n) = Q^T L
#if EIGEN_VERSION_AT_LEAST(5, 0, 0)
        Eigen::BDCSVD<Matrix, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(B);
#else
        Eigen::BDCSVD<Matrix> svd(B, Eigen::ComputeThinU | Eigen::ComputeThinV);
#endif
        const Vector& sigma = svd.singularValues();
        Index keep = 0;
        while (keep < sigma.size() && sigma(keep) > std::max(options.operator_tolerance, noise) * scale) ++keep;
        if (keep < sigma.size() || probes == ni) {
            d->P = Q * svd.matrixU().leftCols(keep) * sigma.head(keep).asDiagonal();
            d->Qt = svd.matrixV().leftCols(keep).transpose();
            d->P_row = d->P;
            d->Qt_row = d->Qt;
            break;
        }
    }
    d_ = std::move(d);
}

Index GalerkinLine::size() const { return d_->n; }
Index GalerkinLine::mass_rank() const { return d_->U.cols(); }
Index GalerkinLine::operator_rank() const { return d_->P.cols(); }
double GalerkinLine::fit_amplification() const { return d_->amplification; }
const Line& GalerkinLine::line() const { return d_->line; }
const Vector& GalerkinLine::quadrature_points() const { return d_->points; }
const Vector& GalerkinLine::quadrature_weights() const { return d_->weights; }

Matrix GalerkinLine::evaluate(const MatrixRef& u, int derivative) const {
    if (u.rows() != d_->n) throw std::invalid_argument("evaluate expects N rows");
    if (derivative < 0 || derivative > 1) throw std::invalid_argument("derivative must be 0 or 1");
    return d_->evaluate(u, derivative);
}

Matrix GalerkinLine::project(const MatrixRef& values, int derivative) const {
    if (values.rows() != d_->points.size()) throw std::invalid_argument("project expects one row per quadrature point");
    if (derivative < 0 || derivative > 1) throw std::invalid_argument("derivative must be 0 or 1");
    return d_->project(values, derivative);
}

Matrix GalerkinLine::solve_mass(const MatrixRef& rhs, bool interior) const {
    if (rhs.rows() != (interior ? d_->n - 2 : d_->n)) throw std::invalid_argument("incorrect mass load row count");
    return interior ? d_->mass_solve(rhs) : d_->full_mass_solve(rhs);
}

Matrix GalerkinLine::mass(const MatrixRef& u) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    return d_->product(u, 0);
}

Matrix GalerkinLine::stiffness(const MatrixRef& u) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    return d_->product(u, 1);
}

Matrix GalerkinLine::second_derivative(const MatrixRef& u) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    return d_->second_derivative(u);
}

void GalerkinLine::second_derivative_into(const Matrix& u, Matrix& y) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    d_->second_derivative_into(u, y);
}

void GalerkinLine::apply_second_derivative(const double* in, Index before, Index after,
                                           double* out, bool accumulate) const {
    d_->apply_second_derivative(in, before, after, out, accumulate);
}

const Matrix& GalerkinLine::wall_extension() const { return d_->extension_walls; }

void GalerkinLine::interior_eigen(Vector& eigenvalues, Matrix& V, Matrix& V_inv) const {
    const Data& d = *d_;
    const Index ni = d.n - 2;
    const double sdx = std::sqrt(d.dx);
    const Vector f_pos = (1.0 + d.mass_s.array()).sqrt() - 1.0;
    const Vector f_neg = (1.0 + d.mass_s.array()).rsqrt() - 1.0;

    auto apply_m_half = [&](const Matrix& X) -> Matrix {
        Matrix Y = X;
        if (d.U.cols()) Y.noalias() += d.U * (f_pos.asDiagonal() * (d.U.transpose() * X));
        Y *= sdx;
        return Y;
    };
    auto apply_m_inv_half = [&](const Matrix& X) -> Matrix {
        Matrix Y = X;
        if (d.U.cols()) Y.noalias() += d.U * (f_neg.asDiagonal() * (d.U.transpose() * X));
        Y /= sdx;
        return Y;
    };

    Matrix full = Matrix::Zero(d.n, ni);
    full.middleRows(1, ni) = apply_m_inv_half(Matrix::Identity(ni, ni));
    Matrix S = apply_m_half(d.second_derivative(full));
    S = (0.5 * (S + S.transpose())).eval();

    Eigen::SelfAdjointEigenSolver<Matrix> eig(S);
    if (eig.info() != Eigen::Success) throw std::runtime_error("Galerkin interior eigendecomposition failed");
    eigenvalues = eig.eigenvalues();
    const Matrix& Q = eig.eigenvectors();
    V = apply_m_inv_half(Q);
    V_inv = apply_m_half(Q).transpose();
}

core::Eigen1D GalerkinLine::interior_eigen() const {
    core::Eigen1D out;
    Matrix V, V_inv;
    interior_eigen(out.eigenvalues, V, V_inv);
    out.V = V;
    out.V_inv = V_inv;
    return out;
}

Matrix GalerkinLine::exact_second_derivative(const MatrixRef& u) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    return d_->exact_second_derivative(u);
}

Matrix GalerkinLine::extension(const MatrixRef& u) const {
    if (u.rows() != d_->n) throw std::invalid_argument("expected " + std::to_string(d_->n) + " samples per column");
    return d_->extension(u);
}

namespace {

template <class F>
void strided(const GalerkinLine::Data& d, F&& op, const double* in, Index in_stride, double* out, Index out_stride) {
    Matrix u(d.n, 1);
    for (Index i = 0; i < d.n; ++i) u(i, 0) = in[i * in_stride];
    const Matrix y = op(u);
    for (Index i = 0; i < y.rows(); ++i) out[i * out_stride] = y(i, 0);
}

}  // namespace

void GalerkinLine::second_derivative(const double* in, Index in_stride, double* out, Index out_stride) const {
    strided(*d_, [&](const Matrix& u) { return d_->second_derivative(u); }, in, in_stride, out, out_stride);
}

void GalerkinLine::extension(const double* in, Index in_stride, double* out, Index out_stride) const {
    strided(*d_, [&](const Matrix& u) { return d_->extension(u); }, in, in_stride, out, out_stride);
}

}  // namespace bspf::uniform
