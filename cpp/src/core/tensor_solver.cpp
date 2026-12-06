// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/core/tensor_solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"

namespace bspf::core {

namespace {

using Index = Eigen::Index;

#ifdef BSPF_HAVE_CBLAS
extern "C" void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a,
                            int lda, const double* b, int ldb, double beta, double* c, int ldc);
#endif

// Apply square real matrix M (n, n) along the middle axis of a C-ordered real tensor
// shaped (before, n, after) -> (before, n, after).
void transform_axis_real(const RowMatrix& M, const double* in, double* out,
                         Index before, Index n, Index after) {
    if (before == 0 || n == 0 || after == 0) return;
    const Index volume = before * n * after;
    constexpr Index parallel_threshold = 32768;

    if (after == 1) {
        auto run_rows = [&](Index r0, Index r1) {
            const Index rows = r1 - r0;
            const double* src = in + r0 * n;
            double* dst = out + r0 * n;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 112, static_cast<int>(rows), static_cast<int>(n), static_cast<int>(n), 1.0,
                        src, static_cast<int>(n), M.data(), static_cast<int>(n), 0.0, dst, static_cast<int>(n));
#else
            Eigen::Map<const RowMatrix> X(src, rows, n);
            Eigen::Map<RowMatrix> Y(dst, rows, n);
            Y.noalias() = X * M.transpose();
#endif
        };
        if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_rows);
        else run_rows(0, before);
        return;
    }

    if (before == 1) {
        constexpr Index col_block = 64;
        const Index num_blocks = (after + col_block - 1) / col_block;
        auto run_cols = [&](Index b0, Index b1) {
            const Index c0 = b0 * col_block;
            const Index cols = std::min(after, b1 * col_block) - c0;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 111, static_cast<int>(n), static_cast<int>(cols), static_cast<int>(n), 1.0,
                        M.data(), static_cast<int>(n), in + c0, static_cast<int>(after), 0.0,
                        out + c0, static_cast<int>(after));
#else
            using Stride = Eigen::OuterStride<>;
            Eigen::Map<const RowMatrix, 0, Stride> X(in + c0, n, cols, Stride(after));
            Eigen::Map<RowMatrix, 0, Stride> Y(out + c0, n, cols, Stride(after));
            Y.noalias() = M * X;
#endif
        };
        if (volume >= parallel_threshold && num_blocks > 1) detail::parallel_for(num_blocks, run_cols);
        else run_cols(0, num_blocks);
        return;
    }

    auto run_slabs = [&](Index s0, Index s1) {
        for (Index s = s0; s < s1; ++s) {
            const double* src = in + s * n * after;
            double* dst = out + s * n * after;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 111, static_cast<int>(n), static_cast<int>(after), static_cast<int>(n), 1.0,
                        M.data(), static_cast<int>(n), src, static_cast<int>(after), 0.0, dst, static_cast<int>(after));
#else
            Eigen::Map<const RowMatrix> X(src, n, after);
            Eigen::Map<RowMatrix> Y(dst, n, after);
            Y.noalias() = M * X;
#endif
        }
    };
    if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_slabs);
    else run_slabs(0, before);
}

template <class Scalar, class GetMat>
void apply_all_axes(const std::vector<Eigen1D>& axes, const Shape& shape,
                    const Scalar* in, Scalar* out, Index batch, GetMat&& get_mat) {
    const int dim = static_cast<int>(axes.size());
    const Index total = element_count(shape) * batch;
    if (total == 0) return;

    constexpr Index scalar_doubles = std::is_same_v<Scalar, Complex> ? 2 : 1;
    std::vector<Scalar> scratch;
    if (dim > 1) scratch.resize(static_cast<size_t>(total));

    const Scalar* src = in;
    for (int a = 0; a < dim; ++a) {
        Index before = 1, after = batch;
        for (int i = 0; i < a; ++i) before *= shape[static_cast<size_t>(i)];
        for (int i = a + 1; i < dim; ++i) after *= shape[static_cast<size_t>(i)];
        const Index n = shape[static_cast<size_t>(a)];
        // Alternate ping-pong so the last axis writes directly into `out`.
        Scalar* dst = ((dim - 1 - a) % 2 == 0) ? out : scratch.data();
        transform_axis_real(get_mat(axes[static_cast<size_t>(a)]),
                            reinterpret_cast<const double*>(src),
                            reinterpret_cast<double*>(dst),
                            before, n, after * scalar_doubles);
        src = dst;
    }
}

template <class Scalar>
void divide_spectrum(const std::vector<Eigen1D>& axes, const Shape& shape,
                     Scalar* modal, Scalar alpha, const std::vector<Scalar>& beta, Index batch) {
    const int dim = static_cast<int>(axes.size());
    const Index vol = element_count(shape);
    std::vector<Index> strides(static_cast<size_t>(dim), 1);
    for (int a = dim - 2; a >= 0; --a)
        strides[static_cast<size_t>(a)] = strides[static_cast<size_t>(a + 1)] * shape[static_cast<size_t>(a + 1)];

    auto divide_range = [&](Index i0, Index i1) {
        for (Index idx = i0; idx < i1; ++idx) {
            Scalar denom = alpha;
            Index rem = idx;
            for (int a = 0; a < dim; ++a) {
                const Index coord = rem / strides[static_cast<size_t>(a)];
                rem %= strides[static_cast<size_t>(a)];
                denom -= beta[static_cast<size_t>(a)] * axes[static_cast<size_t>(a)].eigenvalues(coord);
            }
            if (!(std::abs(denom) > 0.0) || !std::isfinite(std::abs(denom)))
                throw std::runtime_error("TensorDiagonalizer encountered a singular spectral mode");
            const Scalar inv = Scalar(1.0) / denom;
            Scalar* p = modal + idx * batch;
            for (Index b = 0; b < batch; ++b) p[b] *= inv;
        }
    };
    if (vol * batch >= 32768 && vol > 1) detail::parallel_for(vol, divide_range);
    else divide_range(0, vol);
}

}  // namespace

TensorDiagonalizer::TensorDiagonalizer(std::vector<Eigen1D> axes) : axes_(std::move(axes)) {
    if (axes_.empty() || axes_.size() > 4)
        throw std::invalid_argument("TensorDiagonalizer supports 1 to 4 dimensions");
    shape_.resize(axes_.size());
    volume_ = 1;
    for (size_t a = 0; a < axes_.size(); ++a) {
        const Index n = axes_[a].eigenvalues.size();
        if (n < 1) throw std::invalid_argument("TensorDiagonalizer axis must have at least 1 mode");
        if (axes_[a].V.rows() != n || axes_[a].V.cols() != n ||
            axes_[a].V_inv.rows() != n || axes_[a].V_inv.cols() != n)
            throw std::invalid_argument("TensorDiagonalizer eigenvector matrix dimensions mismatch");
        if (!axes_[a].eigenvalues.allFinite() || !axes_[a].V.allFinite() || !axes_[a].V_inv.allFinite())
            throw std::invalid_argument("TensorDiagonalizer requires finite spectral factors");
        shape_[a] = n;
        volume_ *= n;
    }
}

Shape TensorDiagonalizer::shape() const { return shape_; }

const Eigen1D& TensorDiagonalizer::axis(int a) const {
    if (a < 0 || a >= dimension()) throw std::invalid_argument("TensorDiagonalizer axis out of range");
    return axes_[static_cast<size_t>(a)];
}

void TensorDiagonalizer::forward_transform(const double* in, double* out, Index batch) const {
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    apply_all_axes(axes_, shape_, in, out, batch, [](const Eigen1D& e) -> const RowMatrix& { return e.V_inv; });
}

void TensorDiagonalizer::forward_transform(const Complex* in, Complex* out, Index batch) const {
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    apply_all_axes(axes_, shape_, in, out, batch, [](const Eigen1D& e) -> const RowMatrix& { return e.V_inv; });
}

void TensorDiagonalizer::backward_transform(const double* in, double* out, Index batch) const {
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    apply_all_axes(axes_, shape_, in, out, batch, [](const Eigen1D& e) -> const RowMatrix& { return e.V; });
}

void TensorDiagonalizer::backward_transform(const Complex* in, Complex* out, Index batch) const {
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    apply_all_axes(axes_, shape_, in, out, batch, [](const Eigen1D& e) -> const RowMatrix& { return e.V; });
}

void TensorDiagonalizer::solve_into(const double* rhs, double* out, double alpha,
                                    const std::vector<double>& beta, Index batch) const {
    if (static_cast<int>(beta.size()) != dimension())
        throw std::invalid_argument("beta length must match dimension");
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    const Index total = volume_ * batch;
    if (total == 0) return;

    std::vector<double> modal(static_cast<size_t>(total));
    forward_transform(rhs, modal.data(), batch);
    divide_spectrum<double>(axes_, shape_, modal.data(), alpha, beta, batch);
    backward_transform(modal.data(), out, batch);
}

void TensorDiagonalizer::solve_into(const double* rhs, double* out, double alpha,
                                    double beta, Index batch) const {
    solve_into(rhs, out, alpha, std::vector<double>(static_cast<size_t>(dimension()), beta), batch);
}

void TensorDiagonalizer::solve_into(const Complex* rhs, Complex* out, Complex alpha,
                                    const std::vector<Complex>& beta, Index batch) const {
    if (static_cast<int>(beta.size()) != dimension())
        throw std::invalid_argument("beta length must match dimension");
    if (batch < 0) throw std::invalid_argument("batch must be nonnegative");
    const Index total = volume_ * batch;
    if (total == 0) return;

    std::vector<Complex> modal(static_cast<size_t>(total));
    forward_transform(rhs, modal.data(), batch);
    divide_spectrum<Complex>(axes_, shape_, modal.data(), alpha, beta, batch);
    backward_transform(modal.data(), out, batch);
}

void TensorDiagonalizer::solve_into(const Complex* rhs, Complex* out, Complex alpha,
                                    Complex beta, Index batch) const {
    solve_into(rhs, out, alpha, std::vector<Complex>(static_cast<size_t>(dimension()), beta), batch);
}

}  // namespace bspf::core
