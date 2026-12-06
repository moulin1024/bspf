// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/line.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

#include "bspf/core/bspline.hpp"
#include "bspf/uniform/op.hpp"
#include "line_data.hpp"

namespace bspf::uniform {

using core::basis_matrix;
using core::endpoint_scaled_knots;
using core::open_knots;
using core::primitive_coefficients;
using core::spline_primitive;

namespace {

using cd = std::complex<double>;

void require_integer(const char* name, int value, int minimum) {
    if (value < minimum) throw std::invalid_argument(std::string(name) + " must be an integer >= " + std::to_string(minimum));
}

// (i w)^k by repeated multiplication (std::pow(0, 0) on complex is NaN).
cd i_power(double w, int k) {
    cd value(1.0, 0.0);
    for (int i = 0; i < k; ++i) value *= cd(0.0, w);
    return value;
}

// Weights turning half-spectrum sums into the real part of full-spectrum sums:
// conjugate pairs count twice; the zero mode and (even N) the Nyquist mode once.
Vector pair_weights(Eigen::Index n) {
    const Eigen::Index h = n / 2 + 1;
    Vector weight = Vector::Constant(h, 2.0);
    weight(0) = 1.0;
    if (n % 2 == 0) weight(h - 1) = 1.0;
    return weight;
}

// Half-spectrum rows (P, h) of the k-th derivative of exp(i w (t - x0)) at points t,
// with the pair weights and 1/N included: Re(E R) is the remainder's value there.
ComplexMatrix mode_rows(const detail::LineData& d, const Vector& points, int k) {
    const Eigen::Index n = d.size(), h = n / 2 + 1;
    const Vector weight = pair_weights(n);
    ComplexMatrix E(points.size(), h);
    for (Eigen::Index j = 0; j < h; ++j) {
        const double w = d.omega(j);
        const cd scale = i_power(w, k) * (weight(j) / static_cast<double>(n));
        for (Eigen::Index i = 0; i < points.size(); ++i) E(i, j) = scale * std::exp(cd(0.0, w * (points(i) - d.x(0))));
    }
    return E;
}

// 1 / (i w)^k on the half spectrum, zero mode dropped (periodic primitive).
Eigen::VectorXcd inverse_power(const detail::LineData& d, int k) {
    Eigen::VectorXcd m(d.size() / 2 + 1);
    m(0) = 0.0;
    for (Eigen::Index j = 1; j < m.size(); ++j) m(j) = 1.0 / i_power(d.omega(j), k);
    return m;
}

void check_points(const detail::LineData& d, const Vector& points, const char* what) {
    const double lo = d.x(0);
    const double hi = d.periodic ? (d.x(0) + d.dx * static_cast<double>(d.size())) : d.x(d.size() - 1);
    for (Eigen::Index i = 0; i < points.size(); ++i)
        if (!(points(i) >= lo && points(i) <= hi))
            throw std::invalid_argument(std::string(what) + " must lie in the line domain");
}

}  // namespace

Line Line::periodic(const Vector& x, bool mixed_precision_fft) {
    LineOptions o;
    o.periodic = true;
    o.mixed_precision_fft = mixed_precision_fft;
    return Line(x, o);
}

Line::Line(const Vector& x, const LineOptions& o) {
    const Eigen::Index N = x.size();
    if (N < 2 || !x.allFinite()) throw std::invalid_argument("x must be a finite real 1D grid with at least two points");
    // Mean spacing; the tolerance allows for rounding of large coordinates.
    const double spacing0 = (x(N - 1) - x(0)) / static_cast<double>(N - 1);
    const double tolerance = 1e-10 * std::abs(spacing0) +
                             64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(x(0)), std::abs(x(N - 1)));
    for (Eigen::Index i = 0; i + 1 < N; ++i) {
        const double s = x(i + 1) - x(i);
        if (!(s > 0) || std::abs(s - spacing0) > tolerance)
            throw std::invalid_argument("x must be strictly increasing and uniformly spaced");
    }

    auto d = std::make_shared<detail::LineData>();
    d->x = x;
    d->dx = spacing0;
    d->periodic = o.periodic;
    d->mixed_precision_fft = o.mixed_precision_fft && detail::FFT::has_float_backend();
    // numpy.fft.fftfreq ordering: [0, 1, ..., ceil(N/2)-1, -floor(N/2), ..., -1] / (N dx).
    d->omega.resize(N);
    const Eigen::Index positive = (N - 1) / 2 + 1;
    for (Eigen::Index j = 0; j < N; ++j) {
        const double f = j < positive ? static_cast<double>(j) : static_cast<double>(j - N);
        d->omega(j) = 2 * M_PI * f / (N * spacing0);
    }
    d->fft = std::make_unique<detail::FFT>(static_cast<int>(N));

    if (o.periodic) {
        d->weights = Vector::Constant(N, spacing0);
        d->kkt_rcond = 1.0;
        d->basis.resize(N, 0);
        d->constraint.resize(0, 0);
        d->gram.resize(0, 0);
        d->kkt.resize(0, 0);
        d->fit_samples.resize(0, N);
        d->fit_jets.resize(0, 0);
        d->jet_map.resize(0, N);
        d_ = std::move(d);
        return;
    }

    require_integer("degree", o.degree, 1);
    const int q = o.constraint_order.value_or(o.endpoint_method == EndpointMethod::FiniteDifference
                                                  ? std::min(4, o.degree - 1) : o.degree - 1);
    require_integer("constraint_order", q, 0);
    if (!o.knots && !o.n_basis && N < o.degree + 1)
        throw std::invalid_argument("a grid of " + std::to_string(N) + " points is too small for degree " +
                                    std::to_string(o.degree) + " (needs at least degree + 1 points)");
    int p = 0, modes = 0;
    if (o.endpoint_method == EndpointMethod::Chebyshev) {
        modes = o.chebyshev_modes.value_or(o.degree + 1);
        require_integer("chebyshev_modes", modes, std::max(1, q));
        require_integer("chebyshev_penalty_power", o.chebyshev_penalty_power, 0);
        if (!std::isfinite(o.chebyshev_alpha) || o.chebyshev_alpha < 0)
            throw std::invalid_argument("chebyshev_alpha must be finite and nonnegative");
        if (!o.boundary_points && N < std::max(2, modes))
            throw std::invalid_argument("a grid of " + std::to_string(N) + " points is too small for " +
                                        std::to_string(modes) + " Chebyshev modes");
        p = o.boundary_points.value_or(static_cast<int>(std::min<Eigen::Index>(N, 2 * modes)));
        require_integer("boundary_points", p, std::max(2, modes));
    } else {
        if (o.chebyshev_modes) throw std::invalid_argument("chebyshev_modes requires endpoint_method='chebyshev'");
        p = o.boundary_points.value_or(static_cast<int>(std::min<Eigen::Index>(N, o.degree + 2)));
        require_integer("boundary_points", p, 1);
    }
    if (q > o.degree || p < std::max(1, q) || p > N)
        throw std::invalid_argument("require q <= degree and max(1, q) <= boundary_points <= grid size");
    if (!std::isfinite(o.lam) || o.lam < 0 || !std::isfinite(o.clustering) || o.clustering < 0)
        throw std::invalid_argument("lam and clustering must be finite and nonnegative");

    int n_basis = 0;
    if (!o.knots) {
        // Leave at least two samples per coefficient when the constraints allow it.
        // A nearly square high-degree fit on uniform samples is ill-conditioned.
        const Eigen::Index target = std::clamp<Eigen::Index>(N / 2, std::max(o.degree + 1, 2 * q),
                                                            4 * (o.degree + 1));
        n_basis = o.n_basis.value_or(static_cast<int>(std::min(N, target)));
        require_integer("n_basis", n_basis, o.degree + 1);
        d->knots = open_knots(x(0), x(N - 1), o.degree, n_basis, o.clustering);
    } else {
        if (o.n_basis) throw std::invalid_argument("provide knots or n_basis, not both");
        const Vector& t = *o.knots;
        const Eigen::Index deg = o.degree;
        if (t.size() < 2 * (deg + 1) || !t.allFinite()) throw std::invalid_argument("knots must be a finite nondecreasing clamped knot vector");
        for (Eigen::Index i = 0; i + 1 < t.size(); ++i)
            if (t(i + 1) < t(i)) throw std::invalid_argument("knots must be a finite nondecreasing clamped knot vector");
        for (Eigen::Index i = 0; i <= deg; ++i)
            if (t(i) != x(0) || t(t.size() - 1 - i) != x(N - 1)) throw std::invalid_argument("knots must be clamped to the grid endpoints");
        for (Eigen::Index i = deg + 1; i < t.size() - deg - 1; ++i) {
            if (t(i) <= x(0) || t(i) >= x(N - 1) || (i > deg + 1 && t(i) <= t(i - 1)))
                throw std::invalid_argument("interior knots must be strictly increasing (simple knots)");
        }
        d->knots = t;
        n_basis = static_cast<int>(t.size()) - o.degree - 1;
    }
    if (n_basis < 2 * q) throw std::invalid_argument("n_basis must be >= 2*constraint_order");
    if (o.lam == 0 && n_basis > N) throw std::invalid_argument("unregularized fit requires n_basis <= number of samples");

    d->degree = o.degree;
    d->q = q;
    d->p = p;
    d->lam = o.lam;
    d->basis = basis_matrix(d->knots, x, o.degree, 0);
    d->weights = Vector::Constant(N, spacing0);
    d->weights(0) = d->weights(N - 1) = spacing0 / 2;

    Vector ends(2);
    ends << x(0), x(N - 1);
    d->constraint.resize(2 * q, n_basis);
    for (int k = 0; k < q; ++k) {
        const Matrix at_ends = basis_matrix(d->knots, ends, o.degree, k);
        d->constraint.row(k) = at_ends.row(0);
        d->constraint.row(q + k) = at_ends.row(1);
    }
    d->blocks = o.endpoint_method == EndpointMethod::Chebyshev
                    ? chebyshev_blocks(x(p - 1) - x(0), q, p, modes, o.chebyshev_alpha, o.chebyshev_penalty_power)
                    : finite_difference_blocks(x, q, p);

    // Constrained least squares through the KKT system [[2(G + lam I), -C^T], [C, 0]].
    const Matrix weighted = d->basis.transpose() * d->weights.asDiagonal();  // (n_basis, N)
    d->gram = weighted * d->basis;
    const Eigen::Index m = 2 * q, nk = n_basis + m;
    d->kkt = Matrix::Zero(nk, nk);
    d->kkt.topLeftCorner(n_basis, n_basis) = 2 * (d->gram + o.lam * Matrix::Identity(n_basis, n_basis));
    d->kkt.topRightCorner(n_basis, m) = -d->constraint.transpose();
    d->kkt.bottomLeftCorner(m, n_basis) = d->constraint;

    // Symmetric Ruiz equilibration (rows and columns) so the KKT system and its
    // reciprocal condition number are invariant to domain scale L.
    Vector dr = Vector::Ones(nk), dc = Vector::Ones(nk);
    Matrix kkt_eq = d->kkt;
    for (int it = 0; it < 6; ++it) {
        for (Eigen::Index i = 0; i < nk; ++i) {
            const double rn = kkt_eq.row(i).cwiseAbs().maxCoeff();
            if (!(rn > 0.0) || !std::isfinite(rn))
                throw std::invalid_argument("singular KKT system; use fewer basis functions or positive lam");
            const double s = 1.0 / std::sqrt(rn);
            dr(i) *= s;
            kkt_eq.row(i) *= s;
        }
        for (Eigen::Index j = 0; j < nk; ++j) {
            const double cn = kkt_eq.col(j).cwiseAbs().maxCoeff();
            if (!(cn > 0.0) || !std::isfinite(cn))
                throw std::invalid_argument("singular KKT system; use fewer basis functions or positive lam");
            const double s = 1.0 / std::sqrt(cn);
            dc(j) *= s;
            kkt_eq.col(j) *= s;
        }
    }
    const Eigen::PartialPivLU<Matrix> lu_eq(kkt_eq);
    const auto& U = lu_eq.matrixLU();
    for (Eigen::Index i = 0; i < nk; ++i)
        if (!std::isfinite(U(i, i)) || U(i, i) == 0.0)
            throw std::invalid_argument("singular KKT system; use fewer basis functions or positive lam");
    d->kkt_rcond = lu_eq.rcond();

    const Matrix inv_eq = lu_eq.solve(Matrix::Identity(nk, nk));
    const double eq_residual = (kkt_eq * inv_eq - Matrix::Identity(nk, nk)).cwiseAbs().maxCoeff();
    const Matrix inverse = dc.asDiagonal() * inv_eq * dr.asDiagonal();
    if (!inverse.allFinite() || !(d->kkt_rcond > 0.0) || !(eq_residual < 1e-3))
        throw std::invalid_argument("singular or severely ill-conditioned KKT system; use fewer basis functions or positive lam");

    d->jet_map = Matrix::Zero(m, N);
    if (q) {
        d->jet_map.topLeftCorner(q, p) = d->blocks.left;
        d->jet_map.bottomRightCorner(q, p) = d->blocks.right;
    }
    d->fit_inverse = inverse.topLeftCorner(n_basis, n_basis);
    d->fit_jets = inverse.topRightCorner(n_basis, m);
    d->fit_samples = d->fit_inverse * (2 * weighted);
    d->basis_banded = *detail::Banded::from(d->basis, o.degree + 1);
    d->projection = *detail::Banded::from(2 * weighted, N);
    d_ = std::move(d);
}

int Line::size() const { return static_cast<int>(d_->size()); }
int Line::degree() const { return d_->degree; }
int Line::n_basis() const { return static_cast<int>(d_->n_basis()); }
int Line::constraint_order() const { return d_->q; }
int Line::boundary_points() const { return d_->p; }
double Line::lam() const { return d_->lam; }
double Line::spacing() const { return d_->dx; }
bool Line::is_periodic() const { return d_->periodic; }
bool Line::mixed_precision_fft() const { return d_->mixed_precision_fft; }
double Line::kkt_rcond() const { return d_->kkt_rcond; }
const Vector& Line::x() const { return d_->x; }
const Vector& Line::knots() const { return d_->knots; }
const Vector& Line::weights() const { return d_->weights; }
const Vector& Line::omega() const { return d_->omega; }
const Matrix& Line::basis() const { return d_->basis; }
const Matrix& Line::constraint() const { return d_->constraint; }
const BoundaryBlocks& Line::boundary_blocks() const { return d_->blocks; }
const Matrix& Line::gram() const { return d_->gram; }
const Matrix& Line::kkt() const { return d_->kkt; }
const Matrix& Line::fit_samples() const { return d_->fit_samples; }
const Matrix& Line::fit_jets() const { return d_->fit_jets; }
const Matrix& Line::jet_map() const { return d_->jet_map; }

Op Line::derivative(int order, bool correction) const {
    if (order < 0) throw std::invalid_argument("derivative order must be nonnegative");
    const detail::LineData& d = *d_;
    Op op;
    op.rows_ = op.cols_ = d.size();
    op.line_ = d_;
    if (!d.periodic) op.set_spline(basis_matrix(d.knots, d.x, d.degree, order));
    op.correction_ = d.periodic ? true : correction;
    if (order == 0) {
        op.pass_remainder_ = true;
    } else {
        op.multiplier_.resize(d.size() / 2 + 1);
        for (Eigen::Index j = 0; j < op.multiplier_.size(); ++j)
            op.multiplier_(j) = i_power(d.omega(j), order) / static_cast<double>(d.size());
        if (d.mixed_precision_fft) op.multiplier_f_ = op.multiplier_.cast<std::complex<float>>();
    }
    return op;
}

Op Line::evaluate(const Vector& points, int derivative, bool correction) const {
    if (derivative < 0) throw std::invalid_argument("derivative order must be nonnegative");
    const detail::LineData& d = *d_;
    check_points(d, points, "evaluation points");
    Op op;
    op.rows_ = points.size();
    op.cols_ = d.size();
    op.line_ = d_;
    if (!d.periodic) op.set_spline(basis_matrix(d.knots, points, d.degree, derivative));
    op.correction_ = d.periodic ? true : correction;
    const ComplexMatrix E = mode_rows(d, points, derivative);
    op.modes_real_ = E.real();
    op.modes_imag_ = E.imag();
    return op;
}

Op Line::quadrature() const {
    const double hi = d_->periodic ? (d_->x(0) + d_->dx * static_cast<double>(d_->size())) : d_->x(d_->size() - 1);
    return quadrature(d_->x(0), hi);
}

Op Line::quadrature(double a, double b) const {
    const detail::LineData& d = *d_;
    Vector bounds(2);
    bounds << a, b;
    check_points(d, bounds, "integration bounds");
    const Eigen::Index n = d.size(), h = n / 2 + 1, nb = d.n_basis();
    Op op;
    op.rows_ = 1;
    op.cols_ = n;
    op.line_ = d_;
    if (!d.periodic) {
        const Matrix ends = spline_primitive(d.knots, Matrix::Identity(nb, nb), bounds, d.degree, 1);
        op.set_spline(ends.row(1) - ends.row(0));
    }
    // Integral of exp(i w (x - x0)) over [a, b] = L exp(i w ((a+b)/2 - x0)) sinc(w L / 2 pi).
    const double length = b - a, middle = (a + b) / 2 - d.x(0);
    const Vector weight = pair_weights(n);
    ComplexMatrix kernel(1, h);
    for (Eigen::Index j = 0; j < h; ++j) {
        const double w = d.omega(j), arg = w * length / 2;
        const double sinc = arg == 0.0 ? 1.0 : std::sin(arg) / arg;
        kernel(0, j) = length * std::exp(cd(0.0, w * middle)) * sinc * (weight(j) / static_cast<double>(n));
    }
    op.modes_real_ = kernel.real();
    op.modes_imag_ = kernel.imag();
    return op;
}

Op Line::primitive(int order) const {
    if (order < 1 || order > 4) throw std::invalid_argument("primitive order must be between 1 and 4");
    const detail::LineData& d = *d_;
    const Eigen::Index n = d.size(), h = n / 2 + 1, nb = d.n_basis();
    Op op;
    op.rows_ = op.cols_ = n;
    op.line_ = d_;
    if (!d.periodic) op.set_spline(spline_primitive(d.knots, Matrix::Identity(nb, nb), d.x, d.degree, order));
    // Periodic primitive irfft(R / (i w)^order), shifted to vanish at x0, plus the
    // polynomial part of the mean. The shifts are rank-one terms of the form
    // lift * Re(row R): the periodic primitives' values at x0 and the mean R_0 / N.
    const Eigen::VectorXcd multiplier = inverse_power(d, order);
    op.multiplier_ = multiplier / static_cast<double>(n);
    if (d.mixed_precision_fft) op.multiplier_f_ = op.multiplier_.cast<std::complex<float>>();
    const Vector weight = pair_weights(n);
    const Vector offset = d.x.array() - d.x(0);
    ComplexMatrix E = ComplexMatrix::Zero(order + 1, h);
    op.lift_.resize(n, order + 1);
    op.lift_.col(0).setOnes();
    for (int p = 0; p < order; ++p) {
        // Subtract the periodic primitive's Taylor polynomial at the left end.
        const Eigen::VectorXcd m = p == 0 ? multiplier : inverse_power(d, order - p);
        E.row(p) = -(m.array() * weight.array() / static_cast<double>(n)).transpose();
        op.lift_.col(p + 1) = op.lift_.col(p).array() * offset.array() / (p + 1);
    }
    E(order, 0) = 1.0 / static_cast<double>(n);  // offset^order/order! times the mean
    op.modes_real_ = E.real();
    op.modes_imag_ = E.imag();
    return op;
}

Op Line::jets() const {
    const detail::LineData& d = *d_;
    Op op;
    op.rows_ = d.jet_map.rows();
    op.cols_ = d.size();
    op.line_ = d_;
    op.jets_only_ = true;
    return op;
}

}  // namespace bspf::uniform
