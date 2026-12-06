// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bspf/core/bspline.hpp"

namespace bspf::core {

namespace {

using Index = Eigen::Index;

void check_control_points(const Matrix& control, int degree) {
    if (degree < 1) throw std::invalid_argument("spline curve degree must be >= 1");
    if (control.cols() != 2) throw std::invalid_argument("control points must have shape (n, 2)");
    if (control.rows() < degree + 1)
        throw std::invalid_argument("a spline curve of degree d needs at least d + 1 control points");
    if (!control.allFinite()) throw std::invalid_argument("control points must be finite");
}

SplineCurve cubic_curve(const Cubic& p) {
    Matrix cp(4, 2);
    for (int i = 0; i < 4; ++i) {
        if (!p[static_cast<size_t>(i)].allFinite())
            throw std::invalid_argument("Nonfinite cubic control point");
        cp(i, 0) = p[static_cast<size_t>(i)].x();
        cp(i, 1) = p[static_cast<size_t>(i)].y();
    }
    return SplineCurve(cp, 3);
}

Point eval_curve_point(const SplineCurve& curve, double u, int derivative) {
    Vector s(1);
    s(0) = u;
    const Matrix r = curve.evaluate(s, derivative);
    return Point(r(0, 0), r(0, 1));
}

}  // namespace

double checked_jacobian(const Geometry2D& g) {
    const double j = g.ds.x() * g.dt.y() - g.ds.y() * g.dt.x();
    if (!g.position.allFinite() || !std::isfinite(j) || j <= 0.0)
        throw std::invalid_argument("Patch must have a finite positive Jacobian");
    return j;
}

SplineCurve::SplineCurve(const Matrix& control_points, int degree)
    : control_(control_points), degree_(degree) {
    check_control_points(control_, degree);
    knots_ = open_knots(0.0, 1.0, degree, static_cast<int>(control_.rows()), 0.0);
    cache_end_jets();
}

SplineCurve::SplineCurve(const Matrix& control_points, const Vector& knots, int degree)
    : control_(control_points), knots_(knots), degree_(degree) {
    check_control_points(control_, degree);
    if (knots_.size() != control_.rows() + degree + 1)
        throw std::invalid_argument("a curve with n control points of degree d needs n + d + 1 knots");
    for (Index i = 0; i + 1 < knots_.size(); ++i)
        if (!(knots_(i + 1) >= knots_(i))) throw std::invalid_argument("knots must be nondecreasing");
    for (int i = 0; i <= degree; ++i)
        if (knots_(i) != 0.0 || knots_(knots_.size() - 1 - i) != 1.0)
            throw std::invalid_argument("curve knots must be clamped to [0, 1]");
    cache_end_jets();
}

void SplineCurve::cache_end_jets() {
    Vector ends(2);
    ends << 0.0, 1.0;
    end_jets_.clear();
    for (int k = 0; k <= degree_; ++k) end_jets_.push_back(basis_matrix(knots_, ends, degree_, k) * control_);
}

Matrix SplineCurve::evaluate(const Vector& s, int derivative) const {
    for (Index i = 0; i < s.size(); ++i)
        if (!(s(i) >= 0.0 && s(i) <= 1.0)) throw std::invalid_argument("curve parameters must lie in [0, 1]");
    return basis_matrix(knots_, s, degree_, derivative) * control_;
}

Matrix SplineCurve::evaluate_extended(const Vector& s, int derivative) const {
    Matrix out(s.size(), 2);
    const std::vector<Matrix>& jets = end_jets_;
    for (Index i = 0; i < s.size(); ++i) {
        if (s(i) >= 0.0 && s(i) <= 1.0) {
            Vector one(1);
            one << s(i);
            out.row(i) = (basis_matrix(knots_, one, degree_, derivative) * control_).row(0);
            continue;
        }
        const int end = s(i) > 1.0 ? 1 : 0;
        const double ds = s(i) - static_cast<double>(end);
        RowVector value = RowVector::Zero(2);
        double factor = 1.0;
        for (int j = derivative; j <= degree_; ++j) {
            value += factor * jets[static_cast<size_t>(j)].row(end);
            factor *= ds / static_cast<double>(j - derivative + 1);
        }
        out.row(i) = value;
    }
    return out;
}

Distribution::Distribution(const Vector& coefficients) : c_(coefficients) {
    if (c_.size() < 2) throw std::invalid_argument("a distribution needs at least 2 coefficients");
    if (!c_.allFinite() || std::abs(c_(0)) > 1e-14 || std::abs(c_(c_.size() - 1) - 1.0) > 1e-14)
        throw std::invalid_argument("distribution coefficients must start at 0 and end at 1");
    for (int k = 0; k <= 1000; ++k) {
        double v[3];
        evaluate(k / 1000.0, v);
        if (!(v[1] > 0.0)) throw std::invalid_argument("a distribution must be increasing (psi' > 0 on [0, 1])");
    }
}

void Distribution::evaluate(double s, double out[3]) const {
    if (identity()) {
        out[0] = s;
        out[1] = 1.0;
        out[2] = 0.0;
        return;
    }
    const Index d = c_.size() - 1;
    auto casteljau = [s](Vector b) {
        for (Index r = b.size() - 1; r > 0; --r)
            for (Index k = 0; k < r; ++k) b(k) = (1.0 - s) * b(k) + s * b(k + 1);
        return b(0);
    };
    out[0] = casteljau(c_);
    const Vector d1 = static_cast<double>(d) * (c_.tail(d) - c_.head(d));
    out[1] = casteljau(d1);
    out[2] = d >= 2 ? casteljau(static_cast<double>(d - 1) * (d1.tail(d - 1) - d1.head(d - 1))) : 0.0;
}

CoonsMap2D::CoonsMap2D(SplineCurve bottom, SplineCurve top, SplineCurve left, SplineCurve right)
    : bottom_(std::move(bottom)), top_(std::move(top)), left_(std::move(left)), right_(std::move(right)) {
    const Point b0 = eval_curve_point(bottom_, 0.0, 0);
    const Point b1 = eval_curve_point(bottom_, 1.0, 0);
    const Point t0 = eval_curve_point(top_, 0.0, 0);
    const Point t1 = eval_curve_point(top_, 1.0, 0);
    const Point l0 = eval_curve_point(left_, 0.0, 0);
    const Point l1 = eval_curve_point(left_, 1.0, 0);
    const Point r0 = eval_curve_point(right_, 0.0, 0);
    const Point r1 = eval_curve_point(right_, 1.0, 0);

    const double scale = std::max({1.0, b0.norm(), b1.norm(), t0.norm(), t1.norm()});
    const double tol = 1e-12 * scale;
    if ((b0 - l0).norm() > tol || (b1 - r0).norm() > tol ||
        (t0 - l1).norm() > tol || (t1 - r1).norm() > tol) {
        throw std::invalid_argument("Inconsistent oriented Coons boundary endpoints");
    }
    p00_ = 0.5 * (b0 + l0);
    p10_ = 0.5 * (b1 + r0);
    p01_ = 0.5 * (t0 + l1);
    p11_ = 0.5 * (t1 + r1);
}

CoonsMap2D CoonsMap2D::from_cubics(const Cubic& bottom, const Cubic& top,
                                   const Cubic& left, const Cubic& right) {
    return CoonsMap2D(cubic_curve(bottom), cubic_curve(top), cubic_curve(left), cubic_curve(right));
}

CoonsMap2D CoonsMap2D::benchmark() {
    return from_cubics(
        Cubic{Point{0.0, 0.0}, Point{0.3, -0.12}, Point{0.7, -0.08}, Point{1.0, 0.05}},
        Cubic{Point{-0.06, 1.0}, Point{0.28, 1.15}, Point{0.76, 1.18}, Point{1.08, 1.05}},
        Cubic{Point{0.0, 0.0}, Point{-0.12, 0.28}, Point{-0.14, 0.72}, Point{-0.06, 1.0}},
        Cubic{Point{1.0, 0.05}, Point{1.18, 0.32}, Point{1.15, 0.77}, Point{1.08, 1.05}});
}

Geometry2D CoonsMap2D::map(double s, double t) const {
    const Point b = eval_curve_point(bottom_, s, 0);
    const Point a = eval_curve_point(top_, s, 0);
    const Point l = eval_curve_point(left_, t, 0);
    const Point r = eval_curve_point(right_, t, 0);
    const Point bs = eval_curve_point(bottom_, s, 1);
    const Point as = eval_curve_point(top_, s, 1);
    const Point lt = eval_curve_point(left_, t, 1);
    const Point rt = eval_curve_point(right_, t, 1);
    const Point u = (1.0 - s) * p00_ + s * p10_;
    const Point v = (1.0 - s) * p01_ + s * p11_;
    return {
        (1.0 - t) * (b - u) + t * (a - v) + (1.0 - s) * l + s * r,
        (1.0 - t) * (bs - p10_ + p00_) + t * (as - p11_ + p01_) + r - l,
        (a - v) - (b - u) + (1.0 - s) * lt + s * rt,
    };
}

Map2D CoonsMap2D::as_map2d() const {
    CoonsMap2D copy = *this;
    return [copy = std::move(copy)](double s, double t) { return copy.map(s, t); };
}

}  // namespace bspf::core
