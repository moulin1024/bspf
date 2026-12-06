// SPDX-License-Identifier: GPL-3.0-or-later
// Shared 2D curvilinear geometry primitives: clamped B-spline boundary curves,
// Bernstein edge node distributions, and transfinite (Coons) patch mappings
// used by both bspf::uniform (curvilinear collocation) and bspf::sem (curved elements).
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "bspf/core/types.hpp"

namespace bspf::core {

using Point = Eigen::Vector2d;
using Cubic = std::array<Point, 4>;

struct Geometry2D {
    Point position;
    Point ds;
    Point dt;
};

using Map2D = std::function<Geometry2D(double, double)>;

// Compute det(J) = ds.x * dt.y - ds.y * dt.x and validate finite positivity.
double checked_jacobian(const Geometry2D& g);

// Clamped B-spline curve x(s) in R^2 for s in [0, 1]: control points (n, 2),
// degree d, open knots (uniform unless given). n = d + 1 gives a single Bezier curve.
class SplineCurve {
public:
    explicit SplineCurve(const Matrix& control_points, int degree = 3);
    SplineCurve(const Matrix& control_points, const Vector& knots, int degree);

    // Points (derivative 0) or derivatives d^k x / ds^k at parameters s: (m, 2).
    Matrix evaluate(const Vector& s, int derivative = 0) const;
    // As evaluate, with s outside [0, 1] continued by exact Taylor expansion of the end span.
    Matrix evaluate_extended(const Vector& s, int derivative = 0) const;

    int degree() const { return degree_; }
    const Vector& knots() const { return knots_; }
    const Matrix& control_points() const { return control_; }

private:
    void cache_end_jets();
    Matrix control_;
    Vector knots_;
    int degree_ = 0;
    std::vector<Matrix> end_jets_;
};

// Monotone Bernstein edge distribution psi(s) on [0, 1] with psi(0)=0, psi(1)=1, psi'>0.
// Empty coefficients represent the identity psi(s) = s.
class Distribution {
public:
    Distribution() = default;
    explicit Distribution(const Vector& coefficients);

    bool identity() const { return c_.size() == 0; }
    const Vector& coefficients() const { return c_; }
    // Evaluate psi, psi', psi'' at s (polynomial continues beyond [0, 1]).
    void evaluate(double s, double out[3]) const;

private:
    Vector c_;
};

struct EdgeDistribution {
    Distribution bottom, top, left, right;
};

// Transfinite (Coons) patch map from (s, t) in [0, 1]^2 bounded by four oriented curves:
//     bottom(s): t = 0 from P00 to P10      top(s):   t = 1 from P01 to P11
//     left(t):   s = 0 from P00 to P01      right(t): s = 1 from P10 to P11
class CoonsMap2D {
public:
    CoonsMap2D(SplineCurve bottom, SplineCurve top, SplineCurve left, SplineCurve right);

    // Construct from four cubic Bezier boundary curves.
    static CoonsMap2D from_cubics(const Cubic& bottom, const Cubic& top,
                                  const Cubic& left, const Cubic& right);

    // Curved benchmark patch from the BSPF-BVP validation suite.
    static CoonsMap2D benchmark();

    // Evaluate position and first partial derivatives (ds, dt) at (s, t) in [0, 1]^2.
    Geometry2D map(double s, double t) const;

    // Wrap as a generic Map2D callback.
    Map2D as_map2d() const;

    const SplineCurve& bottom() const { return bottom_; }
    const SplineCurve& top() const { return top_; }
    const SplineCurve& left() const { return left_; }
    const SplineCurve& right() const { return right_; }

private:
    SplineCurve bottom_, top_, left_, right_;
    Point p00_, p10_, p01_, p11_;
};

}  // namespace bspf::core
