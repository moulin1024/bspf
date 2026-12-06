// SPDX-License-Identifier: GPL-3.0-or-later
// Clamped B-spline knot construction, Cox-de Boor basis / derivative matrices,
// and exact spline primitives.
#pragma once

#include <utility>

#include "bspf/core/types.hpp"

namespace bspf::core {

// Open (clamped) knot vector on [a, b] with `degree` + 1 copies of each endpoint
// and n_basis - degree - 1 interior knots. `clustering` = 0 gives uniform interior
// knots; positive values bunch them toward the endpoints via tanh.
Vector open_knots(double a, double b, int degree, int n_basis, double clustering = 0.0);

// Clamped knot vector with `degree` uniform knots of width `spacing` at each end
// and the remaining interior knots evenly spaced across the central interval.
Vector endpoint_scaled_knots(double a, double b, int degree, int n_basis, double spacing);

// Evaluate the n_basis B-splines of `degree` over `knots` (or their `derivative`th
// derivative) at every point in `x`. Result has shape (x.size(), n_basis).
Matrix basis_matrix(const Vector& knots, const Vector& x, int degree, int derivative = 0);

// Exact antiderivative of a B-spline expansion (anchored at 0 at the left endpoint).
std::pair<Vector, Matrix> primitive_coefficients(const Vector& knots, const Matrix& coefficients,
                                                 int degree);

// Evaluate the `order`th left-anchored antiderivative of a B-spline expansion at `x`.
Matrix spline_primitive(Vector knots, Matrix coefficients, const Vector& x, int degree, int order = 1);

}  // namespace bspf::core
