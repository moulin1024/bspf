// SPDX-License-Identifier: GPL-3.0-or-later
// High-order 1D Gauss-Legendre, Gauss-Lobatto-Legendre quadrature rules and
// local barycentric reconstruction from equispaced samples.
#pragma once

#include "bspf/core/types.hpp"

namespace bspf::core {

struct Quadrature {
    Vector nodes;
    Vector weights;
};

// Gauss-Legendre quadrature rule of `order` (>= 1) on [0, 1].
Quadrature gauss_legendre(int order);

// Gauss-Legendre quadrature rule of `order` (>= 1) on [-1, 1].
Quadrature gauss_legendre_symmetric(int order);

// Gauss-Lobatto-Legendre nodes (length n >= 2, including endpoints 0 and 1) on [0, 1].
Vector gauss_lobatto_legendre(int n);

// Local barycentric polynomial interpolation matrix mapping `count` equispaced samples
// on [0, 1] to `points` in [0, 1], using a centered `stencil`-point local window.
Matrix uniform_interpolation(int count, const Vector& points, int stencil = 16);

}  // namespace bspf::core
