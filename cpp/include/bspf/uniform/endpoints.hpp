// SPDX-License-Identifier: GPL-3.0-or-later
// Endpoint-jet estimators: linear maps from the first/last `points` samples to
// physical derivatives 0..order-1 at each end.
#pragma once

#include "bspf/core/types.hpp"

namespace bspf::uniform {

using core::Complex;
using core::ComplexField;
using core::ComplexFieldView;
using core::ComplexMatrix;
using core::Field;
using core::FieldView;
using core::Matrix;
using core::MatrixRef;
using core::RowMatrix;
using core::RowVector;
using core::Shape;
using core::Vector;
using core::VectorRef;

struct BoundaryBlocks {
    Matrix left;   // (order, points), applied to f[0:points]
    Matrix right;  // (order, points), applied to f[N-points:N]
};

// Taylor (finite-difference) stencils through `points` samples of spacing dx.
BoundaryBlocks finite_difference_blocks(double dx, int order, int points);

// Use the represented coordinates of each endpoint window on a uniform grid.
BoundaryBlocks finite_difference_blocks(const Vector& x, int order, int points);

// Regularized local Chebyshev fit with `modes` modes on a window of `points`
// samples spanning `width`; endpoint values are copied exactly.
BoundaryBlocks chebyshev_blocks(double width, int order, int points, int modes, double alpha,
                                int penalty_power);

}  // namespace bspf::uniform
