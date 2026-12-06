// SPDX-License-Identifier: GPL-3.0-or-later
// 1D modal-harmonic spectral-element BSPF axis on [0, 1]:
// P_7 polynomial space enriched with (n - 8) / 2 harmonic pairs of period T (default 3/2).
// Supports both GLL nodes (for conforming multi-element meshes) and greedy symmetric
// Chebyshev nodes (for large single-patch p-refinement). Zero Boost dependency.
#pragma once

#include <utility>

#include "bspf/core/quadrature.hpp"
#include "bspf/core/tensor_solver.hpp"
#include "bspf/core/types.hpp"

namespace bspf::sem {

using core::Complex;
using core::ComplexMatrix;
using core::ComplexRowMatrix;
using core::ComplexVector;
using core::Matrix;
using core::Quadrature;
using core::RowMatrix;
using core::Vector;

enum class NodeStrategy {
    GLL,        // Gauss-Lobatto-Legendre nodes (even n >= 8, Legendre basis via spherical Bessel)
    Symmetric,  // Greedy parity-optimal symmetric nodes (even n >= 10, Chebyshev basis via cylindrical Bessel)
};

enum class BoundaryCondition {
    Dirichlet,
    Neumann,
};

struct ModalAxisOptions {
    NodeStrategy nodes = NodeStrategy::GLL;
    double period = 1.5;
};

class ModalAxis {
public:
    explicit ModalAxis(int n, ModalAxisOptions options = {});

    int size() const { return static_cast<int>(nodes_.size()); }
    NodeStrategy node_strategy() const { return options_.nodes; }
    double period() const { return options_.period; }
    const Vector& nodes() const { return nodes_; }

    // Evaluate cardinal basis values B and first derivatives D with respect to [0, 1]
    // at arbitrary points in [0, 1]. Output matrices have shape (points.size(), n).
    std::pair<Matrix, Matrix> tables(const Vector& points) const;

    // 1D Galerkin mass M = B^T W B and stiffness K = D^T W D on [0, 1].
    // quad_order = 0 selects 3 * n / 2.
    Matrix mass_matrix(int quad_order = 0) const;
    Matrix stiffness_matrix(int quad_order = 0) const;

    // 1D generalized eigendecomposition of the weak Laplacian (-K, M) restricted to
    // the free DOFs for (left, right) boundary conditions.
    // Returns eigenvalues <= 0, M-orthonormal V (V^T M V = I), and V_inv = V^T so that
    // core::TensorDiagonalizer directly solves (alpha M + beta K) u = r_weak.
    core::Eigen1D eigen_1d(BoundaryCondition left = BoundaryCondition::Dirichlet,
                           BoundaryCondition right = BoundaryCondition::Dirichlet,
                           int quad_order = 0) const;

private:
    ModalAxisOptions options_;
    Vector nodes_;
    Matrix coefficients_;  // modal-to-nodal coefficients in Legendre (GLL) or Chebyshev (Symmetric) basis
};

}  // namespace bspf::sem
