// SPDX-License-Identifier: GPL-3.0-or-later
// Fast tensor-product direct solver for Dirichlet Poisson and Helmholtz problems
// on 1-4D rectangular grids using the energy-stable Galerkin weak Laplacian:
//     (alpha * I - beta * Delta_weak) u = rhs   in the interior,
//     u = boundary (or 0)                       on the domain walls,
// with alpha >= 0, beta > 0. Setup diagonalizes each 1D interior operator once
// via M_II^{1/2} W_II M_II^{-1/2}; each solve costs O(sum_a N_a * volume) using
// batched BLAS/Eigen matrix products.
#pragma once

#include <span>
#include <vector>

#include "bspf/grid.hpp"

namespace bspf {

class DirichletHelmholtzSolver {
public:
    explicit DirichletHelmholtzSolver(const Grid& grid);

    int dimension() const { return grid_.dimension(); }
    Shape shape() const { return grid_.shape(); }
    // Interior Dirichlet eigenvalues along `axis` (length N_a - 2, all strictly negative).
    const Vector& eigenvalues(int axis) const;

    // Solve (alpha * I - beta * Delta_weak) u = rhs with Dirichlet walls.
    // `boundary` (optional, same shape as `rhs`) supplies the wall values of u;
    // when omitted, homogeneous Dirichlet walls (u = 0 on boundary) are enforced.
    Field solve(const FieldView& rhs, double alpha = 0.0, double beta = 1.0,
                const FieldView* boundary = nullptr) const;
    void solve_into(const FieldView& rhs, std::span<double> output, double alpha = 0.0, double beta = 1.0,
                    const FieldView* boundary = nullptr) const;

private:
    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    Grid grid_;
    std::vector<Vector> evals_;
    std::vector<RowMatrix> V_;
    std::vector<RowMatrix> V_inv_;
};

}  // namespace bspf
