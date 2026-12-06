// SPDX-License-Identifier: GPL-3.0-or-later
// Fast tensor-product direct solver for Dirichlet Poisson and Helmholtz problems
// on 1-4D rectangular uniform grids using core::TensorDiagonalizer.
#pragma once

#include <span>

#include "bspf/core/tensor_solver.hpp"
#include "bspf/uniform/grid.hpp"

namespace bspf::uniform {

class DirichletHelmholtzSolver {
public:
    explicit DirichletHelmholtzSolver(const Grid& grid);

    int dimension() const { return grid_.dimension(); }
    Shape shape() const { return grid_.shape(); }
    const Vector& eigenvalues(int axis) const { return diag_.eigenvalues(axis); }
    const core::TensorDiagonalizer& diagonalizer() const { return diag_; }

    // Solve (alpha * I - beta * Delta_weak) u = rhs with Dirichlet walls.
    Field solve(const FieldView& rhs, double alpha = 0.0, double beta = 1.0,
                const FieldView* boundary = nullptr) const;
    void solve_into(const FieldView& rhs, std::span<double> output, double alpha = 0.0, double beta = 1.0,
                    const FieldView* boundary = nullptr) const;

private:
    Grid grid_;
    core::TensorDiagonalizer diag_;
};

}  // namespace bspf::uniform
