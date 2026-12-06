// SPDX-License-Identifier: GPL-3.0-or-later
// Fast separable box Poisson/Helmholtz solver on 1D-3D rectangles [0, L_a]
// using sem::ModalAxis and core::TensorDiagonalizer.
// Supports per-face Dirichlet/Neumann BCs and real or complex wavenumbers.
#pragma once

#include <utility>
#include <vector>

#include "bspf/core/tensor_solver.hpp"
#include "bspf/sem/axis.hpp"

namespace bspf::sem {

struct BoxAxisSpec {
    ModalAxis axis;
    double length = 1.0;
    BoundaryCondition left = BoundaryCondition::Dirichlet;
    BoundaryCondition right = BoundaryCondition::Dirichlet;
    int quad_order = 0;
};

class BoxHelmholtzSolver {
public:
    explicit BoxHelmholtzSolver(std::vector<BoxAxisSpec> specs);

    int dimension() const { return static_cast<int>(specs_.size()); }
    const ModalAxis& axis(int a) const;
    const core::TensorDiagonalizer& diagonalizer() const { return diag_; }

    // Solve (alpha * I - beta * Delta) u = f on a 2D rectangle [0, Lx] x [0, Ly]
    // from quadrature-point source f_quad (qx x qy) and optional Dirichlet boundary ring.
    Matrix solve_2d(const Matrix& f_quad, double alpha = 0.0, double beta = 1.0,
                    const Matrix* dirichlet_boundary = nullptr) const;

    // Complex 2D Helmholtz solve: (alpha * I - beta * Delta) u = f (e.g. alpha = -k^2).
    ComplexMatrix solve_2d(const ComplexMatrix& f_quad, Complex alpha, Complex beta = {1.0, 0.0},
                           const ComplexMatrix* dirichlet_boundary = nullptr) const;

    // General 1D-3D solve directly on pre-projected weak-form free-DOF RHS.
    void solve_weak_into(const double* rhs_free, double* u_free, double alpha = 0.0,
                         double beta = 1.0, Eigen::Index batch = 1) const;
    void solve_weak_into(const Complex* rhs_free, Complex* u_free, Complex alpha,
                         Complex beta = {1.0, 0.0}, Eigen::Index batch = 1) const;

private:
    std::vector<BoxAxisSpec> specs_;
    std::vector<Quadrature> rules_;
    std::vector<Matrix> b_tables_;
    std::vector<Matrix> mass_1d_;
    std::vector<Matrix> stiff_1d_;
    std::vector<int> free_begin_;
    std::vector<int> free_count_;
    core::TensorDiagonalizer diag_;
};

}  // namespace bspf::sem
