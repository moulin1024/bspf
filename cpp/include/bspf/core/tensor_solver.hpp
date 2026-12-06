// SPDX-License-Identifier: GPL-3.0-or-later
// Shared 1D-4D separable tensor-product fast diagonalization engine
// (Lynch-Rice-Thomas) for both bspf::uniform and bspf::sem.
//
// Given per-axis eigenpairs (lambda_a, V_a, V_a^{-1}) where lambda_a are eigenvalues
// of the 1D second-derivative operator (<= 0 for standard elliptic BCs), solves:
//     (alpha * I - sum_a beta_a * D2_a) u = rhs
// in O(sum_a N_a * vol) operations via batched RowMajor BLAS/Eigen GEMMs.
#pragma once

#include <vector>

#include "bspf/core/types.hpp"

namespace bspf::core {

struct Eigen1D {
    // Eigenvalues of the 1D second-derivative operator (nonpositive for elliptic BCs).
    Vector eigenvalues;
    // Modal-to-nodal eigenvector matrix V (n x n).
    RowMatrix V;
    // Nodal-to-modal transform V_inv (n x n).
    // For strong/similarity forms: V_inv = V^{-1}.
    // For weak-form M-orthonormal generalized eigenpairs (K V = -M V Lambda, V^T M V = I):
    // V_inv = V^T (so V * diag(1 / (alpha - beta * lambda)) * V^T = (alpha M + beta K)^{-1}).
    RowMatrix V_inv;
};

class TensorDiagonalizer {
public:
    explicit TensorDiagonalizer(std::vector<Eigen1D> axes);

    int dimension() const { return static_cast<int>(axes_.size()); }
    Shape shape() const;
    Eigen::Index volume() const { return volume_; }
    const Eigen1D& axis(int a) const;
    const Vector& eigenvalues(int a) const { return axis(a).eigenvalues; }

    // Apply (x)_a V_inv[a] along the leading `dimension()` spatial axes of a C-ordered
    // tensor of shape (*spatial_shape, batch). `in` and `out` must not alias.
    void forward_transform(const double* in, double* out, Eigen::Index batch = 1) const;
    void forward_transform(const Complex* in, Complex* out, Eigen::Index batch = 1) const;

    // Apply (x)_a V[a] along the leading `dimension()` spatial axes.
    void backward_transform(const double* in, double* out, Eigen::Index batch = 1) const;
    void backward_transform(const Complex* in, Complex* out, Eigen::Index batch = 1) const;

    // Solve (alpha * I - sum_a beta[a] * D2_a) u = rhs (real, isotropic or anisotropic).
    void solve_into(const double* rhs, double* out, double alpha,
                    const std::vector<double>& beta, Eigen::Index batch = 1) const;
    void solve_into(const double* rhs, double* out, double alpha, double beta = 1.0,
                    Eigen::Index batch = 1) const;

    // Solve (alpha * I - sum_a beta[a] * D2_a) u = rhs (complex Helmholtz, e.g. alpha = -k^2).
    void solve_into(const Complex* rhs, Complex* out, Complex alpha,
                    const std::vector<Complex>& beta, Eigen::Index batch = 1) const;
    void solve_into(const Complex* rhs, Complex* out, Complex alpha, Complex beta = {1.0, 0.0},
                    Eigen::Index batch = 1) const;

private:
    std::vector<Eigen1D> axes_;
    Shape shape_;
    Eigen::Index volume_ = 1;
};

}  // namespace bspf::core
