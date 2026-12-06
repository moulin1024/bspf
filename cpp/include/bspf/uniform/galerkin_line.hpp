// SPDX-License-Identifier: GPL-3.0-or-later
// Energy-stable (Galerkin) second derivative on a uniform Line's BSPF trial space.
#pragma once

#include <memory>

#include "bspf/core/tensor_solver.hpp"
#include "bspf/uniform/line.hpp"

namespace bspf::uniform {

struct GalerkinOptions {
    double mass_tolerance = 1e-12;
    double operator_tolerance = 1e-14;
    int quadrature_order = 16;
};

class GalerkinLine {
public:
    explicit GalerkinLine(const Line& line, const GalerkinOptions& options = {});

    Eigen::Index size() const;
    Eigen::Index mass_rank() const;
    Eigen::Index operator_rank() const;
    double fit_amplification() const;
    const Line& line() const;

    Matrix mass(const MatrixRef& u) const;
    Matrix stiffness(const MatrixRef& u) const;

    const Vector& quadrature_points() const;
    const Vector& quadrature_weights() const;
    Matrix evaluate(const MatrixRef& u, int derivative = 0) const;
    Matrix project(const MatrixRef& values, int derivative = 0) const;
    Matrix solve_mass(const MatrixRef& rhs, bool interior = false) const;

    Matrix second_derivative(const MatrixRef& u) const;
    Matrix exact_second_derivative(const MatrixRef& u) const;
    Matrix extension(const MatrixRef& u) const;

    void second_derivative_into(const Matrix& u, Matrix& y) const;
    void apply_second_derivative(const double* in, Eigen::Index before, Eigen::Index after,
                                 double* out, bool accumulate) const;
    const Matrix& wall_extension() const;

    void interior_eigen(Vector& eigenvalues, Matrix& V, Matrix& V_inv) const;
    core::Eigen1D interior_eigen() const;

    void second_derivative(const double* in, Eigen::Index in_stride, double* out, Eigen::Index out_stride) const;
    void extension(const double* in, Eigen::Index in_stride, double* out, Eigen::Index out_stride) const;

    struct Data;

private:
    std::shared_ptr<const Data> d_;
};

}  // namespace bspf::uniform
