// SPDX-License-Identifier: GPL-3.0-or-later
// High-order single-patch curved-domain Dirichlet Poisson solver:
// combines sem::CurvedPatch, core::TensorDiagonalizer (separable reference spectrum),
// FP32 Chebyshev-6 smoother, and FP64 PCG with residual refresh & defect correction.
#pragma once

#include <memory>

#include "bspf/sem/patch.hpp"

namespace bspf::sem {

struct CurvedPoissonSolution {
    Matrix pressure;
    int iterations = 0;
    int refinements = 0;
    double relative_residual = 0.0;
    double preconditioned_defect = 0.0;
};

class CurvedPoissonSolver {
public:
    // Even n >= 10 (Symmetric nodes) or n >= 8 (GLL nodes). quad_order = 0 selects 3 * n / 2.
    CurvedPoissonSolver(CoonsMap2D map, int n, int quad_order = 0,
                        ModalAxisOptions axis_options = {NodeStrategy::Symmetric, 1.5});
    CurvedPoissonSolver(Map2D map, int n, int quad_order = 0,
                        ModalAxisOptions axis_options = {NodeStrategy::Symmetric, 1.5});
    ~CurvedPoissonSolver();
    CurvedPoissonSolver(CurvedPoissonSolver&&) noexcept;
    CurvedPoissonSolver& operator=(CurvedPoissonSolver&&) noexcept;

    const CurvedPatch& patch() const;
    const Vector& nodes() const { return patch().axis().nodes(); }
    const Vector& gauss_nodes() const { return patch().quadrature().nodes; }

    Matrix sample(const ScalarField2D& field) const { return patch().sample(field); }
    Matrix sample_boundary(const ScalarField2D& field) const { return patch().sample_boundary(field); }

    // Solve -Delta u = f with Dirichlet data on the outer ring of `boundary`.
    // Matrices are indexed (s, t) at the patch's nodal grid.
    CurvedPoissonSolution solve(const Matrix& nodal_rhs, const Matrix& boundary);

    PatchSamples evaluate(const Matrix& pressure, const Vector& s, const Vector& t) const {
        return patch().evaluate(pressure, s, t);
    }
    double relative_l2(const Matrix& pressure, const ScalarField2D& exact) const {
        return patch().relative_l2(pressure, exact);
    }
    double relative_l2(const Matrix& pressure, const Matrix& exact_at_quad) const {
        return patch().relative_l2(pressure, exact_at_quad);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bspf::sem
