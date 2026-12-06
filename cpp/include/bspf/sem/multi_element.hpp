// SPDX-License-Identifier: GPL-3.0-or-later
// Conforming multi-element curved 2D BVP solver via element-wise static condensation
// (Schur complement onto skeleton trace + sparse direct LU) parallelized with bspf::core.
// Solves -Delta p - k^2 p = f with arbitrary Dirichlet / Neumann / pure-Neumann BCs
// and real or complex wavenumber k.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "bspf/sem/patch.hpp"

namespace bspf::sem {

struct Element {
    Map2D map;
    // Global node IDs ids[i * n + j] for (s_i, t_j). Share IDs on conforming edges and corners.
    Eigen::VectorXi ids;
};

struct ElementLoad {
    // Source samples at the load quadrature tensor grid (q_load x q_load). Empty means zero.
    ComplexMatrix source;
    // Outward normal derivative at load quadrature points on exterior Neumann edges.
    // Edge order: 0: s=0, 1: s=1 (increasing t), 2: t=0, 3: t=1 (increasing s).
    std::array<ComplexVector, 4> flux;
};

struct MultiElementSolution {
    ComplexVector pressure;
    Complex source_correction{0.0, 0.0};
};

class MultiElementSolver {
public:
    // -Delta p - k^2 p = f. Empty `dirichlet` with k == 0 enables pure-Neumann mode
    // (compatibility source correction + global node 0 gauge pinning).
    // assembly_order == 0 selects 3 * n / 2; load_order == 0 uses assembly_order.
    MultiElementSolver(int n, const std::vector<Element>& elements,
                       const std::vector<int>& dirichlet, Complex k = {},
                       int assembly_order = 0, int load_order = 0,
                       ModalAxisOptions axis_options = {NodeStrategy::GLL, 1.5});
    ~MultiElementSolver();
    MultiElementSolver(MultiElementSolver&&) noexcept;
    MultiElementSolver& operator=(MultiElementSolver&&) noexcept;

    const ModalAxis& axis() const;
    const Quadrature& load_quadrature() const;
    const CurvedPatch& load_patch(int element) const;
    const Matrix& edge_normals(int element, int edge) const;
    double area() const;

    // Solve for arbitrary source & Neumann flux loads and Dirichlet values (matching `dirichlet` order).
    // Empty `dirichlet_values` supplies homogeneous Dirichlet data.
    MultiElementSolution solve(const std::vector<ElementLoad>& loads,
                               const ComplexVector& dirichlet_values = {}) const;

    Complex area_mean(const ComplexVector& pressure) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bspf::sem
