// SPDX-License-Identifier: GPL-3.0-or-later
// Lightweight conforming multi-element curved 2D mesh for matrix-free high-order
// BSPF operators and Low-Order Refined (LOR) Q1-on-GLL sparse CSR assembly
// (directly consumable by HYPRE BoomerAMG, PETSc, SuiteSparse CHOLMOD, or Eigen).
#pragma once

#include <array>
#include <vector>

#include "bspf/sem/patch.hpp"

namespace bspf::sem {

struct Element {
    Map2D map;
    // Global node IDs ids[i * n + j] for (s_i, t_j). Share IDs on conforming edges and corners.
    Eigen::VectorXi ids;
};

// Standard 0-based sorted Compressed Sparse Row matrix (ready for HYPRE/PETSc/CHOLMOD).
struct CSRMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_ptr;    // size rows + 1
    std::vector<int> col_idx;    // sorted ascending within each row
    std::vector<double> values;  // matching col_idx

    int nnz() const { return static_cast<int>(values.size()); }
};

class ConformingMesh {
public:
    // Build a conforming mesh of curved elements with order `n` per direction.
    // `dirichlet` lists global node IDs eliminated from the free-DOF vector
    // (for pure-Neumann Poisson, include a gauge node such as {0}; for screened
    // Helmholtz alpha > 0 with pure Neumann walls, pass {}).
    // quad_order == 0 selects 3 * n / 2.
    ConformingMesh(int n, const std::vector<Element>& elements,
                   const std::vector<int>& dirichlet, int quad_order = 0,
                   ModalAxisOptions axis_options = {NodeStrategy::GLL, 1.5});

    int order() const { return axis_.size(); }
    int element_count() const { return static_cast<int>(elements_.size()); }
    int global_size() const { return global_size_; }
    int free_size() const { return static_cast<int>(free_nodes_.size()); }
    double area() const { return total_area_; }

    const ModalAxis& axis() const { return axis_; }
    const Element& element(int e) const { return elements_.at(static_cast<size_t>(e)); }
    const CurvedPatch& patch(int e) const { return patches_.at(static_cast<size_t>(e)); }
    const std::vector<int>& free_nodes() const { return free_nodes_; }
    const std::vector<int>& dirichlet_nodes() const { return dirichlet_nodes_; }
    const std::vector<int>& global_to_free() const { return global_to_free_; }

    // Exterior Neumann edge normals at quadrature points (empty if interior or Dirichlet edge).
    const Matrix& edge_normals(int element, int edge) const;

    // Matrix-free global operator y = (alpha * M + beta * K) x on the full or free DOF space.
    // Computed sum-factorized per element in parallel via bspf::core::detail::parallel_for.
    Vector apply_full(const Vector& u_full, double alpha = 0.0, double beta = 1.0) const;
    Vector apply_free(const Vector& x_free, double alpha = 0.0, double beta = 1.0) const;
    void apply_free_into(const double* x_free, double* y_free, double alpha = 0.0, double beta = 1.0) const;

    // Assemble free-DOF weak-form RHS from per-element quadrature sources, optional exterior
    // Neumann fluxes, and optional Dirichlet values (ordered as `dirichlet_nodes()`).
    Vector assemble_rhs_free(const std::vector<Matrix>& sources,
                             const std::vector<std::array<Vector, 4>>& fluxes = {},
                             const Vector& dirichlet_values = {},
                             double alpha = 0.0, double beta = 1.0) const;

    // Scatter free-DOF solution + Dirichlet boundary values into a full global nodal vector.
    Vector lift_solution(const Vector& u_free, const Vector& dirichlet_values = {}) const;

    // Physical area-weighted average over the domain.
    double area_mean(const Vector& u_full) const;

    // Assemble the Low-Order Refined (LOR) Q1-on-GLL sparse SPD matrix on the free-DOF space
    // for (alpha * M_LOR + beta * K_LOR). Spectrally equivalent to the high-order BSPF operator
    // with O(1) condition number independent of n, and ~9 nonzeros per row for HYPRE BoomerAMG.
    CSRMatrix assemble_lor_csr(double alpha = 0.0, double beta = 1.0) const;

private:
    ModalAxis axis_;
    std::vector<Element> elements_;
    std::vector<CurvedPatch> patches_;
    int global_size_ = 0;
    double total_area_ = 0.0;
    Vector measure_;
    std::vector<int> dirichlet_nodes_;
    std::vector<int> free_nodes_;
    std::vector<int> global_to_free_;
    std::vector<std::array<bool, 4>> neumann_edges_;
};

}  // namespace bspf::sem
