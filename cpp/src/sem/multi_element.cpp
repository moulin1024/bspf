// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/multi_element.hpp"

#include <Eigen/LU>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#include "../core/parallel.hpp"

namespace bspf::sem {

namespace {

using Sparse = Eigen::SparseMatrix<Complex>;

int edge_node(int n, int edge, int j) {
    switch (edge) {
        case 0: return j;
        case 1: return (n - 1) * n + j;
        case 2: return j * n;
        default: return j * n + n - 1;
    }
}

struct CondensedPatch {
    Eigen::VectorXi ids;
    std::vector<int> interior;
    std::vector<int> trace_local;
    std::vector<int> trace;
    std::vector<int> fixed;
    Eigen::PartialPivLU<ComplexMatrix> factor;
    ComplexMatrix extension;
    ComplexMatrix extension_t;
    ComplexMatrix lifting;
    ComplexMatrix load_vol_c;
    std::array<bool, 4> neumann_edge{false, false, false, false};
    std::array<std::vector<int>, 4> edge_ids;
};

}  // namespace

struct MultiElementSolver::Impl {
    ModalAxis axis;
    int assembly_order;
    int load_order;
    std::vector<int> prescribed;
    std::vector<int> trace_nodes;
    bool gauge = false;
    int trace_size = 0;
    double total_area = 0.0;
    ComplexVector measure;
    ComplexMatrix load_b_c;
    ComplexMatrix load_bt_c;
    std::vector<CurvedPatch> load_patches;
    std::vector<CondensedPatch> patches;
    Eigen::SparseLU<Sparse> trace_factor;

    Impl(int n, const std::vector<Element>& elements, const std::vector<int>& dirichlet,
         Complex k, int assembly_q, int load_q, ModalAxisOptions axis_options)
        : axis(n, axis_options),
          assembly_order(assembly_q > 0 ? assembly_q : (3 * n) / 2),
          load_order(load_q > 0 ? load_q : assembly_order),
          prescribed(dirichlet),
          gauge(k == Complex{0.0, 0.0} && dirichlet.empty()) {
        if (elements.empty() || !std::isfinite(k.real()) || !std::isfinite(k.imag()))
            throw std::invalid_argument("MultiElementSolver requires nonempty elements and finite k");

        const Eigen::Index local_size = Eigen::Index(n) * n;
        const size_t max_ids = elements.size() * static_cast<size_t>(local_size);
        std::map<std::vector<int>, int> edge_counts;
        patches.resize(elements.size());
        int global_size = 0;

        for (size_t index = 0; index < elements.size(); ++index) {
            const auto& element = elements[index];
            auto& patch = patches[index];
            if (!element.map || element.ids.size() != local_size || element.ids.minCoeff() < 0 ||
                static_cast<size_t>(element.ids.maxCoeff()) >= max_ids)
                throw std::invalid_argument("Invalid element map or node IDs");
            patch.ids = element.ids;
            std::vector<int> sorted(patch.ids.data(), patch.ids.data() + local_size);
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
                throw std::invalid_argument("Repeated node ID within element");
            global_size = std::max(global_size, sorted.back() + 1);
            for (int edge = 0; edge < 4; ++edge) {
                auto& key = patch.edge_ids[static_cast<size_t>(edge)];
                key.reserve(static_cast<size_t>(n));
                for (int j = 0; j < n; ++j) key.push_back(patch.ids[edge_node(n, edge, j)]);
                if (key.front() > key.back()) std::reverse(key.begin(), key.end());
                if (++edge_counts[key] > 2)
                    throw std::invalid_argument("More than two elements share an edge");
            }
        }

        std::vector<int> uses(static_cast<size_t>(global_size), 0);
        std::vector<int> trace_id(static_cast<size_t>(global_size), -1);
        std::vector<bool> fixed(static_cast<size_t>(global_size), false);
        for (const auto& patch : patches)
            for (const int id : patch.ids) ++uses[static_cast<size_t>(id)];
        if (std::find(uses.begin(), uses.end(), 0) != uses.end())
            throw std::invalid_argument("Global node IDs must be contiguous");
        for (const int id : prescribed) {
            if (id < 0 || id >= global_size || fixed[static_cast<size_t>(id)])
                throw std::invalid_argument("Invalid or repeated Dirichlet node ID");
            fixed[static_cast<size_t>(id)] = true;
        }
        if (gauge) fixed[0] = true;

        for (auto& patch : patches) {
            for (int loc = 0; loc < local_size; ++loc) {
                const int id = patch.ids[loc];
                const int s = loc / n;
                const int t = loc % n;
                const bool boundary = (s == 0 || s == n - 1 || t == 0 || t == n - 1);
                if (!boundary && uses[static_cast<size_t>(id)] != 1)
                    throw std::invalid_argument("An interior node cannot be shared between elements");
                if (fixed[static_cast<size_t>(id)]) {
                    patch.fixed.push_back(loc);
                } else if (boundary) {
                    patch.trace_local.push_back(loc);
                    if (trace_id[static_cast<size_t>(id)] < 0) trace_id[static_cast<size_t>(id)] = trace_size++;
                } else {
                    patch.interior.push_back(loc);
                }
            }
            for (const int loc : patch.trace_local)
                patch.trace.push_back(trace_id[static_cast<size_t>(patch.ids[loc])]);
            for (int edge = 0; edge < 4; ++edge) {
                const auto& key = patch.edge_ids[static_cast<size_t>(edge)];
                const bool dirichlet_edge =
                    !prescribed.empty() &&
                    std::all_of(key.begin(), key.end(), [&](int id) { return fixed[static_cast<size_t>(id)]; });
                patch.neumann_edge[static_cast<size_t>(edge)] = (edge_counts.at(key) == 1 && !dirichlet_edge);
            }
        }

        // Construct load patches (reused for volume/edge integration and RHS projection).
        load_patches.reserve(elements.size());
        for (size_t index = 0; index < elements.size(); ++index)
            load_patches.emplace_back(axis, elements[index].map, load_order);
        load_b_c = load_patches[0].basis_table().cast<Complex>();
        load_bt_c = load_b_c.transpose();

        // Parallel per-element assembly, interior LU factorization, and Schur complement.
        std::vector<std::vector<Eigen::Triplet<Complex>>> per_elem_triplets(elements.size());
        std::vector<ComplexMatrix> per_elem_measure(elements.size());

        core::detail::parallel_for(static_cast<Eigen::Index>(elements.size()),
                                   [&](Eigen::Index e0, Eigen::Index e1) {
            for (Eigen::Index idx = e0; idx < e1; ++idx) {
                const size_t index = static_cast<size_t>(idx);
                auto& patch = patches[index];
                const CurvedPatch& load_p = load_patches[index];

                // Assemble Helmholtz matrix at assembly_order (reuse load_p when orders match).
                ComplexMatrix h;
                if (assembly_order == load_order) {
                    h = load_p.assemble_helmholtz(k);
                } else {
                    CurvedPatch asm_p(axis, elements[index].map, assembly_order);
                    h = asm_p.assemble_helmholtz(k);
                }

                const auto& i = patch.interior;
                const auto& e = patch.trace_local;
                std::vector<int> free(i);
                free.insert(free.end(), e.begin(), e.end());
                patch.lifting = h(free, patch.fixed);
                ComplexMatrix schur = h(e, e);
                if (!i.empty()) {
                    patch.factor.compute(ComplexMatrix(h(i, i)));
                    const auto pivots = patch.factor.matrixLU().diagonal();
                    if (!pivots.allFinite() || (pivots.cwiseAbs().array() == 0.0).any())
                        throw std::runtime_error("Singular interior element block during static condensation");
                    patch.extension = patch.factor.solve(ComplexMatrix(h(i, e)));
                    patch.extension_t = patch.extension.transpose();
                    schur.noalias() -= h(e, i) * patch.extension;
                }
                patch.load_vol_c = load_p.volume_weights().cast<Complex>();

                auto& local_triplets = per_elem_triplets[index];
                local_triplets.reserve(e.size() * e.size());
                for (size_t a = 0; a < e.size(); ++a) {
                    const int row_id = trace_id[static_cast<size_t>(patch.ids[e[a]])];
                    for (size_t c = 0; c < e.size(); ++c) {
                        const int col_id = trace_id[static_cast<size_t>(patch.ids[e[c]])];
                        local_triplets.emplace_back(row_id, col_id, schur(static_cast<Eigen::Index>(a),
                                                                          static_cast<Eigen::Index>(c)));
                    }
                }
                const ComplexMatrix lb = load_p.basis_table().cast<Complex>();
                per_elem_measure[index] = lb.transpose() * load_p.volume_weights().cast<Complex>() * lb;
            }
        });

        // Deterministic merge of area, measure, and global Schur triplets.
        measure = ComplexVector::Zero(global_size);
        total_area = 0.0;
        size_t total_nnz = 0;
        for (size_t index = 0; index < elements.size(); ++index) {
            total_area += load_patches[index].area();
            total_nnz += per_elem_triplets[index].size();
            const auto& patch = patches[index];
            const auto& local_m = per_elem_measure[index];
            for (int loc = 0; loc < local_size; ++loc)
                measure[patch.ids[loc]] += local_m(loc / n, loc % n);
        }

        trace_nodes.resize(static_cast<size_t>(trace_size));
        for (int id = 0; id < global_size; ++id)
            if (trace_id[static_cast<size_t>(id)] >= 0)
                trace_nodes[static_cast<size_t>(trace_id[static_cast<size_t>(id)])] = id;

        if (trace_size > 0) {
            std::vector<Eigen::Triplet<Complex>> all_triplets;
            all_triplets.reserve(total_nnz);
            for (const auto& t : per_elem_triplets) all_triplets.insert(all_triplets.end(), t.begin(), t.end());
            Sparse schur(trace_size, trace_size);
            schur.setFromTriplets(all_triplets.begin(), all_triplets.end());
            trace_factor.compute(schur);
            if (trace_factor.info() != Eigen::Success)
                throw std::runtime_error("MultiElementSolver trace factorization failed");
        }
    }

    MultiElementSolution solve(const std::vector<ElementLoad>& loads, const ComplexVector& values) const {
        if (loads.size() != patches.size() ||
            (values.size() != 0 && values.size() != static_cast<Eigen::Index>(prescribed.size())) ||
            !values.allFinite())
            throw std::invalid_argument("Invalid MultiElementSolver source or Dirichlet data");

        MultiElementSolution out{ComplexVector::Zero(measure.size()), {0.0, 0.0}};
        for (Eigen::Index j = 0; j < values.size(); ++j)
            out.pressure[prescribed[static_cast<size_t>(j)]] = values[j];

        const int n = axis.size();
        const int q = load_order;
        std::vector<ComplexMatrix> weighted(patches.size());
        Complex total_flux{0.0, 0.0};

        for (size_t index = 0; index < patches.size(); ++index) {
            const auto& patch = patches[index];
            const auto& lp = load_patches[index];
            const auto& load = loads[index];
            auto& rhs = weighted[index];
            rhs = ComplexMatrix::Zero(q, q);
            if (load.source.size() != 0) {
                if (load.source.rows() != q || load.source.cols() != q || !load.source.allFinite())
                    throw std::invalid_argument("Element source must match load quadrature order");
                rhs = load.source.cwiseProduct(patch.load_vol_c);
                if (gauge) total_flux += rhs.sum();
            }
            for (int edge = 0; edge < 4; ++edge) {
                const auto& flux = load.flux[static_cast<size_t>(edge)];
                if (flux.size() == 0) continue;
                if (flux.size() != q || !patch.neumann_edge[static_cast<size_t>(edge)] || !flux.allFinite())
                    throw std::invalid_argument("Flux requires load samples on an exterior Neumann edge");
                total_flux += lp.integrate_edge(edge, flux);
            }
        }
        if (gauge) out.source_correction = total_flux / total_area;

        // Parallel per-element RHS assembly, lifting, and interior forward solve.
        std::vector<ComplexVector> interiors(patches.size());
        std::vector<ComplexVector> local_reduced(patches.size());

        core::detail::parallel_for(static_cast<Eigen::Index>(patches.size()),
                                   [&](Eigen::Index e0, Eigen::Index e1) {
            for (Eigen::Index idx = e0; idx < e1; ++idx) {
                const size_t index = static_cast<size_t>(idx);
                const auto& patch = patches[index];
                const auto& lp = load_patches[index];
                const auto& load = loads[index];
                ComplexMatrix rhs = weighted[index];
                if (gauge) rhs -= out.source_correction * patch.load_vol_c;

                const ComplexRowMatrix local = load_bt_c * rhs * load_b_c;
                ComplexVector assembled = Eigen::Map<const ComplexVector>(local.data(), Eigen::Index(n) * n);

                for (int edge = 0; edge < 4; ++edge) {
                    const auto& flux = load.flux[static_cast<size_t>(edge)];
                    if (flux.size() == 0) continue;
                    const ComplexVector row = lp.project_edge_flux(edge, flux);
                    for (int j = 0; j < n; ++j) assembled[edge_node(n, edge, j)] += row[j];
                }

                const bool has_dirichlet = (values.size() != 0 && !patch.fixed.empty());
                ComplexVector lifting;
                if (has_dirichlet) lifting = patch.lifting * out.pressure(patch.ids(patch.fixed));
                ComplexVector r = assembled(patch.trace_local);
                if (has_dirichlet) r -= lifting.tail(static_cast<Eigen::Index>(patch.trace.size()));
                if (!patch.interior.empty()) {
                    ComplexVector f = assembled(patch.interior);
                    if (has_dirichlet) f -= lifting.head(static_cast<Eigen::Index>(patch.interior.size()));
                    interiors[index] = patch.factor.solve(f);
                    // Complex-symmetric Helmholtz operator => Schur reduction uses unconjugated transpose.
                    r.noalias() -= patch.extension_t * f;
                }
                local_reduced[index] = std::move(r);
            }
        });

        // Deterministic scatter to trace RHS and sparse direct solve.
        ComplexVector reduced = ComplexVector::Zero(trace_size);
        for (size_t index = 0; index < patches.size(); ++index) {
            const auto& patch = patches[index];
            const auto& r = local_reduced[index];
            for (size_t j = 0; j < patch.trace.size(); ++j)
                reduced[patch.trace[j]] += r[static_cast<Eigen::Index>(j)];
        }

        ComplexVector trace;
        if (trace_size > 0) {
            trace = trace_factor.solve(reduced);
            out.pressure(trace_nodes) = trace;
        }

        // Parallel per-element interior back-substitution (interior nodes are disjoint across elements).
        core::detail::parallel_for(static_cast<Eigen::Index>(patches.size()),
                                   [&](Eigen::Index e0, Eigen::Index e1) {
            for (Eigen::Index idx = e0; idx < e1; ++idx) {
                const size_t index = static_cast<size_t>(idx);
                const auto& patch = patches[index];
                if (!patch.interior.empty()) {
                    const ComplexVector u_int = interiors[index] - patch.extension * trace(patch.trace);
                    for (size_t j = 0; j < patch.interior.size(); ++j)
                        out.pressure[patch.ids[patch.interior[j]]] = u_int[static_cast<Eigen::Index>(j)];
                }
            }
        });

        if (!out.pressure.allFinite())
            throw std::runtime_error("MultiElementSolver produced non-finite pressure");
        return out;
    }
};

MultiElementSolver::MultiElementSolver(int n, const std::vector<Element>& elements,
                                       const std::vector<int>& dirichlet, Complex k,
                                       int assembly_order, int load_order,
                                       ModalAxisOptions axis_options)
    : impl_(std::make_unique<Impl>(n, elements, dirichlet, k, assembly_order, load_order, axis_options)) {}

MultiElementSolver::~MultiElementSolver() = default;
MultiElementSolver::MultiElementSolver(MultiElementSolver&&) noexcept = default;
MultiElementSolver& MultiElementSolver::operator=(MultiElementSolver&&) noexcept = default;

const ModalAxis& MultiElementSolver::axis() const { return impl_->axis; }
const Quadrature& MultiElementSolver::load_quadrature() const { return impl_->load_patches[0].quadrature(); }

const CurvedPatch& MultiElementSolver::load_patch(int element) const {
    return impl_->load_patches.at(static_cast<size_t>(element));
}

const Matrix& MultiElementSolver::edge_normals(int element, int edge) const {
    const auto& patch = impl_->patches.at(static_cast<size_t>(element));
    if (edge < 0 || edge >= 4) throw std::out_of_range("Expected edge in [0, 4)");
    if (!patch.neumann_edge[static_cast<size_t>(edge)]) {
        static const Matrix empty(0, 2);
        return empty;
    }
    return impl_->load_patches.at(static_cast<size_t>(element)).edge_normals(edge);
}

double MultiElementSolver::area() const { return impl_->total_area; }

MultiElementSolution MultiElementSolver::solve(const std::vector<ElementLoad>& loads,
                                               const ComplexVector& dirichlet_values) const {
    return impl_->solve(loads, dirichlet_values);
}

Complex MultiElementSolver::area_mean(const ComplexVector& pressure) const {
    if (pressure.size() != impl_->measure.size())
        throw std::invalid_argument("Pressure must contain one entry per global node");
    return impl_->measure.dot(pressure) / impl_->total_area;
}

}  // namespace bspf::sem
