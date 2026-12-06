// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/mesh.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#include "../core/parallel.hpp"

namespace bspf::sem {

namespace {

int edge_node(int n, int edge, int j) {
    switch (edge) {
        case 0: return j;
        case 1: return (n - 1) * n + j;
        case 2: return j * n;
        default: return j * n + n - 1;
    }
}

}  // namespace

ConformingMesh::ConformingMesh(int n, const std::vector<Element>& elements,
                               const std::vector<int>& dirichlet, int quad_order,
                               ModalAxisOptions axis_options)
    : axis_(n, axis_options), elements_(elements), dirichlet_nodes_(dirichlet) {
    if (elements_.empty()) throw std::invalid_argument("ConformingMesh requires at least one element");
    const Eigen::Index local_size = Eigen::Index(n) * n;
    const size_t max_ids = elements_.size() * static_cast<size_t>(local_size);

    std::map<std::vector<int>, int> edge_counts;
    std::vector<std::array<std::vector<int>, 4>> edge_keys(elements_.size());

    for (size_t e = 0; e < elements_.size(); ++e) {
        const auto& elem = elements_[e];
        if (!elem.map || elem.ids.size() != local_size || elem.ids.minCoeff() < 0 ||
            static_cast<size_t>(elem.ids.maxCoeff()) >= max_ids)
            throw std::invalid_argument("Invalid element map or global node IDs");
        std::vector<int> sorted(elem.ids.data(), elem.ids.data() + local_size);
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("Repeated node ID within element");
        global_size_ = std::max(global_size_, sorted.back() + 1);
        for (int edge = 0; edge < 4; ++edge) {
            auto& key = edge_keys[e][static_cast<size_t>(edge)];
            key.reserve(static_cast<size_t>(n));
            for (int j = 0; j < n; ++j) key.push_back(elem.ids[edge_node(n, edge, j)]);
            if (key.front() > key.back()) std::reverse(key.begin(), key.end());
            if (++edge_counts[key] > 2)
                throw std::invalid_argument("More than two elements share an edge");
        }
    }

    std::vector<int> uses(static_cast<size_t>(global_size_), 0);
    for (const auto& elem : elements_)
        for (int id : elem.ids) ++uses[static_cast<size_t>(id)];
    if (std::find(uses.begin(), uses.end(), 0) != uses.end())
        throw std::invalid_argument("Global node IDs must be contiguous");

    for (const auto& elem : elements_) {
        for (int loc = 0; loc < local_size; ++loc) {
            const int s = loc / n, t = loc % n;
            const bool boundary = (s == 0 || s == n - 1 || t == 0 || t == n - 1);
            if (!boundary && uses[static_cast<size_t>(elem.ids[loc])] != 1)
                throw std::invalid_argument("An interior node cannot be shared between elements");
        }
    }

    std::vector<bool> fixed(static_cast<size_t>(global_size_), false);
    for (int id : dirichlet_nodes_) {
        if (id < 0 || id >= global_size_ || fixed[static_cast<size_t>(id)])
            throw std::invalid_argument("Invalid or repeated Dirichlet node ID");
        fixed[static_cast<size_t>(id)] = true;
    }

    global_to_free_.assign(static_cast<size_t>(global_size_), -1);
    free_nodes_.reserve(static_cast<size_t>(global_size_) - dirichlet_nodes_.size());
    for (int id = 0; id < global_size_; ++id) {
        if (!fixed[static_cast<size_t>(id)]) {
            global_to_free_[static_cast<size_t>(id)] = static_cast<int>(free_nodes_.size());
            free_nodes_.push_back(id);
        }
    }

    neumann_edges_.resize(elements_.size());
    for (size_t e = 0; e < elements_.size(); ++e) {
        for (int edge = 0; edge < 4; ++edge) {
            const auto& key = edge_keys[e][static_cast<size_t>(edge)];
            const bool dir_edge =
                !dirichlet_nodes_.empty() &&
                std::all_of(key.begin(), key.end(), [&](int id) { return fixed[static_cast<size_t>(id)]; });
            neumann_edges_[e][static_cast<size_t>(edge)] = (edge_counts.at(key) == 1 && !dir_edge);
        }
    }

    // Build CurvedPatch per element (validated & precomputed).
    patches_.reserve(elements_.size());
    for (size_t e = 0; e < elements_.size(); ++e)
        patches_.emplace_back(axis_, elements_[e].map, quad_order);

    measure_ = Vector::Zero(global_size_);
    total_area_ = 0.0;
    for (size_t e = 0; e < elements_.size(); ++e) {
        total_area_ += patches_[e].area();
        const Matrix& b = patches_[e].basis_table();
        const Matrix local_m = b.transpose() * patches_[e].volume_weights() * b;
        const auto& ids = elements_[e].ids;
        for (int loc = 0; loc < local_size; ++loc) measure_[ids[loc]] += local_m(loc / n, loc % n);
    }
}

const Matrix& ConformingMesh::edge_normals(int element, int edge) const {
    if (edge < 0 || edge >= 4) throw std::out_of_range("Expected edge index in [0, 4)");
    if (!neumann_edges_.at(static_cast<size_t>(element))[static_cast<size_t>(edge)]) {
        static const Matrix empty(0, 2);
        return empty;
    }
    return patches_.at(static_cast<size_t>(element)).edge_normals(edge);
}

Vector ConformingMesh::apply_full(const Vector& u_full, double alpha, double beta) const {
    if (u_full.size() != global_size_)
        throw std::invalid_argument("apply_full expects vector of length global_size()");
    const int n = order();
    std::vector<Matrix> elem_out(elements_.size());

    core::detail::parallel_for(static_cast<Eigen::Index>(elements_.size()),
                               [&](Eigen::Index e0, Eigen::Index e1) {
        for (Eigen::Index idx = e0; idx < e1; ++idx) {
            const size_t e = static_cast<size_t>(idx);
            const auto& ids = elements_[e].ids;
            Matrix u_loc(n, n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) u_loc(i, j) = u_full[ids[i * n + j]];
            Matrix res = Matrix::Zero(n, n);
            if (beta != 0.0) res.noalias() += beta * patches_[e].apply_stiffness(u_loc);
            if (alpha != 0.0) res.noalias() += alpha * patches_[e].apply_mass(u_loc);
            elem_out[e] = std::move(res);
        }
    });

    Vector y = Vector::Zero(global_size_);
    for (size_t e = 0; e < elements_.size(); ++e) {
        const auto& ids = elements_[e].ids;
        const Matrix& loc = elem_out[e];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) y[ids[i * n + j]] += loc(i, j);
    }
    return y;
}

void ConformingMesh::apply_free_into(const double* x_free, double* y_free, double alpha, double beta) const {
    const int nf = free_size();
    Vector u_full = Vector::Zero(global_size_);
    for (int i = 0; i < nf; ++i) u_full[free_nodes_[static_cast<size_t>(i)]] = x_free[i];
    const Vector y_full = apply_full(u_full, alpha, beta);
    for (int i = 0; i < nf; ++i) y_free[i] = y_full[free_nodes_[static_cast<size_t>(i)]];
}

Vector ConformingMesh::apply_free(const Vector& x_free, double alpha, double beta) const {
    if (x_free.size() != free_size())
        throw std::invalid_argument("apply_free expects vector of length free_size()");
    Vector y(free_size());
    apply_free_into(x_free.data(), y.data(), alpha, beta);
    return y;
}

Vector ConformingMesh::assemble_rhs_free(const std::vector<Matrix>& sources,
                                         const std::vector<std::array<Vector, 4>>& fluxes,
                                         const Vector& dirichlet_values,
                                         double alpha, double beta) const {
    if (!sources.empty() && sources.size() != elements_.size())
        throw std::invalid_argument("sources size must be empty or match element_count()");
    if (!fluxes.empty() && fluxes.size() != elements_.size())
        throw std::invalid_argument("fluxes size must be empty or match element_count()");
    if (dirichlet_values.size() != 0 && dirichlet_values.size() != static_cast<Eigen::Index>(dirichlet_nodes_.size()))
        throw std::invalid_argument("dirichlet_values size must match dirichlet_nodes()");

    const int n = order();
    Vector rhs_full = Vector::Zero(global_size_);
    for (size_t e = 0; e < elements_.size(); ++e) {
        const auto& ids = elements_[e].ids;
        const auto& p = patches_[e];
        if (!sources.empty() && sources[e].size() != 0) {
            const Matrix loc = p.project_rhs(sources[e]);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) rhs_full[ids[i * n + j]] += loc(i, j);
        }
        if (!fluxes.empty()) {
            for (int edge = 0; edge < 4; ++edge) {
                const Vector& fl = fluxes[e][static_cast<size_t>(edge)];
                if (fl.size() == 0) continue;
                if (!neumann_edges_[e][static_cast<size_t>(edge)])
                    throw std::invalid_argument("Flux supplied on a non-Neumann edge");
                const Vector row = p.project_edge_flux(edge, fl);
                for (int j = 0; j < n; ++j) rhs_full[ids[edge_node(n, edge, j)]] += beta * row[j];
            }
        }
    }

    if (dirichlet_values.size() != 0) {
        Vector u_bdy = Vector::Zero(global_size_);
        for (size_t k = 0; k < dirichlet_nodes_.size(); ++k)
            u_bdy[dirichlet_nodes_[k]] = dirichlet_values[static_cast<Eigen::Index>(k)];
        rhs_full -= apply_full(u_bdy, alpha, beta);
    }

    Vector rhs_free(free_size());
    for (int i = 0; i < free_size(); ++i) rhs_free[i] = rhs_full[free_nodes_[static_cast<size_t>(i)]];
    return rhs_free;
}

Vector ConformingMesh::lift_solution(const Vector& u_free, const Vector& dirichlet_values) const {
    if (u_free.size() != free_size())
        throw std::invalid_argument("lift_solution expects vector of length free_size()");
    if (dirichlet_values.size() != 0 && dirichlet_values.size() != static_cast<Eigen::Index>(dirichlet_nodes_.size()))
        throw std::invalid_argument("dirichlet_values size must match dirichlet_nodes()");
    Vector u = Vector::Zero(global_size_);
    for (int i = 0; i < free_size(); ++i) u[free_nodes_[static_cast<size_t>(i)]] = u_free[i];
    for (size_t k = 0; k < dirichlet_nodes_.size(); ++k)
        if (dirichlet_values.size() != 0) u[dirichlet_nodes_[k]] = dirichlet_values[static_cast<Eigen::Index>(k)];
    return u;
}

double ConformingMesh::area_mean(const Vector& u_full) const {
    if (u_full.size() != global_size_)
        throw std::invalid_argument("area_mean expects vector of length global_size()");
    return measure_.dot(u_full) / total_area_;
}

CSRMatrix ConformingMesh::assemble_lor_csr(double alpha, double beta) const {
    const int n = order();
    const int nf = free_size();
    const Vector& nodes = axis_.nodes();

    // 2x2 Gauss-Legendre points on [0, 1] for exact isoparametric Q1 sub-quad integration.
    const double g0 = 0.5 - 0.5 / std::sqrt(3.0);
    const double g1 = 0.5 + 0.5 / std::sqrt(3.0);
    const double gp[2] = {g0, g1};

    using Triplet = Eigen::Triplet<double>;
    std::vector<std::vector<Triplet>> per_elem(elements_.size());

    core::detail::parallel_for(static_cast<Eigen::Index>(elements_.size()),
                               [&](Eigen::Index e0, Eigen::Index e1) {
        for (Eigen::Index idx = e0; idx < e1; ++idx) {
            const size_t e = static_cast<size_t>(idx);
            const auto& elem = elements_[e];
            // Precompute physical coordinates of the n x n GLL vertices on element e.
            std::vector<Point> pts(static_cast<size_t>(n * n));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    pts[static_cast<size_t>(i * n + j)] = elem.map(nodes[i], nodes[j]).position;

            auto& trips = per_elem[e];
            trips.reserve(static_cast<size_t>((n - 1) * (n - 1) * 16));

            for (int i = 0; i < n - 1; ++i) {
                for (int j = 0; j < n - 1; ++j) {
                    const int loc_idx[4] = {
                        i * n + j,
                        (i + 1) * n + j,
                        i * n + (j + 1),
                        (i + 1) * n + (j + 1),
                    };
                    const int fid[4] = {
                        global_to_free_[static_cast<size_t>(elem.ids[loc_idx[0]])],
                        global_to_free_[static_cast<size_t>(elem.ids[loc_idx[1]])],
                        global_to_free_[static_cast<size_t>(elem.ids[loc_idx[2]])],
                        global_to_free_[static_cast<size_t>(elem.ids[loc_idx[3]])],
                    };
                    if (fid[0] < 0 && fid[1] < 0 && fid[2] < 0 && fid[3] < 0) continue;

                    const Point P[4] = {
                        pts[static_cast<size_t>(loc_idx[0])],
                        pts[static_cast<size_t>(loc_idx[1])],
                        pts[static_cast<size_t>(loc_idx[2])],
                        pts[static_cast<size_t>(loc_idx[3])],
                    };

                    double A[4][4] = {};
                    for (int qi = 0; qi < 2; ++qi) {
                        const double xi = gp[qi];
                        for (int qj = 0; qj < 2; ++qj) {
                            const double eta = gp[qj];
                            const double N[4] = {
                                (1.0 - xi) * (1.0 - eta),
                                xi * (1.0 - eta),
                                (1.0 - xi) * eta,
                                xi * eta,
                            };
                            const double dN_xi[4] = {-(1.0 - eta), (1.0 - eta), -eta, eta};
                            const double dN_eta[4] = {-(1.0 - xi), -xi, (1.0 - xi), xi};

                            Point j_xi = Point::Zero(), j_eta = Point::Zero();
                            for (int a = 0; a < 4; ++a) {
                                j_xi += dN_xi[a] * P[a];
                                j_eta += dN_eta[a] * P[a];
                            }
                            const double det = j_xi.x() * j_eta.y() - j_xi.y() * j_eta.x();
                            if (!(det > 0.0) || !std::isfinite(det))
                                throw std::runtime_error("Non-positive Q1 LOR sub-cell Jacobian");
                            const double inv_det = 1.0 / det;
                            double dN_x[4], dN_y[4];
                            for (int a = 0; a < 4; ++a) {
                                dN_x[a] = (j_eta.y() * dN_xi[a] - j_xi.y() * dN_eta[a]) * inv_det;
                                dN_y[a] = (j_xi.x() * dN_eta[a] - j_eta.x() * dN_xi[a]) * inv_det;
                            }
                            const double w = 0.25 * det;
                            for (int a = 0; a < 4; ++a) {
                                for (int b = 0; b < 4; ++b) {
                                    A[a][b] += w * (beta * (dN_x[a] * dN_x[b] + dN_y[a] * dN_y[b]) +
                                                    alpha * N[a] * N[b]);
                                }
                            }
                        }
                    }

                    for (int a = 0; a < 4; ++a) {
                        if (fid[a] < 0) continue;
                        for (int b = 0; b < 4; ++b) {
                            if (fid[b] < 0) continue;
                            trips.emplace_back(fid[a], fid[b], A[a][b]);
                        }
                    }
                }
            }
        }
    });

    size_t total_trips = 0;
    for (const auto& t : per_elem) total_trips += t.size();
    std::vector<Triplet> all;
    all.reserve(total_trips);
    for (const auto& t : per_elem) all.insert(all.end(), t.begin(), t.end());

    Eigen::SparseMatrix<double, Eigen::RowMajor> mat(nf, nf);
    mat.setFromTriplets(all.begin(), all.end());
    mat.makeCompressed();

    CSRMatrix csr;
    csr.rows = nf;
    csr.cols = nf;
    csr.row_ptr.assign(mat.outerIndexPtr(), mat.outerIndexPtr() + nf + 1);
    csr.col_idx.assign(mat.innerIndexPtr(), mat.innerIndexPtr() + mat.nonZeros());
    csr.values.assign(mat.valuePtr(), mat.valuePtr() + mat.nonZeros());
    return csr;
}

}  // namespace bspf::sem
