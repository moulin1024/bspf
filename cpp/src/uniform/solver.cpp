// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace bspf::uniform {

namespace {

using Index = Eigen::Index;

std::vector<core::Eigen1D> build_axis_eigs(const Grid& grid) {
    const int dim = grid.dimension();
    std::vector<core::Eigen1D> axes;
    axes.reserve(static_cast<size_t>(dim));
    for (int a = 0; a < dim; ++a) axes.push_back(grid.galerkin(a).interior_eigen());
    return axes;
}

}  // namespace

DirichletHelmholtzSolver::DirichletHelmholtzSolver(const Grid& grid)
    : grid_(grid), diag_(build_axis_eigs(grid_)) {}

void DirichletHelmholtzSolver::solve_into(const FieldView& rhs, std::span<double> output,
                                          double alpha, double beta, const FieldView* boundary) const {
    const int dim = grid_.dimension();
    const Shape gshape = grid_.shape();
    bool ok = rhs.shape.size() >= static_cast<size_t>(dim);
    for (int a = 0; ok && a < dim; ++a) ok = rhs.shape[a] == gshape[a];
    if (!ok) throw std::invalid_argument("rhs leading spatial shape does not match grid");
    if (!std::isfinite(alpha) || alpha < 0.0 || !std::isfinite(beta) || !(beta > 0.0))
        throw std::invalid_argument("Helmholtz solver requires finite alpha >= 0 and beta > 0");
    const Index total = element_count(rhs.shape);
    if (output.size() != static_cast<size_t>(total)) throw std::invalid_argument("wrong output size");
    if (boundary && boundary->shape != rhs.shape)
        throw std::invalid_argument("boundary must have the same shape as rhs");
    if (total == 0) return;

    const Index batch = total / element_count(gshape);
    Shape inner_shape = rhs.shape;
    for (int a = 0; a < dim; ++a) inner_shape[a] -= 2;
    const Index inner_total = element_count(inner_shape);

    auto for_interior_runs = [&](auto&& fn) {
        const Index run = (rhs.shape[dim - 1] - 2) * batch;
        Index runs = 1;
        for (int a = 0; a + 1 < dim; ++a) runs *= rhs.shape[a] - 2;
        for (Index c = 0; c < runs; ++c) {
            Index full = 0, inner = 0, rem = c;
            for (int a = dim - 2; a >= 0; --a) {
                const Index i = rem % (rhs.shape[a] - 2) + 1;
                rem /= rhs.shape[a] - 2;
                Index fs = batch, is = batch;
                for (int b2 = a + 1; b2 < dim; ++b2) {
                    fs *= rhs.shape[b2];
                    is *= rhs.shape[b2] - 2;
                }
                full += i * fs;
                inner += (i - 1) * is;
            }
            fn(full + batch, inner, run);
        }
    };

    auto extend_all = [&](const FieldView& v) -> Field {
        Field cur;
        for (int a = 0; a < dim; ++a) {
            const FieldView src = (a == 0) ? v : cur.view();
            const Matrix& e = grid_.galerkin(a).wall_extension();
            const Index n = src.shape[a];
            Index before = 1, after = 1;
            for (int i = 0; i < a; ++i) before *= src.shape[i];
            for (size_t i = static_cast<size_t>(a + 1); i < src.shape.size(); ++i) after *= src.shape[i];
            Field next;
            next.shape = src.shape;
            next.shape[a] = n - 2;
            next.data.resize(static_cast<size_t>(element_count(next.shape)));
            const double* e0 = e.col(0).data();
            const double* e1 = e.col(1).data();
            for (Index l = 0; l < before; ++l) {
                const double* sptr = src.data + l * n * after;
                double* dptr = next.data.data() + l * (n - 2) * after;
                if (after == 1) {
                    const double first = sptr[0], last = sptr[n - 1];
                    for (Index i = 0; i < n - 2; ++i) dptr[i] = sptr[i + 1] + e0[i] * first + e1[i] * last;
                } else {
                    const double* first = sptr;
                    const double* last = sptr + (n - 1) * after;
                    for (Index i = 0; i < n - 2; ++i) {
                        const double c0 = e0[i], c1 = e1[i];
                        const double* row = sptr + (i + 1) * after;
                        double* o = dptr + i * after;
                        for (Index t = 0; t < after; ++t) o[t] = row[t] + c0 * first[t] + c1 * last[t];
                    }
                }
            }
            cur = std::move(next);
        }
        return cur;
    };

    // Exact Galerkin weak form:
    //   (alpha I - beta sum_a W_{a,II}) u_I = (E f)_I - alpha (E u_B)_I + beta (Delta_weak u_B)_{w=0}.
    Field rhs_ext = extend_all(rhs);
    if (boundary) {
        Field walls{rhs.shape, std::vector<double>(boundary->data, boundary->data + total)};
        for_interior_runs([&](Index full, Index, Index run) {
            std::fill_n(walls.data.data() + full, run, 0.0);
        });
        if (alpha != 0.0) {
            const Field walls_ext = extend_all(walls.view());
            for (size_t i = 0; i < rhs_ext.data.size(); ++i) rhs_ext.data[i] -= alpha * walls_ext.data[i];
        }
        const Field lift = grid_.weak_laplacian(walls.view());
        for_interior_runs([&](Index full, Index inner, Index run) {
            for (Index k = 0; k < run; ++k)
                rhs_ext.data[static_cast<size_t>(inner + k)] += beta * lift.data[static_cast<size_t>(full + k)];
        });
    }

    std::vector<double> sol_inner(static_cast<size_t>(inner_total));
    diag_.solve_into(rhs_ext.data.data(), sol_inner.data(), alpha, beta, batch);

    if (boundary) {
        if (output.data() != boundary->data) std::copy_n(boundary->data, total, output.data());
    } else {
        std::fill(output.begin(), output.end(), 0.0);
    }
    for_interior_runs([&](Index full, Index inner, Index run) {
        std::copy_n(sol_inner.data() + inner, run, output.data() + full);
    });
}

Field DirichletHelmholtzSolver::solve(const FieldView& rhs, double alpha, double beta,
                                      const FieldView* boundary) const {
    Field out{rhs.shape, std::vector<double>(static_cast<size_t>(element_count(rhs.shape)))};
    solve_into(rhs, out.data, alpha, beta, boundary);
    return out;
}

}  // namespace bspf::uniform
