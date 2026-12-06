// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "parallel.hpp"

namespace bspf {

namespace {

using Index = Eigen::Index;
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

#ifdef BSPF_HAVE_CBLAS
extern "C" void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a,
                            int lda, const double* b, int ldb, double beta, double* c, int ldc);
#endif

// Apply square matrix M (n, n) along `axis` of C-ordered tensor `in` -> `out`.
void transform_axis(const RowMatrix& M, const double* in, double* out, const Shape& shape, int axis) {
    const Index n = shape[axis];
    Index before = 1, after = 1;
    for (int i = 0; i < axis; ++i) before *= shape[i];
    for (size_t i = static_cast<size_t>(axis + 1); i < shape.size(); ++i) after *= shape[i];
    if (before == 0 || n == 0 || after == 0) return;

    const Index volume = before * n * after;
    constexpr Index parallel_threshold = 32768;

    if (after == 1) {
        // Row-major (before, n) * M^T -> (before, n).
        auto run_rows = [&](Index r0, Index r1) {
            const Index rows = r1 - r0;
            const double* src = in + r0 * n;
            double* dst = out + r0 * n;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 112, static_cast<int>(rows), static_cast<int>(n), static_cast<int>(n), 1.0,
                        src, static_cast<int>(n), M.data(), static_cast<int>(n), 0.0, dst, static_cast<int>(n));
#else
            Eigen::Map<const RowMatrix> X(src, rows, n);
            Eigen::Map<RowMatrix> Y(dst, rows, n);
            Y.noalias() = X * M.transpose();
#endif
        };
        if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_rows);
        else run_rows(0, before);
        return;
    }

    if (before == 1) {
        // One slab (n, after): partition columns across threads when large.
        constexpr Index col_block = 64;
        const Index num_blocks = (after + col_block - 1) / col_block;
        auto run_cols = [&](Index b0, Index b1) {
            const Index c0 = b0 * col_block;
            const Index cols = std::min(after, b1 * col_block) - c0;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 111, static_cast<int>(n), static_cast<int>(cols), static_cast<int>(n), 1.0,
                        M.data(), static_cast<int>(n), in + c0, static_cast<int>(after), 0.0,
                        out + c0, static_cast<int>(after));
#else
            using Stride = Eigen::OuterStride<>;
            Eigen::Map<const RowMatrix, 0, Stride> X(in + c0, n, cols, Stride(after));
            Eigen::Map<RowMatrix, 0, Stride> Y(out + c0, n, cols, Stride(after));
            Y.noalias() = M * X;
#endif
        };
        if (volume >= parallel_threshold && num_blocks > 1) detail::parallel_for(num_blocks, run_cols);
        else run_cols(0, num_blocks);
        return;
    }

    auto run_slabs = [&](Index s0, Index s1) {
        for (Index s = s0; s < s1; ++s) {
            const double* src = in + s * n * after;
            double* dst = out + s * n * after;
#ifdef BSPF_HAVE_CBLAS
            cblas_dgemm(101, 111, 111, static_cast<int>(n), static_cast<int>(after), static_cast<int>(n), 1.0,
                        M.data(), static_cast<int>(n), src, static_cast<int>(after), 0.0, dst, static_cast<int>(after));
#else
            Eigen::Map<const RowMatrix> X(src, n, after);
            Eigen::Map<RowMatrix> Y(dst, n, after);
            Y.noalias() = M * X;
#endif
        }
    };
    if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_slabs);
    else run_slabs(0, before);
}

}  // namespace

DirichletHelmholtzSolver::DirichletHelmholtzSolver(const Grid& grid) : grid_(grid) {
    const int dim = grid_.dimension();
    evals_.resize(static_cast<size_t>(dim));
    V_.resize(static_cast<size_t>(dim));
    V_inv_.resize(static_cast<size_t>(dim));
    for (int a = 0; a < dim; ++a) {
        Matrix V_col, V_inv_col;
        grid_.galerkin(a).interior_eigen(evals_[static_cast<size_t>(a)], V_col, V_inv_col);
        V_[static_cast<size_t>(a)] = V_col;
        V_inv_[static_cast<size_t>(a)] = V_inv_col;
    }
}

const Vector& DirichletHelmholtzSolver::eigenvalues(int axis) const {
    if (axis < 0 || axis >= dimension()) throw std::invalid_argument("axis out of range");
    return evals_[static_cast<size_t>(axis)];
}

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
                for (int b2 = a + 1; b2 < dim; ++b2) { fs *= rhs.shape[b2]; is *= rhs.shape[b2] - 2; }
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
    //   M_II (alpha u - f)_I + M_IB (alpha u - f)_B = -beta (K_II u_I + K_IB u_B)
    // Dividing by M_II gives:
    //   (alpha I - beta sum_a W_{a,II}) u_I = (E f)_I - alpha (E u_B)_I + beta (Delta_weak u_B)_{w=0}.
    Field rhs_ext = extend_all(rhs);
    std::vector<double> buf_a = std::move(rhs_ext.data);
    std::vector<double> buf_b(static_cast<size_t>(inner_total));

    if (boundary) {
        Field walls{rhs.shape, std::vector<double>(boundary->data, boundary->data + total)};
        for_interior_runs([&](Index full, Index, Index run) {
            std::fill_n(walls.data.data() + full, run, 0.0);
        });
        if (alpha != 0.0) {
            const Field walls_ext = extend_all(walls.view());
            for (size_t i = 0; i < buf_a.size(); ++i) buf_a[i] -= alpha * walls_ext.data[i];
        }
        const Field lift = grid_.weak_laplacian(walls.view());
        for_interior_runs([&](Index full, Index inner, Index run) {
            for (Index k = 0; k < run; ++k)
                buf_a[static_cast<size_t>(inner + k)] += beta * lift.data[static_cast<size_t>(full + k)];
        });
    }

    // Forward modal transform: apply V_inv[a] along every spatial axis.
    double* cur = buf_a.data();
    double* tmp = buf_b.data();
    for (int a = 0; a < dim; ++a) {
        transform_axis(V_inv_[static_cast<size_t>(a)], cur, tmp, inner_shape, a);
        std::swap(cur, tmp);
    }

    // Spectral division by (alpha - beta * sum_a lambda_a(i_a)).
    const Index outer_n = inner_shape[0];
    const Index outer_stride = inner_total / outer_n;
    auto divide_range = [&](Index i0_begin, Index i0_end) {
        if (dim == 1) {
            for (Index i0 = i0_begin; i0 < i0_end; ++i0) {
                const double inv_d = 1.0 / (alpha - beta * evals_[0](i0));
                double* p = cur + i0 * batch;
                for (Index k = 0; k < batch; ++k) p[k] *= inv_d;
            }
        } else if (dim == 2) {
            const Index n1 = inner_shape[1];
            for (Index i0 = i0_begin; i0 < i0_end; ++i0) {
                const double base0 = alpha - beta * evals_[0](i0);
                for (Index i1 = 0; i1 < n1; ++i1) {
                    const double inv_d = 1.0 / (base0 - beta * evals_[1](i1));
                    double* p = cur + (i0 * n1 + i1) * batch;
                    for (Index k = 0; k < batch; ++k) p[k] *= inv_d;
                }
            }
        } else if (dim == 3) {
            const Index n1 = inner_shape[1], n2 = inner_shape[2];
            for (Index i0 = i0_begin; i0 < i0_end; ++i0) {
                const double base0 = alpha - beta * evals_[0](i0);
                for (Index i1 = 0; i1 < n1; ++i1) {
                    const double base1 = base0 - beta * evals_[1](i1);
                    for (Index i2 = 0; i2 < n2; ++i2) {
                        const double inv_d = 1.0 / (base1 - beta * evals_[2](i2));
                        double* p = cur + ((i0 * n1 + i1) * n2 + i2) * batch;
                        for (Index k = 0; k < batch; ++k) p[k] *= inv_d;
                    }
                }
            }
        } else {
            const Index n1 = inner_shape[1], n2 = inner_shape[2], n3 = inner_shape[3];
            for (Index i0 = i0_begin; i0 < i0_end; ++i0) {
                const double base0 = alpha - beta * evals_[0](i0);
                for (Index i1 = 0; i1 < n1; ++i1) {
                    const double base1 = base0 - beta * evals_[1](i1);
                    for (Index i2 = 0; i2 < n2; ++i2) {
                        const double base2 = base1 - beta * evals_[2](i2);
                        for (Index i3 = 0; i3 < n3; ++i3) {
                            const double inv_d = 1.0 / (base2 - beta * evals_[3](i3));
                            double* p = cur + (((i0 * n1 + i1) * n2 + i2) * n3 + i3) * batch;
                            for (Index k = 0; k < batch; ++k) p[k] *= inv_d;
                        }
                    }
                }
            }
        }
    };
    (void)outer_stride;
    if (inner_total >= 32768 && outer_n > 1) detail::parallel_for(outer_n, divide_range);
    else divide_range(0, outer_n);

    // Inverse modal transform: apply V[a] along every spatial axis.
    for (int a = 0; a < dim; ++a) {
        transform_axis(V_[static_cast<size_t>(a)], cur, tmp, inner_shape, a);
        std::swap(cur, tmp);
    }

    // Write walls + interior into output.
    if (boundary) {
        if (output.data() != boundary->data) std::copy_n(boundary->data, total, output.data());
    } else {
        std::fill(output.begin(), output.end(), 0.0);
    }
    for_interior_runs([&](Index full, Index inner, Index run) {
        std::copy_n(cur + inner, run, output.data() + full);
    });
}

Field DirichletHelmholtzSolver::solve(const FieldView& rhs, double alpha, double beta,
                                      const FieldView* boundary) const {
    Field out{rhs.shape, std::vector<double>(static_cast<size_t>(element_count(rhs.shape)))};
    solve_into(rhs, out.data, alpha, beta, boundary);
    return out;
}

}  // namespace bspf
