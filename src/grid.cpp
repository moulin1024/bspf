// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/grid.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "parallel.hpp"

namespace bspf {

using Index = Eigen::Index;

Eigen::Index element_count(const Shape& shape) {
    Eigen::Index count = 1;
    for (Eigen::Index s : shape) {
        if (s < 0) throw std::invalid_argument("negative field extent");
        if (s && count > std::numeric_limits<Eigen::Index>::max() / s)
            throw std::overflow_error("field size overflows Eigen::Index");
        count *= s;
    }
    return count;
}

void apply_along(const Op& op, const FieldView& in, double* out, int axis, const double* jets, bool accumulate) {
    const int ndim = static_cast<int>(in.shape.size());
    if (axis < 0 || axis >= ndim) throw std::invalid_argument("axis out of range");
    const Eigen::Index n = in.shape[axis];
    if (n != op.cols())
        throw std::invalid_argument("expected " + std::to_string(op.cols()) + " samples along axis " +
                                    std::to_string(axis) + ", got " + std::to_string(n));
    Eigen::Index before = 1, after = 1;
    for (int i = 0; i < axis; ++i) before *= in.shape[i];
    for (int i = axis + 1; i < ndim; ++i) after *= in.shape[i];
    const Eigen::Index P = op.rows(), J = op.jet_count();
    if (before == 0 || after == 0) return;
    if (after == 1) {  // the axis is innermost: all lines contiguous, one call
        const LinesView g{jets, 1, J, before};
        op.apply({in.data, 1, n, before}, {out, 1, P, before}, jets ? &g : nullptr, accumulate);
        return;
    }
    if (before == 1) {  // outermost axis: one slab of `after` interleaved lines (parallelized inside Op::apply)
        const LinesView g{jets, after, 1, after};
        op.apply({in.data, after, 1, after}, {out, after, 1, after}, jets ? &g : nullptr, accumulate);
        return;
    }
    const Index volume = before * n * after;
    constexpr Index parallel_threshold = 32768;
    // With only a few trailing components, combine adjacent slabs. This lets
    // short strided lines share one spline product and one pair of FFTs.
    const Index slabs_per_block = std::min(before, op.block_size() / after);
    if (slabs_per_block > 1 && !jets && op.multiplier_.size() && !op.defers_modes()) {
        const Index num_groups = (before + slabs_per_block - 1) / slabs_per_block;
        auto run_groups = [&](Index g0, Index g1) {
            Op::Workspace workspace;
            for (Index gi = g0; gi < g1; ++gi) {
                const Index first = gi * slabs_per_block;
                const Index slabs = std::min(before - first, slabs_per_block);
                workspace.x.resize(n, slabs * after);
                for (Index s = 0; s < slabs; ++s) {
                    const double* src = in.data + (first + s) * n * after;
                    workspace.x.middleCols(s * after, after) = Eigen::Map<const Op::Block>(src, n, after);
                }
                op.compute(workspace.x, workspace.y, nullptr, workspace);
                for (Index s = 0; s < slabs; ++s) {
                    double* dst = out + (first + s) * P * after;
                    Eigen::Map<Op::Block> slab(dst, P, after);
                    const auto block = workspace.y.middleCols(s * after, after);
                    if (accumulate) slab += block;
                    else slab = block;
                }
            }
        };
        if (volume >= parallel_threshold && num_groups > 1) detail::parallel_for(num_groups, run_groups);
        else run_groups(0, num_groups);
        return;
    }
    // Each slab of `after` interleaved lines is one GEMM (or one batched FFT).
    auto run_slabs = [&](Index l0, Index l1) {
        Op::Workspace workspace;
        for (Eigen::Index l = l0; l < l1; ++l) {
            const LinesView g{jets ? jets + l * J * after : nullptr, after, 1, after};
            op.apply_with_workspace({in.data + l * n * after, after, 1, after}, {out + l * P * after, after, 1, after},
                                    jets ? &g : nullptr, accumulate, workspace);
        }
    };
    if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_slabs);
    else run_slabs(0, before);
}

Field apply_along(const Op& op, const FieldView& in, int axis, const double* jets) {
    if (axis < 0 || axis >= static_cast<int>(in.shape.size())) throw std::invalid_argument("axis out of range");
    Field out;
    out.shape = in.shape;
    out.shape[axis] = op.rows();
    out.data.resize(static_cast<size_t>(element_count(out.shape)));
    apply_along(op, in, out.data.data(), axis, jets);
    return out;
}

void apply_along(const Op& op, const ComplexFieldView& in, std::complex<double>* out, int axis, bool accumulate) {
    if (axis < 0 || axis >= static_cast<int>(in.shape.size())) throw std::invalid_argument("axis out of range");
    Shape real_shape = in.shape;
    real_shape.push_back(2);
    const FieldView real_in{reinterpret_cast<const double*>(in.data), std::move(real_shape)};
    apply_along(op, real_in, reinterpret_cast<double*>(out), axis, nullptr, accumulate);
}

ComplexField apply_along(const Op& op, const ComplexFieldView& in, int axis) {
    if (axis < 0 || axis >= static_cast<int>(in.shape.size())) throw std::invalid_argument("axis out of range");
    ComplexField out;
    out.shape = in.shape;
    out.shape[axis] = op.rows();
    out.data.resize(static_cast<size_t>(element_count(out.shape)));
    apply_along(op, in, out.data.data(), axis, false);
    return out;
}

void apply_along_pair(const Op& first, const Op& second, const FieldView& in,
                      double* out1, double* out2, int axis, const double* jets) {
    const int ndim = static_cast<int>(in.shape.size());
    if (axis < 0 || axis >= ndim) throw std::invalid_argument("axis out of range");
    const Eigen::Index n = in.shape[axis];
    if (n != first.cols() || n != second.cols())
        throw std::invalid_argument("expected " + std::to_string(first.cols()) + " samples along axis " +
                                    std::to_string(axis) + ", got " + std::to_string(n));
    Eigen::Index before = 1, after = 1;
    for (int i = 0; i < axis; ++i) before *= in.shape[i];
    for (int i = axis + 1; i < ndim; ++i) after *= in.shape[i];
    const Eigen::Index J = first.jet_count();
    if (before == 0 || after == 0) return;
    if (after == 1) {
        const LinesView g{jets, 1, J, before};
        Op::apply_pair(first, second, {in.data, 1, n, before}, {out1, 1, n, before}, {out2, 1, n, before},
                       jets ? &g : nullptr);
        return;
    }
    if (before == 1) {
        const LinesView g{jets, after, 1, after};
        Op::apply_pair(first, second, {in.data, after, 1, after}, {out1, after, 1, after}, {out2, after, 1, after},
                       jets ? &g : nullptr);
        return;
    }
    const Index volume = before * n * after;
    constexpr Index parallel_threshold = 32768;
    const Index slabs_per_block = std::min(before, first.block_size() / after);
    if (slabs_per_block > 1 && !jets && first.line_ == second.line_ && !first.jets_only_ && !second.jets_only_ &&
        !first.modes_real_.size() && !second.modes_real_.size()) {
        const Index num_groups = (before + slabs_per_block - 1) / slabs_per_block;
        auto run_groups = [&](Index g0, Index g1) {
            Op::Workspace workspace;
            for (Index gi = g0; gi < g1; ++gi) {
                const Index s_first = gi * slabs_per_block;
                const Index slabs = std::min(before - s_first, slabs_per_block);
                workspace.x.resize(n, slabs * after);
                for (Index s = 0; s < slabs; ++s) {
                    const double* src = in.data + (s_first + s) * n * after;
                    workspace.x.middleCols(s * after, after) = Eigen::Map<const Op::Block>(src, n, after);
                }
                Op::compute_pair(first, second, workspace.x, workspace.y, workspace.y2, nullptr, workspace);
                for (Index s = 0; s < slabs; ++s) {
                    Eigen::Map<Op::Block>(out1 + (s_first + s) * n * after, n, after) = workspace.y.middleCols(s * after, after);
                    Eigen::Map<Op::Block>(out2 + (s_first + s) * n * after, n, after) = workspace.y2.middleCols(s * after, after);
                }
            }
        };
        if (volume >= parallel_threshold && num_groups > 1) detail::parallel_for(num_groups, run_groups);
        else run_groups(0, num_groups);
        return;
    }
    auto run_slabs = [&](Index l0, Index l1) {
        Op::Workspace workspace;
        for (Eigen::Index l = l0; l < l1; ++l) {
            const LinesView g{jets ? jets + l * J * after : nullptr, after, 1, after};
            Op::apply_pair_with_workspace(first, second, {in.data + l * n * after, after, 1, after},
                                          {out1 + l * n * after, after, 1, after},
                                          {out2 + l * n * after, after, 1, after}, jets ? &g : nullptr, workspace);
        }
    };
    if (volume >= parallel_threshold && before > 1) detail::parallel_for(before, run_slabs);
    else run_slabs(0, before);
}

std::pair<Field, Field> apply_along_pair(const Op& first, const Op& second, const FieldView& in,
                                         int axis, const double* jets) {
    if (axis < 0 || axis >= static_cast<int>(in.shape.size())) throw std::invalid_argument("axis out of range");
    const size_t n_elems = static_cast<size_t>(element_count(in.shape));
    Field out1{in.shape, std::vector<double>(n_elems)};
    Field out2{in.shape, std::vector<double>(n_elems)};
    apply_along_pair(first, second, in, out1.data.data(), out2.data.data(), axis, jets);
    return {std::move(out1), std::move(out2)};
}

struct Grid::Cache {
    std::mutex mutex;
    // Derivative ops are kept for the grid's lifetime (references are handed out).
    std::map<std::pair<int, int>, std::unique_ptr<Op>> derivatives, primitives;
    // Evaluation (kind 0) and quadrature (kind 1) ops by axis, order and
    // coordinates; bounded, since probe points may change from call to call.
    using Key = std::tuple<int, int, int, std::vector<double>>;
    std::map<Key, std::shared_ptr<const Op>> others;
    static constexpr size_t capacity = 64;
    std::map<int, std::unique_ptr<GalerkinLine>> galerkin;
};

namespace {

// Looks up `key`; on a miss compiles outside the lock (compiles can be slow
// and other threads keep reading the cache), then keeps the first insertion.
// Entries are never erased, so the returned reference stays valid.
template <class Map, class Build>
typename Map::mapped_type& cached(std::mutex& mutex, Map& map, const typename Map::key_type& key, Build&& build) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = map.find(key);
        if (it != map.end() && it->second) return it->second;
    }
    typename Map::mapped_type value = build();
    std::lock_guard<std::mutex> lock(mutex);
    auto& slot = map[key];
    if (!slot) slot = std::move(value);
    return slot;
}

}  // namespace

std::shared_ptr<const Op> Grid::cached_op(int kind, int axis, int order, std::vector<double> values) const {
    const Line& l = line(axis);
    Cache::Key key{kind, axis, order, std::move(values)};
    {
        std::lock_guard<std::mutex> lock(cache_->mutex);
        auto it = cache_->others.find(key);
        if (it != cache_->others.end()) return it->second;  // copied under the lock
    }
    const std::vector<double>& v = std::get<3>(key);
    std::shared_ptr<const Op> op =
        kind == 0 ? std::make_shared<const Op>(l.evaluate(Eigen::Map<const Vector>(v.data(), v.size()), order))
                  : std::make_shared<const Op>(l.quadrature(v[0], v[1]));
    std::lock_guard<std::mutex> lock(cache_->mutex);
    if (cache_->others.size() >= Cache::capacity) cache_->others.clear();
    return cache_->others.try_emplace(std::move(key), std::move(op)).first->second;
}

Grid::Grid(std::vector<Line> lines) : lines_(std::move(lines)), cache_(std::make_shared<Cache>()) {
    if (lines_.empty() || lines_.size() > 4) throw std::invalid_argument("provide one to four lines");
}

const Line& Grid::line(int axis) const {
    if (axis < 0 || axis >= dimension()) throw std::invalid_argument("axis out of range");
    return lines_[axis];
}

Shape Grid::shape() const {
    Shape s;
    for (const Line& l : lines_) s.push_back(l.size());
    return s;
}

const Op& Grid::derivative(int axis, int order) const {
    const Line& l = line(axis);
    return *cached(cache_->mutex, cache_->derivatives, {axis, order},
                   [&] { return std::make_unique<Op>(l.derivative(order)); });
}

const Op& Grid::primitive(int axis, int order) const {
    const Line& l = line(axis);
    return *cached(cache_->mutex, cache_->primitives, {axis, order},
                   [&] { return std::make_unique<Op>(l.primitive(order)); });
}

namespace {

void check_field(const Grid& grid, const FieldView& f) {
    bool ok = f.shape.size() >= static_cast<size_t>(grid.dimension());
    for (int i = 0; ok && i < grid.dimension(); ++i) ok = f.shape[i] == grid.line(i).size();
    if (!ok) {
        std::string expected;
        for (const auto size : grid.shape()) expected += (expected.empty() ? "" : ", ") + std::to_string(size);
        throw std::invalid_argument("expected leading spatial shape (" + expected + ")");
    }
}

enum class Operation { derivative, primitive };

Eigen::Index check_orders(const Grid& grid, const FieldView& f, const std::vector<int>& orders, Operation op) {
    check_field(grid, f);
    if (orders.size() != static_cast<size_t>(grid.dimension()))
        throw std::invalid_argument("orders must have one entry per spatial axis");
    for (int k : orders) {
        if (k < 0) throw std::invalid_argument("axis orders must be nonnegative");
        if (op == Operation::primitive && k > 4) throw std::invalid_argument("integral orders must be in [0,4]");
    }
    const auto count = element_count(f.shape);
    if (count && !f.data) throw std::invalid_argument("missing field samples");
    return count;
}

void apply_axes(const Grid& grid, FieldView input, const std::vector<int>& orders,
                std::span<double> output, Operation op) {
    if (output.empty()) return;
    if (input.data != output.data()) {
        const std::less<const double*> less;
        if (less(input.data, output.data() + output.size()) && less(output.data(), input.data + output.size()))
            throw std::invalid_argument("input and output partially overlap");
    }
    for (int axis = 0; axis < grid.dimension(); ++axis) {
        if (orders[axis] == 0) continue;
        const Op& axis_op = op == Operation::derivative ? grid.derivative(axis, orders[axis])
                                                        : grid.primitive(axis, orders[axis]);
        apply_along(axis_op, input, output.data(), axis);
        // Each block gathers complete independent lines before writing them.
        // Subsequent axis operations can therefore use this same field in-place.
        input.data = output.data();
    }
    if (input.data != output.data()) std::copy_n(input.data, output.size(), output.data());
}

void transform_into(const Grid& grid, const FieldView& f, const std::vector<int>& orders,
                    std::span<double> output, Operation op) {
    const auto count = check_orders(grid, f, orders, op);
    if (output.size() != static_cast<size_t>(count)) throw std::invalid_argument("wrong output size");
    apply_axes(grid, f, orders, output, op);
}

Field transform(const Grid& grid, const FieldView& f, const std::vector<int>& orders, Operation op) {
    const auto count = check_orders(grid, f, orders, op);
    Field result{f.shape, std::vector<double>(static_cast<size_t>(count))};
    apply_axes(grid, f, orders, result.data, op);
    return result;
}

}  // namespace

Field differentiate(const Grid& grid, const FieldView& f, const std::vector<int>& orders) {
    return transform(grid, f, orders, Operation::derivative);
}

void differentiate_into(const Grid& grid, const FieldView& f, const std::vector<int>& orders,
                        std::span<double> output) {
    transform_into(grid, f, orders, output, Operation::derivative);
}

Field integrate(const Grid& grid, const FieldView& f, const std::vector<int>& orders) {
    return transform(grid, f, orders, Operation::primitive);
}

void integrate_into(const Grid& grid, const FieldView& f, const std::vector<int>& orders,
                    std::span<double> output) {
    transform_into(grid, f, orders, output, Operation::primitive);
}

Field Grid::partial(const FieldView& f, const std::vector<int>& orders) const {
    return differentiate(*this, f, orders);
}

ComplexField Grid::partial(const ComplexFieldView& f, const std::vector<int>& orders) const {
    Shape real_shape = f.shape;
    real_shape.push_back(2);
    const FieldView real_in{reinterpret_cast<const double*>(f.data), real_shape};
    ComplexField out{f.shape, std::vector<std::complex<double>>(static_cast<size_t>(element_count(f.shape)))};
    differentiate_into(*this, real_in, orders,
                       std::span<double>(reinterpret_cast<double*>(out.data.data()), out.data.size() * 2));
    return out;
}

void Grid::laplacian_into(const FieldView& f, std::span<double> output) const {
    check_field(*this, f);
    const auto count = element_count(f.shape);
    if (output.size() != static_cast<size_t>(count)) throw std::invalid_argument("wrong output size");
    if (count == 0) return;
    if (!f.data) throw std::invalid_argument("missing field samples");
    const std::less<const double*> less;
    if (less(f.data, output.data() + output.size()) && less(output.data(), f.data + output.size()))
        throw std::invalid_argument("laplacian_into does not allow overlapping input and output");
    for (int axis = 0; axis < dimension(); ++axis)
        apply_along(derivative(axis, 2), f, output.data(), axis, nullptr, axis != 0);
}

Field Grid::laplacian(const FieldView& f) const {
    check_field(*this, f);
    Field out;
    out.shape = f.shape;
    out.data.resize(static_cast<size_t>(element_count(f.shape)));
    laplacian_into(f, out.data);
    return out;
}

ComplexField Grid::laplacian(const ComplexFieldView& f) const {
    Shape real_shape = f.shape;
    real_shape.push_back(2);
    const FieldView real_in{reinterpret_cast<const double*>(f.data), real_shape};
    ComplexField out{f.shape, std::vector<std::complex<double>>(static_cast<size_t>(element_count(f.shape)))};
    laplacian_into(real_in, std::span<double>(reinterpret_cast<double*>(out.data.data()), out.data.size() * 2));
    return out;
}

const GalerkinLine& Grid::galerkin(int axis) const {
    const Line& l = line(axis);
    return *cached(cache_->mutex, cache_->galerkin, axis, [&] { return std::make_unique<GalerkinLine>(l); });
}

namespace {

// Applies the Galerkin second derivative W along `axis` of a C-ordered field
// into `out` (that axis of length N - 2), assigning or accumulating.
void second_derivative_into(const GalerkinLine& g, const FieldView& in, int axis, double* out, bool accumulate) {
    Index before = 1, after = 1;
    for (int i = 0; i < axis; ++i) before *= in.shape[i];
    for (size_t i = axis + 1; i < in.shape.size(); ++i) after *= in.shape[i];
    g.apply_second_derivative(in.data, before, after, out, accumulate);
}

// E along `axis`: out_i = in_{i+1} + e(i, 0) in_0 + e(i, 1) in_{N-1}, one fused
// pass that is contiguous over lines (no gather).
Field extend_along(const FieldView& in, int axis, const Matrix& e) {
    const Index n = in.shape[axis];
    Index before = 1, after = 1;
    for (int i = 0; i < axis; ++i) before *= in.shape[i];
    for (size_t i = axis + 1; i < in.shape.size(); ++i) after *= in.shape[i];
    Field out;
    out.shape = in.shape;
    out.shape[axis] = n - 2;
    out.data.resize(static_cast<size_t>(element_count(out.shape)));
    const double* e0 = e.col(0).data();
    const double* e1 = e.col(1).data();
    auto run_slabs = [&](Index l0, Index l1) {
        for (Index l = l0; l < l1; ++l) {
            const double* src = in.data + l * n * after;
            double* dst = out.data.data() + l * (n - 2) * after;
            if (after == 1) {
                const double first = src[0], last = src[n - 1];
                for (Index i = 0; i < n - 2; ++i) dst[i] = src[i + 1] + e0[i] * first + e1[i] * last;
                continue;
            }
            const double* first = src;
            const double* last = src + (n - 1) * after;
            for (Index i = 0; i < n - 2; ++i) {
                const double a = e0[i], b = e1[i];
                const double* row = src + (i + 1) * after;
                double* o = dst + i * after;
                for (Index t = 0; t < after; ++t) o[t] = row[t] + a * first[t] + b * last[t];
            }
        }
    };
    const Index volume = before * n * after;
    if (volume >= 65536 && before > 1) detail::parallel_for(before, run_slabs);
    else run_slabs(0, before);
    return out;
}

}  // namespace

void Grid::weak_laplacian_into(const FieldView& f, std::span<double> output, const FieldView* wall_values) const {
    check_field(*this, f);
    const auto count = element_count(f.shape);
    if (output.size() != static_cast<size_t>(count)) throw std::invalid_argument("wrong output size");
    if (wall_values && wall_values->shape != f.shape) throw std::invalid_argument("wall_values must have the field's shape");
    if (count == 0) return;
    const int dim = dimension();
    for (int a = 0; a < dim; ++a) galerkin(a);  // build outside the loops
    auto E = [&](const FieldView& v, int a) { return extend_along(v, a, galerkin(a).wall_extension()); };
    // Interior result: sum over axes a of W_a (x)_{b != a} E_b u. The cheap E's
    // (copies plus rank-2 wall terms) go first, so each W_a writes straight into
    // one interior accumulator.
    Field interior_field;
    interior_field.shape = f.shape;
    for (int a = 0; a < dim; ++a) interior_field.shape[a] -= 2;
    interior_field.data.resize(static_cast<size_t>(element_count(interior_field.shape)));
    std::optional<Field> interior(std::move(interior_field));
    for (int a = 0; a < dim; ++a) {
        std::optional<Field> extended;
        for (int b = 0; b < dim; ++b)
            if (b != a) extended = E(extended ? extended->view() : f, b);
        second_derivative_into(galerkin(a), extended ? extended->view() : f, a, interior->data.data(), a != 0);
    }
    const Index batch = count / element_count(shape());
    auto for_interior_runs = [&](auto&& fn) {
        const Index run = (f.shape[dim - 1] - 2) * batch;
        Index runs = 1;
        for (int a = 0; a + 1 < dim; ++a) runs *= f.shape[a] - 2;
        for (Index c = 0; c < runs; ++c) {
            Index full = 0, inner = 0, rem = c;
            for (int a = dim - 2; a >= 0; --a) {
                const Index i = rem % (f.shape[a] - 2) + 1;
                rem /= f.shape[a] - 2;
                Index fs = batch, is = batch;
                for (int b2 = a + 1; b2 < dim; ++b2) { fs *= f.shape[b2]; is *= f.shape[b2] - 2; }
                full += i * fs;
                inner += (i - 1) * is;
            }
            fn(full + batch, inner, run);
        }
    };
    if (wall_values) {
        if (output.data() != wall_values->data)
            std::copy_n(wall_values->data, count, output.data());
        Field walls;
        walls.shape = f.shape;
        walls.data.assign(output.begin(), output.end());
        for_interior_runs([&](Index full, Index, Index run) { std::fill_n(walls.data.begin() + full, run, 0.0); });
        Field coupling = E(walls.view(), 0);
        for (int b = 1; b < dim; ++b) coupling = E(coupling.view(), b);
        for (size_t i = 0; i < coupling.data.size(); ++i) interior->data[i] -= coupling.data[i];
    } else {
        std::fill(output.begin(), output.end(), 0.0);
    }
    for_interior_runs([&](Index full, Index inner, Index run) {
        std::copy_n(interior->data.begin() + inner, run, output.data() + full);
    });
}

Field Grid::weak_laplacian(const FieldView& f, const FieldView* wall_values) const {
    check_field(*this, f);
    Field out;
    out.shape = f.shape;
    out.data.resize(static_cast<size_t>(element_count(f.shape)));
    weak_laplacian_into(f, out.data, wall_values);
    return out;
}

Field Grid::interpolate(const FieldView& f, const std::vector<Vector>& coordinates,
                        const std::vector<int>& derivatives) const {
    check_field(*this, f);
    if (static_cast<int>(coordinates.size()) != dimension()) throw std::invalid_argument("provide one coordinate vector per spatial axis");
    if (!derivatives.empty() && static_cast<int>(derivatives.size()) != dimension())
        throw std::invalid_argument("derivatives must have one entry per spatial axis");
    std::optional<Field> result;
    for (int axis = 0; axis < dimension(); ++axis) {
        const Vector& c = coordinates[axis];
        const auto op = cached_op(0, axis, derivatives.empty() ? 0 : derivatives[axis],
                                  std::vector<double>(c.data(), c.data() + c.size()));
        result = apply_along(*op, result ? result->view() : f, axis);
    }
    return std::move(*result);
}

Field Grid::integrate(const FieldView& f) const {
    std::vector<std::pair<double, double>> bounds;
    for (const Line& l : lines_) {
        const double hi = l.is_periodic() ? (l.x()(0) + l.spacing() * static_cast<double>(l.size()))
                                          : l.x()(l.size() - 1);
        bounds.emplace_back(l.x()(0), hi);
    }
    return integrate(f, bounds);
}

Field Grid::integrate(const FieldView& f, const std::vector<std::pair<double, double>>& bounds) const {
    check_field(*this, f);
    if (static_cast<int>(bounds.size()) != dimension()) throw std::invalid_argument("provide one (a, b) pair per spatial axis");
    std::optional<Field> result;
    // Innermost axis first: each step shrinks the data before the next one.
    for (int axis = dimension() - 1; axis >= 0; --axis) {
        const auto op = cached_op(1, axis, 0, {bounds[axis].first, bounds[axis].second});
        result = apply_along(*op, result ? result->view() : f, axis);
    }
    result->shape.erase(result->shape.begin(), result->shape.begin() + dimension());
    return std::move(*result);
}

}  // namespace bspf
