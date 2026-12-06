// SPDX-License-Identifier: GPL-3.0-or-later
// Tensor-product uniform-grid BSPF calculus on 1-4D rectangles.
#pragma once

#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "bspf/uniform/galerkin_line.hpp"
#include "bspf/uniform/line.hpp"
#include "bspf/uniform/op.hpp"

namespace bspf::uniform {

using core::element_count;

void apply_along(const Op& op, const FieldView& in, double* out, int axis,
                 const double* jets = nullptr, bool accumulate = false);
Field apply_along(const Op& op, const FieldView& in, int axis, const double* jets = nullptr);

void apply_along(const Op& op, const ComplexFieldView& in, Complex* out, int axis,
                 bool accumulate = false);
ComplexField apply_along(const Op& op, const ComplexFieldView& in, int axis);

void apply_along_pair(const Op& first, const Op& second, const FieldView& in,
                      double* out1, double* out2, int axis, const double* jets = nullptr);
std::pair<Field, Field> apply_along_pair(const Op& first, const Op& second, const FieldView& in,
                                         int axis, const double* jets = nullptr);

class Grid {
public:
    explicit Grid(std::vector<Line> lines);

    int dimension() const { return static_cast<int>(lines_.size()); }
    const Line& line(int axis) const;
    Shape shape() const;

    const Op& derivative(int axis, int order) const;
    const Op& primitive(int axis, int order) const;

    Field partial(const FieldView& f, const std::vector<int>& orders) const;
    ComplexField partial(const ComplexFieldView& f, const std::vector<int>& orders) const;
    Field laplacian(const FieldView& f) const;
    ComplexField laplacian(const ComplexFieldView& f) const;
    void laplacian_into(const FieldView& f, std::span<double> output) const;

    Field weak_laplacian(const FieldView& f, const FieldView* wall_values = nullptr) const;
    void weak_laplacian_into(const FieldView& f, std::span<double> output,
                             const FieldView* wall_values = nullptr) const;
    const GalerkinLine& galerkin(int axis) const;

    Field interpolate(const FieldView& f, const std::vector<Vector>& coordinates,
                      const std::vector<int>& derivatives = {}) const;
    Field integrate(const FieldView& f) const;
    Field integrate(const FieldView& f, const std::vector<std::pair<double, double>>& bounds) const;

private:
    std::shared_ptr<const Op> cached_op(int kind, int axis, int order, std::vector<double> values) const;
    struct Cache;
    std::vector<Line> lines_;
    std::shared_ptr<Cache> cache_;
};

Field differentiate(const Grid& grid, const FieldView& f, const std::vector<int>& orders);
void differentiate_into(const Grid& grid, const FieldView& f, const std::vector<int>& orders,
                        std::span<double> output);

Field integrate(const Grid& grid, const FieldView& f, const std::vector<int>& orders);
void integrate_into(const Grid& grid, const FieldView& f, const std::vector<int>& orders,
                    std::span<double> output);

}  // namespace bspf::uniform
