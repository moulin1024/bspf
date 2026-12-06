// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>

namespace {
using namespace bspf::core;
using namespace bspf::uniform;
constexpr double pi = std::numbers::pi_v<double>;

// A centered cosine has a constant least-squares linear fit by reflection.
// Its nonzero derivatives therefore exercise the FFT remainder alone.
void check_fourier_line(int n) {
    const Vector x = Vector::LinSpaced(n, -0.5, 1.5);
    const double omega = 2 * pi * 3 / (n * (x[1] - x[0]));
    LineOptions options;
    options.degree = 1;
    options.n_basis = 2;
    options.constraint_order = 0;
    const Grid grid({Line(x, options)});
    Field field{{n}, std::vector<double>(n)};
    for (int i = 0; i < n; ++i) field.data[i] = std::cos(omega * (x[i] - 0.5));
    for (int k = 1; k <= 4; ++k) {
        const auto result = differentiate(grid, field.view(), {k});
        for (int i = 0; i < n; ++i) {
            double expected = std::cos(omega * (x[i] - 0.5) + k * pi / 2);
            if (!(std::abs(result.data[i] / std::pow(omega, k) - expected) < 1e-10))
                throw std::runtime_error("Fourier remainder derivative mismatch");
        }
    }
}

// Product of quartics in physical coordinates. The component amplitudes
// differ so an incorrect line stride cannot pass the comparison.
void check_tensor(int dim) {
    std::vector<Line> lines;
    Shape shape;
    for (int a = 0; a < dim; ++a) {
        shape.push_back(13 + a);
        LineOptions options;
        options.n_basis = 10;
        lines.emplace_back(Vector::LinSpaced(shape.back(), -1., 1. + 0.2 * a), options);
    }
    Grid grid(std::move(lines));
    shape.push_back(2);
    Field field{shape, std::vector<double>(element_count(shape))};
    const auto exact = [&](size_t i, const std::vector<int>& orders) {
        double product = 1 + i % 2;
        i /= 2;
        for (int a = dim - 1; a >= 0; --a) {
            const double x = grid.line(a).x()[i % shape[a]];
            i /= shape[a];
            const int k = orders[a];
            double d = std::pow(x, 4 - k);
            for (int j = 0; j < k; ++j) d *= 4 - j;
            product *= k ? d : 1 + d;
        }
        return product;
    };
    const std::vector<int> zero(dim);
    for (size_t i = 0; i < field.data.size(); ++i) field.data[i] = exact(i, zero);
    auto check = [&](const std::vector<int>& orders) {
        const auto result = differentiate(grid, field.view(), orders);
        if (result.shape != shape) throw std::runtime_error("incorrect result shape");
        double err = 0, scale = 1;
        for (size_t i = 0; i < field.data.size(); ++i) {
            const double value = exact(i, orders);
            if (!std::isfinite(result.data[i])) throw std::runtime_error("nonfinite derivative");
            err = std::max(err, std::abs(result.data[i] - value));
            scale = std::max(scale, std::abs(value));
        }
        if (err / scale > 1e-7) throw std::runtime_error("analytic tensor derivative mismatch");
    };
    for (int a = 0; a < dim; ++a)
        for (int k = 1; k <= 4; ++k) {
            std::vector<int> orders(dim);
            orders[a] = k;
            check(orders);
        }
    std::vector<int> mixed(dim, 1);
    mixed[0] += 4 - dim;
    check(mixed);
    const auto expected = grid.partial(field.view(), mixed);
    differentiate_into(grid, field.view(), mixed, field.data);
    if (expected.data != field.data) throw std::runtime_error("in-place mixed derivative mismatch");
}

void check_buffers() {
    const Grid grid({Line(Vector::LinSpaced(24, 0., 1.))});
    Field empty{{24, 0}, {}};
    if (differentiate(grid, empty.view(), {4}).shape != empty.shape)
        throw std::runtime_error("incorrect empty batch");
    std::vector<double> data(25, 2.);
    FieldView samples{data.data(), {24}};
    if (differentiate(grid, samples, {0}).data != std::vector<double>(24, 2.))
        throw std::runtime_error("zero-order copy mismatch");
    for (auto dest : {std::span(data).subspan(1), std::span(data).first(23)}) {
        try {
            differentiate_into(grid, samples, {2}, dest);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("invalid derivative output accepted");
    }
}

}  // namespace

int main() {
    check_buffers();
    check_fourier_line(31);
    check_fourier_line(32);
    for (int dim = 1; dim <= 4; ++dim) check_tensor(dim);
    std::puts("Analytic derivatives passed for ranks and orders 1 through 4");
}
