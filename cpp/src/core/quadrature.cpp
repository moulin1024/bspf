// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/core/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bspf::core {

namespace {

const double kPi = std::acos(-1.0);

void check_unit_points(const Vector& points) {
    if (!points.allFinite() || (points.array() < 0.0).any() || (points.array() > 1.0).any())
        throw std::invalid_argument("Expected reference points in [0, 1]");
}

}  // namespace

Quadrature gauss_legendre_symmetric(int order) {
    if (order < 1) throw std::invalid_argument("Positive Gauss-Legendre order required");
    Quadrature rule{Vector(order), Vector(order)};
    for (int i = 0; i < (order + 1) / 2; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (order + 0.5));
        double derivative = 0.0;
        for (int pass = 0; pass < 30; ++pass) {
            double p = 1.0, previous = 0.0;
            for (int j = 1; j <= order; ++j) {
                const double next = ((2 * j - 1) * z * p - (j - 1) * previous) / j;
                previous = p;
                p = next;
            }
            derivative = order * (previous - z * p) / (1.0 - z * z);
            const double step = p / derivative;
            if (std::abs(step) <= 2.0 * std::numeric_limits<double>::epsilon()) break;
            z -= step;
            if (pass == 29) throw std::runtime_error("Gauss-Legendre root failed to converge");
        }
        rule.nodes[i] = -z;
        rule.nodes[order - 1 - i] = z;
        rule.weights[i] = rule.weights[order - 1 - i] = 2.0 / ((1.0 - z * z) * derivative * derivative);
    }
    return rule;
}

Quadrature gauss_legendre(int order) {
    Quadrature rule = gauss_legendre_symmetric(order);
    rule.nodes = (rule.nodes.array() + 1.0) * 0.5;
    rule.weights *= 0.5;
    return rule;
}

Vector gauss_lobatto_legendre(int n) {
    if (n < 2) throw std::invalid_argument("Gauss-Lobatto-Legendre requires n >= 2");
    Vector nodes(n);
    nodes[0] = 0.0;
    nodes[n - 1] = 1.0;
    if (n % 2 == 1) nodes[n / 2] = 0.5;
    for (int j = 1; j < n / 2; ++j) {
        double x = -std::cos(kPi * j / (n - 1));
        for (int pass = 0;; ++pass) {
            double p = x, previous = 1.0;
            for (int k = 2; k < n; ++k) {
                const double next = ((2 * k - 1) * x * p - (k - 1) * previous) / k;
                previous = p;
                p = next;
            }
            // Newton on (1 - x^2) P'_{n-1}(x) using the Legendre differential equation.
            const double step = (x * p - previous) / (n * p);
            x -= step;
            if (std::abs(step) <= 2.0 * std::numeric_limits<double>::epsilon()) break;
            if (pass == 29) throw std::runtime_error("GLL root failed to converge");
        }
        nodes[j] = 0.5 * (1.0 + x);
        nodes[n - 1 - j] = 1.0 - nodes[j];
    }
    return nodes;
}

Matrix uniform_interpolation(int count, const Vector& points, int stencil) {
    if (count < 2 || stencil < 2)
        throw std::invalid_argument("At least two uniform samples and stencil points are required");
    check_unit_points(points);
    stencil = std::min(stencil, count);
    RowVector weight(stencil);
    weight[0] = 1.0;
    for (int j = 1; j < stencil; ++j) weight[j] = -weight[j - 1] * (stencil - j) / j;
    Matrix table = Matrix::Zero(points.size(), count);
    for (Eigen::Index i = 0; i < points.size(); ++i) {
        const double x = points[i] * (count - 1);
        const int base = std::clamp(static_cast<int>(std::floor(x)) - (stencil - 1) / 2, 0, count - stencil);
        const int nearest = static_cast<int>(std::round(x));
        if (std::abs(x - nearest) <= 2.0 * std::numeric_limits<double>::epsilon() * count) {
            table(i, nearest) = 1.0;
        } else {
            auto row = table.row(i).segment(base, stencil);
            for (int j = 0; j < stencil; ++j) row[j] = weight[j] / (x - base - j);
            row /= row.sum();
        }
    }
    return table;
}

}  // namespace bspf::core
