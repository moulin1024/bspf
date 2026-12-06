// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <stdexcept>

namespace {
using namespace bspf::core;
using namespace bspf::uniform;

double relative_max(const Field& actual, const Field& expected) {
    if (actual.shape != expected.shape) throw std::runtime_error("incorrect shape");
    double error = 0, scale = 0;
    for (size_t i = 0; i < actual.data.size(); ++i) {
        if (!std::isfinite(actual.data[i])) throw std::runtime_error("nonfinite field");
        error = std::max(error, std::abs(actual.data[i] - expected.data[i]));
        scale = std::max(scale, std::abs(expected.data[i]));
    }
    return error / scale;
}

// Integrate 1 + a*t analytically, t measured from the left endpoint.
double primitive_linear(double t, double a, int order) {
    double power = 1;
    for (int k = 1; k <= order; ++k) power *= t / k;
    return power * (1 + a * t / (order + 1));
}

void tensor_roundtrip(int dim) {
    std::vector<Line> lines;
    Shape shape;
    for (int axis = 0; axis < dim; ++axis) {
        shape.push_back(13 + axis);
        LineOptions options;
        options.n_basis = 10;
        options.boundary_points = 7;  // recover endpoint jets of a degree-five primitive
        lines.emplace_back(Vector::LinSpaced(shape.back(), -1.5, 0.3 + .2 * axis), options);
    }
    Grid grid(std::move(lines));
    shape.push_back(2);
    const auto sample = [&](const std::vector<int>& orders) {
        Field result{shape, std::vector<double>(element_count(shape))};
        for (size_t i = 0; i < result.data.size(); ++i) {
            double value = 1 + i % 2;
            size_t index = i / 2;
            for (int a = dim - 1; a >= 0; --a) {
                const Vector& x = grid.line(a).x();
                value *= primitive_linear(x[index % shape[a]] - x[0], .25 * (a + 1), orders[a]);
                index /= shape[a];
            }
            result.data[i] = value;
        }
        return result;
    };
    const Field f = sample(std::vector<int>(dim));
    double worst = 0;
    auto check = [&](const std::vector<int>& orders) {
        const auto integral = integrate(grid, f.view(), orders);
        if (relative_max(integral, sample(orders)) > 1e-11)
            throw std::runtime_error("analytic tensor primitive mismatch");
        worst = std::max(worst, relative_max(differentiate(grid, integral.view(), orders), f));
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
    auto inplace = f;
    integrate_into(grid, inplace.view(), mixed, inplace.data);
    if (relative_max(inplace, sample(mixed)) > 1e-11)
        throw std::runtime_error("in-place primitive mismatch");
    std::printf("%dD polynomial max relative round-trip error %.3e\n", dim, worst);
    if (worst > 2e-8) throw std::runtime_error("tensor round-trip mismatch");
}

// With a linear spline fit this centered cosine leaves a Fourier mode and a
// constant remainder. Both the Taylor corrections and the zero mode contribute.
void fourier_primitive(int n) {
    using Complex = std::complex<double>;
    const Vector x = Vector::LinSpaced(n, -1.3, .7);
    LineOptions options;
    options.degree = 1;
    options.n_basis = 2;
    options.constraint_order = 0;
    const Grid grid({Line(x, options)});
    const double omega = 4 * std::numbers::pi / (n * (x[1] - x[0]));
    const Complex iw(0, omega);
    const Complex phase = std::exp(-iw * ((x[n - 1] - x[0]) / 2));
    Field f{{n}, std::vector<double>(n)};
    for (int i = 0; i < n; ++i) f.data[i] = .25 + (phase * std::exp(iw * (x[i] - x[0]))).real();
    for (int k = 1; k <= 4; ++k) {
        auto actual = integrate(grid, f.view(), {k});
        for (int i = 0; i < n; ++i) {
            const double t = x[i] - x[0];
            Complex series = 0, term = 1;
            double power = 1;
            for (int p = 0; p < k; ++p) {
                series += term;
                term *= iw * t / double(p + 1);
                power *= t / (p + 1);
            }
            const double expected = .25 * power + (phase * (std::exp(iw * t) - series) / std::pow(iw, k)).real();
            if (!(std::abs(actual.data[i] - expected) < 1e-12))
                throw std::runtime_error("Fourier primitive mismatch");
        }
    }
}

// Left-anchored k-fold primitive of exp(w*x). Summing the exponential tail
// directly avoids subtracting nearly equal numbers near the left endpoint.
std::complex<double> exponential_primitive(std::complex<double> w, double x, int k) {
    if (k == 0) return std::exp(w * x);
    constexpr double left = -.3;
    const double t = x - left;
    std::complex<double> term = std::exp(w * left);
    for (int j = 1; j <= k; ++j) term *= t / j;
    auto sum = term;
    for (int j = 1; j <= 64; ++j) {
        term *= w * t / double(j + k);
        sum += term;
    }
    return sum;
}

Field smooth_primitive(const Vector& x, int k) {
    Field f{{x.size()}, std::vector<double>(x.size())};
    for (Eigen::Index i = 0; i < x.size(); ++i)
        f.data[i] = exponential_primitive({0, 3}, x[i], k).imag()
                  + exponential_primitive(.5, x[i], k).real();
    return f;
}

void diagnose_legacy_roundtrip() {
    const Vector x = Vector::LinSpaced(65, -.3, 1.7);
    LineOptions legacy;
    legacy.degree = 5;
    legacy.n_basis = 24;
    legacy.constraint_order = 4;
    legacy.boundary_points = 5;
    const Grid grid({Line(x, legacy)});
    const Field f = smooth_primitive(x, 0), exact = smooth_primitive(x, 4);
    auto integrated = integrate(grid, f.view(), {4});
    const double primitive_error = relative_max(integrated, exact);
    const auto numerical = differentiate(grid, integrated.view(), {4});
    const auto direct = differentiate(grid, exact.view(), {4});
    // Differentiate the integration error itself to express its contribution
    // in the same units as the total round-trip error.
    for (size_t i = 0; i < exact.data.size(); ++i) integrated.data[i] -= exact.data[i];
    auto propagated = differentiate(grid, integrated.view(), {4});
    const double contribution = Eigen::Map<Vector>(propagated.data.data(), x.size()).lpNorm<Eigen::Infinity>() /
                                Eigen::Map<const Vector>(f.data.data(), x.size()).lpNorm<Eigen::Infinity>();
    Vector jets(8);
    for (int j = 0; j < 4; ++j) {
        const auto lower = smooth_primitive(x, 4 - j);
        jets[j] = lower.data.front();
        jets[4 + j] = lower.data.back();
    }
    const auto with_jets = apply_along(grid.derivative(0, 4), exact.view(), 0, jets.data());
    std::printf("Legacy N=65 order 4: integral %.3e, round trip %.3e, derivative of analytic primitive %.3e, "
                "propagated integration error %.3e, derivative with exact endpoint jets %.3e\n",
                primitive_error, relative_max(numerical, f), relative_max(direct, f), contribution,
                relative_max(with_jets, f));
}

struct SmoothErrors {
    std::array<double, 4> integral, recovery;
};

SmoothErrors smooth_roundtrip(int n) {
    const Vector x = Vector::LinSpaced(n, -.3, 1.7);
    const Grid grid({Line(x)});
    const Field f = smooth_primitive(x, 0);
    SmoothErrors errors;
    for (int k = 1; k <= 4; ++k) {
        const auto integral = integrate(grid, f.view(), {k});
        const auto exact = smooth_primitive(x, k);
        errors.integral[k - 1] = relative_max(integral, exact);
        const double derivative_error = relative_max(differentiate(grid, exact.view(), {k}), f);
        errors.recovery[k - 1] = relative_max(differentiate(grid, integral.view(), {k}), f);
        std::printf("N=%d order %d: integral %.3e, derivative of analytic primitive %.3e, round trip %.3e\n",
                    n, k, errors.integral[k - 1], derivative_error, errors.recovery[k - 1]);
    }
    return errors;
}
}  // namespace

int main() {
    fourier_primitive(31);
    fourier_primitive(32);
    for (int dim = 1; dim <= 4; ++dim) tensor_roundtrip(dim);
    diagnose_legacy_roundtrip();
    const auto coarse = smooth_roundtrip(33);
    const auto medium = smooth_roundtrip(65);
    const auto fine = smooth_roundtrip(129);
    smooth_roundtrip(257);  // Report the fine-grid roundoff regime as well.
    const std::array<double, 4> tolerance{5e-11, 3e-9, 1e-7, 4e-6};
    for (int k = 0; k < 4; ++k) {
        if (!(medium.integral[k] < 0.1 * coarse.integral[k] && fine.integral[k] < 1e-14))
            throw std::runtime_error("default smooth integral failed to converge");
        if (!(medium.recovery[k] < 0.2 * coarse.recovery[k] &&
              fine.recovery[k] < 0.5 * medium.recovery[k] && fine.recovery[k] < tolerance[k]))
            throw std::runtime_error("default smooth round-trip failed to converge");
    }
}
