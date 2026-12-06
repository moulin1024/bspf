// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <limits>
#include <stdexcept>

#include "bspf/core/quadrature.hpp"
#include "../../src/core/bessel.hpp"
#include "test_harness.hpp"

using namespace bspf::core;

namespace {
const double kPi = std::acos(-1.0);
}

BSPF_TEST_CASE(gauss_legendre_exact_polynomial_integration) {
    // q-point Gauss-Legendre integrates polynomials up to degree 2q - 1 exactly.
    for (int q : {1, 4, 12, 24}) {
        const Quadrature r = gauss_legendre(q);
        CHECK(r.nodes.size() == q && r.weights.size() == q);
        CHECK_NEAR(r.weights.sum(), 1.0, 1e-15);
        const int deg = 2 * q - 1;
        double sum = 0.0;
        for (int i = 0; i < q; ++i) sum += r.weights[i] * std::pow(r.nodes[i], deg);
        CHECK_NEAR(sum, 1.0 / (deg + 1.0), 1e-14);

        const Quadrature sym = gauss_legendre_symmetric(q);
        CHECK_NEAR(sym.weights.sum(), 2.0, 1e-14);
        double even_sum = 0.0, odd_sum = 0.0;
        const int even_deg = 2 * q - 2;
        for (int i = 0; i < q; ++i) {
            even_sum += sym.weights[i] * std::pow(sym.nodes[i], even_deg);
            odd_sum += sym.weights[i] * std::pow(sym.nodes[i], deg);
        }
        CHECK_NEAR(even_sum, 2.0 / (even_deg + 1.0), 1e-14);
        CHECK_NEAR(odd_sum, 0.0, 1e-14);
    }
    CHECK_THROWS(gauss_legendre(0), std::invalid_argument);
    CHECK_THROWS(gauss_legendre_symmetric(-3), std::invalid_argument);
}

BSPF_TEST_CASE(gll_nodes_properties) {
    for (int n : {2, 3, 8, 15, 24}) {
        const Vector g = gauss_lobatto_legendre(n);
        CHECK(g.size() == n);
        CHECK_NEAR(g[0], 0.0, 0.0);
        CHECK_NEAR(g[n - 1], 1.0, 0.0);
        for (int i = 0; i < n; ++i) CHECK_NEAR(g[i] + g[n - 1 - i], 1.0, 1e-15);
        for (int i = 0; i + 1 < n; ++i) CHECK(g[i] < g[i + 1]);
        // Interior GLL nodes satisfy P'_{n-1}(2g - 1) == 0.
        for (int i = 1; i < n - 1; ++i) {
            const double x = 2.0 * g[i] - 1.0;
            double p0 = 1.0, p1 = x;
            for (int k = 2; k < n; ++k) {
                const double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            const double dp = (n - 1) * (x * p1 - p0) / (x * x - 1.0);
            CHECK_LE(std::abs(dp), 1e-12 * n * n);
        }
    }
    CHECK_THROWS(gauss_lobatto_legendre(1), std::invalid_argument);
}

BSPF_TEST_CASE(uniform_interpolation_exact_polynomials_and_nodes) {
    const int count = 33;
    const int stencil = 8;
    const Vector grid = Vector::LinSpaced(count, 0.0, 1.0);

    // Exact Kronecker delta at sample nodes.
    const Matrix at_grid = uniform_interpolation(count, grid, stencil);
    CHECK_LE((at_grid - Matrix::Identity(count, count)).cwiseAbs().maxCoeff(), 1e-15);

    // Exact on polynomials of degree <= stencil - 1.
    const Vector pts = gauss_legendre(25).nodes;
    const Matrix I = uniform_interpolation(count, pts, stencil);
    Vector f_grid(count), f_exact(pts.size());
    for (int i = 0; i < count; ++i) f_grid[i] = std::pow(grid[i], 7) - 3.0 * std::pow(grid[i], 4) + 2.0 * grid[i] - 0.5;
    for (Eigen::Index i = 0; i < pts.size(); ++i)
        f_exact[i] = std::pow(pts[i], 7) - 3.0 * std::pow(pts[i], 4) + 2.0 * pts[i] - 0.5;
    CHECK_LE((I * f_grid - f_exact).cwiseAbs().maxCoeff(), 1e-13);

    Vector bad(1);
    bad << 1.1;
    CHECK_THROWS(uniform_interpolation(count, bad, stencil), std::invalid_argument);
    CHECK_THROWS(uniform_interpolation(1, pts, stencil), std::invalid_argument);
}

BSPF_TEST_CASE(bessel_analytic_identities) {
    // Spherical Bessel j_k(x): closed-form j_0, j_1, j_2 + Parseval sum_{k>=0} (2k+1) j_k(x)^2 == 1.
    for (double x : {0.0, 1e-6, 0.42, kPi, 10.0 * kPi, 63.7, 100.0 * kPi}) {
        const int max_k = static_cast<int>(std::ceil(x)) + 80;
        const Vector j = detail::sph_bessel_table(max_k, x);
        double parseval = 0.0;
        for (int k = 0; k <= max_k; ++k) parseval += (2.0 * k + 1.0) * j(k) * j(k);
        CHECK_NEAR(parseval, 1.0, 1e-13);
        if (x == 0.0) {
            CHECK_NEAR(j(0), 1.0, 0.0);
            CHECK_NEAR(j(1), 0.0, 0.0);
        } else if (x < 1e-3) {
            CHECK_NEAR(j(0), 1.0 - x * x / 6.0 + x * x * x * x / 120.0, 1e-15);
            CHECK_NEAR(j(1), x / 3.0 - x * x * x / 30.0, 1e-15);
        } else {
            const double j0 = std::sin(x) / x;
            const double j1 = (std::sin(x) / x - std::cos(x)) / x;
            const double j2 = (3.0 / (x * x) - 1.0) * (std::sin(x) / x) - 3.0 * std::cos(x) / (x * x);
            CHECK_NEAR(j(0), j0, 1e-14);
            CHECK_NEAR(j(1), j1, 1e-14);
            CHECK_NEAR(j(2), j2, 1e-14);
        }
    }

    // Cylindrical Bessel J_k(x): Parseval J_0^2 + 2 sum_{k>=1} J_k^2 == 1,
    // Jacobi-Anger cos(x) = J_0 + 2 sum (-1)^m J_{2m}, sin(x) = 2 sum (-1)^m J_{2m+1}.
    for (double x : {0.0, 1e-6, 1.35, 19.8, 120.5, 300.0}) {
        const int max_k = static_cast<int>(std::ceil(x)) + 80;
        const Vector J = detail::cyl_bessel_j_table(max_k, x);
        double sq = J(0) * J(0);
        double cos_sum = J(0);
        double sin_sum = 0.0;
        for (int k = 1; k <= max_k; ++k) {
            sq += 2.0 * J(k) * J(k);
            if (k % 2 == 0) cos_sum += ((k / 2) % 2 ? -2.0 : 2.0) * J(k);
            else sin_sum += (((k - 1) / 2) % 2 ? -2.0 : 2.0) * J(k);
        }
        CHECK_NEAR(sq, 1.0, 1e-13);
        CHECK_NEAR(cos_sum, std::cos(x), 1e-12);
        CHECK_NEAR(sin_sum, std::sin(x), 1e-12);
    }

    CHECK_THROWS(detail::sph_bessel_table(-1, 1.0), std::invalid_argument);
    CHECK_THROWS(detail::sph_bessel_table(4, -0.5), std::invalid_argument);
    CHECK_THROWS(detail::cyl_bessel_j_table(4, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

BSPF_TEST_MAIN("test_core_quadrature")
