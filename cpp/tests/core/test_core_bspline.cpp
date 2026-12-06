// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <stdexcept>

#include "bspf/core/bspline.hpp"
#include "test_harness.hpp"

using namespace bspf::core;

BSPF_TEST_CASE(partition_of_unity_and_endpoints) {
    for (int deg : {1, 3, 5, 7}) {
        const int n_basis = 3 * deg + 4;
        for (double cluster : {0.0, 1.5}) {
            const Vector knots = open_knots(-1.2, 2.3, deg, n_basis, cluster);
            CHECK(knots.size() == n_basis + deg + 1);
            CHECK_NEAR(knots(0), -1.2, 0.0);
            CHECK_NEAR(knots(knots.size() - 1), 2.3, 0.0);

            const Vector x = Vector::LinSpaced(53, -1.2, 2.3);
            const Matrix B = basis_matrix(knots, x, deg, 0);
            const Matrix dB = basis_matrix(knots, x, deg, 1);

            // Exact partition of unity: sum_i N_i(x) == 1 and sum_i N_i'(x) == 0.
            CHECK_LE((B.rowwise().sum().array() - 1.0).abs().maxCoeff(), 1e-14);
            CHECK_LE(dB.rowwise().sum().cwiseAbs().maxCoeff(), 1e-13);

            // Clamped interpolation at endpoints: N_0(a)=1, N_{n-1}(b)=1.
            CHECK_NEAR(B(0, 0), 1.0, 1e-15);
            CHECK_NEAR(B(x.size() - 1, n_basis - 1), 1.0, 1e-15);
        }
    }
}

BSPF_TEST_CASE(exact_polynomial_representation_and_derivatives) {
    // A degree-d clamped B-spline space represents every polynomial of degree <= d exactly.
    const int deg = 5;
    const int n_basis = 14;
    const double a = -0.5, b = 1.7;
    const Vector knots = open_knots(a, b, deg, n_basis, 0.0);
    const Vector greville(n_basis);
    // Use collocation at n_basis distinct points to fit exact spline coefficients for p(x).
    const Vector fit_x = Vector::LinSpaced(n_basis, a, b);
    const Matrix B_fit = basis_matrix(knots, fit_x, deg, 0);

    auto poly = [](double x, int k) {
        // p(x) = x^5 - 2 x^3 + 0.5 x^2 - 3 x + 1
        switch (k) {
            case 0: return std::pow(x, 5) - 2.0 * std::pow(x, 3) + 0.5 * x * x - 3.0 * x + 1.0;
            case 1: return 5.0 * std::pow(x, 4) - 6.0 * x * x + x - 3.0;
            case 2: return 20.0 * std::pow(x, 3) - 12.0 * x + 1.0;
            case 3: return 60.0 * x * x - 12.0;
            case 4: return 120.0 * x;
            case 5: return 120.0;
            default: return 0.0;
        }
    };
    Vector y_fit(n_basis);
    for (int i = 0; i < n_basis; ++i) y_fit(i) = poly(fit_x(i), 0);
    const Vector c = B_fit.colPivHouseholderQr().solve(y_fit);

    const Vector eval_x = Vector::LinSpaced(41, a, b);
    for (int k = 0; k <= deg + 1; ++k) {
        const Vector approx = basis_matrix(knots, eval_x, deg, k) * c;
        Vector exact(eval_x.size());
        for (Eigen::Index i = 0; i < eval_x.size(); ++i) exact(i) = poly(eval_x(i), k);
        const double tol = (k <= 3) ? 1e-9 : 1e-7;
        CHECK_LE((approx - exact).cwiseAbs().maxCoeff(), tol);
    }
}

BSPF_TEST_CASE(exact_spline_primitive) {
    // Exact antiderivative of f(x) = 3 x^2 - 2 x + 1 on [a, b]:
    // F1(x) = (x^3 - x^2 + x) - (a^3 - a^2 + a)
    // F2(x) = int_a^x F1(t) dt = (x^4/4 - x^3/3 + x^2/2) - (a^4/4 - a^3/3 + a^2/2) - (a^3 - a^2 + a)*(x - a).
    const int deg = 4;
    const int n_basis = 12;
    const double a = 0.2, b = 1.8;
    const Vector knots = open_knots(a, b, deg, n_basis);
    const Vector fit_x = Vector::LinSpaced(n_basis, a, b);
    Vector f_fit(n_basis);
    for (int i = 0; i < n_basis; ++i) {
        const double x = fit_x(i);
        f_fit(i) = 3.0 * x * x - 2.0 * x + 1.0;
    }
    const Matrix c = basis_matrix(knots, fit_x, deg, 0).colPivHouseholderQr().solve(f_fit);

    const Vector eval_x = Vector::LinSpaced(33, a, b);
    const Matrix p1 = spline_primitive(knots, c, eval_x, deg, 1);
    const Matrix p2 = spline_primitive(knots, c, eval_x, deg, 2);

    const double c1 = a * a * a - a * a + a;
    const double c2 = 0.25 * std::pow(a, 4) - std::pow(a, 3) / 3.0 + 0.5 * a * a;
    for (Eigen::Index i = 0; i < eval_x.size(); ++i) {
        const double x = eval_x(i);
        const double ex1 = (x * x * x - x * x + x) - c1;
        const double ex2 = (0.25 * std::pow(x, 4) - std::pow(x, 3) / 3.0 + 0.5 * x * x - c2) - c1 * (x - a);
        CHECK_NEAR(p1(i, 0), ex1, 1e-12);
        CHECK_NEAR(p2(i, 0), ex2, 1e-12);
    }
}

BSPF_TEST_CASE(endpoint_scaled_knots_and_validation) {
    const Vector k = endpoint_scaled_knots(0.0, 2.0, 5, 20, 0.05);
    CHECK(k.size() == 26);
    CHECK_NEAR(k(5), 0.0, 0.0);
    CHECK_NEAR(k(6), 0.05, 1e-15);
    CHECK_NEAR(k(10), 0.25, 1e-15);
    CHECK_NEAR(k(20), 2.0, 0.0);

    CHECK_THROWS(open_knots(0.0, 1.0, -1, 5), std::invalid_argument);
    CHECK_THROWS(open_knots(0.0, 1.0, 4, 4), std::invalid_argument);
    CHECK_THROWS(endpoint_scaled_knots(0.0, 1.0, 3, 9, 0.05), std::invalid_argument);
    CHECK_THROWS(endpoint_scaled_knots(0.0, 1.0, 3, 12, 0.2), std::invalid_argument);
    CHECK_THROWS(basis_matrix(k, Vector::LinSpaced(5, 0.0, 2.0), -1, 0), std::invalid_argument);
    CHECK_THROWS(primitive_coefficients(k, Matrix::Zero(3, 1), 5), std::invalid_argument);
}

BSPF_TEST_MAIN("test_core_bspline")
