// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <stdexcept>

#include "bspf/sem/axis.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

namespace {
const double kPi = std::acos(-1.0);
}

BSPF_TEST_CASE(modal_axis_exact_polynomial_and_harmonic_differentiation) {
    for (NodeStrategy strat : {NodeStrategy::GLL, NodeStrategy::Symmetric}) {
        for (double period : {1.25, 1.5, 2.0}) {
            const int n = 20;
            const ModalAxis axis(n, {strat, period});
            CHECK(axis.size() == n);
            CHECK_NEAR(axis.period(), period, 0.0);

            // Exact cardinal property at nodes.
            const auto [bn, dn] = axis.tables(axis.nodes());
            CHECK_LE((bn - Matrix::Identity(n, n)).cwiseAbs().maxCoeff(), 1e-12);

            // In-space function: degree-7 polynomial + m-th harmonic pair of period T.
            const double w = 2.0 * kPi * 3.0 / period;  // 3rd harmonic <= (n-8)/2 = 6
            const Vector& xn = axis.nodes();
            Vector fn(n);
            for (int i = 0; i < n; ++i)
                fn(i) = std::pow(xn(i), 7) - 2.0 * std::pow(xn(i), 4) + std::cos(w * xn(i)) + 0.7 * std::sin(w * xn(i));

            const Vector pts = Vector::LinSpaced(41, 0.0, 1.0);
            const auto [bp, dp] = axis.tables(pts);
            Vector exact_f(pts.size()), exact_df(pts.size());
            for (Eigen::Index i = 0; i < pts.size(); ++i) {
                const double x = pts(i);
                exact_f(i) = std::pow(x, 7) - 2.0 * std::pow(x, 4) + std::cos(w * x) + 0.7 * std::sin(w * x);
                exact_df(i) = 7.0 * std::pow(x, 6) - 8.0 * std::pow(x, 3) - w * std::sin(w * x) + 0.7 * w * std::cos(w * x);
            }
            CHECK_LE((bp * fn - exact_f).cwiseAbs().maxCoeff(), 1e-11);
            CHECK_LE((dp * fn - exact_df).cwiseAbs().maxCoeff(), 1e-9);
        }
    }
}

BSPF_TEST_CASE(modal_axis_mass_stiffness_and_four_bc_spectra) {
    const int n = 24;
    const ModalAxis axis(n, {NodeStrategy::GLL, 1.5});
    const Matrix M = axis.mass_matrix();
    const Matrix K = axis.stiffness_matrix();
    CHECK_LE((M - M.transpose()).cwiseAbs().maxCoeff(), 1e-15);
    CHECK_LE((K - K.transpose()).cwiseAbs().maxCoeff(), 1e-15);

    // Analytic L2 and H1 energy of u(x) = sin(pi x) on [0, 1]: int u^2 = 1/2, int (u')^2 = pi^2 / 2.
    Vector u(n);
    for (int i = 0; i < n; ++i) u(i) = std::sin(kPi * axis.nodes()(i));
    CHECK_NEAR(u.dot(M * u), 0.5, 1e-13);
    CHECK_NEAR(u.dot(K * u), 0.5 * kPi * kPi, 1e-12);

    // Exact lowest eigenvalues of d^2/dx^2 on [0, 1] for all 4 BC combinations:
    //   DD: -(k pi)^2 (k = 1, 2, ...)
    //   DN / ND: -((k + 0.5) pi)^2 (k = 0, 1, ...)
    //   NN: -(k pi)^2 (k = 0, 1, 2, ...)
    const Eigen1D dd = axis.eigen_1d(BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet);
    const Eigen1D dn = axis.eigen_1d(BoundaryCondition::Dirichlet, BoundaryCondition::Neumann);
    const Eigen1D nd = axis.eigen_1d(BoundaryCondition::Neumann, BoundaryCondition::Dirichlet);
    const Eigen1D nn = axis.eigen_1d(BoundaryCondition::Neumann, BoundaryCondition::Neumann);

    CHECK(dd.eigenvalues.size() == n - 2);
    CHECK(dn.eigenvalues.size() == n - 1);
    CHECK(nd.eigenvalues.size() == n - 1);
    CHECK(nn.eigenvalues.size() == n);

    // GeneralizedSelfAdjointEigenSolver returns eigenvalues of K ascending => -eigenvalues descending (largest = least negative).
    CHECK_NEAR(dd.eigenvalues(0), -kPi * kPi, 1e-11);
    CHECK_NEAR(dd.eigenvalues(1), -4.0 * kPi * kPi, 1e-10);
    CHECK_NEAR(dn.eigenvalues(0), -0.25 * kPi * kPi, 1e-11);
    CHECK_NEAR(dn.eigenvalues(1), -2.25 * kPi * kPi, 1e-10);
    CHECK_NEAR(nd.eigenvalues(0), -0.25 * kPi * kPi, 1e-11);
    CHECK_NEAR(nn.eigenvalues(0), 0.0, 1e-11);
    CHECK_NEAR(nn.eigenvalues(1), -kPi * kPi, 1e-11);

    // M-orthonormality: V^T M_free V == I.
    const Matrix M_ii = M.block(1, 1, n - 2, n - 2);
    CHECK_LE((dd.V.transpose() * M_ii * dd.V - Matrix::Identity(n - 2, n - 2)).cwiseAbs().maxCoeff(), 1e-12);
}

BSPF_TEST_CASE(modal_axis_invalid_options_rejected) {
    CHECK_THROWS(ModalAxis(6, {NodeStrategy::GLL, 1.5}), std::invalid_argument);
    CHECK_THROWS(ModalAxis(9, {NodeStrategy::GLL, 1.5}), std::invalid_argument);
    CHECK_THROWS(ModalAxis(8, {NodeStrategy::Symmetric, 1.5}), std::invalid_argument);
    CHECK_THROWS(ModalAxis(12, {NodeStrategy::GLL, 1.0}), std::invalid_argument);
    CHECK_THROWS(ModalAxis(12, {NodeStrategy::GLL, -1.5}), std::invalid_argument);
    const ModalAxis axis(12);
    Vector bad(1);
    bad << -0.1;
    CHECK_THROWS(axis.tables(bad), std::invalid_argument);
}

BSPF_TEST_MAIN("test_sem_axis")
