// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <stdexcept>
#include <vector>

#include "bspf/uniform/galerkin_line.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::uniform;

namespace {

const double kPi = std::acos(-1.0);

Vector linspace(double a, double b, int n) {
    Vector x(n);
    const double dx = (b - a) / (n - 1);
    for (int i = 0; i < n; ++i) x(i) = a + dx * i;
    x(n - 1) = b;
    return x;
}

}  // namespace

BSPF_TEST_CASE(mass_stiffness_symmetry_positivity_and_analytic_energy) {
    const double a = 0.0, b = 2.0;
    const int n = 65;
    const Line line(linspace(a, b, n));
    const GalerkinLine gl(line);

    // Analytic test functions u(x) = sin(pi x / 2), v(x) = cos(pi x) + 0.5 x.
    // Exact integrals on [0, 2]:
    //   int u^2 = 1,  int (u')^2 = pi^2 / 4.
    Matrix u(n, 2);
    for (int i = 0; i < n; ++i) {
        const double x = line.x()(i);
        u(i, 0) = std::sin(0.5 * kPi * x);
        u(i, 1) = std::cos(kPi * x) + 0.5 * x;
    }

    const Matrix Mu = gl.mass(u);
    const Matrix Ku = gl.stiffness(u);
    // Exact analytic L2 and H1 seminorm of u(:,0).
    CHECK_NEAR(u.col(0).dot(Mu.col(0)), 1.0, 1e-11);
    CHECK_NEAR(u.col(0).dot(Ku.col(0)), kPi * kPi / 4.0, 1e-10);

    // Exact symmetry: u^T M v == v^T M u and u^T K v == v^T K u.
    CHECK_NEAR(u.col(0).dot(Mu.col(1)), u.col(1).dot(Mu.col(0)), 1e-13);
    CHECK_NEAR(u.col(0).dot(Ku.col(1)), u.col(1).dot(Ku.col(0)), 1e-12);
}

BSPF_TEST_CASE(evaluate_project_adjointness_and_mass_solve) {
    const int n = 64;
    const Line line(linspace(-0.5, 1.5, n));
    const GalerkinLine gl(line);

    Matrix u(n, 2);
    for (int i = 0; i < n; ++i) {
        const double x = line.x()(i);
        u(i, 0) = std::sin(2.0 * x) + 0.3 * x * x;
        u(i, 1) = std::exp(-0.4 * x) * std::cos(1.7 * x);
    }

    // Adjoint identity: <Phi u, w * v_q> == <u, project(v_q)> for k = 0 and k = 1.
    const Vector& qp = gl.quadrature_points();
    const Vector& qw = gl.quadrature_weights();
    Matrix vq(qp.size(), 2);
    for (Eigen::Index i = 0; i < qp.size(); ++i) {
        vq(i, 0) = std::cos(1.3 * qp(i));
        vq(i, 1) = std::sin(2.1 * qp(i));
    }
    for (int k : {0, 1}) {
        const Matrix phi_u = gl.evaluate(u, k);
        const Matrix proj_v = gl.project(vq, k);
        const double lhs = (phi_u.col(0).array() * qw.array() * vq.col(0).array()).sum();
        const double rhs = u.col(0).dot(proj_v.col(0));
        CHECK_NEAR(lhs, rhs, 1e-12);
    }

    // solve_mass exact inverse for full mass M and interior block M_II.
    const Matrix Mu = gl.mass(u);
    CHECK_LE((gl.solve_mass(Mu, false) - u).cwiseAbs().maxCoeff(), 1e-11);

    Matrix u_int = Matrix::Zero(n, 2);
    u_int.middleRows(1, n - 2) = u.middleRows(1, n - 2);
    const Matrix M_ii_u = gl.mass(u_int).middleRows(1, n - 2);
    CHECK_LE((gl.solve_mass(M_ii_u, true) - u.middleRows(1, n - 2)).cwiseAbs().maxCoeff(), 1e-11);
}

BSPF_TEST_CASE(second_derivative_apply_and_interior_eigen) {
    const double L = 1.5;
    const int n = 80;
    const Line line(linspace(0.0, L, n));
    const GalerkinLine gl(line);

    // Analytic Dirichlet eigenfunction u(x) = sin(2 pi x / L), u'' = -(2 pi / L)^2 u.
    Matrix u(n, 1), exact_d2(n - 2, 1);
    const double lam_exact = -(2.0 * kPi / L) * (2.0 * kPi / L);
    for (int i = 0; i < n; ++i) u(i, 0) = std::sin(2.0 * kPi * line.x()(i) / L);
    for (int i = 1; i < n - 1; ++i) exact_d2(i - 1, 0) = lam_exact * u(i, 0);

    const Matrix w_fast = gl.second_derivative(u);
    const Matrix w_exact = gl.exact_second_derivative(u);
    CHECK_LE((w_fast - w_exact).cwiseAbs().maxCoeff(), 1e-10);
    CHECK_LE((w_fast - exact_d2).cwiseAbs().maxCoeff(), 1e-7);

    // apply_second_derivative with accumulate=true matches second_derivative.
    std::vector<double> acc(static_cast<size_t>(n - 2), 2.5);
    gl.apply_second_derivative(u.data(), 1, 1, acc.data(), true);
    for (int i = 0; i < n - 2; ++i) CHECK_NEAR(acc[static_cast<size_t>(i)], 2.5 + w_fast(i, 0), 1e-12);

    // interior_eigen: strictly negative real spectrum and V diag(lambda) V_inv == W_II.
    const Eigen1D eig = gl.interior_eigen();
    CHECK(eig.eigenvalues.size() == n - 2);
    CHECK(eig.eigenvalues.maxCoeff() < 0.0);
    CHECK_LE((eig.V * eig.V_inv - Matrix::Identity(n - 2, n - 2)).cwiseAbs().maxCoeff(), 1e-11);

    // Lowest Dirichlet eigenvalue matches -(pi / L)^2 analytically.
    CHECK_NEAR(eig.eigenvalues.maxCoeff(), -(kPi / L) * (kPi / L), 1e-9);
    // Applying V diag(lambda) V_inv to u_I matches W_II u_I.
    const Vector u_i = u.middleRows(1, n - 2);
    const Vector via_eig = eig.V * (eig.eigenvalues.asDiagonal() * (eig.V_inv * u_i));
    CHECK_LE((via_eig - w_fast.col(0)).cwiseAbs().maxCoeff(), 1e-9);
}

BSPF_TEST_MAIN("test_uniform_galerkin")
