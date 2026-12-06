// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "bspf/sem/solver.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

namespace {
const double kPi = std::acos(-1.0);
}

BSPF_TEST_CASE(box_solver_2d_analytic_dirichlet_poisson_and_helmholtz) {
    const double Lx = 1.4, Ly = 0.9;
    const ModalAxis ax(20), ay(18);
    const BoxHelmholtzSolver solver({
        {ax, Lx, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
        {ay, Ly, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
    });
    const Quadrature qx = gauss_legendre((3 * ax.size()) / 2);
    const Quadrature qy = gauss_legendre((3 * ay.size()) / 2);

    auto u_fn = [](double x, double y) { return std::sin(2.3 * x + 1.6 * y + 0.2) + x * x - 0.5 * y * y; };
    auto lap_fn = [](double x, double y) { return -(2.3 * 2.3 + 1.6 * 1.6) * std::sin(2.3 * x + 1.6 * y + 0.2) + 1.0; };

    Matrix bdy(ax.size(), ay.size());
    for (int i = 0; i < ax.size(); ++i)
        for (int j = 0; j < ay.size(); ++j) bdy(i, j) = u_fn(Lx * ax.nodes()[i], Ly * ay.nodes()[j]);

    // 1) Inhomogeneous Poisson (-Delta u = f).
    Matrix f_p(qx.nodes.size(), qy.nodes.size());
    for (int i = 0; i < qx.nodes.size(); ++i)
        for (int j = 0; j < qy.nodes.size(); ++j) f_p(i, j) = -lap_fn(Lx * qx.nodes[i], Ly * qy.nodes[j]);
    const Matrix u_p = solver.solve_2d(f_p, 0.0, 1.0, &bdy);
    CHECK_LE((u_p - bdy).cwiseAbs().maxCoeff(), 1e-11);

    // 2) Inhomogeneous complex damped Helmholtz (-Delta u - k^2 u = f, alpha = -k^2).
    const Complex k(4.2, 0.25);
    const Complex alpha = -(k * k);
    ComplexMatrix f_c(qx.nodes.size(), qy.nodes.size());
    for (int i = 0; i < qx.nodes.size(); ++i)
        for (int j = 0; j < qy.nodes.size(); ++j) {
            const double x = Lx * qx.nodes[i], y = Ly * qy.nodes[j];
            f_c(i, j) = alpha * u_fn(x, y) - lap_fn(x, y);
        }
    const ComplexMatrix bdy_c = bdy.cast<Complex>();
    const ComplexMatrix u_c = solver.solve_2d(f_c, alpha, {1.0, 0.0}, &bdy_c);
    CHECK_LE((u_c - bdy_c).cwiseAbs().maxCoeff(), 1e-11);
}

BSPF_TEST_CASE(box_solver_2d_mixed_bc_and_3d_weak_batch) {
    // 1) 2D mixed DN x ND analytic eigenfunction:
    //    u(x, y) = sin(3 pi x / (2 Lx)) * cos(5 pi y / (2 Ly))
    //    Satisfies u(0,y)=0, u_x(Lx,y)=0 (DN) and u_y(x,0)=0, u(x,Ly)=0 (ND).
    const double Lx = 1.2, Ly = 0.8;
    const ModalAxis ax(20), ay(20);
    const BoxHelmholtzSolver mixed({
        {ax, Lx, BoundaryCondition::Dirichlet, BoundaryCondition::Neumann, 0},
        {ay, Ly, BoundaryCondition::Neumann, BoundaryCondition::Dirichlet, 0},
    });
    const Quadrature qx = gauss_legendre(30), qy = gauss_legendre(30);
    const double kx = 1.5 * kPi / Lx, ky = 2.5 * kPi / Ly;
    const Complex alpha(-7.0, 0.5);
    ComplexMatrix f_q(30, 30);
    for (int i = 0; i < 30; ++i)
        for (int j = 0; j < 30; ++j)
            f_q(i, j) = (alpha + kx * kx + ky * ky) * std::sin(kx * Lx * qx.nodes[i]) * std::cos(ky * Ly * qy.nodes[j]);
    const ComplexMatrix sol = mixed.solve_2d(f_q, alpha, {1.0, 0.0});
    ComplexMatrix exact(20, 20);
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            exact(i, j) = std::sin(kx * Lx * ax.nodes()[i]) * std::cos(ky * Ly * ay.nodes()[j]);
    CHECK_LE((sol - exact).cwiseAbs().maxCoeff(), 5e-11);

    // 2) 3D homogeneous Dirichlet screened Helmholtz via solve_weak_into with batch = 2.
    const ModalAxis a3(14);
    const BoxHelmholtzSolver box3({
        {a3, 1.0, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
        {a3, 1.0, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
        {a3, 1.0, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
    });
    const Quadrature q3 = gauss_legendre(21);
    const Matrix b_int = a3.tables(q3.nodes).first.middleCols(1, 12);
    const double alpha3 = 2.0;
    const int batch = 2;
    const int nf = 12;
    // Separable analytic modes: batch 0 -> sin(pi x) sin(pi y) sin(pi z),
    //                           batch 1 -> sin(2 pi x) sin(pi y) sin(pi z).
    std::vector<double> rhs_w(static_cast<size_t>(nf * nf * nf * batch));
    std::vector<double> exact3(static_cast<size_t>(nf * nf * nf * batch));
    Vector p1(21), p2(21);
    for (int i = 0; i < 21; ++i) {
        p1(i) = q3.weights[i] * std::sin(kPi * q3.nodes[i]);
        p2(i) = q3.weights[i] * std::sin(2.0 * kPi * q3.nodes[i]);
    }
    const Vector r1 = b_int.transpose() * p1;
    const Vector r2 = b_int.transpose() * p2;
    for (int i = 0; i < nf; ++i) {
        const double sx1 = std::sin(kPi * a3.nodes()[i + 1]);
        const double sx2 = std::sin(2.0 * kPi * a3.nodes()[i + 1]);
        for (int j = 0; j < nf; ++j) {
            const double sy = std::sin(kPi * a3.nodes()[j + 1]);
            for (int k = 0; k < nf; ++k) {
                const double sz = std::sin(kPi * a3.nodes()[k + 1]);
                const size_t base = static_cast<size_t>(((i * nf + j) * nf + k) * batch);
                exact3[base + 0] = sx1 * sy * sz;
                exact3[base + 1] = sx2 * sy * sz;
                rhs_w[base + 0] = (alpha3 + 3.0 * kPi * kPi) * r1(i) * r1(j) * r1(k);
                rhs_w[base + 1] = (alpha3 + 6.0 * kPi * kPi) * r2(i) * r1(j) * r1(k);
            }
        }
    }
    std::vector<double> sol3(exact3.size());
    box3.solve_weak_into(rhs_w.data(), sol3.data(), alpha3, 1.0, batch);
    double err3 = 0.0;
    for (size_t i = 0; i < sol3.size(); ++i) err3 = std::max(err3, std::abs(sol3[i] - exact3[i]));
    CHECK_LE(err3, 5e-9);

    // Pure Neumann with alpha == 0 is singular and rejected cleanly.
    const BoxHelmholtzSolver pure_n({
        {a3, 1.0, BoundaryCondition::Neumann, BoundaryCondition::Neumann, 0},
        {a3, 1.0, BoundaryCondition::Neumann, BoundaryCondition::Neumann, 0},
    });
    CHECK_THROWS(pure_n.solve_2d(Matrix::Ones(21, 21), 0.0, 1.0), std::runtime_error);
}

BSPF_TEST_MAIN("test_sem_box_solver")
