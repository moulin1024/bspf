// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <stdexcept>
#include <vector>

#include "bspf/uniform/solver.hpp"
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

BSPF_TEST_CASE(helmholtz_1d_analytic_inhomogeneous_and_batch) {
    const int n = 64, batch = 3;
    const Grid grid({Line(linspace(0.0, 1.5, n))});
    const DirichletHelmholtzSolver solver(grid);
    const double alpha = 2.5, beta = 1.3;

    Field exact{{n, batch}, std::vector<double>(static_cast<size_t>(n * batch))};
    Field rhs{{n, batch}, std::vector<double>(static_cast<size_t>(n * batch))};
    for (int i = 0; i < n; ++i) {
        const double x = grid.line(0).x()(i);
        for (int b = 0; b < batch; ++b) {
            const double k = 1.8 + 0.7 * b;
            const double u = std::cos(k * x + 0.3) + 0.4 * x * x;
            const double d2u = -k * k * std::cos(k * x + 0.3) + 0.8;
            exact.data[static_cast<size_t>(i * batch + b)] = u;
            rhs.data[static_cast<size_t>(i * batch + b)] = alpha * u - beta * d2u;
        }
    }
    const FieldView ev = exact.view();
    const Field sol = solver.solve(rhs.view(), alpha, beta, &ev);
    double err = 0.0;
    for (size_t i = 0; i < sol.data.size(); ++i) err = std::max(err, std::abs(sol.data[i] - exact.data[i]));
    CHECK_LE(err, 1e-11);
}

BSPF_TEST_CASE(helmholtz_2d_analytic_homogeneous_and_inhomogeneous) {
    const int nx = 48, ny = 52;
    const Grid grid({Line(linspace(0.0, 1.3, nx)), Line(linspace(0.0, 0.9, ny))});
    const DirichletHelmholtzSolver solver(grid);

    // 1) Homogeneous Dirichlet Poisson (-Delta u = f).
    Field exact_h{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    Field rhs_h{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    const double kx = 2.0 * kPi / 1.3, ky = 3.0 * kPi / 0.9;
    for (int i = 0; i < nx; ++i) {
        const double x = grid.line(0).x()(i);
        for (int j = 0; j < ny; ++j) {
            const double y = grid.line(1).x()(j);
            const size_t idx = static_cast<size_t>(i * ny + j);
            exact_h.data[idx] = std::sin(kx * x) * std::sin(ky * y);
            rhs_h.data[idx] = (kx * kx + ky * ky) * exact_h.data[idx];
        }
    }
    const Field sol_h = solver.solve(rhs_h.view(), 0.0, 1.0);
    double err_h = 0.0;
    for (size_t i = 0; i < sol_h.data.size(); ++i) err_h = std::max(err_h, std::abs(sol_h.data[i] - exact_h.data[i]));
    CHECK_LE(err_h, 1e-9);

    // 2) Inhomogeneous Dirichlet screened Helmholtz (alpha u - beta Delta u = f).
    const double alpha = 3.2, beta = 0.7;
    Field exact{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    Field rhs{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    for (int i = 0; i < nx; ++i) {
        const double x = grid.line(0).x()(i);
        for (int j = 0; j < ny; ++j) {
            const double y = grid.line(1).x()(j);
            const size_t idx = static_cast<size_t>(i * ny + j);
            const double s = std::sin(2.1 * x + 1.7 * y + 0.4);
            exact.data[idx] = s + x * x - 0.5 * y * y + 0.3 * x * y;
            rhs.data[idx] = alpha * exact.data[idx] - beta * (-(2.1 * 2.1 + 1.7 * 1.7) * s + 1.0);
        }
    }
    const FieldView ev = exact.view();
    const Field sol = solver.solve(rhs.view(), alpha, beta, &ev);
    double err = 0.0;
    for (size_t i = 0; i < sol.data.size(); ++i) err = std::max(err, std::abs(sol.data[i] - exact.data[i]));
    CHECK_LE(err, 1e-11);
}

BSPF_TEST_CASE(poisson_3d_and_4d_analytic) {
    // 3D inhomogeneous Poisson.
    {
        const int n = 22;
        const Grid grid({Line(linspace(0.0, 1.0, n)), Line(linspace(0.0, 1.1, n)), Line(linspace(0.0, 0.9, n))});
        const DirichletHelmholtzSolver solver(grid);
        const Shape sh{n, n, n};
        const Eigen::Index vol = element_count(sh);
        Field exact{sh, std::vector<double>(static_cast<size_t>(vol))};
        Field rhs{sh, std::vector<double>(static_cast<size_t>(vol))};
        for (int i = 0; i < n; ++i) {
            const double x = grid.line(0).x()(i);
            for (int j = 0; j < n; ++j) {
                const double y = grid.line(1).x()(j);
                for (int k = 0; k < n; ++k) {
                    const double z = grid.line(2).x()(k);
                    const size_t idx = static_cast<size_t>((i * n + j) * n + k);
                    const double w = std::sin(1.7 * x + 1.3 * y - 1.1 * z + 0.2);
                    exact.data[idx] = w + 0.5 * x * x - 0.25 * y * y;
                    rhs.data[idx] = (1.7 * 1.7 + 1.3 * 1.3 + 1.1 * 1.1) * w - 0.5;
                }
            }
        }
        const FieldView ev = exact.view();
        const Field sol = solver.solve(rhs.view(), 0.0, 1.0, &ev);
        double err = 0.0;
        for (size_t i = 0; i < sol.data.size(); ++i) err = std::max(err, std::abs(sol.data[i] - exact.data[i]));
        CHECK_LE(err, 1e-10);
    }

    // 4D homogeneous Dirichlet Helmholtz.
    {
        const int n = 12;
        const Grid grid({Line(linspace(0.0, 1.0, n)), Line(linspace(0.0, 1.0, n)),
                         Line(linspace(0.0, 1.0, n)), Line(linspace(0.0, 1.0, n))});
        const DirichletHelmholtzSolver solver(grid);
        const Shape sh{n, n, n, n};
        const Eigen::Index vol = element_count(sh);
        Field exact{sh, std::vector<double>(static_cast<size_t>(vol))};
        Field rhs{sh, std::vector<double>(static_cast<size_t>(vol))};
        const double alpha = 1.5;
        const double factor = alpha + 4.0 * kPi * kPi;
        for (int i = 0; i < n; ++i) {
            const double sx = std::sin(kPi * grid.line(0).x()(i));
            for (int j = 0; j < n; ++j) {
                const double sy = std::sin(kPi * grid.line(1).x()(j));
                for (int k = 0; k < n; ++k) {
                    const double sz = std::sin(kPi * grid.line(2).x()(k));
                    for (int l = 0; l < n; ++l) {
                        const double sw = std::sin(kPi * grid.line(3).x()(l));
                        const size_t idx = static_cast<size_t>((((i * n + j) * n + k) * n) + l);
                        exact.data[idx] = sx * sy * sz * sw;
                        rhs.data[idx] = factor * exact.data[idx];
                    }
                }
            }
        }
        const Field sol = solver.solve(rhs.view(), alpha, 1.0);
        double err = 0.0;
        for (size_t i = 0; i < sol.data.size(); ++i) err = std::max(err, std::abs(sol.data[i] - exact.data[i]));
        CHECK_LE(err, 1e-6);
    }
}

BSPF_TEST_CASE(solver_invalid_inputs_rejected) {
    const Grid grid({Line(linspace(0.0, 1.0, 16)), Line(linspace(0.0, 1.0, 16))});
    const DirichletHelmholtzSolver solver(grid);
    Field rhs{{16, 16}, std::vector<double>(256, 0.0)};
    Field bad_rhs{{15, 16}, std::vector<double>(240, 0.0)};
    CHECK_THROWS(solver.solve(bad_rhs.view(), 0.0, 1.0), std::invalid_argument);
    CHECK_THROWS(solver.solve(rhs.view(), -1.0, 1.0), std::invalid_argument);
    CHECK_THROWS(solver.solve(rhs.view(), 0.0, 0.0), std::invalid_argument);
    const FieldView bad_v = bad_rhs.view();
    CHECK_THROWS(solver.solve(rhs.view(), 0.0, 1.0, &bad_v), std::invalid_argument);
}

BSPF_TEST_MAIN("test_uniform_solver")
