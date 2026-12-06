// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <limits>
#include <stdexcept>

#include "bspf/sem/curved_poisson.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

BSPF_TEST_CASE(curved_poisson_analytic_mms_and_gradient) {
    for (NodeStrategy strat : {NodeStrategy::Symmetric, NodeStrategy::GLL}) {
        CurvedPoissonSolver solver(CoonsMap2D::benchmark(), 32, 0, {strat, 1.5});
        const Matrix zero = Matrix::Zero(32, 32);

        // 1) Quadratic exact solution p = 1 + x^2 + y^2, -Delta p = -4.
        auto quad = [](const Point& x) { return 1.0 + x.squaredNorm(); };
        Matrix bdy = solver.sample_boundary(quad);
        auto sol = solver.solve(Matrix::Constant(32, 32, -4.0), bdy);
        CHECK_LE(solver.relative_l2(sol.pressure, quad), 2e-12);

        const Vector pts = Vector::LinSpaced(19, 0.0, 1.0);
        const PatchSamples ev = solver.evaluate(sol.pressure, pts, pts);
        double grad_err = 0.0;
        for (int i = 0; i < pts.size(); ++i) {
            for (int j = 0; j < pts.size(); ++j) {
                const Point pos = solver.patch().map(pts[i], pts[j]).position;
                grad_err = std::max(grad_err, std::hypot(ev.dx(i, j) - 2.0 * pos.x(), ev.dy(i, j) - 2.0 * pos.y()));
            }
        }
        CHECK_LE(grad_err, 3e-9);

        // 2) Harmonic boundary lift (tests cached boundary invalidation).
        auto harmonic = [](const Point& x) { return x.x() - 2.0 * x.y() + 0.3; };
        sol = solver.solve(zero, solver.sample_boundary(harmonic));
        CHECK_LE(solver.relative_l2(sol.pressure, harmonic), 2e-12);

        // 3) High-frequency analytic wave w = sin(13x + 7y + 0.4), -Delta w = (13^2 + 7^2) w.
        auto wave = [](const Point& x) { return std::sin(13.0 * x.x() + 7.0 * x.y() + 0.4); };
        const Matrix f = solver.sample([&](const Point& x) { return (13.0 * 13.0 + 7.0 * 7.0) * wave(x); });
        bdy = solver.sample_boundary(wave);
        sol = solver.solve(f, bdy);
        CHECK_LE(solver.relative_l2(sol.pressure, wave), 5e-11);

        // 4) Linearity on repeated solve and zero-data fast exit.
        const auto neg = solver.solve(-f, -bdy);
        CHECK_LE((neg.pressure + sol.pressure).norm(), 1e-10);
        const auto zsol = solver.solve(zero, zero);
        CHECK(zsol.iterations == 0 && zsol.pressure.isZero(0.0));
    }
}

BSPF_TEST_CASE(curved_poisson_p_convergence_and_custom_map) {
    // Custom smooth nonlinear curved domain (non-Coons analytic map).
    const double pi = std::acos(-1.0);
    Map2D map = [pi](double s, double t) {
        const double x = s + 0.08 * std::sin(pi * t);
        const double y = t + 0.06 * std::sin(pi * s);
        return Geometry2D{{x, y}, {1.0, 0.06 * pi * std::cos(pi * s)}, {0.08 * pi * std::cos(pi * t), 1.0}};
    };
    auto exact = [](const Point& p) { return std::exp(0.4 * p.x()) * std::sin(6.0 * p.x() - 5.0 * p.y() + 0.3); };
    auto rhs = [](const Point& p) {
        const double ex = std::exp(0.4 * p.x());
        const double arg = 6.0 * p.x() - 5.0 * p.y() + 0.3;
        const double s = std::sin(arg), c = std::cos(arg);
        // u_xx = (0.16 - 36) ex s + 4.8 ex c;  u_yy = -25 ex s => -Delta u = (61 - 0.16) ex s - 4.8 ex c.
        return ex * ((61.0 - 0.16) * s - 4.8 * c);
    };

    double prev_err = 1.0;
    for (int n : {16, 24, 32}) {
        CurvedPoissonSolver solver(map, n);
        const auto sol = solver.solve(solver.sample(rhs), solver.sample_boundary(exact));
        const double err = solver.relative_l2(sol.pressure, exact);
        CHECK(err < prev_err);
        prev_err = err;
    }
    CHECK_LE(prev_err, 1e-11);

    // Invalid RHS shape and NaN rejected.
    CurvedPoissonSolver s16(map, 16);
    CHECK_THROWS(s16.solve(Matrix::Zero(4, 4), Matrix::Zero(16, 16)), std::invalid_argument);
    Matrix nan_mat = Matrix::Zero(16, 16);
    nan_mat(0, 0) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(s16.solve(nan_mat, Matrix::Zero(16, 16)), std::invalid_argument);
}

BSPF_TEST_MAIN("test_sem_curved_poisson")
