// SPDX-License-Identifier: GPL-3.0-or-later
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

#include "bspf/core/geometry.hpp"
#include "../../src/core/parallel.hpp"
#include "test_harness.hpp"

using namespace bspf::core;

BSPF_TEST_CASE(spline_curve_exact_bezier_and_extension) {
    // Cubic Bezier curve C(s) = (s, s^3 - s^2 + 0.5 s) has exact Bernstein control points:
    // P0=(0,0), P1=(1/3, 1/6), P2=(2/3, 0), P3=(1, 0.5).
    Matrix cp(4, 2);
    cp << 0.0, 0.0,
          1.0 / 3.0, 1.0 / 6.0,
          2.0 / 3.0, 0.0,
          1.0, 0.5;
    const SplineCurve curve(cp, 3);
    const Vector s = Vector::LinSpaced(17, 0.0, 1.0);
    const Matrix p = curve.evaluate(s, 0);
    const Matrix dp = curve.evaluate(s, 1);
    const Matrix d2p = curve.evaluate(s, 2);
    for (Eigen::Index i = 0; i < s.size(); ++i) {
        const double u = s(i);
        CHECK_NEAR(p(i, 0), u, 1e-14);
        CHECK_NEAR(p(i, 1), u * u * u - u * u + 0.5 * u, 1e-14);
        CHECK_NEAR(dp(i, 0), 1.0, 1e-14);
        CHECK_NEAR(dp(i, 1), 3.0 * u * u - 2.0 * u + 0.5, 1e-14);
        CHECK_NEAR(d2p(i, 0), 0.0, 1e-14);
        CHECK_NEAR(d2p(i, 1), 6.0 * u - 2.0, 1e-13);
    }

    // Extended polynomial continuation outside [0, 1] is exact for a single cubic Bezier.
    Vector ext(4);
    ext << -0.3, -0.1, 1.1, 1.4;
    const Matrix pe = curve.evaluate_extended(ext, 0);
    const Matrix dpe = curve.evaluate_extended(ext, 1);
    for (Eigen::Index i = 0; i < ext.size(); ++i) {
        const double u = ext(i);
        CHECK_NEAR(pe(i, 0), u, 1e-13);
        CHECK_NEAR(pe(i, 1), u * u * u - u * u + 0.5 * u, 1e-13);
        CHECK_NEAR(dpe(i, 1), 3.0 * u * u - 2.0 * u + 0.5, 1e-13);
    }

    CHECK_THROWS(curve.evaluate(ext, 0), std::invalid_argument);
    CHECK_THROWS(SplineCurve(Matrix::Zero(3, 2), 3), std::invalid_argument);
}

BSPF_TEST_CASE(distribution_exact_bernstein_and_validation) {
    // Quadratic Bernstein psi(s) = (1-s)^2*0 + 2s(1-s)*0.25 + s^2*1 = 0.5 s + 0.5 s^2.
    Vector c(3);
    c << 0.0, 0.25, 1.0;
    const Distribution d(c);
    CHECK(!d.identity());
    for (double s : {0.0, 0.25, 0.7, 1.0}) {
        double v[3];
        d.evaluate(s, v);
        CHECK_NEAR(v[0], 0.5 * s + 0.5 * s * s, 1e-15);
        CHECK_NEAR(v[1], 0.5 + s, 1e-15);
        CHECK_NEAR(v[2], 1.0, 1e-15);
    }

    // Non-monotone distribution rejected.
    Vector bad(3);
    bad << 0.0, 1.5, 1.0;
    CHECK_THROWS(Distribution(bad), std::invalid_argument);
    Vector bad_end(2);
    bad_end << 0.1, 1.0;
    CHECK_THROWS(Distribution(bad_end), std::invalid_argument);
}

BSPF_TEST_CASE(coons_map_analytic_geometry_and_validation) {
    // Exact quadratic warped box:
    //   X(s, t) = (s + 0.2 t (1 - t), t + 0.15 s (1 - s))
    // Four boundary curves are exact cubic Beziers, and the Coons map reproduces X(s, t) identically!
    auto quad_to_cubic = [](Point a, Point m, Point b) -> Cubic {
        // Degree elevation from quadratic Bezier (a, m, b) to cubic Bezier.
        return {a, (a + 2.0 * m) / 3.0, (b + 2.0 * m) / 3.0, b};
    };
    // bottom: (s, 0.15 s(1-s)) => quad control (0,0), (0.5, 0.075), (1,0)
    // top:    (s, 1 + 0.15 s(1-s))
    // left:   (0.2 t(1-t), t) => quad control (0,0), (0.1, 0.5), (0,1)
    // right:  (1 + 0.2 t(1-t), t)
    const CoonsMap2D coons = CoonsMap2D::from_cubics(
        quad_to_cubic({0.0, 0.0}, {0.5, 0.075}, {1.0, 0.0}),
        quad_to_cubic({0.0, 1.0}, {0.5, 1.075}, {1.0, 1.0}),
        quad_to_cubic({0.0, 0.0}, {0.1, 0.5}, {0.0, 1.0}),
        quad_to_cubic({1.0, 0.0}, {1.1, 0.5}, {1.0, 1.0}));

    for (double s : {0.0, 0.23, 0.67, 1.0}) {
        for (double t : {0.0, 0.31, 0.82, 1.0}) {
            const Geometry2D g = coons.map(s, t);
            CHECK_NEAR(g.position.x(), s + 0.2 * t * (1.0 - t), 1e-14);
            CHECK_NEAR(g.position.y(), t + 0.15 * s * (1.0 - s), 1e-14);
            CHECK_NEAR(g.ds.x(), 1.0, 1e-14);
            CHECK_NEAR(g.ds.y(), 0.15 * (1.0 - 2.0 * s), 1e-14);
            CHECK_NEAR(g.dt.x(), 0.2 * (1.0 - 2.0 * t), 1e-14);
            CHECK_NEAR(g.dt.y(), 1.0, 1e-14);
            const double exact_j = 1.0 - 0.03 * (1.0 - 2.0 * s) * (1.0 - 2.0 * t);
            CHECK_NEAR(checked_jacobian(g), exact_j, 1e-14);
        }
    }

    // Mismatched corners rejected.
    CHECK_THROWS(CoonsMap2D::from_cubics(
        Cubic{Point{0, 0}, Point{0.3, 0}, Point{0.7, 0}, Point{1, 0}},
        Cubic{Point{0, 1}, Point{0.3, 1}, Point{0.7, 1}, Point{1, 1}},
        Cubic{Point{0.1, 0}, Point{0, 0.3}, Point{0, 0.7}, Point{0, 1}},
        Cubic{Point{1, 0}, Point{1, 0.3}, Point{1, 0.7}, Point{1, 1}}),
        std::invalid_argument);

    // Negative/zero Jacobian rejected.
    CHECK_THROWS(checked_jacobian(Geometry2D{{0, 0}, {1, 0}, {0, -1}}), std::invalid_argument);
    CHECK_THROWS(checked_jacobian(Geometry2D{{0, 0}, {1, 0}, {2, 0}}), std::invalid_argument);
}

BSPF_TEST_CASE(thread_pool_exactness_nesting_and_exceptions) {
    // 1) Exact deterministic range coverage & sum.
    const Eigen::Index N = 4096;
    std::vector<Eigen::Index> out(static_cast<size_t>(N), -1);
    detail::parallel_for(N, [&](Eigen::Index b, Eigen::Index e) {
        for (Eigen::Index i = b; i < e; ++i) out[static_cast<size_t>(i)] = i * i;
    });
    for (Eigen::Index i = 0; i < N; ++i) CHECK(out[static_cast<size_t>(i)] == i * i);

    // 2) Nested parallel_for must not deadlock.
    std::vector<int> nested(64, 0);
    detail::parallel_for(8, [&](Eigen::Index i0, Eigen::Index i1) {
        for (Eigen::Index i = i0; i < i1; ++i) {
            detail::parallel_for(8, [&](Eigen::Index j0, Eigen::Index j1) {
                for (Eigen::Index j = j0; j < j1; ++j) nested[static_cast<size_t>(i * 8 + j)] = 1;
            });
        }
    });
    for (int v : nested) CHECK(v == 1);

    // 3) Worker exceptions propagate cleanly back to the caller.
    CHECK_THROWS(detail::parallel_for(128, [](Eigen::Index b, Eigen::Index e) {
        if (b <= 64 && 64 < e) throw std::runtime_error("intentional worker error");
    }), std::runtime_error);

    // 4) Multiple external threads invoking parallel_for concurrently stay safe and exact.
    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t) {
        callers.emplace_back([&, t] {
            std::vector<int> local(512, 0);
            detail::parallel_for(512, [&](Eigen::Index b, Eigen::Index e) {
                for (Eigen::Index i = b; i < e; ++i) local[static_cast<size_t>(i)] = static_cast<int>(i) + t;
            });
            for (int i = 0; i < 512; ++i)
                if (local[static_cast<size_t>(i)] != i + t) ++failures;
        });
    }
    for (auto& th : callers) th.join();
    CHECK(failures.load() == 0);
}

BSPF_TEST_MAIN("test_core_geometry")
