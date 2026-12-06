// SPDX-License-Identifier: GPL-3.0-or-later
#include <atomic>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "bspf/uniform/grid.hpp"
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

double poly_val(double x, int deg, int deriv) {
    if (deriv > deg) return 0.0;
    double coeff = 1.0;
    for (int k = 0; k < deriv; ++k) coeff *= (deg - k);
    return coeff * std::pow(x, deg - deriv);
}

double poly_prim(double x, double a, int deg, int order) {
    // Exact left-anchored `order`-th antiderivative of x^deg on [a, b].
    if (order == 0) return std::pow(x, deg);
    // int_a^x (x - t)^(order-1) / (order-1)! * t^deg dt via binomial expansion of (x - t) or direct recurrence.
    // Simple exact closed-form for order 1..4 via exact integration of polynomial coefficients.
    std::vector<double> c(static_cast<size_t>(deg + order + 1), 0.0);
    c[static_cast<size_t>(deg)] = 1.0;
    for (int p = 0; p < order; ++p) {
        std::vector<double> next(c.size(), 0.0);
        for (size_t k = 0; k + 1 < c.size(); ++k)
            if (c[k] != 0.0) next[k + 1] = c[k] / static_cast<double>(k + 1);
        double at_a = 0.0;
        for (size_t k = 0; k < next.size(); ++k) at_a += next[k] * std::pow(a, static_cast<int>(k));
        next[0] -= at_a;
        c = std::move(next);
    }
    double out = 0.0;
    for (size_t k = 0; k < c.size(); ++k) out += c[k] * std::pow(x, static_cast<int>(k));
    return out;
}

}  // namespace

BSPF_TEST_CASE(differentiate_and_integrate_analytic_1d_to_4d) {
    const double a = -0.5, b = 1.1;
    // Test ranks 1..4 on separable analytic polynomial + trigonometric products.
    for (int rank = 1; rank <= 4; ++rank) {
        const int n = (rank <= 2) ? 33 : (rank == 3 ? 19 : 15);
        std::vector<Line> lines;
        for (int d = 0; d < rank; ++d) lines.emplace_back(linspace(a, b, n));
        const Grid grid(std::move(lines));
        const Shape sh = grid.shape();
        const Eigen::Index vol = element_count(sh);

        const int degs[4] = {4, 3, 2, 3};
        const int d_ord[4] = {2, 1, 1, 2};
        const int i_ord[4] = {1, 2, 1, 1};
        std::vector<int> d_orders(d_ord, d_ord + rank);
        std::vector<int> i_orders(i_ord, i_ord + rank);

        Field f{sh, std::vector<double>(static_cast<size_t>(vol))};
        std::vector<double> df_exact(static_cast<size_t>(vol));
        std::vector<double> if_exact(static_cast<size_t>(vol));

        for (Eigen::Index idx = 0; idx < vol; ++idx) {
            Eigen::Index rem = idx;
            double fv = 1.0, dv = 1.0, iv = 1.0;
            for (int d = rank - 1; d >= 0; --d) {
                const Eigen::Index c = rem % n;
                rem /= n;
                const double x = grid.line(d).x()(c);
                fv *= poly_val(x, degs[d], 0);
                dv *= poly_val(x, degs[d], d_orders[static_cast<size_t>(d)]);
                iv *= poly_prim(x, a, degs[d], i_orders[static_cast<size_t>(d)]);
            }
            f.data[static_cast<size_t>(idx)] = fv;
            df_exact[static_cast<size_t>(idx)] = dv;
            if_exact[static_cast<size_t>(idx)] = iv;
        }

        const Field df = differentiate(grid, f.view(), d_orders);
        double d_err = 0.0;
        for (size_t i = 0; i < df.data.size(); ++i) d_err = std::max(d_err, std::abs(df.data[i] - df_exact[i]));
        const double d_tol = (rank <= 2) ? 1e-8 : (rank == 3 ? 1e-6 : 1e-4);
        CHECK_LE(d_err, d_tol);

        // In-place differentiate_into matches out-of-place differentiate.
        Field df_inplace = f;
        differentiate_into(grid, df_inplace.view(), d_orders, df_inplace.data);
        double ip_err = 0.0;
        for (size_t i = 0; i < df.data.size(); ++i) ip_err = std::max(ip_err, std::abs(df_inplace.data[i] - df.data[i]));
        CHECK_LE(ip_err, 1e-14);

        const Field prim = integrate(grid, f.view(), i_orders);
        double i_err = 0.0;
        for (size_t i = 0; i < prim.data.size(); ++i) i_err = std::max(i_err, std::abs(prim.data[i] - if_exact[i]));
        CHECK_LE(i_err, 1e-9);
    }
}

BSPF_TEST_CASE(laplacian_weak_laplacian_interpolate_box_integrate_and_pair) {
    const int nx = 24, ny = 22, nz = 20;
    const Grid grid({Line(linspace(0.0, 1.0, nx)), Line(linspace(0.0, 1.2, ny)), Line(linspace(0.0, 0.9, nz))});
    const Shape sh{nx, ny, nz};
    const Eigen::Index vol = element_count(sh);

    Field u{sh, std::vector<double>(static_cast<size_t>(vol))};
    Field lap_exact{sh, std::vector<double>(static_cast<size_t>(vol))};
    Field wall_vals{sh, std::vector<double>(static_cast<size_t>(vol), 0.0)};

    // Analytic Dirichlet mode + harmonic part: u(x,y,z) = sin(pi x) sin(pi y / 1.2) sin(pi z / 0.9) + x - 2y + 3z.
    const double lx = kPi, ly = kPi / 1.2, lz = kPi / 0.9;
    const double lam = -(lx * lx + ly * ly + lz * lz);
    for (int i = 0; i < nx; ++i) {
        const double x = grid.line(0).x()(i);
        for (int j = 0; j < ny; ++j) {
            const double y = grid.line(1).x()(j);
            for (int k = 0; k < nz; ++k) {
                const double z = grid.line(2).x()(k);
                const size_t idx = static_cast<size_t>((i * ny + j) * nz + k);
                const double s = std::sin(lx * x) * std::sin(ly * y) * std::sin(lz * z);
                u.data[idx] = s + x - 2.0 * y + 3.0 * z;
                lap_exact.data[idx] = lam * s;
            }
        }
    }

    const Field lap = grid.laplacian(u.view());
    std::vector<double> lap_buf(static_cast<size_t>(vol));
    grid.laplacian_into(u.view(), lap_buf);
    double lap_err = 0.0, into_err = 0.0;
    for (size_t idx = 0; idx < lap.data.size(); ++idx) {
        lap_err = std::max(lap_err, std::abs(lap.data[idx] - lap_exact.data[idx]));
        into_err = std::max(into_err, std::abs(lap_buf[idx] - lap.data[idx]));
    }
    CHECK_LE(lap_err, 5e-5);
    CHECK_LE(into_err, 1e-14);
    CHECK_THROWS(grid.laplacian_into(u.view(), u.data), std::invalid_argument);

    // Weak Laplacian matches analytic Laplacian in the interior (walls = 0).
    std::vector<double> wlap_buf(static_cast<size_t>(vol));
    const FieldView wall_view = wall_vals.view();
    grid.weak_laplacian_into(u.view(), wlap_buf, &wall_view);
    double w_err = 0.0;
    for (int i = 1; i < nx - 1; ++i)
        for (int j = 1; j < ny - 1; ++j)
            for (int k = 1; k < nz - 1; ++k) {
                const size_t idx = static_cast<size_t>((i * ny + j) * nz + k);
                w_err = std::max(w_err, std::abs(wlap_buf[idx] - lap_exact.data[idx]));
            }
    CHECK_LE(w_err, 2e-6);

    // 3D box integral against analytic integral:
    // int_0^1 sin(pi x) dx = 2/pi, int_0^1.2 sin(pi y/1.2) dy = 2.4/pi, int_0^0.9 sin(pi z/0.9) dz = 1.8/pi.
    // int (x - 2y + 3z) dV = (0.5 - 1.2 + 1.35) * (1 * 1.2 * 0.9) = 0.65 * 1.08.
    const double exact_box_int = (2.0 / kPi) * (2.4 / kPi) * (1.8 / kPi) + 0.65 * 1.08;
    const Field box_i = grid.integrate(u.view());
    CHECK_NEAR(box_i.data[0], exact_box_int, 1e-10);

    // 3D interpolation on interior points.
    const Vector px = Vector::LinSpaced(5, 0.1, 0.9);
    const Vector py = Vector::LinSpaced(4, 0.1, 1.1);
    const Vector pz = Vector::LinSpaced(3, 0.1, 0.8);
    const Field interp = grid.interpolate(u.view(), {px, py, pz});
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 3; ++k) {
                const double ex = std::sin(lx * px(i)) * std::sin(ly * py(j)) * std::sin(lz * pz(k)) +
                                  px(i) - 2.0 * py(j) + 3.0 * pz(k);
                CHECK_NEAR(interp.data[static_cast<size_t>((i * 4 + j) * 3 + k)], ex, 1e-9);
            }

    // apply_along_pair matches individual partial calls on every axis.
    for (int a = 0; a < 3; ++a) {
        const auto [p1, p2] = apply_along_pair(grid.derivative(a, 1), grid.derivative(a, 2), u.view(), a);
        std::vector<int> o1(3, 0), o2(3, 0);
        o1[static_cast<size_t>(a)] = 1;
        o2[static_cast<size_t>(a)] = 2;
        const Field r1 = grid.partial(u.view(), o1);
        const Field r2 = grid.partial(u.view(), o2);
        for (size_t idx = 0; idx < p1.data.size(); ++idx) {
            CHECK_NEAR(p1.data[idx], r1.data[idx], 1e-14);
            CHECK_NEAR(p2.data[idx], r2.data[idx], 1e-14);
        }
    }
}

BSPF_TEST_CASE(mixed_periodic_bspf_complex_and_thread_safety) {
    const int nx = 48, ny = 49;
    Vector xp(nx);
    for (int i = 0; i < nx; ++i) xp(i) = 2.0 * kPi * i / nx;
    const Grid grid({Line::periodic(xp), Line(linspace(-1.0, 1.0, ny))});

    // Complex analytic wave: u(x, y) = exp(i * (2x + 1.5y))
    ComplexField uc{{nx, ny}, std::vector<Complex>(static_cast<size_t>(nx * ny))};
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
            uc.data[static_cast<size_t>(i * ny + j)] = std::exp(Complex(0.0, 2.0 * xp(i) + 1.5 * grid.line(1).x()(j)));

    const ComplexField lap_c = grid.laplacian(uc.view());
    const double exact_factor = -(4.0 + 2.25);
    double err = 0.0;
    for (size_t idx = 0; idx < uc.data.size(); ++idx)
        err = std::max(err, std::abs(lap_c.data[idx] - exact_factor * uc.data[idx]));
    CHECK_LE(err, 1e-8);

    // Concurrent multi-caller thread safety on shared Grid.
    Field ur{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    for (size_t idx = 0; idx < ur.data.size(); ++idx) ur.data[idx] = uc.data[idx].real();
    const Field ref = grid.laplacian(ur.view());

    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            for (int iter = 0; iter < 5; ++iter) {
                const Field got = grid.laplacian(ur.view());
                for (size_t idx = 0; idx < got.data.size(); ++idx)
                    if (std::abs(got.data[idx] - ref.data[idx]) > 1e-13) ++bad;
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(bad.load() == 0);
}

BSPF_TEST_MAIN("test_uniform_grid")
