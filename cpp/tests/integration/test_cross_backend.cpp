// SPDX-License-Identifier: GPL-3.0-or-later
// Cross-backend consistency tests verifying bspf::uniform and bspf::sem agree
// against shared closed-form analytic solutions on identical boxes and curved Coons domains.
#include <cmath>
#include <vector>

#include "bspf/core/geometry.hpp"
#include "bspf/sem/curved_poisson.hpp"
#include "bspf/sem/patch.hpp"
#include "bspf/sem/solver.hpp"
#include "bspf/uniform/mapped.hpp"
#include "bspf/uniform/solver.hpp"
#include "test_harness.hpp"

using namespace bspf::core;

BSPF_TEST_CASE(box_helmholtz_uniform_and_sem_agree_with_analytic) {
    // Shared analytic solution on [0, Lx] x [0, Ly]:
    //   u(x, y) = sin(2.4 x + 1.8 y + 0.3) + 0.5 x^2 - 0.3 y^2
    //   (alpha * I - beta * Delta) u = f.
    const double Lx = 1.25, Ly = 0.9;
    const double alpha = 2.0, beta = 0.8;
    auto u_fn = [](double x, double y) { return std::sin(2.4 * x + 1.8 * y + 0.3) + 0.5 * x * x - 0.3 * y * y; };
    auto f_fn = [=](double x, double y) {
        const double u = u_fn(x, y);
        const double lap = -(2.4 * 2.4 + 1.8 * 1.8) * std::sin(2.4 * x + 1.8 * y + 0.3) + 0.4;
        return alpha * u - beta * lap;
    };

    // 1) Solve via bspf::uniform::DirichletHelmholtzSolver on uniform 48 x 44 grid.
    const int nx_u = 48, ny_u = 44;
    const Vector xu = Vector::LinSpaced(nx_u, 0.0, Lx);
    const Vector yu = Vector::LinSpaced(ny_u, 0.0, Ly);
    const bspf::uniform::Grid ugrid({bspf::uniform::Line(xu), bspf::uniform::Line(yu)});
    const bspf::uniform::DirichletHelmholtzSolver usolver(ugrid);

    Field rhs_u{{nx_u, ny_u}, std::vector<double>(static_cast<size_t>(nx_u * ny_u))};
    Field bdy_u{{nx_u, ny_u}, std::vector<double>(static_cast<size_t>(nx_u * ny_u))};
    for (int i = 0; i < nx_u; ++i)
        for (int j = 0; j < ny_u; ++j) {
            rhs_u.data[static_cast<size_t>(i * ny_u + j)] = f_fn(xu[i], yu[j]);
            bdy_u.data[static_cast<size_t>(i * ny_u + j)] = u_fn(xu[i], yu[j]);
        }
    const FieldView bdy_uv = bdy_u.view();
    const Field sol_u = usolver.solve(rhs_u.view(), alpha, beta, &bdy_uv);

    // 2) Solve via bspf::sem::BoxHelmholtzSolver on 22 x 20 GLL modal-harmonic grid.
    const bspf::sem::ModalAxis ax(22), ay(20);
    const bspf::sem::BoxHelmholtzSolver ssolver({
        {ax, Lx, bspf::sem::BoundaryCondition::Dirichlet, bspf::sem::BoundaryCondition::Dirichlet, 0},
        {ay, Ly, bspf::sem::BoundaryCondition::Dirichlet, bspf::sem::BoundaryCondition::Dirichlet, 0},
    });
    const Quadrature qx = gauss_legendre(33), qy = gauss_legendre(30);
    Matrix f_q(33, 30);
    for (int i = 0; i < 33; ++i)
        for (int j = 0; j < 30; ++j) f_q(i, j) = f_fn(Lx * qx.nodes[i], Ly * qy.nodes[j]);
    Matrix bdy_s(22, 20);
    for (int i = 0; i < 22; ++i)
        for (int j = 0; j < 20; ++j) bdy_s(i, j) = u_fn(Lx * ax.nodes()[i], Ly * ay.nodes()[j]);
    const Matrix sol_s = ssolver.solve_2d(f_q, alpha, beta, &bdy_s);

    // 3) Evaluate BOTH solutions at identical physical probe points and compare to analytic & to each other.
    const Vector px = Vector::LinSpaced(11, 0.05 * Lx, 0.95 * Lx);
    const Vector py = Vector::LinSpaced(11, 0.05 * Ly, 0.95 * Ly);
    const Field u_probe = ugrid.interpolate(sol_u.view(), {px, py});
    const Matrix bx = ax.tables(px / Lx).first;
    const Matrix by = ay.tables(py / Ly).first;
    const Matrix s_probe = bx * sol_s * by.transpose();

    double err_u = 0.0, err_s = 0.0, err_cross = 0.0;
    for (int i = 0; i < 11; ++i) {
        for (int j = 0; j < 11; ++j) {
            const double ex = u_fn(px[i], py[j]);
            const double uv = u_probe.data[static_cast<size_t>(i * 11 + j)];
            const double sv = s_probe(i, j);
            err_u = std::max(err_u, std::abs(uv - ex));
            err_s = std::max(err_s, std::abs(sv - ex));
            err_cross = std::max(err_cross, std::abs(uv - sv));
        }
    }
    CHECK_LE(err_u, 1e-11);
    CHECK_LE(err_s, 1e-11);
    CHECK_LE(err_cross, 1e-11);
}

BSPF_TEST_CASE(shared_coons_map_curved_gradient_and_poisson_cross_check) {
    // Shared CoonsMap2D::benchmark() geometry passed directly to BOTH uniform::MappedGrid2D and sem::CurvedPatch!
    const CoonsMap2D coons = CoonsMap2D::benchmark();
    auto u_fn = [](const Point& p) { return std::sin(3.0 * p.x() - 2.0 * p.y() + 0.5) + 0.3 * p.x() * p.x(); };
    auto ux_fn = [](const Point& p) { return 3.0 * std::cos(3.0 * p.x() - 2.0 * p.y() + 0.5) + 0.6 * p.x(); };
    auto uy_fn = [](const Point& p) { return -2.0 * std::cos(3.0 * p.x() - 2.0 * p.y() + 0.5); };

    // 1) uniform::MappedGrid2D strong-form physical gradient on 36 x 36 grid.
    const int nu = 36;
    const bspf::uniform::MappedGrid2D mg(coons.bottom(), coons.right(), coons.top(), coons.left(), nu, nu);
    Field fu{{nu, nu}, std::vector<double>(static_cast<size_t>(nu * nu))};
    for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nu; ++j) fu.data[static_cast<size_t>(i * nu + j)] = u_fn({mg.x()(i, j), mg.y()(i, j)});
    const auto [gx_u, gy_u] = mg.gradient(fu.view());

    // 2) sem::CurvedPatch physical gradient evaluated at the exact same uniform reference nodes!
    const bspf::sem::CurvedPatch patch(bspf::sem::ModalAxis(24), coons);
    const Matrix fs = patch.sample(u_fn);
    const Vector ref_pts = Vector::LinSpaced(nu, 0.0, 1.0);
    const bspf::sem::PatchSamples ev_s = patch.evaluate(fs, ref_pts, ref_pts);

    double err_cross = 0.0, err_u = 0.0, err_s = 0.0;
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nu; ++j) {
            const Point p = coons.map(ref_pts[i], ref_pts[j]).position;
            const size_t idx = static_cast<size_t>(i * nu + j);
            CHECK_LE((p - Point(mg.x()(i, j), mg.y()(i, j))).norm(), 1e-13);
            err_u = std::max(err_u, std::hypot(gx_u.data[idx] - ux_fn(p), gy_u.data[idx] - uy_fn(p)));
            err_s = std::max(err_s, std::hypot(ev_s.dx(i, j) - ux_fn(p), ev_s.dy(i, j) - uy_fn(p)));
            err_cross = std::max(err_cross, std::hypot(gx_u.data[idx] - ev_s.dx(i, j), gy_u.data[idx] - ev_s.dy(i, j)));
        }
    }
    CHECK_LE(err_u, 1e-7);
    CHECK_LE(err_s, 1e-11);
    CHECK_LE(err_cross, 1e-7);
}

BSPF_TEST_MAIN("test_cross_backend")
