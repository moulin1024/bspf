// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <complex>
#include <stdexcept>

#include "bspf/sem/patch.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

BSPF_TEST_CASE(curved_patch_analytic_area_evaluation_and_gradient) {
    // Exact polar sector: r(s) = r0 + (r1 - r0) s, theta(t) = th0 + (th1 - th0) t.
    // Exact area = 0.5 * (r1^2 - r0^2) * (th1 - th0).
    const double r0 = 1.0, r1 = 2.5, th0 = 0.2, th1 = 1.3;
    Map2D sector = [=](double s, double t) {
        const double r = r0 + (r1 - r0) * s;
        const double th = th0 + (th1 - th0) * t;
        const double dr = r1 - r0, dth = th1 - th0;
        return Geometry2D{
            {r * std::cos(th), r * std::sin(th)},
            {dr * std::cos(th), dr * std::sin(th)},
            {-r * dth * std::sin(th), r * dth * std::cos(th)},
        };
    };

    const CurvedPatch patch(ModalAxis(24), sector);
    CHECK_NEAR(patch.area(), 0.5 * (r1 * r1 - r0 * r0) * (th1 - th0), 1e-13);

    // Analytic field u(x, y) = sin(2x + 1.5y) + 0.4 x y.
    auto u_fn = [](const Point& p) { return std::sin(2.0 * p.x() + 1.5 * p.y()) + 0.4 * p.x() * p.y(); };
    auto ux_fn = [](const Point& p) { return 2.0 * std::cos(2.0 * p.x() + 1.5 * p.y()) + 0.4 * p.y(); };
    auto uy_fn = [](const Point& p) { return 1.5 * std::cos(2.0 * p.x() + 1.5 * p.y()) + 0.4 * p.x(); };

    const Matrix u_nodal = patch.sample(u_fn);
    const Vector pts = Vector::LinSpaced(13, 0.0, 1.0);
    const PatchSamples ev = patch.evaluate(u_nodal, pts, pts);
    double val_err = 0.0, grad_err = 0.0;
    for (int i = 0; i < pts.size(); ++i) {
        for (int j = 0; j < pts.size(); ++j) {
            const Point p = sector(pts[i], pts[j]).position;
            val_err = std::max(val_err, std::abs(ev.value(i, j) - u_fn(p)));
            grad_err = std::max(grad_err, std::hypot(ev.dx(i, j) - ux_fn(p), ev.dy(i, j) - uy_fn(p)));
        }
    }
    CHECK_LE(val_err, 2e-12);
    CHECK_LE(grad_err, 5e-11);

    // evaluate_at_quadrature matches analytic field & gradient.
    const PatchSamples ev_q = patch.evaluate_at_quadrature(u_nodal);
    const Vector& qz = patch.quadrature().nodes;
    double q_grad_err = 0.0;
    for (int i = 0; i < qz.size(); ++i) {
        for (int j = 0; j < qz.size(); ++j) {
            const Point p = sector(qz[i], qz[j]).position;
            q_grad_err = std::max(q_grad_err, std::hypot(ev_q.dx(i, j) - ux_fn(p), ev_q.dy(i, j) - uy_fn(p)));
        }
    }
    CHECK_LE(q_grad_err, 5e-11);
    CHECK_LE(patch.relative_l2(u_nodal, u_fn), 1e-12);

    // Exact analytic volume integral of r^2 = x^2 + y^2 over polar sector:
    // int_{th0}^{th1} int_{r0}^{r1} r^3 dr dth = 0.25 * (r1^4 - r0^4) * (th1 - th0).
    const double exact_r2 = 0.25 * (std::pow(r1, 4) - std::pow(r0, 4)) * (th1 - th0);
    const Matrix r2_nodal = patch.sample([](const Point& p) { return p.squaredNorm(); });
    CHECK_NEAR(patch.integrate_nodal(r2_nodal), exact_r2, 1e-13);
}

BSPF_TEST_CASE(curved_patch_divergence_theorem_real_and_complex) {
    const CoonsMap2D coons = CoonsMap2D::benchmark();
    const CurvedPatch patch(ModalAxis(22), coons);
    const Vector& qz = patch.quadrature().nodes;

    // Complex vector field F = (exp(i * (x + 0.5 y)) + x^2, (1 + i) cos(y) + x y).
    auto Fx = [](const Point& p) { return std::exp(Complex(0.0, p.x() + 0.5 * p.y())) + p.x() * p.x(); };
    auto Fy = [](const Point& p) { return Complex(1.0, 1.0) * std::cos(p.y()) + p.x() * p.y(); };
    auto divF = [](const Point& p) {
        return Complex(0.0, 1.0) * std::exp(Complex(0.0, p.x() + 0.5 * p.y())) + 2.0 * p.x() -
               Complex(1.0, 1.0) * std::sin(p.y()) + p.x();
    };

    ComplexMatrix div_q(qz.size(), qz.size());
    for (int i = 0; i < qz.size(); ++i)
        for (int j = 0; j < qz.size(); ++j) div_q(i, j) = divF(coons.map(qz[i], qz[j]).position);
    const Complex vol_int = patch.integrate(div_q);

    Complex bdy_int(0.0, 0.0);
    for (int edge = 0; edge < 4; ++edge) {
        const Matrix& normals = patch.edge_normals(edge);
        ComplexVector flux(qz.size());
        for (int j = 0; j < qz.size(); ++j) {
            const Point p = (edge < 2 ? coons.map(static_cast<double>(edge), qz[j])
                                      : coons.map(qz[j], static_cast<double>(edge - 2))).position;
            flux[j] = normals(j, 0) * Fx(p) + normals(j, 1) * Fy(p);
        }
        bdy_int += patch.integrate_edge(edge, flux);
    }
    CHECK_LE(std::abs(vol_int - bdy_int), 1e-13);
}

BSPF_TEST_CASE(curved_patch_sum_factorized_matches_assembled_and_validation) {
    const CoonsMap2D coons = CoonsMap2D::benchmark();
    const CurvedPatch patch(ModalAxis(18), coons);
    const Matrix u = patch.sample([](const Point& p) { return std::cos(2.0 * p.x()) * std::sin(1.7 * p.y()); });

    const Matrix Ku = patch.apply_stiffness(u);
    const Matrix Mu = patch.apply_mass(u);
    const ComplexMatrix H0 = patch.assemble_helmholtz({0.0, 0.0});
    const ComplexMatrix Hk = patch.assemble_helmholtz({1.5, 0.0});
    const Matrix K = H0.real();
    const Matrix M = ((H0 - Hk) / (1.5 * 1.5)).real();

    const RowMatrix u_row = u;
    const Eigen::Map<const Vector> uv(u_row.data(), u_row.size());
    const Vector K_ref = K * uv;
    const Vector M_ref = M * uv;
    const Eigen::Map<const RowMatrix> Ku_ref(K_ref.data(), 18, 18);
    const Eigen::Map<const RowMatrix> Mu_ref(M_ref.data(), 18, 18);
    CHECK_LE((Ku - Matrix(Ku_ref)).cwiseAbs().maxCoeff(), 1e-12);
    CHECK_LE((Mu - Matrix(Mu_ref)).cwiseAbs().maxCoeff(), 1e-13);

    // Invalid edge, wrong shapes, and folded maps rejected.
    CHECK_THROWS(patch.edge_normals(4), std::out_of_range);
    const Matrix bad_quad = Matrix::Zero(3, 3);
    CHECK_THROWS(patch.integrate(bad_quad), std::invalid_argument);
    CHECK_THROWS(patch.apply_stiffness(Matrix::Zero(4, 4)), std::invalid_argument);
    Map2D folded = [](double s, double t) { return Geometry2D{{s, -t}, {1.0, 0.0}, {0.0, -1.0}}; };
    CHECK_THROWS(CurvedPatch(ModalAxis(12), folded), std::invalid_argument);
}

BSPF_TEST_MAIN("test_sem_patch")
