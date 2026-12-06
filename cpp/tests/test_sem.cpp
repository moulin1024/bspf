// SPDX-License-Identifier: GPL-3.0-or-later
// Comprehensive tests for bspf::core (bessel, quadrature, geometry, tensor_solver)
// and bspf::sem (ModalAxis, independent CurvedPatch diff/int, BoxHelmholtzSolver,
// CurvedPoissonSolver, and MultiElementSolver).
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bspf/core/geometry.hpp"
#include "bspf/core/quadrature.hpp"
#include "bspf/core/tensor_solver.hpp"
#include "bspf/sem/axis.hpp"
#include "bspf/sem/curved_poisson.hpp"
#include "bspf/sem/multi_element.hpp"
#include "bspf/sem/patch.hpp"
#include "bspf/sem/solver.hpp"
#include "../src/core/bessel.hpp"

namespace {

using namespace bspf::core;
using namespace bspf::sem;

const double kPi = std::acos(-1.0);
int g_passed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
    ++g_passed;
}

void test_core_bessel() {
    // Spherical Bessel Parseval identity: sum_{k=0}^inf (2k+1) j_k(x)^2 == 1,
    // including x = m*pi where j_0(x) = 0!
    for (double x : {0.0, 1e-6, 0.37, kPi, 10.0 * kPi, 73.4, 100.0 * kPi}) {
        const int max_k = static_cast<int>(std::ceil(x)) + 80;
        const Vector j = bspf::core::detail::sph_bessel_table(max_k, x);
        double parseval = 0.0;
        for (int k = 0; k <= max_k; ++k) parseval += (2.0 * k + 1.0) * j(k) * j(k);
        check(std::abs(parseval - 1.0) < 1e-13, "sph_bessel Parseval identity at x=" + std::to_string(x));
        if (x > 0.0) {
            const double j0_exact = x < 1e-3 ? (1.0 - x * x / 6.0 + x * x * x * x / 120.0) : (std::sin(x) / x);
            const double j1_exact = x < 1e-3 ? (x / 3.0 - x * x * x / 30.0 + x * x * x * x * x / 840.0)
                                             : ((std::sin(x) / x - std::cos(x)) / x);
            check(std::abs(j(0) - j0_exact) < 1e-14, "sph_bessel j0 at x=" + std::to_string(x));
            check(std::abs(j(1) - j1_exact) < 1e-14, "sph_bessel j1 at x=" + std::to_string(x));
        }
    }

    // Cylindrical Bessel Parseval identity: J_0(x)^2 + 2 sum_{k>=1} J_k(x)^2 == 1
    // and cos(x) = J_0(x) + 2 sum_{m>=1} (-1)^m J_{2m}(x).
    for (double x : {0.0, 1e-6, 1.25, 17.3, 120.5, 310.0}) {
        const int max_k = static_cast<int>(std::ceil(x)) + 80;
        const Vector J = bspf::core::detail::cyl_bessel_j_table(max_k, x);
        double sq = J(0) * J(0);
        double cos_sum = J(0);
        for (int k = 1; k <= max_k; ++k) {
            sq += 2.0 * J(k) * J(k);
            if (k % 2 == 0) cos_sum += ((k / 2) % 2 ? -2.0 : 2.0) * J(k);
        }
        check(std::abs(sq - 1.0) < 1e-13, "cyl_bessel_j Parseval at x=" + std::to_string(x));
        check(std::abs(cos_sum - std::cos(x)) < 1e-12, "cyl_bessel_j cos expansion at x=" + std::to_string(x));
    }
}

void test_core_quadrature_and_geometry() {
    const Quadrature q = gauss_legendre(12);
    double integral = 0.0;
    for (Eigen::Index i = 0; i < q.nodes.size(); ++i) integral += q.weights[i] * std::pow(q.nodes[i], 23);
    check(std::abs(integral - 1.0 / 24.0) < 1e-14, "gauss_legendre exactness deg 23");

    const Vector gll = gauss_lobatto_legendre(14);
    check(gll[0] == 0.0 && gll[13] == 1.0, "GLL endpoints");
    for (int i = 0; i < 14; ++i)
        check(std::abs(gll[i] + gll[13 - i] - 1.0) < 1e-15, "GLL symmetry");

    // Verify CoonsMap2D::benchmark matches cubic Bezier boundary endpoints and positive Jacobian.
    const CoonsMap2D bench = CoonsMap2D::benchmark();
    const Geometry2D g00 = bench.map(0.0, 0.0);
    const Geometry2D g11 = bench.map(1.0, 1.0);
    check((g00.position - Point(0.0, 0.0)).norm() < 1e-15, "CoonsMap2D corner (0,0)");
    check((g11.position - Point(1.08, 1.05)).norm() < 1e-15, "CoonsMap2D corner (1,1)");
    check(checked_jacobian(bench.map(0.5, 0.5)) > 0.5, "CoonsMap2D positive Jacobian");
}

void test_sem_modal_axis() {
    for (NodeStrategy strat : {NodeStrategy::GLL, NodeStrategy::Symmetric}) {
        const ModalAxis axis(20, {strat, 1.5});
        const auto [bn, dn] = axis.tables(axis.nodes());
        check((bn - Matrix::Identity(20, 20)).cwiseAbs().maxCoeff() < 1e-12, "ModalAxis cardinal delta");

        // Exact differentiation on degree-7 polynomial + in-space harmonic cos(2*pi*x / 1.5).
        const Vector pts = Vector::LinSpaced(37, 0.0, 1.0);
        const auto [bp, dp] = axis.tables(pts);
        const Vector x = axis.nodes();
        const Vector f = (x.array().pow(7) + (2.0 * kPi * x.array() / 1.5).cos()).matrix();
        const Vector exact_f = (pts.array().pow(7) + (2.0 * kPi * pts.array() / 1.5).cos()).matrix();
        const Vector exact_df = (7.0 * pts.array().pow(6) - (2.0 * kPi / 1.5) * (2.0 * kPi * pts.array() / 1.5).sin()).matrix();
        check((bp * f - exact_f).cwiseAbs().maxCoeff() < 1e-12, "ModalAxis interpolation exactness");
        check((dp * f - exact_df).cwiseAbs().maxCoeff() < 1e-10, "ModalAxis derivative exactness");

        const Eigen1D eig_d = axis.eigen_1d(BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet);
        check(eig_d.eigenvalues.size() == 18 && eig_d.eigenvalues.maxCoeff() < 0.0, "ModalAxis Dirichlet spectrum");
        const Eigen1D eig_n = axis.eigen_1d(BoundaryCondition::Neumann, BoundaryCondition::Neumann);
        check(eig_n.eigenvalues.size() == 20 && std::abs(eig_n.eigenvalues.maxCoeff()) < 1e-11, "ModalAxis Neumann zero mode");
    }
}

void test_independent_curved_patch_diff_and_int() {
    const CoonsMap2D coons = CoonsMap2D::benchmark();
    const ModalAxis axis(24, {NodeStrategy::GLL, 1.5});
    const CurvedPatch patch(axis, coons);

    // 1) Independent physical evaluation & gradient on curved patch.
    auto u_fn = [](const Point& p) { return std::sin(3.0 * p.x() + 2.0 * p.y()) + 0.5 * p.x() * p.y(); };
    auto ux_fn = [](const Point& p) { return 3.0 * std::cos(3.0 * p.x() + 2.0 * p.y()) + 0.5 * p.y(); };
    auto uy_fn = [](const Point& p) { return 2.0 * std::cos(3.0 * p.x() + 2.0 * p.y()) + 0.5 * p.x(); };

    const Matrix u_nodal = patch.sample(u_fn);
    const Vector pts = Vector::LinSpaced(15, 0.0, 1.0);
    const PatchSamples ev = patch.evaluate(u_nodal, pts, pts);
    double max_val_err = 0.0, max_grad_err = 0.0;
    for (int i = 0; i < pts.size(); ++i) {
        for (int j = 0; j < pts.size(); ++j) {
            const Point p = coons.map(pts[i], pts[j]).position;
            max_val_err = std::max(max_val_err, std::abs(ev.value(i, j) - u_fn(p)));
            max_grad_err = std::max(max_grad_err, std::hypot(ev.dx(i, j) - ux_fn(p), ev.dy(i, j) - uy_fn(p)));
        }
    }
    check(max_val_err < 1e-13, "CurvedPatch independent evaluation accuracy");
    check(max_grad_err < 1e-11, "CurvedPatch independent physical gradient accuracy");

    // 2) Independent divergence theorem on curved patch:
    //    F(x, y) = (sin(2x) cos(y) + x^2, exp(0.5y) + x y)
    //    div F = 2 cos(2x) cos(y) + 2x + 0.5 exp(0.5y) + x
    auto Fx = [](const Point& p) { return std::sin(2.0 * p.x()) * std::cos(p.y()) + p.x() * p.x(); };
    auto Fy = [](const Point& p) { return std::exp(0.5 * p.y()) + p.x() * p.y(); };
    auto divF = [](const Point& p) {
        return 2.0 * std::cos(2.0 * p.x()) * std::cos(p.y()) + 3.0 * p.x() + 0.5 * std::exp(0.5 * p.y());
    };
    const double vol_int = patch.integrate(patch.sample_quadrature(divF));
    double bdy_int = 0.0;
    const Vector& qz = patch.quadrature().nodes;
    for (int edge = 0; edge < 4; ++edge) {
        const Matrix& normals = patch.edge_normals(edge);
        Vector fn_dot_n(qz.size());
        for (Eigen::Index j = 0; j < qz.size(); ++j) {
            const Point p = (edge < 2 ? coons.map(static_cast<double>(edge), qz[j])
                                      : coons.map(qz[j], static_cast<double>(edge - 2))).position;
            fn_dot_n[j] = normals(j, 0) * Fx(p) + normals(j, 1) * Fy(p);
        }
        bdy_int += patch.integrate_edge(edge, fn_dot_n);
    }
    check(std::abs(vol_int - bdy_int) < 1e-13, "CurvedPatch divergence theorem (volume vs boundary integral)");

    // 3) Sum-factorized weak operators match assembled matrices to machine precision.
    const Matrix K_apply = patch.apply_stiffness(u_nodal);
    const Matrix M_apply = patch.apply_mass(u_nodal);
    const ComplexMatrix H0 = patch.assemble_helmholtz({0.0, 0.0});
    const ComplexMatrix H1 = patch.assemble_helmholtz({1.0, 0.0});
    const Matrix K_mat = H0.real();
    const Matrix M_mat = (H0 - H1).real();
    const RowMatrix u_row = u_nodal;
    const Eigen::Map<const Vector> u_vec(u_row.data(), u_row.size());
    const Vector Ku = K_mat * u_vec;
    const Vector Mu = M_mat * u_vec;
    const Eigen::Map<const RowMatrix> Ku_mat(Ku.data(), 24, 24);
    const Eigen::Map<const RowMatrix> Mu_mat(Mu.data(), 24, 24);
    check((K_apply - Matrix(Ku_mat)).cwiseAbs().maxCoeff() < 1e-12, "CurvedPatch sum-factorized stiffness == assembled");
    check((M_apply - Matrix(Mu_mat)).cwiseAbs().maxCoeff() < 1e-13, "CurvedPatch sum-factorized mass == assembled");
}

void test_sem_box_helmholtz_solver() {
    // 1) Inhomogeneous Dirichlet Poisson on non-unit box [0, 1.3] x [0, 0.8].
    const double Lx = 1.3, Ly = 0.8;
    const ModalAxis ax(20, {NodeStrategy::GLL, 1.5});
    const ModalAxis ay(18, {NodeStrategy::GLL, 1.5});
    const BoxHelmholtzSolver box({
        {ax, Lx, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
        {ay, Ly, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
    });
    const Quadrature qx = gauss_legendre((3 * ax.size()) / 2);
    const Quadrature qy = gauss_legendre((3 * ay.size()) / 2);

    auto exact_fn = [](double x, double y) { return std::sin(2.5 * x + 1.7 * y + 0.3) + x * x - 0.5 * y * y; };
    auto rhs_fn = [](double x, double y) {
        return (2.5 * 2.5 + 1.7 * 1.7) * std::sin(2.5 * x + 1.7 * y + 0.3) - 1.0;
    };

    Matrix f_quad(qx.nodes.size(), qy.nodes.size());
    for (Eigen::Index i = 0; i < qx.nodes.size(); ++i)
        for (Eigen::Index j = 0; j < qy.nodes.size(); ++j)
            f_quad(i, j) = rhs_fn(Lx * qx.nodes[i], Ly * qy.nodes[j]);

    Matrix bdy(ax.size(), ay.size());
    for (int i = 0; i < ax.size(); ++i)
        for (int j = 0; j < ay.size(); ++j)
            bdy(i, j) = exact_fn(Lx * ax.nodes()[i], Ly * ay.nodes()[j]);

    const Matrix u = box.solve_2d(f_quad, 0.0, 1.0, &bdy);
    check((u - bdy).cwiseAbs().maxCoeff() < 1e-11, "sem::BoxHelmholtzSolver 2D inhomogeneous Dirichlet Poisson");

    // 2) Complex damped Helmholtz (-Delta - k^2) u = f with mixed Neumann/Dirichlet BCs.
    //    Choose u(x, y) = cos(pi * x / Lx) * sin(pi * y / Ly):
    //    du/dx = 0 at x=0, Lx (homogeneous Neumann); u = 0 at y=0, Ly (homogeneous Dirichlet).
    const BoxHelmholtzSolver mixed({
        {ax, Lx, BoundaryCondition::Neumann, BoundaryCondition::Neumann, 0},
        {ay, Ly, BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, 0},
    });
    const Complex k(5.0, 0.3);
    const Complex alpha = -(k * k);
    const double eig_lap = (kPi / Lx) * (kPi / Lx) + (kPi / Ly) * (kPi / Ly);
    ComplexMatrix f_c(qx.nodes.size(), qy.nodes.size());
    for (Eigen::Index i = 0; i < qx.nodes.size(); ++i)
        for (Eigen::Index j = 0; j < qy.nodes.size(); ++j)
            f_c(i, j) = (alpha + eig_lap) * std::cos(kPi * qx.nodes[i]) * std::sin(kPi * qy.nodes[j]);
    const ComplexMatrix u_c = mixed.solve_2d(f_c, alpha, {1.0, 0.0});
    ComplexMatrix exact_c(ax.size(), ay.size());
    for (int i = 0; i < ax.size(); ++i)
        for (int j = 0; j < ay.size(); ++j)
            exact_c(i, j) = std::cos(kPi * ax.nodes()[i]) * std::sin(kPi * ay.nodes()[j]);
    check((u_c - exact_c).cwiseAbs().maxCoeff() < 1e-12, "sem::BoxHelmholtzSolver 2D mixed Neumann/Dirichlet complex Helmholtz");
}

void test_curved_poisson_solver() {
    // Full parity test with release/bspf-bvp/tests/poisson.cpp.
    CurvedPoissonSolver solver(CoonsMap2D::benchmark(), 32);
    const Matrix zero = Matrix::Zero(32, 32);

    auto p = [](const Point& x) { return 1.0 + x.squaredNorm(); };
    Matrix boundary = solver.sample_boundary(p);
    auto u = solver.solve(Matrix::Constant(32, 32, -4.0), boundary);
    check(solver.relative_l2(u.pressure, p) < 2e-12, "CurvedPoissonSolver nonzero Dirichlet quadratic");

    const Vector pts = Vector::LinSpaced(19, 0.0, 1.0);
    const PatchSamples field = solver.evaluate(u.pressure, pts, pts);
    for (int i = 0; i < pts.size(); ++i) {
        for (int j = 0; j < pts.size(); ++j) {
            const Point pos = solver.patch().map(pts[i], pts[j]).position;
            check(std::hypot(field.dx(i, j) - 2.0 * pos.x(), field.dy(i, j) - 2.0 * pos.y()) < 3e-9,
                  "CurvedPoissonSolver physical gradient");
        }
    }

    auto harmonic = [](const Point& x) { return x.x() - 2.0 * x.y() + 0.3; };
    u = solver.solve(zero, solver.sample_boundary(harmonic));
    check(solver.relative_l2(u.pressure, harmonic) < 2e-12, "CurvedPoissonSolver harmonic boundary lift");

    auto w = [](const Point& x) { return std::sin(13.0 * x.x() + 7.0 * x.y() + 0.4); };
    const Matrix f = solver.sample([&](const Point& x) { return (13.0 * 13.0 + 7.0 * 7.0) * w(x); });
    boundary = solver.sample_boundary(w);
    u = solver.solve(f, boundary);
    check(solver.relative_l2(u.pressure, w) < 5e-11, "CurvedPoissonSolver high-frequency Fourier RHS");

    const auto repeated = solver.solve(-f, -boundary);
    check((repeated.pressure + u.pressure).norm() < 1e-10, "CurvedPoissonSolver repeated solve");

    u = solver.solve(zero, zero);
    check(u.iterations == 0 && u.pressure.isZero(0.0), "CurvedPoissonSolver zero data");

    bool rejected = false;
    try {
        solver.solve(Matrix::Zero(3, 2), zero);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "CurvedPoissonSolver rejects invalid RHS shape");
}

double broadband_square_field(double x, double y, bool rhs) {
    const double waves[][4] = {
        {1.0, 7.0, -5.0, 0.4},
        {0.43, 18.0, 14.0, -0.7},
        {0.16, -31.0, 24.0, 0.9},
        {0.09, 46.0, -19.0, 0.2},
    };
    double value = 0.0;
    for (const auto& wave : waves) {
        const auto [a, kx, ky, phase] = wave;
        value += a * std::sin(kx * x + ky * y + phase) * (rhs ? (kx * kx + ky * ky) : 1.0);
    }
    x -= 0.77;
    y -= 0.78;
    const double env = 0.65 * std::exp(-70.0 * x * x - 110.0 * y * y);
    const double phase = 16.0 * x + 9.0 * y;
    const double hx = -140.0 * x, hy = -220.0 * y;
    if (rhs)
        return value + env * ((697.0 - hx * hx - hy * hy) * std::cos(phase) +
                              2.0 * (16.0 * hx + 9.0 * hy) * std::sin(phase));
    return value + env * std::cos(phase);
}

void test_multi_element_solver() {
    // 1) Broadband square Dirichlet with 193-pt equispaced barycentric reconstruction
    //    (exact 10-digit parity with release/bspf-bvp/examples/paper_bvp.cpp!).
    {
        const int n = 24, count = 193;
        Element elem;
        elem.ids = Eigen::VectorXi::LinSpaced(n * n, 0, n * n - 1);
        elem.map = [](double s, double t) { return Geometry2D{{s, t}, {1.0, 0.0}, {0.0, 1.0}}; };
        std::vector<int> fixed;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i == 0 || j == 0 || i == n - 1 || j == n - 1) fixed.push_back(elem.ids[i * n + j]);
        const MultiElementSolver solver(n, {elem}, fixed, {}, 144);
        Matrix samples(count, count);
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < count; ++j)
                samples(i, j) = broadband_square_field(double(i) / (count - 1), double(j) / (count - 1), true);
        const Matrix interp = uniform_interpolation(count, solver.load_quadrature().nodes);
        const Matrix at_nodes = uniform_interpolation(count, solver.axis().nodes());
        const Vector x = Vector::LinSpaced(count, 0.0, 1.0);
        ComplexVector prescribed(fixed.size());
        for (size_t k = 0; k < fixed.size(); ++k) {
            const int i = fixed[k] / n, j = fixed[k] % n;
            Vector edge(count);
            if (i == 0 || i == n - 1) {
                for (int a = 0; a < count; ++a) edge[a] = broadband_square_field(i != 0 ? 1.0 : 0.0, x[a], false);
                prescribed[static_cast<Eigen::Index>(k)] = at_nodes.row(j).dot(edge);
            } else {
                for (int a = 0; a < count; ++a) edge[a] = broadband_square_field(x[a], j != 0 ? 1.0 : 0.0, false);
                prescribed[static_cast<Eigen::Index>(k)] = at_nodes.row(i).dot(edge);
            }
        }
        ElementLoad load;
        load.source = (interp * samples * interp.transpose()).cast<Complex>();
        const Vector p = solver.solve({load}, prescribed).pressure.real().eval();
        const Eigen::Map<const RowMatrix> coeff(p.data(), n, n);
        const Quadrature chk = gauss_legendre(192);
        const Matrix b = solver.axis().tables(chk.nodes).first;
        const Matrix approx = b * coeff * b.transpose();
        double num = 0.0, den = 0.0;
        for (Eigen::Index i = 0; i < chk.nodes.size(); ++i) {
            for (Eigen::Index j = 0; j < chk.nodes.size(); ++j) {
                const double ex = broadband_square_field(chk.nodes[i], chk.nodes[j], false);
                const double w = chk.weights[i] * chk.weights[j];
                num += w * std::pow(approx(i, j) - ex, 2);
                den += w * ex * ex;
            }
        }
        const double err = std::sqrt(num / den);
        check(std::abs(err - 6.685304971e-3) < 1e-10, "MultiElementSolver broadband square parity with bspf-bvp");
    }

    // 2) Pure Neumann 2-element with reversed patch orientation + compatibility correction (paper_bvp parity).
    {
        const int n = 12;
        std::vector<Element> elements(2);
        elements[0].ids = Eigen::VectorXi::LinSpaced(n * n, 0, n * n - 1);
        elements[0].map = [](double s, double t) { return Geometry2D{{s, t}, {1.0, 0.0}, {0.0, 1.0}}; };
        elements[1].ids.resize(n * n);
        elements[1].map = [](double s, double t) { return Geometry2D{{2.0 - s, 1.0 - t}, {-1.0, 0.0}, {0.0, -1.0}}; };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                elements[1].ids[i * n + j] = (i == n - 1) ? (n * n - 1 - j) : (n * n + i * n + j);

        const MultiElementSolver solver(n, elements, {});
        const Vector& z = solver.load_quadrature().nodes;
        const Vector& nodes = solver.axis().nodes();
        std::vector<ElementLoad> loads(2);
        ComplexVector exact(n * (2 * n - 1));
        for (int e = 0; e < 2; ++e) {
            const auto& elem = elements[static_cast<size_t>(e)];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    exact[elem.ids[i * n + j]] = elem.map(nodes[i], nodes[j]).position.squaredNorm();
            loads[static_cast<size_t>(e)].source = ComplexMatrix::Constant(z.size(), z.size(), -3.0);
            for (int edge = 0; edge < 4; ++edge) {
                const Matrix& normals = solver.edge_normals(e, edge);
                auto& flux = loads[static_cast<size_t>(e)].flux[static_cast<size_t>(edge)];
                flux.resize(normals.rows());
                for (Eigen::Index j = 0; j < normals.rows(); ++j) {
                    const Point p = (edge < 2 ? elem.map(static_cast<double>(edge), z[j])
                                              : elem.map(z[j], static_cast<double>(edge - 2))).position;
                    flux[j] = 2.0 * normals.row(j).dot(p);
                }
            }
        }
        const auto result = solver.solve(loads);
        const auto zero = solver.solve(std::vector<ElementLoad>(2));
        check(std::abs(result.source_correction - 1.0) < 1e-12, "MultiElementSolver pure Neumann compatibility");
        check((result.pressure - exact).cwiseAbs().maxCoeff() < 1e-10, "MultiElementSolver pure Neumann pressure");
        check(std::abs(solver.area_mean(result.pressure) - 5.0 / 3.0) < 1e-10, "MultiElementSolver area_mean");
        check(zero.pressure.isZero(0.0), "MultiElementSolver zero load");
    }

    // 3) 2-element curved acoustic basin complex Helmholtz refinement check (paper_bvp parity).
    {
        auto solve_basin = [](int n) {
            constexpr double length = 4000.0, sigma = 375.0;
            const double k0 = 2.0 * kPi * 3.0 / 1500.0;
            auto depth = [=](double x) { return 600.0 + 300.0 * std::pow(std::sin(kPi * x / length), 2); };
            std::vector<Element> elements(2);
            std::vector<int> fixed;
            for (int e = 0; e < 2; ++e) {
                elements[static_cast<size_t>(e)].ids.resize(n * n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        elements[static_cast<size_t>(e)].ids[i * n + j] = (e * (n - 1) + i) * n + j;
                elements[static_cast<size_t>(e)].map = [=](double s, double t) {
                    const double x = (e + s) * length / 2.0;
                    const double h = depth(x);
                    const double hp = 300.0 * kPi / length * std::sin(2.0 * kPi * x / length);
                    return Geometry2D{{x, t * h}, {length / 2.0, t * hp * length / 2.0}, {0.0, h}};
                };
            }
            for (int i = 0; i < 2 * n - 1; ++i) fixed.push_back(i * n);
            const MultiElementSolver solver(n, elements, fixed, k0 * Complex(1.0, 0.005), 72, 48);
            const Vector& z = solver.load_quadrature().nodes;
            std::vector<ElementLoad> loads(2);
            const double x0 = 0.11 * length, z0 = 0.28 * depth(x0);
            for (int e = 0; e < 2; ++e) {
                auto& f = loads[static_cast<size_t>(e)].source;
                f.resize(z.size(), z.size());
                for (Eigen::Index i = 0; i < z.size(); ++i)
                    for (Eigen::Index j = 0; j < z.size(); ++j) {
                        const Point p = elements[static_cast<size_t>(e)].map(z[i], z[j]).position;
                        const double dx = p.x() - x0, dz = p.y() - z0;
                        f(i, j) = std::exp(Complex(-(dx * dx + dz * dz) / (2.0 * sigma * sigma), k0 * dx));
                    }
            }
            const auto sol = solver.solve(loads);
            return std::make_pair(solver.area_mean(sol.pressure), sol.pressure.norm());
        };
        const auto [m20, n20] = solve_basin(20);
        const auto [m28, n28] = solve_basin(28);
        const auto [m36, n36] = solve_basin(36);
        const double diff20 = std::abs(m20 - m36) / std::abs(m36);
        const double diff28 = std::abs(m28 - m36) / std::abs(m36);
        check(std::isfinite(n36) && n36 > 0.0, "MultiElementSolver curved acoustic basin finite");
        check(diff28 < diff20 && diff28 < 1e-4, "MultiElementSolver curved acoustic basin convergence");
    }

    // 4) 2x2 = 4-element curved mesh (exercises parallel element assembly/condensation & interior cross point).
    {
        const int n = 12;
        const int nx_g = 2 * n - 1;
        std::vector<Element> elements;
        std::vector<int> fixed;
        for (int ex = 0; ex < 2; ++ex) {
            for (int ey = 0; ey < 2; ++ey) {
                Element elem;
                elem.ids.resize(n * n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        elem.ids[i * n + j] = (ex * (n - 1) + i) * nx_g + (ey * (n - 1) + j);
                elem.map = [=](double s, double t) {
                    const double u = 0.5 * (ex + s);
                    const double v = 0.5 * (ey + t);
                    // Smooth nonlinear curved map on [0, 1]^2
                    const double x = u + 0.05 * std::sin(kPi * v);
                    const double y = v + 0.04 * std::sin(kPi * u);
                    const double xs = 0.5;
                    const double xt = 0.5 * 0.05 * kPi * std::cos(kPi * v);
                    const double ys = 0.5 * 0.04 * kPi * std::cos(kPi * u);
                    const double yt = 0.5;
                    return Geometry2D{{x, y}, {xs, ys}, {xt, yt}};
                };
                elements.push_back(std::move(elem));
            }
        }
        for (int gi = 0; gi < nx_g; ++gi)
            for (int gj = 0; gj < nx_g; ++gj)
                if (gi == 0 || gj == 0 || gi == nx_g - 1 || gj == nx_g - 1)
                    fixed.push_back(gi * nx_g + gj);

        const Complex k(2.5, 0.2);
        const MultiElementSolver solver(n, elements, fixed, k);
        auto exact_fn = [](const Point& p) { return std::sin(2.0 * p.x() + 1.5 * p.y() + 0.2); };
        auto src_fn = [&](const Point& p) { return (2.0 * 2.0 + 1.5 * 1.5 - k * k) * exact_fn(p); };

        const Vector& z = solver.load_quadrature().nodes;
        const Vector& nodes = solver.axis().nodes();
        std::vector<ElementLoad> loads(4);
        ComplexVector exact_vec(nx_g * nx_g);
        for (size_t e = 0; e < 4; ++e) {
            loads[e].source.resize(z.size(), z.size());
            for (Eigen::Index i = 0; i < z.size(); ++i)
                for (Eigen::Index j = 0; j < z.size(); ++j)
                    loads[e].source(i, j) = src_fn(elements[e].map(z[i], z[j]).position);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    exact_vec[elements[e].ids[i * n + j]] = exact_fn(elements[e].map(nodes[i], nodes[j]).position);
        }
        ComplexVector bdy_vals(fixed.size());
        for (size_t idx = 0; idx < fixed.size(); ++idx)
            bdy_vals[static_cast<Eigen::Index>(idx)] = exact_vec[fixed[idx]];
        const auto sol = solver.solve(loads, bdy_vals);
        check((sol.pressure - exact_vec).cwiseAbs().maxCoeff() < 1e-10,
              "MultiElementSolver 4-patch curved complex Helmholtz");
    }
}

}  // namespace

int main() {
    test_core_bessel();
    test_core_quadrature_and_geometry();
    test_sem_modal_axis();
    test_independent_curved_patch_diff_and_int();
    test_sem_box_helmholtz_solver();
    test_curved_poisson_solver();
    test_multi_element_solver();
    std::cout << "test_sem: all " << g_passed << " checks passed.\n";
    return 0;
}
