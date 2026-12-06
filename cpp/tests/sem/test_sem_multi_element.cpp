// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "bspf/sem/multi_element.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

namespace {

const double kPi = std::acos(-1.0);

double broadband_analytic(double x, double y, bool rhs) {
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

}  // namespace

BSPF_TEST_CASE(broadband_square_analytic_p_convergence) {
    // Exact closed-form broadband analytic solution reconstructed from 193 equispaced samples.
    constexpr int count = 193;
    Matrix samples(count, count);
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < count; ++j)
            samples(i, j) = broadband_analytic(double(i) / (count - 1), double(j) / (count - 1), true);
    const Vector x_u = Vector::LinSpaced(count, 0.0, 1.0);
    const Quadrature chk = gauss_legendre(128);

    double prev_err = 1.0;
    for (int n : {24, 36}) {
        Element elem;
        elem.ids = Eigen::VectorXi::LinSpaced(n * n, 0, n * n - 1);
        elem.map = [](double s, double t) { return Geometry2D{{s, t}, {1.0, 0.0}, {0.0, 1.0}}; };
        std::vector<int> fixed;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i == 0 || j == 0 || i == n - 1 || j == n - 1) fixed.push_back(elem.ids[i * n + j]);
        const MultiElementSolver solver(n, {elem}, fixed, {}, 72);
        const Matrix interp = uniform_interpolation(count, solver.load_quadrature().nodes);
        const Matrix at_nodes = uniform_interpolation(count, solver.axis().nodes());
        ComplexVector prescribed(fixed.size());
        for (size_t k = 0; k < fixed.size(); ++k) {
            const int i = fixed[k] / n, j = fixed[k] % n;
            Vector edge(count);
            if (i == 0 || i == n - 1) {
                for (int a = 0; a < count; ++a) edge[a] = broadband_analytic(i != 0 ? 1.0 : 0.0, x_u[a], false);
                prescribed[static_cast<Eigen::Index>(k)] = at_nodes.row(j).dot(edge);
            } else {
                for (int a = 0; a < count; ++a) edge[a] = broadband_analytic(x_u[a], j != 0 ? 1.0 : 0.0, false);
                prescribed[static_cast<Eigen::Index>(k)] = at_nodes.row(i).dot(edge);
            }
        }
        ElementLoad load;
        load.source = (interp * samples * interp.transpose()).cast<Complex>();
        const Vector p = solver.solve({load}, prescribed).pressure.real().eval();
        const Eigen::Map<const RowMatrix> coeff(p.data(), n, n);
        const Matrix b = solver.axis().tables(chk.nodes).first;
        const Matrix approx = b * coeff * b.transpose();
        double num = 0.0, den = 0.0;
        for (Eigen::Index i = 0; i < chk.nodes.size(); ++i) {
            for (Eigen::Index j = 0; j < chk.nodes.size(); ++j) {
                const double ex = broadband_analytic(chk.nodes[i], chk.nodes[j], false);
                const double w = chk.weights[i] * chk.weights[j];
                num += w * std::pow(approx(i, j) - ex, 2);
                den += w * ex * ex;
            }
        }
        const double err = std::sqrt(num / den);
        CHECK(err < prev_err);
        prev_err = err;
    }
    CHECK_LE(prev_err, 2e-5);
}

BSPF_TEST_CASE(pure_neumann_reversed_orientation_analytic) {
    // Exact solution p(x, y) = x^2 + y^2 on [0, 2] x [0, 1] split into 2 elements with reversed orientation on element 1.
    // -Delta p = -4; we supply shifted source f = -3 so exact compatibility correction is +1.0,
    // and exact area mean of x^2 + y^2 over [0, 2] x [0, 1] is 4/3 + 1/3 = 5/3.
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
    const auto sol = solver.solve(loads);
    const auto zsol = solver.solve(std::vector<ElementLoad>(2));
    CHECK_LE(std::abs(sol.source_correction - 1.0), 1e-12);
    CHECK_LE((sol.pressure - exact).cwiseAbs().maxCoeff(), 1e-10);
    CHECK_LE(std::abs(solver.area_mean(sol.pressure) - 5.0 / 3.0), 1e-10);
    CHECK(zsol.pressure.isZero(0.0));
    // Shared interior interface edge must have empty Neumann normals.
    CHECK(solver.edge_normals(0, 1).rows() == 0);
    CHECK(solver.edge_normals(1, 1).rows() == 0);
}

BSPF_TEST_CASE(curved_bathymetry_basin_analytic_complex_helmholtz) {
    // 2-element curved-seabed waveguide (top z=0 Dirichlet, curved bottom & side walls Neumann)
    // with exact closed-form complex solution:
    //   p(x, z) = exp(i * (kx * x + kz * z)) * sin(beta * z)
    // which vanishes identically on the sea surface z = 0!
    const int n = 20;
    constexpr double L = 2.0;
    auto depth = [](double x) { return 0.6 + 0.25 * std::pow(std::sin(kPi * x / L), 2); };
    auto ddepth = [](double x) { return 0.25 * (kPi / L) * std::sin(2.0 * kPi * x / L); };

    std::vector<Element> elements(2);
    std::vector<int> fixed;
    for (int e = 0; e < 2; ++e) {
        elements[static_cast<size_t>(e)].ids.resize(n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                elements[static_cast<size_t>(e)].ids[i * n + j] = (e * (n - 1) + i) * n + j;
        elements[static_cast<size_t>(e)].map = [=](double s, double t) {
            const double x = (e + s) * (L / 2.0);
            const double h = depth(x);
            return Geometry2D{{x, t * h}, {L / 2.0, t * ddepth(x) * (L / 2.0)}, {0.0, h}};
        };
    }
    // Top surface t = 0 (j = 0) has homogeneous Dirichlet p = 0.
    for (int i = 0; i < 2 * n - 1; ++i) fixed.push_back(i * n);

    const Complex k(3.5, 0.15);
    const double kx = 2.2, kz = 1.1, beta = 2.4;
    auto p_exact = [=](const Point& pt) -> Complex {
        return std::exp(Complex(0.0, kx * pt.x() + kz * pt.y())) * std::sin(beta * pt.y());
    };
    auto grad_exact = [=](const Point& pt) -> std::pair<Complex, Complex> {
        const Complex E = std::exp(Complex(0.0, kx * pt.x() + kz * pt.y()));
        const double s = std::sin(beta * pt.y()), c = std::cos(beta * pt.y());
        return {Complex(0.0, kx) * E * s, E * (Complex(0.0, kz) * s + beta * c)};
    };
    auto rhs_exact = [=](const Point& pt) -> Complex {
        const Complex E = std::exp(Complex(0.0, kx * pt.x() + kz * pt.y()));
        const double s = std::sin(beta * pt.y()), c = std::cos(beta * pt.y());
        const Complex d2x = -(kx * kx) * E * s;
        const Complex d2z = E * (-(kz * kz + beta * beta) * s + Complex(0.0, 2.0 * kz * beta) * c);
        return -(d2x + d2z) - (k * k) * (E * s);
    };

    const MultiElementSolver solver(n, elements, fixed, k);
    const Vector& z = solver.load_quadrature().nodes;
    const Vector& nodes = solver.axis().nodes();

    std::vector<ElementLoad> loads(2);
    ComplexVector exact_vec((2 * n - 1) * n);
    for (int e = 0; e < 2; ++e) {
        const auto& elem = elements[static_cast<size_t>(e)];
        loads[static_cast<size_t>(e)].source.resize(z.size(), z.size());
        for (int i = 0; i < z.size(); ++i)
            for (int j = 0; j < z.size(); ++j)
                loads[static_cast<size_t>(e)].source(i, j) = rhs_exact(elem.map(z[i], z[j]).position);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                exact_vec[elem.ids[i * n + j]] = p_exact(elem.map(nodes[i], nodes[j]).position);
        for (int edge = 0; edge < 4; ++edge) {
            const Matrix& normals = solver.edge_normals(e, edge);
            if (normals.rows() == 0) continue;
            auto& flux = loads[static_cast<size_t>(e)].flux[static_cast<size_t>(edge)];
            flux.resize(normals.rows());
            for (Eigen::Index j = 0; j < normals.rows(); ++j) {
                const Point pt = (edge < 2 ? elem.map(static_cast<double>(edge), z[j])
                                           : elem.map(z[j], static_cast<double>(edge - 2))).position;
                const auto [px, pz] = grad_exact(pt);
                flux[j] = normals(j, 0) * px + normals(j, 1) * pz;
            }
        }
    }
    const auto sol = solver.solve(loads);
    CHECK_LE((sol.pressure - exact_vec).cwiseAbs().maxCoeff(), 1e-10);
}

BSPF_TEST_CASE(four_patch_curved_mesh_multi_rhs_and_topology_validation) {
    // 2x2 curved conforming mesh with interior cross-point + 2 distinct analytic RHS loads reusing one factorization.
    const int n = 12, nx_g = 2 * n - 1;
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
                const double u = 0.5 * (ex + s), v = 0.5 * (ey + t);
                return Geometry2D{
                    {u + 0.05 * std::sin(kPi * v), v + 0.04 * std::sin(kPi * u)},
                    {0.5, 0.5 * 0.04 * kPi * std::cos(kPi * u)},
                    {0.5 * 0.05 * kPi * std::cos(kPi * v), 0.5},
                };
            };
            elements.push_back(std::move(elem));
        }
    }
    for (int gi = 0; gi < nx_g; ++gi)
        for (int gj = 0; gj < nx_g; ++gj)
            if (gi == 0 || gj == 0 || gi == nx_g - 1 || gj == nx_g - 1) fixed.push_back(gi * nx_g + gj);

    const Complex k(2.5, 0.2);
    const MultiElementSolver solver(n, elements, fixed, k);
    const Vector& z = solver.load_quadrature().nodes;
    const Vector& nodes = solver.axis().nodes();

    for (int mode = 0; mode < 2; ++mode) {
        const double a = mode == 0 ? 2.0 : -1.5;
        const double b = mode == 0 ? 1.5 : 2.3;
        auto ex_fn = [=](const Point& p) { return std::exp(Complex(0.0, a * p.x() + b * p.y())); };
        std::vector<ElementLoad> loads(4);
        ComplexVector exact_vec(nx_g * nx_g);
        for (size_t e = 0; e < 4; ++e) {
            loads[e].source.resize(z.size(), z.size());
            for (int i = 0; i < z.size(); ++i)
                for (int j = 0; j < z.size(); ++j)
                    loads[e].source(i, j) = (a * a + b * b - k * k) * ex_fn(elements[e].map(z[i], z[j]).position);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    exact_vec[elements[e].ids[i * n + j]] = ex_fn(elements[e].map(nodes[i], nodes[j]).position);
        }
        ComplexVector bdy_vals(fixed.size());
        for (size_t i = 0; i < fixed.size(); ++i) bdy_vals[static_cast<Eigen::Index>(i)] = exact_vec[fixed[i]];
        const auto sol = solver.solve(loads, bdy_vals);
        CHECK_LE((sol.pressure - exact_vec).cwiseAbs().maxCoeff(), 1e-10);
    }

    // Topology & load contract validation.
    Element bad_dup = elements[0];
    bad_dup.ids[1] = bad_dup.ids[0];
    CHECK_THROWS(MultiElementSolver(n, {bad_dup}, {}), std::invalid_argument);

    Element bad_gap;
    bad_gap.ids = Eigen::VectorXi::LinSpaced(n * n, 1, n * n);  // missing global ID 0
    bad_gap.map = elements[0].map;
    CHECK_THROWS(MultiElementSolver(n, {bad_gap}, {}), std::invalid_argument);

    // Supplying flux on an exterior Dirichlet edge must throw.
    std::vector<ElementLoad> bad_flux(4);
    bad_flux[0].flux[0] = ComplexVector::Ones(z.size());
    CHECK_THROWS(solver.solve(bad_flux), std::invalid_argument);
}

BSPF_TEST_MAIN("test_sem_multi_element")
