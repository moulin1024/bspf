// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "bspf/core/bspline.hpp"
#include "bspf/uniform/line.hpp"
#include "bspf/uniform/op.hpp"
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

Matrix sample_fn(const Vector& x, double (*f)(double)) {
    Matrix out(x.size(), 1);
    for (Eigen::Index i = 0; i < x.size(); ++i) out(i, 0) = f(x(i));
    return out;
}

double test_f(double x) { return std::sin(2.3 * x) + 0.4 * std::exp(-0.5 * x) + 0.2 * x * x; }
double test_df(double x) { return 2.3 * std::cos(2.3 * x) - 0.2 * std::exp(-0.5 * x) + 0.4 * x; }
double test_d2f(double x) { return -2.3 * 2.3 * std::sin(2.3 * x) + 0.1 * std::exp(-0.5 * x) + 0.4; }
double test_F(double x) {
    return -std::cos(2.3 * x) / 2.3 - 0.8 * std::exp(-0.5 * x) + (0.2 / 3.0) * x * x * x;
}

}  // namespace

BSPF_TEST_CASE(line_derivative_eval_quadrature_primitive_and_jets) {
    const double a = -1.0, b = 2.0;
    for (int n : {65, 128}) {
        const Vector x = linspace(a, b, n);
        const Line line(x);
        const Matrix u = sample_fn(x, test_f);

        const Op d0 = line.derivative(0);
        const Op d1 = line.derivative(1);
        const Op d2 = line.derivative(2);
        CHECK_LE((d0(u) - u).cwiseAbs().maxCoeff(), 1e-12);
        CHECK_LE((d1.matrix() * u - d1(u)).cwiseAbs().maxCoeff(), 1e-10);
        CHECK_LE((d1(u) - sample_fn(x, test_df)).cwiseAbs().maxCoeff(), 1e-8);
        CHECK_LE((d2(u) - sample_fn(x, test_d2f)).cwiseAbs().maxCoeff(), 1e-6);

        // Endpoint jets & affine boundary response.
        const Matrix g = line.jets()(u);
        CHECK_LE((d1(u, g) - d1(u)).cwiseAbs().maxCoeff(), 1e-11);
        Matrix g2 = g;
        g2(0, 0) += 0.3;
        g2(g2.rows() - 1, 0) -= 0.2;
        const Matrix affine = d1(u) + d1.boundary_matrix() * (g2 - g);
        CHECK_LE((d1(u, g2) - affine).cwiseAbs().maxCoeff(), 1e-10);

        // Evaluation at grid points & arbitrary interior points.
        const Vector pts = Vector::LinSpaced(37, a, b);
        CHECK_LE((line.evaluate(pts, 0)(u) - sample_fn(pts, test_f)).cwiseAbs().maxCoeff(), 1e-10);
        CHECK_LE((line.evaluate(pts, 1)(u) - sample_fn(pts, test_df)).cwiseAbs().maxCoeff(), 1e-8);

        // Definite integral and reversed bounds.
        const double integral = line.quadrature(-0.3, 1.4)(u)(0, 0);
        const double exact_int = test_F(1.4) - test_F(-0.3);
        CHECK_NEAR(integral, exact_int, 1e-9);
        CHECK_NEAR(line.quadrature(1.4, -0.3)(u)(0, 0), -integral, 1e-14);

        // Left-anchored primitive & round-trip with d2.
        const Matrix prim = line.primitive(1)(u);
        Matrix exact_prim(n, 1);
        for (int i = 0; i < n; ++i) exact_prim(i, 0) = test_F(x(i)) - test_F(a);
        CHECK_LE((prim - exact_prim).cwiseAbs().maxCoeff(), 1e-9);
        CHECK_LE((d1(line.primitive(2)(u)) - prim).cwiseAbs().maxCoeff(), 1e-6);
    }
}

BSPF_TEST_CASE(chebyshev_endpoints_clustered_knots_and_kkt_rcond) {
    const double a = -1.0, b = 2.0;
    const Vector x = linspace(a, b, 96);
    const Matrix u = sample_fn(x, test_f);

    // Chebyshev endpoint method.
    LineOptions cheb_opt;
    cheb_opt.endpoint_method = EndpointMethod::Chebyshev;
    const Line cheb_line(x, cheb_opt);
    CHECK_LE((cheb_line.derivative(1)(u) - sample_fn(x, test_df)).cwiseAbs().maxCoeff(), 1e-6);

    // Clustered knots & endpoint-scaled knots (variable-width Banded projection).
    LineOptions cl_opt;
    cl_opt.clustering = 2.0;
    const Line cl_line(x, cl_opt);
    const Op cl_d1 = cl_line.derivative(1);
    CHECK_LE((cl_d1.matrix() * u - cl_d1(u)).cwiseAbs().maxCoeff(), 1e-11);
    CHECK_LE((cl_d1(u) - sample_fn(x, test_df)).cwiseAbs().maxCoeff(), 1e-9);

    LineOptions ep_opt;
    ep_opt.knots = endpoint_scaled_knots(a, b, 7, 32, 0.02);
    const Line ep_line(x, ep_opt);
    CHECK_LE((ep_line.derivative(1).matrix() * u - ep_line.derivative(1)(u)).cwiseAbs().maxCoeff(), 1e-10);

    // Symmetric Ruiz KKT equilibration on tiny domain L = 1e-3.
    const Line tiny(linspace(0.0, 1e-3, 128));
    CHECK(tiny.kkt_rcond() > 1e-5);

    // q = 0 line produces empty (0, m) jets.
    LineOptions q0_opt;
    q0_opt.constraint_order = 0;
    const Line q0_line(x, q0_opt);
    CHECK(q0_line.jets()(u).rows() == 0 && q0_line.jets()(u).cols() == 1);
}

BSPF_TEST_CASE(periodic_line_exact_spectral_calculus) {
    const int n = 64;
    const double L = 2.0 * kPi;
    Vector x(n);
    for (int i = 0; i < n; ++i) x(i) = L * i / n;
    const Line pl = Line::periodic(x);
    CHECK(pl.is_periodic());
    CHECK_NEAR(pl.kkt_rcond(), 1.0, 0.0);

    Matrix u(n, 1), du(n, 1), d2u(n, 1);
    for (int i = 0; i < n; ++i) {
        u(i, 0) = std::sin(3.0 * x(i)) + 0.5 * std::cos(5.0 * x(i)) + 1.2;
        du(i, 0) = 3.0 * std::cos(3.0 * x(i)) - 2.5 * std::sin(5.0 * x(i));
        d2u(i, 0) = -9.0 * std::sin(3.0 * x(i)) - 12.5 * std::cos(5.0 * x(i));
    }
    CHECK_LE((pl.derivative(1)(u) - du).cwiseAbs().maxCoeff(), 1e-12);
    CHECK_LE((pl.derivative(2)(u) - d2u).cwiseAbs().maxCoeff(), 1e-11);
    CHECK_NEAR(pl.quadrature()(u)(0, 0), 1.2 * L, 1e-12);
}

BSPF_TEST_CASE(mixed_precision_fft_dynamic_scaling_and_strided_complex_ops) {
    const Vector x = linspace(0.0, 2.0 * kPi, 128);
    LineOptions opt;
    opt.mixed_precision_fft = true;
    const Line l_mix(x, opt);
    const Line l_f64(x);
    CHECK(l_mix.mixed_precision_fft());

    const Matrix u = sample_fn(x, test_f);
    CHECK_LE((l_mix.derivative(2)(u) - l_f64.derivative(2)(u)).cwiseAbs().maxCoeff(), 1e-5);

    // Extreme dynamic-range scales (1e-100 and 1e+100) must not underflow/overflow in float32 FFT.
    for (double scale : {1e-100, 1e+100}) {
        const Matrix us = u * scale;
        const Matrix got = l_mix.derivative(1)(us);
        const Matrix ref = l_f64.derivative(1)(us);
        CHECK_LE((got - ref).cwiseAbs().maxCoeff() / scale, 1e-5);
    }

    // Complex 1D Op on analytic exp(i * 3x).
    const Op d1 = l_f64.derivative(1);
    ComplexMatrix uc(x.size(), 1), duc_exact(x.size(), 1);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        uc(i, 0) = std::exp(Complex(0.0, 3.0 * x(i)));
        duc_exact(i, 0) = Complex(0.0, 3.0) * uc(i, 0);
    }
    CHECK_LE((d1(uc) - duc_exact).cwiseAbs().maxCoeff(), 1e-6);

    // Arbitrary positive (stride, distance) + accumulate + apply_pair.
    const int n = 64, m = 4, stride = 3, dist = n * stride + 5;
    const Line l64(linspace(0.0, 1.0, n));
    const Op op1 = l64.derivative(1), op2 = l64.derivative(2);
    Matrix fmat(n, m);
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < n; ++i) fmat(i, j) = std::sin((j + 1.5) * l64.x()(i));

    std::vector<double> in_buf(static_cast<size_t>(m * dist), 0.0);
    std::vector<double> out1_buf(static_cast<size_t>(m * dist), 1.5);
    std::vector<double> out2_buf(static_cast<size_t>(m * dist), 0.0);
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < n; ++i) in_buf[static_cast<size_t>(j * dist + i * stride)] = fmat(i, j);

    op1.apply({in_buf.data(), stride, dist, m}, {out1_buf.data(), stride, dist, m}, nullptr, true);
    const Matrix ref1 = op1(fmat);
    const Matrix ref2 = op2(fmat);
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < n; ++i)
            CHECK_NEAR(out1_buf[static_cast<size_t>(j * dist + i * stride)], 1.5 + ref1(i, j), 1e-13);

    Op::apply_pair(op1, op2, {in_buf.data(), stride, dist, m},
                   {out1_buf.data(), stride, dist, m}, {out2_buf.data(), stride, dist, m});
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) {
            CHECK_NEAR(out1_buf[static_cast<size_t>(j * dist + i * stride)], ref1(i, j), 1e-13);
            CHECK_NEAR(out2_buf[static_cast<size_t>(j * dist + i * stride)], ref2(i, j), 1e-13);
        }
    }
}

BSPF_TEST_CASE(line_and_op_invalid_inputs_rejected) {
    const Vector x = linspace(0.0, 1.0, 32);
    const Line line(x);
    Vector bad_pts(1);
    bad_pts << 1.5;
    CHECK_THROWS(line.evaluate(bad_pts), std::invalid_argument);
    CHECK_THROWS(line.derivative(1)(Matrix::Zero(10, 1)), std::invalid_argument);
    CHECK_THROWS(line.derivative(1)(Matrix::Zero(32, 1), Matrix::Zero(2, 1)), std::invalid_argument);
    CHECK_THROWS(Line(Vector::Zero(32)), std::invalid_argument);
}

BSPF_TEST_MAIN("test_uniform_line")
