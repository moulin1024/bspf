// SPDX-License-Identifier: GPL-3.0-or-later
// Consistency checks of the C++ core (parity with pybspf is in tests/python).
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bspf/core/bspline.hpp"
#include "bspf/uniform/grid.hpp"
#include "bspf/uniform/mapped.hpp"
#include "bspf/uniform/multipatch.hpp"
#include "bspf/uniform/solver.hpp"

using bspf::uniform::Matrix;
using bspf::uniform::Vector;

namespace {

int failures = 0;

void check(bool ok, const std::string& what, double value) {
    std::printf("%-4s %-52s %.3e\n", ok ? "ok" : "FAIL", what.c_str(), value);
    if (!ok) ++failures;
}

double max_abs(const Matrix& a) { return a.cwiseAbs().maxCoeff(); }

Matrix sample(const Vector& x, const std::function<double(double)>& f) {
    Matrix out(x.size(), 1);
    for (Eigen::Index i = 0; i < x.size(); ++i) out(i, 0) = f(x(i));
    return out;
}

}  // namespace

int main() {
    const double a = -0.3, b = 1.7;
    auto f = [](double x) { return std::sin(3 * x) + std::exp(0.5 * x); };
    auto df = [](double x) { return 3 * std::cos(3 * x) + 0.5 * std::exp(0.5 * x); };
    auto F = [](double x) { return -std::cos(3 * x) / 3 + 2 * std::exp(0.5 * x); };

    for (int n : {65, 128}) {
        const Vector x = Vector::LinSpaced(n, a, b);
        const bspf::uniform::Line line(x);
        const Matrix u = sample(x, f);
        const std::string tag = " (N=" + std::to_string(n) + ")";

        const bspf::uniform::Op dense = line.derivative(1);
        check(max_abs(dense.matrix() * u - dense(u)) < 1e-10, "assembled matrix matches the op" + tag,
              max_abs(dense.matrix() * u - dense(u)));
        check(max_abs(dense(u) - sample(x, df)) < 1e-4, "first derivative converges" + tag, max_abs(dense(u) - sample(x, df)));
        const Matrix d0 = line.derivative(0)(u);
        check(max_abs(d0 - u) < 1e-12, "order-0 derivative reproduces samples" + tag, max_abs(d0 - u));

        // Given jets equal to the estimated ones change nothing; otherwise A_j acts.
        const Matrix g = line.jets()(u);
        check(max_abs(dense(u, g) - dense(u)) < 1e-11, "given estimated jets are a no-op" + tag, max_abs(dense(u, g) - dense(u)));
        Matrix g2 = g;
        g2(0, 0) += 1e-3;
        const Matrix affine = dense.matrix() * u + dense.boundary_matrix() * (g2 - g);
        check(max_abs(dense(u, g2) - affine) < 1e-10, "given jets act through the boundary matrix" + tag,
              max_abs(dense(u, g2) - affine));

        const Matrix at_grid = line.evaluate(x)(u);
        check(max_abs(at_grid - u) < 1e-12, "evaluation at grid points" + tag, max_abs(at_grid - u));
        const Matrix slope = line.evaluate(x, 1)(u);
        check(max_abs(slope - dense(u)) < 1e-10, "evaluated derivative matches grid derivative" + tag, max_abs(slope - dense(u)));

        const double exact = F(1.2) - F(0.1);
        const double integral = line.quadrature(0.1, 1.2)(u)(0, 0);
        check(std::abs(integral - exact) < 1e-9, "definite integral" + tag, std::abs(integral - exact));
        const double reversed = line.quadrature(1.2, 0.1)(u)(0, 0);
        check(std::abs(reversed + integral) < 1e-14, "reversed bounds" + tag, std::abs(reversed + integral));
        const Matrix primitive = line.primitive(1)(u);
        const Matrix expected = sample(x, F).array() - F(a);
        check(max_abs(primitive - expected) < 1e-8, "antiderivative" + tag, max_abs(primitive - expected));
        const Matrix back = dense(line.primitive(2)(u));
        check(max_abs(back - primitive) < 1e-4, "d/dx of the second primitive" + tag, max_abs(back - primitive));
    }

    // 3D: separable field with a batch axis; axis-wise and mixed partials.
    const Vector x = Vector::LinSpaced(33, 0.0, 1.0), y = Vector::LinSpaced(40, -1.0, 1.0), z = Vector::LinSpaced(27, 0.0, 2.0);
    const bspf::uniform::Grid grid({bspf::uniform::Line(x), bspf::uniform::Line(y), bspf::uniform::Line(z)});
    const int batch = 2;
    bspf::uniform::Field u{{33, 40, 27, batch}, std::vector<double>(33 * 40 * 27 * batch)};
    for (int i = 0; i < 33; ++i)
        for (int j = 0; j < 40; ++j)
            for (int k = 0; k < 27; ++k)
                for (int c = 0; c < batch; ++c)
                    u.data[((i * 40 + j) * 27 + k) * batch + c] = (c + 1) * std::sin(x(i)) * std::exp(y(j)) * std::cos(z(k));
    const bspf::uniform::Field dxy = grid.partial(u.view(), {1, 1, 0});
    double err = 0;
    for (int i = 0; i < 33; ++i)
        for (int j = 0; j < 40; ++j)
            for (int k = 0; k < 27; ++k)
                for (int c = 0; c < batch; ++c) {
                    const double e = (c + 1) * std::cos(x(i)) * std::exp(y(j)) * std::cos(z(k));
                    err = std::max(err, std::abs(dxy.data[((i * 40 + j) * 27 + k) * batch + c] - e));
                }
    check(err < 1e-4, "3D mixed partial d_x d_y", err);
    const bspf::uniform::Field lap = grid.laplacian(u.view());
    const bspf::uniform::Field dxx = grid.partial(u.view(), {2, 0, 0});
    const bspf::uniform::Field dyy = grid.partial(u.view(), {0, 2, 0});
    const bspf::uniform::Field dzz = grid.partial(u.view(), {0, 0, 2});
    double lap_error = 0;
    for (size_t i = 0; i < lap.data.size(); ++i)
        lap_error = std::max(lap_error, std::abs(lap.data[i] - (dxx.data[i] + dyy.data[i] + dzz.data[i])));
    check(lap.shape == u.shape && lap_error == 0, "3D native Laplacian accumulation", lap_error);
    const bspf::uniform::Field total = grid.integrate(u.view());
    const double exact = (1 - std::cos(1.0)) * (std::exp(1.0) - std::exp(-1.0)) * std::sin(2.0);
    check(total.shape.size() == 1 && std::abs(total.data[1] - 2 * exact) < 1e-7, "3D box integral, batch kept", std::abs(total.data[1] - 2 * exact));
    Vector xs(1), ys(1), zs(1);
    xs << 0.3;
    ys << 0.25;
    zs << 1.1;
    const bspf::uniform::Field point = grid.interpolate(u.view(), {xs, ys, zs});
    const double pe = std::sin(0.3) * std::exp(0.25) * std::cos(1.1);
    check(std::abs(point.data[0] - pe) < 1e-8, "3D interpolation", std::abs(point.data[0] - pe));

    bool threw = false;
    try { bspf::uniform::Line(x).evaluate(Vector::Constant(1, 1.5)); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "evaluation outside the domain rejected", 0.0);

    // Shapes are checked before any strided read.
    {
        const bspf::uniform::Line line(Vector::LinSpaced(31, 0.0, 1.0));
        const bspf::uniform::Op d1 = line.derivative(1);
        bool rows = false, jet_rows = false;
        try { d1(Matrix::Zero(10, 2)); } catch (const std::invalid_argument&) { rows = true; }
        try { d1(Matrix::Zero(31, 2), Matrix::Zero(3, 2)); } catch (const std::invalid_argument&) { jet_rows = true; }
        check(rows, "wrong sample count rejected", 0.0);
        check(jet_rows, "wrong jet count rejected", 0.0);
        bspf::uniform::LineOptions o;
        o.constraint_order = 0;
        const Matrix none = bspf::uniform::Line(Vector::LinSpaced(31, 0.0, 1.0), o).jets()(Matrix::Ones(31, 3));
        check(none.rows() == 0 && none.cols() == 3, "jets of a q = 0 line are (0, m)", 0.0);
    }

    // Variable-row-width Banded: clustered and endpoint-scaled knots, multi-line batches.
    {
        const Vector xc = Vector::LinSpaced(129, a, b);
        const Matrix u = sample(xc, f);
        Matrix u_batch(xc.size(), 11);
        for (int c = 0; c < 11; ++c) u_batch.col(c) = (c + 1) * u.col(0);

        bspf::uniform::LineOptions oc;
        oc.clustering = 2.0;
        const bspf::uniform::Line lc(xc, oc);
        const bspf::uniform::Op d1c = lc.derivative(1);
        check(max_abs(d1c.matrix() * u_batch - d1c(u_batch)) < 1e-10,
              "variable-width Banded matches matrix (clustering=2)",
              max_abs(d1c.matrix() * u_batch - d1c(u_batch)));
        check(max_abs(d1c(u) - sample(xc, df)) < 1e-5,
              "clustered line first derivative accurate",
              max_abs(d1c(u) - sample(xc, df)));

        bspf::uniform::LineOptions oe;
        oe.knots = bspf::core::endpoint_scaled_knots(a, b, 7, 32, 0.02);
        const bspf::uniform::Line le(xc, oe);
        const bspf::uniform::Op d2e = le.derivative(2);
        const Matrix d2e_batch = d2e(u_batch);
        const double d2e_rel = max_abs(d2e.matrix() * u_batch - d2e_batch) / max_abs(d2e_batch);
        check(d2e_rel < 5e-11,
              "variable-width Banded matches matrix (endpoint knots)", d2e_rel);
    }

    // MappedGrid2D: native fused gradient & laplacian (scalar and batched).
    {
        Matrix b_pts(4, 2), r_pts(4, 2), t_pts(4, 2), l_pts(4, 2);
        b_pts << 0.0, 0.0,  0.33, 0.08,  0.66, -0.05,  1.0, 0.0;
        r_pts << 1.0, 0.0,  1.06, 0.33,  0.95, 0.66,   1.0, 1.0;
        t_pts << 0.0, 1.0,  0.33, 1.05,  0.66, 0.94,   1.0, 1.0;
        l_pts << 0.0, 0.0, -0.04, 0.33,  0.05, 0.66,   0.0, 1.0;
        const bspf::uniform::MappedGrid2D mg(bspf::uniform::SplineCurve(b_pts), bspf::uniform::SplineCurve(r_pts),
                                    bspf::uniform::SplineCurve(t_pts), bspf::uniform::SplineCurve(l_pts), 41, 39);
        const int bdim = 2;
        bspf::uniform::Field mf{{41, 39, bdim}, std::vector<double>(41 * 39 * bdim)};
        for (int i = 0; i < 41; ++i)
            for (int j = 0; j < 39; ++j) {
                const double xv = mg.x()(i, j), yv = mg.y()(i, j);
                const double val = std::sin(2.0 * xv) * std::cos(1.5 * yv);
                for (int c = 0; c < bdim; ++c) mf.data[(i * 39 + j) * bdim + c] = (c + 1) * val;
            }
        const auto [gx, gy] = mg.gradient(mf.view());
        const bspf::uniform::Field px = mg.partial(mf.view(), 1, 0);
        const bspf::uniform::Field py = mg.partial(mf.view(), 0, 1);
        const bspf::uniform::Field mlap = mg.laplacian(mf.view());
        const bspf::uniform::Field pxx = mg.partial(mf.view(), 2, 0);
        const bspf::uniform::Field pyy = mg.partial(mf.view(), 0, 2);

        double g_diff = 0.0, l_diff = 0.0, l_err = 0.0;
        for (size_t idx = 0; idx < mf.data.size(); ++idx) {
            g_diff = std::max({g_diff, std::abs(gx.data[idx] - px.data[idx]), std::abs(gy.data[idx] - py.data[idx])});
            l_diff = std::max(l_diff, std::abs(mlap.data[idx] - (pxx.data[idx] + pyy.data[idx])));
        }
        for (int i = 0; i < 41; ++i)
            for (int j = 0; j < 39; ++j) {
                const double exact_l = -(4.0 + 2.25) * std::sin(2.0 * mg.x()(i, j)) * std::cos(1.5 * mg.y()(i, j));
                for (int c = 0; c < bdim; ++c)
                    l_err = std::max(l_err, std::abs(mlap.data[(i * 39 + j) * bdim + c] - (c + 1) * exact_l));
            }
        check(g_diff < 1e-13, "MappedGrid2D::gradient matches partial(1,0)/(0,1)", g_diff);
        check(l_diff < 1e-12, "MappedGrid2D::laplacian matches partial(2,0)+(0,2)", l_diff);
        check(l_err < 1e-5, "MappedGrid2D::laplacian analytic accuracy", l_err);
    }

    // MultiPatch2D: 2x2 patches with interfaces along both axes (overlap=0 and overlap=8).
    {
        auto rect = [](double x0, double x1, double y0, double y1, int n) {
            Matrix b_c(2, 2), r_c(2, 2), t_c(2, 2), l_c(2, 2);
            b_c << x0, y0, x1, y0;
            r_c << x1, y0, x1, y1;
            t_c << x0, y1, x1, y1;
            l_c << x0, y0, x0, y1;
            return bspf::uniform::MappedGrid2D(bspf::uniform::SplineCurve(b_c, 1), bspf::uniform::SplineCurve(r_c, 1),
                                      bspf::uniform::SplineCurve(t_c, 1), bspf::uniform::SplineCurve(l_c, 1), n, n);
        };
        const std::vector<bspf::uniform::PatchInterface> links = {
            {{0, 0, 1}, {1, 0, 0}, false},
            {{2, 0, 1}, {3, 0, 0}, false},
            {{0, 1, 1}, {2, 1, 0}, false},
            {{1, 1, 1}, {3, 1, 0}, false},
        };
        for (int ov : {0, 8}) {
            const int n = 37;
            std::vector<bspf::uniform::MappedGrid2D> patches = {
                rect(0.0, 1.0, 0.0, 1.0, n),
                rect(1.0, 2.0, 0.0, 1.0, n),
                rect(0.0, 1.0, 1.0, 2.0, n),
                rect(1.0, 2.0, 1.0, 2.0, n),
            };
            const bspf::uniform::MultiPatch2D mp(std::move(patches), links, 1e-10, ov, 12);
            std::vector<bspf::uniform::Field> fields(4);
            std::vector<bspf::uniform::FieldView> views;
            for (int p = 0; p < 4; ++p) {
                fields[p].shape = {n, n};
                fields[p].data.resize(static_cast<size_t>(n * n));
                const auto& g = mp.patch(p);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        fields[p].data[static_cast<size_t>(i * n + j)] = std::sin(1.5 * g.x()(i, j)) * std::cos(1.2 * g.y()(i, j));
                views.push_back(fields[p].view());
            }
            const auto [gx, gy] = mp.gradient(views);
            const auto px = mp.partial(views, 1, 0);
            const auto py = mp.partial(views, 0, 1);
            const auto mlap = mp.laplacian(views);
            const auto pxx = mp.partial(views, 2, 0, false);
            const auto pyy = mp.partial(views, 0, 2, false);
            std::vector<bspf::uniform::Field> psum(4);
            std::vector<bspf::uniform::FieldView> psum_v;
            for (int p = 0; p < 4; ++p) {
                psum[p].shape = pxx[p].shape;
                psum[p].data.resize(pxx[p].data.size());
                for (size_t i = 0; i < psum[p].data.size(); ++i) psum[p].data[i] = pxx[p].data[i] + pyy[p].data[i];
                psum_v.push_back(psum[p].view());
            }
            const auto ref_lap = mp.average_shared(psum_v);

            double g_diff = 0.0, l_diff = 0.0, l_err = 0.0;
            for (int p = 0; p < 4; ++p) {
                const auto& g = mp.patch(p);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) {
                        const size_t idx = static_cast<size_t>(i * n + j);
                        g_diff = std::max({g_diff, std::abs(gx[p].data[idx] - px[p].data[idx]),
                                           std::abs(gy[p].data[idx] - py[p].data[idx])});
                        l_diff = std::max(l_diff, std::abs(mlap[p].data[idx] - ref_lap[p].data[idx]));
                        const double exact_l = -(2.25 + 1.44) * std::sin(1.5 * g.x()(i, j)) * std::cos(1.2 * g.y()(i, j));
                        l_err = std::max(l_err, std::abs(mlap[p].data[idx] - exact_l));
                    }
            }
            const std::string tag = " (overlap=" + std::to_string(ov) + ")";
            check(g_diff < 1e-13, "MultiPatch2D::gradient matches partial" + tag, g_diff);
            check(l_diff < 1e-12, "MultiPatch2D::laplacian matches partial" + tag, l_diff);
            check(l_err < 1e-5, "MultiPatch2D::laplacian analytic accuracy" + tag, l_err);
        }
    }

    // P1: fused apply_along_pair, _into zero-alloc APIs, banded Galerkin, parallel & thread-safety.
    {
        const Vector gx = Vector::LinSpaced(48, 0.0, 2.0);
        const Vector gy = Vector::LinSpaced(44, 0.0, 2.0);
        const Vector gz = Vector::LinSpaced(40, 0.0, 2.0);
        const bspf::uniform::Grid g3({bspf::uniform::Line(gx), bspf::uniform::Line(gy), bspf::uniform::Line(gz)});
        const size_t n_tot = 48 * 44 * 40;  // 84,480 > parallel threshold (32,768)
        bspf::uniform::Field f3{{48, 44, 40}, std::vector<double>(n_tot)};
        for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 44; ++j)
                for (int k = 0; k < 40; ++k)
                    f3.data[(i * 44 + j) * 40 + k] = std::sin(1.5 * gx(i)) * std::cos(1.2 * gy(j)) * std::exp(0.2 * gz(k));

        // apply_along_pair on all 3 axes (covers before==1, middle slabs, after==1).
        double pair_err = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            auto [p1, p2] = bspf::uniform::apply_along_pair(g3.derivative(axis, 1), g3.derivative(axis, 2), f3.view(), axis);
            std::vector<int> o1(3, 0), o2(3, 0);
            o1[axis] = 1;
            o2[axis] = 2;
            const bspf::uniform::Field r1 = g3.partial(f3.view(), o1);
            const bspf::uniform::Field r2 = g3.partial(f3.view(), o2);
            for (size_t idx = 0; idx < n_tot; ++idx) {
                pair_err = std::max(pair_err, std::abs(p1.data[idx] - r1.data[idx]));
                pair_err = std::max(pair_err, std::abs(p2.data[idx] - r2.data[idx]));
            }
        }
        check(pair_err < 1e-12, "3D parallel apply_along_pair matches partial (all axes)", pair_err);

        // laplacian_into & overlap rejection
        std::vector<double> lap_buf(n_tot);
        g3.laplacian_into(f3.view(), lap_buf);
        const bspf::uniform::Field lap_ref = g3.laplacian(f3.view());
        double lap_into_err = 0.0;
        for (size_t idx = 0; idx < n_tot; ++idx) lap_into_err = std::max(lap_into_err, std::abs(lap_buf[idx] - lap_ref.data[idx]));
        check(lap_into_err == 0.0, "Grid::laplacian_into matches laplacian", lap_into_err);
        bool overlap_rejected = false;
        try { g3.laplacian_into(f3.view(), f3.data); }
        catch (const std::invalid_argument&) { overlap_rejected = true; }
        check(overlap_rejected, "Grid::laplacian_into rejects overlapping buffer", 0.0);

        // Banded GalerkinLine exactness + 3D parallel weak_laplacian_into
        const bspf::uniform::GalerkinLine& gal0 = g3.galerkin(0);
        const Matrix u1d = Matrix::Random(48, 9);
        const double gal_err = max_abs(gal0.second_derivative(u1d) - gal0.exact_second_derivative(u1d));
        check(gal_err < 1e-9, "banded GalerkinLine matches exact_second_derivative", gal_err);

        std::vector<double> wlap_buf(n_tot);
        g3.weak_laplacian_into(f3.view(), wlap_buf);
        const bspf::uniform::Field wlap_ref = g3.weak_laplacian(f3.view());
        double wlap_into_err = 0.0;
        for (size_t idx = 0; idx < n_tot; ++idx) wlap_into_err = std::max(wlap_into_err, std::abs(wlap_buf[idx] - wlap_ref.data[idx]));
        check(wlap_into_err == 0.0, "Grid::weak_laplacian_into matches weak_laplacian", wlap_into_err);

        // Analytic check on 3D parallel weak_laplacian (homogeneous Dirichlet sin*sin*sin).
        bspf::uniform::Field f_sin{{48, 44, 40}, std::vector<double>(n_tot)};
        for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 44; ++j)
                for (int k = 0; k < 40; ++k)
                    f_sin.data[(i * 44 + j) * 40 + k] =
                        std::sin(0.5 * M_PI * gx(i)) * std::sin(0.5 * M_PI * gy(j)) * std::sin(0.5 * M_PI * gz(k));
        g3.weak_laplacian_into(f_sin.view(), wlap_buf);
        double w_ana_err = 0.0;
        for (int i = 1; i < 47; ++i)
            for (int j = 1; j < 43; ++j)
                for (int k = 1; k < 39; ++k) {
                    const size_t idx = (i * 44 + j) * 40 + k;
                    const double exact_w = -3.0 * (0.25 * M_PI * M_PI) * f_sin.data[idx];
                    w_ana_err = std::max(w_ana_err, std::abs(wlap_buf[idx] - exact_w));
                }
        check(w_ana_err < 1e-6, "3D parallel weak_laplacian_into analytic accuracy", w_ana_err);

        // MappedGrid2D _into APIs
        Matrix b_p(2, 2), r_p(2, 2), t_p(2, 2), l_p(2, 2);
        b_p << 0.0, 0.0, 1.0, 0.0;
        r_p << 1.0, 0.0, 1.0, 1.0;
        t_p << 0.0, 1.0, 1.0, 1.0;
        l_p << 0.0, 0.0, 0.0, 1.0;
        const bspf::uniform::MappedGrid2D mg_into(bspf::uniform::SplineCurve(b_p, 1), bspf::uniform::SplineCurve(r_p, 1),
                                         bspf::uniform::SplineCurve(t_p, 1), bspf::uniform::SplineCurve(l_p, 1), 33, 33);
        bspf::uniform::Field f2{{33, 33}, std::vector<double>(33 * 33)};
        for (int i = 0; i < 33; ++i)
            for (int j = 0; j < 33; ++j) f2.data[i * 33 + j] = std::sin(2.0 * mg_into.x()(i, j)) * std::cos(1.5 * mg_into.y()(i, j));
        std::vector<double> gx_buf(33 * 33), gy_buf(33 * 33), ml_buf(33 * 33);
        mg_into.gradient_into(f2.view(), gx_buf, gy_buf);
        mg_into.laplacian_into(f2.view(), ml_buf);
        const auto [mg_gx, mg_gy] = mg_into.gradient(f2.view());
        const bspf::uniform::Field mg_ml = mg_into.laplacian(f2.view());
        double mg_into_err = 0.0;
        for (size_t idx = 0; idx < f2.data.size(); ++idx)
            mg_into_err = std::max({mg_into_err, std::abs(gx_buf[idx] - mg_gx.data[idx]),
                                    std::abs(gy_buf[idx] - mg_gy.data[idx]), std::abs(ml_buf[idx] - mg_ml.data[idx])});
        check(mg_into_err == 0.0, "MappedGrid2D::gradient_into/laplacian_into exact", mg_into_err);

        // Concurrent caller thread-safety check on shared Grid / FFT cache / thread pool.
        std::vector<std::thread> threads;
        std::vector<double> thread_errs(4, 0.0);
        for (int tid = 0; tid < 4; ++tid) {
            threads.emplace_back([&, tid] {
                std::vector<double> buf(n_tot);
                for (int rep = 0; rep < 3; ++rep) {
                    g3.laplacian_into(f3.view(), buf);
                    for (size_t idx = 0; idx < n_tot; ++idx)
                        thread_errs[tid] = std::max(thread_errs[tid], std::abs(buf[idx] - lap_ref.data[idx]));
                }
            });
        }
        for (auto& th : threads) th.join();
        double max_thread_err = 0.0;
        for (double e : thread_errs) max_thread_err = std::max(max_thread_err, e);
        check(max_thread_err == 0.0, "concurrent multi-caller thread safety (4 threads)", max_thread_err);
    }

    // P2: KKT rcond, periodic Line + mixed Grid, mixed-precision fftwf with extreme scale,
    //     arbitrary-stride Op::apply, complex fields, and DirichletHelmholtzSolver (1D/2D/3D).
    {
        // 1. KKT rcond & small-domain scale invariance
        const bspf::uniform::Line l_tiny(Vector::LinSpaced(65, 0.0, 1e-3));
        check(l_tiny.kkt_rcond() > 1e-6, "KKT rcond well-conditioned on L=1e-3", l_tiny.kkt_rcond());

        // 2. Periodic Line + mixed periodic/non-periodic 2D Grid
        const int np = 64;
        const double L = 2.0 * M_PI;
        Vector xp(np);
        for (int i = 0; i < np; ++i) xp(i) = L * static_cast<double>(i) / np;
        const bspf::uniform::Line lp = bspf::uniform::Line::periodic(xp);
        check(lp.is_periodic() && lp.n_basis() == 0 && lp.constraint_order() == 0,
              "periodic Line metadata", 0.0);
        Matrix fp(np, 1), exact_dp1(np, 1), exact_dp2(np, 1);
        for (int i = 0; i < np; ++i) {
            fp(i, 0) = std::sin(3.0 * xp(i)) + 0.5 * std::cos(5.0 * xp(i));
            exact_dp1(i, 0) = 3.0 * std::cos(3.0 * xp(i)) - 2.5 * std::sin(5.0 * xp(i));
            exact_dp2(i, 0) = -9.0 * std::sin(3.0 * xp(i)) - 12.5 * std::cos(5.0 * xp(i));
        }
        check(max_abs(lp.derivative(1)(fp) - exact_dp1) < 1e-12,
              "periodic Line d1 spectral accuracy", max_abs(lp.derivative(1)(fp) - exact_dp1));
        check(max_abs(lp.derivative(2)(fp) - exact_dp2) < 1e-11,
              "periodic Line d2 spectral accuracy", max_abs(lp.derivative(2)(fp) - exact_dp2));
        Matrix fp_pos(np, 1);
        for (int i = 0; i < np; ++i) fp_pos(i, 0) = 1.5 + std::cos(2.0 * xp(i));
        const double p_int = lp.quadrature()(fp_pos)(0, 0);
        check(std::abs(p_int - 1.5 * L) < 1e-13, "periodic Line full-period quadrature", std::abs(p_int - 1.5 * L));

        const Vector y_np = Vector::LinSpaced(41, 0.0, 1.0);
        const bspf::uniform::Grid g_mix({lp, bspf::uniform::Line(y_np)});
        bspf::uniform::Field f_mix{{np, 41}, std::vector<double>(np * 41)};
        for (int i = 0; i < np; ++i)
            for (int j = 0; j < 41; ++j)
                f_mix.data[i * 41 + j] = std::sin(2.0 * xp(i)) * std::exp(0.7 * y_np(j));
        const bspf::uniform::Field lap_mix = g_mix.laplacian(f_mix.view());
        double mix_err = 0.0;
        for (int i = 0; i < np; ++i)
            for (int j = 0; j < 41; ++j) {
                const double ex = (-4.0 + 0.49) * f_mix.data[i * 41 + j];
                mix_err = std::max(mix_err, std::abs(lap_mix.data[i * 41 + j] - ex));
            }
        check(mix_err < 1e-7, "mixed periodic + BSPF 2D Grid::laplacian", mix_err);

        // 3. Mixed-precision fftwf with extreme dynamic range (1e-100 and 1e+100)
        bspf::uniform::LineOptions om;
        om.mixed_precision_fft = true;
        const Vector xm = Vector::LinSpaced(96, 0.0, 2.0);
        const bspf::uniform::Line lm_f64(xm);
        const bspf::uniform::Line lm_mix(xm, om);
        Matrix um(96, 1);
        for (int i = 0; i < 96; ++i) um(i, 0) = std::sin(3.0 * xm(i)) + std::exp(0.4 * xm(i));
        const Matrix ref_d2 = lm_f64.derivative(2)(um);
        const Matrix mix_d2 = lm_mix.derivative(2)(um);
        const double rel_mix = max_abs(mix_d2 - ref_d2) / max_abs(ref_d2);
        check(rel_mix < 1e-11, "mixed_precision_fft matches f64 on smooth d2", rel_mix);
        for (double mag : {1e-100, 1e+100}) {
            const Matrix scaled = um * mag;
            const Matrix got = lm_mix.derivative(2)(scaled);
            const double rel = max_abs(got - ref_d2 * mag) / (max_abs(ref_d2) * mag);
            check(rel < 1e-10, "mixed_precision_fft dynamic scaling safe", rel);
        }

        // 4. Arbitrary-stride Op::apply (stride=3, distance=105)
        const bspf::uniform::Line ls(Vector::LinSpaced(33, 0.0, 1.5));
        const bspf::uniform::Op d1s = ls.derivative(1);
        const Matrix fs_ref = Matrix::Random(33, 5);
        const Matrix ys_ref = d1s(fs_ref);
        std::vector<double> in_strided(5 * 105 + 16, -999.0);
        std::vector<double> out_strided(5 * 105 + 16, 0.0);
        for (int l = 0; l < 5; ++l)
            for (int i = 0; i < 33; ++i) in_strided[l * 105 + i * 3] = fs_ref(i, l);
        d1s.apply({in_strided.data(), 3, 105, 5}, {out_strided.data(), 3, 105, 5});
        double str_err = 0.0;
        for (int l = 0; l < 5; ++l)
            for (int i = 0; i < 33; ++i)
                str_err = std::max(str_err, std::abs(out_strided[l * 105 + i * 3] - ys_ref(i, l)));
        check(str_err == 0.0, "Op::apply arbitrary positive (stride, distance)", str_err);

        // 5. Complex fields: 1D Op and 2D Grid::laplacian on exp(i(2x + 3y))
        const Vector xc2 = Vector::LinSpaced(41, 0.0, 1.5);
        const Vector yc2 = Vector::LinSpaced(37, 0.0, 1.2);
        const bspf::uniform::Grid gc2({bspf::uniform::Line(xc2), bspf::uniform::Line(yc2)});
        bspf::uniform::ComplexField cf2{{41, 37}, std::vector<std::complex<double>>(41 * 37)};
        for (int i = 0; i < 41; ++i)
            for (int j = 0; j < 37; ++j)
                cf2.data[i * 37 + j] = std::exp(std::complex<double>(0.0, 2.0 * xc2(i) + 3.0 * yc2(j)));
        const bspf::uniform::ComplexField clap = gc2.laplacian(cf2.view());
        double c_err = 0.0;
        for (size_t idx = 0; idx < cf2.data.size(); ++idx)
            c_err = std::max(c_err, std::abs(clap.data[idx] - (-13.0 * cf2.data[idx])));
        check(c_err < 1e-6, "2D complex Grid::laplacian on exp(i(2x+3y))", c_err);
        bspf::uniform::ComplexMatrix cm1(41, 2);
        for (int i = 0; i < 41; ++i) {
            cm1(i, 0) = std::exp(std::complex<double>(0.0, 2.0 * xc2(i)));
            cm1(i, 1) = std::exp(std::complex<double>(0.3 * xc2(i), -1.5 * xc2(i)));
        }
        const bspf::uniform::ComplexMatrix cm1_d1 = gc2.line(0).derivative(1)(cm1);
        double c1_err = 0.0;
        for (int i = 0; i < 41; ++i) {
            c1_err = std::max(c1_err, std::abs(cm1_d1(i, 0) - std::complex<double>(0.0, 2.0) * cm1(i, 0)));
            c1_err = std::max(c1_err, std::abs(cm1_d1(i, 1) - std::complex<double>(0.3, -1.5) * cm1(i, 1)));
        }
        check(c1_err < 1e-8, "1D complex Op::operator() accuracy", c1_err);

        // 6. DirichletHelmholtzSolver: 2D inhomogeneous Poisson + 3D inhomogeneous Helmholtz
        const Vector sx = Vector::LinSpaced(41, 0.0, 1.0);
        const Vector sy = Vector::LinSpaced(39, 0.0, 1.2);
        const bspf::uniform::Grid gs2({bspf::uniform::Line(sx), bspf::uniform::Line(sy)});
        const bspf::uniform::DirichletHelmholtzSolver solver2(gs2);
        bspf::uniform::Field u2_exact{{41, 39}, std::vector<double>(41 * 39)};
        bspf::uniform::Field rhs2{{41, 39}, std::vector<double>(41 * 39)};
        const double alpha2 = 2.5, beta2 = 0.4;
        for (int i = 0; i < 41; ++i)
            for (int j = 0; j < 39; ++j) {
                const double xv = sx(i), yv = sy(j);
                const double uval = std::sin(2.0 * xv + 0.3) * std::cos(1.7 * yv - 0.2) + 0.2 * xv * xv;
                const double lapv = -(4.0 + 2.89) * std::sin(2.0 * xv + 0.3) * std::cos(1.7 * yv - 0.2) + 0.4;
                u2_exact.data[i * 39 + j] = uval;
                rhs2.data[i * 39 + j] = alpha2 * uval - beta2 * lapv;
            }
        const bspf::uniform::FieldView u2_bc = u2_exact.view();
        const bspf::uniform::Field u2_sol = solver2.solve(rhs2.view(), alpha2, beta2, &u2_bc);
        // Check exact Galerkin discrete residual with boundary laplacian wall_values = (alpha u - rhs) / beta.
        bspf::uniform::Field lap2_walls{{41, 39}, std::vector<double>(41 * 39)};
        for (size_t idx = 0; idx < lap2_walls.data.size(); ++idx)
            lap2_walls.data[idx] = (alpha2 * u2_sol.data[idx] - rhs2.data[idx]) / beta2;
        const bspf::uniform::FieldView lw2 = lap2_walls.view();
        const bspf::uniform::Field wlap_sol = gs2.weak_laplacian(u2_sol.view(), &lw2);
        double res2 = 0.0, ana2 = 0.0;
        for (int i = 1; i < 40; ++i)
            for (int j = 1; j < 38; ++j) {
                const size_t idx = i * 39 + j;
                res2 = std::max(res2, std::abs((alpha2 * u2_sol.data[idx] - beta2 * wlap_sol.data[idx]) - rhs2.data[idx]));
                ana2 = std::max(ana2, std::abs(u2_sol.data[idx] - u2_exact.data[idx]));
            }
        check(res2 < 1e-10, "2D DirichletHelmholtzSolver exact discrete residual", res2);
        check(ana2 < 1e-8, "2D DirichletHelmholtzSolver analytic accuracy", ana2);

        // 3D inhomogeneous Poisson (alpha=0, beta=1)
        const Vector tz = Vector::LinSpaced(25, 0.0, 1.0);
        const bspf::uniform::Grid gs3({bspf::uniform::Line(tz), bspf::uniform::Line(tz), bspf::uniform::Line(tz)});
        const bspf::uniform::DirichletHelmholtzSolver solver3(gs3);
        const size_t n3 = 25 * 25 * 25;
        bspf::uniform::Field u3_exact{{25, 25, 25}, std::vector<double>(n3)};
        bspf::uniform::Field rhs3{{25, 25, 25}, std::vector<double>(n3)};
        for (int i = 0; i < 25; ++i)
            for (int j = 0; j < 25; ++j)
                for (int k = 0; k < 25; ++k) {
                    const size_t idx = (i * 25 + j) * 25 + k;
                    const double uv = std::sin(1.3 * tz(i) + 0.2) * std::cos(1.1 * tz(j)) * std::exp(0.3 * tz(k));
                    const double lv = (-1.69 - 1.21 + 0.09) * uv;
                    u3_exact.data[idx] = uv;
                    rhs3.data[idx] = -lv;
                }
        const bspf::uniform::FieldView u3_bc = u3_exact.view();
        const bspf::uniform::Field u3_sol = solver3.solve(rhs3.view(), 0.0, 1.0, &u3_bc);
        bspf::uniform::Field lap3_walls{{25, 25, 25}, std::vector<double>(n3)};
        for (size_t idx = 0; idx < n3; ++idx) lap3_walls.data[idx] = -rhs3.data[idx];
        const bspf::uniform::FieldView lw3 = lap3_walls.view();
        const bspf::uniform::Field wlap3 = gs3.weak_laplacian(u3_sol.view(), &lw3);
        double res3 = 0.0, ana3 = 0.0;
        for (int i = 1; i < 24; ++i)
            for (int j = 1; j < 24; ++j)
                for (int k = 1; k < 24; ++k) {
                    const size_t idx = (i * 25 + j) * 25 + k;
                    res3 = std::max(res3, std::abs(-wlap3.data[idx] - rhs3.data[idx]));
                    ana3 = std::max(ana3, std::abs(u3_sol.data[idx] - u3_exact.data[idx]));
                }
        check(res3 < 1e-10, "3D DirichletHelmholtzSolver Poisson residual", res3);
        check(ana3 < 1e-8, "3D DirichletHelmholtzSolver Poisson analytic accuracy", ana3);
    }

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
