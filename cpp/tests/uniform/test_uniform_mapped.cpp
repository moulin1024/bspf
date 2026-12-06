// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <stdexcept>
#include <vector>

#include "bspf/core/bspline.hpp"
#include "bspf/core/geometry.hpp"
#include "bspf/uniform/mapped.hpp"
#include "bspf/uniform/multipatch.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::uniform;

namespace {

const double kPi = std::acos(-1.0);

SplineCurve segment_curve(Point a, Point b) {
    Matrix cp(2, 2);
    cp << a.x(), a.y(), b.x(), b.y();
    return SplineCurve(cp, 1);
}

SplineCurve arc_curve(double r, double th0, double th1) {
    // Single degree-5 Bezier segment (C^infinity smooth to all orders) approximating a circular arc.
    const int deg = 5, n_ctrl = deg + 1;
    Vector s = Vector::LinSpaced(n_ctrl, 0.0, 1.0);
    Matrix pts(n_ctrl, 2);
    for (int i = 0; i < n_ctrl; ++i) {
        const double th = th0 + (th1 - th0) * s(i);
        pts(i, 0) = r * std::cos(th);
        pts(i, 1) = r * std::sin(th);
    }
    const Vector knots = open_knots(0.0, 1.0, deg, n_ctrl);
    const Matrix cp = basis_matrix(knots, s, deg, 0).colPivHouseholderQr().solve(pts);
    return SplineCurve(cp, knots, deg);
}

}  // namespace

BSPF_TEST_CASE(mapped_grid_2d_analytic_gradient_laplacian_distribution_and_correction) {
    const CoonsMap2D coons = CoonsMap2D::benchmark();
    Vector dist_c(3);
    dist_c << 0.0, 0.35, 1.0;
    EdgeDistribution ed{Distribution(dist_c), Distribution(dist_c), Distribution(), Distribution()};
    Matrix corr_x = Matrix::Constant(2, 2, 0.015);
    Matrix corr_y = Matrix::Constant(2, 2, -0.01);

    const int nx = 40, ny = 38;
    const MappedGrid2D mg(coons.bottom(), coons.right(), coons.top(), coons.left(),
                          nx, ny, {}, ed, corr_x, corr_y);
    CHECK(mg.jacobian().minCoeff() > 0.0);

    // Analytic field f(x, y) = sin(2x + 1.5y) + 0.3 x^2 y.
    Field f{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    Field fx_ex{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    Field fy_ex{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    Field lap_ex{{nx, ny}, std::vector<double>(static_cast<size_t>(nx * ny))};
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            const double x = mg.x()(i, j), y = mg.y()(i, j);
            const size_t idx = static_cast<size_t>(i * ny + j);
            const double s = std::sin(2.0 * x + 1.5 * y);
            const double c = std::cos(2.0 * x + 1.5 * y);
            f.data[idx] = s + 0.3 * x * x * y;
            fx_ex.data[idx] = 2.0 * c + 0.6 * x * y;
            fy_ex.data[idx] = 1.5 * c + 0.3 * x * x;
            lap_ex.data[idx] = -6.25 * s + 0.6 * y;
        }
    }

    const auto [gx, gy] = mg.gradient(f.view());
    const Field lap = mg.laplacian(f.view());
    std::vector<double> gx_buf(f.data.size()), gy_buf(f.data.size()), lap_buf(f.data.size());
    mg.gradient_into(f.view(), gx_buf, gy_buf);
    mg.laplacian_into(f.view(), lap_buf);

    double err_g = 0.0, err_l = 0.0, err_into = 0.0;
    for (size_t idx = 0; idx < f.data.size(); ++idx) {
        err_g = std::max(err_g, std::hypot(gx.data[idx] - fx_ex.data[idx], gy.data[idx] - fy_ex.data[idx]));
        err_l = std::max(err_l, std::abs(lap.data[idx] - lap_ex.data[idx]));
        err_into = std::max({err_into, std::abs(gx_buf[idx] - gx.data[idx]),
                             std::abs(gy_buf[idx] - gy.data[idx]), std::abs(lap_buf[idx] - lap.data[idx])});
    }
    CHECK_LE(err_g, 1e-6);
    CHECK_LE(err_l, 1e-4);
    CHECK_LE(err_into, 1e-14);
}

BSPF_TEST_CASE(multipatch_annulus_and_periodic_shift_analytic) {
    // 1) 4-patch curved annulus (right-handed polar orientation: xi = radial r, eta = angle theta).
    const double r0 = 1.0, r1 = 2.0;
    const int n_r = 24, n_th = 28;
    std::vector<MappedGrid2D> patches;
    std::vector<PatchInterface> ifaces;
    for (int p = 0; p < 4; ++p) {
        const double th0 = p * 0.5 * kPi;
        const double th1 = (p + 1) * 0.5 * kPi;
        const SplineCurve bottom = segment_curve({r0 * std::cos(th0), r0 * std::sin(th0)},
                                                 {r1 * std::cos(th0), r1 * std::sin(th0)});
        const SplineCurve top = segment_curve({r0 * std::cos(th1), r0 * std::sin(th1)},
                                              {r1 * std::cos(th1), r1 * std::sin(th1)});
        const SplineCurve left = arc_curve(r0, th0, th1);
        const SplineCurve right = arc_curve(r1, th0, th1);
        patches.emplace_back(bottom, right, top, left, n_r, n_th);
        // Connect patch p's eta=1 (top, axis 1 side 1) to patch (p+1)%4's eta=0 (bottom, axis 1 side 0).
        ifaces.push_back({{p, 1, 1}, {(p + 1) % 4, 1, 0}, false, {0.0, 0.0}});
    }

    for (int overlap : {0, 6}) {
        const MultiPatch2D mp(patches, ifaces, 1e-8, overlap);
        CHECK(mp.patch_count() == 4);
        CHECK(mp.boundary_faces().size() == 8);  // inner & outer circles (4 faces each)

        std::vector<Field> f(4);
        std::vector<FieldView> fv(4);
        for (int p = 0; p < 4; ++p) {
            const auto& mg = mp.patch(p);
            f[static_cast<size_t>(p)] = Field{mg.shape(), std::vector<double>(static_cast<size_t>(n_r * n_th))};
            for (int i = 0; i < n_r; ++i)
                for (int j = 0; j < n_th; ++j) {
                    const double x = mg.x()(i, j), y = mg.y()(i, j);
                    f[static_cast<size_t>(p)].data[static_cast<size_t>(i * n_th + j)] =
                        std::sin(x + 0.5 * y) + 0.25 * (x * x - y * y);
                }
            fv[static_cast<size_t>(p)] = f[static_cast<size_t>(p)].view();
        }
        CHECK_LE(mp.shared_jump(fv), 1e-13);

        const auto [gx, gy] = mp.gradient(fv);
        const auto lap = mp.laplacian(fv);
        double err_g = 0.0, err_l = 0.0;
        for (int p = 0; p < 4; ++p) {
            const auto& mg = mp.patch(p);
            for (int i = 0; i < n_r; ++i) {
                for (int j = 0; j < n_th; ++j) {
                    const double x = mg.x()(i, j), y = mg.y()(i, j);
                    const size_t idx = static_cast<size_t>(i * n_th + j);
                    const double c = std::cos(x + 0.5 * y);
                    const double s = std::sin(x + 0.5 * y);
                    err_g = std::max(err_g, std::hypot(gx[static_cast<size_t>(p)].data[idx] - (c + 0.5 * x),
                                                       gy[static_cast<size_t>(p)].data[idx] - (0.5 * c - 0.5 * y)));
                    err_l = std::max(err_l, std::abs(lap[static_cast<size_t>(p)].data[idx] - (-1.25 * s)));
                }
            }
        }
        CHECK_LE(err_g, 1e-6);
        CHECK_LE(err_l, 1e-4);
    }

    // 2) Periodic shifted interface (translation in x by L = 2*pi).
    const double L = 2.0 * kPi;
    const MappedGrid2D box(segment_curve({0, 0}, {L, 0}), segment_curve({L, 0}, {L, 1}),
                           segment_curve({0, 1}, {L, 1}), segment_curve({0, 0}, {0, 1}), 41, 33);
    const MultiPatch2D periodic_mp({box}, {{{0, 0, 0}, {0, 0, 1}, false, {L, 0.0}}}, 1e-10, 6);
    Field pf{{41, 33}, std::vector<double>(41 * 33)};
    for (int i = 0; i < 41; ++i)
        for (int j = 0; j < 33; ++j) {
            const double x = box.x()(i, j), y = box.y()(i, j);
            pf.data[static_cast<size_t>(i * 33 + j)] = std::sin(2.0 * x) * std::cos(y);
        }
    const auto plap = periodic_mp.laplacian({pf.view()});
    double per_err = 0.0;
    for (size_t idx = 0; idx < pf.data.size(); ++idx)
        per_err = std::max(per_err, std::abs(plap[0].data[idx] - (-5.0 * pf.data[idx])));
    CHECK_LE(per_err, 1e-6);
}

BSPF_TEST_MAIN("test_uniform_mapped")
