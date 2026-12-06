// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/curved_poisson.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace bspf::sem {

namespace {

Matrix interior(const Matrix& u) {
    return u.block(1, 1, u.rows() - 2, u.cols() - 2);
}

double frobenius_dot(const Matrix& a, const Matrix& b) {
    return a.cwiseProduct(b).sum();
}

}  // namespace

struct CurvedPoissonSolver::Impl {
    int n;
    CurvedPatch patch;
    Matrix v;
    Matrix inverse;
    Matrix boundary;
    Matrix lift;
    std::optional<SumFactorizedStiffness<double>> full, modal;
    std::optional<SumFactorizedStiffness<float>> inner;
    double center = 1.0;
    double radius = 0.0;

    Impl(Map2D map, int size, int q, ModalAxisOptions axis_options)
        : n(size), patch(ModalAxis(size, axis_options), std::move(map), q) {
        const core::Eigen1D eig =
            patch.axis().eigen_1d(BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet, patch.quad_order());
        // eig.eigenvalues are <= 0; positive Dirichlet stiffness eigenvalues are -eig.eigenvalues.
        const Vector lambda = -eig.eigenvalues;
        v = eig.V;

        const auto& m = patch.metric();
        const double ref_s = m.ss.sum();
        const double ref_t = m.tt.sum();
        inverse.resize(n - 2, n - 2);
        for (int i = 0; i < n - 2; ++i)
            for (int j = 0; j < n - 2; ++j)
                inverse(i, j) = 1.0 / (ref_s * lambda[i] + ref_t * lambda[j]);

        double lo = std::numeric_limits<double>::infinity();
        double hi = 0.0;
        const int qo = patch.quad_order();
        const Vector& rw = patch.quadrature().weights;
        for (int i = 0; i < qo; ++i) {
            for (int j = 0; j < qo; ++j) {
                const double w = rw[i] * rw[j];
                const double a = m.ss(i, j) / (w * ref_s);
                const double c = m.tt(i, j) / (w * ref_t);
                const double cross = m.st(i, j) / (w * std::sqrt(ref_s * ref_t));
                const double high = 0.5 * (a + c + std::hypot(a - c, 2.0 * cross));
                lo = std::min(lo, 1.0 / (ref_s * ref_t * high));
                hi = std::max(hi, high);
            }
        }
        lo *= 0.95;
        hi *= 1.05;
        if (!(lo > 0.0 && hi > lo && std::isfinite(hi)))
            throw std::runtime_error("Invalid Chebyshev spectral bounds for CurvedPoissonSolver");
        center = 0.5 * (hi + lo);
        radius = 0.5 * (hi - lo);

        const Matrix& b = patch.basis_table();
        const Matrix& d = patch.deriv_table();
        const Matrix bi = b.middleCols(1, n - 2);
        const Matrix di = d.middleCols(1, n - 2);
        full.emplace(b, d, m);
        const Matrix mb = bi * v;
        const Matrix md = di * v;
        modal.emplace(mb, md, m);
        inner.emplace(mb, md, m);
    }

    Matrix chebyshev6(const Matrix& rhs) {
        Matrix step = inverse.cwiseProduct(rhs) / center;
        Matrix result = step;
        Matrix remaining = rhs;
        const double sigma = center / radius;
        double rho = 1.0 / sigma;
        for (int k = 1; k < 6; ++k) {
            remaining -= inner->apply(step.cast<float>()).cast<double>();
            const double next = 1.0 / (2.0 * sigma - rho);
            step = (next * rho) * step + (2.0 * next / radius) * inverse.cwiseProduct(remaining);
            result += step;
            rho = next;
        }
        return result;
    }

    Matrix pcg(const Matrix& nodal_load, double tol, int& steps) {
        const Matrix rhs = v.transpose() * nodal_load * v;
        const double target = tol * rhs.norm();
        Matrix x = Matrix::Zero(n - 2, n - 2);
        Matrix r = rhs;
        if (r.norm() == 0.0) return x;
        Matrix p = chebyshev6(r);
        double rho = frobenius_dot(r, p);
        for (int i = 0; i < 1000; ++i) {
            const Matrix ap = modal->apply(p);
            const double curvature = frobenius_dot(p, ap);
            if (!(rho > 0.0 && curvature > 0.0 && std::isfinite(curvature)))
                throw std::runtime_error("CurvedPoissonSolver PCG lost positive definiteness");
            const double alpha = rho / curvature;
            x += alpha * p;
            r -= alpha * ap;
            ++steps;
            const bool refresh = (i + 1) % 40 == 0 || r.norm() <= target;
            if (refresh) {
                r = rhs - modal->apply(x);
                if (r.norm() <= target) return v * x * v.transpose();
            }
            Matrix z = chebyshev6(r);
            const double next = frobenius_dot(r, z);
            if (refresh) p = z;
            else p = z + (next / rho) * p;
            rho = next;
        }
        throw std::runtime_error("CurvedPoissonSolver PCG iteration limit exceeded");
    }

    double defect(const Matrix& r, const Matrix& u) const {
        const Matrix z = inverse.cwiseProduct(v.transpose() * r * v);
        return (v * z * v.transpose()).norm() / std::max(u.norm(), 1e-300);
    }

    CurvedPoissonSolution solve(const Matrix& f, const Matrix& g) {
        if (f.rows() != n || f.cols() != n || g.rows() != n || g.cols() != n)
            throw std::invalid_argument("Expected n by n nodal RHS and boundary matrices");
        Matrix trace = g;
        trace.block(1, 1, n - 2, n - 2).setZero();
        if (!f.allFinite() || !trace.allFinite())
            throw std::invalid_argument("Nonfinite RHS or boundary data");
        if (boundary.size() == 0 || boundary != trace) {
            lift = interior(full->apply(trace));
            boundary = trace;
        }
        const Matrix load = interior(patch.project_nodal_rhs(f));
        const Matrix rhs = load - lift;

        CurvedPoissonSolution out{trace, 0, 0, 0.0, 0.0};
        out.pressure.block(1, 1, n - 2, n - 2) += pcg(rhs, 1e-13, out.iterations);
        Matrix r = load - interior(full->apply(out.pressure));
        out.preconditioned_defect = defect(r, out.pressure);
        while (out.preconditioned_defect > 1e-13 && out.refinements < 3) {
            Matrix candidate = out.pressure;
            candidate.block(1, 1, n - 2, n - 2) += pcg(r, 0.01, out.iterations);
            Matrix next = load - interior(full->apply(candidate));
            const double indicator = defect(next, candidate);
            if (!(indicator < out.preconditioned_defect)) break;
            out.pressure = std::move(candidate);
            r = std::move(next);
            out.preconditioned_defect = indicator;
            ++out.refinements;
        }
        out.relative_residual = r.norm() / std::max(rhs.norm(), 1e-300);
        if (!out.pressure.allFinite() ||
            !(out.relative_residual <= 2e-11 && out.preconditioned_defect <= 1e-12))
            throw std::runtime_error("CurvedPoissonSolver FP64 residual or defect check failed");
        return out;
    }
};

CurvedPoissonSolver::CurvedPoissonSolver(CoonsMap2D map, int n, int quad_order, ModalAxisOptions axis_options)
    : impl_(std::make_unique<Impl>(map.as_map2d(), n, quad_order, axis_options)) {}

CurvedPoissonSolver::CurvedPoissonSolver(Map2D map, int n, int quad_order, ModalAxisOptions axis_options)
    : impl_(std::make_unique<Impl>(std::move(map), n, quad_order, axis_options)) {}

CurvedPoissonSolver::~CurvedPoissonSolver() = default;
CurvedPoissonSolver::CurvedPoissonSolver(CurvedPoissonSolver&&) noexcept = default;
CurvedPoissonSolver& CurvedPoissonSolver::operator=(CurvedPoissonSolver&&) noexcept = default;

const CurvedPatch& CurvedPoissonSolver::patch() const { return impl_->patch; }

CurvedPoissonSolution CurvedPoissonSolver::solve(const Matrix& nodal_rhs, const Matrix& boundary) {
    return impl_->solve(nodal_rhs, boundary);
}

}  // namespace bspf::sem
