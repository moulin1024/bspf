// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/patch.hpp"

#include <cmath>
#include <stdexcept>

namespace bspf::sem {

namespace {

void check_edge(int edge) {
    if (edge < 0 || edge >= 4) throw std::out_of_range("Expected edge index in [0, 4)");
}

template <class Mat>
void check_square(const Mat& m, Eigen::Index expected, const char* what) {
    if (m.rows() != expected || m.cols() != expected)
        throw std::invalid_argument(what);
}

}  // namespace

CurvedPatch::CurvedPatch(ModalAxis axis, Map2D map, int quad_order)
    : axis_(std::move(axis)),
      map_(std::move(map)),
      rule_(core::gauss_legendre(quad_order > 0 ? quad_order : (3 * axis_.size()) / 2)) {
    if (!map_) throw std::invalid_argument("CurvedPatch requires a valid geometry map");
    const int n = axis_.size();
    const int q = static_cast<int>(rule_.nodes.size());
    if (q < n) throw std::invalid_argument("CurvedPatch quadrature order must be at least n");

    // Validate Jacobian at all nodal points.
    const Vector& nodes = axis_.nodes();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            core::checked_jacobian(map_(nodes[i], nodes[j]));

    std::tie(b_, d_) = axis_.tables(rule_.nodes);

    volume_.resize(q, q);
    metric_.ss.resize(q, q);
    metric_.st.resize(q, q);
    metric_.tt.resize(q, q);
    for (int i = 0; i < q; ++i) {
        for (int j = 0; j < q; ++j) {
            const Geometry2D g = map_(rule_.nodes[i], rule_.nodes[j]);
            const double det = core::checked_jacobian(g);
            const double w = rule_.weights[i] * rule_.weights[j];
            volume_(i, j) = w * det;
            metric_.ss(i, j) = w * g.dt.squaredNorm() / det;
            metric_.st(i, j) = -w * g.ds.dot(g.dt) / det;
            metric_.tt(i, j) = w * g.ds.squaredNorm() / det;
        }
    }
    area_ = volume_.sum();

    // Precompute edge arc-length quadrature weights and outward physical unit normals.
    for (int edge = 0; edge < 4; ++edge) {
        auto& ew = edge_weights_[static_cast<size_t>(edge)];
        auto& en = edge_normals_[static_cast<size_t>(edge)];
        ew.resize(q);
        en.resize(q, 2);
        for (int j = 0; j < q; ++j) {
            const double u = rule_.nodes[j];
            const Geometry2D g = (edge < 2) ? map_(static_cast<double>(edge), u)
                                            : map_(u, static_cast<double>(edge - 2));
            core::checked_jacobian(g);
            const Point tangent = (edge < 2) ? g.dt : g.ds;
            Point normal(tangent.y(), -tangent.x());
            if (edge == 0 || edge == 3) normal = -normal;
            const double length = tangent.norm();
            if (!(length > 0.0) || !std::isfinite(length))
                throw std::invalid_argument("Degenerate edge tangent on CurvedPatch");
            ew[j] = length * rule_.weights[j];
            en.row(j) = (normal / length).transpose();
        }
    }
}

CurvedPatch::CurvedPatch(ModalAxis axis, const CoonsMap2D& coons, int quad_order)
    : CurvedPatch(std::move(axis), coons.as_map2d(), quad_order) {}

const Vector& CurvedPatch::edge_weights(int edge) const {
    check_edge(edge);
    return edge_weights_[static_cast<size_t>(edge)];
}

const Matrix& CurvedPatch::edge_normals(int edge) const {
    check_edge(edge);
    return edge_normals_[static_cast<size_t>(edge)];
}

Matrix CurvedPatch::sample(const ScalarField2D& field) const {
    const Vector& x = axis_.nodes();
    const int n = size();
    Matrix u(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            u(i, j) = field(map_(x[i], x[j]).position);
    return u;
}

Matrix CurvedPatch::sample_boundary(const ScalarField2D& field) const {
    const Vector& x = axis_.nodes();
    const int n = size();
    Matrix u = Matrix::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        u(i, 0) = field(map_(x[i], 0.0).position);
        u(i, n - 1) = field(map_(x[i], 1.0).position);
        if (i > 0 && i < n - 1) {
            u(0, i) = field(map_(0.0, x[i]).position);
            u(n - 1, i) = field(map_(1.0, x[i]).position);
        }
    }
    return u;
}

Matrix CurvedPatch::sample_quadrature(const ScalarField2D& field) const {
    const Vector& x = rule_.nodes;
    const int q = quad_order();
    Matrix values(q, q);
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j)
            values(i, j) = field(map_(x[i], x[j]).position);
    return values;
}

PatchSamples CurvedPatch::evaluate(const Matrix& u, const Vector& s, const Vector& t) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    const auto [bs, ds] = axis_.tables(s);
    const auto [bt, dt] = axis_.tables(t);
    PatchSamples out{bs * u * bt.transpose(), ds * u * bt.transpose(), bs * u * dt.transpose()};
    for (Eigen::Index i = 0; i < s.size(); ++i) {
        for (Eigen::Index j = 0; j < t.size(); ++j) {
            const Geometry2D g = map_(s[i], t[j]);
            const double det = core::checked_jacobian(g);
            const double us = out.dx(i, j);
            const double ut = out.dy(i, j);
            out.dx(i, j) = (g.dt.y() * us - g.ds.y() * ut) / det;
            out.dy(i, j) = (g.ds.x() * ut - g.dt.x() * us) / det;
        }
    }
    return out;
}

PatchSamples CurvedPatch::evaluate_at_quadrature(const Matrix& u) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    PatchSamples out{b_ * u * b_.transpose(), d_ * u * b_.transpose(), b_ * u * d_.transpose()};
    const int q = quad_order();
    for (int i = 0; i < q; ++i) {
        for (int j = 0; j < q; ++j) {
            const Geometry2D g = map_(rule_.nodes[i], rule_.nodes[j]);
            const double det = core::checked_jacobian(g);
            const double us = out.dx(i, j);
            const double ut = out.dy(i, j);
            out.dx(i, j) = (g.dt.y() * us - g.ds.y() * ut) / det;
            out.dy(i, j) = (g.ds.x() * ut - g.dt.x() * us) / det;
        }
    }
    return out;
}

double CurvedPatch::integrate(const Matrix& f_quad) const {
    check_square(f_quad, quad_order(), "Expected a q by q quadrature matrix");
    return volume_.cwiseProduct(f_quad).sum();
}

Complex CurvedPatch::integrate(const ComplexMatrix& f_quad) const {
    check_square(f_quad, quad_order(), "Expected a q by q complex quadrature matrix");
    return volume_.cast<Complex>().cwiseProduct(f_quad).sum();
}

double CurvedPatch::integrate_nodal(const Matrix& u) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    return integrate(Matrix(b_ * u * b_.transpose()));
}

double CurvedPatch::integrate_edge(int edge, const Vector& g_quad) const {
    check_edge(edge);
    if (g_quad.size() != quad_order())
        throw std::invalid_argument("Expected edge flux vector of length q");
    return edge_weights_[static_cast<size_t>(edge)].dot(g_quad);
}

Complex CurvedPatch::integrate_edge(int edge, const ComplexVector& g_quad) const {
    check_edge(edge);
    if (g_quad.size() != quad_order())
        throw std::invalid_argument("Expected complex edge flux vector of length q");
    return (g_quad.array() * edge_weights_[static_cast<size_t>(edge)].array()).sum();
}

double CurvedPatch::relative_l2(const Matrix& u, const Matrix& exact_at_quad) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    check_square(exact_at_quad, quad_order(), "Expected a q by q exact matrix");
    const double norm = (volume_.array() * exact_at_quad.array().square()).sum();
    if (!(norm > 0.0) || !exact_at_quad.allFinite())
        throw std::invalid_argument("Invalid reference field for relative_l2");
    const Matrix error = b_ * u * b_.transpose() - exact_at_quad;
    return std::sqrt((volume_.array() * error.array().square()).sum() / norm);
}

double CurvedPatch::relative_l2(const Matrix& u, const ScalarField2D& exact) const {
    return relative_l2(u, sample_quadrature(exact));
}

Matrix CurvedPatch::project_rhs(const Matrix& f_quad) const {
    check_square(f_quad, quad_order(), "Expected a q by q quadrature matrix");
    return b_.transpose() * volume_.cwiseProduct(f_quad) * b_;
}

ComplexMatrix CurvedPatch::project_rhs(const ComplexMatrix& f_quad) const {
    check_square(f_quad, quad_order(), "Expected a q by q complex quadrature matrix");
    const ComplexMatrix bc = b_.cast<Complex>();
    return bc.transpose() * volume_.cast<Complex>().cwiseProduct(f_quad) * bc;
}

Matrix CurvedPatch::project_nodal_rhs(const Matrix& f_nodal) const {
    check_square(f_nodal, size(), "Expected an n by n nodal matrix");
    return project_rhs(Matrix(b_ * f_nodal * b_.transpose()));
}

Vector CurvedPatch::project_edge_flux(int edge, const Vector& g_quad) const {
    check_edge(edge);
    if (g_quad.size() != quad_order())
        throw std::invalid_argument("Expected edge flux vector of length q");
    return b_.transpose() * g_quad.cwiseProduct(edge_weights_[static_cast<size_t>(edge)]);
}

ComplexVector CurvedPatch::project_edge_flux(int edge, const ComplexVector& g_quad) const {
    check_edge(edge);
    if (g_quad.size() != quad_order())
        throw std::invalid_argument("Expected complex edge flux vector of length q");
    return b_.cast<Complex>().transpose() *
           g_quad.cwiseProduct(edge_weights_[static_cast<size_t>(edge)].cast<Complex>());
}

Matrix CurvedPatch::apply_mass(const Matrix& u) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    return project_nodal_rhs(u);
}

Matrix CurvedPatch::apply_stiffness(const Matrix& u) const {
    check_square(u, size(), "Expected an n by n nodal matrix");
    SumFactorizedStiffness<double> op(b_, d_, metric_);
    return op.apply(u);
}

ComplexMatrix CurvedPatch::assemble_helmholtz(Complex k) const {
    const int n = size();
    const int q = quad_order();
    Matrix stiff = Matrix::Zero(n * n, n * n);
    Matrix mass;
    const bool has_k = (k != Complex{0.0, 0.0});
    if (has_k) mass = Matrix::Zero(n * n, n * n);

    for (int i = 0; i < q; ++i) {
        const Vector ss = metric_.ss.row(i).transpose();
        const Vector st = metric_.st.row(i).transpose();
        const Vector tt = metric_.tt.row(i).transpose();
        const Matrix a = b_.transpose() * ss.asDiagonal() * b_;
        const Matrix c = b_.transpose() * st.asDiagonal() * d_;
        const Matrix e = d_.transpose() * tt.asDiagonal() * d_;
        Matrix m;
        if (has_k) {
            const Vector vol = volume_.row(i).transpose();
            m = b_.transpose() * vol.asDiagonal() * b_;
        }
        for (int s = 0; s < n; ++s) {
            for (int r = 0; r < n; ++r) {
                const double bb = b_(i, s) * b_(i, r);
                stiff.block(s * n, r * n, n, n) +=
                    d_(i, s) * d_(i, r) * a +
                    d_(i, s) * b_(i, r) * c +
                    b_(i, s) * d_(i, r) * c.transpose() +
                    bb * e;
                if (has_k) mass.block(s * n, r * n, n, n) += bb * m;
            }
        }
    }
    ComplexMatrix result = (0.5 * (stiff + stiff.transpose())).cast<Complex>();
    if (has_k) result -= (k * k) * (0.5 * (mass + mass.transpose())).cast<Complex>();
    return result;
}

}  // namespace bspf::sem
