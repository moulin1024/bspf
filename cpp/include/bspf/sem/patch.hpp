// SPDX-License-Identifier: GPL-3.0-or-later
// Independent curved quadrilateral spectral-element patch:
// provides physical field evaluation, physical gradient differentiation,
// volume & boundary arc-length integration, outward unit normals,
// sum-factorized matrix-free weak mass/stiffness operators, and Helmholtz assembly.
#pragma once

#include <array>
#include <functional>

#include "bspf/core/geometry.hpp"
#include "bspf/sem/axis.hpp"

namespace bspf::sem {

using core::CoonsMap2D;
using core::Cubic;
using core::Geometry2D;
using core::Map2D;
using core::Point;

using ScalarField2D = std::function<double(const Point&)>;

struct PatchSamples {
    Matrix value;
    Matrix dx;
    Matrix dy;
};

struct PatchMetric {
    Matrix ss;
    Matrix st;
    Matrix tt;
};

// Reusable sum-factorized 2D weak stiffness workspace: u -> int (grad phi . grad u) dA.
template <class Scalar>
class SumFactorizedStiffness {
public:
    using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

    SumFactorizedStiffness(const Matrix& basis, const Matrix& deriv, const PatchMetric& metric)
        : b_(basis.cast<Scalar>()),
          d_(deriv.cast<Scalar>()),
          ss_(metric.ss.cast<Scalar>()),
          st_(metric.st.cast<Scalar>()),
          tt_(metric.tt.cast<Scalar>()) {}

    Mat apply(const Mat& u) {
        tmp_.noalias() = d_ * u;
        fs_.noalias() = tmp_ * b_.transpose();
        tmp_.noalias() = b_ * u;
        ft_.noalias() = tmp_ * d_.transpose();
        for (Eigen::Index k = 0; k < fs_.size(); ++k) {
            const Scalar s = fs_(k);
            const Scalar t = ft_(k);
            fs_(k) = ss_(k) * s + st_(k) * t;
            ft_(k) = st_(k) * s + tt_(k) * t;
        }
        tmp_.noalias() = d_.transpose() * fs_;
        Mat out = tmp_ * b_;
        tmp_.noalias() = b_.transpose() * ft_;
        out.noalias() += tmp_ * d_;
        return out;
    }

private:
    Mat b_, d_, ss_, st_, tt_;
    Mat tmp_, fs_, ft_;
};

class CurvedPatch {
public:
    // quad_order = 0 selects 3 * n / 2.
    CurvedPatch(ModalAxis axis, Map2D map, int quad_order = 0);
    CurvedPatch(ModalAxis axis, const CoonsMap2D& coons, int quad_order = 0);

    const ModalAxis& axis() const { return axis_; }
    const Map2D& map_fn() const { return map_; }
    Geometry2D map(double s, double t) const { return map_(s, t); }
    const Quadrature& quadrature() const { return rule_; }
    const Matrix& basis_table() const { return b_; }
    const Matrix& deriv_table() const { return d_; }
    const Matrix& volume_weights() const { return volume_; }
    const PatchMetric& metric() const { return metric_; }

    int size() const { return axis_.size(); }
    int quad_order() const { return static_cast<int>(rule_.nodes.size()); }
    double area() const { return area_; }

    // Edge convention: 0: s=0 (increasing t), 1: s=1 (increasing t),
    //                  2: t=0 (increasing s), 3: t=1 (increasing s).
    const Vector& edge_weights(int edge) const;
    const Matrix& edge_normals(int edge) const;

    // Sample a physical scalar function on the nodal grid, boundary ring, or quadrature grid.
    Matrix sample(const ScalarField2D& field) const;
    Matrix sample_boundary(const ScalarField2D& field) const;
    Matrix sample_quadrature(const ScalarField2D& field) const;

    // Physical field value and gradient (dx, dy) evaluated at tensor grid s x t in [0, 1]^2.
    PatchSamples evaluate(const Matrix& u, const Vector& s, const Vector& t) const;
    // Fast physical field value and gradient at the patch's Gauss quadrature points.
    PatchSamples evaluate_at_quadrature(const Matrix& u) const;

    // Volume and boundary integrals.
    double integrate(const Matrix& f_quad) const;
    Complex integrate(const ComplexMatrix& f_quad) const;
    double integrate_nodal(const Matrix& u) const;
    double integrate_edge(int edge, const Vector& g_quad) const;
    Complex integrate_edge(int edge, const ComplexVector& g_quad) const;

    // L2 error against exact values at quadrature points or a physical callback.
    double relative_l2(const Matrix& u, const Matrix& exact_at_quad) const;
    double relative_l2(const Matrix& u, const ScalarField2D& exact) const;

    // Weak-form load projections: B^T (f * volume) B and boundary flux B^T (g * edge_w).
    Matrix project_rhs(const Matrix& f_quad) const;
    ComplexMatrix project_rhs(const ComplexMatrix& f_quad) const;
    Matrix project_nodal_rhs(const Matrix& f_nodal) const;
    Vector project_edge_flux(int edge, const Vector& g_quad) const;
    ComplexVector project_edge_flux(int edge, const ComplexVector& g_quad) const;

    // Sum-factorized matrix-free weak operators on nodal (n x n) matrices.
    Matrix apply_mass(const Matrix& u) const;
    Matrix apply_stiffness(const Matrix& u) const;

    // Assemble dense (n^2 x n^2) element Helmholtz matrix K_e - k^2 M_e
    // in row-major nodal ordering loc = i * n + j for (s_i, t_j).
    ComplexMatrix assemble_helmholtz(Complex k = {}) const;

private:
    ModalAxis axis_;
    Map2D map_;
    Quadrature rule_;
    Matrix b_, d_;
    Matrix volume_;
    PatchMetric metric_;
    double area_ = 0.0;
    std::array<Vector, 4> edge_weights_;
    std::array<Matrix, 4> edge_normals_;
};

}  // namespace bspf::sem
