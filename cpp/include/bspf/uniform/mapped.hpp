// SPDX-License-Identifier: GPL-3.0-or-later
// Structured uniform grids on deformed 2D regions using shared bspf::core geometry.
#pragma once

#include <utility>
#include <vector>

#include "bspf/core/geometry.hpp"
#include "bspf/uniform/grid.hpp"

namespace bspf::uniform {

using core::Distribution;
using core::EdgeDistribution;
using core::SplineCurve;

class MappedGrid2D {
public:
    MappedGrid2D(SplineCurve bottom, SplineCurve right, SplineCurve top, SplineCurve left, Eigen::Index n_xi,
                 Eigen::Index n_eta, const LineOptions& options = {}, EdgeDistribution distribution = {},
                 Matrix correction_x = {}, Matrix correction_y = {});

    const Grid& reference() const { return reference_; }
    const LineOptions& options() const { return options_; }
    void map(double xi, double eta, double X[2], double X_xi[2], double X_eta[2]) const;
    Shape shape() const { return {n_xi_, n_eta_}; }

    const Matrix& x() const { return x_; }
    const Matrix& y() const { return y_; }
    const Matrix& x_xi() const { return x_xi_; }
    const Matrix& x_eta() const { return x_eta_; }
    const Matrix& y_xi() const { return y_xi_; }
    const Matrix& y_eta() const { return y_eta_; }
    const Matrix& jacobian() const { return jacobian_; }

    Field partial(const FieldView& f, int order_x, int order_y) const;
    std::pair<Field, Field> gradient(const FieldView& f) const;
    void gradient_into(const FieldView& f, std::span<double> out_x, std::span<double> out_y) const;
    Field laplacian(const FieldView& f) const;
    void laplacian_into(const FieldView& f, std::span<double> output) const;

    Field chain_rule(int order_x, int order_y, const Field& f_xi, const Field& f_eta, const Field* f_xixi = nullptr,
                     const Field* f_xieta = nullptr, const Field* f_etaeta = nullptr) const;
    std::pair<Field, Field> chain_rule_gradient(const Field& f_xi, const Field& f_eta) const;
    Field chain_rule_laplacian(const Field& f_xi, const Field& f_eta, const Field& f_xixi,
                               const Field& f_xieta, const Field& f_etaeta) const;

private:
    void check_field(const FieldView& f) const;

    Eigen::Index n_xi_ = 0, n_eta_ = 0;
    LineOptions options_;
    SplineCurve bottom_, right_, top_, left_;
    EdgeDistribution distribution_;
    Matrix correction_[2];
    void correction(double xi, double eta, double out[6][2]) const;
    struct Parameters {
        double s, s_xi, s_eta, s_xixi, s_xieta, s_etaeta, e, e_xi, e_eta, e_xixi, e_xieta, e_etaeta;
    };
    Parameters parameters(double xi, double eta) const;
    RowVector P00_, P10_, P01_, P11_;
    Grid reference_;
    Matrix x_, y_, x_xi_, x_eta_, y_xi_, y_eta_, jacobian_;
    Matrix xi_x_, xi_y_, eta_x_, eta_y_;
    Matrix xi_xx_, xi_xy_, xi_yy_, eta_xx_, eta_xy_, eta_yy_;
};

}  // namespace bspf::uniform
