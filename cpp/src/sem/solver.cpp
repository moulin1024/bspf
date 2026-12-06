// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/solver.hpp"

#include <cmath>
#include <stdexcept>

namespace bspf::sem {

namespace {

std::vector<core::Eigen1D> build_box_eigs(const std::vector<BoxAxisSpec>& specs) {
    if (specs.empty() || specs.size() > 3)
        throw std::invalid_argument("sem::BoxHelmholtzSolver supports 1 to 3 dimensions");
    std::vector<core::Eigen1D> eigs;
    eigs.reserve(specs.size());
    for (const auto& s : specs) {
        if (!std::isfinite(s.length) || !(s.length > 0.0))
            throw std::invalid_argument("BoxAxisSpec length must be finite and positive");
        core::Eigen1D e = s.axis.eigen_1d(s.left, s.right, s.quad_order);
        // Scale from [0, 1] to [0, L]: M_L = L M_1, K_L = K_1 / L => lambda_L = lambda_1 / L^2, V_L = V_1 / sqrt(L).
        e.eigenvalues /= (s.length * s.length);
        const double inv_sqrt_l = 1.0 / std::sqrt(s.length);
        e.V *= inv_sqrt_l;
        e.V_inv *= inv_sqrt_l;
        eigs.push_back(std::move(e));
    }
    return eigs;
}

template <class Scalar, class Mat, class RowMat>
Mat solve_2d_impl(const std::vector<BoxAxisSpec>& specs,
                  const std::vector<Quadrature>& rules,
                  const std::vector<Matrix>& b_tables,
                  const std::vector<Matrix>& mass_1d,
                  const std::vector<Matrix>& stiff_1d,
                  const std::vector<int>& free_begin,
                  const std::vector<int>& free_count,
                  const core::TensorDiagonalizer& diag,
                  const Mat& f_quad,
                  Scalar alpha,
                  Scalar beta,
                  const Mat* dirichlet_boundary) {
    if (specs.size() != 2) throw std::invalid_argument("solve_2d requires a 2D BoxHelmholtzSolver");
    const int nx = specs[0].axis.size();
    const int ny = specs[1].axis.size();
    const int qx = static_cast<int>(rules[0].nodes.size());
    const int qy = static_cast<int>(rules[1].nodes.size());
    if (f_quad.rows() != qx || f_quad.cols() != qy)
        throw std::invalid_argument("f_quad dimensions do not match box quadrature");

    const Mat bx = b_tables[0].cast<Scalar>();
    const Mat by = b_tables[1].cast<Scalar>();
    const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> wx = (rules[0].weights * specs[0].length).cast<Scalar>();
    const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> wy = (rules[1].weights * specs[1].length).cast<Scalar>();

    Mat load = bx.transpose() * (wx.asDiagonal() * f_quad * wy.asDiagonal()) * by;

    Mat u = Mat::Zero(nx, ny);
    if (dirichlet_boundary) {
        if (dirichlet_boundary->rows() != nx || dirichlet_boundary->cols() != ny)
            throw std::invalid_argument("dirichlet_boundary must have shape (nx, ny)");
        if (specs[0].left == BoundaryCondition::Dirichlet) u.row(0) = dirichlet_boundary->row(0);
        if (specs[0].right == BoundaryCondition::Dirichlet) u.row(nx - 1) = dirichlet_boundary->row(nx - 1);
        if (specs[1].left == BoundaryCondition::Dirichlet) u.col(0) = dirichlet_boundary->col(0);
        if (specs[1].right == BoundaryCondition::Dirichlet) u.col(ny - 1) = dirichlet_boundary->col(ny - 1);

        const Mat mx = mass_1d[0].cast<Scalar>();
        const Mat my = mass_1d[1].cast<Scalar>();
        const Mat kx = stiff_1d[0].cast<Scalar>();
        const Mat ky = stiff_1d[1].cast<Scalar>();
        if (alpha != Scalar(0.0)) load -= alpha * (mx * u * my);
        load -= beta * (kx * u * my + mx * u * ky);
    }

    const int bx0 = free_begin[0], by0 = free_begin[1];
    const int nfx = free_count[0], nfy = free_count[1];
    RowMat rhs_free = load.block(bx0, by0, nfx, nfy);
    RowMat sol_free(nfx, nfy);
    diag.solve_into(rhs_free.data(), sol_free.data(), alpha, beta, 1);
    u.block(bx0, by0, nfx, nfy) = sol_free;
    return u;
}

}  // namespace

BoxHelmholtzSolver::BoxHelmholtzSolver(std::vector<BoxAxisSpec> specs)
    : specs_(std::move(specs)), diag_(build_box_eigs(specs_)) {
    const size_t dim = specs_.size();
    rules_.reserve(dim);
    b_tables_.reserve(dim);
    mass_1d_.reserve(dim);
    stiff_1d_.reserve(dim);
    free_begin_.reserve(dim);
    free_count_.reserve(dim);
    for (size_t a = 0; a < dim; ++a) {
        const auto& s = specs_[a];
        const int n = s.axis.size();
        const int q = s.quad_order > 0 ? s.quad_order : (3 * n) / 2;
        rules_.push_back(core::gauss_legendre(q));
        const auto [b, d] = s.axis.tables(rules_.back().nodes);
        b_tables_.push_back(b);
        Matrix m = (b.transpose() * rules_.back().weights.asDiagonal() * b) * s.length;
        Matrix k = (d.transpose() * rules_.back().weights.asDiagonal() * d) / s.length;
        mass_1d_.push_back(0.5 * (m + m.transpose()));
        stiff_1d_.push_back(0.5 * (k + k.transpose()));
        const int begin = (s.left == BoundaryCondition::Dirichlet) ? 1 : 0;
        const int end = n - ((s.right == BoundaryCondition::Dirichlet) ? 1 : 0);
        free_begin_.push_back(begin);
        free_count_.push_back(end - begin);
    }
}

const ModalAxis& BoxHelmholtzSolver::axis(int a) const {
    if (a < 0 || a >= dimension()) throw std::out_of_range("BoxHelmholtzSolver axis out of range");
    return specs_[static_cast<size_t>(a)].axis;
}

Matrix BoxHelmholtzSolver::solve_2d(const Matrix& f_quad, double alpha, double beta,
                                    const Matrix* dirichlet_boundary) const {
    return solve_2d_impl<double, Matrix, RowMatrix>(
        specs_, rules_, b_tables_, mass_1d_, stiff_1d_, free_begin_, free_count_,
        diag_, f_quad, alpha, beta, dirichlet_boundary);
}

ComplexMatrix BoxHelmholtzSolver::solve_2d(const ComplexMatrix& f_quad, Complex alpha, Complex beta,
                                           const ComplexMatrix* dirichlet_boundary) const {
    return solve_2d_impl<Complex, ComplexMatrix, ComplexRowMatrix>(
        specs_, rules_, b_tables_, mass_1d_, stiff_1d_, free_begin_, free_count_,
        diag_, f_quad, alpha, beta, dirichlet_boundary);
}

void BoxHelmholtzSolver::solve_weak_into(const double* rhs_free, double* u_free, double alpha,
                                         double beta, Eigen::Index batch) const {
    diag_.solve_into(rhs_free, u_free, alpha, beta, batch);
}

void BoxHelmholtzSolver::solve_weak_into(const Complex* rhs_free, Complex* u_free, Complex alpha,
                                         Complex beta, Eigen::Index batch) const {
    diag_.solve_into(rhs_free, u_free, alpha, beta, batch);
}

}  // namespace bspf::sem
