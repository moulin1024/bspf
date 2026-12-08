// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/sem/axis.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../core/bessel.hpp"

namespace bspf::sem {

namespace {

const double kPi = std::acos(-1.0);

void check_unit_points(const Vector& points) {
    if (!points.allFinite() || (points.array() < 0.0).any() || (points.array() > 1.0).any())
        throw std::invalid_argument("Evaluation coordinates must lie in [0, 1]");
}

std::pair<Matrix, Matrix> legendre_tables(const Vector& points, int count) {
    const Eigen::ArrayXd x = 2.0 * points.array() - 1.0;
    Matrix b(points.size(), count), d(points.size(), count);
    b.col(0).setOnes();
    d.col(0).setZero();
    if (count > 1) {
        b.col(1) = x;
        d.col(1).setConstant(2.0);
    }
    for (int k = 1; k < count - 1; ++k) {
        b.col(k + 1) = ((2 * k + 1) * x * b.col(k).array() - k * b.col(k - 1).array()) / (k + 1);
        d.col(k + 1) = ((2 * k + 1) * (2.0 * b.col(k).array() + x * d.col(k).array()) - k * d.col(k - 1).array()) / (k + 1);
    }
    return {std::move(b), std::move(d)};
}

Matrix chebyshev_values(const Vector& x, int count) {
    Matrix v(x.size(), count);
    v.col(0).setOnes();
    if (count > 1) v.col(1) = x;
    for (int j = 2; j < count; ++j) v.col(j) = 2.0 * x.cwiseProduct(v.col(j - 1)) - v.col(j - 2);
    return v;
}

std::pair<Matrix, Matrix> chebyshev_tables(const Vector& points, int count) {
    const Vector x = (2.0 * points.array() - 1.0).matrix();
    Matrix values = chebyshev_values(x, count);
    Matrix deriv(points.size(), count);
    deriv.col(0).setZero();
    if (count > 1) deriv.col(1).setConstant(2.0);
    for (int j = 2; j < count; ++j)
        deriv.col(j) = 4.0 * values.col(j - 1) + 2.0 * x.cwiseProduct(deriv.col(j - 1)) - deriv.col(j - 2);
    return {std::move(values), std::move(deriv)};
}

void project_out(Matrix& candidates, const core::RowVector& row) {
    if (!(row.norm() > 0.0)) throw std::runtime_error("Dependent SEM node pair");
    const Vector v = row.normalized().transpose();
    for (int pass = 0; pass < 2; ++pass) {
        const Vector along = candidates * v;
        candidates.noalias() -= along * v.transpose();
    }
}

Vector symmetric_nodes(const Matrix& even, const Matrix& odd) {
    const int n = static_cast<int>(even.cols() + odd.cols());
    const int grid = std::max(2048, 32 * n);
    Vector x(grid / 2);
    for (int i = 0; i < x.size(); ++i) x[i] = -std::cos(kPi * i / grid);
    const Matrix v = chebyshev_values(x, static_cast<int>(even.rows()));
    Matrix a = v * even;
    Matrix b = v * odd;
    int index = 0;
    std::vector<double> left{0.0};
    left.reserve(static_cast<size_t>(n / 2));
    for (int k = 1; k < n / 2; ++k) {
        project_out(a, a.row(index));
        project_out(b, b.row(index));
        Eigen::Index pivot = 0;
        const Vector score = a.rowwise().squaredNorm().cwiseProduct(b.rowwise().squaredNorm());
        if (!(score.maxCoeff(&pivot) > 0.0)) throw std::runtime_error("SEM symmetric node selection lost rank");
        index = static_cast<int>(pivot);
        left.push_back(0.5 * (1.0 + x[index]));
    }
    std::sort(left.begin(), left.end());
    Vector nodes(n);
    for (int j = 0; j < n / 2; ++j) {
        nodes[j] = left[static_cast<size_t>(j)];
        nodes[n - 1 - j] = 1.0 - left[static_cast<size_t>(j)];
    }
    return nodes;
}

}  // namespace

ModalAxis::ModalAxis(int n, ModalAxisOptions options) : options_(options) {
    if (!std::isfinite(options_.period) || !(options_.period > 1.0))
        throw std::invalid_argument("ModalAxis period must be finite and > 1.0");

    if (options_.nodes == NodeStrategy::GLL) {
        if (n < 8 || n % 2 != 0)
            throw std::invalid_argument("GLL ModalAxis requires an even node count n >= 8");
        nodes_ = core::gauss_lobatto_legendre(n);
        const int pairs = (n - 8) / 2;
        const int cutoff = std::max(63, static_cast<int>(std::ceil(1.3 * kPi * pairs / options_.period)) + 40);
        Matrix modal = Matrix::Zero(cutoff + 1, n);
        for (int k = 0; k < 8; ++k) modal(k, k) = std::sqrt(2.0 * k + 1.0);

        if (pairs > 0) {
            std::vector<Vector> bessel_tables(static_cast<size_t>(pairs));
            for (int j = 0; j < pairs; ++j) {
                const double alpha = kPi * (j + 1) / options_.period;
                bessel_tables[static_cast<size_t>(j)] = core::detail::sph_bessel_table(cutoff, alpha);
            }
            for (int parity = 0; parity < 2; ++parity) {
                const int first = 8 + parity;
                Matrix tails((cutoff - first) / 2 + 1, pairs);
                for (int j = 0; j < pairs; ++j) {
                    const Vector& jv = bessel_tables[static_cast<size_t>(j)];
                    for (int row = 0; row < tails.rows(); ++row) {
                        const int k = first + 2 * row;
                        const double sign = ((k / 2) % 2 != 0) ? -1.0 : 1.0;
                        tails(row, j) = sign * std::sqrt(2.0 * k + 1.0) * jv(k);
                    }
                    tails.col(j).normalize();
                }
                Eigen::HouseholderQR<Matrix> qr(tails);
                const Matrix q = qr.householderQ() * Matrix::Identity(tails.rows(), pairs);
                for (int row = 0; row < tails.rows(); ++row) {
                    const int k = first + 2 * row;
                    modal.row(k).segment(8 + parity * pairs, pairs) = std::sqrt(2.0 * k + 1.0) * q.row(row);
                }
            }
        }
        const Matrix values = legendre_tables(nodes_, cutoff + 1).first;
        const Matrix nodal = values * modal;
        coefficients_ = nodal.transpose().partialPivLu().solve(modal.transpose()).transpose();
        const double defect = (values * coefficients_ - Matrix::Identity(n, n)).cwiseAbs().maxCoeff();
        if (!coefficients_.allFinite() || defect > 1e-10)
            throw std::runtime_error("GLL ModalAxis nodal conversion lost accuracy");
    } else {
        if (n < 10 || n % 2 != 0)
            throw std::invalid_argument("Symmetric ModalAxis requires an even node count n >= 10");
        const int modes = (n - 8) / 2;
        const int count = std::max(128, 4 * n);
        const Quadrature orth = core::gauss_legendre(std::max(80, 4 * n));
        const Matrix weighted = orth.weights.cwiseSqrt().asDiagonal() *
                                chebyshev_values((2.0 * orth.nodes.array() - 1.0).matrix(), count);

        std::vector<Vector> bessel_tables(static_cast<size_t>(modes));
        for (int j = 0; j < modes; ++j) {
            const double arg = kPi * (j + 1) / options_.period;
            bessel_tables[static_cast<size_t>(j)] = core::detail::cyl_bessel_j_table(count - 1, arg);
        }

        Matrix blocks[2];
        for (int parity = 0; parity < 2; ++parity) {
            Matrix c = Matrix::Zero(count, n / 2);
            for (int i = 0; i < 4; ++i) c(2 * i + parity, i) = 1.0;
            for (int j = 0; j < modes; ++j) {
                const Vector& jv = bessel_tables[static_cast<size_t>(j)];
                for (int k = 8 + parity; k < count; k += 2) {
                    c(k, 4 + j) = ((k / 2) % 2 != 0 ? -2.0 : 2.0) * jv(k);
                }
                c.col(4 + j).normalize();
            }
            for (int pass = 0; pass < 12; ++pass) {
                Matrix samples = weighted * c;
                Eigen::HouseholderQR<Matrix> qr(samples);
                Matrix upper = qr.matrixQR().topRows(c.cols()).triangularView<Eigen::Upper>();
                c = upper.transpose().triangularView<Eigen::Lower>().solve(c.transpose()).transpose().eval();
                if (pass >= 2) {
                    samples.noalias() = weighted * c;
                    Matrix gram = samples.transpose() * samples;
                    gram.diagonal().array() -= 1.0;
                    if (gram.allFinite() && gram.cwiseAbs().maxCoeff() < 128.0 * std::numeric_limits<double>::epsilon())
                        break;
                }
                if (pass == 11) throw std::runtime_error("Symmetric ModalAxis reorthogonalization failed");
            }
            blocks[parity] = std::move(c);
        }
        nodes_ = symmetric_nodes(blocks[0], blocks[1]);
        Matrix c(count, n);
        c << blocks[0], blocks[1];
        const Matrix v = chebyshev_values((2.0 * nodes_.array() - 1.0).matrix(), count);
        const Matrix values = v * c;
        coefficients_ = values.transpose().partialPivLu().solve(c.transpose()).transpose();
        const double defect = (v * coefficients_ - Matrix::Identity(n, n)).cwiseAbs().maxCoeff();
        if (!coefficients_.allFinite() || !(defect < 1e-10) ||
            coefficients_.bottomRows(8).cwiseAbs().maxCoeff() > 1e-14)
            throw std::runtime_error("Symmetric ModalAxis cardinal basis unresolved");
    }
}

std::pair<Matrix, Matrix> ModalAxis::tables(const Vector& points) const {
    check_unit_points(points);
    const int rows = static_cast<int>(coefficients_.rows());
    auto [b, d] = (options_.nodes == NodeStrategy::GLL) ? legendre_tables(points, rows) : chebyshev_tables(points, rows);
    return {b * coefficients_, d * coefficients_};
}

Matrix ModalAxis::mass_matrix(int quad_order) const {
    const int q = quad_order > 0 ? quad_order : (3 * size()) / 2;
    const Quadrature rule = core::gauss_legendre(q);
    const Matrix b = tables(rule.nodes).first;
    Matrix m = b.transpose() * rule.weights.asDiagonal() * b;
    return 0.5 * (m + m.transpose());
}

Matrix ModalAxis::stiffness_matrix(int quad_order) const {
    const int q = quad_order > 0 ? quad_order : (3 * size()) / 2;
    const Quadrature rule = core::gauss_legendre(q);
    const Matrix d = tables(rule.nodes).second;
    Matrix k = d.transpose() * rule.weights.asDiagonal() * d;
    return 0.5 * (k + k.transpose());
}

core::Eigen1D ModalAxis::eigen_1d(BoundaryCondition left, BoundaryCondition right, int quad_order) const {
    const int n = size();
    const int q = quad_order > 0 ? quad_order : (3 * n) / 2;
    const Quadrature rule = core::gauss_legendre(q);
    const auto [b, d] = tables(rule.nodes);
    const int begin = (left == BoundaryCondition::Dirichlet) ? 1 : 0;
    const int end = n - ((right == BoundaryCondition::Dirichlet) ? 1 : 0);
    const int nf = end - begin;
    if (nf < 1) throw std::invalid_argument("No free DOFs remaining on ModalAxis");

    const Matrix bf = b.middleCols(begin, nf);
    const Matrix df = d.middleCols(begin, nf);
    Matrix mass = bf.transpose() * rule.weights.asDiagonal() * bf;
    Matrix stiff = df.transpose() * rule.weights.asDiagonal() * df;
    mass = 0.5 * (mass + mass.transpose());
    stiff = 0.5 * (stiff + stiff.transpose());

    Eigen::GeneralizedSelfAdjointEigenSolver<Matrix> eig(stiff, mass);
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("ModalAxis generalized eigendecomposition failed");

    core::Eigen1D out;
    // Clamp tiny numerical noise on Neumann zero mode to 0; negate so eigenvalues represent d^2/dx^2 <= 0.
    out.eigenvalues = -eig.eigenvalues().cwiseMax(0.0);
    if (left == BoundaryCondition::Dirichlet || right == BoundaryCondition::Dirichlet) {
        if (!(eig.eigenvalues().minCoeff() > 0.0))
            throw std::runtime_error("Expected strictly positive Dirichlet stiffness spectrum");
    } else {
        const double scale = std::max(1.0, eig.eigenvalues().maxCoeff());
        if (!(std::abs(eig.eigenvalues()(0)) <= 1e-10 * scale))
            throw std::runtime_error("Expected zero constant mode in pure-Neumann stiffness spectrum");
        out.eigenvalues(0) = 0.0;
    }
    out.V = eig.eigenvectors();
    out.V_inv = out.V.transpose();
    return out;
}

}  // namespace bspf::sem
