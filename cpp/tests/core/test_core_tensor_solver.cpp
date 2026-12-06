// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "bspf/core/tensor_solver.hpp"
#include "test_harness.hpp"

using namespace bspf::core;

namespace {

const double kPi = std::acos(-1.0);

// Exact discrete sine-transform eigenpair of the 1D 2nd-difference operator on n interior points:
//   (D2 u)_j = u_{j-1} - 2 u_j + u_{j+1},  lambda_k = -4 sin^2(k pi / (2(n+1))) < 0,
//   V_{j,k} = sqrt(2/(n+1)) sin((j+1)(k+1) pi / (n+1)),  V^{-1} = V^T.
Eigen1D exact_dst_eigen1d(int n) {
    Eigen1D e;
    e.eigenvalues.resize(n);
    e.V.resize(n, n);
    const double s = std::sqrt(2.0 / (n + 1));
    for (int k = 0; k < n; ++k) {
        const double th = (k + 1) * kPi / (2.0 * (n + 1));
        e.eigenvalues(k) = -4.0 * std::sin(th) * std::sin(th);
        for (int j = 0; j < n; ++j) e.V(j, k) = s * std::sin((j + 1) * (k + 1) * kPi / (n + 1));
    }
    e.V_inv = e.V.transpose();
    return e;
}

// Apply exact discrete operator (alpha * I - sum_a beta_a * D2_a) directly in physical space.
template <class Scalar>
std::vector<Scalar> apply_discrete_op(const std::vector<Scalar>& u, const Shape& shape,
                                      Scalar alpha, const std::vector<Scalar>& beta, Eigen::Index batch) {
    const int dim = static_cast<int>(shape.size());
    const Eigen::Index vol = element_count(shape);
    std::vector<Eigen::Index> strides(static_cast<size_t>(dim), 1);
    for (int a = dim - 2; a >= 0; --a)
        strides[static_cast<size_t>(a)] = strides[static_cast<size_t>(a + 1)] * shape[static_cast<size_t>(a + 1)];

    std::vector<Scalar> out(static_cast<size_t>(vol * batch), Scalar(0.0));
    for (Eigen::Index idx = 0; idx < vol; ++idx) {
        Eigen::Index rem = idx;
        Eigen::Index coords[4] = {0, 0, 0, 0};
        for (int a = 0; a < dim; ++a) {
            coords[a] = rem / strides[static_cast<size_t>(a)];
            rem %= strides[static_cast<size_t>(a)];
        }
        for (Eigen::Index b = 0; b < batch; ++b) {
            Scalar val = alpha * u[static_cast<size_t>(idx * batch + b)];
            for (int a = 0; a < dim; ++a) {
                const Eigen::Index st = strides[static_cast<size_t>(a)];
                Scalar d2 = Scalar(-2.0) * u[static_cast<size_t>(idx * batch + b)];
                if (coords[a] > 0) d2 += u[static_cast<size_t>((idx - st) * batch + b)];
                if (coords[a] + 1 < shape[static_cast<size_t>(a)])
                    d2 += u[static_cast<size_t>((idx + st) * batch + b)];
                val -= beta[static_cast<size_t>(a)] * d2;
            }
            out[static_cast<size_t>(idx * batch + b)] = val;
        }
    }
    return out;
}

}  // namespace

BSPF_TEST_CASE(real_anisotropic_1d_to_4d_and_batch) {
    const std::vector<Shape> shapes = {{17}, {11, 13}, {7, 8, 9}, {5, 6, 4, 5}};
    for (const Shape& sh : shapes) {
        std::vector<Eigen1D> axes;
        std::vector<double> beta;
        for (size_t a = 0; a < sh.size(); ++a) {
            axes.push_back(exact_dst_eigen1d(static_cast<int>(sh[a])));
            beta.push_back(0.7 + 0.4 * static_cast<double>(a));
        }
        const TensorDiagonalizer diag(std::move(axes));
        const Eigen::Index batch = 3;
        const Eigen::Index total = diag.volume() * batch;
        std::vector<double> u_exact(static_cast<size_t>(total));
        for (Eigen::Index i = 0; i < total; ++i) u_exact[static_cast<size_t>(i)] = std::sin(0.37 * i + 0.2);

        // Verify forward/backward transforms are exact inverses.
        std::vector<double> modal(static_cast<size_t>(total)), back(static_cast<size_t>(total));
        diag.forward_transform(u_exact.data(), modal.data(), batch);
        diag.backward_transform(modal.data(), back.data(), batch);
        double roundtrip_err = 0.0;
        for (size_t i = 0; i < u_exact.size(); ++i) roundtrip_err = std::max(roundtrip_err, std::abs(back[i] - u_exact[i]));
        CHECK_LE(roundtrip_err, 1e-13);

        // Verify exact discrete solve recovers u_exact to machine precision.
        const double alpha = 1.3;
        const std::vector<double> rhs = apply_discrete_op<double>(u_exact, sh, alpha, beta, batch);
        std::vector<double> u_sol(static_cast<size_t>(total));
        diag.solve_into(rhs.data(), u_sol.data(), alpha, beta, batch);
        double solve_err = 0.0;
        for (size_t i = 0; i < u_exact.size(); ++i) solve_err = std::max(solve_err, std::abs(u_sol[i] - u_exact[i]));
        CHECK_LE(solve_err, 1e-12);
    }
}

BSPF_TEST_CASE(complex_helmholtz_1d_to_3d_and_batch) {
    const std::vector<Shape> shapes = {{15}, {10, 12}, {6, 7, 8}};
    for (const Shape& sh : shapes) {
        std::vector<Eigen1D> axes;
        std::vector<Complex> beta;
        for (size_t a = 0; a < sh.size(); ++a) {
            axes.push_back(exact_dst_eigen1d(static_cast<int>(sh[a])));
            beta.emplace_back(1.0 + 0.2 * static_cast<double>(a), 0.05 * static_cast<double>(a));
        }
        const TensorDiagonalizer diag(std::move(axes));
        const Eigen::Index batch = 2;
        const Eigen::Index total = diag.volume() * batch;
        std::vector<Complex> u_exact(static_cast<size_t>(total));
        for (Eigen::Index i = 0; i < total; ++i)
            u_exact[static_cast<size_t>(i)] = Complex(std::cos(0.29 * i), std::sin(0.41 * i + 0.5));

        const Complex alpha(-1.8, 0.35);  // damped indefinite Helmholtz -k^2
        const std::vector<Complex> rhs = apply_discrete_op<Complex>(u_exact, sh, alpha, beta, batch);
        std::vector<Complex> u_sol(static_cast<size_t>(total));
        diag.solve_into(rhs.data(), u_sol.data(), alpha, beta, batch);
        double solve_err = 0.0;
        for (size_t i = 0; i < u_exact.size(); ++i) solve_err = std::max(solve_err, std::abs(u_sol[i] - u_exact[i]));
        CHECK_LE(solve_err, 1e-12);
    }
}

BSPF_TEST_CASE(singular_mode_and_invalid_args_rejected) {
    CHECK_THROWS(TensorDiagonalizer({}), std::invalid_argument);
    Eigen1D zero_mode;
    zero_mode.eigenvalues = Vector::Zero(2);
    zero_mode.V = RowMatrix::Identity(2, 2);
    zero_mode.V_inv = RowMatrix::Identity(2, 2);
    const TensorDiagonalizer diag({zero_mode});
    double rhs[2] = {1.0, 2.0}, out[2] = {0.0, 0.0};
    CHECK_THROWS(diag.solve_into(rhs, out, 0.0, 1.0, 1), std::runtime_error);
    CHECK_THROWS(diag.solve_into(rhs, out, 1.0, std::vector<double>{1.0, 2.0}, 1), std::invalid_argument);
}

BSPF_TEST_MAIN("test_core_tensor_solver")
