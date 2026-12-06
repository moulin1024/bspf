// SPDX-License-Identifier: GPL-3.0-or-later
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "bspf/sem/mesh.hpp"
#include "test_harness.hpp"

using namespace bspf::core;
using namespace bspf::sem;

namespace {

const double kPi = std::acos(-1.0);

// Build a 2x2 curved conforming mesh on a smooth nonlinear deformation of [0, 1]^2.
std::pair<std::vector<Element>, std::vector<int>> make_curved_2x2(int n) {
    const int nx_g = 2 * n - 1;
    std::vector<Element> elements;
    std::vector<int> fixed;
    for (int ex = 0; ex < 2; ++ex) {
        for (int ey = 0; ey < 2; ++ey) {
            Element elem;
            elem.ids.resize(n * n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    elem.ids[i * n + j] = (ex * (n - 1) + i) * nx_g + (ey * (n - 1) + j);
            elem.map = [=](double s, double t) {
                const double u = 0.5 * (ex + s), v = 0.5 * (ey + t);
                return Geometry2D{
                    {u + 0.06 * std::sin(kPi * v), v + 0.05 * std::sin(kPi * u)},
                    {0.5, 0.5 * 0.05 * kPi * std::cos(kPi * u)},
                    {0.5 * 0.06 * kPi * std::cos(kPi * v), 0.5},
                };
            };
            elements.push_back(std::move(elem));
        }
    }
    for (int gi = 0; gi < nx_g; ++gi)
        for (int gj = 0; gj < nx_g; ++gj)
            if (gi == 0 || gj == 0 || gi == nx_g - 1 || gj == nx_g - 1)
                fixed.push_back(gi * nx_g + gj);
    return {std::move(elements), std::move(fixed)};
}

// 15-line PCG driver using matrix-free ConformingMesh::apply_free and a LOR preconditioner.
template <class Precond>
int pcg_solve(const ConformingMesh& mesh, const Vector& rhs, Vector& x,
              const Precond& apply_precond, double alpha, double beta, double rtol) {
    x = Vector::Zero(rhs.size());
    Vector r = rhs;
    const double rhs_norm = rhs.norm();
    if (rhs_norm == 0.0) return 0;
    Vector z = apply_precond(r);
    Vector p = z;
    double rz = r.dot(z);
    for (int it = 1; it <= 200; ++it) {
        const Vector ap = mesh.apply_free(p, alpha, beta);
        const double pap = p.dot(ap);
        const double step = rz / pap;
        x.noalias() += step * p;
        r.noalias() -= step * ap;
        if (r.norm() <= rtol * rhs_norm) return it;
        z = apply_precond(r);
        const double rz_next = r.dot(z);
        p = z + (rz_next / rz) * p;
        rz = rz_next;
    }
    return 200;
}

Eigen::SparseMatrix<double> csr_to_eigen(const CSRMatrix& csr) {
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(static_cast<size_t>(csr.nnz()));
    for (int i = 0; i < csr.rows; ++i)
        for (int k = csr.row_ptr[static_cast<size_t>(i)]; k < csr.row_ptr[static_cast<size_t>(i + 1)]; ++k)
            trips.emplace_back(i, csr.col_idx[static_cast<size_t>(k)], csr.values[static_cast<size_t>(k)]);
    Eigen::SparseMatrix<double> mat(csr.rows, csr.cols);
    mat.setFromTriplets(trips.begin(), trips.end());
    return mat;
}

}  // namespace

BSPF_TEST_CASE(lor_csr_sparsity_symmetry_and_n_independent_pcg_convergence) {
    // Analytic screened Helmholtz solution on curved 2x2 domain:
    //   u(x, y) = sin(3 x + 2 y + 0.4) + 0.5 x^2 - 0.3 y^2,  (alpha - beta Delta) u = f.
    const double alpha = 1.5, beta = 1.2;
    auto u_fn = [](const Point& p) { return std::sin(3.0 * p.x() + 2.0 * p.y() + 0.4) + 0.5 * p.x() * p.x() - 0.3 * p.y() * p.y(); };
    auto f_fn = [=](const Point& p) {
        const double u = u_fn(p);
        const double lap = -13.0 * std::sin(3.0 * p.x() + 2.0 * p.y() + 0.4) + 0.4;
        return alpha * u - beta * lap;
    };

    // 1) Symmetric parity-optimal BSPF nodes exhibit uniform n-independent LOR spectral equivalence
    //    (kappa(K_LOR^{-1} K_BSPF) stays ~4.6..8.4 across n = 10..26).
    std::vector<int> iters;
    double prev_err = 1.0;
    for (int n : {10, 14, 18, 22, 26}) {
        const auto [elements, fixed] = make_curved_2x2(n);
        const ConformingMesh mesh(n, elements, fixed, 0, {NodeStrategy::Symmetric, 1.5});
        const CSRMatrix csr = mesh.assemble_lor_csr(alpha, beta);
        CHECK(csr.rows == mesh.free_size() && csr.cols == mesh.free_size());
        // LOR Q1-on-GLL/Symmetric has <= 9 nonzeros per row on a structured 2x2 conforming mesh!
        int max_row_nnz = 0;
        for (int i = 0; i < csr.rows; ++i) {
            const int r0 = csr.row_ptr[static_cast<size_t>(i)];
            const int r1 = csr.row_ptr[static_cast<size_t>(i + 1)];
            max_row_nnz = std::max(max_row_nnz, r1 - r0);
            for (int k = r0 + 1; k < r1; ++k) CHECK(csr.col_idx[static_cast<size_t>(k - 1)] < csr.col_idx[static_cast<size_t>(k)]);
        }
        CHECK(max_row_nnz <= 9);

        const Eigen::SparseMatrix<double> lor = csr_to_eigen(csr);
        CHECK_LE((lor - Eigen::SparseMatrix<double>(lor.transpose())).norm(), 1e-13);

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        ldlt.compute(lor);
        CHECK(ldlt.info() == Eigen::Success);

        // Assemble analytic RHS and Dirichlet boundary values.
        const int q = mesh.patch(0).quad_order();
        const Vector& qz = mesh.patch(0).quadrature().nodes;
        const Vector& nodes = mesh.axis().nodes();
        std::vector<Matrix> sources(4, Matrix(q, q));
        Vector exact(mesh.global_size());
        for (int e = 0; e < 4; ++e) {
            for (int i = 0; i < q; ++i)
                for (int j = 0; j < q; ++j)
                    sources[static_cast<size_t>(e)](i, j) = f_fn(elements[static_cast<size_t>(e)].map(qz[i], qz[j]).position);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    exact[elements[static_cast<size_t>(e)].ids[i * n + j]] =
                        u_fn(elements[static_cast<size_t>(e)].map(nodes[i], nodes[j]).position);
        }
        Vector bdy(fixed.size());
        for (size_t i = 0; i < fixed.size(); ++i) bdy[static_cast<Eigen::Index>(i)] = exact[fixed[i]];

        const Vector rhs = mesh.assemble_rhs_free(sources, {}, bdy, alpha, beta);
        Vector u_free;
        const int it = pcg_solve(mesh, rhs, u_free, [&](const Vector& r) -> Vector { return ldlt.solve(r); },
                                 alpha, beta, 1e-12);
        iters.push_back(it);
        const Vector u_full = mesh.lift_solution(u_free, bdy);
        const double err = (u_full - exact).cwiseAbs().maxCoeff();
        CHECK(err < prev_err || err < 1e-11);
        prev_err = err;
        CHECK_LE(static_cast<double>(it), 45.0);
    }
    CHECK_LE(prev_err, 1e-11);
    CHECK_LE(static_cast<double>(iters.back() - iters.front()), 12.0);

    // 2) GLL nodes also work cleanly with LOR-PCG to full analytic accuracy.
    {
        const int n = 16;
        const auto [elements, fixed] = make_curved_2x2(n);
        const ConformingMesh mesh(n, elements, fixed, 0, {NodeStrategy::GLL, 1.5});
        const Eigen::SparseMatrix<double> lor = csr_to_eigen(mesh.assemble_lor_csr(alpha, beta));
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(lor);
        const int q = mesh.patch(0).quad_order();
        const Vector& qz = mesh.patch(0).quadrature().nodes;
        const Vector& nodes = mesh.axis().nodes();
        std::vector<Matrix> sources(4, Matrix(q, q));
        Vector exact(mesh.global_size());
        for (int e = 0; e < 4; ++e) {
            for (int i = 0; i < q; ++i)
                for (int j = 0; j < q; ++j)
                    sources[static_cast<size_t>(e)](i, j) = f_fn(elements[static_cast<size_t>(e)].map(qz[i], qz[j]).position);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    exact[elements[static_cast<size_t>(e)].ids[i * n + j]] =
                        u_fn(elements[static_cast<size_t>(e)].map(nodes[i], nodes[j]).position);
        }
        Vector bdy(fixed.size());
        for (size_t i = 0; i < fixed.size(); ++i) bdy[static_cast<Eigen::Index>(i)] = exact[fixed[i]];
        Vector u_free;
        const int it = pcg_solve(mesh, mesh.assemble_rhs_free(sources, {}, bdy, alpha, beta), u_free,
                                 [&](const Vector& r) -> Vector { return ldlt.solve(r); }, alpha, beta, 1e-12);
        CHECK(it <= 36);
        CHECK_LE((mesh.lift_solution(u_free, bdy) - exact).cwiseAbs().maxCoeff(), 1e-10);
    }
}

BSPF_TEST_CASE(conforming_mesh_neumann_flux_and_validation) {
    // Mixed Dirichlet/Neumann analytic Poisson on unit square:
    //   u(x, y) = cos(pi x) * sin(pi y) -> u=0 at y=0,1 (Dirichlet), du/dn=0 at x=0,1 (Neumann),
    //   -Delta u = 2 pi^2 u.
    const int n = 16;
    Element elem;
    elem.ids = Eigen::VectorXi::LinSpaced(n * n, 0, n * n - 1);
    elem.map = [](double s, double t) { return Geometry2D{{s, t}, {1.0, 0.0}, {0.0, 1.0}}; };
    std::vector<int> fixed;
    for (int i = 0; i < n; ++i) {
        fixed.push_back(elem.ids[i * n + 0]);
        fixed.push_back(elem.ids[i * n + (n - 1)]);
    }
    const ConformingMesh mesh(n, {elem}, fixed);
    CHECK(mesh.edge_normals(0, 0).rows() > 0);   // s=0 Neumann
    CHECK(mesh.edge_normals(0, 1).rows() > 0);   // s=1 Neumann
    CHECK(mesh.edge_normals(0, 2).rows() == 0);  // t=0 Dirichlet
    CHECK(mesh.edge_normals(0, 3).rows() == 0);  // t=1 Dirichlet

    const int q = mesh.patch(0).quad_order();
    const Vector& qz = mesh.patch(0).quadrature().nodes;
    Matrix src(q, q);
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j)
            src(i, j) = 2.0 * kPi * kPi * std::cos(kPi * qz[i]) * std::sin(kPi * qz[j]);

    const Vector rhs = mesh.assemble_rhs_free({src});
    const Eigen::SparseMatrix<double> lor = csr_to_eigen(mesh.assemble_lor_csr(0.0, 1.0));
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(lor);
    Vector u_free;
    const int it = pcg_solve(mesh, rhs, u_free, [&](const Vector& r) -> Vector { return ldlt.solve(r); },
                             0.0, 1.0, 1e-13);
    CHECK(it <= 25);

    const Vector u = mesh.lift_solution(u_free);
    const Vector& nodes = mesh.axis().nodes();
    double err = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            err = std::max(err, std::abs(u[i * n + j] - std::cos(kPi * nodes[i]) * std::sin(kPi * nodes[j])));
    CHECK_LE(err, 1e-11);

    // Invalid inputs rejected.
    CHECK_THROWS(ConformingMesh(n, {}, {}), std::invalid_argument);
    CHECK_THROWS(mesh.apply_free(Vector::Zero(3)), std::invalid_argument);
}

BSPF_TEST_MAIN("test_sem_mesh")
