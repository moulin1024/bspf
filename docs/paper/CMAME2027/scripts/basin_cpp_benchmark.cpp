// Standalone paper benchmark for Section 4.1 (Curved Acoustic Basin):
//   - BSPF: calls the production library bspf::sem::MultiElementSolver directly.
//   - SEM & TB-1pair: equally optimized ad-hoc C++ static-condensation implementations
//     kept strictly outside the main bspf repository.
//
// Build (against release/bspf/cpp Release build):
//   c++ -std=c++20 -O3 -mcpu=native -I<bspf>/cpp/include -I/opt/homebrew/include/eigen3 \
//       basin_cpp_benchmark.cpp <build>/cpp/libbspf_sem.a <build>/cpp/libbspf_core.a \
//       -framework Accelerate -lpthread -o /tmp/basin_cpp_benchmark
//
// Run (strict single core):
//   VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BSPF_THREADS=1 /tmp/basin_cpp_benchmark
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bspf/core/quadrature.hpp"
#include "bspf/sem/multi_element.hpp"

using namespace bspf::core;
using namespace bspf::sem;

namespace {

const double kPi = std::acos(-1.0);
using Clock = std::chrono::steady_clock;
using SparseComplex = Eigen::SparseMatrix<Complex>;

// ---------------- Ad-hoc 1D GLL modal-polynomial / TB-1pair axis (outside main repo) ----------------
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

// Overflow-guarded downward Miller recurrence for spherical Bessel j_0..j_{nmax}(x).
Vector sph_bessel_table(int nmax, double x) {
    Vector out = Vector::Zero(nmax + 1);
    if (x == 0.0) {
        out(0) = 1.0;
        return out;
    }
    const int top = std::max(nmax + 40, static_cast<int>(std::ceil(std::abs(x))) + 60);
    std::vector<double> tmp(static_cast<size_t>(top + 2), 0.0);
    tmp[static_cast<size_t>(top)] = 1e-30;
    for (int k = top; k >= 1; --k) {
        double prev = ((2 * k + 1) / x) * tmp[static_cast<size_t>(k)] - tmp[static_cast<size_t>(k + 1)];
        if (std::abs(prev) > 1e150) {
            for (int j = k; j <= top + 1; ++j) tmp[static_cast<size_t>(j)] *= 1e-150;
            prev *= 1e-150;
        }
        tmp[static_cast<size_t>(k - 1)] = prev;
    }
    const double scale = (std::sin(x) / x) / tmp[0];
    for (int k = 0; k <= nmax; ++k) out(k) = tmp[static_cast<size_t>(k)] * scale;
    return out;
}

class AdHocAxis {
public:
    // harmonic_pairs = 0 -> pure SEM (P_{n-1}); harmonic_pairs = 1 -> TB-1pair (P_{n-3} + 1 pair, T=1.5).
    AdHocAxis(int n, int harmonic_pairs, double period = 1.5) : nodes_(gauss_lobatto_legendre(n)) {
        const int poly_count = n - 2 * harmonic_pairs;
        const int cutoff = std::max(std::max(63, poly_count + 8),
                                    static_cast<int>(std::ceil(1.3 * kPi * harmonic_pairs / period)) + poly_count + 32);
        Matrix modal = Matrix::Zero(cutoff + 1, n);
        for (int k = 0; k < poly_count; ++k) modal(k, k) = std::sqrt(2.0 * k + 1.0);

        if (harmonic_pairs > 0) {
            std::vector<Vector> bessels(static_cast<size_t>(harmonic_pairs));
            for (int j = 0; j < harmonic_pairs; ++j)
                bessels[static_cast<size_t>(j)] = sph_bessel_table(cutoff, kPi * (j + 1) / period);
            for (int parity = 0; parity < 2; ++parity) {
                const int first = poly_count + parity;
                Matrix tails((cutoff - first) / 2 + 1, harmonic_pairs);
                for (int j = 0; j < harmonic_pairs; ++j) {
                    const Vector& jv = bessels[static_cast<size_t>(j)];
                    for (int row = 0; row < tails.rows(); ++row) {
                        const int k = first + 2 * row;
                        const double sign = ((k / 2) % 2 != 0) ? -1.0 : 1.0;
                        tails(row, j) = sign * std::sqrt(2.0 * k + 1.0) * jv(k);
                    }
                    tails.col(j).normalize();
                }
                Eigen::HouseholderQR<Matrix> qr(tails);
                const Matrix q = qr.householderQ() * Matrix::Identity(tails.rows(), harmonic_pairs);
                for (int row = 0; row < tails.rows(); ++row) {
                    const int k = first + 2 * row;
                    modal.row(k).segment(poly_count + parity * harmonic_pairs, harmonic_pairs) =
                        std::sqrt(2.0 * k + 1.0) * q.row(row);
                }
            }
        }
        const Matrix values = legendre_tables(nodes_, cutoff + 1).first;
        const Matrix nodal = values * modal;
        coeffs_ = nodal.transpose().partialPivLu().solve(modal.transpose()).transpose();
    }

    int size() const { return static_cast<int>(nodes_.size()); }

    std::pair<Matrix, Matrix> tables(const Vector& pts) const {
        const auto [p, dp] = legendre_tables(pts, static_cast<int>(coeffs_.rows()));
        return {p * coeffs_, dp * coeffs_};
    }

private:
    Vector nodes_;
    Matrix coeffs_;
};

// ---------------- Equally optimized ad-hoc C++ static-condensation solver for SEM & TB-1pair ----------------
class AdHocCondensedSolver {
public:
    AdHocCondensedSolver(int n, int harmonic_pairs, const std::vector<Element>& elements,
                         const std::vector<int>& fixed_nodes, Complex k, int asm_q, int load_q)
        : axis_(n, harmonic_pairs, 1.5), load_rule_(gauss_legendre(load_q)), n_(n) {
        const int local_size = n * n;
        int max_id = -1;
        for (const auto& elem : elements) max_id = std::max(max_id, elem.ids.maxCoeff());
        global_size_ = max_id + 1;

        std::vector<int> count(static_cast<size_t>(global_size_), 0);
        for (const auto& elem : elements)
            for (int j = 0; j < local_size; ++j) ++count[static_cast<size_t>(elem.ids[j])];

        std::vector<bool> is_fixed(static_cast<size_t>(global_size_), false);
        for (int id : fixed_nodes) is_fixed[static_cast<size_t>(id)] = true;

        std::vector<int> trace_id(static_cast<size_t>(global_size_), -1);
        trace_size_ = 0;
        patches_.resize(elements.size());
        for (size_t e = 0; e < elements.size(); ++e) {
            auto& p = patches_[e];
            p.ids = elements[e].ids;
            for (int loc = 0; loc < local_size; ++loc) {
                const int gid = p.ids[loc];
                if (is_fixed[static_cast<size_t>(gid)]) {
                    p.fixed.push_back(loc);
                } else {
                    const int i = loc / n, j = loc % n;
                    const bool on_bdy = (i == 0 || j == 0 || i == n - 1 || j == n - 1);
                    if (on_bdy && count[static_cast<size_t>(gid)] > 1) {
                        if (trace_id[static_cast<size_t>(gid)] < 0) trace_id[static_cast<size_t>(gid)] = trace_size_++;
                        p.trace_local.push_back(loc);
                        p.trace.push_back(trace_id[static_cast<size_t>(gid)]);
                    } else {
                        p.interior.push_back(loc);
                    }
                }
            }
        }
        trace_nodes_.resize(static_cast<size_t>(trace_size_));
        for (int g = 0; g < global_size_; ++g)
            if (trace_id[static_cast<size_t>(g)] >= 0) trace_nodes_[static_cast<size_t>(trace_id[static_cast<size_t>(g)])] = g;

        const Quadrature asm_rule = gauss_legendre(asm_q);
        const auto [Ba, Da] = axis_.tables(asm_rule.nodes);
        const auto [Bl, Dl] = axis_.tables(load_rule_.nodes);
        (void)Dl;
        lb_ = Bl.cast<Complex>();
        lbt_ = lb_.transpose();

        // Precompute element load volume weights and assemble Helmholtz matrices + static condensation.
        std::vector<Eigen::Triplet<Complex>> triplets;
        const Complex k2 = k * k;
        for (size_t e = 0; e < elements.size(); ++e) {
            auto& p = patches_[e];
            // Load volume weights
            p.load_vol.resize(load_q, load_q);
            for (int a = 0; a < load_q; ++a)
                for (int c = 0; c < load_q; ++c) {
                    const Geometry2D g = elements[e].map(load_rule_.nodes[a], load_rule_.nodes[c]);
                    const double det = g.ds.x() * g.dt.y() - g.ds.y() * g.dt.x();
                    p.load_vol(a, c) = Complex(load_rule_.weights[a] * load_rule_.weights[c] * det, 0.0);
                }

            // Assemble dense local Helmholtz matrix H = K - k^2 M via identical sum-factorized action / Kronecker
            Matrix ss(asm_q, asm_q), st(asm_q, asm_q), tt(asm_q, asm_q), vol(asm_q, asm_q);
            for (int a = 0; a < asm_q; ++a)
                for (int c = 0; c < asm_q; ++c) {
                    const Geometry2D g = elements[e].map(asm_rule.nodes[a], asm_rule.nodes[c]);
                    const double det = g.ds.x() * g.dt.y() - g.ds.y() * g.dt.x();
                    const double w = asm_rule.weights[a] * asm_rule.weights[c];
                    vol(a, c) = w * det;
                    ss(a, c) = w * g.dt.squaredNorm() / det;
                    st(a, c) = -w * g.ds.dot(g.dt) / det;
                    tt(a, c) = w * g.ds.squaredNorm() / det;
                }
            ComplexMatrix H(local_size, local_size);
            for (int col = 0; col < local_size; ++col) {
                const int ci = col / n, cj = col % n;
                const Matrix us = Da.col(ci) * Ba.col(cj).transpose();
                const Matrix ut = Ba.col(ci) * Da.col(cj).transpose();
                const Matrix uv = Ba.col(ci) * Ba.col(cj).transpose();
                const Matrix fs = ss.cwiseProduct(us) + st.cwiseProduct(ut);
                const Matrix ft = st.cwiseProduct(us) + tt.cwiseProduct(ut);
                const Matrix out_k = (Da.transpose() * fs) * Ba + (Ba.transpose() * ft) * Da;
                const Matrix out_m = (Ba.transpose() * vol.cwiseProduct(uv)) * Ba;
                for (int row = 0; row < local_size; ++row)
                    H(row, col) = Complex(out_k(row / n, row % n), 0.0) - k2 * Complex(out_m(row / n, row % n), 0.0);
            }

            const auto& ii = p.interior;
            const auto& ee = p.trace_local;
            ComplexMatrix schur = H(ee, ee);
            if (!ii.empty()) {
                p.factor.compute(ComplexMatrix(H(ii, ii)));
                p.extension = p.factor.solve(ComplexMatrix(H(ii, ee)));
                p.extension_t = p.extension.transpose();
                schur.noalias() -= H(ee, ii) * p.extension;
            }
            for (size_t a = 0; a < ee.size(); ++a)
                for (size_t c = 0; c < ee.size(); ++c)
                    triplets.emplace_back(p.trace[a], p.trace[c],
                                          schur(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(c)));
        }
        SparseComplex S(trace_size_, trace_size_);
        S.setFromTriplets(triplets.begin(), triplets.end());
        trace_factor_.compute(S);
    }

    const AdHocAxis& axis() const { return axis_; }
    const Quadrature& load_quadrature() const { return load_rule_; }

    // Same online path as MultiElementSolver::solve: load projection -> interior LU -> trace SparseLU -> back-sub.
    ComplexVector solve(const std::vector<ElementLoad>& loads) const {
        ComplexVector pressure = ComplexVector::Zero(global_size_);
        std::vector<ComplexVector> interiors(patches_.size());
        ComplexVector reduced = ComplexVector::Zero(trace_size_);

        for (size_t e = 0; e < patches_.size(); ++e) {
            const auto& p = patches_[e];
            const ComplexMatrix rhs = loads[e].source.cwiseProduct(p.load_vol);
            const ComplexRowMatrix local = lbt_ * rhs * lb_;
            const Eigen::Map<const ComplexVector> assembled(local.data(), Eigen::Index(n_) * n_);

            ComplexVector r = assembled(p.trace_local);
            if (!p.interior.empty()) {
                const ComplexVector f = assembled(p.interior);
                interiors[e] = p.factor.solve(f);
                r.noalias() -= p.extension_t * f;
            }
            for (size_t j = 0; j < p.trace.size(); ++j) reduced[p.trace[j]] += r[static_cast<Eigen::Index>(j)];
        }

        const ComplexVector trace = trace_factor_.solve(reduced);
        for (int j = 0; j < trace_size_; ++j) pressure[trace_nodes_[static_cast<size_t>(j)]] = trace[j];

        for (size_t e = 0; e < patches_.size(); ++e) {
            const auto& p = patches_[e];
            if (!p.interior.empty()) {
                const ComplexVector u_int = interiors[e] - p.extension * trace(p.trace);
                for (size_t j = 0; j < p.interior.size(); ++j)
                    pressure[p.ids[p.interior[j]]] = u_int[static_cast<Eigen::Index>(j)];
            }
        }
        return pressure;
    }

private:
    struct PatchData {
        Eigen::VectorXi ids;
        std::vector<int> fixed, interior, trace_local, trace;
        ComplexMatrix load_vol, extension, extension_t;
        Eigen::PartialPivLU<ComplexMatrix> factor;
    };

    AdHocAxis axis_;
    Quadrature load_rule_;
    int n_, global_size_ = 0, trace_size_ = 0;
    ComplexMatrix lb_, lbt_;
    std::vector<int> trace_nodes_;
    std::vector<PatchData> patches_;
    Eigen::SparseLU<SparseComplex> trace_factor_;
};

// Unified polymorphic harness so BSPF (main repo) and SEM/TB-1pair (ad-hoc) are visited in identical random order.
struct MethodEntry {
    std::string method;
    int n;
    int free_dof;
    std::unique_ptr<MultiElementSolver> bspf_solver;
    std::unique_ptr<AdHocCondensedSolver> adhoc_solver;
    std::vector<std::vector<ElementLoad>> all_loads;

    ComplexVector solve(size_t si) const {
        if (bspf_solver) return bspf_solver->solve(all_loads[si]).pressure;
        return adhoc_solver->solve(all_loads[si]);
    }
    std::pair<Matrix, Matrix> tables(const Vector& pts) const {
        if (bspf_solver) return bspf_solver->axis().tables(pts);
        return adhoc_solver->axis().tables(pts);
    }
};

struct BasinSource {
    double xf, zf, angle_deg;
};

}  // namespace

int main() {
    constexpr double L = 4000.0, C = 1500.0, FREQ = 3.0;
    const double K0 = 2.0 * kPi * FREQ / C;
    const Complex K = Complex(1.0, 0.005) * K0;
    const double SIGMA = 3.0 * C / (4.0 * FREQ);
    auto depth = [](double x) { return 600.0 + 300.0 * std::pow(std::sin(kPi * x / L), 2); };
    auto depth_dx = [](double x) { return 300.0 * kPi / L * std::sin(2.0 * kPi * x / L); };

    std::vector<BasinSource> sources;
    std::vector<size_t> central_idx;
    for (double xf : {0.11, 0.38, 0.69, 0.92}) {
        for (double zf : {0.28, 0.56}) {
            for (double ang : {0.0, 30.0, 60.0, 90.0}) {
                if (xf == 0.38 || xf == 0.69) central_idx.push_back(sources.size());
                sources.push_back({xf, zf, ang});
            }
        }
    }

    constexpr int qe = 28;
    constexpr int n_blocks = 8;
    constexpr size_t per_src = n_blocks * qe * qe;
    std::vector<Complex> ref(sources.size() * per_src);
    {
        std::ifstream fin("/tmp/basin_ref.bin", std::ios::binary);
        if (!fin) throw std::runtime_error("Cannot open /tmp/basin_ref.bin");
        fin.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(Complex)));
        if (!fin) throw std::runtime_error("Short read on /tmp/basin_ref.bin");
    }

    const Quadrature q_err = gauss_legendre(qe);
    std::vector<double> eval_w(per_src);
    std::vector<int> block_elem(n_blocks);
    std::vector<Vector> block_s(n_blocks), block_t(n_blocks);
    for (int bi = 0; bi < 4; ++bi) {
        for (int bj = 0; bj < 2; ++bj) {
            const int b = bi * 2 + bj;
            const double xa = bi * (L / 4.0), xb = (bi + 1) * (L / 4.0);
            const double ea = bj * 0.5, eb = (bj + 1) * 0.5;
            block_elem[static_cast<size_t>(b)] = (bi < 2) ? 0 : 1;
            block_s[static_cast<size_t>(b)].resize(qe);
            block_t[static_cast<size_t>(b)].resize(qe);
            for (int a = 0; a < qe; ++a) {
                const double x = xa + (xb - xa) * q_err.nodes[a];
                block_s[static_cast<size_t>(b)][a] = (x / (L / 2.0)) - block_elem[static_cast<size_t>(b)];
                block_t[static_cast<size_t>(b)][a] = ea + (eb - ea) * q_err.nodes[a];
            }
            for (int a = 0; a < qe; ++a) {
                const double x = xa + (xb - xa) * q_err.nodes[a];
                const double det = (xb - xa) * (eb - ea) * depth(x);
                for (int c = 0; c < qe; ++c)
                    eval_w[static_cast<size_t>((b * qe + a) * qe + c)] = q_err.weights[a] * q_err.weights[c] * det;
            }
        }
    }

    auto forcing = [&](double x, double z, const BasinSource& src) -> Complex {
        const double x0 = src.xf * L;
        const double z0 = src.zf * depth(x0);
        const double dx = x - x0, dz = z - z0;
        const double th = src.angle_deg * kPi / 180.0;
        return std::exp(-(dx * dx + dz * dz) / (2.0 * SIGMA * SIGMA)) *
               std::exp(Complex(0.0, K0 * (dx * std::cos(th) + dz * std::sin(th))));
    };

    const std::vector<std::string> methods = {"SEM", "TB-1pair", "BSPF"};
    const std::vector<int> orders = {20, 22, 24, 26, 28, 30, 32};

    std::vector<MethodEntry> entries;
    std::ofstream ferr("/tmp/adhoc_basin_refinement.csv");
    ferr << std::setprecision(16);
    ferr << "method,n,free_dof,x_fraction,z_fraction,angle_deg,error\n";

    for (const auto& mname : methods) {
        for (int n : orders) {
            std::vector<Element> elements(2);
            std::vector<int> fixed;
            for (int e = 0; e < 2; ++e) {
                elements[static_cast<size_t>(e)].ids.resize(n * n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        elements[static_cast<size_t>(e)].ids[i * n + j] = (e * (n - 1) + i) * n + j;
                elements[static_cast<size_t>(e)].map = [=](double s, double t) {
                    const double x = (e + s) * (L / 2.0);
                    const double h = depth(x);
                    return Geometry2D{{x, t * h}, {L / 2.0, t * depth_dx(x) * (L / 2.0)}, {0.0, h}};
                };
            }
            for (int i = 0; i < 2 * n - 1; ++i) fixed.push_back(i * n);

            MethodEntry entry;
            entry.method = mname;
            entry.n = n;
            entry.free_dof = (2 * n - 1) * (n - 1);
            if (mname == "BSPF") {
                entry.bspf_solver = std::make_unique<MultiElementSolver>(n, elements, fixed, K, 72, 48);
            } else {
                const int pairs = (mname == "SEM") ? 0 : 1;
                entry.adhoc_solver = std::make_unique<AdHocCondensedSolver>(n, pairs, elements, fixed, K, 72, 48);
            }

            const Quadrature& qload = entry.bspf_solver ? entry.bspf_solver->load_quadrature()
                                                        : entry.adhoc_solver->load_quadrature();
            const int qs = static_cast<int>(qload.nodes.size());
            entry.all_loads.assign(sources.size(), std::vector<ElementLoad>(2));
            for (size_t si = 0; si < sources.size(); ++si) {
                for (int e = 0; e < 2; ++e) {
                    auto& src_mat = entry.all_loads[si][static_cast<size_t>(e)].source;
                    src_mat.resize(qs, qs);
                    for (int a = 0; a < qs; ++a)
                        for (int c = 0; c < qs; ++c) {
                            const Point pt = elements[static_cast<size_t>(e)].map(qload.nodes[a], qload.nodes[c]).position;
                            src_mat(a, c) = forcing(pt.x(), pt.y(), sources[si]);
                        }
                }
            }

            std::vector<ComplexMatrix> Bs(n_blocks), Bt(n_blocks);
            for (int b = 0; b < n_blocks; ++b) {
                Bs[static_cast<size_t>(b)] = entry.tables(block_s[static_cast<size_t>(b)]).first.cast<Complex>();
                Bt[static_cast<size_t>(b)] = entry.tables(block_t[static_cast<size_t>(b)]).first.cast<Complex>();
            }

            for (size_t si = 0; si < sources.size(); ++si) {
                const ComplexVector p = entry.solve(si);
                ComplexMatrix c_elem[2];
                for (int e = 0; e < 2; ++e) {
                    c_elem[e].resize(n, n);
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j)
                            c_elem[e](i, j) = p[elements[static_cast<size_t>(e)].ids[i * n + j]];
                }
                double num = 0.0, den = 0.0;
                for (int b = 0; b < n_blocks; ++b) {
                    const int e = block_elem[static_cast<size_t>(b)];
                    const ComplexMatrix val = Bs[static_cast<size_t>(b)] * c_elem[e] * Bt[static_cast<size_t>(b)].transpose();
                    for (int a = 0; a < qe; ++a) {
                        for (int c = 0; c < qe; ++c) {
                            const size_t k = static_cast<size_t>((b * qe + a) * qe + c);
                            const Complex rv = ref[si * per_src + k];
                            const double w = eval_w[k];
                            num += w * std::norm(val(a, c) - rv);
                            den += w * std::norm(rv);
                        }
                    }
                }
                ferr << entry.method << "," << entry.n << "," << entry.free_dof << ","
                     << sources[si].xf << "," << sources[si].zf << ","
                     << static_cast<int>(sources[si].angle_deg) << "," << std::sqrt(num / den) << "\n";
            }

            entries.push_back(std::move(entry));
        }
    }
    ferr.close();

    // 3 randomized timing series over the 21 configurations (exact supplement-basin.tex protocol).
    std::ofstream ftime("/tmp/adhoc_basin_refinement_timing.csv");
    ftime << std::setprecision(16);
    ftime << "method,n,free_dof,series,median_ms\n";

    std::vector<size_t> perm(entries.size());
    std::iota(perm.begin(), perm.end(), 0);
    for (int series = 0; series < 3; ++series) {
        std::mt19937 rng(20261206u + static_cast<unsigned>(series) * 997u);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (size_t idx : perm) {
            const auto& entry = entries[idx];
            for (size_t si : central_idx) (void)entry.solve(si);
            std::vector<double> batch_ms;
            batch_ms.reserve(12);
            for (int rep = 0; rep < 12; ++rep) {
                const auto t0 = Clock::now();
                for (size_t si : central_idx) (void)entry.solve(si);
                batch_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() /
                                   central_idx.size());
            }
            std::sort(batch_ms.begin(), batch_ms.end());
            const double med_ms = 0.5 * (batch_ms[5] + batch_ms[6]);
            ftime << entry.method << "," << entry.n << "," << entry.free_dof << "," << series << "," << med_ms << "\n";
        }
    }
    ftime.close();
    std::cout << "Done: wrote /tmp/adhoc_basin_refinement.csv and /tmp/adhoc_basin_refinement_timing.csv\n";
    return 0;
}
