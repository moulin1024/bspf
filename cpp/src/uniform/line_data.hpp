// SPDX-License-Identifier: GPL-3.0-or-later
// Private state shared by a Line and the Ops compiled from it.
#pragma once

#include <fftw3.h>

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <vector>
#include <utility>

#include "bspf/uniform/endpoints.hpp"
#include "bspf/core/types.hpp"

namespace bspf::uniform::detail {

using core::Matrix;
using core::Vector;

// FFTW's planner is not thread-safe; every plan is created under this mutex.
std::mutex& planner_mutex();

// Batched real FFTs of length n over m lines, either contiguous (column-major
// (n, m) data and (h, m) spectra) or interleaved (row-major: line l at offset l,
// stride m). FFTW's planner is not thread-safe, execution with new arrays is:
// plans are created once per (m, layout) under a process-wide mutex and reused.
struct FFTPlanPair {
    fftw_plan r2c = nullptr;
    fftw_plan c2r = nullptr;
    ~FFTPlanPair();
};

#ifdef BSPF_HAVE_FFTWF
struct FFTPlanPairF {
    fftwf_plan r2c = nullptr;
    fftwf_plan c2r = nullptr;
    ~FFTPlanPairF();
};
#endif

class FFT {
public:
    explicit FFT(int n) : n_(n) {}
    ~FFT() = default;
    FFT(const FFT&) = delete;
    FFT& operator=(const FFT&) = delete;

    // Unnormalized r2c of m lines of `real` into `spectrum` (h = n/2+1 per line).
    void forward(const double* real, std::complex<double>* spectrum, Eigen::Index m, bool interleaved) const;
    // c2r without the 1/n factor; overwrites `spectrum`.
    void backward(std::complex<double>* spectrum, double* real, Eigen::Index m, bool interleaved) const;
    // Single-precision r2c/c2r for mixed-precision remainder FFT (requires BSPF_HAVE_FFTWF).
    static bool has_float_backend();
    void forward_float(const float* real, std::complex<float>* spectrum, Eigen::Index m, bool interleaved) const;
    void backward_float(std::complex<float>* spectrum, float* real, Eigen::Index m, bool interleaved) const;
    // Galerkin transforms use contiguous columns. c2r consumes its spectrum.
    ComplexMatrix forward(const Matrix& samples) const;
    Matrix backward(ComplexMatrix spectrum) const;

private:
    std::shared_ptr<const FFTPlanPair> plans(Eigen::Index m, bool interleaved) const;
    static constexpr size_t max_cached_plans = 64;
    int n_;
    mutable std::shared_mutex mutex_;
    mutable std::map<std::pair<Eigen::Index, bool>, std::shared_ptr<const FFTPlanPair>> plans_;
#ifdef BSPF_HAVE_FFTWF
    std::shared_ptr<const FFTPlanPairF> plans_f(Eigen::Index m, bool interleaved) const;
    mutable std::shared_mutex mutex_f_;
    mutable std::map<std::pair<Eigen::Index, bool>, std::shared_ptr<const FFTPlanPairF>> plans_f_;
#endif
};

// A matrix whose nonzeros in each row lie in a contiguous column window
// [start[i], start[i] + len[i]) with variable row width len[i] = offset[i+1] - offset[i].
// Products act on row-major blocks of b lines (leading dimension b), so every
// inner loop is a contiguous axpy over lines without multiplying padded zeros.
struct Banded {
    Eigen::Index rows = 0, max_width = 0;
    std::vector<Eigen::Index> start;   // first nonzero column of each row's window
    std::vector<Eigen::Index> offset;  // start offset in `values` for each row (size rows + 1)
    std::vector<double> values;        // packed nonzero spans, row-major

    // The banded form of `a`, or nullopt if some row spans more than max_width columns.
    static std::optional<Banded> from(const Matrix& a, Eigen::Index max_width);
    // y (rows, b) = alpha A x (accumulate: y += alpha A x), x (cols, b).
    void apply(const double* x, double* y, Eigen::Index b, double alpha, bool accumulate) const;
};

struct LineData {
    Vector x, knots, weights, omega;
    int degree = 0, q = 0, p = 0;
    double lam = 0.0, dx = 0.0;
    bool periodic = false;
    bool mixed_precision_fft = false;
    double kkt_rcond = 1.0;
    Matrix basis, constraint, gram, kkt, fit_samples, fit_jets, jet_map;
    // Fit as applied: c = fit_inverse (2 W B^T f) + fit_jets g, with the
    // projection 2 B^T W (n_basis, N) banded (each spline's support).
    Banded basis_banded, projection;
    Matrix fit_inverse;  // top-left (n_basis, n_basis) block of KKT^{-1}
    BoundaryBlocks blocks;
    std::unique_ptr<FFT> fft;

    Eigen::Index size() const { return x.size(); }
    Eigen::Index n_basis() const { return basis.cols(); }
};

}  // namespace bspf::uniform::uniform::detail
