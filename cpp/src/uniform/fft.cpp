// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <stdexcept>

#include "line_data.hpp"

namespace bspf::uniform::detail {

using core::Matrix;
using core::Vector;

std::mutex& planner_mutex() {
    static std::mutex m;
    return m;
}

FFTPlanPair::~FFTPlanPair() {
    std::lock_guard<std::mutex> lock(planner_mutex());
    if (r2c) fftw_destroy_plan(r2c);
    if (c2r) fftw_destroy_plan(c2r);
}

std::shared_ptr<const FFTPlanPair> FFT::plans(Eigen::Index m, bool interleaved) const {
    {
        std::shared_lock<std::shared_mutex> read_lock(mutex_);
        auto it = plans_.find({m, interleaved});
        if (it != plans_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> write_lock(mutex_);
    auto it = plans_.find({m, interleaved});
    if (it != plans_.end()) return it->second;

    auto pair = std::make_shared<FFTPlanPair>();
    {
        std::lock_guard<std::mutex> lock(planner_mutex());
        const int n = n_, h = n / 2 + 1, howmany = static_cast<int>(m);
        // Contiguous: line stride 1, lines n (h) apart. Interleaved: stride m, lines 1 apart.
        const int stride = interleaved ? howmany : 1;
        const int real_dist = interleaved ? 1 : n, complex_dist = interleaved ? 1 : h;
        double* real = fftw_alloc_real(static_cast<size_t>(n) * m);
        fftw_complex* spectrum = fftw_alloc_complex(static_cast<size_t>(h) * m);
        // Estimate planning: plans are made lazily per batch size on the apply path,
        // and measured planning was not faster here (bench/bench_bspf).
        const unsigned flags = FFTW_ESTIMATE | FFTW_UNALIGNED;
        pair->r2c = fftw_plan_many_dft_r2c(1, &n, howmany, real, nullptr, stride, real_dist, spectrum, nullptr, stride,
                                           complex_dist, flags);
        pair->c2r = fftw_plan_many_dft_c2r(1, &n, howmany, spectrum, nullptr, stride, complex_dist, real, nullptr,
                                           stride, real_dist, flags | FFTW_DESTROY_INPUT);
        fftw_free(real);
        fftw_free(spectrum);
    }
    if (!pair->r2c || !pair->c2r) throw std::runtime_error("FFTW planning failed");
    if (plans_.size() >= max_cached_plans) plans_.clear();
    plans_.emplace(std::make_pair(m, interleaved), pair);
    return pair;
}

void FFT::forward(const double* real, std::complex<double>* spectrum, Eigen::Index m, bool interleaved) const {
    if (m == 0) return;
    auto p = plans(m, interleaved);
    // Out-of-place r2c preserves its input.
    fftw_execute_dft_r2c(p->r2c, const_cast<double*>(real), reinterpret_cast<fftw_complex*>(spectrum));
}

void FFT::backward(std::complex<double>* spectrum, double* real, Eigen::Index m, bool interleaved) const {
    if (m == 0) return;
    auto p = plans(m, interleaved);
    // c2r keeps only the real part of the zero and Nyquist bins, as Re(ifft) of the full spectrum does.
    fftw_execute_dft_c2r(p->c2r, reinterpret_cast<fftw_complex*>(spectrum), real);
}

bool FFT::has_float_backend() {
#ifdef BSPF_HAVE_FFTWF
    return true;
#else
    return false;
#endif
}

#ifdef BSPF_HAVE_FFTWF
FFTPlanPairF::~FFTPlanPairF() {
    std::lock_guard<std::mutex> lock(planner_mutex());
    if (r2c) fftwf_destroy_plan(r2c);
    if (c2r) fftwf_destroy_plan(c2r);
}

std::shared_ptr<const FFTPlanPairF> FFT::plans_f(Eigen::Index m, bool interleaved) const {
    {
        std::shared_lock<std::shared_mutex> read_lock(mutex_f_);
        auto it = plans_f_.find({m, interleaved});
        if (it != plans_f_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> write_lock(mutex_f_);
    auto it = plans_f_.find({m, interleaved});
    if (it != plans_f_.end()) return it->second;

    auto pair = std::make_shared<FFTPlanPairF>();
    {
        std::lock_guard<std::mutex> lock(planner_mutex());
        const int n = n_, h = n / 2 + 1, howmany = static_cast<int>(m);
        const int stride = interleaved ? howmany : 1;
        const int real_dist = interleaved ? 1 : n, complex_dist = interleaved ? 1 : h;
        float* real = fftwf_alloc_real(static_cast<size_t>(n) * m);
        fftwf_complex* spectrum = fftwf_alloc_complex(static_cast<size_t>(h) * m);
        const unsigned flags = FFTW_ESTIMATE | FFTW_UNALIGNED;
        pair->r2c = fftwf_plan_many_dft_r2c(1, &n, howmany, real, nullptr, stride, real_dist, spectrum, nullptr, stride,
                                            complex_dist, flags);
        pair->c2r = fftwf_plan_many_dft_c2r(1, &n, howmany, spectrum, nullptr, stride, complex_dist, real, nullptr,
                                            stride, real_dist, flags | FFTW_DESTROY_INPUT);
        fftwf_free(real);
        fftwf_free(spectrum);
    }
    if (!pair->r2c || !pair->c2r) throw std::runtime_error("FFTWF planning failed");
    if (plans_f_.size() >= max_cached_plans) plans_f_.clear();
    plans_f_.emplace(std::make_pair(m, interleaved), pair);
    return pair;
}

void FFT::forward_float(const float* real, std::complex<float>* spectrum, Eigen::Index m, bool interleaved) const {
    if (m == 0) return;
    auto p = plans_f(m, interleaved);
    fftwf_execute_dft_r2c(p->r2c, const_cast<float*>(real), reinterpret_cast<fftwf_complex*>(spectrum));
}

void FFT::backward_float(std::complex<float>* spectrum, float* real, Eigen::Index m, bool interleaved) const {
    if (m == 0) return;
    auto p = plans_f(m, interleaved);
    fftwf_execute_dft_c2r(p->c2r, reinterpret_cast<fftwf_complex*>(spectrum), real);
}
#else
void FFT::forward_float(const float*, std::complex<float>*, Eigen::Index, bool) const {
    throw std::runtime_error("FFTW3 float backend (fftw3f) was not linked");
}
void FFT::backward_float(std::complex<float>*, float*, Eigen::Index, bool) const {
    throw std::runtime_error("FFTW3 float backend (fftw3f) was not linked");
}
#endif

ComplexMatrix FFT::forward(const Matrix& samples) const {
    ComplexMatrix spectrum(n_ / 2 + 1, samples.cols());
    forward(samples.data(), spectrum.data(), samples.cols(), false);
    return spectrum;
}

Matrix FFT::backward(ComplexMatrix spectrum) const {
    Matrix samples(n_, spectrum.cols());
    backward(spectrum.data(), samples.data(), samples.cols(), false);
    return samples;
}

std::optional<Banded> Banded::from(const Matrix& a, Eigen::Index max_width) {
    Banded band;
    band.rows = a.rows();
    band.start.resize(static_cast<size_t>(a.rows()), 0);
    band.offset.resize(static_cast<size_t>(a.rows() + 1), 0);
    std::vector<Eigen::Index> len(static_cast<size_t>(a.rows()), 0);
    Eigen::Index total = 0;
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        Eigen::Index first = 0, last = -1;
        for (Eigen::Index j = 0; j < a.cols(); ++j)
            if (a(i, j) != 0.0) {
                if (last < 0) first = j;
                last = j;
            }
        const Eigen::Index w = last >= 0 ? (last - first + 1) : 0;
        if (w > max_width) return std::nullopt;
        band.max_width = std::max(band.max_width, w);
        band.start[static_cast<size_t>(i)] = first;
        len[static_cast<size_t>(i)] = w;
        band.offset[static_cast<size_t>(i)] = total;
        total += w;
    }
    band.offset[static_cast<size_t>(a.rows())] = total;
    band.values.resize(static_cast<size_t>(total));
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        const Eigen::Index s = band.start[static_cast<size_t>(i)];
        const Eigen::Index w = len[static_cast<size_t>(i)];
        const Eigen::Index off = band.offset[static_cast<size_t>(i)];
        for (Eigen::Index k = 0; k < w; ++k) band.values[static_cast<size_t>(off + k)] = a(i, s + k);
    }
    return band;
}

void Banded::apply(const double* x, double* y, Eigen::Index b, double alpha, bool accumulate) const {
    if (b == 1) {  // one line: a short dot product per row
        for (Eigen::Index i = 0; i < rows; ++i) {
            const Eigen::Index off = offset[static_cast<size_t>(i)];
            const Eigen::Index len = offset[static_cast<size_t>(i + 1)] - off;
            if (len == 0) {
                if (!accumulate) y[i] = 0.0;
                continue;
            }
            const double* v = values.data() + off;
            const double* xr = x + start[static_cast<size_t>(i)];
            double sum = 0.0;
            for (Eigen::Index k = 0; k < len; ++k) sum += v[k] * xr[k];
            y[i] = accumulate ? y[i] + alpha * sum : alpha * sum;
        }
        return;
    }
    // Gather form: each output row is written once, from register accumulators
    // over chunks of 8 lines (one load per input value and FMA).
    constexpr Eigen::Index chunk = 8;
    for (Eigen::Index i = 0; i < rows; ++i) {
        const Eigen::Index off = offset[static_cast<size_t>(i)];
        const Eigen::Index len = offset[static_cast<size_t>(i + 1)] - off;
        double* yr = y + i * b;
        if (len == 0) {
            if (!accumulate) std::fill_n(yr, b, 0.0);
            continue;
        }
        const double* v = values.data() + off;
        const double* base = x + start[static_cast<size_t>(i)] * b;
        Eigen::Index l = 0;
        for (; l + chunk <= b; l += chunk) {
            double acc[chunk] = {};
            for (Eigen::Index k = 0; k < len; ++k) {
                const double a = v[k];
                const double* xr = base + k * b + l;
                for (Eigen::Index j = 0; j < chunk; ++j) acc[j] += a * xr[j];
            }
            for (Eigen::Index j = 0; j < chunk; ++j) yr[l + j] = accumulate ? yr[l + j] + alpha * acc[j] : alpha * acc[j];
        }
        for (; l < b; ++l) {
            double sum = 0.0;
            for (Eigen::Index k = 0; k < len; ++k) sum += v[k] * base[k * b + l];
            yr[l] = accumulate ? yr[l] + alpha * sum : alpha * sum;
        }
    }
}

}  // namespace bspf::uniform::uniform::detail
