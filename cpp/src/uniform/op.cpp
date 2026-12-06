// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/uniform/op.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "line_data.hpp"
#include "../core/parallel.hpp"

namespace bspf::uniform {

namespace {

using Stride = Eigen::OuterStride<>;
using ConstMap = Eigen::Map<const Matrix, 0, Stride>;
using MutableMap = Eigen::Map<Matrix, 0, Stride>;
using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstRowsMap = Eigen::Map<const Rows, 0, Stride>;
using RowsMap = Eigen::Map<Rows, 0, Stride>;

enum class Layout { Contiguous, Interleaved, General };

Layout view_layout(Eigen::Index stride, Eigen::Index distance, Eigen::Index count) {
    if (stride <= 0 || distance < 0) throw std::invalid_argument("strides must be positive");
    if (stride == 1) return Layout::Contiguous;
    if (distance == 1 || count == 1) return Layout::Interleaved;
    if (distance == 0) throw std::invalid_argument("line distance must be positive");
    return Layout::General;
}

void gather_block(const LinesView& v, Eigen::Index rows, Eigen::Index l0, Eigen::Index b,
                  Layout layout, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& dst) {
    if (layout == Layout::Contiguous) {
        dst = ConstMap(v.data + l0 * v.distance, rows, b, Stride(v.distance));
    } else if (layout == Layout::Interleaved) {
        dst = ConstRowsMap(v.data + l0, rows, b, Stride(v.stride));
    } else {
        dst.resize(rows, b);
        for (Eigen::Index i = 0; i < rows; ++i)
            for (Eigen::Index l = 0; l < b; ++l)
                dst(i, l) = v.data[(l0 + l) * v.distance + i * v.stride];
    }
}

void scatter_block(const MutableLinesView& v, Eigen::Index rows, Eigen::Index l0, Eigen::Index b,
                   Layout layout, const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& src,
                   bool accumulate) {
    if (layout == Layout::Contiguous) {
        MutableMap dest(v.data + l0 * v.distance, rows, b, Stride(v.distance));
        if (accumulate) dest += src;
        else dest = src;
    } else if (layout == Layout::Interleaved) {
        RowsMap dest(v.data + l0, rows, b, Stride(v.stride));
        if (accumulate) dest += src;
        else dest = src;
    } else {
        for (Eigen::Index i = 0; i < rows; ++i)
            for (Eigen::Index l = 0; l < b; ++l) {
                double& cell = v.data[(l0 + l) * v.distance + i * v.stride];
                cell = accumulate ? (cell + src(i, l)) : src(i, l);
            }
    }
}

}  // namespace

Eigen::Index Op::jet_count() const { return line_->jet_map.rows(); }

const Matrix& Op::jet_map() const { return line_->jet_map; }

void Op::set_spline(const Matrix& spline) {
    if (auto band = detail::Banded::from(spline, line_->degree + 1)) {
        spline_banded_ = std::make_shared<const detail::Banded>(std::move(*band));
    } else {
        spline_ = spline;
    }
}

// Lines per block, about 8K samples per block (BSPF_LINE_BLOCK overrides it).
Eigen::Index Op::block_size() const {
    static const char* env = std::getenv("BSPF_LINE_BLOCK");
    if (env) return std::max<Eigen::Index>(1, std::atol(env));
    const Eigen::Index n = std::max(rows_, cols_);
    Eigen::Index block = 8;
    while (block < 128 && 2 * block * n <= 8192) block *= 2;
    return block;
}

void Op::compute(Block& x, Block& y, const Block* jets, Workspace& ws, ComplexBlock* spectra,
                 Eigen::Index l0) const {
    const detail::LineData& d = *line_;
    const Eigen::Index b = x.cols(), q = d.q, p = d.p, nb = d.n_basis();
    if (jets_only_) {
        if (!jets && q) {
            ws.g.resize(2 * q, b);
            ws.g.row(0) = x.row(0);
            ws.g.row(q) = x.row(x.rows() - 1);
            if (q > 1) {
                ws.given_jets = x.topRows(p).rowwise() - x.row(0);
                ws.g.middleRows(1, q - 1).noalias() = d.blocks.left.bottomRows(q - 1) * ws.given_jets;
                ws.given_jets = x.bottomRows(p).rowwise() - x.row(x.rows() - 1);
                ws.g.bottomRows(q - 1).noalias() = d.blocks.right.bottomRows(q - 1) * ws.given_jets;
            }
        }
        if (!jets && !q) ws.g.resize(0, b);
        y = jets ? *jets : ws.g;
        return;
    }

    if (d.periodic) {
        if (pass_remainder_) {
            y = x;
            return;
        }
        y.setZero(rows_, b);
    } else {
        if (!jets && q) {
            ws.g.resize(2 * q, b);
            ws.g.row(0) = x.row(0);
            ws.g.row(q) = x.row(x.rows() - 1);
            if (q > 1) {
                ws.given_jets = x.topRows(p).rowwise() - x.row(0);
                ws.g.middleRows(1, q - 1).noalias() = d.blocks.left.bottomRows(q - 1) * ws.given_jets;
                ws.given_jets = x.bottomRows(p).rowwise() - x.row(x.rows() - 1);
                ws.g.bottomRows(q - 1).noalias() = d.blocks.right.bottomRows(q - 1) * ws.given_jets;
            }
        }
        if (!jets && !q) ws.g.resize(0, b);
        const Block& jet_values = jets ? *jets : ws.g;
        // Fit: c = K (2 B^T W x) + G g.
        ws.projected.resize(nb, b);
        d.projection.apply(x.data(), ws.projected.data(), b, 1.0, false);
        ws.c.noalias() = d.fit_inverse * ws.projected;
        if (q) ws.c.noalias() += d.fit_jets * jet_values;
        y.resize(rows_, b);
        if (spline_banded_) spline_banded_->apply(ws.c.data(), y.data(), b, 1.0, false);
        else y.noalias() = spline_ * ws.c;
        if (!correction_) return;
        // The gathered samples are no longer needed after fitting.
        d.basis_banded.apply(ws.c.data(), x.data(), b, -1.0, true);
        if (pass_remainder_) {  // irfft(rfft(r)) = r
            y += x;
            return;
        }
    }

    // Mixed-precision float32 FFT fast path (with dynamic-range scaling to prevent f32 underflow/overflow).
    if (d.mixed_precision_fft && multiplier_f_.size() && !modes_real_.size()) {
        const double scale = x.cwiseAbs().maxCoeff();
        if (scale == 0.0) return;
        const double inv_scale = 1.0 / scale;
        ws.x_f = (x * inv_scale).cast<float>();
        ws.spectrum_f.resize(cols_ / 2 + 1, b);
        d.fft->forward_float(ws.x_f.data(), ws.spectrum_f.data(), b, true);
        ws.spectrum_f = multiplier_f_.asDiagonal() * ws.spectrum_f;
        d.fft->backward_float(ws.spectrum_f.data(), ws.x_f.data(), b, true);
        y.noalias() += scale * ws.x_f.cast<double>();
        return;
    }

    ws.spectrum.resize(cols_ / 2 + 1, b);
    d.fft->forward(x.data(), ws.spectrum.data(), b, true);
    if (modes_real_.size()) {
        if (spectra) {
            spectra->middleCols(l0, b) = ws.spectrum;
        } else {
            mode_values(ws.spectrum, ws);
            if (lift_.size()) y.noalias() += lift_ * ws.values;
            else y += ws.values;
        }
    }
    if (multiplier_.size()) {
        ws.spectrum = multiplier_.asDiagonal() * ws.spectrum;
        d.fft->backward(ws.spectrum.data(), x.data(), b, true);  // reuse the residual buffer
        y += x;
    }
}

bool Op::defers_modes() const { return rows_ > 1 && modes_real_.size() && !lift_.size() && correction_; }

void Op::mode_values(const ComplexBlock& spectrum, Workspace& ws) const {
    ws.real = spectrum.real();
    ws.imag = spectrum.imag();
    ws.values.noalias() = modes_real_ * ws.real;
    ws.values.noalias() -= modes_imag_ * ws.imag;
}

void Op::check_lines(const MatrixRef& f) const {
    if (f.rows() != cols_)
        throw std::invalid_argument("expected " + std::to_string(cols_) + " samples per line, got " + std::to_string(f.rows()));
}

Matrix Op::matrix() const { return (*this)(Matrix::Identity(cols_, cols_)); }

Matrix Op::boundary_matrix() const {
    return (*this)(Matrix::Zero(cols_, jet_count()), Matrix::Identity(jet_count(), jet_count()));
}

Matrix Op::operator()(const MatrixRef& f) const {
    check_lines(f);
    Matrix y(rows_, f.cols());
    apply({f.data(), 1, f.outerStride(), f.cols()}, {y.data(), 1, rows_, f.cols()});
    return y;
}

Matrix Op::operator()(const MatrixRef& f, const MatrixRef& jets) const {
    check_lines(f);
    if (jets.rows() != jet_count() || jets.cols() != f.cols())
        throw std::invalid_argument("jets must have shape (" + std::to_string(jet_count()) + ", " +
                                    std::to_string(f.cols()) + ")");
    Matrix y(rows_, f.cols());
    const LinesView g{jets.data(), 1, jets.outerStride(), jets.cols()};
    apply({f.data(), 1, f.outerStride(), f.cols()}, {y.data(), 1, rows_, f.cols()}, &g);
    return y;
}

ComplexMatrix Op::operator()(const Eigen::Ref<const ComplexMatrix>& f) const {
    if (f.rows() != cols_)
        throw std::invalid_argument("expected " + std::to_string(cols_) + " samples per line, got " + std::to_string(f.rows()));
    const Eigen::Index m = f.cols();
    Matrix stacked(cols_, 2 * m);
    stacked.leftCols(m) = f.real();
    stacked.rightCols(m) = f.imag();
    const Matrix out = (*this)(stacked);
    ComplexMatrix result(rows_, m);
    result.real() = out.leftCols(m);
    result.imag() = out.rightCols(m);
    return result;
}

ComplexMatrix Op::operator()(const Eigen::Ref<const ComplexMatrix>& f,
                             const Eigen::Ref<const ComplexMatrix>& jets) const {
    if (f.rows() != cols_)
        throw std::invalid_argument("expected " + std::to_string(cols_) + " samples per line, got " + std::to_string(f.rows()));
    if (jets.rows() != jet_count() || jets.cols() != f.cols())
        throw std::invalid_argument("jets must have shape (" + std::to_string(jet_count()) + ", " +
                                    std::to_string(f.cols()) + ")");
    const Eigen::Index m = f.cols();
    Matrix stacked(cols_, 2 * m), stacked_j(jet_count(), 2 * m);
    stacked.leftCols(m) = f.real();
    stacked.rightCols(m) = f.imag();
    stacked_j.leftCols(m) = jets.real();
    stacked_j.rightCols(m) = jets.imag();
    const Matrix out = (*this)(stacked, stacked_j);
    ComplexMatrix result(rows_, m);
    result.real() = out.leftCols(m);
    result.imag() = out.rightCols(m);
    return result;
}

void Op::apply(const LinesView& in, const MutableLinesView& out, const LinesView* jets, bool accumulate) const {
    const Eigen::Index m = in.count;
    if (out.count != m || (jets && jets->count != m)) throw std::invalid_argument("line counts differ");
    if (m == 0) return;
    (void)view_layout(in.stride, in.distance, m);
    (void)view_layout(out.stride, out.distance, m);
    if (jets) (void)view_layout(jets->stride, jets->distance, m);

    const Eigen::Index block = block_size();
    const Eigen::Index volume = m * std::max(rows_, cols_);
    constexpr Eigen::Index parallel_threshold = 32768;
    if (volume >= parallel_threshold && core::detail::num_threads() > 1 && !core::detail::in_parallel()) {
        if (!defers_modes() && m > block) {
            const Eigen::Index num_blocks = (m + block - 1) / block;
            core::detail::parallel_for(num_blocks, [&](Eigen::Index b0, Eigen::Index b1) {
                Workspace ws;
                const Eigen::Index l0 = b0 * block;
                const Eigen::Index l1 = std::min(m, b1 * block);
                const Eigen::Index count = l1 - l0;
                const LinesView x{in.data + l0 * in.distance, in.stride, in.distance, count};
                const MutableLinesView y{out.data + l0 * out.distance, out.stride, out.distance, count};
                const LinesView g{jets ? jets->data + l0 * jets->distance : nullptr,
                                  jets ? jets->stride : 1, jets ? jets->distance : 1, count};
                apply_with_workspace(x, y, jets ? &g : nullptr, accumulate, ws);
            });
            return;
        }
        const Eigen::Index group = std::max<Eigen::Index>(1, 32768 / std::max(cols_, rows_) / block) * block;
        if (defers_modes() && m > group) {
            const Eigen::Index num_groups = (m + group - 1) / group;
            core::detail::parallel_for(num_groups, [&](Eigen::Index g0, Eigen::Index g1) {
                Workspace ws;
                for (Eigen::Index gi = g0; gi < g1; ++gi) {
                    const Eigen::Index l = gi * group;
                    const Eigen::Index count = std::min(group, m - l);
                    const LinesView x{in.data + l * in.distance, in.stride, in.distance, count};
                    const MutableLinesView y{out.data + l * out.distance, out.stride, out.distance, count};
                    const LinesView g{jets ? jets->data + l * jets->distance : nullptr,
                                      jets ? jets->stride : 1, jets ? jets->distance : 1, count};
                    apply_with_workspace(x, y, jets ? &g : nullptr, accumulate, ws);
                }
            });
            return;
        }
    }
    Workspace ws;
    apply_with_workspace(in, out, jets, accumulate, ws);
}

void Op::compute_pair(const Op& first, const Op& second, Block& x, Block& y1, Block& y2,
                      const Block* jets, Workspace& ws) {
    const detail::LineData& d = *first.line_;
    const Eigen::Index b = x.cols(), q = d.q, p = d.p, nb = d.n_basis();
    if (d.periodic) {
        y1.setZero(first.rows_, b);
        y2.setZero(second.rows_, b);
        if (first.pass_remainder_) y1 = x;
        if (second.pass_remainder_) y2 = x;
    } else {
        if (!jets && q) {
            ws.g.resize(2 * q, b);
            ws.g.row(0) = x.row(0);
            ws.g.row(q) = x.row(x.rows() - 1);
            if (q > 1) {
                ws.given_jets = x.topRows(p).rowwise() - x.row(0);
                ws.g.middleRows(1, q - 1).noalias() = d.blocks.left.bottomRows(q - 1) * ws.given_jets;
                ws.given_jets = x.bottomRows(p).rowwise() - x.row(x.rows() - 1);
                ws.g.bottomRows(q - 1).noalias() = d.blocks.right.bottomRows(q - 1) * ws.given_jets;
            }
        }
        if (!jets && !q) ws.g.resize(0, b);
        const Block& jet_values = jets ? *jets : ws.g;

        ws.projected.resize(nb, b);
        d.projection.apply(x.data(), ws.projected.data(), b, 1.0, false);
        ws.c.noalias() = d.fit_inverse * ws.projected;
        if (q) ws.c.noalias() += d.fit_jets * jet_values;

        y1.resize(first.rows_, b);
        if (first.spline_banded_) first.spline_banded_->apply(ws.c.data(), y1.data(), b, 1.0, false);
        else y1.noalias() = first.spline_ * ws.c;

        y2.resize(second.rows_, b);
        if (second.spline_banded_) second.spline_banded_->apply(ws.c.data(), y2.data(), b, 1.0, false);
        else y2.noalias() = second.spline_ * ws.c;

        if (!first.correction_ && !second.correction_) return;
        // Shared remainder r = x - B c in place.
        d.basis_banded.apply(ws.c.data(), x.data(), b, -1.0, true);
        if (first.correction_ && first.pass_remainder_) y1 += x;
        if (second.correction_ && second.pass_remainder_) y2 += x;
    }

    const bool need_fft1 = first.correction_ && !first.pass_remainder_ && first.multiplier_.size() > 0;
    const bool need_fft2 = second.correction_ && !second.pass_remainder_ && second.multiplier_.size() > 0;
    if (!need_fft1 && !need_fft2) return;

    if (d.mixed_precision_fft) {
        const double scale = x.cwiseAbs().maxCoeff();
        if (scale == 0.0) return;
        const double inv_scale = 1.0 / scale;
        ws.x_f = (x * inv_scale).cast<float>();
        ws.spectrum_f.resize(first.cols_ / 2 + 1, b);
        d.fft->forward_float(ws.x_f.data(), ws.spectrum_f.data(), b, true);
        if (need_fft1 && need_fft2) {
            ws.spectrum_tmp_f.noalias() = first.multiplier_f_.asDiagonal() * ws.spectrum_f;
            ws.tmp_f.resize(first.cols_, b);
            d.fft->backward_float(ws.spectrum_tmp_f.data(), ws.tmp_f.data(), b, true);
            y1.noalias() += scale * ws.tmp_f.cast<double>();

            ws.spectrum_f = second.multiplier_f_.asDiagonal() * ws.spectrum_f;
            d.fft->backward_float(ws.spectrum_f.data(), ws.x_f.data(), b, true);
            y2.noalias() += scale * ws.x_f.cast<double>();
        } else if (need_fft1) {
            ws.spectrum_f = first.multiplier_f_.asDiagonal() * ws.spectrum_f;
            d.fft->backward_float(ws.spectrum_f.data(), ws.x_f.data(), b, true);
            y1.noalias() += scale * ws.x_f.cast<double>();
        } else {
            ws.spectrum_f = second.multiplier_f_.asDiagonal() * ws.spectrum_f;
            d.fft->backward_float(ws.spectrum_f.data(), ws.x_f.data(), b, true);
            y2.noalias() += scale * ws.x_f.cast<double>();
        }
        return;
    }

    ws.spectrum.resize(first.cols_ / 2 + 1, b);
    d.fft->forward(x.data(), ws.spectrum.data(), b, true);
    if (need_fft1 && need_fft2) {
        ws.spectrum_tmp.noalias() = first.multiplier_.asDiagonal() * ws.spectrum;
        ws.tmp_real.resize(first.cols_, b);
        d.fft->backward(ws.spectrum_tmp.data(), ws.tmp_real.data(), b, true);
        y1 += ws.tmp_real;

        ws.spectrum = second.multiplier_.asDiagonal() * ws.spectrum;
        d.fft->backward(ws.spectrum.data(), x.data(), b, true);
        y2 += x;
    } else if (need_fft1) {
        ws.spectrum = first.multiplier_.asDiagonal() * ws.spectrum;
        d.fft->backward(ws.spectrum.data(), x.data(), b, true);
        y1 += x;
    } else {
        ws.spectrum = second.multiplier_.asDiagonal() * ws.spectrum;
        d.fft->backward(ws.spectrum.data(), x.data(), b, true);
        y2 += x;
    }
}

void Op::apply_pair_with_workspace(const Op& first, const Op& second, const LinesView& in,
                                   const MutableLinesView& out1, const MutableLinesView& out2,
                                   const LinesView* jets, Workspace& ws) {
    const Eigen::Index m = in.count, J = first.jet_count();
    if (m == 0) return;
    const Layout in_layout = view_layout(in.stride, in.distance, m);
    const Layout out1_layout = view_layout(out1.stride, out1.distance, m);
    const Layout out2_layout = view_layout(out2.stride, out2.distance, m);
    const Layout j_layout = jets ? view_layout(jets->stride, jets->distance, m) : Layout::Contiguous;
    const Eigen::Index block = first.block_size();
    Block& x = ws.x;
    Block& y1 = ws.y;
    Block& y2 = ws.y2;
    Block& g = ws.given_jets;
    for (Eigen::Index l0 = 0; l0 < m; l0 += block) {
        const Eigen::Index b = std::min(block, m - l0);
        gather_block(in, first.cols_, l0, b, in_layout, x);
        if (jets) gather_block(*jets, J, l0, b, j_layout, g);
        compute_pair(first, second, x, y1, y2, jets ? &g : nullptr, ws);
        scatter_block(out1, first.rows_, l0, b, out1_layout, y1, false);
        scatter_block(out2, second.rows_, l0, b, out2_layout, y2, false);
    }
}

void Op::apply_pair(const Op& first, const Op& second, const LinesView& in,
                    const MutableLinesView& out1, const MutableLinesView& out2,
                    const LinesView* jets) {
    if (first.line_ != second.line_ || first.jets_only_ || second.jets_only_ ||
        first.modes_real_.size() || second.modes_real_.size() ||
        first.rows_ != first.cols_ || second.rows_ != second.cols_) {
        throw std::invalid_argument("apply_pair requires two grid derivative ops compiled from the same Line");
    }
    const Eigen::Index m = in.count;
    if (out1.count != m || out2.count != m || (jets && jets->count != m))
        throw std::invalid_argument("line counts differ");
    if (m == 0) return;
    (void)view_layout(in.stride, in.distance, m);
    (void)view_layout(out1.stride, out1.distance, m);
    (void)view_layout(out2.stride, out2.distance, m);
    if (jets) (void)view_layout(jets->stride, jets->distance, m);
    const Eigen::Index block = first.block_size();
    const Eigen::Index volume = m * first.cols_;
    constexpr Eigen::Index parallel_threshold = 32768;
    if (volume >= parallel_threshold && m > block && core::detail::num_threads() > 1 && !core::detail::in_parallel()) {
        const Eigen::Index num_blocks = (m + block - 1) / block;
        core::detail::parallel_for(num_blocks, [&](Eigen::Index b0, Eigen::Index b1) {
            Workspace ws;
            const Eigen::Index l0 = b0 * block;
            const Eigen::Index l1 = std::min(m, b1 * block);
            const Eigen::Index count = l1 - l0;
            const LinesView x{in.data + l0 * in.distance, in.stride, in.distance, count};
            const MutableLinesView y1{out1.data + l0 * out1.distance, out1.stride, out1.distance, count};
            const MutableLinesView y2{out2.data + l0 * out2.distance, out2.stride, out2.distance, count};
            const LinesView g{jets ? jets->data + l0 * jets->distance : nullptr,
                              jets ? jets->stride : 1, jets ? jets->distance : 1, count};
            apply_pair_with_workspace(first, second, x, y1, y2, jets ? &g : nullptr, ws);
        });
        return;
    }
    Workspace ws;
    apply_pair_with_workspace(first, second, in, out1, out2, jets, ws);
}

void Op::apply_with_workspace(const LinesView& in, const MutableLinesView& out, const LinesView* jets,
                              bool accumulate, Workspace& ws) const {
    const Eigen::Index m = in.count, J = jet_count();
    if (out.count != m || (jets && jets->count != m)) throw std::invalid_argument("line counts differ");
    if (m == 0) return;
    const Layout in_layout = view_layout(in.stride, in.distance, m);
    const Layout out_layout = view_layout(out.stride, out.distance, m);
    const Layout j_layout = jets ? view_layout(jets->stride, jets->distance, m) : Layout::Contiguous;
    // Bound the deferred spectral products to cache-sized groups. Whole-volume
    // spectra (plus real/imaginary copies) overwhelm cache for 3D fields.
    const Eigen::Index block = block_size();
    const Eigen::Index group = std::max<Eigen::Index>(1, 32768 / std::max(cols_, rows_) / block) * block;
    if (defers_modes() && m > group) {
        for (Eigen::Index l = 0; l < m; l += group) {
            const Eigen::Index count = std::min(group, m - l);
            const LinesView x{in.data + l * in.distance, in.stride, in.distance, count};
            const MutableLinesView y{out.data + l * out.distance, out.stride, out.distance, count};
            const LinesView g{jets ? jets->data + l * jets->distance : nullptr,
                              jets ? jets->stride : 1, jets ? jets->distance : 1, count};
            apply_with_workspace(x, y, jets ? &g : nullptr, accumulate, ws);
        }
        return;
    }
    // Blocks of lines are gathered into row-major workspaces (a transpose in
    // cache for contiguous lines, row copies for interleaved ones).
    Block& x = ws.x;
    Block& y = ws.y;
    Block& g = ws.given_jets;
    // Point evaluations apply their (P, h) rows to a bounded group of spectra
    // in one product. Single-row integrals stay in the cache-local block.
    const bool deferred = defers_modes() && m > block;
    ComplexBlock& spectra = ws.spectra;
    if (deferred) spectra.resize(cols_ / 2 + 1, m);
    for (Eigen::Index l0 = 0; l0 < m; l0 += block) {
        const Eigen::Index b = std::min(block, m - l0);
        gather_block(in, cols_, l0, b, in_layout, x);
        if (jets) gather_block(*jets, J, l0, b, j_layout, g);
        compute(x, y, jets ? &g : nullptr, ws, deferred ? &spectra : nullptr, l0);
        scatter_block(out, rows_, l0, b, out_layout, y, accumulate);
    }
    if (deferred) {
        mode_values(spectra, ws);
        scatter_block(out, rows_, 0, m, out_layout, ws.values, true);
    }
}

}  // namespace bspf::uniform
