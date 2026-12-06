// SPDX-License-Identifier: GPL-3.0-or-later
#include "bspf/op.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "line_data.hpp"
#include "parallel.hpp"

namespace bspf {

namespace {

using Stride = Eigen::OuterStride<>;
using ConstMap = Eigen::Map<const Matrix, 0, Stride>;
using MutableMap = Eigen::Map<Matrix, 0, Stride>;
using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstRowsMap = Eigen::Map<const Rows, 0, Stride>;
using RowsMap = Eigen::Map<Rows, 0, Stride>;

// True when lines are contiguous columns, false when interleaved.
bool lines_major(Eigen::Index stride, Eigen::Index distance, Eigen::Index count) {
    if (stride == 1) return true;
    if (distance == 1 || count == 1) return false;
    throw std::invalid_argument("lines must be contiguous (stride 1) or interleaved (distance 1)");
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
    if (!jets && q) {
        // Estimated jets from the endpoint windows only (J is zero elsewhere).
        ws.g.resize(2 * q, b);
        ws.g.row(0) = x.row(0);
        ws.g.row(q) = x.row(x.rows() - 1);
        if (q > 1) {
            // Derivative weights annihilate constants. Center each window
            // before applying weights of size dx^-k, especially at high order.
            ws.given_jets = x.topRows(p).rowwise() - x.row(0);
            ws.g.middleRows(1, q - 1).noalias() = d.blocks.left.bottomRows(q - 1) * ws.given_jets;
            ws.given_jets = x.bottomRows(p).rowwise() - x.row(x.rows() - 1);
            ws.g.bottomRows(q - 1).noalias() = d.blocks.right.bottomRows(q - 1) * ws.given_jets;
        }
    }
    if (!jets && !q) ws.g.resize(0, b);
    const Block& jet_values = jets ? *jets : ws.g;
    if (jets_only_) {
        y = jet_values;  // (2q, b), also when q == 0
        return;
    }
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

void Op::apply(const LinesView& in, const MutableLinesView& out, const LinesView* jets, bool accumulate) const {
    const Eigen::Index m = in.count;
    if (out.count != m || (jets && jets->count != m)) throw std::invalid_argument("line counts differ");
    if (m == 0) return;
    const bool major = lines_major(in.stride, in.distance, m);
    if (lines_major(out.stride, out.distance, m) != major || (jets && lines_major(jets->stride, jets->distance, m) != major))
        throw std::invalid_argument("input, output and jets must share one orientation");

    const Eigen::Index block = block_size();
    const Eigen::Index volume = m * std::max(rows_, cols_);
    constexpr Eigen::Index parallel_threshold = 32768;
    if (volume >= parallel_threshold && detail::num_threads() > 1 && !detail::in_parallel()) {
        if (!defers_modes() && m > block) {
            const Eigen::Index num_blocks = (m + block - 1) / block;
            detail::parallel_for(num_blocks, [&](Eigen::Index b0, Eigen::Index b1) {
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
            detail::parallel_for(num_groups, [&](Eigen::Index g0, Eigen::Index g1) {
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

    const bool need_fft1 = first.correction_ && !first.pass_remainder_ && first.multiplier_.size() > 0;
    const bool need_fft2 = second.correction_ && !second.pass_remainder_ && second.multiplier_.size() > 0;
    if (!need_fft1 && !need_fft2) return;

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
    const bool major = lines_major(in.stride, in.distance, m);
    const Eigen::Index block = first.block_size();
    Block& x = ws.x;
    Block& y1 = ws.y;
    Block& y2 = ws.y2;
    Block& g = ws.given_jets;
    for (Eigen::Index l0 = 0; l0 < m; l0 += block) {
        const Eigen::Index b = std::min(block, m - l0);
        if (major) {
            x = ConstMap(in.data + l0 * in.distance, first.cols_, b, Stride(in.distance));
            if (jets) g = ConstMap(jets->data + l0 * jets->distance, J, b, Stride(jets->distance));
        } else {
            x = ConstRowsMap(in.data + l0, first.cols_, b, Stride(in.stride));
            if (jets) g = ConstRowsMap(jets->data + l0, J, b, Stride(jets->stride));
        }
        compute_pair(first, second, x, y1, y2, jets ? &g : nullptr, ws);
        if (major) {
            MutableMap(out1.data + l0 * out1.distance, first.rows_, b, Stride(out1.distance)) = y1;
            MutableMap(out2.data + l0 * out2.distance, second.rows_, b, Stride(out2.distance)) = y2;
        } else {
            RowsMap(out1.data + l0, first.rows_, b, Stride(out1.stride)) = y1;
            RowsMap(out2.data + l0, second.rows_, b, Stride(out2.stride)) = y2;
        }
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
    const bool major = lines_major(in.stride, in.distance, m);
    if (lines_major(out1.stride, out1.distance, m) != major ||
        lines_major(out2.stride, out2.distance, m) != major ||
        (jets && lines_major(jets->stride, jets->distance, m) != major)) {
        throw std::invalid_argument("input, outputs and jets must share one orientation");
    }
    const Eigen::Index block = first.block_size();
    const Eigen::Index volume = m * first.cols_;
    constexpr Eigen::Index parallel_threshold = 32768;
    if (volume >= parallel_threshold && m > block && detail::num_threads() > 1 && !detail::in_parallel()) {
        const Eigen::Index num_blocks = (m + block - 1) / block;
        detail::parallel_for(num_blocks, [&](Eigen::Index b0, Eigen::Index b1) {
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
    const bool major = lines_major(in.stride, in.distance, m);
    if (lines_major(out.stride, out.distance, m) != major || (jets && lines_major(jets->stride, jets->distance, m) != major))
        throw std::invalid_argument("input, output and jets must share one orientation");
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
        if (major) {
            x = ConstMap(in.data + l0 * in.distance, cols_, b, Stride(in.distance));
            if (jets) g = ConstMap(jets->data + l0 * jets->distance, J, b, Stride(jets->distance));
        } else {
            x = ConstRowsMap(in.data + l0, cols_, b, Stride(in.stride));
            if (jets) g = ConstRowsMap(jets->data + l0, J, b, Stride(jets->stride));
        }
        compute(x, y, jets ? &g : nullptr, ws, deferred ? &spectra : nullptr, l0);
        if (major) {
            MutableMap dest(out.data + l0 * out.distance, rows_, b, Stride(out.distance));
            if (accumulate) dest += y;
            else dest = y;
        } else {
            RowsMap dest(out.data + l0, rows_, b, Stride(out.stride));
            if (accumulate) dest += y;
            else dest = y;
        }
    }
    if (deferred) {
        mode_values(spectra, ws);
        if (major) MutableMap(out.data, rows_, m, Stride(out.distance)) += ws.values;
        else RowsMap(out.data, rows_, m, Stride(out.stride)) += ws.values;
    }
}

}  // namespace bspf
