// SPDX-License-Identifier: GPL-3.0-or-later
// Op: compiled 1D uniform-grid BSPF operator. Immutable and thread-safe.
#pragma once

#include <memory>

#include "bspf/core/types.hpp"

namespace bspf::uniform {

using core::ComplexMatrix;
using core::FieldView;
using core::Matrix;
using core::MatrixRef;

class Line;
namespace detail {
struct LineData;
struct Banded;
}  // namespace detail

struct LinesView {
    const double* data;
    Eigen::Index stride;
    Eigen::Index distance;
    Eigen::Index count;
};

struct MutableLinesView {
    double* data;
    Eigen::Index stride;
    Eigen::Index distance;
    Eigen::Index count;
};

class Op {
public:
    Eigen::Index rows() const { return rows_; }
    Eigen::Index cols() const { return cols_; }
    Eigen::Index jet_count() const;

    Matrix matrix() const;
    Matrix boundary_matrix() const;
    const Matrix& jet_map() const;

    Matrix operator()(const MatrixRef& f) const;
    Matrix operator()(const MatrixRef& f, const MatrixRef& jets) const;
    ComplexMatrix operator()(const Eigen::Ref<const ComplexMatrix>& f) const;
    ComplexMatrix operator()(const Eigen::Ref<const ComplexMatrix>& f,
                             const Eigen::Ref<const ComplexMatrix>& jets) const;

    void apply(const LinesView& in, const MutableLinesView& out, const LinesView* jets = nullptr,
               bool accumulate = false) const;

    static void apply_pair(const Op& first, const Op& second, const LinesView& in,
                           const MutableLinesView& out1, const MutableLinesView& out2,
                           const LinesView* jets = nullptr);

private:
    friend class Line;
    friend void apply_along(const Op&, const FieldView&, double*, int, const double*, bool);
    friend void apply_along_pair(const Op&, const Op&, const FieldView&, double*, double*, int, const double*);
    using Block = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Op() = default;
    void set_spline(const Matrix& spline);
    using ComplexBlock = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using FloatBlock = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using ComplexFloatBlock = Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    struct Workspace {
        Block x, y, y2, given_jets, g, projected, c, real, imag, values, tmp_real;
        ComplexBlock spectrum, spectrum_tmp, spectra;
        FloatBlock x_f, tmp_f;
        ComplexFloatBlock spectrum_f, spectrum_tmp_f;
    };
    void compute(Block& x, Block& y, const Block* jets, Workspace& ws,
                 ComplexBlock* spectra = nullptr, Eigen::Index l0 = 0) const;
    static void compute_pair(const Op& first, const Op& second, Block& x, Block& y1, Block& y2,
                             const Block* jets, Workspace& ws);
    void apply_with_workspace(const LinesView& in, const MutableLinesView& out,
                              const LinesView* jets, bool accumulate, Workspace& ws) const;
    static void apply_pair_with_workspace(const Op& first, const Op& second, const LinesView& in,
                                          const MutableLinesView& out1, const MutableLinesView& out2,
                                          const LinesView* jets, Workspace& ws);
    Eigen::Index block_size() const;
    bool defers_modes() const;
    void mode_values(const ComplexBlock& spectrum, Workspace& ws) const;
    void check_lines(const MatrixRef& f) const;

    Eigen::Index rows_ = 0, cols_ = 0;
    std::shared_ptr<const detail::LineData> line_;
    bool jets_only_ = false;
    Matrix spline_;
    std::shared_ptr<const detail::Banded> spline_banded_;
    bool correction_ = true;
    bool pass_remainder_ = false;
    Eigen::VectorXcd multiplier_;
    Eigen::VectorXcf multiplier_f_;
    Matrix modes_real_, modes_imag_;
    Matrix lift_;
};

}  // namespace bspf::uniform
