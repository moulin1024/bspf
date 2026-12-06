// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <Eigen/Dense>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bspf::core {

using Complex = std::complex<double>;

// Fields in 1D operator tables are column-major (samples, batch): every column is contiguous.
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
using RowVector = Eigen::RowVectorXd;
using ComplexVector = Eigen::VectorXcd;
using ComplexMatrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using ComplexRowMatrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixRef = Eigen::Ref<const Matrix>;
using VectorRef = Eigen::Ref<const Vector>;

// C-ordered (row-major) multi-dimensional field views and owning containers.
using Shape = std::vector<Eigen::Index>;

struct FieldView {
    const double* data;
    Shape shape;
};

struct Field {
    Shape shape;
    std::vector<double> data;
    FieldView view() const { return {data.data(), shape}; }
};

struct ComplexFieldView {
    const Complex* data;
    Shape shape;
};

struct ComplexField {
    Shape shape;
    std::vector<Complex> data;
    ComplexFieldView view() const { return {data.data(), shape}; }
};

inline Eigen::Index element_count(const Shape& shape) {
    Eigen::Index n = 1;
    for (Eigen::Index d : shape) {
        if (d < 0) throw std::invalid_argument("negative field extent");
        if (d && n > std::numeric_limits<Eigen::Index>::max() / d)
            throw std::overflow_error("field size overflows Eigen::Index");
        n *= d;
    }
    return n;
}

}  // namespace bspf::core
