// SPDX-License-Identifier: GPL-3.0-or-later
// Line: immutable 1D uniform-grid BSPF geometry and constrained fit.
// Its factories compile linear operators (bspf::uniform::Op) applied many times.
#pragma once

#include <memory>
#include <optional>

#include "bspf/uniform/endpoints.hpp"

namespace bspf::uniform {

enum class EndpointMethod { FiniteDifference, Chebyshev };

struct LineOptions {
    int degree = 7;
    std::optional<int> n_basis;           // default up to 4*(degree+1), with an oversampled fit
    std::optional<Vector> knots;          // clamped user knots (exclusive with n_basis)
    std::optional<int> constraint_order;  // FD default min(4, degree-1); Chebyshev default degree-1
    std::optional<int> boundary_points;   // default min(N, degree+2) (FD) or min(N, 2*modes)
    double lam = 0.0;
    double clustering = 0.0;
    EndpointMethod endpoint_method = EndpointMethod::FiniteDifference;
    std::optional<int> chebyshev_modes;   // default degree + 1
    double chebyshev_alpha = 1e-12;
    int chebyshev_penalty_power = 4;
    // Pure periodic spectral line (endpoint-excluded uniform grid of period N * dx).
    bool periodic = false;
    // Run the spectral FFT/iFFT step on the smooth remainder in float32 (fftwf) with
    // per-block dynamic-range scaling (falls back to double if libfftw3f is absent).
    bool mixed_precision_fft = false;
};

class Op;
namespace detail { struct LineData; }

class Line {
public:
    explicit Line(const Vector& x, const LineOptions& options = {});
    static Line periodic(const Vector& x, bool mixed_precision_fft = false);

    int size() const;
    int degree() const;
    int n_basis() const;
    int constraint_order() const;
    int boundary_points() const;
    double lam() const;
    double spacing() const;
    bool is_periodic() const;
    bool mixed_precision_fft() const;
    double kkt_rcond() const;

    const Vector& x() const;
    const Vector& knots() const;
    const Vector& weights() const;
    const Vector& omega() const;
    const Matrix& basis() const;
    const Matrix& constraint() const;
    const BoundaryBlocks& boundary_blocks() const;
    const Matrix& gram() const;
    const Matrix& kkt() const;
    const Matrix& fit_samples() const;
    const Matrix& fit_jets() const;
    const Matrix& jet_map() const;

    Op derivative(int order, bool correction = true) const;
    Op evaluate(const Vector& points, int derivative = 0, bool correction = true) const;
    Op quadrature() const;
    Op quadrature(double a, double b) const;
    Op primitive(int order = 1) const;
    Op jets() const;

private:
    friend class GalerkinLine;
    std::shared_ptr<const detail::LineData> d_;
};

}  // namespace bspf::uniform
