// SPDX-License-Identifier: GPL-3.0-or-later
// Zero-dependency full-precision spherical Bessel j_k(x) and cylindrical Bessel J_k(x)
// tables for integer orders k = 0..max_k via overflow-guarded downward Miller recurrence.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bspf/core/types.hpp"

namespace bspf::core::detail {

// Compute spherical Bessel functions j_0(x), ..., j_{max_k}(x) for x >= 0.
inline Vector sph_bessel_table(int max_k, double x) {
    if (max_k < 0 || !std::isfinite(x) || x < 0.0)
        throw std::invalid_argument("sph_bessel_table expects max_k >= 0 and finite x >= 0");
    Vector out = Vector::Zero(max_k + 1);
    if (x == 0.0) {
        out(0) = 1.0;
        return out;
    }
    const double j0 = x < 1e-4 ? (1.0 - (x * x) / 6.0 + (x * x * x * x) / 120.0) : (std::sin(x) / x);
    if (max_k == 0) {
        out(0) = j0;
        return out;
    }
    const double j1 = x < 1e-4 ? (x / 3.0 - (x * x * x) / 30.0 + (x * x * x * x * x) / 840.0)
                               : ((std::sin(x) / x - std::cos(x)) / x);

    const int top = std::max(max_k, static_cast<int>(std::ceil(x)));
    const int start = top + 64 + static_cast<int>(std::ceil(4.0 * std::sqrt(static_cast<double>(top) + 1.0)));

    double f_next = 0.0;
    double f_curr = 1.0;
    for (int k = start; k >= 1; --k) {
        if (k <= max_k) out(k) = f_curr;
        double f_prev = ((2.0 * k + 1.0) / x) * f_curr - f_next;
        if (std::abs(f_prev) > 1e100) {
            constexpr double inv = 1e-100;
            f_prev *= inv;
            f_curr *= inv;
            if (k <= max_k) out.segment(k, max_k - k + 1) *= inv;
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    out(0) = f_curr;

    // Normalize against whichever of j_0(x), j_1(x) has larger magnitude (never both zero).
    const double scale = (std::abs(j1) > std::abs(j0)) ? (j1 / out(1)) : (j0 / out(0));
    out *= scale;
    return out;
}

// Compute cylindrical Bessel functions J_0(x), ..., J_{max_k}(x) for x >= 0.
inline Vector cyl_bessel_j_table(int max_k, double x) {
    if (max_k < 0 || !std::isfinite(x) || x < 0.0)
        throw std::invalid_argument("cyl_bessel_j_table expects max_k >= 0 and finite x >= 0");
    Vector out = Vector::Zero(max_k + 1);
    if (x == 0.0) {
        out(0) = 1.0;
        return out;
    }

    const int top = std::max(max_k, static_cast<int>(std::ceil(x)));
    int start = top + 64 + static_cast<int>(std::ceil(4.0 * std::sqrt(static_cast<double>(top) + 1.0)));
    if (start % 2 != 0) ++start;

    double f_next = 0.0;
    double f_curr = 1.0;
    double even_sum = 0.0;
    for (int k = start; k >= 1; --k) {
        if (k <= max_k) out(k) = f_curr;
        if (k % 2 == 0) even_sum += 2.0 * f_curr;
        double f_prev = ((2.0 * k) / x) * f_curr - f_next;
        if (std::abs(f_prev) > 1e100) {
            constexpr double inv = 1e-100;
            f_prev *= inv;
            f_curr *= inv;
            even_sum *= inv;
            if (k <= max_k) out.segment(k, max_k - k + 1) *= inv;
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    out(0) = f_curr;
    // Exact Neumann identity: J_0(x) + 2 * sum_{m>=1} J_{2m}(x) == 1 for all x.
    const double norm = f_curr + even_sum;
    out /= norm;
    return out;
}

}  // namespace bspf::core::detail
