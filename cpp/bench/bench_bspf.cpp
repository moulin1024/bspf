// SPDX-License-Identifier: GPL-3.0-or-later
// Steady-state cost of a grid first derivative along the innermost axis
// (contiguous lines) and the outermost axis (interleaved lines).
#include <chrono>
#include <cstdio>
#include <string_view>

#include "bspf/uniform/grid.hpp"

using bspf::uniform::Matrix;

namespace {

template <class F>
double seconds_per_call(F&& f) {
    f();  // warm-up (FFTW plans, allocations)
    for (int reps = 1;; reps *= 2) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (dt > 0.2) return dt / reps;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--4d") {
        const bspf::uniform::Shape shape{32, 24, 20, 16, 2};
        std::vector<bspf::uniform::Line> lines;
        for (int axis = 0; axis < 4; ++axis)
            lines.emplace_back(bspf::uniform::Vector::LinSpaced(shape[axis], 0., 1.));
        const bspf::uniform::Grid grid(std::move(lines));
        const auto count = static_cast<size_t>(bspf::uniform::element_count(shape));
        bspf::uniform::Field input{shape, std::vector<double>(count)};
        for (size_t i = 0; i < count; ++i) input.data[i] = std::sin(i * .01);
        std::vector<double> output(count);
        std::printf("32 x 24 x 20 x 16, two components, ns per scalar sample\n");
        for (int axis = 0; axis < 4; ++axis) {
            std::vector<int> orders(4);
            orders[axis] = axis + 1;
            const double seconds = seconds_per_call([&] {
                bspf::uniform::differentiate_into(grid, input.view(), orders, output);
            });
            std::printf("axis %d, order %d: %.2f\n", axis, axis + 1, seconds * 1e9 / count);
        }
        return 0;
    }
    std::printf("ns per sample\n%6s %6s %10s %10s\n", "N", "lines", "inner", "outer");
    for (int n : {32, 64, 128, 256, 512, 1024}) {
        const bspf::uniform::Line line(bspf::uniform::Vector::LinSpaced(n, 0.0, 1.0));
        const bspf::uniform::Op d1 = line.derivative(1);
        for (int m : {1, 64, 1024}) {
            const Matrix f = Matrix::Random(n, m);
            std::vector<double> out(static_cast<size_t>(n) * m);
            const bspf::uniform::FieldView inner{f.data(), {m, n}}, outer{f.data(), {n, m}};
            auto time = [&](const bspf::uniform::FieldView& v, int axis) {
                return 1e9 * seconds_per_call([&] { bspf::uniform::apply_along(d1, v, out.data(), axis); }) / (double(n) * m);
            };
            std::printf("%6d %6d %10.2f %10.2f\n", n, m, time(inner, 1), time(outer, 0));
        }
    }
    return 0;
}
