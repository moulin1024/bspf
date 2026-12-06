// SPDX-License-Identifier: GPL-3.0-or-later
// Lightweight persistent thread pool for parallelizing independent line blocks,
// slabs, and patches across CPU cores. Configurable via BSPF_THREADS.
#pragma once

#include <functional>

#include "bspf/core/types.hpp"

namespace bspf::core::detail {

int num_threads();
bool in_parallel();
void parallel_for_impl(Eigen::Index count, const std::function<void(Eigen::Index, Eigen::Index)>& fn);

template <class Fn>
inline void parallel_for(Eigen::Index count, Fn&& fn) {
    if (count <= 0) return;
    if (count == 1 || num_threads() <= 1 || in_parallel()) {
        fn(Eigen::Index(0), count);
        return;
    }
    parallel_for_impl(count, [&](Eigen::Index begin, Eigen::Index end) { fn(begin, end); });
}

}  // namespace bspf::core::detail
