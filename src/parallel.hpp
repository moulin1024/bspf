// SPDX-License-Identifier: GPL-3.0-or-later
// Lightweight persistent thread pool for parallelizing independent line blocks,
// slabs, and patches across CPU cores. Configurable via BSPF_THREADS.
#pragma once

#include <functional>

#include "bspf/types.hpp"

namespace bspf::detail {

// Configured worker count (BSPF_THREADS if set, else hardware_concurrency()).
int num_threads();

// True on pool worker threads or inside an active parallel_for invocation.
bool in_parallel();

// Execute `fn(begin, end)` across disjoint subranges covering [0, count).
// Falls back to serial execution when count <= 1, num_threads() <= 1, nested,
// or when another caller already occupies the pool.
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

}  // namespace bspf::detail
