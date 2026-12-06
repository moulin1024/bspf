// SPDX-License-Identifier: GPL-3.0-or-later
#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace bspf::detail {

namespace {

thread_local bool g_in_parallel = false;

int resolve_num_threads() {
    if (const char* env = std::getenv("BSPF_THREADS")) {
        const long v = std::atol(env);
        if (v >= 1) return static_cast<int>(v);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
}

struct ScopedParallelFlag {
    bool prev;
    ScopedParallelFlag() : prev(g_in_parallel) { g_in_parallel = true; }
    ~ScopedParallelFlag() { g_in_parallel = prev; }
};

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int w = 0; w < n_threads_ - 1; ++w) {
            workers_.emplace_back([this, w] { worker_loop(w); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_work_.notify_all();
        for (std::thread& t : workers_)
            if (t.joinable()) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void run(Eigen::Index count, const std::function<void(Eigen::Index, Eigen::Index)>& fn) {
        std::unique_lock<std::mutex> dispatch_lock(dispatch_mutex_, std::try_to_lock);
        if (!dispatch_lock.owns_lock()) {
            // Another caller is already saturating the pool: run serially on this thread.
            ScopedParallelFlag guard;
            fn(0, count);
            return;
        }
        const int active = static_cast<int>(std::min<Eigen::Index>(n_threads_, count));
        if (active <= 1) {
            ScopedParallelFlag guard;
            fn(0, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            job_ = &fn;
            total_ = count;
            active_threads_ = active;
            worker_error_ = nullptr;
            remaining_.store(active - 1, std::memory_order_release);
            ++generation_;
        }
        cv_work_.notify_all();

        std::exception_ptr main_error;
        {
            ScopedParallelFlag guard;
            const Eigen::Index end0 = count / active + (0 < (count % active) ? 1 : 0);
            try {
                fn(0, end0);
            } catch (...) {
                main_error = std::current_exception();
            }
        }

        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lock(work_mutex_);
            cv_done_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        std::exception_ptr err = main_error ? main_error : worker_error_;
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            job_ = nullptr;
            worker_error_ = nullptr;
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void worker_loop(int worker_id) {
        g_in_parallel = true;
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(Eigen::Index, Eigen::Index)>* fn = nullptr;
            Eigen::Index count = 0;
            int active = 0;
            {
                std::unique_lock<std::mutex> lock(work_mutex_);
                cv_work_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                if (stop_) return;
                if (worker_id + 1 >= active_threads_) continue;
                fn = job_;
                count = total_;
                active = active_threads_;
            }
            const int tid = worker_id + 1;
            const Eigen::Index q = count / active;
            const Eigen::Index r = count % active;
            const Eigen::Index begin = tid * q + std::min<Eigen::Index>(tid, r);
            const Eigen::Index end = begin + q + (tid < r ? 1 : 0);
            std::exception_ptr err;
            try {
                (*fn)(begin, end);
            } catch (...) {
                err = std::current_exception();
            }
            if (err) {
                std::lock_guard<std::mutex> lock(work_mutex_);
                if (!worker_error_) worker_error_ = err;
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(work_mutex_);
                cv_done_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mutex_;
    std::mutex work_mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    uint64_t generation_ = 0;
    bool stop_ = false;
    const std::function<void(Eigen::Index, Eigen::Index)>* job_ = nullptr;
    Eigen::Index total_ = 0;
    int active_threads_ = 0;
    std::atomic<int> remaining_{0};
    std::exception_ptr worker_error_;
};

ThreadPool& global_pool() {
    static ThreadPool pool(num_threads());
    return pool;
}

}  // namespace

int num_threads() {
    static const int n = resolve_num_threads();
    return n;
}

bool in_parallel() { return g_in_parallel; }

void parallel_for_impl(Eigen::Index count, const std::function<void(Eigen::Index, Eigen::Index)>& fn) {
    global_pool().run(count, fn);
}

}  // namespace bspf::detail
