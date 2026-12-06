// SPDX-License-Identifier: GPL-3.0-or-later
// Lightweight zero-dependency unit test harness for bspf C++ tests.
#pragma once

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bspf::test {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

struct Context {
    int passed = 0;
    int failed = 0;
    const char* current_case = "";
};

inline Context& ctx() {
    static Context c;
    return c;
}

inline void check(bool ok, const std::string& expr, const char* file, int line, const std::string& detail = {}) {
    if (ok) {
        ++ctx().passed;
        return;
    }
    ++ctx().failed;
    std::cerr << "[FAIL] " << ctx().current_case << " (" << file << ":" << line << "): " << expr;
    if (!detail.empty()) std::cerr << " | " << detail;
    std::cerr << "\n";
}

inline void check_near(double actual, double expected, double tol, const char* expr, const char* file, int line) {
    const double err = std::abs(actual - expected);
    if (std::isfinite(err) && err <= tol) {
        ++ctx().passed;
        return;
    }
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << "actual=" << actual << " expected=" << expected
        << " err=" << err << " tol=" << tol;
    check(false, expr, file, line, oss.str());
}

inline void check_le(double value, double tol, const char* expr, const char* file, int line) {
    if (std::isfinite(value) && value <= tol) {
        ++ctx().passed;
        return;
    }
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << "value=" << value << " tol=" << tol;
    check(false, expr, file, line, oss.str());
}

inline int run_all(const char* suite_name, int argc, char** argv) {
    const std::string filter = (argc > 1) ? std::string(argv[1]) : std::string{};
    int cases_run = 0;
    for (const auto& c : registry()) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) continue;
        ctx().current_case = c.name;
        ++cases_run;
        try {
            c.fn();
        } catch (const std::exception& e) {
            ++ctx().failed;
            std::cerr << "[EXCEPTION] " << c.name << ": " << e.what() << "\n";
        } catch (...) {
            ++ctx().failed;
            std::cerr << "[EXCEPTION] " << c.name << ": unknown exception\n";
        }
    }
    if (ctx().failed > 0) {
        std::cerr << suite_name << ": " << ctx().failed << " failure(s) out of "
                  << (ctx().passed + ctx().failed) << " checks across " << cases_run << " test case(s).\n";
        return 1;
    }
    std::cout << suite_name << ": " << ctx().passed << " checks passed across " << cases_run << " test case(s).\n";
    return 0;
}

}  // namespace bspf::test

#define BSPF_TEST_CASE(name)                                                     \
    static void test_fn_##name();                                                \
    static ::bspf::test::Registrar test_reg_##name(#name, &test_fn_##name);      \
    static void test_fn_##name()

#define CHECK(cond) ::bspf::test::check(static_cast<bool>(cond), #cond, __FILE__, __LINE__)
#define CHECK_MSG(cond, msg) ::bspf::test::check(static_cast<bool>(cond), (msg), __FILE__, __LINE__)
#define CHECK_NEAR(actual, expected, tol) \
    ::bspf::test::check_near((actual), (expected), (tol), #actual " ~= " #expected, __FILE__, __LINE__)
#define CHECK_LE(val, tol) ::bspf::test::check_le((val), (tol), #val " <= " #tol, __FILE__, __LINE__)

#define CHECK_THROWS(expr, ExcType)                                                            \
    do {                                                                                       \
        bool bspf_caught_ = false;                                                             \
        try {                                                                                  \
            (void)(expr);                                                                      \
        } catch (const ExcType&) {                                                             \
            bspf_caught_ = true;                                                               \
        }                                                                                      \
        ::bspf::test::check(bspf_caught_, "expected " #ExcType " from " #expr, __FILE__, __LINE__); \
    } while (0)

#define BSPF_TEST_MAIN(suite_name) \
    int main(int argc, char** argv) { return ::bspf::test::run_all(suite_name, argc, argv); }
