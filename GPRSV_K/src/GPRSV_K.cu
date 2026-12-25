/*
   GPRSV.cu

   SPDX-License-Identifier: GPL-2.0-or-later
   Copyright (C) 2026 AstralPrisma (A.P.).

   A single-translation-unit CUDA port/reimplementation of mtsieve twinsieve.

   Original CPU TwinApp/TwinWorker: Copyright (C) Mark Rodenkirch, 2018.
   This CUDA reimplementation was prepared in 2026.

   This program is derived from GPLv2-or-later mtsieve twinsieve code and is
   distributed under the GNU General Public License, version 2 or later.
*/

#include <cuda_runtime.h>
#include <filesystem>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <iostream>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

// Round 1/2 micro-optimization feature toggles (for bundling + Leave-One-Out ablation)
#ifndef GPRSVK_OPT_MM64
#define GPRSVK_OPT_MM64 1
#endif
#ifndef GPRSVK_OPT_WINDOW
#define GPRSVK_OPT_WINDOW 3
#endif
#ifndef GPRSVK_OPT_SHIFTED_B2
#define GPRSVK_OPT_SHIFTED_B2 1
#endif
#ifndef GPRSVK_OPT_NEWTON_TOMONT
#define GPRSVK_OPT_NEWTON_TOMONT 1
#endif
#ifndef GPRSVK_OPT_BASE_LUT
#define GPRSVK_OPT_BASE_LUT 1
#endif
#ifndef GPRSVK_OPT_COMPACT_H2D
#define GPRSVK_OPT_COMPACT_H2D 1
#endif
#ifndef GPRSVK_OPT_GPU_PRIMES
#define GPRSVK_OPT_GPU_PRIMES 1
#endif
#ifndef GPRSVK_OPT_LUT2
#define GPRSVK_OPT_LUT2 1
#endif
#ifndef GPRSVK_OPT_NINV3
#define GPRSVK_OPT_NINV3 1
#endif
#ifndef GPRSVK_OPT_B2_ITER0
#define GPRSVK_OPT_B2_ITER0 0
#endif
#ifndef GPRSVK_OPT_D5_LADDER
#define GPRSVK_OPT_D5_LADDER 1
#endif

namespace twinsieve_cuda {
static bool bulk_prime_copy = true;
constexpr uint64_t KMAX_MAX = (UINT64_C(1) << 62);
constexpr uint64_t PMAX_MAX = (UINT64_C(1) << 62) - 1;
constexpr uint32_t BMAX_MAX = (UINT32_C(1) << 31);
constexpr uint32_t NMAX_MAX = (UINT32_C(1) << 31);
constexpr uint64_t SIGN_BIT = UINT64_C(1) << 63;
constexpr const char* APP_VERSION = "2.8";
enum class FileFormat : int { Unknown = 0, ABCD, ABC, NewPGen };
enum class PrimeMode : int { Auto = 0, Gpu, PrimeSieve, Segmented, MillerRabin };
struct Options {
    uint64_t min_k = 0;
    uint64_t max_k = 0;
    uint32_t base = 0;
    uint32_t n = 0;
    FileFormat format = FileFormat::ABCD;
    bool only_twins = true;
    bool remove_k_multiple_of_base = false;

    uint64_t min_prime = 1;          // primes p satisfy min_prime < p
    uint64_t max_prime = PMAX_MAX;   // and p <= max_prime
    bool min_prime_explicit = false;
    bool max_prime_explicit = false;

    std::string input_terms;
    std::string output_terms;
    std::string input_factors;
    std::string output_factors;
    bool apply_and_exit = false;

    int device = 0;
    int threads = 256;
    int blocks = 0;                  // 0 = exact-wave SM * active_blocks
    uint64_t batch_primes = UINT64_C(1) << 20;
    uint64_t cpu_small_prime = 100000;
    uint32_t segment_mib = 8;
    PrimeMode prime_mode = PrimeMode::Auto;
    uint64_t mr_switch_sqrt = 100000000;
    uint32_t prime_prefetch = 16;     // queued batch views generated ahead of the GPU
    uint32_t prime_threads = 0;       // 0 = auto (half logical CPUs, capped at 16)
    uint32_t prime_region_batches = 8; // batches generated per libprimesieve jump/init
    uint32_t cuda_streams = 2;        // pinned CUDA submission slots/streams
    uint32_t progress_seconds = 60;   // one complete newline-terminated status line per interval
    bool verify_factors = false;
    bool quiet = false;

    // Lowest acceptable efficiency stopping. All three values must be supplied
    // together. A "factor" means one candidate term newly removed from the
    // live bitmap; duplicate factor discoveries are not counted.
    double max_factor_seconds = 0.0;
    double max_average_factor_seconds = 0.0;
    double efficiency_window_minutes = 0.0;
    bool max_factor_seconds_explicit = false;
    bool max_average_factor_seconds_explicit = false;
    bool efficiency_window_minutes_explicit = false;
    bool efficiency_enabled = false;

    bool help = false;
    bool version = false;
    bool engine_info = false;
    bool selftest = false;
};

struct Problem {
    Options opt;
    bool half_k = false;
    uint64_t stride = 1;
    uint64_t candidate_count = 0;
    uint64_t input_sieved_to = 1;
    uint64_t exact_multiplier = 0; // 0 means larger than all tested p, not unknown
    bool exact_multiplier_known = false;

    std::vector<uint32_t> twin_bits;
    std::vector<uint32_t> minus_bits;
    std::vector<uint32_t> plus_bits;

    // Allocated only when -O/--outputfactors is used. In twin mode, bit 63
    // stores the sign (+1); a clear bit means -1.
    std::vector<uint64_t> twin_factor;
    std::vector<uint64_t> minus_factor;
    std::vector<uint64_t> plus_factor;
};

static volatile std::sig_atomic_t g_interrupted = 0;

static void handle_interrupt(int sig) {
    g_interrupted = 1;
#if defined(_WIN32)
    std::signal(sig, handle_interrupt);
#else
    (void)sig;
#endif
}

#if defined(_WIN32)
static BOOL WINAPI win_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT) {
        g_interrupted = 1;
        return TRUE;
    }
    return FALSE;
}
#endif

static void install_signal_handlers() {
    std::signal(SIGINT, handle_interrupt);
#ifdef SIGTERM
    std::signal(SIGTERM, handle_interrupt);
#endif
#ifdef SIGBREAK
    std::signal(SIGBREAK, handle_interrupt);
#endif
#if defined(_WIN32)
    SetConsoleCtrlHandler(win_console_ctrl_handler, TRUE);
#endif
}

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(msg);
}

[[noreturn]] static void fail_moved_to_gfppsv(const std::string& detail) {
    fail("Factorial (k*n!+/-1) and primorial (k*n#+/-1) sieving has been moved to GFPPSV (--op mul). "
         "GPRSV_K now supports only k*b^n+/-1 (" + detail + ").");
}

static bool has_factorial_or_primorial_marker(const std::string& s) {
    return s.find('!') != std::string::npos || s.find('#') != std::string::npos;
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::ostringstream _oss; \
        _oss << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": " \
             << cudaGetErrorString(_e); \
        ::twinsieve_cuda::fail(_oss.str()); \
    } \
} while (0)

static std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

static uint64_t parse_u64(const std::string& text, uint64_t lo, uint64_t hi, const char* what) {
    std::string s = trim(text);
    if (s.empty()) fail(std::string("Missing value for ") + what);

    auto invalid = [&]() -> void {
        fail(std::string("Invalid integer for ") + what + ": " + text);
    };
    auto overflow = [&]() -> void {
        fail(std::string("Integer overflow for ") + what + ": " + text);
    };

    uint64_t mult = 1;
    bool has_suffix = false;
    char last = static_cast<char>(std::tolower(static_cast<unsigned char>(s.back())));
    if (last == 'k' || last == 'm' || last == 'g' || last == 't') {
        has_suffix = true;
        s.pop_back();
        if (s.empty()) invalid();
        if (last == 'k') mult = UINT64_C(1000);
        if (last == 'm') mult = UINT64_C(1000000);
        if (last == 'g') mult = UINT64_C(1000000000);
        if (last == 't') mult = UINT64_C(1000000000000);
    }

    uint64_t raw = 0;
    const bool is_hex = s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
    const size_t epos = is_hex ? std::string::npos : s.find_first_of("eE");

    if (epos != std::string::npos) {
        // Scientific notation is intentionally integer-only: 1e15 and 10E+12
        // are accepted, while 1.5e15, 1e-3, and suffix combinations are not.
        if (has_suffix || epos == 0 || s.find_first_of("eE", epos + 1) != std::string::npos)
            invalid();

        const std::string mantissa = s.substr(0, epos);
        std::string exponent = s.substr(epos + 1);
        if (exponent.empty()) invalid();
        if (exponent[0] == '+') exponent.erase(exponent.begin());
        if (exponent.empty() || exponent[0] == '-') invalid();

        for (unsigned char c : mantissa) {
            if (!std::isdigit(c)) invalid();
            const uint32_t digit = static_cast<uint32_t>(c - '0');
            if (raw > (std::numeric_limits<uint64_t>::max() - digit) / 10)
                overflow();
            raw = raw * 10 + digit;
        }

        uint64_t exp10 = 0;
        for (unsigned char c : exponent) {
            if (!std::isdigit(c)) invalid();
            const uint32_t digit = static_cast<uint32_t>(c - '0');
            // Any exponent above 19 overflows every nonzero uint64 mantissa.
            // Keep parsing exact, but cap early to avoid exponent overflow.
            if (exp10 > 19 || (exp10 == 19 && digit > 9)) overflow();
            exp10 = exp10 * 10 + digit;
        }

        if (raw != 0) {
            for (uint64_t i = 0; i < exp10; ++i) {
                if (raw > std::numeric_limits<uint64_t>::max() / 10)
                    overflow();
                raw *= 10;
            }
        }
    } else {
        size_t pos = 0;
        unsigned long long parsed = 0;
        try {
            parsed = std::stoull(s, &pos, 0);
        } catch (...) {
            invalid();
        }
        if (pos != s.size()) invalid();
        raw = static_cast<uint64_t>(parsed);
    }

    if (raw > std::numeric_limits<uint64_t>::max() / mult)
        overflow();
    uint64_t value = raw * mult;
    if (value < lo || value > hi) {
        std::ostringstream oss;
        oss << what << " out of range [" << lo << ", " << hi << "]: " << value;
        fail(oss.str());
    }
    return value;
}

static int parse_int(const std::string& s, int lo, int hi, const char* what) {
    uint64_t v = parse_u64(s, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi), what);
    return static_cast<int>(v);
}

static double parse_positive_double(const std::string& text, const char* what) {
    std::string s = trim(text);
    if (s.empty()) fail(std::string("Missing value for ") + what);
    size_t pos = 0;
    double value = 0.0;
    try {
        value = std::stod(s, &pos);
    } catch (...) {
        fail(std::string("Invalid number for ") + what + ": " + text);
    }
    if (pos != s.size() || !std::isfinite(value) || value <= 0.0)
        fail(std::string("Invalid positive number for ") + what + ": " + text);
    return value;
}

static std::string option_value(int& i, int argc, char** argv, const std::string& arg) {
    size_t eq = arg.find('=');
    if (eq != std::string::npos) return arg.substr(eq + 1);
    if (i + 1 >= argc) fail("Missing value after " + arg);
    return argv[++i];
}

static void parse_options(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { o.help = true; continue; }
        if (a == "--version") { o.version = true; continue; }
        if (a == "--engine-info") { o.engine_info = true; continue; }
        if (a == "--selftest") { o.selftest = true; continue; }
        if (a == "-s" || a == "--independent") { o.only_twins = false; continue; }
        if (a == "-r" || a == "--remove") { o.remove_k_multiple_of_base = true; continue; }
        if (a == "-A" || a == "--applyandexit") { o.apply_and_exit = true; continue; }
        if (a == "--verify") { o.verify_factors = true; continue; }
        if (a == "--quiet") { o.quiet = true; continue; }

        auto is_long = [&](const char* name) {
            std::string n(name);
            return a == n || a.rfind(n + "=", 0) == 0;
        };
        auto short_value = [&](char c) -> std::string {
            if (a.size() > 2) return a.substr(2);
            if (i + 1 >= argc) fail(std::string("Missing value after -") + c);
            return argv[++i];
        };

        if (a.rfind("-k", 0) == 0 && a.rfind("--", 0) != 0) {
            o.min_k = parse_u64(short_value('k'), 1, KMAX_MAX, "kmin");
        } else if (is_long("--kmin")) {
            o.min_k = parse_u64(option_value(i, argc, argv, a), 1, KMAX_MAX, "kmin");
        } else if (a.rfind("-K", 0) == 0 && a.rfind("--", 0) != 0) {
            o.max_k = parse_u64(short_value('K'), 1, KMAX_MAX, "kmax");
        } else if (is_long("--kmax")) {
            o.max_k = parse_u64(option_value(i, argc, argv, a), 1, KMAX_MAX, "kmax");
        } else if (a.rfind("-b", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = short_value('b');
            if (has_factorial_or_primorial_marker(v)) fail_moved_to_gfppsv("-b " + v);
            o.base = static_cast<uint32_t>(parse_u64(v, 2, BMAX_MAX, "base"));
        } else if (is_long("--base")) {
            std::string v = option_value(i, argc, argv, a);
            if (has_factorial_or_primorial_marker(v)) fail_moved_to_gfppsv("--base " + v);
            o.base = static_cast<uint32_t>(parse_u64(v, 2, BMAX_MAX, "base"));
        } else if (a.rfind("-n", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = short_value('n');
            if (has_factorial_or_primorial_marker(v)) fail_moved_to_gfppsv("-n " + v);
            o.n = static_cast<uint32_t>(parse_u64(v, 1, NMAX_MAX, "n"));
        } else if (is_long("--n") || is_long("--exp")) {
            std::string v = option_value(i, argc, argv, a);
            if (has_factorial_or_primorial_marker(v)) fail_moved_to_gfppsv(a + " " + v);
            o.n = static_cast<uint32_t>(parse_u64(v, 1, NMAX_MAX, "n"));
        } else if (a.rfind("-t", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = trim(short_value('t'));
            std::string vl = v;
            for (char& ch : vl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (vl == "2" || vl == "3" || vl == "primorial" || vl == "factorial" || has_factorial_or_primorial_marker(v))
                fail_moved_to_gfppsv("-t " + v);
            if (vl != "1" && vl != "bn")
                fail("termtype must be 1 (k*b^n+/-1); factorial/primorial sieving has moved to GFPPSV");
        } else if (is_long("--termtype")) {
            std::string v = trim(option_value(i, argc, argv, a));
            std::string vl = v;
            for (char& ch : vl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (vl == "2" || vl == "3" || vl == "primorial" || vl == "factorial" || has_factorial_or_primorial_marker(v))
                fail_moved_to_gfppsv("--termtype " + v);
            if (vl != "1" && vl != "bn")
                fail("termtype must be 1 (k*b^n+/-1); factorial/primorial sieving has moved to GFPPSV");
        } else if (is_long("--family")) {
            std::string v = (a.find('=') != std::string::npos || i + 1 < argc) ? option_value(i, argc, argv, a) : std::string{};
            fail_moved_to_gfppsv("--family " + v);
        } else if (a.rfind("-f", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = short_value('f');
            if (v == "A") o.format = FileFormat::ABC;
            else if (v == "D") o.format = FileFormat::ABCD;
            else if (v == "N") o.format = FileFormat::NewPGen;
            else fail("format must be A, D, or N");
        } else if (is_long("--format")) {
            std::string v = option_value(i, argc, argv, a);
            if (v == "A") o.format = FileFormat::ABC;
            else if (v == "D") o.format = FileFormat::ABCD;
            else if (v == "N") o.format = FileFormat::NewPGen;
            else fail("format must be A, D, or N");
        } else if (a.rfind("-p", 0) == 0 && a.rfind("--", 0) != 0) {
            o.min_prime = parse_u64(short_value('p'), 1, PMAX_MAX, "pmin");
            o.min_prime_explicit = true;
        } else if (is_long("--pmin")) {
            o.min_prime = parse_u64(option_value(i, argc, argv, a), 1, PMAX_MAX, "pmin");
            o.min_prime_explicit = true;
        } else if (a.rfind("-P", 0) == 0 && a.rfind("--", 0) != 0) {
            o.max_prime = parse_u64(short_value('P'), 2, PMAX_MAX, "pmax");
            o.max_prime_explicit = true;
        } else if (is_long("--pmax")) {
            o.max_prime = parse_u64(option_value(i, argc, argv, a), 2, PMAX_MAX, "pmax");
            o.max_prime_explicit = true;
        } else if (a.rfind("-w", 0) == 0 && a.rfind("--", 0) != 0) {
            o.batch_primes = parse_u64(short_value('w'), 1024, UINT64_C(1) << 30, "worksize");
        } else if (is_long("--worksize") || is_long("--batch-primes")) {
            o.batch_primes = parse_u64(option_value(i, argc, argv, a), 1024, UINT64_C(1) << 30, "batch-primes");
        } else if (a.rfind("-i", 0) == 0 && a.rfind("--", 0) != 0) {
            o.input_terms = short_value('i');
        } else if (is_long("--inputterms")) {
            o.input_terms = option_value(i, argc, argv, a);
        } else if (a.rfind("-o", 0) == 0 && a.rfind("--", 0) != 0) {
            o.output_terms = short_value('o');
        } else if (is_long("--outputterms")) {
            o.output_terms = option_value(i, argc, argv, a);
        } else if (a.rfind("-I", 0) == 0 && a.rfind("--", 0) != 0) {
            o.input_factors = short_value('I');
        } else if (is_long("--inputfactors")) {
            o.input_factors = option_value(i, argc, argv, a);
        } else if (a.rfind("-O", 0) == 0 && a.rfind("--", 0) != 0) {
            o.output_factors = short_value('O');
        } else if (is_long("--outputfactors")) {
            o.output_factors = option_value(i, argc, argv, a);
        } else if (is_long("--device")) {
            o.device = parse_int(option_value(i, argc, argv, a), 0, 255, "device");
        } else if (is_long("--threads")) {
            o.threads = parse_int(option_value(i, argc, argv, a), 32, 1024, "threads");
        } else if (is_long("--blocks") || is_long("--gpuworkgroups")) {
            o.blocks = parse_int(option_value(i, argc, argv, a), 0, 1000000, "blocks");
        } else if (is_long("--cpu-small-prime")) {
            o.cpu_small_prime = parse_u64(option_value(i, argc, argv, a), 0, PMAX_MAX, "cpu-small-prime");
        } else if (is_long("--segment-mib")) {
            o.segment_mib = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 1, 2048, "segment-mib"));
        } else if (is_long("--mr-switch-sqrt")) {
            o.mr_switch_sqrt = parse_u64(option_value(i, argc, argv, a), 1000, UINT32_MAX, "mr-switch-sqrt");
        } else if (is_long("--prime-generator")) {
            std::string v = option_value(i, argc, argv, a);
            if (v == "auto") o.prime_mode = PrimeMode::Auto;
            else if (v == "gpu") o.prime_mode = PrimeMode::Gpu;
            else if (v == "primesieve" || v == "ps") o.prime_mode = PrimeMode::PrimeSieve;
            else if (v == "segmented") o.prime_mode = PrimeMode::Segmented;
            else if (v == "mr") o.prime_mode = PrimeMode::MillerRabin;
            else fail("prime-generator must be auto, gpu, primesieve, segmented, or mr");
        } else if (is_long("--prime-copy")) {
            const auto value = option_value(i, argc, argv, a);
            if (value != "bulk" && value != "scalar") fail("prime-copy must be bulk or scalar");
            bulk_prime_copy = value == "bulk";
        } else if (is_long("--prime-prefetch")) {
            o.prime_prefetch = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 1, 64, "prime-prefetch"));
        } else if (is_long("--prime-region-batches")) {
            o.prime_region_batches = static_cast<uint32_t>(parse_u64(
                option_value(i, argc, argv, a), 1, 256, "prime-region-batches"));
        } else if (is_long("--cuda-streams")) {
            o.cuda_streams = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 1, 4, "cuda-streams"));
        } else if (is_long("--prime-threads")) {
            o.prime_threads = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 0, 64, "prime-threads"));
        } else if (a == "--workers" || a.rfind("--workers=", 0) == 0) {
            // In this CUDA build the GPU performs the modular sieve, so the
            // mtsieve worker count maps to libprimesieve iterators or built-in
            // prime-generator workers.
            o.prime_threads = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 0, 64, "workers"));
        } else if (is_long("--progress-seconds") || is_long("--report-seconds")) {
            o.progress_seconds = static_cast<uint32_t>(parse_u64(
                option_value(i, argc, argv, a), 1, 86400, "progress-seconds"));
        } else if (is_long("--max-factor-seconds") || is_long("--max-no-factor-seconds")) {
            o.max_factor_seconds = parse_positive_double(
                option_value(i, argc, argv, a), "max-factor-seconds");
            o.max_factor_seconds_explicit = true;
        } else if (is_long("--max-average-factor-seconds") ||
                   is_long("--max-average-seconds-per-factor") ||
                   is_long("--spftarget")) {
            o.max_average_factor_seconds = parse_positive_double(
                option_value(i, argc, argv, a), "max-average-factor-seconds");
            o.max_average_factor_seconds_explicit = true;
        } else if (a.rfind("-5", 0) == 0 && a.rfind("--", 0) != 0) {
            o.max_average_factor_seconds = parse_positive_double(
                short_value('5'), "max-average-factor-seconds");
            o.max_average_factor_seconds_explicit = true;
        } else if (is_long("--efficiency-window-minutes") ||
                   is_long("--minutesforspf")) {
            o.efficiency_window_minutes = parse_positive_double(
                option_value(i, argc, argv, a), "efficiency-window-minutes");
            o.efficiency_window_minutes_explicit = true;
        } else if (a.rfind("-6", 0) == 0 && a.rfind("--", 0) != 0) {
            o.efficiency_window_minutes = parse_positive_double(
                short_value('6'), "efficiency-window-minutes");
            o.efficiency_window_minutes_explicit = true;
        } else if (a.rfind("-W", 0) == 0 && a.rfind("--", 0) != 0) {
            (void)short_value('W'); // accepted for command-line compatibility
        } else if (a.rfind("-4", 0) == 0 && a.rfind("--", 0) != 0) {
            o.max_factor_seconds = parse_positive_double(
                short_value('4'), "max-factor-seconds");
            o.max_factor_seconds_explicit = true;
        } else if (is_long("--fpstarget")) {
            (void)option_value(i, argc, argv, a);
        } else {
            if (has_factorial_or_primorial_marker(a))
                fail_moved_to_gfppsv("argument: " + a);
            fail("Unknown option: " + a);
        }
    }

    if (o.threads % 32 != 0) fail("--threads must be a multiple of 32");

    const int efficiency_values =
        static_cast<int>(o.max_factor_seconds_explicit) +
        static_cast<int>(o.max_average_factor_seconds_explicit) +
        static_cast<int>(o.efficiency_window_minutes_explicit);
    if (efficiency_values != 0 && efficiency_values != 3) {
        fail("Lowest acceptable efficiency requires all three options: "
             "--max-factor-seconds, --max-average-factor-seconds, and "
             "--efficiency-window-minutes");
    }
    if (efficiency_values == 3) {
        o.efficiency_enabled = true;
        // Efficiency-terminated runs have no user pmax. Keep the exact 64-bit
        // arithmetic guard instead of silently widening the supported range.
        o.max_prime = PMAX_MAX;
        o.max_prime_explicit = true;
    }
}

static void print_help() {
    std::cout
        << "GPRSV_K v" << APP_VERSION << "\n"
        << "GPU sieve dedicated to k*b^n+/-1.\n"
        << "Note: factorial (k*n!+/-1) and primorial (k*n#+/-1) sieving has moved to GFPPSV.\n\n"
        << "Core mtsieve-compatible options:\n"
        << "  -k, --kmin K              minimum k\n"
        << "  -K, --kmax K              maximum k\n"
        << "  -b, --base B              base for b^n\n"
        << "  -n, --exp N               exponent n\n"
        << "  -t, --termtype 1          1=b^n (optional; 2/3 moved to GFPPSV)\n"
        << "  -f, --format {A|D|N}      ABC, ABCD, or NewPGen\n"
        << "  -s, --independent         sieve +1 and -1 independently\n"
        << "  -r, --remove              remove k divisible by base\n"
        << "  -p, --pmin P0             test primes p > P0\n"
        << "  -P, --pmax P1             test primes p <= P1 (e.g. 1e15)\n"
        << "  -i, --inputterms FILE     resume from ABC/ABCD/NewPGen file\n"
        << "  -o, --outputterms FILE    write remaining candidates\n"
        << "  -I, --inputfactors FILE   apply existing 'p | term' factors\n"
        << "  -O, --outputfactors FILE  append newly found factors\n"
        << "  -A, --applyandexit        apply -I and write output without sieving\n\n"
        << "CUDA options:\n"
        << "      --device D             CUDA device index (default 0)\n"
        << "      --threads T            threads per block (default 256)\n"
        << "      --blocks B             resident/grid blocks; 0=exact-wave occupancy\n"
        << "  -w, --batch-primes N       primes copied per launch (default 1048576)\n"
        << "      --cpu-small-prime P    CPU handles p <= P (default 100000)\n"
        << "      --prime-generator M    auto, gpu, primesieve, segmented, or mr\n"
        << "      --prime-copy M         bulk or scalar (default bulk)\n"
        << "      --prime-prefetch N     queued pinned batch views (default 16)\n"
        << "      --prime-threads N      libprimesieve iterators / built-in workers; 0=auto\n"
        << "      --prime-region-batches N  batches per libprimesieve initialization (default 4)\n"
        << "      --cuda-streams N       pinned CUDA streams/buffers, 1-4 (default 3)\n"
        << "      --progress-seconds N   full progress/ETA line interval (default 60)\n"
        << "      --segment-mib M        MiB per built-in worker segment (default 8)\n"
        << "      --verify               verify every reported factor on CPU\n"
        << "      --selftest             run GPU b^n + BPSW arithmetic selftest\n"
        << "      --engine-info          print version and compiled engine capabilities\n"
        << "      --version              print version string\n"
        << "      --quiet                reduce progress output\n\n"
        << "Lowest acceptable efficiency (supply all three):\n"
        << "  -4, --max-factor-seconds S stop after S seconds with no newly removed term\n"
        << "  -5, --max-average-factor-seconds S\n"
        << "      --spftarget S         stop when rolling seconds/new removal exceeds S\n"
        << "  -6, --efficiency-window-minutes M\n"
        << "      --minutesforspf M      rolling window; average check starts after M minutes\n"
        << "  Limits are evaluated after completed batches; already submitted CUDA batches are drained.\n"
        << "  Enabling this system forces pmax to " << PMAX_MAX << " (2^62-1).\n";
}

// ------------------------- bit set helpers -------------------------

static uint64_t words_for_bits(uint64_t bits) { return (bits + 31) >> 5; }

static bool bit_test(const std::vector<uint32_t>& bits, uint64_t idx) {
    return (bits[static_cast<size_t>(idx >> 5)] >> (idx & 31)) & 1U;
}

static bool bit_clear(std::vector<uint32_t>& bits, uint64_t idx) {
    uint32_t& w = bits[static_cast<size_t>(idx >> 5)];
    uint32_t mask = UINT32_C(1) << (idx & 31);
    bool was = (w & mask) != 0;
    w &= ~mask;
    return was;
}

static void bit_set(std::vector<uint32_t>& bits, uint64_t idx) {
    bits[static_cast<size_t>(idx >> 5)] |= UINT32_C(1) << (idx & 31);
}

static void fill_bits(std::vector<uint32_t>& bits, uint64_t count, bool value) {
    bits.assign(static_cast<size_t>(words_for_bits(count)), value ? UINT32_MAX : 0U);
    if (value && (count & 31)) {
        bits.back() &= (UINT32_C(1) << (count & 31)) - 1U;
    }
}

static uint64_t count_bits(const std::vector<uint32_t>& bits) {
    uint64_t n = 0;
    for (uint32_t x : bits) {
#if defined(_MSC_VER)
        n += static_cast<uint64_t>(__popcnt(x));
#else
        n += static_cast<uint64_t>(__builtin_popcount(x));
#endif
    }
    return n;
}

static uint64_t active_terms(const Problem& p) {
    if (p.opt.only_twins) return count_bits(p.twin_bits);
    return count_bits(p.minus_bits) + count_bits(p.plus_bits);
}

static bool k_to_index(const Problem& p, uint64_t k, uint64_t& idx) {
    if (k < p.opt.min_k || k > p.opt.max_k) return false;
    uint64_t d = k - p.opt.min_k;
    if (d % p.stride != 0) return false;
    idx = d / p.stride;
    return idx < p.candidate_count;
}

static uint64_t index_to_k(const Problem& p, uint64_t idx) {
    return p.opt.min_k + idx * p.stride;
}

// ------------------------- exact host modular arithmetic -------------------------

[[maybe_unused]] static uint64_t add_mod_host(uint64_t a, uint64_t b, uint64_t m) {
    return (a >= m - b) ? (a - (m - b)) : (a + b);
}

static uint64_t mul_mod_host(uint64_t a, uint64_t b, uint64_t m) {
#if defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    if (hi >= m) hi %= m;
    uint64_t rem = 0;
    (void)_udiv128(hi, lo, m, &rem);
    return rem;
#elif defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
#else
    uint64_t r = 0;
    a %= m;
    while (b) {
        if (b & 1) r = add_mod_host(r, a, m);
        b >>= 1;
        if (b) a = add_mod_host(a, a, m);
    }
    return r;
#endif
}

static uint64_t pow_mod_host(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mul_mod_host(r, a, m);
        e >>= 1;
        if (e) a = mul_mod_host(a, a, m);
    }
    return r;
}

static uint64_t inverse_mod_host(uint64_t a, uint64_t p) {
    // p is prime in all sieve uses. Fermat avoids signed-coefficient overflow.
    if (a % p == 0) return 0;
    return pow_mod_host(a, p - 2, p);
}

static uint64_t multiplier_mod_host(const Problem& pr, uint64_t p) {
    return pow_mod_host(pr.opt.base, pr.opt.n, p);
}

static bool factor_is_valid(const Problem& pr, uint64_t factor, uint64_t k, int c) {
    if (factor < 2) return false;
    uint64_t b = multiplier_mod_host(pr, factor);
    uint64_t r = mul_mod_host(k % factor, b, factor);
    if (c > 0) r = (r + 1 == factor) ? 0 : r + 1;
    else r = (r == 0) ? factor - 1 : r - 1;
    return r == 0;
}

// ------------------------- primality and prime streams -------------------------

static uint64_t isqrt_u64(uint64_t x) {
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<long double>(x)));
    while (r > 0 && r > x / r) --r;
    while (r + 1 <= x / (r + 1)) ++r;
    return r;
}

static bool is_prime_mr(uint64_t n) {
    if (n < 2) return false;
    static constexpr uint32_t small_primes[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (uint32_t p : small_primes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    unsigned s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    static constexpr uint64_t bases[] = {
        2, 325, 9375, 28178, 450775, 9780504, 1795265022
    };
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod_host(a % n, d, n);
        if (x == 1 || x == n - 1) continue;
        bool witness = true;
        for (unsigned r = 1; r < s; ++r) {
            x = mul_mod_host(x, x, n);
            if (x == n - 1) { witness = false; break; }
        }
        if (witness) return false;
    }
    return true;
}

static std::vector<uint32_t> simple_primes_upto(uint32_t limit) {
    if (limit < 2) return {};
    std::vector<bool> composite(static_cast<size_t>(limit) + 1, false);
    for (uint64_t p = 2; p * p <= limit; ++p)
        if (!composite[static_cast<size_t>(p)])
            for (uint64_t j = p * p; j <= limit; j += p)
                composite[static_cast<size_t>(j)] = true;
    std::vector<uint32_t> primes;
    for (uint32_t i = 2; i <= limit; ++i)
        if (!composite[i]) primes.push_back(i);
    return primes;
}

static std::vector<uint32_t> segmented_base_primes(uint32_t limit, uint32_t segment_mib) {
    if (limit <= 10000000U) return simple_primes_upto(limit);
    uint32_t root = static_cast<uint32_t>(isqrt_u64(limit));
    std::vector<uint32_t> small_primes = simple_primes_upto(root);
    std::vector<uint32_t> out;
    if (limit >= 2) out.push_back(2);

    uint64_t odd_slots = std::max<uint64_t>(UINT64_C(1) << 20,
        static_cast<uint64_t>(segment_mib) * 1024 * 1024);
    uint64_t low = 3;
    while (low <= limit) {
        if ((low & 1) == 0) ++low;
        uint64_t high = std::min<uint64_t>(limit, low + 2 * odd_slots - 2);
        if ((high & 1) == 0) --high;
        size_t count = static_cast<size_t>((high - low) / 2 + 1);
        std::vector<uint8_t> composite(count, 0);
        for (uint32_t p : small_primes) {
            if (p == 2) continue;
            uint64_t pp = static_cast<uint64_t>(p) * p;
            if (pp > high) break;
            uint64_t start = std::max<uint64_t>(pp, ((low + p - 1) / p) * p);
            if ((start & 1) == 0) start += p;
            for (uint64_t j = start; j <= high; j += 2ULL * p)
                composite[static_cast<size_t>((j - low) / 2)] = 1;
        }
        for (size_t i = 0; i < count; ++i)
            if (!composite[i]) out.push_back(static_cast<uint32_t>(low + 2ULL * i));
        low = high + 2;
    }
    return out;
}

// Optional runtime bridge to the same highly optimized primesieve iterator used
// by mtsieve.  It is loaded dynamically so GPRSV remains one .cu source file
// and still compiles without primesieve headers or link flags.
struct PrimeSieveIteratorAbi {
    size_t i;
    size_t size;
    uint64_t start;
    uint64_t stop_hint;
    uint64_t* primes;
    void* memory;
    int is_error;
};

class PrimeSieveRuntime {
public:
    using InitFn = void (*)(PrimeSieveIteratorAbi*);
    using FreeFn = void (*)(PrimeSieveIteratorAbi*);
    using JumpFn = void (*)(PrimeSieveIteratorAbi*, uint64_t, uint64_t);
    using GenerateFn = void (*)(PrimeSieveIteratorAbi*);

    PrimeSieveRuntime() { load(); }
    PrimeSieveRuntime(const PrimeSieveRuntime&) = delete;
    PrimeSieveRuntime& operator=(const PrimeSieveRuntime&) = delete;
    ~PrimeSieveRuntime() { close(); }

    bool available() const {
        return handle_ && init_ && free_ && generate_ && (jump_ || skip_);
    }

    const std::string& loaded_name() const { return loaded_name_; }
    const std::string& error_text() const { return error_text_; }

    void init_empty_iterator(PrimeSieveIteratorAbi* it) const {
        std::memset(it, 0, sizeof(*it));
        init_(it);
    }

    void jump_iterator(PrimeSieveIteratorAbi* it, uint64_t pmin, uint64_t pmax) const {
        if (jump_) {
            // jump_to() includes its start value; pmin is exclusive.
            jump_(it, pmin + 1, pmax);
        } else {
            // Older primesieve versions provide skipto(), which excludes start.
            skip_(it, pmin, pmax);
        }
    }

    void init_iterator(PrimeSieveIteratorAbi* it, uint64_t pmin, uint64_t pmax) const {
        init_empty_iterator(it);
        jump_iterator(it, pmin, pmax);
    }

    void free_iterator(PrimeSieveIteratorAbi* it) const { free_(it); }

    uint64_t next_prime(PrimeSieveIteratorAbi* it) const {
        ++it->i;
        if (it->i >= it->size) generate_(it);
        if (it->is_error || !it->primes || it->i >= it->size)
            fail("libprimesieve iterator failed while generating primes");
        return it->primes[it->i];
    }

    std::pair<const uint64_t*, size_t> next_span(PrimeSieveIteratorAbi* it) const {
        ++it->i;
        if (it->i >= it->size) generate_(it);
        if (it->is_error || !it->primes || it->i >= it->size)
            fail("libprimesieve span generation failed");
        const auto* begin = it->primes + it->i;
        const size_t count = it->size - it->i;
        it->i = it->size - 1;
        return {begin, count};
    }

private:
#if defined(_WIN32)
    using Handle = HMODULE;
#else
    using Handle = void*;
#endif

    template <typename T>
    T symbol(const char* name) {
#if defined(_WIN32)
        return reinterpret_cast<T>(GetProcAddress(handle_, name));
#else
        return reinterpret_cast<T>(dlsym(handle_, name));
#endif
    }

#if defined(_WIN32)
static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring w(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), needed);
    return w;
}
static std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string s(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), needed, nullptr, nullptr);
    return s;
}
#endif

    bool try_load(const std::string& name) {
#if defined(_WIN32)
        const std::wstring wname = utf8_to_wide(name);
        handle_ = LoadLibraryW(wname.c_str());
#else
        dlerror();
        handle_ = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        if (!handle_) {
            // Preserve a useful ABI rejection rather than replacing it with
            // an error for an optional library name that simply is absent.
            if (error_text_.empty()) error_text_ = name + " could not be loaded";
            return false;
        }
        using VersionFn = const char* (*)();
        auto version_fn = symbol<VersionFn>("primesieve_version");
        const char* version = version_fn ? version_fn() : nullptr;
        if (!version || std::string(version).rfind("12.", 0) != 0) {
            error_text_ = name + " has incompatible iterator ABI (version " +
                          (version ? version : "unknown") + "); expected primesieve 12.x";
            close();
            return false;
        }
        init_ = symbol<InitFn>("primesieve_init");
        free_ = symbol<FreeFn>("primesieve_free_iterator");
        jump_ = symbol<JumpFn>("primesieve_jump_to");
        skip_ = symbol<JumpFn>("primesieve_skipto");
        generate_ = symbol<GenerateFn>("primesieve_generate_next_primes");
        if (!available()) {
            error_text_ = name + " is missing the primesieve 12.x iterator API";
            close();
            return false;
        }
        loaded_name_ = name + " (v" + version + ")";
        error_text_.clear();
        return true;
    }

    void load() {
#if defined(__linux__)
        // Resolve relative to the ELF, not the current working directory or
        // the login shell's environment. Prefer our verified compatibility
        // library even when Conda or system packages provide another version.
        char executable[4096];
        const auto length = readlink("/proc/self/exe", executable, sizeof(executable));
        if (length > 0 && static_cast<size_t>(length) < sizeof(executable)) {
            const std::string path(executable, static_cast<size_t>(length));
            const auto slash = path.rfind('/');
            if (slash != std::string::npos) {
                const auto bundled = path.substr(0, slash) + "/lib/libprimesieve.so.12";
                if (access(bundled.c_str(), F_OK) == 0) {
                    if (!try_load(bundled)) fail("Bundled primesieve library: " + error_text_);
                    return;
                }
            }
        }
#endif
#if defined(_WIN32)
        std::vector<wchar_t> exe_buf(32768);
        DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
        if (exe_len > 0 && exe_len < exe_buf.size()) {
            std::filesystem::path exe_dir = std::filesystem::path(std::wstring(exe_buf.data(), exe_len)).parent_path();
            for (const auto& cand : {exe_dir / "primesieve.dll", exe_dir / "lib" / "primesieve.dll"}) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(cand, ec)) {
                    if (try_load(wide_to_utf8(cand.wstring()))) return;
                }
            }
        }
        const char* names[] = {"primesieve.dll", "libprimesieve.dll"};
#elif defined(__APPLE__)
        const char* names[] = {"libprimesieve.12.dylib", "libprimesieve.dylib"};
#else
        const char* names[] = {"libprimesieve.so.12", "libprimesieve.so"};
#endif
        for (const char* name : names) if (try_load(name)) return;
    }

    void close() {
        if (handle_) {
#if defined(_WIN32)
            FreeLibrary(handle_);
#else
            dlclose(handle_);
#endif
        }
        handle_ = nullptr;
        init_ = nullptr;
        free_ = nullptr;
        jump_ = nullptr;
        skip_ = nullptr;
        generate_ = nullptr;
    }

    Handle handle_ = nullptr;
    InitFn init_ = nullptr;
    FreeFn free_ = nullptr;
    JumpFn jump_ = nullptr;
    JumpFn skip_ = nullptr;
    GenerateFn generate_ = nullptr;
    std::string loaded_name_;
    std::string error_text_;
};


static constexpr uint32_t HOST_COMPACT_CHUNK_SHIFT = 7u;
static constexpr size_t   HOST_COMPACT_CHUNK_SIZE  = static_cast<size_t>(1u) << HOST_COMPACT_CHUNK_SHIFT; // 128

struct PrimeBatch {
    std::shared_ptr<void> owner;
    const uint64_t* data = nullptr;       // non-compact: raw primes; compact: chunk bases (1 per 128 primes)
    const uint16_t* half_offs = nullptr;  // compact only: (p - base) >> 1
    size_t count = 0;
    size_t chunk_count = 0;
    uint64_t first_prime = 0;
    uint64_t last_prime = 0;
    bool pinned = false;
    bool compact16 = false;

    void clear() {
        owner.reset();
        data = nullptr;
        half_offs = nullptr;
        count = 0;
        chunk_count = 0;
        first_prime = 0;
        last_prime = 0;
        pinned = false;
        compact16 = false;
    }
    bool empty() const { return count == 0; }
    uint64_t first() const {
        if (empty()) fail("Internal empty prime batch");
        return compact16 ? first_prime : data[0];
    }
    uint64_t last() const {
        if (empty()) fail("Internal empty prime batch");
        return compact16 ? last_prime : data[count - 1];
    }
};

struct PinnedPrimeRegion {
    uint64_t* ptr = nullptr;
    size_t capacity = 0;
    uint16_t* c_offs = nullptr;
    size_t c_capacity = 0;
    uint64_t* c_bases = nullptr;
    size_t c_base_capacity = 0;
    size_t count = 0;
    size_t c_chunks = 0;
    uint64_t first_p = 0;
    uint64_t last_p = 0;
    bool compact16 = false;

    PinnedPrimeRegion() = default;
    PinnedPrimeRegion(const PinnedPrimeRegion&) = delete;
    PinnedPrimeRegion& operator=(const PinnedPrimeRegion&) = delete;
    ~PinnedPrimeRegion() {
        if (ptr) cudaFreeHost(ptr);
        if (c_offs) cudaFreeHost(c_offs);
        if (c_bases) cudaFreeHost(c_bases);
    }
};

class PinnedPrimeRegionPool : public std::enable_shared_from_this<PinnedPrimeRegionPool> {
public:
    PinnedPrimeRegionPool(size_t max_buffers, size_t initial_capacity)
        : max_buffers_(std::max<size_t>(1, max_buffers)),
          initial_capacity_(std::max<size_t>(1024, initial_capacity)) {}

    PinnedPrimeRegionPool(const PinnedPrimeRegionPool&) = delete;
    PinnedPrimeRegionPool& operator=(const PinnedPrimeRegionPool&) = delete;

    std::shared_ptr<PinnedPrimeRegion> acquire() {
        std::unique_ptr<PinnedPrimeRegion> region;
        bool create_new = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] {
                return stopped_ || !free_.empty() || created_ < max_buffers_;
            });
            if (stopped_) return {};
            if (!free_.empty()) {
                region = std::move(free_.back());
                free_.pop_back();
            } else {
                ++created_;
                create_new = true;
            }
        }

        if (create_new) {
            try {
                region = std::make_unique<PinnedPrimeRegion>();
                allocate_initial(*region);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    --created_;
                }
                cv_.notify_one();
                throw;
            }
        }

        region->count = 0;
        region->c_chunks = 0;
        region->first_p = 0;
        region->last_p = 0;
        region->compact16 = false;
        PinnedPrimeRegion* raw = region.release();
        auto self = shared_from_this();
        return std::shared_ptr<PinnedPrimeRegion>(
            raw, [self](PinnedPrimeRegion* p) {
                self->release(std::unique_ptr<PinnedPrimeRegion>(p));
            });
    }

    void grow(PinnedPrimeRegion& region, size_t needed) {
        if (needed <= region.capacity) return;
        size_t grown = region.capacity ? (region.capacity + region.capacity / 2 + 4096) : std::max<size_t>(initial_capacity_, needed);
        if (grown < needed) grown = needed;
        if (grown > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
            fail("Pinned prime-region capacity overflow");

        uint64_t* replacement = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&replacement),
                                 grown * sizeof(uint64_t),
                                 cudaHostAllocPortable));
        if (region.ptr && region.count) std::memcpy(replacement, region.ptr, region.count * sizeof(uint64_t));
        if (region.ptr) CUDA_CHECK(cudaFreeHost(region.ptr));
        size_t old_capacity = region.capacity;
        region.ptr = replacement;
        region.capacity = grown;

        {
            std::lock_guard<std::mutex> lock(mu_);
            allocated_bytes_ += (grown - old_capacity) * sizeof(uint64_t);
            if (old_capacity != 0) ++growths_;
        }
    }

    void grow_compact(PinnedPrimeRegion& region, size_t needed) {
        if (needed <= region.c_capacity) return;
        size_t grown = region.c_capacity ? (region.c_capacity + region.c_capacity / 2 + 4096) : std::max<size_t>(initial_capacity_, needed);
        if (grown < needed) grown = needed;
        grown = (grown + HOST_COMPACT_CHUNK_SIZE - 1) & ~(HOST_COMPACT_CHUNK_SIZE - 1);
        const size_t new_bases = grown >> HOST_COMPACT_CHUNK_SHIFT;

        uint16_t* rep_offs = nullptr;
        uint64_t* rep_bases = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&rep_offs),
                                 grown * sizeof(uint16_t),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&rep_bases),
                                 new_bases * sizeof(uint64_t),
                                 cudaHostAllocPortable));
        if (region.c_offs && region.count) std::memcpy(rep_offs, region.c_offs, region.count * sizeof(uint16_t));
        if (region.c_bases && region.c_chunks) std::memcpy(rep_bases, region.c_bases, region.c_chunks * sizeof(uint64_t));
        if (region.c_offs) CUDA_CHECK(cudaFreeHost(region.c_offs));
        if (region.c_bases) CUDA_CHECK(cudaFreeHost(region.c_bases));
        const size_t old_bytes = region.c_capacity * sizeof(uint16_t) + region.c_base_capacity * sizeof(uint64_t);
        const size_t new_bytes = grown * sizeof(uint16_t) + new_bases * sizeof(uint64_t);
        const bool was_init = (region.c_capacity != 0);
        region.c_offs = rep_offs;
        region.c_capacity = grown;
        region.c_bases = rep_bases;
        region.c_base_capacity = new_bases;

        {
            std::lock_guard<std::mutex> lock(mu_);
            allocated_bytes_ += (new_bytes - old_bytes);
            if (was_init) ++growths_;
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    size_t created() const {
        std::lock_guard<std::mutex> lock(mu_);
        return created_;
    }
    size_t allocated_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return allocated_bytes_;
    }
    size_t growths() const {
        std::lock_guard<std::mutex> lock(mu_);
        return growths_;
    }
    size_t max_buffers() const { return max_buffers_; }
    size_t initial_capacity() const { return initial_capacity_; }

private:
    void allocate_initial(PinnedPrimeRegion& region) {
        const size_t cap = (initial_capacity_ + HOST_COMPACT_CHUNK_SIZE - 1) & ~(HOST_COMPACT_CHUNK_SIZE - 1);
        const size_t bases = cap >> HOST_COMPACT_CHUNK_SHIFT;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&region.c_offs),
                                 cap * sizeof(uint16_t),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&region.c_bases),
                                 bases * sizeof(uint64_t),
                                 cudaHostAllocPortable));
        region.c_capacity = cap;
        region.c_base_capacity = bases;
        {
            std::lock_guard<std::mutex> lock(mu_);
            allocated_bytes_ += cap * sizeof(uint16_t) + bases * sizeof(uint64_t);
        }
    }

    void release(std::unique_ptr<PinnedPrimeRegion> region) {
        region->count = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!stopped_) {
                free_.push_back(std::move(region));
                cv_.notify_one();
                return;
            }
        }
        // If the pool is stopping, destroy outside the mutex.
    }

    const size_t max_buffers_;
    const size_t initial_capacity_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<PinnedPrimeRegion>> free_;
    size_t created_ = 0;
    size_t allocated_bytes_ = 0;
    size_t growths_ = 0;
    bool stopped_ = false;
};

class PrimeStream {
public:
    PrimeStream(uint64_t pmin, uint64_t pmax, uint64_t batch_size,
                PrimeMode requested, uint64_t mr_switch_sqrt, uint32_t segment_mib,
                uint32_t requested_prime_threads, uint32_t prime_region_batches,
                uint32_t prime_prefetch, uint32_t cuda_streams,
                bool quiet, int cuda_device = 0, uint64_t cpu_small_prime = 100000ULL)
        : pmin_(pmin), pmax_(pmax),
          batch_size_((batch_size + HOST_COMPACT_CHUNK_SIZE - 1) & ~(HOST_COMPACT_CHUNK_SIZE - 1)),
          segment_mib_(segment_mib),
          ps_region_batches_(std::max<uint32_t>(1, prime_region_batches)),
          prime_prefetch_(std::max<uint32_t>(1, prime_prefetch)),
          cuda_streams_(std::max<uint32_t>(1, cuda_streams)),
          quiet_(quiet), cuda_device_(cuda_device), cpu_small_prime_(cpu_small_prime) {
        uint64_t root = isqrt_u64(pmax_);
        unsigned hardware_threads = std::thread::hardware_concurrency();
        if (hardware_threads == 0) hardware_threads = 1;

        if (requested == PrimeMode::Auto || requested == PrimeMode::PrimeSieve) {
            ps_ = std::make_unique<PrimeSieveRuntime>();
            if (ps_->available()) {
                mode_ = PrimeMode::PrimeSieve;
                if (requested_prime_threads == 0) {
                    uint32_t half = hardware_threads >= 4
                        ? static_cast<uint32_t>(hardware_threads / 2)
                        : static_cast<uint32_t>(hardware_threads);
                    prime_threads_ = std::max<uint32_t>(1, std::min<uint32_t>(16, half));
                } else {
                    prime_threads_ = requested_prime_threads;
                }
                ps_assign_low_ = pmin_ + 1;

                // Small slack above prime_threads_ avoids straggler HoL stalls without NUMA bloat.
                ps_max_outstanding_regions_ = std::max<size_t>(2, prime_threads_) + 2;
                size_t queued_regions =
                    (static_cast<size_t>(prime_prefetch_) + ps_region_batches_ - 1) /
                    ps_region_batches_;
                size_t max_pinned_regions = ps_max_outstanding_regions_ +
                    queued_regions + static_cast<size_t>(cuda_streams_) + 1;

                const uint64_t eff_batch = std::max<uint64_t>(UINT64_C(65536), batch_size_);
                long double cap_ld =
                    static_cast<long double>(eff_batch) *
                    static_cast<long double>(ps_region_batches_) +
                    static_cast<long double>(eff_batch) +
                    65536.0L;
                if (cap_ld > static_cast<long double>(std::numeric_limits<size_t>::max()))
                    fail("Pinned prime-region capacity is too large");
                size_t initial_capacity = static_cast<size_t>(cap_ld);
                ps_pinned_pool_ = std::make_shared<PinnedPrimeRegionPool>(
                    max_pinned_regions, initial_capacity);
                start_primesieve_workers();
                return;
            }
            if (requested == PrimeMode::PrimeSieve) {
                fail("--prime-generator primesieve requested, but libprimesieve could not be loaded: " +
                     ps_->error_text() +
                     ". Place libprimesieve.so.12 (primesieve 12.x) in ./lib/ or library path.");
            }
            if (!quiet_) {
                std::cout << "libprimesieve not found; using the slower built-in generator. "
                          << "Place libprimesieve 12.x in ./lib/ to match mtsieve prime generation speed.\n";
            }
            ps_.reset();
        }

        mode_ = requested;
        if (mode_ == PrimeMode::Auto)
            mode_ = (root <= mr_switch_sqrt) ? PrimeMode::Segmented : PrimeMode::MillerRabin;

        if (requested_prime_threads == 0) {
            prime_threads_ = std::max<uint32_t>(1, std::min<uint32_t>(16, hardware_threads));
        } else {
            prime_threads_ = requested_prime_threads;
        }

        if (mode_ == PrimeMode::Segmented) {
            auto t0 = std::chrono::steady_clock::now();
            if (!quiet_) std::cout << "Generating base primes through " << root << "..." << std::flush;
            base_ = segmented_base_primes(static_cast<uint32_t>(root), segment_mib_);
            if (!quiet_) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << " done (" << base_.size() << " primes, "
                          << std::fixed << std::setprecision(2) << sec << "s)\n";
            }
            next_segment_low_ = pmin_ + 1;
        } else {
            presieve_ = simple_primes_upto(1000000);
            next_segment_low_ = pmin_ + 1;
        }
    }

    ~PrimeStream() {
        stop_primesieve_workers();
    }

    PrimeMode mode() const { return mode_; }

    size_t pinned_region_buffers() const {
        return ps_pinned_pool_ ? ps_pinned_pool_->created() : 0;
    }
    size_t pinned_region_pool_limit() const {
        return ps_pinned_pool_ ? ps_pinned_pool_->max_buffers() : 0;
    }
    size_t pinned_region_bytes() const {
        return ps_pinned_pool_ ? ps_pinned_pool_->allocated_bytes() : 0;
    }
    size_t pinned_region_growths() const {
        return ps_pinned_pool_ ? ps_pinned_pool_->growths() : 0;
    }

    std::string description() const {
        if (mode_ == PrimeMode::PrimeSieve) {
            std::ostringstream oss;
            oss << "parallel libprimesieve (" << prime_threads_ << " iterator"
                << (prime_threads_ == 1 ? "" : "s") << ", "
                << ps_region_batches_ << " batches/region, Compact16 2B/p pinned H2D, "
                << ps_->loaded_name() << ")";
            return oss.str();
        }
        std::ostringstream oss;
        if (mode_ == PrimeMode::Segmented)
            oss << "built-in parallel segmented Eratosthenes";
        else
            oss << "built-in parallel pre-sieve + deterministic Miller-Rabin";
        oss << " (" << prime_threads_ << " thread" << (prime_threads_ == 1 ? "" : "s")
            << ", " << segment_mib_ << " MiB/segment)";
        return oss.str();
    }

    bool next(PrimeBatch& batch) {
        batch.clear();
        if (mode_ == PrimeMode::PrimeSieve)
            return next_primesieve_batch(batch);

        auto storage = std::make_shared<std::vector<uint64_t>>();
        storage->reserve(static_cast<size_t>(batch_size_));
        while (storage->size() < batch_size_) {
            if (segment_pos_ < segment_primes_.size()) {
                size_t n = std::min<size_t>(segment_primes_.size() - segment_pos_,
                                            static_cast<size_t>(batch_size_ - storage->size()));
                storage->insert(storage->end(),
                                segment_primes_.begin() + static_cast<std::ptrdiff_t>(segment_pos_),
                                segment_primes_.begin() + static_cast<std::ptrdiff_t>(segment_pos_ + n));
                segment_pos_ += n;
                continue;
            }
            if (next_segment_low_ > pmax_) break;
            generate_segment_wave();
        }
        if (storage->empty()) return false;
        batch.owner = storage;
        batch.data = storage->data();
        batch.count = storage->size();
        batch.pinned = false;
        return true;
    }

private:
    struct PsRegion {
        uint64_t id = 0;
        uint64_t low = 0;
        uint64_t high = 0;
    };

    uint64_t estimated_region_span(uint64_t low) const {
        long double batches = static_cast<long double>(ps_region_batches_);
        long double target_primes = static_cast<long double>(
            std::max<uint64_t>(UINT64_C(65536), batch_size_)) * batches;
        long double logx = std::log(static_cast<long double>(std::max<uint64_t>(low, 3)));
        long double span_ld = target_primes * std::max<long double>(3.0L, logx - 1.0L) * 1.03L;
        long double max_u64 = static_cast<long double>(std::numeric_limits<uint64_t>::max());
        if (span_ld >= max_u64) return std::numeric_limits<uint64_t>::max();
        uint64_t span = static_cast<uint64_t>(std::ceil(span_ld));
        return std::max<uint64_t>(span, UINT64_C(1) << 20);
    }

    bool assign_primesieve_region_locked(PsRegion& region) {
        if (ps_assign_low_ > pmax_) return false;
        region.id = ps_next_assign_id_++;
        region.low = ps_assign_low_;
        uint64_t span = estimated_region_span(region.low);
        uint64_t remaining = pmax_ - region.low + 1;
        if (span > remaining) span = remaining;
        region.high = region.low + span - 1;
        ps_assign_low_ = (region.high == std::numeric_limits<uint64_t>::max())
            ? region.high : region.high + 1;
        ++ps_outstanding_regions_;
        return true;
    }

    void start_primesieve_workers() {
        ps_workers_.reserve(prime_threads_);
        for (uint32_t i = 0; i < prime_threads_; ++i)
            ps_workers_.emplace_back(&PrimeStream::primesieve_worker, this);
    }

    void stop_primesieve_workers() {
        if (ps_workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lock(ps_mu_);
            ps_stop_ = true;
        }
        if (ps_pinned_pool_) ps_pinned_pool_->stop();
        ps_cv_work_.notify_all();
        ps_cv_ready_.notify_all();
        for (std::thread& worker : ps_workers_)
            if (worker.joinable()) worker.join();
        ps_workers_.clear();
    }

    void primesieve_worker() {
        (void)cudaSetDevice(cuda_device_);
        PrimeSieveIteratorAbi it{};
        bool initialized = false;
        try {
            ps_->init_empty_iterator(&it);
            initialized = true;
            for (;;) {
                if (g_interrupted) break;
                PsRegion region;
                {
                    std::unique_lock<std::mutex> lock(ps_mu_);
                    ps_cv_work_.wait(lock, [&] {
                        return ps_stop_ || ps_error_ || g_interrupted ||
                               (ps_assign_low_ <= pmax_ &&
                                ps_outstanding_regions_ < ps_max_outstanding_regions_);
                    });
                    if (ps_stop_ || ps_error_ || g_interrupted) break;
                    if (!assign_primesieve_region_locked(region)) continue;
                }

                std::shared_ptr<PinnedPrimeRegion> result =
                    ps_pinned_pool_->acquire();
                if (!result) break;

                const bool try_compact = (region.low > std::max<uint64_t>(cpu_small_prime_, 2ULL)) &&
                                         !(region.low <= UINT32_MAX && region.high > UINT32_MAX);
                result->compact16 = try_compact;
                uint64_t cur_base = 0;

                auto fallback_compact_to_raw = [&](size_t cur_n) {
                    ps_pinned_pool_->grow(*result, cur_n + 4096);
                    for (size_t k = 0; k < cur_n; ++k) {
                        result->ptr[k] = result->c_bases[k >> HOST_COMPACT_CHUNK_SHIFT] +
                                         (static_cast<uint64_t>(result->c_offs[k]) << 1);
                    }
                    result->compact16 = false;
                };

                auto append_primes = [&](const uint64_t* src, size_t cnt) {
                    if (cnt == 0) return;
                    if (result->count > std::numeric_limits<size_t>::max() - cnt)
                        fail("prime span overflow");
                    if (result->count == 0) result->first_p = src[0];
                    result->last_p = src[cnt - 1];

                    if (result->compact16) {
                        if (result->count + cnt > result->c_capacity)
                            ps_pinned_pool_->grow_compact(*result, result->count + cnt);
                        uint16_t* offs = result->c_offs;
                        uint64_t* bases = result->c_bases;
                        size_t n = result->count;
                        for (size_t j = 0; j < cnt; ++j) {
                            const uint64_t q = src[j];
                            if ((n & (HOST_COMPACT_CHUNK_SIZE - 1)) == 0) {
                                cur_base = q;
                                bases[n >> HOST_COMPACT_CHUNK_SHIFT] = cur_base;
                                offs[n++] = 0u;
                            } else {
                                const uint64_t diff = q - cur_base;
                                if ((diff & 1ULL) != 0ULL || (diff >> 1) > 65535ULL) {
                                    result->count = n;
                                    result->c_chunks = (n + HOST_COMPACT_CHUNK_SIZE - 1) >> HOST_COMPACT_CHUNK_SHIFT;
                                    fallback_compact_to_raw(n);
                                    const size_t rem = cnt - j;
                                    if (result->count + rem > result->capacity)
                                        ps_pinned_pool_->grow(*result, result->count + rem);
                                    std::memcpy(result->ptr + result->count, src + j, rem * sizeof(uint64_t));
                                    result->count += rem;
                                    return;
                                }
                                offs[n++] = static_cast<uint16_t>(diff >> 1);
                            }
                        }
                        result->count = n;
                        result->c_chunks = (n + HOST_COMPACT_CHUNK_SIZE - 1) >> HOST_COMPACT_CHUNK_SHIFT;
                    } else {
                        if (result->count + cnt > result->capacity)
                            ps_pinned_pool_->grow(*result, result->count + cnt);
                        std::memcpy(result->ptr + result->count, src, cnt * sizeof(uint64_t));
                        result->count += cnt;
                    }
                };

                ps_->jump_iterator(&it, region.low - 1, region.high);
                if (bulk_prime_copy) {
                    for (;;) {
                        if (g_interrupted) break;
                        const auto span = ps_->next_span(&it);
                        const auto* end = span.first + span.second;
                        if (end[-1] == std::numeric_limits<uint64_t>::max())
                            fail("libprimesieve returned PRIMESIEVE_ERROR");
                        const auto* first = (span.first[0] >= region.low)
                            ? span.first : std::lower_bound(span.first, end, region.low);
                        const auto* stop = (end[-1] <= region.high)
                            ? end : std::upper_bound(first, end, region.high);
                        append_primes(first, static_cast<size_t>(stop - first));
                        if (stop != end) break;
                    }
                } else {
                    for (;;) {
                        if (g_interrupted) break;
                        uint64_t q = ps_->next_prime(&it);
                        if (q == std::numeric_limits<uint64_t>::max())
                            fail("libprimesieve returned PRIMESIEVE_ERROR");
                        if (q > region.high) break;
                        if (q < region.low) continue;
                        append_primes(&q, 1);
                    }
                }
                if (g_interrupted) break;

                bool should_wake_consumer = false;
                {
                    std::lock_guard<std::mutex> lock(ps_mu_);
                    ps_completed_regions_.emplace(region.id, std::move(result));
                    should_wake_consumer = (region.id == ps_next_consume_id_);
                }
                if (should_wake_consumer) ps_cv_ready_.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(ps_mu_);
            if (!ps_error_) ps_error_ = std::current_exception();
            ps_cv_ready_.notify_all();
            ps_cv_work_.notify_all();
        }
        if (initialized) ps_->free_iterator(&it);
    }

    void finish_current_primesieve_region() {
        if (!ps_current_region_active_) return;
        {
            std::lock_guard<std::mutex> lock(ps_mu_);
            if (ps_outstanding_regions_ == 0)
                fail("Internal libprimesieve region accounting underflow");
            --ps_outstanding_regions_;
            ps_current_region_active_ = false;
        }
        ps_current_region_.reset();
        ps_current_region_offset_ = 0;
        ps_cv_work_.notify_one();
    }

    bool next_primesieve_batch(PrimeBatch& batch) {
        batch.clear();
        for (;;) {
            if (ps_current_region_) {
                if (ps_current_region_offset_ < ps_current_region_->count) {
                    size_t remaining =
                        ps_current_region_->count - ps_current_region_offset_;
                    size_t n = std::min<size_t>(
                        remaining, static_cast<size_t>(batch_size_));
                    batch.owner = ps_current_region_;
                    batch.count = n;
                    batch.pinned = true;
                    if (ps_current_region_->compact16) {
                        const size_t base_off = ps_current_region_offset_ >> HOST_COMPACT_CHUNK_SHIFT;
                        const size_t chunks = (n + HOST_COMPACT_CHUNK_SIZE - 1) >> HOST_COMPACT_CHUNK_SHIFT;
                        batch.compact16 = true;
                        batch.data = ps_current_region_->c_bases + base_off;
                        batch.half_offs = ps_current_region_->c_offs + ps_current_region_offset_;
                        batch.chunk_count = chunks;
                        batch.first_prime = batch.data[0] + (static_cast<uint64_t>(batch.half_offs[0]) << 1);
                        batch.last_prime = batch.data[(n - 1) >> HOST_COMPACT_CHUNK_SHIFT] +
                                           (static_cast<uint64_t>(batch.half_offs[n - 1]) << 1);
                    } else {
                        batch.compact16 = false;
                        batch.data = ps_current_region_->ptr + ps_current_region_offset_;
                        batch.half_offs = nullptr;
                        batch.chunk_count = 0;
                        batch.first_prime = batch.data[0];
                        batch.last_prime = batch.data[n - 1];
                    }
                    ps_current_region_offset_ += n;
                    if (ps_current_region_offset_ == ps_current_region_->count)
                        finish_current_primesieve_region();
                    return true;
                }
                finish_current_primesieve_region();
                continue;
            }

            std::unique_lock<std::mutex> lock(ps_mu_);
            ps_cv_ready_.wait(lock, [&] {
                return ps_error_ || ps_stop_ || g_interrupted ||
                       ps_completed_regions_.find(ps_next_consume_id_) != ps_completed_regions_.end() ||
                       (ps_assign_low_ > pmax_ && ps_outstanding_regions_ == 0);
            });
            if (ps_error_) std::rethrow_exception(ps_error_);
            if (ps_stop_ || g_interrupted) return false;

            auto it = ps_completed_regions_.find(ps_next_consume_id_);
            if (it == ps_completed_regions_.end()) {
                if (ps_assign_low_ > pmax_ && ps_outstanding_regions_ == 0)
                    return false;
                continue;
            }

            ps_current_region_ = std::move(it->second);
            ps_completed_regions_.erase(it);
            ++ps_next_consume_id_;
            ps_current_region_offset_ = 0;
            ps_current_region_active_ = true;
            lock.unlock();

            if (!ps_current_region_ || ps_current_region_->count == 0) {
                finish_current_primesieve_region();
                continue;
            }
        }
    }

    void generate_one_segment(uint64_t raw_low,
                              uint64_t raw_high,
                              std::vector<uint64_t>& out) const {
        out.clear();
        uint64_t low = raw_low;
        uint64_t high = raw_high;

        if (low <= 2 && 2 <= high && pmin_ < 2) out.push_back(2);
        if (low < 3) low = 3;
        if ((low & 1) == 0) ++low;
        if ((high & 1) == 0) --high;
        if (low > high) return;

        size_t count = static_cast<size_t>((high - low) / 2 + 1);
        std::vector<uint8_t> composite(count, 0);
        const std::vector<uint32_t>& marking =
            (mode_ == PrimeMode::Segmented) ? base_ : presieve_;

        for (uint32_t p : marking) {
            if (p == 2) continue;
            uint64_t pp = static_cast<uint64_t>(p) * p;
            if (mode_ == PrimeMode::Segmented && pp > high) break;

            uint64_t rem = low % p;
            uint64_t first = rem == 0 ? low : low + (p - rem);
            if (first < pp) first = pp;
            if ((first & 1) == 0) first += p;
            if (first > high) continue;

            const uint64_t step = 2ULL * p;
            for (uint64_t j = first; j <= high; j += step)
                composite[static_cast<size_t>((j - low) / 2)] = 1;
        }

        long double estimate = static_cast<long double>(high - low + 1) /
            std::max<long double>(2.0L, std::log(static_cast<long double>(std::max<uint64_t>(low, 3))));
        out.reserve(static_cast<size_t>(estimate * 1.15L) + 32);
        for (size_t i = 0; i < count; ++i) {
            if (composite[i]) continue;
            uint64_t q = low + 2ULL * i;
            if (q <= pmin_ || q > pmax_) continue;
            if (mode_ == PrimeMode::Segmented || is_prime_mr(q))
                out.push_back(q);
        }
    }

    void generate_segment_wave() {
        segment_primes_.clear();
        segment_pos_ = 0;
        if (next_segment_low_ > pmax_) return;

        const uint64_t odd_slots = std::max<uint64_t>(UINT64_C(1) << 18,
            static_cast<uint64_t>(segment_mib_) * 1024 * 1024);
        const uint64_t span = 2 * odd_slots;
        const uint64_t remaining_span = pmax_ - next_segment_low_;
        const uint64_t segments_left = remaining_span / span + 1;
        const uint32_t wave_segments = static_cast<uint32_t>(
            std::min<uint64_t>(prime_threads_, segments_left));

        struct Range { uint64_t low, high; };
        std::vector<Range> ranges;
        ranges.reserve(wave_segments);
        for (uint32_t i = 0; i < wave_segments; ++i) {
            uint64_t low = next_segment_low_;
            uint64_t high = low + std::min<uint64_t>(span - 1, pmax_ - low);
            ranges.push_back({low, high});
            next_segment_low_ = (high == std::numeric_limits<uint64_t>::max())
                ? high : high + 1;
        }

        std::vector<std::vector<uint64_t>> results(wave_segments);
        if (wave_segments == 1) {
            generate_one_segment(ranges[0].low, ranges[0].high, results[0]);
        } else {
            std::atomic<uint32_t> next_job{0};
            const uint32_t worker_count = std::min<uint32_t>(prime_threads_, wave_segments);
            std::vector<std::thread> workers;
            workers.reserve(worker_count);
            for (uint32_t t = 0; t < worker_count; ++t) {
                workers.emplace_back([&, this] {
                    for (;;) {
                        uint32_t job = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (job >= wave_segments) break;
                        generate_one_segment(ranges[job].low, ranges[job].high, results[job]);
                    }
                });
            }
            for (std::thread& worker : workers) worker.join();
        }

        size_t total = 0;
        for (const auto& result : results) total += result.size();
        segment_primes_.reserve(total);
        for (auto& result : results) {
            segment_primes_.insert(segment_primes_.end(),
                                   std::make_move_iterator(result.begin()),
                                   std::make_move_iterator(result.end()));
        }
    }


    uint64_t pmin_, pmax_, batch_size_;
    uint32_t segment_mib_;
    uint32_t prime_threads_ = 1;
    uint32_t ps_region_batches_ = 12;
    uint32_t prime_prefetch_ = 32;
    uint32_t cuda_streams_ = 3;
    bool quiet_;
    int cuda_device_ = 0;
    uint64_t cpu_small_prime_ = 100000ULL;
    PrimeMode mode_ = PrimeMode::Auto;

    std::unique_ptr<PrimeSieveRuntime> ps_;
    std::shared_ptr<PinnedPrimeRegionPool> ps_pinned_pool_;
    uint64_t ps_assign_low_ = 0;
    uint64_t ps_next_assign_id_ = 0;
    uint64_t ps_next_consume_id_ = 0;
    size_t ps_outstanding_regions_ = 0;
    size_t ps_max_outstanding_regions_ = 0;
    bool ps_current_region_active_ = false;
    std::shared_ptr<PinnedPrimeRegion> ps_current_region_;
    size_t ps_current_region_offset_ = 0;
    std::map<uint64_t, std::shared_ptr<PinnedPrimeRegion>> ps_completed_regions_;
    std::mutex ps_mu_;
    std::condition_variable ps_cv_work_, ps_cv_ready_;
    bool ps_stop_ = false;
    std::exception_ptr ps_error_;
    std::vector<std::thread> ps_workers_;

    std::vector<uint32_t> base_, presieve_;
    uint64_t next_segment_low_ = 0;
    std::vector<uint64_t> segment_primes_;
    size_t segment_pos_ = 0;
};

// A bounded producer queue keeps prime generation one or more batches ahead
// while the main thread runs the CUDA kernel.  This fixes the old strict
// CPU-generate -> GPU-synchronize -> CPU-generate serialization.
class PrimeBatchPipeline {
public:
    PrimeBatchPipeline(PrimeStream& stream, uint32_t depth)
        : stream_(stream), depth_(std::max<uint32_t>(1, depth)), worker_(&PrimeBatchPipeline::produce, this) {}

    PrimeBatchPipeline(const PrimeBatchPipeline&) = delete;
    PrimeBatchPipeline& operator=(const PrimeBatchPipeline&) = delete;

    ~PrimeBatchPipeline() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_not_full_.notify_all();
        cv_not_empty_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    bool next(PrimeBatch& out, double& wait_seconds) {
        auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mu_);
        cv_not_empty_.wait(lock, [&] { return !queue_.empty() || done_ || error_; });
        wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (error_) std::rethrow_exception(error_);
        if (queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        cv_not_full_.notify_one();
        return true;
    }

private:
    void produce() {
        try {
            while (!g_interrupted) {
                PrimeBatch batch;
                if (!stream_.next(batch)) break;
                std::unique_lock<std::mutex> lock(mu_);
                cv_not_full_.wait(lock, [&] { return queue_.size() < depth_ || stop_; });
                if (stop_) break;
                queue_.push_back(std::move(batch));
                lock.unlock();
                cv_not_empty_.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mu_);
            error_ = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            done_ = true;
        }
        cv_not_empty_.notify_all();
    }

    PrimeStream& stream_;
    size_t depth_;
    std::mutex mu_;
    std::condition_variable cv_not_empty_, cv_not_full_;
    std::deque<PrimeBatch> queue_;
    bool done_ = false;
    bool stop_ = false;
    std::exception_ptr error_;
    std::thread worker_;
};

// ------------------------- term construction and file parsing -------------------------

static std::string term_multiplier_text(const Problem& p) {
    return std::to_string(p.opt.base) + "^" + std::to_string(p.opt.n);
}

static std::string term_text(const Problem& p, uint64_t k, int c) {
    std::ostringstream oss;
    oss << k << '*' << term_multiplier_text(p) << (c > 0 ? "+1" : "-1");
    return oss.str();
}

static void configure_parity(Problem& p) {
    p.half_k = false;
    p.stride = 1;
    if (p.opt.base == 2 || (p.opt.base & 1U)) {
        p.half_k = true;
        p.stride = 2;
        bool want_odd = (p.opt.base == 2);
        if (((p.opt.min_k & 1U) != 0) != want_odd) ++p.opt.min_k;
        if (((p.opt.max_k & 1U) != 0) != want_odd) --p.opt.max_k;
    }
    if (p.opt.max_k < p.opt.min_k) fail("No k values remain after parity normalization");
    p.candidate_count = (p.opt.max_k - p.opt.min_k) / p.stride + 1;
}

static bool checked_multiplier_upto(const Problem& p, uint64_t cap, uint64_t& result) {
    uint64_t v = 1;
    for (uint32_t i = 0; i < p.opt.n; ++i) {
        if (v > cap / p.opt.base) return false;
        v *= p.opt.base;
    }
    result = v;
    return true;
}

static void compute_exact_multiplier_and_adjust_pmax(Problem& p) {
    uint64_t cap_for_equality = (p.opt.max_prime + 1) / std::max<uint64_t>(1, p.opt.min_k);
    uint64_t B = 0;
    if (checked_multiplier_upto(p, cap_for_equality, B)) {
        p.exact_multiplier_known = true;
        p.exact_multiplier = B;
    } else {
        p.exact_multiplier_known = false;
        p.exact_multiplier = 0;
    }

    // If the largest term fits in 64 bits, no composite survivor needs a prime
    // factor above sqrt(max_k*B+1).
    uint64_t fullB = 0;
    uint64_t cap = (std::numeric_limits<uint64_t>::max() - 1) / p.opt.max_k;
    if (checked_multiplier_upto(p, cap, fullB)) {
        uint64_t max_term = p.opt.max_k * fullB + 1;
        uint64_t root = isqrt_u64(max_term);
        if (root < p.opt.max_prime) p.opt.max_prime = std::max(p.opt.min_prime, root);
        // Recompute equality capability against the adjusted pmax.
        cap_for_equality = (p.opt.max_prime + 1) / std::max<uint64_t>(1, p.opt.min_k);
        if (checked_multiplier_upto(p, cap_for_equality, B)) {
            p.exact_multiplier_known = true;
            p.exact_multiplier = B;
        } else {
            p.exact_multiplier_known = false;
            p.exact_multiplier = 0;
        }
    }
}

struct ParsedHeader {
    FileFormat format = FileFormat::Unknown;
    bool twins = true;
    uint32_t base = 0;
    uint32_t n = 0;
    uint64_t first_k = 0;
    uint64_t sieved_to = 1;
};

static bool regex_match_groups(const std::string& s, const std::string& pat, std::smatch& m) {
    return std::regex_match(s, m, std::regex(pat, std::regex::icase));
}

static ParsedHeader parse_header(const std::string& line) {
    ParsedHeader h;
    std::smatch m;
    const std::string u = R"((?:\s*//\s*Sieved\s+to\s+(\d+))?\s*)";

    if (trim(line).rfind("GFPDIVSV ", 0) == 0) {
        fail("Input file is a GFPDIVSV 1 factor-removal snapshot; run GFPPSV (--op div) instead.");
    }
    if (regex_match_groups(line, R"(^\s*ABCD\s+\$a\*(\d+)\^(\d+)\+1\s*&\s*\$a\*(\d+)\^(\d+)-1\s*\[(\d+)\])" + u + "$", m)) {
        h.format=FileFormat::ABCD; h.twins=true;
        h.base=static_cast<uint32_t>(std::stoul(m[1])); h.n=static_cast<uint32_t>(std::stoul(m[2]));
        if (m[1] != m[3] || m[2] != m[4]) fail("ABCD bases/exponents do not match");
        h.first_k=std::stoull(m[5]); if (m[6].matched) h.sieved_to=std::stoull(m[6]); return h;
    }
    if (regex_match_groups(line, R"(^\s*ABC\s+\$a\*(\d+)\^(\d+)\+1\s*&\s*\$a\*(\d+)\^(\d+)-1)" + u + "$", m)) {
        h.format=FileFormat::ABC; h.twins=true;
        h.base=static_cast<uint32_t>(std::stoul(m[1])); h.n=static_cast<uint32_t>(std::stoul(m[2]));
        if (m[1] != m[3] || m[2] != m[4]) fail("ABC bases/exponents do not match");
        if (m[5].matched) h.sieved_to = std::stoull(m[5]);
        return h;
    }
    if (regex_match_groups(line, R"(^\s*ABC\s+\$a\*(\d+)\^(\d+)\$b)" + u + "$", m)) {
        h.format=FileFormat::ABC; h.twins=false;
        h.base=static_cast<uint32_t>(std::stoul(m[1])); h.n=static_cast<uint32_t>(std::stoul(m[2]));
        if (m[3].matched) h.sieved_to = std::stoull(m[3]);
        return h;
    }
    if (regex_match_groups(line, R"(^\s*(\d+):T:0:(\d+):3\s*$)", m)) {
        h.format=FileFormat::NewPGen; h.twins=true;
        h.sieved_to=std::stoull(m[1]); h.base=static_cast<uint32_t>(std::stoul(m[2])); return h;
    }
    if (has_factorial_or_primorial_marker(line)) {
        fail_moved_to_gfppsv("input header: " + trim(line));
    }
    fail("Unrecognized input terms header: " + line);
}

struct InputEntry { uint64_t k; int c; };

static bool parse_u64_fast(const char*& p, const char* end, uint64_t& out) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint32_t d = static_cast<uint32_t>(*p - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
        ++p;
    }
    out = v;
    return true;
}

static void scan_input_entries(const std::string& filename, const ParsedHeader& h,
                               const std::function<void(uint64_t,int,uint32_t)>& fn) {
    std::ifstream in(filename);
    if (!in) fail("Unable to open input terms file: " + filename);
    std::string line;
    if (!std::getline(in, line)) fail("Empty input terms file: " + filename);

    uint64_t k = h.first_k;
    if (h.format == FileFormat::ABCD) fn(k, 0, h.n);
    while (std::getline(in, line)) {
        const char* p = line.data();
        const char* end = p + line.size();
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        if (p >= end) continue;
        if (h.format == FileFormat::ABCD) {
            uint64_t d = 0;
            if (!parse_u64_fast(p, end, d)) fail("Malformed ABCD line: " + trim(line));
            if (d > KMAX_MAX || k > KMAX_MAX - d) fail("ABCD k overflow");
            k += d; fn(k, 0, h.n);
        } else if (h.format == FileFormat::ABC) {
            uint64_t kk = 0;
            if (!parse_u64_fast(p, end, kk)) fail("Malformed ABC line: " + trim(line));
            int c = 0;
            if (!h.twins) {
                while (p < end && (*p == ' ' || *p == '\t')) ++p;
                if (p + 1 < end && (*p == '+' || *p == '-') && p[1] == '1') {
                    c = (*p == '+') ? 1 : -1;
                } else {
                    fail("Independent ABC line lacks +/-1: " + trim(line));
                }
            }
            fn(kk, c, h.n);
        } else {
            uint64_t kk = 0, nn64 = 0;
            if (!parse_u64_fast(p, end, kk) || !parse_u64_fast(p, end, nn64) || nn64 == 0 || nn64 > NMAX_MAX)
                fail("Malformed NewPGen line: " + trim(line));
            fn(kk, 0, static_cast<uint32_t>(nn64));
        }
    }
}

static void load_input_terms(Problem& p) {
    std::ifstream in(p.opt.input_terms);
    if (!in) fail("Unable to open input terms file: " + p.opt.input_terms);
    std::string header_line;
    if (!std::getline(in, header_line)) fail("Empty input terms file");
    ParsedHeader h = parse_header(header_line);

    if (h.base < 2 || h.base > BMAX_MAX) fail("Input terms header base out of range");
    if (h.format != FileFormat::NewPGen && (h.n == 0 || h.n > NMAX_MAX))
        fail("Input terms header exponent n out of range");
    if (h.sieved_to > PMAX_MAX) fail("Input terms header sieved_to exceeds PMAX_MAX");

    p.opt.format = h.format;
    p.opt.only_twins = h.twins;
    p.opt.base = h.base;
    p.opt.n = h.n;
    p.input_sieved_to = h.sieved_to;

    uint64_t min_k = KMAX_MAX, max_k = 0, count = 0;
    uint32_t observed_n = 0;
    scan_input_entries(p.opt.input_terms, h, [&](uint64_t k, int, uint32_t nn) {
        if (k == 0 || k > KMAX_MAX) fail("Input terms k out of range: " + std::to_string(k));
        min_k = std::min(min_k, k); max_k = std::max(max_k, k); ++count;
        if (h.format == FileFormat::NewPGen) {
            if (observed_n == 0) observed_n = nn;
            else if (observed_n != nn) fail("NewPGen file contains multiple exponents");
        }
    });
    if (count == 0) fail("Input terms file contains no candidates");
    if (h.format == FileFormat::NewPGen) {
        if (observed_n == 0 || observed_n > NMAX_MAX) fail("NewPGen exponent out of range");
        p.opt.n = observed_n;
    }
    p.opt.min_k = min_k; p.opt.max_k = max_k;
    configure_parity(p);

    if (p.opt.only_twins) fill_bits(p.twin_bits, p.candidate_count, false);
    else {
        fill_bits(p.minus_bits, p.candidate_count, false);
        fill_bits(p.plus_bits, p.candidate_count, false);
    }
    scan_input_entries(p.opt.input_terms, h, [&](uint64_t k, int c, uint32_t) {
        uint64_t idx;
        if (!k_to_index(p, k, idx)) fail("Input k violates normalized parity/range: " + std::to_string(k));
        if (p.opt.only_twins) bit_set(p.twin_bits, idx);
        else if (c < 0) bit_set(p.minus_bits, idx); else bit_set(p.plus_bits, idx);
    });
    p.opt.min_prime = std::max(p.opt.min_prime, p.input_sieved_to);
}

static void initialize_generated_terms(Problem& p) {
    if (p.opt.min_k == 0 || p.opt.max_k == 0 || p.opt.max_k < p.opt.min_k)
        fail("Valid --kmin and --kmax are required");
    if (p.opt.base < 2) fail("--base is required for k*b^n+/-1");
    if (p.opt.n == 0) fail("--n/--exp is required");
    configure_parity(p);
    if (p.opt.only_twins) fill_bits(p.twin_bits, p.candidate_count, true);
    else {
        fill_bits(p.minus_bits, p.candidate_count, true);
        fill_bits(p.plus_bits, p.candidate_count, true);
    }
}

static void remove_base_multiples(Problem& p) {
    if (!p.opt.remove_k_multiple_of_base || p.opt.base == 2) return;
    uint64_t k = p.opt.min_k;
    uint64_t rem = k % p.opt.base;
    if (rem) k += p.opt.base - rem;
    for (; k <= p.opt.max_k; ) {
        uint64_t idx;
        if (k_to_index(p, k, idx)) {
            if (p.opt.only_twins) bit_clear(p.twin_bits, idx);
            else { bit_clear(p.minus_bits, idx); bit_clear(p.plus_bits, idx); }
        }
        if (k > p.opt.max_k - p.opt.base) break;
        k += p.opt.base;
    }
}

static void allocate_factor_storage(Problem& p) {
    if (p.opt.output_factors.empty()) return;
    size_t n = static_cast<size_t>(p.candidate_count);
    if (p.opt.only_twins) p.twin_factor.assign(n, 0);
    else { p.minus_factor.assign(n, 0); p.plus_factor.assign(n, 0); }
}

static void normalize_and_validate_problem(Problem& p) {
    if (!p.opt.input_terms.empty()) load_input_terms(p);
    else initialize_generated_terms(p);

    if (!p.opt.only_twins && p.opt.format != FileFormat::ABC) p.opt.format = FileFormat::ABC;
    if (p.half_k) p.opt.min_prime = std::max<uint64_t>(p.opt.min_prime, 2);
    if (p.opt.max_prime <= p.opt.min_prime) fail("pmax must be greater than pmin");

    remove_base_multiples(p);
    compute_exact_multiplier_and_adjust_pmax(p);
    allocate_factor_storage(p);

    if (p.opt.output_terms.empty()) {
        p.opt.output_terms = "k_b" + std::to_string(p.opt.base) + "_n" + std::to_string(p.opt.n)
            + (p.opt.format == FileFormat::NewPGen ? ".npg" : ".pfgw");
    }
}

// ------------------------- apply factor file -------------------------

static bool parse_factor_term(const std::string& term, uint64_t& k, int& c) {
    const char* p = term.data();
    const char* end = p + term.size();
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    uint64_t kk = 0;
    if (!parse_u64_fast(p, end, kk)) return false;
    if (p >= end || *p != '*') return false;
    if (end - p < 3 || end[-1] != '1' || (end[-2] != '+' && end[-2] != '-')) return false;
    k = kk;
    c = (end[-2] == '+') ? 1 : -1;
    return true;
}

static void apply_factor_file(Problem& p) {
    if (p.opt.input_factors.empty()) return;
    std::ifstream in(p.opt.input_factors);
    if (!in) fail("Unable to open factor file: " + p.opt.input_factors);
    std::string line;
    uint64_t read = 0, applied = 0;
    while (std::getline(in, line)) {
        line = trim(line); if (line.empty()) continue;
        size_t bar = line.find('|');
        if (bar == std::string::npos) fail("Malformed factor line: " + line);
        uint64_t factor = parse_u64(trim(line.substr(0, bar)), 2, PMAX_MAX, "factor");
        const std::string rhs = trim(line.substr(bar + 1));
        if (has_factorial_or_primorial_marker(rhs))
            fail_moved_to_gfppsv("factor term: " + rhs);
        uint64_t k; int c;
        if (!parse_factor_term(rhs, k, c))
            fail("Cannot parse factor term: " + line);
        ++read;
        uint64_t idx;
        if (!k_to_index(p, k, idx)) continue;
        if (!factor_is_valid(p, factor, k, c)) fail("Invalid factor: " + line);
        bool removed = false;
        if (p.opt.only_twins) removed = bit_clear(p.twin_bits, idx);
        else if (c < 0) removed = bit_clear(p.minus_bits, idx);
        else removed = bit_clear(p.plus_bits, idx);
        if (removed) ++applied;
    }
    if (!p.opt.quiet) std::cout << "Applied " << applied << " of " << read << " input factors.\n";
}

// ------------------------- CUDA exact modular arithmetic -------------------------

struct BaseDivMagic {
    uint64_t magic = 0;
    uint32_t shift = 0;
};

static BaseDivMagic make_base_div_magic(uint32_t d) {
    BaseDivMagic out{};
    if (d < 2u) return out;
    if ((d & (d - 1u)) == 0u) {
        uint32_t l = 0;
        while ((UINT32_C(1) << l) < d) ++l;
        out.magic = UINT64_C(1) << 63;
        out.shift = l - 1u;
        return out;
    }
    uint32_t l = 0;
    while ((UINT64_C(1) << (l + 1u)) < d) ++l;
    uint64_t q = 0;
    uint64_t rem = UINT64_C(1) << l;
    const uint64_t lo = static_cast<uint64_t>(d - 1u);
    for (int bit = 63; bit >= 0; --bit) {
        rem = (rem << 1) | ((lo >> bit) & 1ULL);
        if (rem >= d) {
            rem -= d;
            q |= (UINT64_C(1) << bit);
        }
    }
    out.magic = q;
    out.shift = l;
    return out;
}

struct WinSchedule {
    uint8_t init_tok = 1;  // 1, 3, 5, or 7
    uint8_t count = 0;
    uint8_t need_x3 = 0;
    uint8_t need_x57 = 0;
    uint8_t sqrs[32]{};
    uint8_t tok[32]{};     // 0 = trailing squarings only, else 1,3,5,7
};

// Constant-memory window schedule (0 bytes local stack frame, 0 LDL/STL, 100% cmem broadcast!)
__device__ __constant__ WinSchedule c_win_sched;

static WinSchedule make_win_schedule(uint32_t n, int max_w) {
    WinSchedule sc{};
    if (n == 0u) return sc;
    int top = 31;
    while (top > 0 && ((n >> top) & 1u) == 0u) --top;

    auto read_win = [&](int pos, int& wlen, uint32_t& val) {
        if (max_w <= 1) { wlen = 1; val = 1u; return; }
        int w = std::min(max_w, pos + 1);
        uint32_t v = (n >> (pos - w + 1)) & ((1u << w) - 1u);
        while ((v & 1u) == 0u) { v >>= 1; --w; }
        wlen = w;
        val = v;
    };

    int wlen = 1;
    uint32_t val = 1u;
    read_win(top, wlen, val);
    sc.init_tok = static_cast<uint8_t>(val);
    if (val >= 3u) sc.need_x3 = 1;
    if (val >= 5u) sc.need_x57 = 1;
    int pos = top - wlen;

    while (pos >= 0) {
        uint8_t z = 0;
        while (pos >= 0 && ((n >> pos) & 1u) == 0u) { ++z; --pos; }
        if (pos < 0) {
            sc.sqrs[sc.count] = z;
            sc.tok[sc.count] = 0;
            ++sc.count;
            break;
        }
        read_win(pos, wlen, val);
        sc.sqrs[sc.count] = static_cast<uint8_t>(z + wlen);
        sc.tok[sc.count] = static_cast<uint8_t>(val);
        if (val >= 3u) sc.need_x3 = 1;
        if (val >= 5u) sc.need_x57 = 1;
        ++sc.count;
        pos -= wlen;
    }
    return sc;
}

static uint32_t host_inv_u32(uint32_t a, uint32_t m) {
    if (a == 0u || m <= 1u) return 0u;
    uint32_t r = m, nr = a;
    uint32_t t = 0u, nt = 1u;
    bool odd = false;
    while (nr != 0u) {
        const uint32_t q = r / nr;
        const uint32_t rem = r - q * nr;
        r = nr; nr = rem;
        const uint32_t next_t = t + q * nt;
        t = nt; nt = next_t;
        odd = !odd;
    }
    if (r != 1u) return 0u;
    return odd ? t : (m - t);
}

__device__ __forceinline__ float d_rcp_approx(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint64_t d_madd(uint64_t a, uint64_t b, uint64_t p) {
    const uint64_t s = a + b;
    return s >= p ? (s - p) : s;
}

__device__ __forceinline__ uint64_t d_msub(uint64_t a, uint64_t b, uint64_t p) {
    return a >= b ? (a - b) : (a + p - b);
}

// Overflow-free modular halving for ALL odd p < 2^64 (5 SASS insts, 0 carry drop)
__device__ __forceinline__ uint64_t d_mhalf_hp(uint64_t r, uint64_t hp) {
    return (r >> 1) + ((r & 1ULL) ? hp : 0ULL);
}

__device__ __forceinline__ uint32_t d_mont32_ninv(uint32_t n) {
#if GPRSVK_OPT_NINV3
    uint32_t x = (3u * n) ^ 2u; // 5-bit exact seed mod 32 -> only 3 Newton steps for 32-bit exact!
    x *= 2u - n * x;
    x *= 2u - n * x;
    x *= 2u - n * x;
    return 0u - x;
#else
    uint32_t x = 1u;
#pragma unroll
    for (int i = 0; i < 5; ++i) x *= 2u - n * x;
    return 0u - x;
#endif
}

__device__ __forceinline__ uint64_t d_mont64_ninv(uint64_t n) {
#if GPRSVK_OPT_NINV3
    uint32_t x32 = (3u * static_cast<uint32_t>(n)) ^ 2u;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    uint64_t x = static_cast<uint64_t>(x32);
    x *= 2ULL - n * x;
    return 0ULL - x;
#else
    uint64_t x = 1ULL;
#pragma unroll
    for (int i = 0; i < 6; ++i) x *= 2ULL - n * x;
    return 0ULL - x;
#endif
}

__device__ __forceinline__ uint32_t d_mont32_mul(uint32_t a, uint32_t b, uint32_t m, uint32_t ni) {
    const uint64_t t = static_cast<uint64_t>(a) * b;
    const uint32_t lo = static_cast<uint32_t>(t);
    const uint32_t hi = static_cast<uint32_t>(t >> 32);
    const uint32_t k = lo * ni;
    const uint32_t mhi = __umulhi(k, m);
    uint64_t u = static_cast<uint64_t>(hi) + mhi + static_cast<uint32_t>(lo != 0u);
    if (u >= m) u -= m;
    return static_cast<uint32_t>(u);
}

// Proven 100% overflow-free & exact PTX 2x32 Montgomery mul/sqr/red for ALL odd mod <= 2^62 - 1 (< 2^63).
__device__ __forceinline__ uint64_t fast62_mul_ptx(uint64_t a, uint64_t b, uint64_t mod, uint32_t ni) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(mod), n1 = static_cast<uint32_t>(mod >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 t0, t1, c0, c1, t2_0, t2_1, m0, m1, q0, q1, u0, u1;\n\t"
        ".reg .u64 p;\n\t"
        "mul.wide.u32 p, %2, %4;\n\t"
        "mov.b64 {t0, c0}, p;\n\t"
        "mov.u32 c1, 0;\n\t"
        "mul.wide.u32 p, %2, %5;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 c0, c0, q0;\n\t"
        "addc.u32 c1, c1, q1;\n\t"
        "mul.wide.u32 p, %3, %4;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 t1, c0, q0;\n\t"
        "addc.u32 c1, c1, q1;\n\t"
        "mul.wide.u32 p, %3, %5;\n\t"
        "mov.b64 {t2_0, t2_1}, p;\n\t"
        "add.cc.u32 t2_0, t2_0, c1;\n\t"
        "addc.u32 t2_1, t2_1, 0;\n\t"
        "mul.lo.u32 m0, t0, %8;\n\t"
        "mul.wide.u32 p, m0, %6;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t0;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m0, %7;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t1;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 t1, q0, u0;\n\t"
        "addc.u32 u1, q1, 0;\n\t"
        "add.cc.u32 t2_0, t2_0, u1;\n\t"
        "addc.u32 t2_1, t2_1, 0;\n\t"
        "mul.lo.u32 m1, t1, %8;\n\t"
        "mul.wide.u32 p, m1, %6;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t1;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m1, %7;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, u0;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 %0, t2_0, q0;\n\t"
        "addc.u32 %1, t2_1, q1;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(n0), "r"(n1), "r"(ni)
    );
    uint64_t r = static_cast<uint64_t>(r0) | (static_cast<uint64_t>(r1) << 32);
    return (r >= mod) ? (r - mod) : r;
}

__device__ __forceinline__ uint64_t fast62_sqr_ptx(uint64_t a, uint64_t mod, uint32_t ni) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t n0 = static_cast<uint32_t>(mod), n1 = static_cast<uint32_t>(mod >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 t0, t1, c0, c1, t2_0, t2_1, m0, m1, q0, q1, u0, u1;\n\t"
        ".reg .u64 p;\n\t"
        "mul.wide.u32 p, %2, %2;\n\t"
        "mov.b64 {t0, c0}, p;\n\t"
        "mul.wide.u32 p, %2, %3;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, q0;\n\t"
        "addc.u32 q1, q1, q1;\n\t"
        "add.cc.u32 t1, c0, q0;\n\t"
        "addc.u32 c1, q1, 0;\n\t"
        "mul.wide.u32 p, %3, %3;\n\t"
        "mov.b64 {t2_0, t2_1}, p;\n\t"
        "add.cc.u32 t2_0, t2_0, c1;\n\t"
        "addc.u32 t2_1, t2_1, 0;\n\t"
        "mul.lo.u32 m0, t0, %6;\n\t"
        "mul.wide.u32 p, m0, %4;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t0;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m0, %5;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t1;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 t1, q0, u0;\n\t"
        "addc.u32 u1, q1, 0;\n\t"
        "add.cc.u32 t2_0, t2_0, u1;\n\t"
        "addc.u32 t2_1, t2_1, 0;\n\t"
        "mul.lo.u32 m1, t1, %6;\n\t"
        "mul.wide.u32 p, m1, %4;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t1;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m1, %5;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, u0;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 %0, t2_0, q0;\n\t"
        "addc.u32 %1, t2_1, q1;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1)
        : "r"(a0), "r"(a1), "r"(n0), "r"(n1), "r"(ni)
    );
    uint64_t r = static_cast<uint64_t>(r0) | (static_cast<uint64_t>(r1) << 32);
    return (r >= mod) ? (r - mod) : r;
}

__device__ __forceinline__ uint64_t fast62_red_ptx(uint64_t a, uint64_t mod, uint32_t ni) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t n0 = static_cast<uint32_t>(mod), n1 = static_cast<uint32_t>(mod >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 t1, t2_0, m0, m1, q0, q1, u0;\n\t"
        ".reg .u64 p;\n\t"
        "mul.lo.u32 m0, %2, %6;\n\t"
        "mul.wide.u32 p, m0, %4;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, %2;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m0, %5;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, %3;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 t1, q0, u0;\n\t"
        "addc.u32 t2_0, q1, 0;\n\t"
        "mul.lo.u32 m1, t1, %6;\n\t"
        "mul.wide.u32 p, m1, %4;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, t1;\n\t"
        "addc.u32 u0, q1, 0;\n\t"
        "mul.wide.u32 p, m1, %5;\n\t"
        "mov.b64 {q0, q1}, p;\n\t"
        "add.cc.u32 q0, q0, u0;\n\t"
        "addc.u32 q1, q1, 0;\n\t"
        "add.cc.u32 %0, q0, t2_0;\n\t"
        "addc.u32 %1, q1, 0;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1)
        : "r"(a0), "r"(a1), "r"(n0), "r"(n1), "r"(ni)
    );
    uint64_t r = static_cast<uint64_t>(r0) | (static_cast<uint64_t>(r1) << 32);
    return (r >= mod) ? (r - mod) : r;
}

__device__ __forceinline__ uint64_t mm64_mul(uint64_t a, uint64_t b, uint64_t p, uint64_t ni64) {
    const uint64_t lo = a * b;
    const uint64_t hi = __umul64hi(a, b);
    const uint64_t t = lo * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = hi + th + static_cast<uint64_t>(lo != 0ULL);
    return (v >= p) ? (v - p) : v;
}

__device__ __forceinline__ uint64_t mm64_red(uint64_t a, uint64_t p, uint64_t ni64) {
    const uint64_t t = a * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = th + static_cast<uint64_t>(a != 0ULL);
    return (v >= p) ? (v - p) : v;
}

__device__ __forceinline__ uint64_t d_mont_mul_62(uint64_t a, uint64_t b, uint64_t p, uint32_t ni32, uint64_t ni64) {
#if GPRSVK_OPT_MM64
    (void)ni32;
    return mm64_mul(a, b, p, ni64);
#else
    (void)ni64;
    return fast62_mul_ptx(a, b, p, ni32);
#endif
}

__device__ __forceinline__ uint64_t d_mont_sqr_62(uint64_t a, uint64_t p, uint32_t ni32, uint64_t ni64) {
#if GPRSVK_OPT_MM64
    (void)ni32;
    return mm64_mul(a, a, p, ni64);
#else
    (void)ni64;
    return fast62_sqr_ptx(a, p, ni32);
#endif
}

__device__ __forceinline__ uint64_t d_mont_red_62(uint64_t a, uint64_t p, uint32_t ni32, uint64_t ni64) {
#if GPRSVK_OPT_MM64
    (void)ni32;
    return mm64_red(a, p, ni64);
#else
    (void)ni64;
    return fast62_red_ptx(a, p, ni32);
#endif
}

// Compute exact (2^64) mod p for odd p in [3, 2^62 - 1] (0 CALL, 0 MUFU).
__device__ __forceinline__ uint64_t compute_mont_one_clz(uint64_t p) {
    const int s = __clzll(p); // p < 2^62 => s >= 2
    uint64_t r = (UINT64_C(1) << (64 - s)) - p;
#pragma unroll 1
    for (int i = 0; i < s; ++i) r = d_madd(r, r, p);
    return r;
}

// O(1) 1-cycle-MUFU float-seeded 2-step Newton-Raphson exact (a * 2^64) mod p for 1 <= a < p < 2^62.
// ZERO CALLs (uses rcp.approx.f32 instead of IEEE __frcp_rn)!
__device__ __forceinline__ uint64_t to_mont_newton_x2(uint64_t p, int& out_s) {
    const int s = __clzll(p); // p < 2^62 => s >= 2
    out_s = s;
    const uint64_t dn = p << s; // dn in [2^63, 2^64)
    const uint32_t d_hi = static_cast<uint32_t>(dn >> 32);
    const uint32_t d_lo = static_cast<uint32_t>(dn);
    const uint32_t x0 = static_cast<uint32_t>(d_rcp_approx(static_cast<float>(d_hi)) * 4611686018427387904.0f);
    const uint64_t p1 = static_cast<uint64_t>(d_hi) * x0 + ((static_cast<uint64_t>(d_lo) * x0) >> 32);
    const int64_t e1 = static_cast<int64_t>((UINT64_C(1) << 62) - p1);
    const int64_t corr1 = (static_cast<int64_t>(x0) * (e1 >> 10)) >> 19;
    const uint64_t x1 = (static_cast<uint64_t>(x0) << 33) + static_cast<uint64_t>(corr1);
    const uint64_t p2 = __umul64hi(dn, x1);
    const int64_t e2 = static_cast<int64_t>((UINT64_C(1) << 63) - p2);
    const bool neg2 = (e2 < 0);
    const uint64_t ae2 = neg2 ? static_cast<uint64_t>(-e2) : static_cast<uint64_t>(e2);
    const uint64_t delta2 = __umul64hi(x1, ae2 << 1);
    return neg2 ? (x1 - delta2) : (x1 + delta2);
}

__device__ __forceinline__ uint64_t to_mont_apply_x2(uint64_t a, uint64_t p, uint64_t x2, int s) {
    const uint64_t u = a << s;
    const uint64_t u_lo = u * x2;
    const uint64_t q = (__umul64hi(u, x2) << 1) | (u_lo >> 63);
    int64_t rem_s = static_cast<int64_t>(UINT64_C(0) - q * p);
    if (rem_s < 0) {
        do { rem_s += static_cast<int64_t>(p); } while (rem_s < 0);
    } else if (rem_s >= static_cast<int64_t>(p)) {
        do { rem_s -= static_cast<int64_t>(p); } while (rem_s >= static_cast<int64_t>(p));
    }
    return static_cast<uint64_t>(rem_s);
}

__device__ __forceinline__ uint64_t to_mont_newton(uint64_t a, uint64_t p) {
    int s;
    const uint64_t x2 = to_mont_newton_x2(p, s);
    return to_mont_apply_x2(a, p, x2, s);
}

// Fast exact (2^64) mod p for p > 2^32 (q = floor(2^64/p) < 2^32): only 1 MUFU + 1 Newton fix!
// ZERO CALLs, ~12 instructions!
__device__ __forceinline__ uint64_t compute_mont_one_gt32(uint64_t p) {
    const float fp = static_cast<float>(p);
    const float inv_p = d_rcp_approx(fp);
    // 2^64 = 18446744073709551616.0f
    uint64_t q = static_cast<uint64_t>(inv_p * 18446744073709551616.0f);
    // Because p > 2^32, q < 2^32; relative error of rcp.approx (~2^-22) => |rem| < 2^43 << 2^62!
    int64_t rem = static_cast<int64_t>(UINT64_C(0) - q * p);
    // One float correction brings |rem| < 2*p for ALL p in (2^32, 2^62)!
    const int64_t dq = static_cast<int64_t>(static_cast<float>(rem) * inv_p);
    rem -= dq * static_cast<int64_t>(p);
    if (rem < 0) {
        do { rem += static_cast<int64_t>(p); } while (rem < 0);
    } else if (rem >= static_cast<int64_t>(p)) {
        do { rem -= static_cast<int64_t>(p); } while (rem >= static_cast<int64_t>(p));
    }
    return static_cast<uint64_t>(rem);
}

// Exact division by host-invariant uint32_t d in [2, 2^31] for all 0 <= x < 2^62 (0 CALL, 0 MUFU).
__device__ __forceinline__ uint64_t udiv64_const_62(uint64_t x, uint64_t magic, uint32_t shift) {
    return __umul64hi(x, magic) >> shift;
}

// Knuth unsigned 32-bit EEA (0 64-bit __divdi3 CALL, exact for 1 <= a < m <= UINT32_MAX).
__device__ __forceinline__ uint32_t d_inv_u32_fast(uint32_t a, uint32_t m) {
    if (a == 0u) return 0u;
    uint32_t r = m, nr = a;
    uint32_t t = 0u, nt = 1u;
    bool odd = false;
    while (nr != 0u) {
        const uint32_t q = r / nr;
        const uint32_t rem = r - q * nr;
        r = nr; nr = rem;
        const uint32_t next_t = t + q * nt;
        t = nt; nt = next_t;
        odd = !odd;
    }
    if (r != 1u) return 0u;
    return odd ? t : (m - t);
}

__device__ __forceinline__ uint32_t d_mont32_pow_win(uint32_t inv_base, uint32_t m) {
    const uint32_t ni = d_mont32_ninv(m);
    const uint32_t rmod = (0u - m) % m;
    const uint32_t r2 = static_cast<uint32_t>((static_cast<uint64_t>(rmod) * rmod) % m);
    const uint32_t x1 = d_mont32_mul(inv_base, r2, m, ni);
    uint32_t x2 = 0u, x3 = 0u, x5 = 0u, x7 = 0u;
    if (c_win_sched.need_x3) {
        x2 = d_mont32_mul(x1, x1, m, ni);
        x3 = d_mont32_mul(x2, x1, m, ni);
        if (c_win_sched.need_x57) {
            x5 = d_mont32_mul(x3, x2, m, ni);
            x7 = d_mont32_mul(x5, x2, m, ni);
        }
    }
    const uint8_t init_tok = c_win_sched.init_tok;
    uint32_t acc = (init_tok == 1) ? x1 : ((init_tok == 3) ? x3 : ((init_tok == 5) ? x5 : x7));
    const uint8_t cnt = c_win_sched.count;
    for (uint8_t idx = 0; idx < cnt; ++idx) {
        const uint8_t sq = c_win_sched.sqrs[idx];
        for (uint8_t s = 0; s < sq; ++s) acc = d_mont32_mul(acc, acc, m, ni);
        const uint8_t tk = c_win_sched.tok[idx];
        if (tk != 0) {
            const uint32_t mult = (tk == 1) ? x1 : ((tk == 3) ? x3 : ((tk == 5) ? x5 : x7));
            acc = d_mont32_mul(acc, mult, m, ni);
        }
    }
    return d_mont32_mul(acc, 1u, m, ni);
}

template<int Tier>
__device__ __forceinline__ uint64_t d_multiplier_inverse_fast(
    uint64_t p, uint32_t base, BaseDivMagic bdiv,
    const uint2* __restrict__ inv_lut2) {
    if constexpr (Tier == 0) {
        const uint32_t pp = static_cast<uint32_t>(p);
        if (pp == 2u) return (base & 1u) ? 1ULL : 0ULL;
        uint32_t inv_base;
        if (base < pp) {
            const uint64_t q_p = udiv64_const_62(p, bdiv.magic, bdiv.shift);
            const uint32_t r = static_cast<uint32_t>(p - q_p * base);
            if (r == 0u) return 0ULL;
            if (inv_lut2 != nullptr) {
                const uint2 st = __ldg(inv_lut2 + r);
                if (st.x == 0u) return 0ULL;
                inv_base = static_cast<uint32_t>(static_cast<uint64_t>(st.x) * q_p + static_cast<uint64_t>(st.y));
            } else {
                const uint32_t inv_r = d_inv_u32_fast(r, base);
                if (inv_r == 0u) return 0ULL;
                const uint64_t s = static_cast<uint64_t>(base - inv_r);
                const uint64_t tail = udiv64_const_62(UINT64_C(1) + s * r, bdiv.magic, bdiv.shift);
                inv_base = static_cast<uint32_t>(s * q_p + tail);
            }
        } else {
            const uint32_t a = base % pp;
            if (a == 0u) return 0ULL;
            inv_base = d_inv_u32_fast(a, pp);
            if (inv_base == 0u) return 0ULL;
        }
        return static_cast<uint64_t>(d_mont32_pow_win(inv_base, pp));
    } else {
        // Tier 1: p in (2^32, 2^62 - 1] (0 CALL, 0 STACK, 0 runtime <2^44 branch!)
        const uint64_t q_p = udiv64_const_62(p, bdiv.magic, bdiv.shift);
        const uint32_t r = static_cast<uint32_t>(p - q_p * base);
        if (r == 0u) return 0ULL;
        uint64_t inv_base;
#if GPRSVK_OPT_LUT2
        if (inv_lut2 != nullptr) {
            const uint2 st = __ldg(inv_lut2 + r); // st.x = s = base - r^-1, st.y = (1 + s*r)/base
            if (st.x == 0u) return 0ULL;
            inv_base = static_cast<uint64_t>(st.x) * q_p + static_cast<uint64_t>(st.y);
        } else
#endif
        {
            const uint32_t inv_r = d_inv_u32_fast(r, base);
            if (inv_r == 0u) return 0ULL;
            const uint64_t s = static_cast<uint64_t>(base - inv_r);
            const uint64_t tail = udiv64_const_62(UINT64_C(1) + s * r, bdiv.magic, bdiv.shift);
            inv_base = s * q_p + tail;
        }

        const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
#if GPRSVK_OPT_MM64
        const uint64_t ni64 = d_mont64_ninv(p);
#else
        const uint64_t ni64 = 0ULL;
#endif
#if GPRSVK_OPT_NEWTON_TOMONT
        const uint64_t x1 = to_mont_newton(inv_base, p);
#else
        uint64_t r2 = compute_mont_one_gt32(p);
        r2 = d_madd(r2, r2, p); r2 = d_madd(r2, r2, p);
        r2 = d_madd(r2, r2, p); r2 = d_madd(r2, r2, p);
        r2 = d_mont_sqr_62(r2, p, ni32, ni64); r2 = d_mont_sqr_62(r2, p, ni32, ni64);
        r2 = d_mont_sqr_62(r2, p, ni32, ni64); r2 = d_mont_sqr_62(r2, p, ni32, ni64);
        const uint64_t x1 = d_mont_mul_62(inv_base, r2, p, ni32, ni64);
#endif
        uint64_t x2 = 0ULL, x3 = 0ULL, x5 = 0ULL, x7 = 0ULL;
        if (c_win_sched.need_x3) {
            x2 = d_mont_sqr_62(x1, p, ni32, ni64);
            x3 = d_mont_mul_62(x2, x1, p, ni32, ni64);
            if (c_win_sched.need_x57) {
                x5 = d_mont_mul_62(x3, x2, p, ni32, ni64);
                x7 = d_mont_mul_62(x5, x2, p, ni32, ni64);
            }
        }
        const uint8_t init_tok = c_win_sched.init_tok;
        uint64_t acc = (init_tok == 1) ? x1 : ((init_tok == 3) ? x3 : ((init_tok == 5) ? x5 : x7));
        const uint8_t cnt = c_win_sched.count;
        for (uint8_t idx = 0; idx < cnt; ++idx) {
            const uint8_t sq = c_win_sched.sqrs[idx];
            for (uint8_t k = 0; k < sq; ++k) acc = d_mont_sqr_62(acc, p, ni32, ni64);
            const uint8_t tk = c_win_sched.tok[idx];
            if (tk != 0) {
                const uint64_t mult = (tk == 1) ? x1 : ((tk == 3) ? x3 : ((tk == 5) ? x5 : x7));
                acc = d_mont_mul_62(acc, mult, p, ni32, ni64);
            }
        }
        return d_mont_red_62(acc, p, ni32, ni64);
    }
}

// Ultra-fast 2^{-n} mod p via shifted-exponent Montgomery space (0 CALL, 0 MUFU, 0 final mont_mul!)
template<int Tier>
__device__ __forceinline__ uint64_t d_inv_pow2_fast(uint64_t p, uint32_t n) {
    if (p == 2ULL) return 0ULL;
    if constexpr (Tier == 0) {
        const uint32_t pp = static_cast<uint32_t>(p);
        const uint32_t ni = d_mont32_ninv(pp);
        const uint32_t hp32 = (pp >> 1) + 1u;
#if GPRSVK_OPT_SHIFTED_B2
        if (pp > 65536u) {
            const uint64_t d_target = static_cast<uint64_t>(n) + 32ULL;
            const int L = 63 - __clzll(d_target);
            int shift = L - 4;
            if (shift > 0 && (d_target >> (shift - 1)) == 32ULL) --shift;
            const uint32_t d0 = static_cast<uint32_t>(d_target >> shift);
            uint32_t r = UINT32_C(1) << (32u - d0);
            for (int bit = shift - 1; bit >= 0; --bit) {
                r = d_mont32_mul(r, r, pp, ni);
                if ((d_target >> bit) & 1ULL) {
                    r = (r >> 1) + ((r & 1u) ? hp32 : 0u);
                }
            }
            return static_cast<uint64_t>(r);
        }
#endif
        const int top = 31 - __clz(n);
        uint32_t r = (0u - pp) % pp;
        r = (r >> 1) + ((r & 1u) ? hp32 : 0u);
        for (int bit = top - 1; bit >= 0; --bit) {
            r = d_mont32_mul(r, r, pp, ni);
            if ((n >> bit) & 1u) {
                r = (r >> 1) + ((r & 1u) ? hp32 : 0u);
            }
        }
        return static_cast<uint64_t>(d_mont32_mul(r, 1u, pp, ni));
    } else {
        const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
#if GPRSVK_OPT_MM64
        const uint64_t ni64 = d_mont64_ninv(p);
#else
        const uint64_t ni64 = 0ULL;
#endif
        const uint64_t hp = (p >> 1) + 1ULL;
#if GPRSVK_OPT_SHIFTED_B2
        const uint64_t d_target = static_cast<uint64_t>(n) + 64ULL;
        const int L = 63 - __clzll(d_target);
        int shift = L - 5;
        if (shift > 0 && (d_target >> (shift - 1)) == 64ULL) --shift;
        const uint32_t d0 = static_cast<uint32_t>(d_target >> shift); // in [32, 64]
        const uint32_t e0 = 64u - d0;                                 // in [0, 32]
        uint64_t r = UINT64_C(1) << e0;
        int start_bit = shift - 1;
#if GPRSVK_OPT_B2_ITER0
        // Peel iter 0 when 2*e0 < 64 (d0 >= 33): r0^2 = 2^(2*e0) fits in uint64_t -> MontRed skips 3 IMAD.WIDE!
        if (start_bit >= 0 && e0 < 32u) {
            r = d_mont_red_62(UINT64_C(1) << (e0 << 1), p, ni32, ni64);
            if ((d_target >> start_bit) & 1ULL) r = d_mhalf_hp(r, hp);
            --start_bit;
        }
#endif
        for (int bit = start_bit; bit >= 0; --bit) {
            r = d_mont_sqr_62(r, p, ni32, ni64);
            if ((d_target >> bit) & 1ULL) {
                r = d_mhalf_hp(r, hp);
            }
        }
        return r;
#else
        const int top = 31 - __clz(n);
        uint64_t r = compute_mont_one_gt32(p);
        r = d_mhalf_hp(r, hp);
        for (int bit = top - 1; bit >= 0; --bit) {
            r = d_mont_sqr_62(r, p, ni32, ni64);
            if ((n >> bit) & 1u) {
                r = d_mhalf_hp(r, hp);
            }
        }
        return d_mont_red_62(r, p, ni32, ni64);
#endif
    }
}

// Division-free exact equality test p == k*B + c (0 CALL, 0 MUFU!)
__device__ __forceinline__ bool d_term_equals_prime(uint64_t p, uint64_t k, int c, uint64_t B) {
    if (B == 0ULL) return false;
    const uint64_t x = (c > 0) ? (p - 1ULL) : (p + 1ULL);
    return (__umul64hi(k, B) == 0ULL) && (k * B == x);
}

__device__ __noinline__ uint32_t d_mark_residue_slow(
    uint64_t p, uint64_t residue, int c,
    uint64_t min_k, uint64_t max_k, uint32_t stride_shift, uint64_t exact_B,
    uint32_t* __restrict__ bits, uint64_t* __restrict__ factors, bool encode_sign) {
    uint64_t k = residue;
    if (k < min_k) {
        const uint64_t d = min_k - residue;
        const uint64_t q = (d + p - 1ULL) / p;
        k = residue + q * p;
    }
    if (k < min_k || k > max_k) return 0u;
    uint64_t step = p;
    if (stride_shift != 0u) {
        if (((k ^ min_k) & 1ULL) != 0ULL) {
            if (p > max_k - k) return 0u;
            k += p;
        }
        step = p << 1;
    }
    uint32_t removed = 0u;
    for (;;) {
        if (!d_term_equals_prime(p, k, c, exact_B)) {
            const uint64_t idx = (k - min_k) >> stride_shift;
            const uint64_t wi = idx >> 5;
            const uint32_t mask = UINT32_C(1) << (idx & 31u);
            if ((bits[wi] & mask) != 0u) {
                const uint32_t old = atomicAnd(bits + wi, ~mask);
                if (old & mask) {
                    ++removed;
                    if (factors) {
                        uint64_t enc = p;
                        if (encode_sign && c > 0) enc |= SIGN_BIT;
                        factors[idx] = enc;
                    }
                }
            }
        }
        if (step > max_k - k) break;
        k += step;
    }
    return removed;
}

template<bool FastP>
__device__ __forceinline__ uint32_t d_mark_residue_t(
    uint64_t p, uint64_t residue, int c,
    uint64_t min_k, uint64_t max_k, uint32_t stride_shift, uint64_t exact_B,
    uint32_t* __restrict__ bits, uint64_t* __restrict__ factors, bool encode_sign) {
    if constexpr (FastP) {
        if (residue < min_k || residue > max_k) return 0u;
        if (stride_shift != 0u && ((residue ^ min_k) & 1ULL) != 0ULL) return 0u;
        if (d_term_equals_prime(p, residue, c, exact_B)) return 0u;
        const uint64_t idx = (residue - min_k) >> stride_shift;
        const uint64_t wi = idx >> 5;
        const uint32_t mask = UINT32_C(1) << (idx & 31u);
        if ((__ldg(bits + wi) & mask) == 0u) return 0u;
        const uint32_t old = atomicAnd(bits + wi, ~mask);
        if (old & mask) {
            if (factors) {
                uint64_t enc = p;
                if (encode_sign && c > 0) enc |= SIGN_BIT;
                factors[idx] = enc;
            }
            return 1u;
        }
        return 0u;
    } else {
        if (p > max_k) {
            return d_mark_residue_t<true>(p, residue, c, min_k, max_k, stride_shift, exact_B, bits, factors, encode_sign);
        }
        return d_mark_residue_slow(p, residue, c, min_k, max_k, stride_shift, exact_B, bits, factors, encode_sign);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define GPRSVK_SIEVE_MIN_BLOCKS 3
#else
#define GPRSVK_SIEVE_MIN_BLOCKS 6
#endif

constexpr uint32_t COMPACT_CHUNK_SHIFT = 7u;
constexpr uint32_t COMPACT_CHUNK_SIZE = 1u << COMPACT_CHUNK_SHIFT; // 128 primes/chunk

template<int Tier, bool IsBase2, bool Compact16, bool FastP>
__global__ __launch_bounds__(256, GPRSVK_SIEVE_MIN_BLOCKS) void twinsieve_kernel_t(
    const uint64_t* __restrict__ primes,
    const uint16_t* __restrict__ half_offs,
    const uint32_t* __restrict__ d_prime_count_ptr,
    uint64_t prime_count_arg,
    uint32_t base, uint32_t n,
    BaseDivMagic bdiv,
    const uint2* __restrict__ inv_lut2,
    uint64_t min_k, uint64_t max_k, uint32_t stride_shift, uint64_t exact_B,
    bool encode_sign,
    uint32_t* __restrict__ bits_m, uint32_t* __restrict__ bits_p,
    uint64_t* __restrict__ fac_m, uint64_t* __restrict__ fac_p,
    unsigned long long* __restrict__ removed_count) {

    const uint64_t prime_count = d_prime_count_ptr ? static_cast<uint64_t>(*d_prime_count_ptr) : prime_count_arg;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step_threads = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_removed = 0u;

    for (uint64_t i = tid; i < prime_count; i += step_threads) {
        uint64_t p;
        if constexpr (Compact16) {
            p = __ldg(primes + (i >> COMPACT_CHUNK_SHIFT)) + (static_cast<uint64_t>(__ldg(half_offs + i)) << 1);
        } else {
            p = __ldg(primes + i);
        }
        if (p < 2ULL) continue;
        uint64_t inv;
        if constexpr (IsBase2) {
            inv = d_inv_pow2_fast<Tier>(p, n);
        } else {
            inv = d_multiplier_inverse_fast<Tier>(p, base, bdiv, inv_lut2);
        }
        if (inv == 0ULL) continue;
        const uint64_t plus_residue = p - inv;

        local_removed += d_mark_residue_t<FastP>(p, inv, -1, min_k, max_k, stride_shift, exact_B,
                                                 bits_m, fac_m, encode_sign);
        local_removed += d_mark_residue_t<FastP>(p, plus_residue, +1, min_k, max_k, stride_shift, exact_B,
                                                 bits_p, fac_p, encode_sign);
    }

    if (removed_count && __any_sync(0xFFFFFFFFu, local_removed != 0u)) {
        uint32_t wsum = local_removed;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        wsum = __reduce_add_sync(0xFFFFFFFFu, wsum);
#else
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
#endif
        if ((threadIdx.x & 31u) == 0u && wsum != 0u) {
            atomicAdd(removed_count, static_cast<unsigned long long>(wsum));
        }
    }
}

// ==================== ON-GPU 3-STAGE DETERMINISTIC BPSW PRIME GENERATOR ====================
// 100% deterministic for ALL p < 2^64 (Feitsma-Galway 2010), 0 CALL on hot path, 0 spill across 4 SMs!
// Split Stage 2:
//   - 50% of primes (p % 5 in {2,3}): D=5, Q=-1 branchless Montgomery Lucas Ladder (ONLY 2 MontOps/bit, 0 r2, 0 Qk!)
//   - 50% of primes (other): general Strong Lucas Selfridge Method A with Newton-Barrett to_mont (0 r2!)

constexpr uint32_t GPU_WHEEL_PERIOD = 1155u;
constexpr uint32_t GPU_STAGE0_TILE_ODDS = 16384u; // 512 u32 words = 2 KiB SMEM
constexpr uint32_t GPU_STAGE0_SMALL_LIMIT = 8191u;

__device__ __constant__ uint32_t c_gpu_wheel1155[GPU_WHEEL_PERIOD];
__device__ __constant__ uint32_t c_gpu_mr3_w[3] = {2u, 7u, 61u};

struct GpuSieveSmallPrime {
    uint32_t q;
    uint32_t m32;
    uint32_t r2_32;
};

__device__ __forceinline__ uint32_t d_mod32_fast(uint32_t x, uint32_t q, uint32_t m32) {
    const uint32_t r = x - __umulhi(x, m32) * q;
    return (r >= q) ? (r - q) : r;
}

__device__ __forceinline__ uint32_t d_mod64_u32_fast(uint64_t x, uint32_t q, uint32_t m32, uint32_t r2_32) {
    const uint32_t r_hi = d_mod32_fast(static_cast<uint32_t>(x >> 32), q, m32);
    const uint32_t r_lo = d_mod32_fast(static_cast<uint32_t>(x), q, m32);
    return d_mod32_fast(r_lo + r_hi * r2_32, q, m32);
}

__device__ __forceinline__ bool d_base2_sprp_62(uint64_t p) {
    if (p < 2048ULL) return true;
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
#if GPRSVK_OPT_MM64
    const uint64_t ni64 = d_mont64_ninv(p);
#else
    const uint64_t ni64 = 0ULL;
#endif
    const uint64_t one = (p > UINT32_MAX) ? compute_mont_one_gt32(p) : to_mont_newton(1ULL, p);
    uint64_t d = p - 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);
    uint64_t x = d_madd(one, one, p);
    for (int bit = top - 1; bit >= 0; --bit) {
        x = d_mont_sqr_62(x, p, ni32, ni64);
        if ((d >> bit) & 1ULL) x = d_madd(x, x, p);
    }
    if (x == one || x == p - one) return true;
    for (uint32_t j = 1u; j < s; ++j) {
        x = d_mont_sqr_62(x, p, ni32, ni64);
        if (x == p - one) return true;
    }
    return false;
}

__device__ __forceinline__ bool d_is_square_u64(uint64_t n) {
    if ((n & 7ULL) != 1ULL) return false;
    const int shift = (63 - __clzll(n)) >> 1;
    const uint64_t r_est = static_cast<uint64_t>(sqrtf(static_cast<float>(n)));
    const int err_shift = (shift > 21) ? (shift - 20) : 2;
    const uint64_t rad = UINT64_C(1) << err_shift;
    uint64_t lo = (r_est > rad) ? (r_est - rad) : 0ULL;
    uint64_t hi = r_est + rad;
    while (lo < hi) {
        const uint64_t mid = (lo + hi) >> 1;
        if (mid * mid < n) lo = mid + 1ULL;
        else hi = mid;
    }
    return (lo * lo) == n;
}

__device__ __forceinline__ int d_jacobi_u32(uint32_t a, uint32_t b) {
    int res = 1;
    while (a != 0u) {
        const uint32_t tz = static_cast<uint32_t>(__ffs(static_cast<int>(a)) - 1);
        a >>= tz;
        if ((tz & 1u) && ((b & 7u) == 3u || (b & 7u) == 5u)) res = -res;
        if (a < b) {
            const uint32_t tmp = a; a = b; b = tmp;
            if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;
        }
        a -= b;
    }
    return (b == 1u) ? res : 0;
}

__device__ __noinline__ uint32_t d_mod_u64_u32_cold(uint64_t p, uint32_t d) {
    return static_cast<uint32_t>(p % static_cast<uint64_t>(d));
}

__device__ __forceinline__ int d_jacobi_signed_odd(int32_t D, uint64_t p) {
    int sign = 1;
    uint32_t absD;
    if (D < 0) {
        absD = static_cast<uint32_t>(-D);
        if ((p & 3ULL) == 3ULL) sign = -sign;
    } else {
        absD = static_cast<uint32_t>(D);
    }
    if ((absD & 3u) == 3u && (p & 3ULL) == 3ULL) sign = -sign;
    uint32_t r;
    switch (absD) {
        case 5u:  r = static_cast<uint32_t>(p % 5ULL);  break;
        case 7u:  r = static_cast<uint32_t>(p % 7ULL);  break;
        case 9u:  r = static_cast<uint32_t>(p % 9ULL);  break;
        case 11u: r = static_cast<uint32_t>(p % 11ULL); break;
        case 13u: r = static_cast<uint32_t>(p % 13ULL); break;
        case 15u: r = static_cast<uint32_t>(p % 15ULL); break;
        case 17u: r = static_cast<uint32_t>(p % 17ULL); break;
        case 19u: r = static_cast<uint32_t>(p % 19ULL); break;
        case 21u: r = static_cast<uint32_t>(p % 21ULL); break;
        case 23u: r = static_cast<uint32_t>(p % 23ULL); break;
        case 25u: r = static_cast<uint32_t>(p % 25ULL); break;
        case 27u: r = static_cast<uint32_t>(p % 27ULL); break;
        case 29u: r = static_cast<uint32_t>(p % 29ULL); break;
        default:  r = d_mod_u64_u32_cold(p, absD); break;
    }
    if (r == 0u) return 0;
    return sign * d_jacobi_u32(r, absD);
}

__device__ __noinline__ bool d_mr_u32_exact(uint32_t p, bool skip_base2) {
    if (p < 2u) return false;
    if (p == 2u || p == 3u || p == 5u || p == 7u) return true;
    if ((p & 1u) == 0u) return false;
    const uint32_t ni = d_mont32_ninv(p);
    const uint32_t one = (0u - p) % p;
    const uint32_t r2 = static_cast<uint32_t>((static_cast<uint64_t>(one) * one) % p);
    uint32_t d = p - 1u;
    const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(d)) - 1);
    d >>= s;
    const int start_i = skip_base2 ? 1 : 0;
    for (int i = start_i; i < 3; ++i) {
        uint32_t a = c_gpu_mr3_w[i];
        if (a >= p) a %= p;
        if (a == 0u) continue;
        uint32_t x = d_mont32_mul(a, r2, p, ni);
        uint32_t r = one;
        uint32_t e = d;
        while (e) {
            if (e & 1u) r = d_mont32_mul(r, x, p, ni);
            e >>= 1;
            if (e) x = d_mont32_mul(x, x, p, ni);
        }
        if (r == one || r == p - one) continue;
        bool pass = false;
        for (uint32_t j = 1u; j < s; ++j) {
            r = d_mont32_mul(r, r, p, ni);
            if (r == p - one) { pass = true; break; }
        }
        if (!pass) return false;
    }
    return true;
}

// Branchless Montgomery Lucas Ladder for D = 5, P = 1, Q = -1 (exact for all p > 2^32 with p % 5 in {2,3}).
// ONLY 1 MontSqr + 1 MontMul per bit, ZERO r2, ZERO Qk, ZERO mhalf, ZERO CALL!
__device__ __forceinline__ bool d_strong_lucas_d5_ladder(uint64_t p) {
    // Note: if p % 5 in {2, 3}, p can NEVER be a perfect square (squares mod 5 are {0, 1, 4})!
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
#if GPRSVK_OPT_MM64
    const uint64_t ni64 = d_mont64_ninv(p);
#else
    const uint64_t ni64 = 0ULL;
#endif
    const uint64_t one = compute_mont_one_gt32(p);
    const uint64_t two = d_madd(one, one, p);

    uint64_t d = p + 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);

    uint64_t Vk = one;                // L_1 = 1
    uint64_t Vk1 = d_madd(two, one, p); // L_2 = 3
    bool k_odd = true;

    for (int bit = top - 1; bit >= 0; --bit) {
        const bool b = ((d >> bit) & 1ULL) != 0ULL;
        const uint64_t sq_in = b ? Vk1 : Vk;
        const uint64_t v_sq = d_mont_sqr_62(sq_in, p, ni32, ni64);
        const uint64_t v_prod = d_mont_mul_62(Vk, Vk1, p, ni32, ni64);
        const uint64_t v_mid = k_odd ? d_madd(v_prod, one, p) : d_msub(v_prod, one, p);
        const uint64_t v_sq_adj = (k_odd != b) ? d_madd(v_sq, two, p) : d_msub(v_sq, two, p);
        Vk  = b ? v_mid : v_sq_adj;
        Vk1 = b ? v_sq_adj : v_mid;
        k_odd = b;
    }

    // U_d == 0 (mod p) <=> 2*V_{d+1} == V_d (mod p) since 5*U_d = 2*V_{d+1} - V_d and p > 5.
    if (Vk == 0ULL || d_madd(Vk1, Vk1, p) == Vk) return true;
    if (s > 1u) {
        Vk = d_madd(d_mont_sqr_62(Vk, p, ni32, ni64), two, p); // V_{2d} (d odd => -2*(-1)^d = +2)
        if (Vk == 0ULL) return true;
        for (uint32_t r = 2u; r < s; ++r) {
            Vk = d_msub(d_mont_sqr_62(Vk, p, ni32, ni64), two, p); // V_{2^r d} (even => -2)
            if (Vk == 0ULL) return true;
        }
    }
    return false;
}

// General Strong Lucas Selfridge Method A (0 r2: uses 1-cycle rcp.approx Newton to_mont!)
__device__ __forceinline__ bool d_strong_lucas_gen_62(uint64_t p) {
    if (p <= UINT32_MAX) {
        return d_mr_u32_exact(static_cast<uint32_t>(p), p >= 2048ULL);
    }
    if (d_is_square_u64(p)) return false;

    int32_t D = 5;
    int32_t step_abs = 5;
    bool neg = false;
    for (int iter = 0; iter < 512; ++iter) {
        const int j = d_jacobi_signed_odd(D, p);
        if (j == -1) break;
        if (j == 0) {
            if (static_cast<uint64_t>(step_abs) < p) return false;
        }
        step_abs += 2;
        neg = !neg;
        D = neg ? -step_abs : step_abs;
        if (iter == 511) return false;
    }

    const int64_t Q = (1LL - static_cast<int64_t>(D)) / 4LL;
    const uint64_t Q_abs = (Q >= 0) ? static_cast<uint64_t>(Q) : static_cast<uint64_t>(-Q);
    if (Q_abs == 0ULL) return false;
    const uint64_t Q_mod = (Q >= 0) ? Q_abs : (p - Q_abs);

    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
#if GPRSVK_OPT_MM64
    const uint64_t ni64 = d_mont64_ninv(p);
#else
    const uint64_t ni64 = 0ULL;
#endif
    int sh;
    const uint64_t x2 = to_mont_newton_x2(p, sh);
    const uint64_t one = to_mont_apply_x2(1ULL, p, x2, sh);
    const uint64_t Q_mont = to_mont_apply_x2(Q_mod, p, x2, sh);

    // Branchless Montgomery Lucas Ladder for general (P=1, Q):
    // V_1 = 1, V_2 = 1 - 2Q; step: V_{2k+1} = Vk*Vk1 - Qk, V_{2k} = Vk^2 - 2*Qk, V_{2k+2} = Vk1^2 - 2*Q*Qk.
    uint64_t d = p + 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);

    uint64_t Vk = one;
    uint64_t Vk1 = d_msub(one, d_madd(Q_mont, Q_mont, p), p);
    uint64_t Qk = Q_mont;

    for (int bit = top - 1; bit >= 0; --bit) {
        const bool b = ((d >> bit) & 1ULL) != 0ULL;
        const uint64_t sq_in = b ? Vk1 : Vk;
        const uint64_t v_sq = d_mont_sqr_62(sq_in, p, ni32, ni64);
        const uint64_t v_mid = d_msub(d_mont_mul_62(Vk, Vk1, p, ni32, ni64), Qk, p);
        const uint64_t Qk2 = d_mont_sqr_62(Qk, p, ni32, ni64);
        if (b) {
            const uint64_t Qk_p1 = d_mont_mul_62(Qk, Q_mont, p, ni32, ni64);
            Vk1 = d_msub(v_sq, d_madd(Qk_p1, Qk_p1, p), p);
            Vk = v_mid;
            Qk = d_mont_mul_62(Qk2, Q_mont, p, ni32, ni64);
        } else {
            Vk = d_msub(v_sq, d_madd(Qk, Qk, p), p);
            Vk1 = v_mid;
            Qk = Qk2;
        }
    }

    // D*U_d = 2*V_{d+1} - V_d (gcd(D, p) == 1 guaranteed since jacobi == -1!)
    if (Vk == 0ULL || d_madd(Vk1, Vk1, p) == Vk) return true;
    for (uint32_t r = 1u; r < s; ++r) {
        Vk = d_msub(d_mont_sqr_62(Vk, p, ni32, ni64), d_madd(Qk, Qk, p), p);
        if (Vk == 0ULL) return true;
        if (r + 1u < s) Qk = d_mont_sqr_62(Qk, p, ni32, ni64);
    }
    return false;
}

__global__ __launch_bounds__(256, 6) void gprsvk_presieve_stage0(
    uint64_t chunk_lo, uint32_t total_odds,
    const GpuSieveSmallPrime* __restrict__ primes_small, uint32_t num_primes, uint32_t max_small_q,
    uint32_t* __restrict__ s1_idx, uint32_t* __restrict__ s1_count) {
    __shared__ uint32_t smem[GPU_STAGE0_TILE_ODDS / 32u];
    const uint32_t tile_base = blockIdx.x * GPU_STAGE0_TILE_ODDS;
    if (tile_base >= total_odds) return;
    const uint32_t tile_len = min(GPU_STAGE0_TILE_ODDS, total_odds - tile_base);
    const uint64_t tile_lo = chunk_lo + (static_cast<uint64_t>(tile_base) << 1);
    const bool use_wheel = (tile_lo > 11ULL);
    const bool small_p_guard = (tile_lo <= static_cast<uint64_t>(max_small_q));
    const uint32_t tid = threadIdx.x;

    if (use_wheel) {
        constexpr uint32_t kWheelM32 = static_cast<uint32_t>((UINT64_C(1) << 32) / GPU_WHEEL_PERIOD);
        constexpr uint32_t kWheelR2_32 = static_cast<uint32_t>((UINT64_C(1) << 32) % GPU_WHEEL_PERIOD);
        const uint32_t rem0 = d_mod64_u32_fast(tile_lo, GPU_WHEEL_PERIOD, kWheelM32, kWheelR2_32);
        const uint32_t w0 = d_mod32_fast(rem0 + (tid << 6), GPU_WHEEL_PERIOD, kWheelM32);
        const uint32_t w1 = d_mod32_fast(rem0 + ((tid + 256u) << 6), GPU_WHEEL_PERIOD, kWheelM32);
        smem[tid] = c_gpu_wheel1155[w0];
        smem[tid + 256u] = c_gpu_wheel1155[w1];
    } else {
        smem[tid] = 0u;
        smem[tid + 256u] = 0u;
    }
    __syncthreads();

    const uint32_t start_pi = use_wheel ? 4u : 0u;
    if (!small_p_guard) {
        for (uint32_t pi = start_pi + tid; pi < num_primes; pi += 256u) {
            const GpuSieveSmallPrime sp = primes_small[pi];
            const uint32_t rem = d_mod64_u32_fast(tile_lo, sp.q, sp.m32, sp.r2_32);
            uint32_t pos = (rem == 0u) ? 0u : (((rem & 1u) ? (sp.q - rem) : (2u * sp.q - rem)) >> 1);
            for (; pos < tile_len; pos += sp.q) {
                atomicOr(&smem[pos >> 5], 1u << (pos & 31u));
            }
        }
    } else {
        for (uint32_t pi = start_pi + tid; pi < num_primes; pi += 256u) {
            const GpuSieveSmallPrime sp = primes_small[pi];
            const uint32_t rem = d_mod64_u32_fast(tile_lo, sp.q, sp.m32, sp.r2_32);
            uint32_t pos = (rem == 0u) ? 0u : (((rem & 1u) ? (sp.q - rem) : (2u * sp.q - rem)) >> 1);
            for (; pos < tile_len; pos += sp.q) {
                const uint64_t p = tile_lo + (static_cast<uint64_t>(pos) << 1);
                if (p != static_cast<uint64_t>(sp.q)) {
                    atomicOr(&smem[pos >> 5], 1u << (pos & 31u));
                }
            }
        }
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t w_idx0 = tid << 1;
    const uint32_t bit_base0 = w_idx0 << 5;
    const uint32_t bit_base1 = bit_base0 + 32u;

    uint32_t m0 = 0u, m1 = 0u;
    if (bit_base0 < tile_len) {
        m0 = ~smem[w_idx0];
        if (bit_base0 + 32u > tile_len) {
            const uint32_t valid = tile_len - bit_base0;
            m0 &= (valid >= 32u) ? 0xFFFFFFFFu : ((1u << valid) - 1u);
        }
    }
    if (bit_base1 < tile_len) {
        m1 = ~smem[w_idx0 + 1u];
        if (bit_base1 + 32u > tile_len) {
            const uint32_t valid = tile_len - bit_base1;
            m1 &= (valid >= 32u) ? 0xFFFFFFFFu : ((1u << valid) - 1u);
        }
    }

    const uint32_t cnt = static_cast<uint32_t>(__popc(m0) + __popc(m1));
    uint32_t pref = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, pref, off);
        if (lane >= static_cast<uint32_t>(off)) pref += up;
    }
    uint32_t warp_base = 0u;
    if (lane == 31u && pref > 0u) warp_base = atomicAdd(s1_count, pref);
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 31);
    uint32_t out_pos = warp_base + pref - cnt;
    while (m0) {
        const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(m0)) - 1);
        m0 &= m0 - 1u;
        s1_idx[out_pos++] = tile_base + bit_base0 + b;
    }
    while (m1) {
        const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(m1)) - 1);
        m1 &= m1 - 1u;
        s1_idx[out_pos++] = tile_base + bit_base1 + b;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define GPRSVK_S1_MIN_BLOCKS 4
#define GPRSVK_S2_MIN_BLOCKS 4
#else
#define GPRSVK_S1_MIN_BLOCKS 6
#define GPRSVK_S2_MIN_BLOCKS 5
#endif

// Stage 1: Base-2 SPRP + split into D=5 (p>2^32 && p%5 in {2,3}) vs general queues (0 divergence in Stage 2!)
__global__ __launch_bounds__(128, GPRSVK_S1_MIN_BLOCKS) void gprsvk_sprp2_stage1(
    uint64_t chunk_lo,
    const uint32_t* __restrict__ s1_idx, const uint32_t* __restrict__ s1_count,
    uint32_t* __restrict__ s2_d5_idx, uint32_t* __restrict__ s2_d5_count,
    uint32_t* __restrict__ s2_gen_idx, uint32_t* __restrict__ s2_gen_count) {
    const uint32_t total = *s1_count;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rounded = (total + 31u) & ~31u;

    for (uint32_t i = tid; i < rounded; i += stride) {
        bool pass_d5 = false;
        bool pass_gen = false;
        uint32_t idx = 0u;
        if (i < total) {
            idx = __ldg(s1_idx + i);
            const uint64_t p = chunk_lo + (static_cast<uint64_t>(idx) << 1);
            if (d_base2_sprp_62(p)) {
#if GPRSVK_OPT_D5_LADDER
                if (p > UINT32_MAX) {
                    const uint32_t r5 = static_cast<uint32_t>(p % 5ULL);
                    if (r5 == 2u || r5 == 3u) pass_d5 = true;
                    else pass_gen = true;
                } else {
                    pass_gen = true;
                }
#else
                pass_gen = true;
#endif
            }
        }
        const uint32_t m_d5 = __ballot_sync(0xFFFFFFFFu, pass_d5);
        if (m_d5) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(s2_d5_count, static_cast<uint32_t>(__popc(m_d5)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass_d5) {
                const uint32_t rank = static_cast<uint32_t>(__popc(m_d5 & ((1u << lane) - 1u)));
                s2_d5_idx[base + rank] = idx;
            }
        }
        const uint32_t m_gen = __ballot_sync(0xFFFFFFFFu, pass_gen);
        if (m_gen) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(s2_gen_count, static_cast<uint32_t>(__popc(m_gen)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass_gen) {
                const uint32_t rank = static_cast<uint32_t>(__popc(m_gen & ((1u << lane) - 1u)));
                s2_gen_idx[base + rank] = idx;
            }
        }
    }
}

__global__ __launch_bounds__(128, GPRSVK_S1_MIN_BLOCKS) void gprsvk_bpsw_stage2_d5(
    uint64_t chunk_lo,
    const uint32_t* __restrict__ s2_idx, const uint32_t* __restrict__ s2_count,
    uint64_t* __restrict__ out_primes, uint32_t* __restrict__ out_count) {
    const uint32_t total = *s2_count;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rounded = (total + 31u) & ~31u;

    for (uint32_t i = tid; i < rounded; i += stride) {
        bool pass = false;
        uint64_t p = 0ULL;
        if (i < total) {
            const uint32_t idx = __ldg(s2_idx + i);
            p = chunk_lo + (static_cast<uint64_t>(idx) << 1);
            pass = d_strong_lucas_d5_ladder(p);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (mask) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass) {
                const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                out_primes[base + rank] = p;
            }
        }
    }
}

__global__ __launch_bounds__(128, GPRSVK_S2_MIN_BLOCKS) void gprsvk_bpsw_stage2_gen(
    uint64_t chunk_lo,
    const uint32_t* __restrict__ s2_idx, const uint32_t* __restrict__ s2_count,
    uint64_t* __restrict__ out_primes, uint32_t* __restrict__ out_count) {
    const uint32_t total = *s2_count;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rounded = (total + 31u) & ~31u;

    for (uint32_t i = tid; i < rounded; i += stride) {
        bool pass = false;
        uint64_t p = 0ULL;
        if (i < total) {
            const uint32_t idx = __ldg(s2_idx + i);
            p = chunk_lo + (static_cast<uint64_t>(idx) << 1);
            pass = d_strong_lucas_gen_62(p);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (mask) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass) {
                const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                out_primes[base + rank] = p;
            }
        }
    }
}

template<int Tier, bool IsBase2>
__global__ void bn_selftest_kernel(
    const uint64_t* __restrict__ primes, uint64_t prime_count,
    uint32_t base, uint32_t n, BaseDivMagic bdiv,
    const uint2* __restrict__ inv_lut2,
    uint64_t* __restrict__ inv_out) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= prime_count) return;
    const uint64_t p = primes[tid];
    if constexpr (IsBase2) inv_out[tid] = d_inv_pow2_fast<Tier>(p, n);
    else inv_out[tid] = d_multiplier_inverse_fast<Tier>(p, base, bdiv, inv_lut2);
}

__global__ void to_mont_selftest_kernel(
    const uint64_t* __restrict__ ps, const uint64_t* __restrict__ as,
    uint64_t* __restrict__ out, uint64_t* __restrict__ out_one, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = to_mont_newton(as[i], ps[i]);
        out_one[i] = compute_mont_one_gt32(ps[i]);
    }
}

// ------------------------- CPU small-prime sieve -------------------------

static uint64_t first_congruent_host(uint64_t residue, uint64_t min_k, uint64_t p) {
    if (residue >= min_k) return residue;
    uint64_t d = min_k - residue;
    return residue + (d / p + (d % p != 0)) * p;
}

static bool term_equals_prime_host(const Problem& pr, uint64_t p, uint64_t k, int c) {
    if (!pr.exact_multiplier_known) return false;
    uint64_t B = pr.exact_multiplier;
    if (c > 0) { uint64_t x = p - 1; return x % B == 0 && x / B == k; }
    uint64_t x = p + 1; return x % B == 0 && x / B == k;
}

static uint64_t mark_residue_host(Problem& pr, uint64_t p, uint64_t residue, int c) {
    uint64_t removed_count = 0;
    uint64_t k = first_congruent_host(residue, pr.opt.min_k, p);
    if (k > pr.opt.max_k) return 0;
    uint64_t step = p;
    if (pr.stride == 2) {
        if ((k & 1ULL) != (pr.opt.min_k & 1ULL)) {
            if (p > pr.opt.max_k - k) return 0;
            k += p;
        }
        step = p << 1;
    }
    for (;;) {
        if (!term_equals_prime_host(pr, p, k, c)) {
            uint64_t idx = (k - pr.opt.min_k) / pr.stride;
            bool removed = false;
            if (pr.opt.only_twins) {
                removed = bit_clear(pr.twin_bits, idx);
                if (removed && !pr.twin_factor.empty())
                    pr.twin_factor[static_cast<size_t>(idx)] = p | (c > 0 ? SIGN_BIT : 0);
            } else if (c < 0) {
                removed = bit_clear(pr.minus_bits, idx);
                if (removed && !pr.minus_factor.empty()) pr.minus_factor[static_cast<size_t>(idx)] = p;
            } else {
                removed = bit_clear(pr.plus_bits, idx);
                if (removed && !pr.plus_factor.empty()) pr.plus_factor[static_cast<size_t>(idx)] = p;
            }
            if (removed) ++removed_count;
        }
        if (step > pr.opt.max_k - k) break;
        k += step;
    }
    return removed_count;
}

static uint64_t sieve_prime_host(Problem& pr, uint64_t p) {
    uint64_t B = multiplier_mod_host(pr, p);
    if (B == 0) return 0;
    uint64_t inv = inverse_mod_host(B, p);
    if (inv == 0) return 0;
    uint64_t removed = mark_residue_host(pr, p, inv, -1);
    removed += mark_residue_host(pr, p, p - inv, +1);
    return removed;
}

// ------------------------- GPU storage and execution -------------------------

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { allocate(n); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    void allocate(size_t n) {
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        ptr = nullptr; count = n;
        if (n) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
};

template <typename T>
struct PinnedBuffer {
    T* ptr = nullptr;
    size_t count = 0;
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() { if (ptr) cudaFreeHost(ptr); }
    void allocate(size_t n) {
        if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
        ptr = nullptr; count = n;
        if (n) CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(T), cudaHostAllocPortable));
    }
};

struct GpuCompletion {
    uint64_t prime_count = 0;
    uint64_t last_prime = 0;
    uint64_t removed = 0;
    uint64_t h2d_bytes = 0;
    double h2d_ms = 0.0;
    double reset_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_device_ms = 0.0;
};

static void init_gpu_wheel_and_small_primes(
    DeviceBuffer<GpuSieveSmallPrime>& d_small_primes, uint32_t& out_count) {
    uint32_t wheel[GPU_WHEEL_PERIOD];
    for (uint32_t r = 0; r < GPU_WHEEL_PERIOD; ++r) {
        uint32_t mask = 0u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t v = r + (j << 1);
            if ((v % 3u) == 0u || (v % 5u) == 0u || (v % 7u) == 0u || (v % 11u) == 0u) {
                mask |= (1u << j);
            }
        }
        wheel[r] = mask;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_gpu_wheel1155, wheel, sizeof(wheel)));

    std::vector<uint32_t> sp = simple_primes_upto(GPU_STAGE0_SMALL_LIMIT);
    std::vector<GpuSieveSmallPrime> h_sp;
    h_sp.reserve(sp.size());
    for (uint32_t q : sp) {
        if (q < 3u) continue;
        const uint32_t m32 = static_cast<uint32_t>((UINT64_C(1) << 32) / q);
        const uint32_t r2_32 = static_cast<uint32_t>((UINT64_C(1) << 32) % q);
        h_sp.push_back(GpuSieveSmallPrime{q, m32, r2_32});
    }
    out_count = static_cast<uint32_t>(h_sp.size());
    d_small_primes.allocate(h_sp.size());
    CUDA_CHECK(cudaMemcpy(d_small_primes.ptr, h_sp.data(),
                          h_sp.size() * sizeof(GpuSieveSmallPrime), cudaMemcpyHostToDevice));
}

static void build_base_inv_lut2(uint32_t base, DeviceBuffer<uint2>& d_lut) {
#if GPRSVK_OPT_BASE_LUT
    if (base > 2u && base <= 1048576u) {
        std::vector<uint2> h_lut(base, make_uint2(0u, 0u));
        for (uint32_t r = 1u; r < base; ++r) {
            const uint32_t inv_r = host_inv_u32(r, base);
            if (inv_r != 0u) {
                const uint32_t s = base - inv_r;
                const uint32_t tail = static_cast<uint32_t>((UINT64_C(1) + static_cast<uint64_t>(s) * r) / base);
                h_lut[r] = make_uint2(s, tail);
            }
        }
        d_lut.allocate(h_lut.size());
        CUDA_CHECK(cudaMemcpy(d_lut.ptr, h_lut.data(),
                              h_lut.size() * sizeof(uint2), cudaMemcpyHostToDevice));
    }
#else
    (void)base; (void)d_lut;
#endif
}

class GpuSieve {
public:
    explicit GpuSieve(Problem& pr) : p_(pr) {
        CUDA_CHECK(cudaSetDevice(p_.opt.device));
        CUDA_CHECK(cudaGetDeviceProperties(&prop_, p_.opt.device));
        if (p_.opt.threads > prop_.maxThreadsPerBlock)
            fail("--threads exceeds device maxThreadsPerBlock");

        if (p_.opt.blocks == 0) {
            int active_blks = 0;
            if (p_.opt.base == 2u) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &active_blks, twinsieve_kernel_t<1, true, false, true>, p_.opt.threads, 0));
            } else {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &active_blks, twinsieve_kernel_t<1, false, false, true>, p_.opt.threads, 0));
            }
            if (active_blks <= 0) active_blks = 6;
            p_.opt.blocks = prop_.multiProcessorCount * active_blks;
        }

        bdiv_ = make_base_div_magic(p_.opt.base);
        sched_ = make_win_schedule(p_.opt.n, GPRSVK_OPT_WINDOW);
        CUDA_CHECK(cudaMemcpyToSymbol(c_win_sched, &sched_, sizeof(sched_)));
        stride_shift_ = (p_.stride == 2) ? 1u : 0u;

        build_base_inv_lut2(p_.opt.base, d_inv_lut2_);

        size_t words = static_cast<size_t>(words_for_bits(p_.candidate_count));
        if (p_.opt.only_twins) {
            d_twin_.allocate(words);
            CUDA_CHECK(cudaMemcpy(d_twin_.ptr, p_.twin_bits.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (!p_.twin_factor.empty()) {
                d_twin_factor_.allocate(static_cast<size_t>(p_.candidate_count));
                CUDA_CHECK(cudaMemcpy(d_twin_factor_.ptr, p_.twin_factor.data(),
                                      p_.twin_factor.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }
        } else {
            d_minus_.allocate(words); d_plus_.allocate(words);
            CUDA_CHECK(cudaMemcpy(d_minus_.ptr, p_.minus_bits.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_plus_.ptr, p_.plus_bits.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (!p_.minus_factor.empty()) {
                d_minus_factor_.allocate(static_cast<size_t>(p_.candidate_count));
                d_plus_factor_.allocate(static_cast<size_t>(p_.candidate_count));
                CUDA_CHECK(cudaMemcpy(d_minus_factor_.ptr, p_.minus_factor.data(),
                                      p_.minus_factor.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_plus_factor_.ptr, p_.plus_factor.data(),
                                      p_.plus_factor.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }
        }

        slots_.reserve(p_.opt.cuda_streams);
        for (uint32_t i = 0; i < p_.opt.cuda_streams; ++i) {
            auto slot = std::make_unique<Slot>();
            CUDA_CHECK(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreate(&slot->start));
            CUDA_CHECK(cudaEventCreate(&slot->h2d_done));
            CUDA_CHECK(cudaEventCreate(&slot->kernel_done));
            CUDA_CHECK(cudaEventCreate(&slot->done));
            slot->d_removed.allocate(1);
            CUDA_CHECK(cudaMemset(slot->d_removed.ptr, 0, sizeof(unsigned long long)));
            slot->h_removed.allocate(1);
            *slot->h_removed.ptr = 0;
            slot->prev_removed = 0;
            slots_.push_back(std::move(slot));
        }

        if (!p_.opt.quiet) {
            std::cout << "CUDA device " << p_.opt.device << ": " << prop_.name
                      << ", SMs=" << prop_.multiProcessorCount
                      << ", launch=" << p_.opt.blocks << "x" << p_.opt.threads << "\n"
                      << "CUDA pipeline: " << slots_.size()
                      << " pinned buffer/stream" << (slots_.size() == 1 ? "" : "s")
                      << " (asynchronous H2D + kernel)\n";
        }
    }

    ~GpuSieve() {
        shutdown_gpu_primegen();
        for (auto& slot_ptr : slots_) {
            Slot& s = *slot_ptr;
            if (s.stream) cudaStreamSynchronize(s.stream);
            if (s.start) cudaEventDestroy(s.start);
            if (s.h2d_done) cudaEventDestroy(s.h2d_done);
            if (s.kernel_done) cudaEventDestroy(s.kernel_done);
            if (s.done) cudaEventDestroy(s.done);
            if (s.stream) cudaStreamDestroy(s.stream);
            s.stream = nullptr;
        }
    }

    size_t capacity() const { return slots_.size(); }
    size_t in_flight() const { return order_.size(); }
    double staging_seconds() const { return staging_seconds_; }
    uint64_t direct_pinned_batches() const { return direct_pinned_batches_; }
    uint64_t fallback_staged_batches() const { return fallback_staged_batches_; }
    int sm_count() const { return prop_.multiProcessorCount; }

    void init_gpu_primegen() {
        if (gpu_pg_ready_) return;
        init_gpu_wheel_and_small_primes(d_small_primes_, small_prime_count_);
        gpu_chunk_odds_ = UINT32_C(32) * 1024u * 1024u;
        const size_t max_surv = static_cast<size_t>(gpu_chunk_odds_) / 4u + 4096u;
        for (int b = 0; b < 2; ++b) {
            auto& g = gpu_pg_[b];
            CUDA_CHECK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreate(&g.ev_start));
            CUDA_CHECK(cudaEventCreate(&g.ev_gen_done));
            CUDA_CHECK(cudaEventCreate(&g.ev_done));
            g.d_s1_idx.allocate(max_surv);
            g.d_s2_d5_idx.allocate(max_surv);
            g.d_s2_gen_idx.allocate(max_surv);
            g.d_primes.allocate(max_surv);
            g.d_counts.allocate(4); // [0]=s1_cnt, [1]=s2_d5_cnt, [2]=s2_gen_cnt, [3]=prime_cnt
            g.d_removed.allocate(1);
            CUDA_CHECK(cudaMemset(g.d_removed.ptr, 0, sizeof(unsigned long long)));
            g.h_prime_cnt.allocate(1);
            g.h_removed.allocate(1);
            *g.h_prime_cnt.ptr = 0;
            *g.h_removed.ptr = 0;
        }
        gpu_pg_ready_ = true;
    }

    struct GpuRangeChunk {
        uint64_t chunk_lo = 0;
        uint64_t chunk_hi = 0;
        uint32_t prime_count = 0;
        uint64_t removed = 0;
        double gen_ms = 0.0;
        double sieve_ms = 0.0;
    };

    void submit_gpu_prime_chunk(int slot_id, uint64_t chunk_lo, uint64_t chunk_hi) {
        auto& g = gpu_pg_[slot_id];
        const uint32_t total_odds = static_cast<uint32_t>(((chunk_hi - chunk_lo) >> 1) + 1ULL);
        const uint32_t s0_blocks = (total_odds + GPU_STAGE0_TILE_ODDS - 1u) / GPU_STAGE0_TILE_ODDS;
        const uint32_t s12_blocks = static_cast<uint32_t>(prop_.multiProcessorCount) * 8u;

        CUDA_CHECK(cudaEventRecord(g.ev_start, g.stream));
        CUDA_CHECK(cudaMemsetAsync(g.d_counts.ptr, 0, 4u * sizeof(uint32_t), g.stream));
        gprsvk_presieve_stage0<<<s0_blocks, 256, 0, g.stream>>>(
            chunk_lo, total_odds, d_small_primes_.ptr, small_prime_count_, GPU_STAGE0_SMALL_LIMIT,
            g.d_s1_idx.ptr, g.d_counts.ptr + 0);
        gprsvk_sprp2_stage1<<<s12_blocks, 128, 0, g.stream>>>(
            chunk_lo, g.d_s1_idx.ptr, g.d_counts.ptr + 0,
            g.d_s2_d5_idx.ptr, g.d_counts.ptr + 1,
            g.d_s2_gen_idx.ptr, g.d_counts.ptr + 2);
#if GPRSVK_OPT_D5_LADDER
        if (chunk_hi > UINT32_MAX) {
            gprsvk_bpsw_stage2_d5<<<s12_blocks, 128, 0, g.stream>>>(
                chunk_lo, g.d_s2_d5_idx.ptr, g.d_counts.ptr + 1,
                g.d_primes.ptr, g.d_counts.ptr + 3);
        }
#endif
        gprsvk_bpsw_stage2_gen<<<s12_blocks, 128, 0, g.stream>>>(
            chunk_lo, g.d_s2_gen_idx.ptr, g.d_counts.ptr + 2,
            g.d_primes.ptr, g.d_counts.ptr + 3);
        CUDA_CHECK(cudaEventRecord(g.ev_gen_done, g.stream));

        uint32_t* bits_m = p_.opt.only_twins ? d_twin_.ptr : d_minus_.ptr;
        uint32_t* bits_p = p_.opt.only_twins ? d_twin_.ptr : d_plus_.ptr;
        uint64_t* fac_m  = p_.opt.only_twins ? d_twin_factor_.ptr : d_minus_factor_.ptr;
        uint64_t* fac_p  = p_.opt.only_twins ? d_twin_factor_.ptr : d_plus_factor_.ptr;

        const bool is_b2 = (p_.opt.base == 2u);
        const bool tier0 = (chunk_hi <= UINT32_MAX);
        const bool fast_p = (chunk_lo > p_.opt.max_k);
        auto launch = [&](auto tier_tag, auto b2_tag, auto fp_tag) {
            constexpr int T = decltype(tier_tag)::value;
            constexpr bool B2 = decltype(b2_tag)::value;
            constexpr bool FP = decltype(fp_tag)::value;
            twinsieve_kernel_t<T, B2, false, FP><<<p_.opt.blocks, p_.opt.threads, 0, g.stream>>>(
                g.d_primes.ptr, nullptr, g.d_counts.ptr + 3, 0ULL,
                p_.opt.base, p_.opt.n, bdiv_, d_inv_lut2_.ptr,
                p_.opt.min_k, p_.opt.max_k, stride_shift_,
                p_.exact_multiplier_known ? p_.exact_multiplier : 0ULL,
                p_.opt.only_twins,
                bits_m, bits_p, fac_m, fac_p, g.d_removed.ptr);
        };
        auto dispatch_fp = [&](auto tier_tag, auto b2_tag) {
            if (fast_p) launch(tier_tag, b2_tag, std::true_type{});
            else        launch(tier_tag, b2_tag, std::false_type{});
        };
        if (is_b2) {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::true_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::true_type{});
        } else {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::false_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(g.h_prime_cnt.ptr, g.d_counts.ptr + 3, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, g.stream));
        CUDA_CHECK(cudaMemcpyAsync(g.h_removed.ptr, g.d_removed.ptr, sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, g.stream));
        CUDA_CHECK(cudaEventRecord(g.ev_done, g.stream));
        g.chunk_lo = chunk_lo;
        g.chunk_hi = chunk_hi;
        g.in_flight = true;
    }

    GpuRangeChunk retire_gpu_prime_chunk(int slot_id) {
        auto& g = gpu_pg_[slot_id];
        CUDA_CHECK(cudaEventSynchronize(g.ev_done));
        float gen_ms = 0.0f, sieve_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gen_ms, g.ev_start, g.ev_gen_done));
        CUDA_CHECK(cudaEventElapsedTime(&sieve_ms, g.ev_gen_done, g.ev_done));
        GpuRangeChunk c;
        c.chunk_lo = g.chunk_lo;
        c.chunk_hi = g.chunk_hi;
        c.prime_count = *g.h_prime_cnt.ptr;
        const uint64_t cur_rem = static_cast<uint64_t>(*g.h_removed.ptr);
        c.removed = cur_rem - g.prev_removed;
        g.prev_removed = cur_rem;
        c.gen_ms = static_cast<double>(gen_ms);
        c.sieve_ms = static_cast<double>(sieve_ms);
        g.in_flight = false;
        return c;
    }

    uint32_t gpu_chunk_odds() const { return gpu_chunk_odds_; }

    void shutdown_gpu_primegen() {
        if (!gpu_pg_ready_) return;
        for (int b = 0; b < 2; ++b) {
            auto& g = gpu_pg_[b];
            if (g.stream) cudaStreamSynchronize(g.stream);
            if (g.ev_start) cudaEventDestroy(g.ev_start);
            if (g.ev_gen_done) cudaEventDestroy(g.ev_gen_done);
            if (g.ev_done) cudaEventDestroy(g.ev_done);
            if (g.stream) cudaStreamDestroy(g.stream);
            g.stream = nullptr;
        }
        gpu_pg_ready_ = false;
    }

    double probe_gpu_bpsw_pps(uint64_t probe_lo, uint64_t probe_hi) {
        if ((probe_lo & 1ULL) == 0ULL) ++probe_lo;
        if ((probe_hi & 1ULL) == 0ULL && probe_hi > probe_lo) --probe_hi;
        if (probe_hi <= probe_lo) return 0.0;
        init_gpu_primegen();
        const uint64_t max_span = (static_cast<uint64_t>(gpu_chunk_odds_) << 1) - 2ULL;
        if (probe_hi - probe_lo > max_span) probe_hi = probe_lo + max_span;
        auto& g = gpu_pg_[0];
        const uint32_t total_odds = static_cast<uint32_t>(((probe_hi - probe_lo) >> 1) + 1ULL);
        const uint32_t s0_blocks = (total_odds + GPU_STAGE0_TILE_ODDS - 1u) / GPU_STAGE0_TILE_ODDS;
        const uint32_t s12_blocks = static_cast<uint32_t>(prop_.multiProcessorCount) * 8u;
        auto run_once = [&]() -> std::pair<uint32_t, float> {
            CUDA_CHECK(cudaEventRecord(g.ev_start, g.stream));
            CUDA_CHECK(cudaMemsetAsync(g.d_counts.ptr, 0, 4u * sizeof(uint32_t), g.stream));
            gprsvk_presieve_stage0<<<s0_blocks, 256, 0, g.stream>>>(
                probe_lo, total_odds, d_small_primes_.ptr, small_prime_count_, GPU_STAGE0_SMALL_LIMIT,
                g.d_s1_idx.ptr, g.d_counts.ptr + 0);
            gprsvk_sprp2_stage1<<<s12_blocks, 128, 0, g.stream>>>(
                probe_lo, g.d_s1_idx.ptr, g.d_counts.ptr + 0,
                g.d_s2_d5_idx.ptr, g.d_counts.ptr + 1,
                g.d_s2_gen_idx.ptr, g.d_counts.ptr + 2);
#if GPRSVK_OPT_D5_LADDER
            if (probe_hi > UINT32_MAX) {
                gprsvk_bpsw_stage2_d5<<<s12_blocks, 128, 0, g.stream>>>(
                    probe_lo, g.d_s2_d5_idx.ptr, g.d_counts.ptr + 1,
                    g.d_primes.ptr, g.d_counts.ptr + 3);
            }
#endif
            gprsvk_bpsw_stage2_gen<<<s12_blocks, 128, 0, g.stream>>>(
                probe_lo, g.d_s2_gen_idx.ptr, g.d_counts.ptr + 2,
                g.d_primes.ptr, g.d_counts.ptr + 3);
            CUDA_CHECK(cudaEventRecord(g.ev_gen_done, g.stream));
            CUDA_CHECK(cudaMemcpyAsync(g.h_prime_cnt.ptr, g.d_counts.ptr + 3, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, g.stream));
            CUDA_CHECK(cudaStreamSynchronize(g.stream));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, g.ev_start, g.ev_gen_done));
            return {*g.h_prime_cnt.ptr, ms};
        };
        (void)run_once();
        auto res = run_once();
        if (res.second <= 0.0f || res.first == 0u) return 0.0;
        return static_cast<double>(res.first) / (static_cast<double>(res.second) / 1000.0);
    }

    void submit_compact16(const PrimeBatch& batch) {
        const size_t prime_count = batch.count;
        const size_t chunk_count = batch.chunk_count;
        if (prime_count == 0) return;
        if (order_.size() >= slots_.size())
            fail("Internal CUDA pipeline overflow: retire a slot before submit");

        size_t slot_index = next_slot_;
        for (size_t tries = 0; tries < slots_.size(); ++tries) {
            if (!slots_[slot_index]->in_flight) break;
            slot_index = (slot_index + 1) % slots_.size();
        }
        Slot& s = *slots_[slot_index];
        if (s.in_flight) fail("No free CUDA submission slot");
        next_slot_ = (slot_index + 1) % slots_.size();

        ensure_compact_device_capacity(s, prime_count, chunk_count);
        ++direct_pinned_batches_;

        const uint64_t min_p_batch = batch.first_prime;
        const uint64_t max_p_batch = batch.last_prime;

        CUDA_CHECK(cudaEventRecord(s.start, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.d_primes.ptr, batch.data,
                                   chunk_count * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.d_half_offs.ptr, batch.half_offs,
                                   prime_count * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaEventRecord(s.h2d_done, s.stream));

        uint32_t* bits_m = p_.opt.only_twins ? d_twin_.ptr : d_minus_.ptr;
        uint32_t* bits_p = p_.opt.only_twins ? d_twin_.ptr : d_plus_.ptr;
        uint64_t* fac_m  = p_.opt.only_twins ? d_twin_factor_.ptr : d_minus_factor_.ptr;
        uint64_t* fac_p  = p_.opt.only_twins ? d_twin_factor_.ptr : d_plus_factor_.ptr;

        const bool is_b2 = (p_.opt.base == 2u);
        const bool tier0 = (max_p_batch <= UINT32_MAX);
        const bool fast_p = (min_p_batch > p_.opt.max_k);
        auto launch_tw = [&](auto tier_tag, auto b2_tag, auto fp_tag) {
            constexpr int T = decltype(tier_tag)::value;
            constexpr bool B2 = decltype(b2_tag)::value;
            constexpr bool FP = decltype(fp_tag)::value;
            twinsieve_kernel_t<T, B2, true, FP><<<p_.opt.blocks, p_.opt.threads, 0, s.stream>>>(
                s.d_primes.ptr, s.d_half_offs.ptr, nullptr, prime_count,
                p_.opt.base, p_.opt.n, bdiv_, d_inv_lut2_.ptr,
                p_.opt.min_k, p_.opt.max_k, stride_shift_,
                p_.exact_multiplier_known ? p_.exact_multiplier : 0ULL,
                p_.opt.only_twins,
                bits_m, bits_p, fac_m, fac_p, s.d_removed.ptr);
        };
        auto dispatch_fp = [&](auto tier_tag, auto b2_tag) {
            if (fast_p) launch_tw(tier_tag, b2_tag, std::true_type{});
            else        launch_tw(tier_tag, b2_tag, std::false_type{});
        };
        if (is_b2) {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::true_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::true_type{});
        } else {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::false_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(s.kernel_done, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_removed.ptr, s.d_removed.ptr,
                                   sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));

        s.host_owner = batch.owner;
        s.prime_count = prime_count;
        s.last_prime = max_p_batch;
        s.h2d_bytes = chunk_count * sizeof(uint64_t) + prime_count * sizeof(uint16_t);
        s.in_flight = true;
        order_.push_back(slot_index);
    }

    void submit(const PrimeBatch& batch, size_t offset, size_t prime_count) {
        if (prime_count == 0) return;
        if (batch.compact16) {
            if (offset != 0 || prime_count != batch.count)
                fail("Internal compact16 batch requires full slice");
            submit_compact16(batch);
            return;
        }
        if (!batch.data || offset > batch.count || prime_count > batch.count - offset)
            fail("Internal invalid prime batch span");
        const uint64_t* primes = batch.data + offset;
        submit(primes, prime_count, batch.owner, batch.pinned);
    }

    void submit(const uint64_t* primes, size_t prime_count,
                std::shared_ptr<void> owner, bool source_is_pinned) {
        if (prime_count == 0) return;
        if (!primes) fail("Internal null prime batch");
        if (order_.size() >= slots_.size())
            fail("Internal CUDA pipeline overflow: retire a slot before submit");

        size_t slot_index = next_slot_;
        for (size_t tries = 0; tries < slots_.size(); ++tries) {
            if (!slots_[slot_index]->in_flight) break;
            slot_index = (slot_index + 1) % slots_.size();
        }
        Slot& s = *slots_[slot_index];
        if (s.in_flight) fail("No free CUDA submission slot");
        next_slot_ = (slot_index + 1) % slots_.size();

        const uint64_t min_p_batch = primes[0];
        const uint64_t max_p_batch = primes[prime_count - 1];

        // Direct pinned zero-copy H2D (avoid single-thread main-loop CPU re-encoding!)
        ensure_device_capacity(s, prime_count);
        const uint64_t* h_source = primes;
        if (source_is_pinned) {
            if (!owner) fail("Pinned prime batch is missing its lifetime owner");
            ++direct_pinned_batches_;
        } else {
            ensure_staging_capacity(s, prime_count);
            auto stage_start = std::chrono::steady_clock::now();
            std::memcpy(s.h_primes.ptr, primes, prime_count * sizeof(uint64_t));
            staging_seconds_ += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - stage_start).count();
            h_source = s.h_primes.ptr;
            ++fallback_staged_batches_;
        }

        CUDA_CHECK(cudaEventRecord(s.start, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.d_primes.ptr, h_source,
                                   prime_count * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaEventRecord(s.h2d_done, s.stream));

        uint32_t* bits_m = p_.opt.only_twins ? d_twin_.ptr : d_minus_.ptr;
        uint32_t* bits_p = p_.opt.only_twins ? d_twin_.ptr : d_plus_.ptr;
        uint64_t* fac_m  = p_.opt.only_twins ? d_twin_factor_.ptr : d_minus_factor_.ptr;
        uint64_t* fac_p  = p_.opt.only_twins ? d_twin_factor_.ptr : d_plus_factor_.ptr;

        const bool is_b2 = (p_.opt.base == 2u);
        const bool tier0 = (max_p_batch <= UINT32_MAX);
        const bool fast_p = (min_p_batch > p_.opt.max_k);
        auto launch_tw = [&](auto tier_tag, auto b2_tag, auto fp_tag) {
            constexpr int T = decltype(tier_tag)::value;
            constexpr bool B2 = decltype(b2_tag)::value;
            constexpr bool FP = decltype(fp_tag)::value;
            twinsieve_kernel_t<T, B2, false, FP><<<p_.opt.blocks, p_.opt.threads, 0, s.stream>>>(
                s.d_primes.ptr, nullptr, nullptr, prime_count,
                p_.opt.base, p_.opt.n, bdiv_, d_inv_lut2_.ptr,
                p_.opt.min_k, p_.opt.max_k, stride_shift_,
                p_.exact_multiplier_known ? p_.exact_multiplier : 0ULL,
                p_.opt.only_twins,
                bits_m, bits_p, fac_m, fac_p, s.d_removed.ptr);
        };
        auto dispatch_fp = [&](auto tier_tag, auto b2_tag) {
            if (fast_p) launch_tw(tier_tag, b2_tag, std::true_type{});
            else        launch_tw(tier_tag, b2_tag, std::false_type{});
        };
        if (is_b2) {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::true_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::true_type{});
        } else {
            if (tier0) dispatch_fp(std::integral_constant<int, 0>{}, std::false_type{});
            else       dispatch_fp(std::integral_constant<int, 1>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(s.kernel_done, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_removed.ptr, s.d_removed.ptr,
                                   sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));

        s.host_owner = std::move(owner);
        s.prime_count = prime_count;
        s.last_prime = max_p_batch;
        s.h2d_bytes = prime_count * sizeof(uint64_t);
        s.in_flight = true;
        order_.push_back(slot_index);
    }

    GpuCompletion retire_oldest() {
        if (order_.empty()) fail("Internal CUDA pipeline underflow");
        size_t slot_index = order_.front();
        order_.pop_front();
        Slot& s = *slots_[slot_index];
        CUDA_CHECK(cudaEventSynchronize(s.done));

        auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
            return static_cast<double>(ms);
        };

        GpuCompletion c;
        c.prime_count = s.prime_count;
        c.last_prime = s.last_prime;
        c.h2d_bytes = s.h2d_bytes;
        const uint64_t cur_rem = static_cast<uint64_t>(*s.h_removed.ptr);
        c.removed = cur_rem - s.prev_removed;
        s.prev_removed = cur_rem;
        c.h2d_ms = elapsed(s.start, s.h2d_done);
        c.reset_ms = 0.0;
        c.kernel_ms = elapsed(s.h2d_done, s.kernel_done);
        c.d2h_ms = elapsed(s.kernel_done, s.done);
        c.total_device_ms = elapsed(s.start, s.done);

        s.in_flight = false;
        s.prime_count = 0;
        s.last_prime = 0;
        s.host_owner.reset();
        return c;
    }

    void download() {
        if (!order_.empty()) fail("Internal error: CUDA pipeline must be drained before download");
        shutdown_gpu_primegen();
        size_t words = static_cast<size_t>(words_for_bits(p_.candidate_count));
        if (p_.opt.only_twins) {
            CUDA_CHECK(cudaMemcpy(p_.twin_bits.data(), d_twin_.ptr, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (!p_.twin_factor.empty())
                CUDA_CHECK(cudaMemcpy(p_.twin_factor.data(), d_twin_factor_.ptr,
                                      p_.twin_factor.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(p_.minus_bits.data(), d_minus_.ptr, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p_.plus_bits.data(), d_plus_.ptr, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (!p_.minus_factor.empty()) {
                CUDA_CHECK(cudaMemcpy(p_.minus_factor.data(), d_minus_factor_.ptr,
                                      p_.minus_factor.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(p_.plus_factor.data(), d_plus_factor_.ptr,
                                      p_.plus_factor.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            }
        }
    }

private:
    struct Slot {
        DeviceBuffer<uint64_t> d_primes;
        DeviceBuffer<uint16_t> d_half_offs;
        DeviceBuffer<unsigned long long> d_removed;
        PinnedBuffer<uint64_t> h_primes;
        PinnedBuffer<unsigned long long> h_removed;
        uint64_t prev_removed = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t h2d_done = nullptr;
        cudaEvent_t kernel_done = nullptr;
        cudaEvent_t done = nullptr;
        bool in_flight = false;
        uint64_t prime_count = 0;
        uint64_t last_prime = 0;
        uint64_t h2d_bytes = 0;
        std::shared_ptr<void> host_owner;
    };

    struct GpuPgSlot {
        DeviceBuffer<uint32_t> d_s1_idx;
        DeviceBuffer<uint32_t> d_s2_d5_idx;
        DeviceBuffer<uint32_t> d_s2_gen_idx;
        DeviceBuffer<uint64_t> d_primes;
        DeviceBuffer<uint32_t> d_counts;
        DeviceBuffer<unsigned long long> d_removed;
        PinnedBuffer<uint32_t> h_prime_cnt;
        PinnedBuffer<unsigned long long> h_removed;
        uint64_t prev_removed = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_gen_done = nullptr;
        cudaEvent_t ev_done = nullptr;
        uint64_t chunk_lo = 0;
        uint64_t chunk_hi = 0;
        bool in_flight = false;
    };

    void ensure_device_capacity(Slot& s, size_t needed) {
        if (s.d_primes.count >= needed) return;
        size_t grown = needed + needed / 4 + 4096;
        s.d_primes.allocate(grown);
    }

    void ensure_compact_device_capacity(Slot& s, size_t prime_needed, size_t chunk_needed) {
        if (s.d_primes.count < chunk_needed) {
            s.d_primes.allocate(chunk_needed + chunk_needed / 4 + 256);
        }
        if (s.d_half_offs.count < prime_needed) {
            s.d_half_offs.allocate(prime_needed + prime_needed / 4 + 4096);
        }
    }

    void ensure_staging_capacity(Slot& s, size_t needed) {
        if (s.h_primes.count >= needed) return;
        size_t grown = needed + needed / 4 + 4096;
        s.h_primes.allocate(grown);
    }

    Problem& p_;
    cudaDeviceProp prop_{};
    BaseDivMagic bdiv_{};
    WinSchedule sched_{};
    uint32_t stride_shift_ = 0u;
    DeviceBuffer<uint2> d_inv_lut2_;
    DeviceBuffer<uint32_t> d_twin_, d_minus_, d_plus_;
    DeviceBuffer<uint64_t> d_twin_factor_, d_minus_factor_, d_plus_factor_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::deque<size_t> order_;
    size_t next_slot_ = 0;
    double staging_seconds_ = 0.0;
    uint64_t direct_pinned_batches_ = 0;
    uint64_t fallback_staged_batches_ = 0;

    bool gpu_pg_ready_ = false;
    uint32_t gpu_chunk_odds_ = 0;
    DeviceBuffer<GpuSieveSmallPrime> d_small_primes_;
    uint32_t small_prime_count_ = 0;
    GpuPgSlot gpu_pg_[2];
};

// ------------------------- output and verification -------------------------

static void atomic_write_file(const std::string& path, const std::string& content) {
    const std::string tmp_path = path + ".tmp." + std::to_string(
#if defined(_WIN32)
        static_cast<unsigned long>(GetCurrentProcessId())
#else
        static_cast<unsigned long>(getpid())
#endif
    );
#if defined(_WIN32)
    auto to_wide = [](const std::string& s) -> std::wstring {
        if (s.empty()) return {};
        int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        if (n <= 1) return {};
        std::wstring w(static_cast<size_t>(n - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
        return w;
    };
    const std::wstring wtmp = to_wide(tmp_path);
    const std::wstring wdst = to_wide(path);
    HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail("Unable to open temporary output file: " + tmp_path);
    const char* ptr = content.data();
    size_t rem = content.size();
    while (rem > 0) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 1u << 26));
        DWORD written = 0;
        if (!WriteFile(h, ptr, chunk, &written, nullptr) || written != chunk) {
            CloseHandle(h);
            DeleteFileW(wtmp.c_str());
            fail("Failed writing temporary output file: " + tmp_path);
        }
        ptr += written;
        rem -= written;
    }
    if (!FlushFileBuffers(h)) {
        CloseHandle(h);
        DeleteFileW(wtmp.c_str());
        fail("Failed flushing temporary output file: " + tmp_path);
    }
    CloseHandle(h);
    bool moved = false;
    for (int attempt = 0; attempt < 20; ++attempt) {
        if (MoveFileExW(wtmp.c_str(), wdst.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            moved = true;
            break;
        }
        DWORD err = GetLastError();
        if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION) break;
        Sleep(25u * static_cast<DWORD>(attempt + 1));
    }
    if (!moved) {
        DeleteFileW(wtmp.c_str());
        fail("Unable to atomically replace output file: " + path);
    }
#else
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) fail("Unable to open temporary output file: " + tmp_path);
    const char* ptr = content.data();
    size_t rem = content.size();
    while (rem > 0) {
        ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            fail("Failed writing temporary output file: " + tmp_path);
        }
        ptr += n;
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        fail("Failed fsync on temporary output file: " + tmp_path);
    }
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        fail("Failed closing temporary output file: " + tmp_path);
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        fail("Unable to atomically replace output file: " + path);
    }
#endif
}

static void write_terms(const Problem& p, uint64_t largest_prime) {
    std::ostringstream out;
    auto mult = term_multiplier_text(p);
    if (p.opt.format == FileFormat::ABCD) {
        if (!p.opt.only_twins) fail("ABCD output requires twin mode");
        uint64_t first = p.candidate_count;
        for (uint64_t i = 0; i < p.candidate_count; ++i) if (bit_test(p.twin_bits, i)) { first = i; break; }
        if (first < p.candidate_count) {
            uint64_t k = index_to_k(p, first);
            out << "ABCD $a*" << mult << "+1 & $a*" << mult << "-1  [" << k
                << "] // Sieved to " << largest_prime << "\n";
            uint64_t prev = k;
            for (uint64_t i = first + 1; i < p.candidate_count; ++i) if (bit_test(p.twin_bits, i)) {
                k = index_to_k(p, i); out << (k - prev) << '\n'; prev = k;
            }
        }
    } else if (p.opt.format == FileFormat::ABC) {
        if (p.opt.only_twins)
            out << "ABC $a*" << mult << "+1 & $a*" << mult << "-1 // Sieved to " << largest_prime << "\n";
        else
            out << "ABC $a*" << mult << "$b // Sieved to " << largest_prime << "\n";
        for (uint64_t i = 0; i < p.candidate_count; ++i) {
            uint64_t k = index_to_k(p, i);
            if (p.opt.only_twins) {
                if (bit_test(p.twin_bits, i)) out << k << '\n';
            } else {
                if (bit_test(p.plus_bits, i)) out << k << " +1\n";
                if (bit_test(p.minus_bits, i)) out << k << " -1\n";
            }
        }
    } else {
        if (!p.opt.only_twins)
            fail("NewPGen output supports only twin mode");
        out << largest_prime << ":T:0:" << p.opt.base << ":3\n";
        for (uint64_t i = 0; i < p.candidate_count; ++i)
            if (bit_test(p.twin_bits, i)) out << index_to_k(p, i) << ' ' << p.opt.n << '\n';
    }
    atomic_write_file(p.opt.output_terms, out.str());
}

static uint64_t write_factors(const Problem& p) {
    if (p.opt.output_factors.empty()) return 0;
    const std::string mult = term_multiplier_text(p);
    std::ostringstream buf;
    uint64_t count = 0;
    for (uint64_t i = 0; i < p.candidate_count; ++i) {
        uint64_t k = index_to_k(p, i);
        if (p.opt.only_twins) {
            uint64_t enc = p.twin_factor[static_cast<size_t>(i)];
            if (!enc) continue;
            int c = (enc & SIGN_BIT) ? 1 : -1;
            uint64_t q = enc & ~SIGN_BIT;
            if (p.opt.verify_factors && !factor_is_valid(p, q, k, c))
                fail("GPU factor verification failed: " + std::to_string(q) + " | " + term_text(p, k, c));
            buf << q << " | " << k << '*' << mult << (c > 0 ? "+1\n" : "-1\n");
            ++count;
        } else {
            uint64_t qm = p.minus_factor[static_cast<size_t>(i)];
            uint64_t qp = p.plus_factor[static_cast<size_t>(i)];
            if (qm) {
                if (p.opt.verify_factors && !factor_is_valid(p, qm, k, -1)) fail("Factor verification failed");
                buf << qm << " | " << k << '*' << mult << "-1\n";
                ++count;
            }
            if (qp) {
                if (p.opt.verify_factors && !factor_is_valid(p, qp, k, +1)) fail("Factor verification failed");
                buf << qp << " | " << k << '*' << mult << "+1\n";
                ++count;
            }
        }
    }
    std::ofstream out(p.opt.output_factors, std::ios::app);
    if (!out) fail("Unable to open output factor file: " + p.opt.output_factors);
    const std::string s = buf.str();
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    out.flush();
    if (!out) fail("Failed writing output factor file: " + p.opt.output_factors);
    return count;
}

static std::string format_duration(double sec) {
    std::ostringstream oss;
    if (sec < 60) oss << std::fixed << std::setprecision(1) << sec << "s";
    else if (sec < 3600) oss << std::fixed << std::setprecision(1) << sec / 60 << "m";
    else oss << std::fixed << std::setprecision(2) << sec / 3600 << "h";
    return oss.str();
}

static double process_cpu_seconds() {
#if defined(_WIN32)
    FILETIME create_time{}, exit_time{}, kernel_time{}, user_time{};
    if (GetProcessTimes(GetCurrentProcess(), &create_time, &exit_time, &kernel_time, &user_time)) {
        ULARGE_INTEGER k{}, u{};
        k.LowPart = kernel_time.dwLowDateTime;
        k.HighPart = kernel_time.dwHighDateTime;
        u.LowPart = user_time.dwLowDateTime;
        u.HighPart = user_time.dwHighDateTime;
        return static_cast<double>(k.QuadPart + u.QuadPart) * 1.0e-7;
    }
#elif defined(CLOCK_PROCESS_CPUTIME_ID)
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0)
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1.0e-9;
#endif
    std::clock_t c = std::clock();
    if (c == static_cast<std::clock_t>(-1)) return 0.0;
    return static_cast<double>(c) / static_cast<double>(CLOCKS_PER_SEC);
}

static std::string format_prime_rate(double primes_per_second) {
    double value = primes_per_second / 1.0e6;
    const char* unit = "M";
    if (value < 1.0) { value *= 1000.0; unit = "K"; }
    if (value < 1.0) { value *= 1000.0; unit = ""; }

    int precision = 0;
    if (value < 1000.0) precision = 1;
    if (value < 100.0) precision = 2;
    if (value < 10.0) precision = 3;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value << unit << " p/sec";
    return oss.str();
}

static std::string format_seconds_per_factor(double seconds) {
    std::ostringstream oss;
    oss << std::setprecision(4) << std::defaultfloat << seconds;
    return oss.str();
}

static std::string format_eta_duration(double seconds) {
    constexpr double MAX_ETA_SECONDS = 100.0 * 366.0 * 86400.0;
    if (!std::isfinite(seconds) || seconds < 0.0 || seconds > MAX_ETA_SECONDS) return "n/a";

    uint64_t total = static_cast<uint64_t>(std::llround(seconds));
    uint64_t days = total / 86400;
    total %= 86400;
    uint64_t hours = total / 3600;
    total %= 3600;
    uint64_t minutes = total / 60;
    uint64_t secs = total % 60;

    std::ostringstream oss;
    if (days > 0) {
        oss << days << "d " << hours << "h";
    } else if (hours > 0) {
        oss << hours << "h " << minutes << "m";
    } else if (minutes > 0) {
        oss << minutes << "m " << secs << "s";
    } else {
        oss << secs << "s";
    }
    return oss.str();
}

static std::string format_eta_finish_time(double eta_seconds) {
    if (!std::isfinite(eta_seconds) || eta_seconds < 0.0) return {};

    constexpr double MAX_ETA_SECONDS = 100.0 * 366.0 * 86400.0;
    if (eta_seconds > MAX_ETA_SECONDS) return {};

    auto finish_point = std::chrono::system_clock::now()
        + std::chrono::duration_cast<std::chrono::system_clock::duration>(
            std::chrono::duration<double>(eta_seconds));
    std::time_t finish_time = std::chrono::system_clock::to_time_t(finish_point);
    std::tm local_tm{};
#if defined(_WIN32)
    if (localtime_s(&local_tm, &finish_time) != 0) return {};
#else
    if (localtime_r(&finish_time, &local_tm) == nullptr) return {};
#endif

    char buffer[64]{};
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M", &local_tm) == 0)
        return {};
    return buffer;
}

static double estimate_eta_seconds(uint64_t current,
                                   uint64_t pmax,
                                   double p_range_per_second) {
    if (current >= pmax) return 0.0;
    if (!(p_range_per_second > 0.0) || !std::isfinite(p_range_per_second))
        return std::numeric_limits<double>::quiet_NaN();

    long double remaining = static_cast<long double>(pmax - current);
    long double eta = remaining / static_cast<long double>(p_range_per_second);
    if (!(eta >= 0.0L) || eta > static_cast<long double>(std::numeric_limits<double>::max()))
        return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(eta);
}

static double percent_done(uint64_t pmin, uint64_t pmax, uint64_t current) {
    if (pmax <= pmin || current <= pmin) return 0.0;
    long double numerator = static_cast<long double>(current - pmin);
    long double denominator = static_cast<long double>(pmax - pmin);
    long double result = 100.0L * numerator / denominator;
    if (result < 0.0L) result = 0.0L;
    if (result > 100.0L) result = 100.0L;
    return static_cast<double>(result);
}

static void print_progress_line(uint64_t largest_prime,
                                uint64_t pmin,
                                uint64_t pmax,
                                double prime_rate,
                                double p_range_per_second,
                                uint64_t factors_found,
                                uint64_t interval_factors,
                                double interval_wall_seconds,
                                double interval_cpu_seconds) {
    double factors_per_minute = interval_wall_seconds > 0.0
        ? 60.0 * static_cast<double>(interval_factors) / interval_wall_seconds : 0.0;

    std::ostringstream line;
    line << "  p=" << largest_prime << ", " << format_prime_rate(prime_rate)
         << ", " << factors_found << " factors found; last "
         << std::fixed << std::setprecision(1) << interval_wall_seconds << "s: +"
         << interval_factors << ", " << std::setprecision(2) << factors_per_minute
         << " f/min, ";

    if (interval_factors == 0) {
        line << "wall/CPU s/f n/a";
    } else {
        line << format_seconds_per_factor(interval_wall_seconds / static_cast<double>(interval_factors))
             << " wall s/f, "
             << format_seconds_per_factor(interval_cpu_seconds / static_cast<double>(interval_factors))
             << " CPU s/f";
    }

    double eta_seconds = estimate_eta_seconds(largest_prime, pmax, p_range_per_second);
    line << ", " << std::fixed << std::setprecision(1)
         << percent_done(pmin, pmax, largest_prime) << "% done, ETA ";
    if (std::isfinite(eta_seconds)) {
        line << format_eta_duration(eta_seconds);
        std::string finish_time = format_eta_finish_time(eta_seconds);
        if (!finish_time.empty()) line << " (finish " << finish_time << ")";
    } else {
        line << "n/a";
    }
    line << ".";
    std::cout << line.str() << '\n' << std::flush;
}

struct EfficiencyStatus {
    bool stop = false;
    bool window_ready = false;
    uint64_t window_removed = 0;
    double idle_seconds = 0.0;
    double average_seconds_per_factor = 0.0;
    std::string reason;
};

class EfficiencyMonitor {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    EfficiencyMonitor(const Options& opt, TimePoint start)
        : enabled_(opt.efficiency_enabled),
          max_factor_seconds_(opt.max_factor_seconds),
          max_average_factor_seconds_(opt.max_average_factor_seconds),
          window_seconds_(opt.efficiency_window_minutes * 60.0),
          start_(start), last_removal_(start) {}

    bool enabled() const { return enabled_; }

    EfficiencyStatus observe(TimePoint now, uint64_t newly_removed) {
        EfficiencyStatus status;
        if (!enabled_) return status;

        if (newly_removed != 0) {
            samples_.push_back({now, newly_removed});
            window_removed_ += newly_removed;
            last_removal_ = now;
        }

        const auto window = std::chrono::duration<double>(window_seconds_);
        const auto cutoff = now - std::chrono::duration_cast<Clock::duration>(window);
        while (!samples_.empty() && samples_.front().when < cutoff) {
            window_removed_ -= samples_.front().removed;
            samples_.pop_front();
        }

        status.window_removed = window_removed_;
        status.idle_seconds = std::chrono::duration<double>(now - last_removal_).count();
        const double elapsed = std::chrono::duration<double>(now - start_).count();
        status.window_ready = elapsed >= window_seconds_;
        status.average_seconds_per_factor = window_removed_ == 0
            ? std::numeric_limits<double>::infinity()
            : window_seconds_ / static_cast<double>(window_removed_);

        if (status.idle_seconds > max_factor_seconds_) {
            status.stop = true;
            std::ostringstream oss;
            oss << "no newly removed term for " << std::fixed
                << std::setprecision(3) << status.idle_seconds
                << "s, limit=" << std::defaultfloat << std::setprecision(6)
                << max_factor_seconds_ << "s";
            status.reason = oss.str();
            return status;
        }

        if (status.window_ready &&
            status.average_seconds_per_factor > max_average_factor_seconds_) {
            status.stop = true;
            std::ostringstream oss;
            oss << "rolling " << std::defaultfloat << std::setprecision(6)
                << window_seconds_ / 60.0 << "m window removed "
                << status.window_removed << " term(s), average=";
            if (std::isfinite(status.average_seconds_per_factor))
                oss << std::defaultfloat << std::setprecision(6)
                    << status.average_seconds_per_factor << "s/factor";
            else
                oss << "infinite s/factor";
            oss << ", limit=" << std::defaultfloat << std::setprecision(6)
                << max_average_factor_seconds_ << "s/factor";
            status.reason = oss.str();
        }
        return status;
    }

private:
    struct Sample {
        TimePoint when;
        uint64_t removed;
    };

    bool enabled_ = false;
    double max_factor_seconds_ = 0.0;
    double max_average_factor_seconds_ = 0.0;
    double window_seconds_ = 0.0;
    TimePoint start_{};
    TimePoint last_removal_{};
    std::deque<Sample> samples_;
    uint64_t window_removed_ = 0;
};

static uint64_t largest_prime_in_interval(uint64_t lo, uint64_t hi, uint64_t fallback) {
    if (hi < lo) return fallback;
    if (hi == 2ULL) return 2ULL;
    uint64_t q = (hi & 1ULL) ? hi : (hi - 1ULL);
    while (q >= lo) {
        if (is_prime_mr(q)) return q;
        if (q < 2ULL) break;
        q -= 2ULL;
    }
    return fallback;
}

static uint64_t run_sieve(Problem& p) {
    uint64_t initial_terms = active_terms(p);
    uint64_t largest_prime = p.opt.min_prime;
    uint64_t primes_tested = 0;
    uint64_t factors_found = 0;
    uint64_t gpu_primes = 0, cpu_primes = 0;
    uint64_t gpu_batches = 0;
    double generator_wait_seconds = 0.0;
    double gpu_backpressure_seconds = 0.0;
    double gpu_h2d_ms = 0.0, gpu_reset_ms = 0.0;
    uint64_t gpu_h2d_bytes = 0;
    double gpu_kernel_ms = 0.0, gpu_d2h_ms = 0.0, gpu_total_ms = 0.0;
    double gpu_primegen_ms = 0.0;
    auto start = std::chrono::steady_clock::now();
    EfficiencyMonitor efficiency(p.opt, start);
    EfficiencyStatus efficiency_status;
    bool efficiency_stopped = false;
    uint64_t efficiency_trigger_prime = 0;
    auto last_report_wall = start;
    auto next_report_wall = start + std::chrono::seconds(p.opt.progress_seconds);
    double last_report_cpu_seconds = process_cpu_seconds();
    uint64_t last_report_factors = 0;
    uint64_t last_report_primes = 0;

    struct RateSample {
        std::chrono::steady_clock::time_point wall;
        uint64_t primes_tested;
        uint64_t largest_prime;
    };
    struct RollingRates {
        double primes_per_second = 0.0;
        double p_range_per_second = 0.0;
    };

    std::deque<RateSample> rate_samples;
    rate_samples.push_back({start, 0, p.opt.min_prime});

    auto rolling_rates = [&](std::chrono::steady_clock::time_point now) {
        rate_samples.push_back({now, primes_tested, largest_prime});
        while (rate_samples.size() > 60) rate_samples.pop_front();
        const RateSample& first = rate_samples.front();
        double seconds = std::chrono::duration<double>(now - first.wall).count();

        RollingRates result;
        if (seconds > 0.0) {
            result.primes_per_second =
                static_cast<double>(primes_tested - first.primes_tested) / seconds;
            if (largest_prime >= first.largest_prime) {
                long double p_delta = static_cast<long double>(largest_prime - first.largest_prime);
                result.p_range_per_second = static_cast<double>(p_delta / seconds);
            }
        }
        return result;
    };

    auto maybe_report = [&](bool force) {
        if (p.opt.quiet) return;
        auto now = std::chrono::steady_clock::now();
        if (!force && now < next_report_wall) return;
        if (primes_tested == last_report_primes) return;
        double now_cpu = process_cpu_seconds();
        double interval_wall = std::chrono::duration<double>(now - last_report_wall).count();
        RollingRates rates = rolling_rates(now);
        print_progress_line(largest_prime, p.opt.min_prime, p.opt.max_prime,
                            rates.primes_per_second, rates.p_range_per_second,
                            factors_found,
                            factors_found - last_report_factors,
                            interval_wall,
                            std::max(0.0, now_cpu - last_report_cpu_seconds));
        last_report_wall = now;
        last_report_cpu_seconds = now_cpu;
        last_report_factors = factors_found;
        last_report_primes = primes_tested;
        next_report_wall = now + std::chrono::seconds(p.opt.progress_seconds);
    };

    auto observe_efficiency = [&](uint64_t newly_removed) {
        if (!efficiency.enabled() || efficiency_stopped || g_interrupted) return;
        efficiency_status = efficiency.observe(std::chrono::steady_clock::now(), newly_removed);
        if (efficiency_status.stop) {
            efficiency_stopped = true;
            efficiency_trigger_prime = largest_prime;
        }
    };

    const uint64_t gpu_start_excl = std::max(p.opt.min_prime, p.opt.cpu_small_prime);
    const uint64_t gpu_span = (p.opt.max_prime > gpu_start_excl) ? (p.opt.max_prime - gpu_start_excl) : 0ULL;
    bool use_gpu_primegen = false;
    std::unique_ptr<GpuSieve> gpu;
#if GPRSVK_OPT_GPU_PRIMES
    if (p.opt.prime_mode == PrimeMode::Gpu) {
        use_gpu_primegen = (gpu_span > 0ULL);
    } else if (p.opt.prime_mode == PrimeMode::Auto && gpu_span >= 2000000ULL) {
        PrimeSieveRuntime probe_ps;
        if (!probe_ps.available()) {
            use_gpu_primegen = true;
        } else {
            gpu = std::make_unique<GpuSieve>(p);
            const uint64_t mid_p = gpu_start_excl + (gpu_span / 2ULL);
            const uint64_t probe_lo = std::max<uint64_t>(gpu_start_excl + 1ULL,
                                                         (mid_p > 64000000ULL) ? (mid_p - 32000000ULL) : (gpu_start_excl + 1ULL));
            const uint64_t gpu_probe_hi = std::min<uint64_t>(p.opt.max_prime, probe_lo + 32000000ULL);
            const double gpu_pps = gpu->probe_gpu_bpsw_pps(probe_lo, gpu_probe_hi);

            unsigned hw_t = std::thread::hardware_concurrency();
            if (hw_t == 0) hw_t = 1;
            const uint32_t probe_threads = (p.opt.prime_threads == 0)
                ? std::max<uint32_t>(1, std::min<uint32_t>(16, hw_t >= 4 ? hw_t / 2 : hw_t))
                : p.opt.prime_threads;
            const uint64_t cpu_probe_span = std::min<uint64_t>(gpu_span,
                std::max<uint64_t>(32000000ULL, static_cast<uint64_t>(probe_threads) * 8000000ULL));
            const uint64_t cpu_probe_hi = std::min<uint64_t>(p.opt.max_prime, probe_lo + cpu_probe_span);
            const uint64_t slice = std::max<uint64_t>(1000000ULL, (cpu_probe_hi - probe_lo + probe_threads) / probe_threads);

            // Scale probe span so steady-state sieving dominates over one-time sqrt(p) iterator init
            const uint64_t warm_slice = std::max<uint64_t>(16000000ULL, slice);
            const uint64_t real_cpu_hi = std::min<uint64_t>(p.opt.max_prime,
                probe_lo + std::min<uint64_t>(gpu_span, static_cast<uint64_t>(probe_threads) * warm_slice));
            const uint64_t r_slice = std::max<uint64_t>(2000000ULL, (real_cpu_hi - probe_lo + probe_threads) / probe_threads);
            std::atomic<uint64_t> cpu_cnt{0};
            std::atomic<uint32_t> ready_cnt{0};
            std::atomic<bool> go_flag{false};
            std::chrono::steady_clock::time_point t_cpu0;
            std::vector<std::thread> workers;
            uint32_t active_threads = 0;
            for (uint32_t ti = 0; ti < probe_threads; ++ti) {
                const uint64_t slo = probe_lo + static_cast<uint64_t>(ti) * r_slice;
                if (slo > real_cpu_hi) break;
                ++active_threads;
            }
            workers.reserve(active_threads);
            for (uint32_t ti = 0; ti < active_threads; ++ti) {
                const uint64_t slo = probe_lo + static_cast<uint64_t>(ti) * r_slice;
                const uint64_t shi = std::min<uint64_t>(real_cpu_hi, slo + r_slice - 1ULL);
                workers.emplace_back([&, slo, shi] {
                    PrimeSieveIteratorAbi it{};
                    probe_ps.init_empty_iterator(&it);
                    probe_ps.jump_iterator(&it, slo - 1ULL, shi);
                    // Pull first span to finish lazy sqrt(p) initialization before timing steady-state!
                    auto sp0 = probe_ps.next_span(&it);
                    ready_cnt.fetch_add(1, std::memory_order_release);
                    while (!go_flag.load(std::memory_order_acquire)) std::this_thread::yield();
                    uint64_t local = 0;
                    if (sp0.second > 0 && sp0.first[sp0.second - 1] < shi) {
                        for (;;) {
                            const auto sp = probe_ps.next_span(&it);
                            const auto* end = sp.first + sp.second;
                            if (end[-1] == std::numeric_limits<uint64_t>::max()) break;
                            const auto* first = (sp.first[0] >= slo) ? sp.first : std::lower_bound(sp.first, end, slo);
                            const auto* stop  = (end[-1] <= shi) ? end : std::upper_bound(first, end, shi);
                            local += static_cast<uint64_t>(stop - first);
                            if (stop != end) break;
                        }
                    }
                    probe_ps.free_iterator(&it);
                    cpu_cnt.fetch_add(local, std::memory_order_relaxed);
                });
            }
            while (ready_cnt.load(std::memory_order_acquire) < active_threads) std::this_thread::yield();
            t_cpu0 = std::chrono::steady_clock::now();
            go_flag.store(true, std::memory_order_release);
            for (auto& th : workers) th.join();
            const double cpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();
            const double cpu_pps = (cpu_s > 0.0) ? (static_cast<double>(cpu_cnt.load()) / cpu_s) : 0.0;
            const double eff_cpu_pps = std::min(cpu_pps, 3.5e9);
            use_gpu_primegen = (gpu_pps > eff_cpu_pps * 1.05);
            if (!p.opt.quiet) {
                std::cout << "Auto prime-generator probe (@p=" << probe_lo << "): libprimesieve="
                          << std::fixed << std::setprecision(1) << (cpu_pps / 1.0e6) << "M p/s ("
                          << probe_threads << " thr) vs GPU-BPSW=" << (gpu_pps / 1.0e6)
                          << "M p/s -> selected " << (use_gpu_primegen ? "gpu (VRAM BPSW)" : "primesieve (Compact16 H2D)") << "\n";
            }
            if (!use_gpu_primegen) {
                gpu->shutdown_gpu_primegen();
                if (p.opt.min_prime < p.opt.cpu_small_prime) gpu.reset();
            }
        }
    }
#endif

    if (use_gpu_primegen) {
        const uint64_t cpu_hi = std::min(p.opt.max_prime, p.opt.cpu_small_prime);
        if (cpu_hi > p.opt.min_prime) {
            std::vector<uint32_t> small_ps = segmented_base_primes(static_cast<uint32_t>(cpu_hi), p.opt.segment_mib);
            const uint64_t factors_before = factors_found;
            for (uint32_t q : small_ps) {
                if (g_interrupted || efficiency_stopped) break;
                if (q <= p.opt.min_prime) continue;
                factors_found += sieve_prime_host(p, q);
                ++primes_tested;
                ++cpu_primes;
                largest_prime = q;
            }
            observe_efficiency(factors_found - factors_before);
            maybe_report(false);
        }

        uint64_t next_lo = std::max(p.opt.min_prime, p.opt.cpu_small_prime) + 1ULL;
        if (!g_interrupted && !efficiency_stopped && next_lo <= 2ULL && p.opt.max_prime >= 2ULL) {
            factors_found += sieve_prime_host(p, 2ULL);
            ++primes_tested;
            ++cpu_primes;
            largest_prime = 2ULL;
            next_lo = 3ULL;
        }
        if ((next_lo & 1ULL) == 0ULL) ++next_lo;

        if (!g_interrupted && !efficiency_stopped && next_lo <= p.opt.max_prime) {
            if (gpu && (cpu_primes > 0)) { gpu->shutdown_gpu_primegen(); gpu.reset(); }
            if (!gpu) gpu = std::make_unique<GpuSieve>(p);
            gpu->init_gpu_primegen();
            if (!p.opt.quiet) {
                std::cout << "Prime generator: on-GPU 3-stage deterministic BPSW (wheel1155 + SMEM q<="
                          << GPU_STAGE0_SMALL_LIMIT << " + SPRP-2 + split D=5/gen Lucas Ladder, zero-H2D)\n";
            }

            const uint64_t max_chunk_span = (static_cast<uint64_t>(gpu->gpu_chunk_odds()) << 1) - 2ULL;
            auto next_chunk_hi = [&](uint64_t lo) -> uint64_t {
                uint64_t hi = (p.opt.max_prime - lo > max_chunk_span) ? (lo + max_chunk_span) : p.opt.max_prime;
                if (lo <= UINT32_MAX && hi > UINT32_MAX) hi = UINT32_MAX;
                if ((hi & 1ULL) == 0ULL && hi > lo) --hi;
                return hi;
            };

            bool slot_busy[2] = {false, false};
            int cur_slot = 0;

            auto retire_gpu_slot = [&](int sid, bool eval_eff) {
                auto c = gpu->retire_gpu_prime_chunk(sid);
                slot_busy[sid] = false;
                primes_tested += c.prime_count;
                gpu_primes += c.prime_count;
                factors_found += c.removed;
                if (c.prime_count > 0u) {
                    largest_prime = largest_prime_in_interval(c.chunk_lo, c.chunk_hi, largest_prime);
                }
                ++gpu_batches;
                gpu_primegen_ms += c.gen_ms;
                gpu_kernel_ms += c.sieve_ms;
                gpu_total_ms += (c.gen_ms + c.sieve_ms);
                if (eval_eff) observe_efficiency(c.removed);
            };

            while (!g_interrupted && !efficiency_stopped && next_lo <= p.opt.max_prime) {
                if (slot_busy[cur_slot]) {
                    retire_gpu_slot(cur_slot, true);
                    if (g_interrupted || efficiency_stopped) break;
                }
                const uint64_t hi = next_chunk_hi(next_lo);
                gpu->submit_gpu_prime_chunk(cur_slot, next_lo, hi);
                slot_busy[cur_slot] = true;
                next_lo = (hi >= p.opt.max_prime || hi > PMAX_MAX - 2ULL) ? (p.opt.max_prime + 1ULL) : (hi + 2ULL);
                cur_slot ^= 1;
                maybe_report(false);
            }
            for (int k = 0; k < 2; ++k) {
                int sid = (cur_slot + k) & 1;
                if (slot_busy[sid]) retire_gpu_slot(sid, !g_interrupted && !efficiency_stopped);
            }
        }
    } else {
        if (!gpu && p.opt.min_prime >= p.opt.cpu_small_prime && p.opt.max_prime > p.opt.cpu_small_prime)
            gpu = std::make_unique<GpuSieve>(p);

        PrimeStream stream(p.opt.min_prime, p.opt.max_prime, p.opt.batch_primes,
                           p.opt.prime_mode, p.opt.mr_switch_sqrt, p.opt.segment_mib,
                           p.opt.prime_threads, p.opt.prime_region_batches,
                           p.opt.prime_prefetch, p.opt.cuda_streams, p.opt.quiet, p.opt.device,
                           p.opt.cpu_small_prime);
        if (!p.opt.quiet) {
            std::cout << "Prime generator: " << stream.description() << "\n"
                      << "Prime pipeline: " << p.opt.prime_prefetch
                      << " prefetched batch" << (p.opt.prime_prefetch == 1 ? "" : "es") << "\n";
            if (efficiency.enabled()) {
                std::cout << "Lowest acceptable efficiency: no-factor limit="
                          << p.opt.max_factor_seconds << "s, rolling average limit="
                          << p.opt.max_average_factor_seconds << "s/factor, window="
                          << p.opt.efficiency_window_minutes << "m, automatic pmax="
                          << p.opt.max_prime << "\n";
            }
        }

        PrimeBatchPipeline pipeline(stream, p.opt.prime_prefetch);

        auto retire_one = [&](bool evaluate_efficiency, bool allow_report) {
            auto wait_start = std::chrono::steady_clock::now();
            GpuCompletion c = gpu->retire_oldest();
            gpu_backpressure_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wait_start).count();
            primes_tested += c.prime_count;
            gpu_primes += c.prime_count;
            factors_found += c.removed;
            largest_prime = c.last_prime;
            ++gpu_batches;
            gpu_h2d_ms += c.h2d_ms;
            gpu_h2d_bytes += c.h2d_bytes;
            gpu_reset_ms += c.reset_ms;
            gpu_kernel_ms += c.kernel_ms;
            gpu_d2h_ms += c.d2h_ms;
            gpu_total_ms += c.total_device_ms;
            if (evaluate_efficiency) observe_efficiency(c.removed);
            if (allow_report) maybe_report(false);
        };

        auto drain_gpu = [&](bool evaluate_efficiency) {
            while (gpu && gpu->in_flight() != 0) retire_one(evaluate_efficiency, true);
        };

        PrimeBatch batch;
        while (!g_interrupted && !efficiency_stopped &&
               pipeline.next(batch, generator_wait_seconds)) {
            if (batch.empty()) continue;

            size_t first_gpu_index = 0;
            if (batch.last() <= p.opt.cpu_small_prime) {
                first_gpu_index = batch.count;
            } else if (batch.first() <= p.opt.cpu_small_prime) {
                first_gpu_index = static_cast<size_t>(
                    std::upper_bound(batch.data, batch.data + batch.count,
                                     p.opt.cpu_small_prime) - batch.data);
            }

            if (first_gpu_index != 0) {
                drain_gpu(true);
                if (efficiency_stopped) break;
                const uint64_t factors_before_cpu = factors_found;
                for (size_t i = 0; i < first_gpu_index; ++i) {
                    uint64_t q = batch.data[i];
                    factors_found += sieve_prime_host(p, q);
                    ++primes_tested;
                    ++cpu_primes;
                    largest_prime = q;
                }
                observe_efficiency(factors_found - factors_before_cpu);
                maybe_report(false);
                if (efficiency_stopped) break;
            }

            if (first_gpu_index != batch.count) {
                if (!gpu) gpu = std::make_unique<GpuSieve>(p);
                while (!efficiency_stopped && gpu->in_flight() >= gpu->capacity())
                    retire_one(true, false);
                if (efficiency_stopped) break;
                if (batch.compact16) {
                    gpu->submit(batch, 0, batch.count);
                } else {
                    const uint64_t* ptr = batch.data + first_gpu_index;
                    const size_t cnt = batch.count - first_gpu_index;
                    if (ptr[0] <= UINT32_MAX && ptr[cnt - 1] > UINT32_MAX) {
                        size_t split = static_cast<size_t>(
                            std::upper_bound(ptr, ptr + cnt, static_cast<uint64_t>(UINT32_MAX)) - ptr);
                        gpu->submit(batch, first_gpu_index, split);
                        while (!efficiency_stopped && gpu->in_flight() >= gpu->capacity())
                            retire_one(true, false);
                        if (!efficiency_stopped)
                            gpu->submit(batch, first_gpu_index + split, cnt - split);
                    } else {
                        gpu->submit(batch, first_gpu_index, cnt);
                    }
                }
                maybe_report(false);
            }
        }

        drain_gpu(!g_interrupted && !efficiency_stopped);
        if (!p.opt.quiet && stream.pinned_region_buffers() != 0) {
            double gib = static_cast<double>(stream.pinned_region_bytes()) /
                         (1024.0 * 1024.0 * 1024.0);
            std::cout << "Prime host pool: " << stream.pinned_region_buffers()
                      << "/" << stream.pinned_region_pool_limit()
                      << " pinned regions, " << std::fixed << std::setprecision(2) << gib
                      << " GiB allocated, growths="
                      << stream.pinned_region_growths() << ".\n";
        }
    }

    if (gpu) gpu->download();
    maybe_report(true);

    if (efficiency_stopped) {
        std::cout << "Stopped by lowest acceptable efficiency at p="
                  << efficiency_trigger_prime << ": " << efficiency_status.reason << ".";
        if (largest_prime > efficiency_trigger_prime)
            std::cout << " Drained already submitted CUDA work through p="
                      << largest_prime << ".";
        std::cout << "\n";
    } else if (g_interrupted) {
        std::cout << "Interrupted by signal after p=" << largest_prime << ".\n";
    }

    uint64_t remaining = active_terms(p);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "Finished through p=" << largest_prime << " in " << format_duration(sec)
              << "; primes tested=" << primes_tested << " (CPU " << cpu_primes
              << ", GPU " << gpu_primes << "); removed=" << (initial_terms - remaining)
              << "; remaining=" << remaining << ".\n";
    if (!p.opt.quiet) {
        double staging_seconds = gpu ? gpu->staging_seconds() : 0.0;
        double host_active_seconds = std::max(0.0,
            sec - generator_wait_seconds - gpu_backpressure_seconds);
        std::cout << "Timing (overlap-aware; fields are not additive): producer wait="
                  << std::fixed << std::setprecision(2) << generator_wait_seconds
                  << "s, GPU backpressure wait=" << gpu_backpressure_seconds
                  << "s, host active=" << host_active_seconds
                  << "s, fallback staging=" << staging_seconds << "s.\n";
        if (gpu && !use_gpu_primegen) {
            std::cout << "Prime batch path: direct pinned="
                      << gpu->direct_pinned_batches()
                      << ", fallback staged=" << gpu->fallback_staged_batches()
                      << ".\n";
        }
        if (gpu_batches != 0) {
            double kernel_rate = gpu_kernel_ms > 0.0
                ? static_cast<double>(gpu_primes) / (gpu_kernel_ms / 1000.0) : 0.0;
            if (use_gpu_primegen) {
                double gen_rate = gpu_primegen_ms > 0.0
                    ? static_cast<double>(gpu_primes) / (gpu_primegen_ms / 1000.0) : 0.0;
                std::cout << "CUDA events (2 GPU-primegen streams, " << gpu_batches
                          << " chunks): primegen=" << std::setprecision(3) << gpu_primegen_ms / 1000.0
                          << "s (" << std::setprecision(2) << gen_rate / 1.0e6
                          << "M p/s), kernel=" << std::setprecision(3) << gpu_kernel_ms / 1000.0
                          << "s (" << std::setprecision(2) << kernel_rate / 1.0e6
                          << "M p/s), stream-total=" << std::setprecision(3) << gpu_total_ms / 1000.0 << "s.\n";
            } else {
                double h2d_gbps = gpu_h2d_ms > 0.0
                    ? (static_cast<double>(gpu_h2d_bytes) / 1.0e9) /
                      (gpu_h2d_ms / 1000.0) : 0.0;
                std::cout << "CUDA events (summed across " << p.opt.cuda_streams
                          << " stream" << (p.opt.cuda_streams == 1 ? "" : "s") << ", "
                          << gpu_batches << " batches): H2D=" << std::setprecision(3) << gpu_h2d_ms / 1000.0
                          << "s (" << std::setprecision(2) << h2d_gbps << " GB/s), reset="
                          << std::setprecision(3) << gpu_reset_ms / 1000.0
                          << "s, kernel=" << gpu_kernel_ms / 1000.0
                          << "s (" << std::setprecision(2) << kernel_rate / 1.0e6
                          << "M p/s), D2H=" << std::setprecision(3) << gpu_d2h_ms / 1000.0
                          << "s, stream-total=" << gpu_total_ms / 1000.0 << "s.\n";
            }
        }
    }
    return largest_prime;
}

static int run_selftest(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    std::vector<uint64_t> primes_t0 = {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 17ULL, 797ULL, 65521ULL, 65537ULL, 4294967291ULL};
    std::vector<uint64_t> primes_t1;
    auto push_primes = [](std::vector<uint64_t>& dst, uint64_t start, int64_t step, int want) {
        int found = 0;
        uint64_t x = start | 1ULL;
        while (found < want) {
            if (x >= 3 && x <= PMAX_MAX && is_prime_mr(x)) {
                dst.push_back(x);
                ++found;
            }
            x = static_cast<uint64_t>(static_cast<int64_t>(x) + 2 * step);
        }
    };
    push_primes(primes_t1, UINT64_C(4294967311), +1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 44) - 1, -1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 44) + 1, +1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 52) + 1, +1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 53) + 1, +1, 4);
    push_primes(primes_t1, UINT64_C(31000000000000001), +1, 6);
    push_primes(primes_t1, (UINT64_C(1) << 60) + 1, +1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 61) - 1, -1, 4);
    push_primes(primes_t1, (UINT64_C(1) << 61) + 1, +1, 4);
    push_primes(primes_t1, PMAX_MAX, -1, 6);

    for (uint32_t d : {2u, 3u, 4u, 6u, 10u, 799u, 65537u, 510510u, 1048576u, 2147483647u, BMAX_MAX}) {
        BaseDivMagic m = make_base_div_magic(d);
        const uint64_t xs[] = {
            UINT64_C(0), UINT64_C(1), static_cast<uint64_t>(d - 1u),
            static_cast<uint64_t>(d), static_cast<uint64_t>(d) + UINT64_C(1),
            UINT64_C(31000000000000001), (UINT64_C(1) << 61) - UINT64_C(1), PMAX_MAX
        };
        for (uint64_t x : xs) {
            uint64_t hi = 0;
#if defined(_MSC_VER) && defined(_M_X64)
            (void)_umul128(x, m.magic, &hi);
#elif defined(__SIZEOF_INT128__)
            hi = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * m.magic) >> 64);
#else
            hi = 0;
#endif
            if (hi != 0 || x < d) {
                const uint64_t got = hi >> m.shift;
                if (got != x / d) fail("udiv64_const_62 magic mismatch for d=" + std::to_string(d));
            }
        }
    }

    // Verify to_mont_newton AND compute_mont_one_gt32 across 64-bit boundary primes
    {
        std::vector<uint64_t> ps, as;
        for (uint64_t p : primes_t1) {
            const uint64_t as_cand[] = {
                UINT64_C(1), UINT64_C(2), p - UINT64_C(1), p >> 1, (p / UINT64_C(799)) | UINT64_C(1)
            };
            for (uint64_t a : as_cand) {
                ps.push_back(p);
                as.push_back(a);
            }
        }
        DeviceBuffer<uint64_t> d_ps(ps.size()), d_as(as.size()), d_out(ps.size()), d_one(ps.size());
        CUDA_CHECK(cudaMemcpy(d_ps.ptr, ps.data(), ps.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_as.ptr, as.data(), as.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        to_mont_selftest_kernel<<<static_cast<unsigned>((ps.size() + 127) / 128), 128>>>(
            d_ps.ptr, d_as.ptr, d_out.ptr, d_one.ptr, static_cast<uint32_t>(ps.size()));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> got(ps.size()), got_one(ps.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.ptr, ps.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_one.data(), d_one.ptr, ps.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ps.size(); ++i) {
            const uint64_t rmod = (UINT64_C(0) - ps[i]) % ps[i];
            const uint64_t exp = mul_mod_host(as[i], rmod, ps[i]);
            if (got[i] != exp) fail("to_mont_newton mismatch at p=" + std::to_string(ps[i]));
            if (got_one[i] != rmod) fail("compute_mont_one_gt32 mismatch at p=" + std::to_string(ps[i]));
        }
    }

    size_t comparisons = 0;
    auto check_case = [&](const std::vector<uint64_t>& ps, uint32_t base, uint32_t n, int tier, bool is_b2) {
        DeviceBuffer<uint64_t> d_p(ps.size());
        DeviceBuffer<uint64_t> d_out(ps.size());
        DeviceBuffer<uint2> d_lut2;
        if (!is_b2) build_base_inv_lut2(base, d_lut2);
        CUDA_CHECK(cudaMemcpy(d_p.ptr, ps.data(), ps.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        const unsigned blocks = static_cast<unsigned>((ps.size() + 127) / 128);
        const BaseDivMagic bdiv = make_base_div_magic(base);
        const WinSchedule sc = make_win_schedule(n, GPRSVK_OPT_WINDOW);
        CUDA_CHECK(cudaMemcpyToSymbol(c_win_sched, &sc, sizeof(sc)));
        if (is_b2) {
            if (tier == 0) bn_selftest_kernel<0, true><<<blocks, 128>>>(d_p.ptr, ps.size(), base, n, bdiv, nullptr, d_out.ptr);
            else           bn_selftest_kernel<1, true><<<blocks, 128>>>(d_p.ptr, ps.size(), base, n, bdiv, nullptr, d_out.ptr);
        } else {
            if (tier == 0) bn_selftest_kernel<0, false><<<blocks, 128>>>(d_p.ptr, ps.size(), base, n, bdiv, d_lut2.ptr, d_out.ptr);
            else           bn_selftest_kernel<1, false><<<blocks, 128>>>(d_p.ptr, ps.size(), base, n, bdiv, d_lut2.ptr, d_out.ptr);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint64_t> actual(ps.size(), 0);
        CUDA_CHECK(cudaMemcpy(actual.data(), d_out.ptr, ps.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ps.size(); ++i) {
            const uint64_t p = ps[i];
            const uint64_t bmod = pow_mod_host(base, n, p);
            const uint64_t expected = (p == 2ULL) ? (bmod & 1ULL) : inverse_mod_host(bmod, p);
            if (actual[i] != expected) {
                std::ostringstream oss;
                oss << "GPRSV_K selftest mismatch for " << base << "^" << n
                    << " p=" << p << " tier=" << tier
                    << " got=" << actual[i] << " expected=" << expected;
                fail(oss.str());
            }
            ++comparisons;
        }
    };

    for (uint32_t n : {1u, 2u, 7u, 31u, 64u, 1000u, 325799u, 1000000u, NMAX_MAX}) {
        check_case(primes_t0, 2u, n, 0, true);
        check_case(primes_t1, 2u, n, 1, true);
    }
    for (uint32_t base : {3u, 6u, 10u, 799u, 65537u, 510510u, BMAX_MAX}) {
        for (uint32_t n : {1u, 5u, 100u, 325799u, 510510u}) {
            check_case(primes_t0, base, n, 0, false);
            check_case(primes_t1, base, n, 1, false);
        }
    }

    // Verify split D=5/gen GPU deterministic BPSW prime generator parity vs CPU is_prime_mr
    {
        DeviceBuffer<GpuSieveSmallPrime> d_sp;
        uint32_t sp_cnt = 0;
        init_gpu_wheel_and_small_primes(d_sp, sp_cnt);
        DeviceBuffer<uint32_t> d_s1(131072), d_s2_d5(131072), d_s2_gen(131072), d_cnts(4);
        DeviceBuffer<uint64_t> d_pr(131072);
        const std::pair<uint64_t, uint64_t> spans[] = {
            {3ULL, 50001ULL},
            {UINT64_C(4294950001), UINT64_C(4294967295)},
            {UINT64_C(4294967297), UINT64_C(4295067297)},
            {UINT64_C(31000000000000001), UINT64_C(31000000000100001)},
            {(UINT64_C(1) << 61) - 100001ULL, (UINT64_C(1) << 61) - 1ULL},
        };
        for (auto [lo, hi] : spans) {
            const uint32_t total_odds = static_cast<uint32_t>(((hi - lo) >> 1) + 1ULL);
            const uint32_t s0_blks = (total_odds + GPU_STAGE0_TILE_ODDS - 1u) / GPU_STAGE0_TILE_ODDS;
            CUDA_CHECK(cudaMemset(d_cnts.ptr, 0, 4u * sizeof(uint32_t)));
            gprsvk_presieve_stage0<<<s0_blks, 256>>>(lo, total_odds, d_sp.ptr, sp_cnt, GPU_STAGE0_SMALL_LIMIT,
                                                     d_s1.ptr, d_cnts.ptr + 0);
            gprsvk_sprp2_stage1<<<256, 128>>>(lo, d_s1.ptr, d_cnts.ptr + 0,
                                              d_s2_d5.ptr, d_cnts.ptr + 1,
                                              d_s2_gen.ptr, d_cnts.ptr + 2);
            if (hi > UINT32_MAX) {
                gprsvk_bpsw_stage2_d5<<<256, 128>>>(lo, d_s2_d5.ptr, d_cnts.ptr + 1, d_pr.ptr, d_cnts.ptr + 3);
            }
            gprsvk_bpsw_stage2_gen<<<256, 128>>>(lo, d_s2_gen.ptr, d_cnts.ptr + 2, d_pr.ptr, d_cnts.ptr + 3);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            uint32_t cnt = 0;
            CUDA_CHECK(cudaMemcpy(&cnt, d_cnts.ptr + 3, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            std::vector<uint64_t> got(cnt);
            if (cnt) CUDA_CHECK(cudaMemcpy(got.data(), d_pr.ptr, cnt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            std::sort(got.begin(), got.end());
            std::vector<uint64_t> exp;
            for (uint64_t q = lo; q <= hi; q += 2ULL) if (is_prime_mr(q)) exp.push_back(q);
            if (got != exp) {
                fail("GPU BPSW primegen parity mismatch in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                     "] got=" + std::to_string(got.size()) + " exp=" + std::to_string(exp.size()));
            }
            comparisons += exp.size();
        }
    }

    // End-to-end exact factor regression at p > 3e16 and p ~ 2^62-1 via twinsieve_kernel_t + factor_is_valid
    {
        for (uint32_t base : {2u, 799u, 510510u}) {
            const uint32_t n = (base == 2u) ? 1000000u : 325799u;
            for (uint64_t p_hi : {primes_t1[18], primes_t1.back()}) {
                const uint64_t bm = pow_mod_host(base, n, p_hi);
                const uint64_t inv = inverse_mod_host(bm, p_hi);
                if (inv == 0ULL) continue;
                const uint64_t k_hit = inv;
                Problem pr;
                pr.opt.base = base; pr.opt.n = n;
                pr.opt.min_k = (k_hit > UINT64_C(64)) ? (k_hit - UINT64_C(64)) : UINT64_C(1);
                pr.opt.max_k = std::min<uint64_t>(KMAX_MAX, k_hit + UINT64_C(64));
                pr.opt.only_twins = false;
                pr.opt.device = device;
                pr.opt.quiet = true;
                pr.opt.verify_factors = true;
                pr.opt.output_factors = "mem";
                configure_parity(pr);
                if (((k_hit - pr.opt.min_k) % pr.stride) != 0ULL) continue;
                fill_bits(pr.minus_bits, pr.candidate_count, true);
                fill_bits(pr.plus_bits, pr.candidate_count, true);
                pr.minus_factor.assign(static_cast<size_t>(pr.candidate_count), 0ULL);
                pr.plus_factor.assign(static_cast<size_t>(pr.candidate_count), 0ULL);
                GpuSieve gpu(pr);
                std::vector<uint64_t> one_p = {p_hi};
                gpu.submit(one_p.data(), 1, nullptr, false);
                auto comp = gpu.retire_oldest();
                gpu.download();
                uint64_t idx = 0;
                if (!k_to_index(pr, k_hit, idx) || bit_test(pr.minus_bits, idx) ||
                    pr.minus_factor[static_cast<size_t>(idx)] != p_hi ||
                    !factor_is_valid(pr, p_hi, k_hit, -1)) {
                    fail("High-bit end-to-end factor regression failed at base=" +
                         std::to_string(base) + " p=" + std::to_string(p_hi));
                }
                ++comparisons;
            }
        }
    }

    std::cout << "GPRSV_K_SELFTEST_PASS comparisons=" << comparisons
              << " (b=2 shifted-exp + general bases incl. 510510/2^31 + to_mont_newton + split D=5/gen BPSW + p>3e16..2^62-1 factor verify)\n";
    return 0;
}

} // namespace twinsieve_cuda

void display_banner() {
    printf("%s\n","\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    printf("%s\n","       .oooooo.        ooooooooo.      ooooooooo.        .oooooo..o    oooooo     oooo       ");
    printf("%s\n","      d8P'  `Y8b       `888   `Y88.    `888   `Y88.     d8P'    `Y8     `888.     .8'        ");
    printf("%s\n","     888                888   .d88'     888   .d88'     Y88bo.           `888.   .8'         ");
    printf("%s\n","     888                888ooo88P'      888ooo88P'       `'Y8888o.        `888. .8'          ");
    printf("%s\n","     888     ooooo      888             888`88b.             `'Y88b        `888.8'           ");
    printf("%s\n","     `88.    .88'  .o.  888        .o.  888  `88b.  .o. oo     .d8P .o.     `888'    .o.     ");
    printf("%s\n","      `Y8bood8P'   Y8P o888o       Y8P o888o  o888o Y8P 8''88888P'  Y8P      `8'     Y8P     ");
    printf("%s\n","\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    printf("%s\n","                        Generalized-Proth/Riesel-Siever (k*b^n +/- 1)                        ");
    printf("                              Version %s CUDA by A.P. Dec 2026                              \n",
           twinsieve_cuda::APP_VERSION);
}

#include "console_utf8.hpp"

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    using namespace twinsieve_cuda;
    try {
        install_signal_handlers();
        Options opt;
        parse_options(argc, argv, opt);
        if (opt.version) { std::cout << APP_VERSION << '\n'; return 0; }
        if (opt.engine_info) {
            std::cout << "program=GPRSV_K version=" << APP_VERSION
                      << " form=k*b^n+/-1 mont=" << (GPRSVK_OPT_MM64 ? "mm64" : "fast62_ptx")
                      << " window=" << GPRSVK_OPT_WINDOW
                      << " shifted_b2=" << GPRSVK_OPT_SHIFTED_B2
                      << " b2_iter0=" << GPRSVK_OPT_B2_ITER0
                      << " newton_tomont=" << GPRSVK_OPT_NEWTON_TOMONT
                      << " lut2=" << GPRSVK_OPT_LUT2
                      << " ninv3=" << GPRSVK_OPT_NINV3
                      << " d5_ladder=" << GPRSVK_OPT_D5_LADDER
                      << " gpu_primegen=" << GPRSVK_OPT_GPU_PRIMES
                      << " pmax_cap=2^62-1\n";
            return 0;
        }
        if (!opt.quiet) display_banner();
        if (opt.help) { print_help(); return 0; }
        if (opt.selftest) { return run_selftest(opt.device); }

        Problem p; p.opt = std::move(opt);
        normalize_and_validate_problem(p);
        apply_factor_file(p);

        if (!p.opt.quiet) {
            std::cout << "GPRSV_K v" << APP_VERSION << "\n"
                      << p.opt.min_k << " <= k <= " << p.opt.max_k
                      << ", multiplier=" << term_multiplier_text(p)
                      << ", candidates=" << active_terms(p)
                      << ", p in (" << p.opt.min_prime << ", " << p.opt.max_prime << "]\n";
        }

        uint64_t largest = p.opt.min_prime;
        if (!p.opt.apply_and_exit) largest = run_sieve(p);
        write_terms(p, largest);
        uint64_t factors = write_factors(p);
        if (!p.opt.output_factors.empty()) std::cout << "Wrote " << factors << " new factors to " << p.opt.output_factors << ".\n";
        std::cout << "Wrote remaining terms to " << p.opt.output_terms << ".\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }
}
