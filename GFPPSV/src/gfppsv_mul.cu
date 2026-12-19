/*
   gfppsv_mul.cu

   SPDX-License-Identifier: GPL-2.0-or-later
   Copyright (C) 2026 AstralPrisma (A.P.).

   GFPPSV mul mode: CUDA sieve for k*n! +/- 1 and k*n# +/- 1 (migrated from GPRSV_K).
   Derived from GPLv2-or-later mtsieve twinsieve code (Copyright (C) Mark Rodenkirch, 2018).
*/

#include "gfppsv_mul.cuh"
#include "gfppsv_common.hpp"
#include "gfp_mul_rh_kernels.cuh"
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
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#if defined(__linux__)
#include <unistd.h>
#endif
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace gfppsv_mul_impl {
static bool bulk_prime_copy = true;
constexpr uint64_t KMAX_MAX = (UINT64_C(1) << 62);
constexpr uint64_t PMAX_MAX = (UINT64_C(1) << 62) - 1;
constexpr uint32_t NMAX_MAX = (UINT32_C(1) << 31);
constexpr uint64_t SIGN_BIT = UINT64_C(1) << 63;
enum class TermType : int { Unknown = 0, Primorial = 2, Factorial = 3 };
enum class FileFormat : int { Unknown = 0, ABCD, ABC };
enum class PrimeMode : int { Auto = 0, PrimeSieve, Segmented, MillerRabin, Gpu };
struct Options {
    uint64_t min_k = 0;
    uint64_t max_k = 0;
    uint32_t n = 0;
    TermType term_type = TermType::Unknown;
    FileFormat format = FileFormat::ABCD;
    bool only_twins = true;
    int sign_mask = 3; // bit 0 = -1, bit 1 = +1 (used when !only_twins)
    bool sign_explicit = false;
    std::string prime_library;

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
    int blocks = 0;                  // 0 = SM count * 8
    uint64_t batch_primes = UINT64_C(1) << 20;
    uint64_t cpu_small_prime = 100000;
    uint32_t segment_mib = 8;
    PrimeMode prime_mode = PrimeMode::Auto;
    uint64_t mr_switch_sqrt = 100000000;
    uint32_t prime_prefetch = 32;     // queued batch views generated ahead of the GPU
    uint32_t prime_threads = 0;       // 0 = auto (half logical CPUs, capped at 16)
    uint32_t prime_region_batches = 12; // batches generated per libprimesieve jump/init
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
    bool selftest = false;
};

struct Problem {
    Options opt;
    static constexpr uint64_t stride = 1;
    uint64_t candidate_count = 0;
    uint64_t input_sieved_to = 1;
    uint64_t exact_multiplier = 0; // 0 means larger than all tested p, not unknown
    bool exact_multiplier_known = false;
    std::vector<uint64_t> product_chunks;
    gfp_mul_rh::MulRhPlanHost rh_plan;

    std::vector<uint32_t> twin_bits;
    std::vector<uint32_t> minus_bits;
    std::vector<uint32_t> plus_bits;

    // Allocated only when -O/--outputfactors is used. In twin mode, bit 63
    // stores the sign (+1); a clear bit means -1.
    std::vector<uint64_t> twin_factor;
    std::vector<uint64_t> minus_factor;
    std::vector<uint64_t> plus_factor;
};

static bool is_interrupted() noexcept {
    return gfppsv::is_stop_requested();
}

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(msg);
}

[[noreturn]] static void fail_bn_belongs_to_gprsv(const std::string& detail) {
    fail("k*b^n +/- 1 sieving belongs to GPRSV_K, not GFPPSV (" + detail + ").");
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::ostringstream _oss; \
        _oss << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": " \
             << cudaGetErrorString(_e); \
        ::gfppsv_mul_impl::fail(_oss.str()); \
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
        if (a == "--selftest") { o.selftest = true; continue; }
        if (a == "-s" || a == "--independent") { o.only_twins = false; continue; }
        if (a == "-r" || a == "--remove") { fail_bn_belongs_to_gprsv("--remove"); }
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
        } else if ((a.rfind("-b", 0) == 0 && a.rfind("--", 0) != 0) || is_long("--base")) {
            fail_bn_belongs_to_gprsv("--base");
        } else if (a.rfind("-n", 0) == 0 && a.rfind("--", 0) != 0) {
            o.n = static_cast<uint32_t>(parse_u64(short_value('n'), 1, NMAX_MAX, "n"));
        } else if (is_long("--n") || is_long("--exp")) {
            o.n = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, a), 1, NMAX_MAX, "n"));
        } else if (a.rfind("-t", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = trim(short_value('t'));
            if (v == "1" || v == "bn" || v == "BN") fail_bn_belongs_to_gprsv("-t 1");
            else if (v == "2" || v == "primorial" || v == "#") o.term_type = TermType::Primorial;
            else if (v == "3" || v == "factorial" || v == "!") o.term_type = TermType::Factorial;
            else fail("termtype must be 2 (primorial) or 3 (factorial); k*b^n +/- 1 belongs to GPRSV_K");
        } else if (is_long("--termtype")) {
            std::string v = trim(option_value(i, argc, argv, a));
            if (v == "1" || v == "bn" || v == "BN") fail_bn_belongs_to_gprsv("--termtype 1");
            else if (v == "2" || v == "primorial" || v == "#") o.term_type = TermType::Primorial;
            else if (v == "3" || v == "factorial" || v == "!") o.term_type = TermType::Factorial;
            else fail("termtype must be 2 (primorial) or 3 (factorial); k*b^n +/- 1 belongs to GPRSV_K");
        } else if (is_long("--family")) {
            std::string v = trim(option_value(i, argc, argv, a));
            if (v == "factorial" || v == "!") o.term_type = TermType::Factorial;
            else if (v == "primorial" || v == "#") o.term_type = TermType::Primorial;
            else fail("family must be factorial or primorial");
        } else if (is_long("--sign")) {
            std::string v = trim(option_value(i, argc, argv, a));
            if (v == "+") { o.only_twins = false; o.sign_mask = 2; o.sign_explicit = true; }
            else if (v == "-") { o.only_twins = false; o.sign_mask = 1; o.sign_explicit = true; }
            else if (v == "both") { o.only_twins = false; o.sign_mask = 3; o.sign_explicit = true; }
            else fail("sign must be +, -, or both");
        } else if (a.rfind("-f", 0) == 0 && a.rfind("--", 0) != 0) {
            std::string v = short_value('f');
            if (v == "A") o.format = FileFormat::ABC;
            else if (v == "D") o.format = FileFormat::ABCD;
            else if (v == "N") fail_bn_belongs_to_gprsv("NewPGen format -f N");
            else fail("format must be A or D");
        } else if (is_long("--format")) {
            std::string v = option_value(i, argc, argv, a);
            if (v == "A") o.format = FileFormat::ABC;
            else if (v == "D") o.format = FileFormat::ABCD;
            else if (v == "N") fail_bn_belongs_to_gprsv("NewPGen format --format N");
            else fail("format must be A or D");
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
        } else if (is_long("--inputterms") || is_long("--input")) {
            o.input_terms = option_value(i, argc, argv, a);
        } else if (a.rfind("-o", 0) == 0 && a.rfind("--", 0) != 0) {
            o.output_terms = short_value('o');
        } else if (is_long("--outputterms") || is_long("--out")) {
            o.output_terms = option_value(i, argc, argv, a);
        } else if (a.rfind("-I", 0) == 0 && a.rfind("--", 0) != 0) {
            o.input_factors = short_value('I');
        } else if (is_long("--inputfactors")) {
            o.input_factors = option_value(i, argc, argv, a);
        } else if (a.rfind("-O", 0) == 0 && a.rfind("--", 0) != 0) {
            o.output_factors = short_value('O');
        } else if (is_long("--outputfactors") || is_long("--factors")) {
            o.output_factors = option_value(i, argc, argv, a);
        } else if (is_long("--primesieve-library")) {
            o.prime_library = option_value(i, argc, argv, a);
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
        } else if (is_long("--prime-generator") || is_long("--prime-mode")) {
            std::string v = option_value(i, argc, argv, a);
            if (v == "auto") o.prime_mode = PrimeMode::Auto;
            else if (v == "gpu" || v == "bpsw") o.prime_mode = PrimeMode::Gpu;
            else if (v == "primesieve" || v == "ps") o.prime_mode = PrimeMode::PrimeSieve;
            else if (v == "segmented") o.prime_mode = PrimeMode::Segmented;
            else if (v == "mr") o.prime_mode = PrimeMode::MillerRabin;
            else fail("prime-generator/--prime-mode (mul) must be auto, gpu, primesieve, segmented, or mr");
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
        << "GFPPSV " << gfppsv::APP_VERSION << " CUDA (mul mode, " << gfppsv::APP_DATE << ")\n"
        << "GPU sieve for k*n! +/- 1 and k*n# +/- 1 (migrated from GPRSV_K).\n\n"
        << "Core GPRSV_K / mtsieve-compatible options:\n"
        << "  -k, --kmin K              minimum k\n"
        << "  -K, --kmax K              maximum k\n"
        << "  -n, --n, --exp N          primorial n (must be prime) or factorial n\n"
        << "  -t, --termtype {2|3}      2=primorial (n#), 3=factorial (n!)\n"
        << "      --family F            alias for -t: factorial or primorial\n"
        << "  -f, --format {A|D}        ABC or ABCD (default D for twin mode)\n"
        << "  -s, --independent         sieve +1 and -1 independently (ABC output)\n"
        << "      --sign {+|-|both}     independent single-sign or both-sign generation\n"
        << "  -p, --pmin P0             test primes p > P0\n"
        << "  -P, --pmax P1             test primes p <= P1 (e.g. 1e15)\n"
        << "  -i, --inputterms FILE     resume from ABC/ABCD file (also --input)\n"
        << "  -o, --outputterms FILE    write remaining candidates (also --out)\n"
        << "  -I, --inputfactors FILE   apply existing 'p | term' factors\n"
        << "  -O, --outputfactors FILE  append newly found factors (also --factors)\n"
        << "  -A, --applyandexit        apply -I and write output without sieving\n\n"
        << "CUDA and prime generation options:\n"
        << "      --device D             CUDA device index (default 0)\n"
        << "      --threads T            threads per block (default 256)\n"
        << "      --blocks B             resident/grid blocks; 0=8 per SM\n"
        << "  -w, --batch-primes N       primes copied per launch (default 1048576)\n"
        << "      --cpu-small-prime P    CPU handles p <= P (default 100000)\n"
        << "      --prime-generator M    auto, primesieve, segmented, or mr (alias --prime-mode)\n"
        << "      --primesieve-library F explicit libprimesieve path (or GFPPSV_PRIMESIEVE_LIBRARY)\n"
        << "      --selftest             run mul-mode CUDA product-inverse selftest\n"
        << "      --prime-copy M         bulk or scalar (Windows default bulk, Linux default scalar)\n"
        << "      --prime-prefetch N     queued pinned batch views (default 32)\n"
        << "      --prime-threads N      libprimesieve iterators / built-in workers; 0=auto\n"
        << "      --prime-region-batches N  batches per libprimesieve initialization (default 12)\n"
        << "      --cuda-streams N       pinned CUDA streams/buffers, 1-4 (default 2)\n"
        << "      --progress-seconds N   full progress/ETA line interval (default 60)\n"
        << "      --segment-mib M        MiB per built-in worker segment (default 8)\n"
        << "      --verify               verify every reported factor on CPU\n"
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

static uint64_t multiplier_mod_host(const std::vector<uint64_t>& chunks, uint64_t p) {
    uint64_t r = 1 % p;
    for (uint64_t x : chunks)
        r = mul_mod_host(r, x % p, p);
    return r;
}

static uint64_t multiplier_mod_host(const Problem& pr, uint64_t p) {
    return multiplier_mod_host(pr.product_chunks, p);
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

    explicit PrimeSieveRuntime(const std::string& selected_library = "")
        : explicit_library_(selected_library) { load(); }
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

    bool try_load(const std::string& name) {
#if defined(_WIN32)
        handle_ = LoadLibraryW(std::filesystem::u8path(name).c_str());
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
        std::string explicit_lib = explicit_library_;
        if (explicit_lib.empty()) {
            if (const char* v = std::getenv("GFPPSV_PRIMESIEVE_LIBRARY")) explicit_lib = v;
            else if (const char* v2 = std::getenv("GFPDIVSV_PRIMESIEVE_LIBRARY")) explicit_lib = v2;
        }
        if (!explicit_lib.empty()) {
            if (!try_load(explicit_lib)) fail("Explicit primesieve library: " + error_text_);
            return;
        }
#if defined(_WIN32)
        std::vector<wchar_t> exe_buf(32768);
        DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
        if (exe_len > 0 && exe_len < exe_buf.size()) {
            std::filesystem::path exe_dir = std::filesystem::path(std::wstring(exe_buf.data(), exe_len)).parent_path();
            for (const auto& cand : {exe_dir / "primesieve.dll", exe_dir / "lib" / "primesieve.dll"}) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(cand, ec)) {
                    if (try_load(cand.u8string())) return;
                }
            }
        }
        const char* names[] = {"primesieve.dll", "libprimesieve.dll"};
#elif defined(__linux__)
        char executable[4096];
        const auto length = readlink("/proc/self/exe", executable, sizeof(executable));
        if (length > 0 && static_cast<size_t>(length) < sizeof(executable)) {
            const std::string path(executable, static_cast<size_t>(length));
            const auto slash = path.rfind('/');
            if (slash != std::string::npos) {
                const std::string dir = path.substr(0, slash);
                for (const std::string& bundled : {dir + "/lib/libprimesieve.so.12", dir + "/libprimesieve.so.12"}) {
                    if (access(bundled.c_str(), F_OK) == 0) {
                        if (!try_load(bundled)) fail("Bundled primesieve library: " + error_text_);
                        return;
                    }
                }
            }
        }
        const char* names[] = {"libprimesieve.so.12", "libprimesieve.so"};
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
    std::string explicit_library_;
    std::string loaded_name_;
    std::string error_text_;
};


struct PrimeBatch {
    std::shared_ptr<void> owner;
    const uint64_t* data = nullptr;
    size_t count = 0;
    bool pinned = false;

    void clear() {
        owner.reset();
        data = nullptr;
        count = 0;
        pinned = false;
    }
    bool empty() const { return count == 0; }
    uint64_t first() const {
        if (empty()) fail("Internal empty prime batch");
        return data[0];
    }
    uint64_t last() const {
        if (empty()) fail("Internal empty prime batch");
        return data[count - 1];
    }
};

struct PinnedPrimeRegion {
    uint64_t* ptr = nullptr;
    size_t capacity = 0;
    size_t count = 0;

    PinnedPrimeRegion() = default;
    PinnedPrimeRegion(const PinnedPrimeRegion&) = delete;
    PinnedPrimeRegion& operator=(const PinnedPrimeRegion&) = delete;
    ~PinnedPrimeRegion() {
        if (ptr) cudaFreeHost(ptr);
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
        PinnedPrimeRegion* raw = region.release();
        auto self = shared_from_this();
        return std::shared_ptr<PinnedPrimeRegion>(
            raw, [self](PinnedPrimeRegion* p) {
                self->release(std::unique_ptr<PinnedPrimeRegion>(p));
            });
    }

    void grow(PinnedPrimeRegion& region, size_t needed) {
        if (needed <= region.capacity) return;
        size_t grown = region.capacity + region.capacity / 2 + 4096;
        if (grown < needed) grown = needed;
        if (grown > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
            fail("Pinned prime-region capacity overflow");

        uint64_t* replacement = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&replacement),
                                 grown * sizeof(uint64_t),
                                 cudaHostAllocDefault));
        std::memcpy(replacement, region.ptr, region.count * sizeof(uint64_t));
        CUDA_CHECK(cudaFreeHost(region.ptr));
        size_t old_capacity = region.capacity;
        region.ptr = replacement;
        region.capacity = grown;

        {
            std::lock_guard<std::mutex> lock(mu_);
            allocated_bytes_ += (grown - old_capacity) * sizeof(uint64_t);
            ++growths_;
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
        if (initial_capacity_ > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
            fail("Pinned prime-region allocation overflow");
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&region.ptr),
                                 initial_capacity_ * sizeof(uint64_t),
                                 cudaHostAllocDefault));
        region.capacity = initial_capacity_;
        {
            std::lock_guard<std::mutex> lock(mu_);
            allocated_bytes_ += initial_capacity_ * sizeof(uint64_t);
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
                bool quiet, const std::string& prime_library = "")
        : pmin_(pmin), pmax_(pmax), batch_size_(batch_size),
          segment_mib_(segment_mib),
          ps_region_batches_(std::max<uint32_t>(1, prime_region_batches)),
          prime_prefetch_(std::max<uint32_t>(1, prime_prefetch)),
          cuda_streams_(std::max<uint32_t>(1, cuda_streams)),
          quiet_(quiet) {
        uint64_t root = isqrt_u64(pmax_);
        unsigned hardware_threads = std::thread::hardware_concurrency();
        if (hardware_threads == 0) hardware_threads = 1;

        if (requested == PrimeMode::Auto || requested == PrimeMode::PrimeSieve) {
            ps_ = std::make_unique<PrimeSieveRuntime>(prime_library);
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

                // Cap total pinned pool to <= 128 MiB so CPU fallback never stalls
                // on multi-GiB cudaHostAlloc / cudaFreeHost driver-lock contention!
                const long double range_est = static_cast<long double>(pmax_ - pmin_) /
                    std::max<long double>(2.0L, std::log(static_cast<long double>(std::max<uint64_t>(pmax_, 3))));
                if (requested_prime_threads == 0) {
                    const uint32_t est_need = static_cast<uint32_t>(std::max<long double>(1.0L, std::min<long double>(16.0L, range_est / 2.0e7L)));
                    prime_threads_ = std::min<uint32_t>(prime_threads_, std::max<uint32_t>(1u, est_need));
                }
                const size_t max_pool_bytes = 128ull * 1024ull * 1024ull;
                const size_t region_batch_cap = std::max<size_t>(
                    1u, std::min<size_t>(ps_region_batches_, max_pool_bytes / std::max<size_t>(1, size_t(batch_size_) * sizeof(uint64_t) * 4)));
                ps_region_batches_ = static_cast<uint32_t>(region_batch_cap);
                ps_max_outstanding_regions_ = std::max<size_t>(1, std::min<size_t>(prime_threads_, 4u));
                size_t queued_regions =
                    (static_cast<size_t>(prime_prefetch_) + ps_region_batches_ - 1) /
                    ps_region_batches_;
                size_t max_pinned_regions = std::min<size_t>(
                    ps_max_outstanding_regions_ + queued_regions + static_cast<size_t>(cuda_streams_) + 1,
                    std::max<size_t>(3u, max_pool_bytes / std::max<size_t>(1, (size_t(batch_size_) * (ps_region_batches_ + 1) + 65536) * sizeof(uint64_t))));

                long double cap_ld =
                    static_cast<long double>(batch_size_) *
                    static_cast<long double>(ps_region_batches_) +
                    static_cast<long double>(batch_size_) +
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
                     ". On Ubuntu/WSL install it with: sudo apt install libprimesieve-dev");
            }
            if (!quiet_) {
                std::cout << "libprimesieve not found; using the slower built-in generator. "
                          << "Install libprimesieve-dev to match mtsieve prime generation speed.\n";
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

    void stop() {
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
                << ps_region_batches_ << " batches/region, direct pinned regions, "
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
        PrimeSieveIteratorAbi it{};
        bool initialized = false;
        try {
            ps_->init_empty_iterator(&it);
            initialized = true;
            for (;;) {
                PsRegion region;
                {
                    std::unique_lock<std::mutex> lock(ps_mu_);
                    ps_cv_work_.wait(lock, [&] {
                        return ps_stop_ || ps_error_ ||
                               (ps_assign_low_ <= pmax_ &&
                                ps_outstanding_regions_ < ps_max_outstanding_regions_);
                    });
                    if (ps_stop_ || ps_error_) break;
                    if (!assign_primesieve_region_locked(region)) continue;
                }

                std::shared_ptr<PinnedPrimeRegion> result =
                    ps_pinned_pool_->acquire();
                if (!result) break;

                // One jump per coarse region, not one jump per CUDA batch.
                // libprimesieve now writes directly into page-locked memory.
                // The main thread later submits spans of this same allocation
                // to cudaMemcpyAsync, eliminating vector->pinned staging.
                ps_->jump_iterator(&it, region.low - 1, region.high);
                if (bulk_prime_copy) {
                    for (;;) {
                        const auto span = ps_->next_span(&it);
                        const auto* end = span.first + span.second;
                        if (end[-1] == std::numeric_limits<uint64_t>::max())
                            fail("libprimesieve returned PRIMESIEVE_ERROR");
                        const auto* first = std::lower_bound(span.first, end, region.low);
                        const auto* stop = std::upper_bound(first, end, region.high);
                        const size_t count = static_cast<size_t>(stop-first);
                        if (count > std::numeric_limits<size_t>::max()-result->count)
                            fail("prime span overflow");
                        if (result->count+count > result->capacity)
                            ps_pinned_pool_->grow(*result, result->count+count);
                        if (count) std::memcpy(result->ptr+result->count, first, count*sizeof(uint64_t));
                        result->count += count;
                        if (stop != end) break;
                    }
                } else {
                for (;;) {
                    uint64_t q = ps_->next_prime(&it);
                    if (q == std::numeric_limits<uint64_t>::max())
                        fail("libprimesieve returned PRIMESIEVE_ERROR");
                    if (q > region.high) break;
                    if (q < region.low) continue;
                    if (result->count == result->capacity)
                        ps_pinned_pool_->grow(*result, result->count + 1);
                    result->ptr[result->count++] = q;
                }
                }

                {
                    std::lock_guard<std::mutex> lock(ps_mu_);
                    ps_completed_regions_.emplace(region.id, std::move(result));
                }
                ps_cv_ready_.notify_all();
                // A completed region still counts as outstanding until every
                // batch in that region has been handed to the consumer.  This
                // bounds memory while keeping one region of look-ahead.
                ps_cv_work_.notify_all();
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
        ps_cv_work_.notify_all();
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
                    batch.data = ps_current_region_->ptr + ps_current_region_offset_;
                    batch.count = n;
                    batch.pinned = true;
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
                return ps_error_ || ps_stop_ ||
                       ps_completed_regions_.find(ps_next_consume_id_) != ps_completed_regions_.end() ||
                       (ps_assign_low_ > pmax_ && ps_outstanding_regions_ == 0);
            });
            if (ps_error_) std::rethrow_exception(ps_error_);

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
            if ((i & 4095u) == 0u && is_interrupted()) break;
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
    uint32_t cuda_streams_ = 2;
    bool quiet_;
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
        stream_.stop();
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
            while (!is_interrupted()) {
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
    if (p.opt.term_type == TermType::Primorial)
        return std::to_string(p.opt.n) + "#";
    return std::to_string(p.opt.n) + "!";
}

static std::string term_text(const Problem& p, uint64_t k, int c) {
    std::ostringstream oss;
    oss << k << '*' << term_multiplier_text(p) << (c > 0 ? "+1" : "-1");
    return oss.str();
}

static void append_packed_factor(std::vector<uint64_t>& chunks, uint64_t& current, uint64_t x) {
    constexpr uint64_t CAP = (UINT64_C(1) << 62) - 1;
    if (current > CAP / x) {
        chunks.push_back(current);
        current = x;
    } else {
        current *= x;
    }
}

static std::vector<uint64_t> build_product_chunks_for(TermType term_type, uint32_t n, uint32_t segment_mib) {
    std::vector<uint64_t> chunks;
    uint64_t current = 1;
    if (term_type == TermType::Factorial) {
        for (uint64_t x = 2; x <= n; ++x)
            append_packed_factor(chunks, current, x);
    } else {
        std::vector<uint32_t> primes = segmented_base_primes(n, segment_mib);
        if (primes.empty() || primes.back() != n) {
            uint32_t below = primes.empty() ? 0 : primes.back();
            uint64_t above = static_cast<uint64_t>(n) + 1;
            while (above <= UINT32_MAX && !is_prime_mr(above)) ++above;
            std::ostringstream oss;
            oss << n << " is not prime; nearest lower prime " << below
                << ", next prime " << above;
            fail(oss.str());
        }
        for (uint32_t q : primes)
            append_packed_factor(chunks, current, q);
    }
    if (current != 1 || chunks.empty()) chunks.push_back(current);
    return chunks;
}

static void build_product_chunks(Problem& p) {
    p.product_chunks = build_product_chunks_for(p.opt.term_type, p.opt.n, p.opt.segment_mib);
    p.rh_plan = gfp_mul_rh::build_mul_rh_plan(p.opt.term_type == TermType::Factorial, p.opt.n, 4);
}

static void configure_range(Problem& p) {
    if (p.opt.max_k < p.opt.min_k) fail("No k values remain in range");
    p.candidate_count = (p.opt.max_k - p.opt.min_k) + 1;
}

static bool checked_multiplier_upto(const Problem& p, uint64_t cap, uint64_t& result) {
    uint64_t v = 1;
    for (uint64_t x : p.product_chunks) {
        if (v > cap / x) return false;
        v *= x;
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
        if (root < p.opt.max_prime) p.opt.max_prime = root;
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
    TermType type = TermType::Unknown;
    FileFormat format = FileFormat::Unknown;
    bool twins = true;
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
        fail("Input file is a GFPDIVSV 1 factor-removal snapshot; run GFPPSV with --op div (or omit --op).");
    }
    if (regex_match_groups(line, R"(^\s*ABCD?\s+\$a\*\d+\^\d+.*)", m) ||
        regex_match_groups(line, R"(^\s*\d+:T:0:\d+:3\s*$)", m)) {
        fail_bn_belongs_to_gprsv("input header: " + trim(line));
    }
    if (regex_match_groups(line, R"(^\s*ABCD\s+\$a\*(\d+)([#!])\+1\s*&\s*\$a\*(\d+)([#!])-1\s*\[(\d+)\])" + u + "$", m)) {
        h.type=(m[2].str().find('#')!=std::string::npos)?TermType::Primorial:TermType::Factorial;
        h.format=FileFormat::ABCD; h.twins=true; h.n=static_cast<uint32_t>(std::stoul(m[1]));
        if (m[1] != m[3] || trim(m[2]) != trim(m[4])) fail("ABCD primorial/factorial fields do not match");
        h.first_k=std::stoull(m[5]); if (m[6].matched) h.sieved_to=std::stoull(m[6]); return h;
    }
    if (regex_match_groups(line, R"(^\s*ABC\s+\$a\*(\d+)([#!])\+1\s*&\s*\$a\*(\d+)([#!])-1)" + u + "$", m)) {
        h.type=(m[2].str().find('#')!=std::string::npos)?TermType::Primorial:TermType::Factorial;
        h.format=FileFormat::ABC; h.twins=true; h.n=static_cast<uint32_t>(std::stoul(m[1]));
        if (m[1] != m[3] || trim(m[2]) != trim(m[4])) fail("ABC fields do not match");
        if (m[5].matched) h.sieved_to = std::stoull(m[5]);
        return h;
    }
    if (regex_match_groups(line, R"(^\s*ABC\s+\$a\*(\d+)([#!])\$b)" + u + "$", m)) {
        h.type=(m[2].str().find('#')!=std::string::npos)?TermType::Primorial:TermType::Factorial;
        h.format=FileFormat::ABC; h.twins=false; h.n=static_cast<uint32_t>(std::stoul(m[1]));
        if (m[3].matched) h.sieved_to = std::stoull(m[3]);
        return h;
    }
    fail("Unrecognized input terms header: " + line);
}

struct InputEntry { uint64_t k; int c; };

static void scan_input_entries(const std::string& filename, const ParsedHeader& h,
                               const std::function<void(uint64_t,int,uint32_t)>& fn) {
    std::ifstream in(std::filesystem::u8path(filename));
    if (!in) fail("Unable to open input terms file: " + filename);
    std::string line;
    if (!std::getline(in, line)) fail("Empty input terms file: " + filename);

    uint64_t k = h.first_k;
    if (h.format == FileFormat::ABCD) fn(k, 0, h.n);
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) continue;
        std::istringstream iss(line);
        if (h.format == FileFormat::ABCD) {
            uint64_t d; if (!(iss >> d)) fail("Malformed ABCD line: " + line);
            if (k > KMAX_MAX - d) fail("ABCD k overflow");
            k += d; fn(k, 0, h.n);
        } else {
            uint64_t kk; if (!(iss >> kk)) fail("Malformed ABC line: " + line);
            int c = 0;
            if (!h.twins && !(iss >> c)) fail("Independent ABC line lacks +/-1: " + line);
            if (!h.twins && c != -1 && c != 1) fail("ABC c must be -1 or +1: " + line);
            fn(kk, c, h.n);
        }
    }
}

static void load_input_terms(Problem& p) {
    std::ifstream in(std::filesystem::u8path(p.opt.input_terms));
    if (!in) fail("Unable to open input terms file: " + p.opt.input_terms);
    std::string header_line;
    if (!std::getline(in, header_line)) fail("Empty input terms file");
    ParsedHeader h = parse_header(header_line);

    p.opt.term_type = h.type;
    p.opt.format = h.format;
    p.opt.only_twins = h.twins;
    p.opt.n = h.n;
    p.input_sieved_to = h.sieved_to;

    uint64_t min_k = KMAX_MAX, max_k = 0, count = 0;
    scan_input_entries(p.opt.input_terms, h, [&](uint64_t k, int, uint32_t) {
        min_k = std::min(min_k, k); max_k = std::max(max_k, k); ++count;
    });
    if (count == 0) fail("Input terms file contains no candidates");
    p.opt.min_k = min_k; p.opt.max_k = max_k;
    configure_range(p);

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
    if (p.opt.term_type == TermType::Unknown)
        fail("--termtype {2|3} (or --family factorial|primorial) is required without -i");
    if (p.opt.min_k == 0 || p.opt.max_k == 0 || p.opt.max_k < p.opt.min_k)
        fail("Valid --kmin and --kmax are required");
    if (p.opt.n == 0) fail("--n/--exp is required");
    configure_range(p);
    if (p.opt.only_twins) {
        fill_bits(p.twin_bits, p.candidate_count, true);
    } else {
        fill_bits(p.minus_bits, p.candidate_count, (p.opt.sign_mask & 1) != 0);
        fill_bits(p.plus_bits, p.candidate_count, (p.opt.sign_mask & 2) != 0);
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
    // Every prime <= n divides n# or n!, so the first useful prime is the
    // first prime strictly greater than n. Since pmin is exclusive, set it to n.
    p.opt.min_prime = std::max<uint64_t>(p.opt.min_prime, static_cast<uint64_t>(p.opt.n));
    if (p.opt.max_prime <= p.opt.min_prime) fail("pmax must be greater than pmin");

    build_product_chunks(p);
    compute_exact_multiplier_and_adjust_pmax(p);
    allocate_factor_storage(p);

    if (p.opt.output_terms.empty()) {
        if (p.opt.term_type == TermType::Primorial) {
            p.opt.output_terms = "twin_" + std::to_string(p.opt.n) + "p.pfgw";
        } else {
            p.opt.output_terms = "twin_" + std::to_string(p.opt.n) + "f.pfgw";
        }
    }
}

// ------------------------- apply factor file -------------------------

static bool parse_factor_term(const std::string& term, uint64_t& k, int& c) {
    // Fast zero-regex parser for "k*n!+1" / "k*n#-1"
    const std::string s = trim(term);
    if (s.size() < 5) return false;
    const size_t star = s.find('*');
    if (star == std::string::npos || star == 0) return false;
    for (size_t i = 0; i < star; ++i)
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    const char last = s.back(), sign_ch = s[s.size() - 2];
    if (last != '1' || (sign_ch != '+' && sign_ch != '-')) return false;
    try { k = std::stoull(s.substr(0, star)); } catch (...) { return false; }
    c = (sign_ch == '+') ? 1 : -1;
    return true;
}

static void apply_factor_file(Problem& p) {
    if (p.opt.input_factors.empty()) return;
    std::ifstream in(std::filesystem::u8path(p.opt.input_factors));
    if (!in) fail("Unable to open factor file: " + p.opt.input_factors);
    std::string line;
    uint64_t read = 0, applied = 0;
    while (std::getline(in, line)) {
        line = trim(line); if (line.empty()) continue;
        size_t bar = line.find('|');
        if (bar == std::string::npos) fail("Malformed factor line: " + line);
        uint64_t factor = parse_u64(trim(line.substr(0, bar)), 2, PMAX_MAX, "factor");
        const std::string rhs = trim(line.substr(bar + 1));
        if (rhs.find('^') != std::string::npos)
            fail_bn_belongs_to_gprsv("factor term: " + rhs);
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

// Legacy mul_sieve_kernel / mul_selftest_kernel replaced by gfp_mul_rh::mul_sieve_rh_tier{0,1}_kernel (0 CALL, 0 spill).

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
    if (k < pr.opt.min_k || k > pr.opt.max_k) return 0;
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
        if (n) CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(T), cudaHostAllocDefault));
    }
};

struct GpuCompletion {
    uint64_t prime_count = 0;
    uint64_t last_prime = 0;
    uint64_t removed = 0;
    double h2d_ms = 0.0;
    double reset_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_device_ms = 0.0;
};

class GpuSieve {
public:
    explicit GpuSieve(Problem& pr) : p_(pr) {
        CUDA_CHECK(cudaSetDevice(p_.opt.device));
        CUDA_CHECK(cudaGetDeviceProperties(&prop_, p_.opt.device));
        if (p_.opt.blocks == 0) p_.opt.blocks = prop_.multiProcessorCount * 8;
        if (p_.opt.threads > prop_.maxThreadsPerBlock)
            fail("--threads exceeds device maxThreadsPerBlock");

        // Upload Exact-Multiplicity Reverse-Horner plan (both global and __constant__ when <= 7936 limbs!)
        const auto& rhp = p_.rh_plan;
        d_rh_limbs_.allocate(std::max<size_t>(1, rhp.all_limbs.size()));
        if (!rhp.all_limbs.empty())
            CUDA_CHECK(cudaMemcpy(d_rh_limbs_.ptr, rhp.all_limbs.data(),
                                  rhp.all_limbs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        d_rh_metas_.allocate(std::max<size_t>(1, rhp.metas.size()));
        if (!rhp.metas.empty())
            CUDA_CHECK(cudaMemcpy(d_rh_metas_.ptr, rhp.metas.data(),
                                  rhp.metas.size() * sizeof(gfp_mul_rh::MulRhGroupMeta), cudaMemcpyHostToDevice));
        rh_use_const_ = rhp.fits_const;
        if (rh_use_const_) {
            if (!rhp.all_limbs.empty())
                CUDA_CHECK(cudaMemcpyToSymbol(gfp_mul_rh::c_mul_limbs, rhp.all_limbs.data(),
                                              rhp.all_limbs.size() * sizeof(uint64_t)));
            if (!rhp.metas.empty())
                CUDA_CHECK(cudaMemcpyToSymbol(gfp_mul_rh::c_mul_metas, rhp.metas.data(),
                                              rhp.metas.size() * sizeof(gfp_mul_rh::MulRhGroupMeta)));
        }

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
            CUDA_CHECK(cudaEventCreate(&slot->reset_done));
            CUDA_CHECK(cudaEventCreate(&slot->kernel_done));
            CUDA_CHECK(cudaEventCreate(&slot->done));
            slot->d_removed.allocate(1);
            slot->h_removed.allocate(1);
            slots_.push_back(std::move(slot));
        }

        if (!p_.opt.quiet) {
            std::cout << "CUDA device " << p_.opt.device << ": " << prop_.name
                      << ", SMs=" << prop_.multiProcessorCount
                      << ", engine=reverse-horner-64+stein-xgcd"
                      << ", limbs64=" << rhp.total_raw_limbs
                      << ", groups=" << rhp.metas.size()
                      << ", vmax=" << rhp.chosen_vmax
                      << ", const=" << (rh_use_const_ ? "yes" : "no") << "\n"
                      << "CUDA pipeline: " << slots_.size()
                      << " pinned buffer/stream" << (slots_.size() == 1 ? "" : "s")
                      << " (asynchronous H2D + kernel)\n";
        }
    }

    ~GpuSieve() {
        for (auto& slot_ptr : slots_) {
            Slot& s = *slot_ptr;
            if (s.stream) cudaStreamSynchronize(s.stream);
            if (s.start) cudaEventDestroy(s.start);
            if (s.h2d_done) cudaEventDestroy(s.h2d_done);
            if (s.reset_done) cudaEventDestroy(s.reset_done);
            if (s.kernel_done) cudaEventDestroy(s.kernel_done);
            if (s.done) cudaEventDestroy(s.done);
            if (s.stream) cudaStreamDestroy(s.stream);
            s.stream = nullptr;
        }
        if (ev_pg_start_) cudaEventDestroy(ev_pg_start_);
        if (ev_pg_end_) cudaEventDestroy(ev_pg_end_);
    }

    size_t capacity() const { return slots_.size(); }
    size_t in_flight() const { return order_.size(); }
    double staging_seconds() const { return staging_seconds_; }
    double gpu_primegen_ms() const { return gpu_pg_ms_; }
    uint64_t direct_pinned_batches() const { return direct_pinned_batches_; }
    uint64_t fallback_staged_batches() const { return fallback_staged_batches_; }

    void launch_rh_kernel(const uint64_t* d_primes, size_t prime_count,
                          const uint32_t* d_prime_count, uint32_t dev_cap,
                          bool use_tier0, bool fast_p, cudaStream_t st,
                          unsigned long long* d_removed) {
        constexpr unsigned BD = GFP_OPT_MUL_BLOCK_DIM;
        const unsigned blocks = d_prime_count
            ? static_cast<unsigned>(prop_.multiProcessorCount) * 32u
            : static_cast<unsigned>(std::min<size_t>((prime_count + BD - 1) / BD,
                                                     static_cast<size_t>(prop_.multiProcessorCount) * 32u));
        const auto& rhp = p_.rh_plan;
        const uint32_t ng = static_cast<uint32_t>(rhp.metas.size());
        const uint64_t exact_B = p_.exact_multiplier_known ? p_.exact_multiplier : 0ULL;
        const int ot = p_.opt.only_twins ? 1 : 0;
        auto go = [&](auto uc_tag, auto fp_tag) {
            constexpr bool UC = decltype(uc_tag)::value;
            constexpr bool FP = decltype(fp_tag)::value;
            if (use_tier0) {
                gfp_mul_rh::mul_sieve_rh_tier0_kernel<UC, FP><<<blocks, BD, 0, st>>>(
                    d_primes, prime_count, d_prime_count, dev_cap, d_rh_limbs_.ptr, d_rh_metas_.ptr, ng, rhp.deferred_e32,
                    p_.opt.min_k, p_.opt.max_k, exact_B, ot,
                    d_twin_.ptr, d_minus_.ptr, d_plus_.ptr,
                    d_twin_factor_.ptr, d_minus_factor_.ptr, d_plus_factor_.ptr, d_removed);
            } else {
                gfp_mul_rh::mul_sieve_rh_tier1_kernel<UC, FP><<<blocks, BD, 0, st>>>(
                    d_primes, prime_count, d_prime_count, dev_cap, d_rh_limbs_.ptr, d_rh_metas_.ptr, ng, rhp.deferred_e64,
                    p_.opt.min_k, p_.opt.max_k, exact_B, ot,
                    d_twin_.ptr, d_minus_.ptr, d_plus_.ptr,
                    d_twin_factor_.ptr, d_minus_factor_.ptr, d_plus_factor_.ptr, d_removed);
            }
        };
        if (rh_use_const_) {
            if (fast_p) go(std::true_type{}, std::true_type{});
            else        go(std::true_type{}, std::false_type{});
        } else {
            if (fast_p) go(std::false_type{}, std::true_type{});
            else        go(std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // Zero-intermediate-sync pure-VRAM deterministic 64-bit GPU BPSW + Reverse-Horner + Stein XGCD!
    GpuCompletion sieve_gpu_bpsw_range(uint64_t range_lo, uint64_t range_hi) {
        if (!bpsw_ready_) {
            auto wheel = gfp_gpu::build_wheel1155_host();
            auto sp = gfp_gpu::build_small_primes_host();
            num_small_primes_ = static_cast<uint32_t>(sp.size());
            d_wheel1155_.allocate(wheel.size());
            d_small_primes_.allocate(sp.size());
            CUDA_CHECK(cudaMemcpy(d_wheel1155_.ptr, wheel.data(), wheel.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_small_primes_.ptr, sp.data(), sp.size() * sizeof(gfp_gpu::GpuSmallPrime), cudaMemcpyHostToDevice));
            d_bpsw_cnts_.allocate(4);
            h_bpsw_cnts_.allocate(4);
            CUDA_CHECK(cudaEventCreate(&ev_pg_start_));
            CUDA_CHECK(cudaEventCreate(&ev_pg_end_));
            bpsw_ready_ = true;
        }
        GpuCompletion comp;
        comp.last_prime = range_hi;
        uint64_t lo = std::max<uint64_t>(range_lo, 13ULL);
        if ((lo & 1ULL) == 0ULL) ++lo;
        uint64_t hi = range_hi;
        if ((hi & 1ULL) == 0ULL) --hi;
        if (lo > hi) return comp;

        const uint64_t num_odds = ((hi - lo) >> 1) + 1ULL;
        const uint32_t num_tiles = static_cast<uint32_t>(
            (num_odds + gfp_gpu::GPU_STAGE0_TILE_ODDS - 1ULL) / gfp_gpu::GPU_STAGE0_TILE_ODDS);
        const uint32_t s0_cap = static_cast<uint32_t>(
            std::min<uint64_t>(num_odds + 1024ULL, num_odds / 4ULL + 262144ULL));
        if (d_bpsw_s0_.count < s0_cap) {
            const size_t grow_cap = static_cast<size_t>(s0_cap) + static_cast<size_t>(s0_cap) / 4u + 262144u;
            d_bpsw_s0_.allocate(grow_cap);
            d_bpsw_d5_.allocate(grow_cap);
            d_bpsw_gen_.allocate(grow_cap);
            d_bpsw_primes_.allocate(grow_cap);
        }

        Slot& s = *slots_[0];
        *s.h_removed.ptr = 0;
        const unsigned grid_p = static_cast<unsigned>(prop_.multiProcessorCount) * 16u;
        const bool use_tier0 = (GFP_OPT_TIER32 != 0) && (hi <= UINT32_MAX);
        const bool fast_p = (lo > p_.opt.max_k);

        // Queue ALL 5 kernels (Stage0 -> Stage1 -> Stage2_d5 -> Stage2_gen -> RH+Stein) with ZERO intermediate syncs!
        CUDA_CHECK(cudaMemsetAsync(d_bpsw_cnts_.ptr, 0, 4 * sizeof(uint32_t), s.stream));
        CUDA_CHECK(cudaMemsetAsync(s.d_removed.ptr, 0, sizeof(unsigned long long), s.stream));
        CUDA_CHECK(cudaEventRecord(ev_pg_start_, s.stream));
        gfp_mul_rh::mul_bpsw_stage0_kernel<<<num_tiles, 256, 0, s.stream>>>(
            lo, hi, num_tiles, d_wheel1155_.ptr, d_small_primes_.ptr, num_small_primes_,
            d_bpsw_s0_.ptr, d_bpsw_cnts_.ptr, s0_cap);
        gfp_mul_rh::mul_bpsw_stage1_kernel<<<grid_p, 256, 0, s.stream>>>(
            d_bpsw_s0_.ptr, d_bpsw_cnts_.ptr, s0_cap,
            d_bpsw_d5_.ptr, d_bpsw_cnts_.ptr + 1, d_bpsw_gen_.ptr, d_bpsw_cnts_.ptr + 2, s0_cap);
        gfp_mul_rh::mul_bpsw_stage2_d5_kernel<<<grid_p, 256, 0, s.stream>>>(
            d_bpsw_d5_.ptr, d_bpsw_cnts_.ptr + 1, s0_cap, d_bpsw_primes_.ptr, d_bpsw_cnts_.ptr + 3, s0_cap);
        gfp_mul_rh::mul_bpsw_stage2_gen_kernel<<<grid_p, 256, 0, s.stream>>>(
            d_bpsw_gen_.ptr, d_bpsw_cnts_.ptr + 2, s0_cap, d_bpsw_primes_.ptr, d_bpsw_cnts_.ptr + 3, s0_cap);
        CUDA_CHECK(cudaEventRecord(ev_pg_end_, s.stream));
        CUDA_CHECK(cudaEventRecord(s.reset_done, s.stream));
        launch_rh_kernel(d_bpsw_primes_.ptr, 0, d_bpsw_cnts_.ptr + 3, s0_cap, use_tier0, fast_p, s.stream, s.d_removed.ptr);
        CUDA_CHECK(cudaEventRecord(s.kernel_done, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bpsw_cnts_.ptr, d_bpsw_cnts_.ptr, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_removed.ptr, s.d_removed.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));
        CUDA_CHECK(cudaEventSynchronize(s.done));
        if (h_bpsw_cnts_.ptr[0] > s0_cap || h_bpsw_cnts_.ptr[1] > s0_cap ||
            h_bpsw_cnts_.ptr[2] > s0_cap || h_bpsw_cnts_.ptr[3] > s0_cap)
            fail("GPU BPSW candidate/prime buffer overflow");
        float pg_ms = 0.0f, kms = 0.0f, tms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&pg_ms, ev_pg_start_, ev_pg_end_));
        CUDA_CHECK(cudaEventElapsedTime(&kms, s.reset_done, s.kernel_done));
        CUDA_CHECK(cudaEventElapsedTime(&tms, ev_pg_start_, s.done));
        gpu_pg_ms_ += static_cast<double>(pg_ms);
        comp.prime_count = h_bpsw_cnts_.ptr[3];
        comp.removed = static_cast<uint64_t>(*s.h_removed.ptr);
        comp.kernel_ms = static_cast<double>(kms);
        comp.total_device_ms = static_cast<double>(tms);
        return comp;
    }

    void submit(const PrimeBatch& batch, size_t offset, size_t prime_count) {
        if (prime_count == 0) return;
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
        *s.h_removed.ptr = 0;

        CUDA_CHECK(cudaEventRecord(s.start, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.d_primes.ptr, h_source,
                                   prime_count * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaEventRecord(s.h2d_done, s.stream));
        CUDA_CHECK(cudaMemsetAsync(s.d_removed.ptr, 0, sizeof(unsigned long long), s.stream));
        CUDA_CHECK(cudaEventRecord(s.reset_done, s.stream));

        const bool use_tier0 = (GFP_OPT_TIER32 != 0) && (primes[prime_count - 1] <= UINT32_MAX);
        const bool fast_p = (primes[0] > p_.opt.max_k);
        launch_rh_kernel(s.d_primes.ptr, prime_count, nullptr, 0u, use_tier0, fast_p, s.stream, s.d_removed.ptr);

        CUDA_CHECK(cudaEventRecord(s.kernel_done, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_removed.ptr, s.d_removed.ptr,
                                   sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));

        s.host_owner = std::move(owner);
        s.prime_count = prime_count;
        s.last_prime = primes[prime_count - 1];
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
        c.removed = static_cast<uint64_t>(*s.h_removed.ptr);
        c.h2d_ms = elapsed(s.start, s.h2d_done);
        c.reset_ms = elapsed(s.h2d_done, s.reset_done);
        c.kernel_ms = elapsed(s.reset_done, s.kernel_done);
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
        DeviceBuffer<unsigned long long> d_removed;
        PinnedBuffer<uint64_t> h_primes;
        PinnedBuffer<unsigned long long> h_removed;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t h2d_done = nullptr;
        cudaEvent_t reset_done = nullptr;
        cudaEvent_t kernel_done = nullptr;
        cudaEvent_t done = nullptr;
        bool in_flight = false;
        uint64_t prime_count = 0;
        uint64_t last_prime = 0;
        std::shared_ptr<void> host_owner;
    };

    void ensure_device_capacity(Slot& s, size_t needed) {
        if (s.d_primes.count >= needed) return;
        size_t grown = needed + needed / 4 + 4096;
        s.d_primes.allocate(grown);
    }

    void ensure_staging_capacity(Slot& s, size_t needed) {
        if (s.h_primes.count >= needed) return;
        size_t grown = needed + needed / 4 + 4096;
        s.h_primes.allocate(grown);
    }

    Problem& p_;
    cudaDeviceProp prop_{};
    DeviceBuffer<uint64_t> d_rh_limbs_;
    DeviceBuffer<gfp_mul_rh::MulRhGroupMeta> d_rh_metas_;
    bool rh_use_const_ = false;
    bool bpsw_ready_ = false;
    DeviceBuffer<uint32_t> d_wheel1155_;
    DeviceBuffer<gfp_gpu::GpuSmallPrime> d_small_primes_;
    uint32_t num_small_primes_ = 0u;
    DeviceBuffer<uint64_t> d_bpsw_s0_, d_bpsw_d5_, d_bpsw_gen_, d_bpsw_primes_;
    DeviceBuffer<uint32_t> d_bpsw_cnts_;
    PinnedBuffer<uint32_t> h_bpsw_cnts_;
    cudaEvent_t ev_pg_start_ = nullptr, ev_pg_end_ = nullptr;
    double gpu_pg_ms_ = 0.0;
    DeviceBuffer<uint32_t> d_twin_, d_minus_, d_plus_;
    DeviceBuffer<uint64_t> d_twin_factor_, d_minus_factor_, d_plus_factor_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::deque<size_t> order_;
    size_t next_slot_ = 0;
    double staging_seconds_ = 0.0;
    uint64_t direct_pinned_batches_ = 0;
    uint64_t fallback_staged_batches_ = 0;
};

// ------------------------- output and verification -------------------------

static void write_terms(const Problem& p, uint64_t largest_prime) {
    const auto dst = std::filesystem::u8path(p.opt.output_terms);
    auto tmp = dst;
#if defined(_WIN32)
    tmp += ".tmp." + std::to_string(GetCurrentProcessId());
#else
    tmp += ".tmp." + std::to_string(getpid());
#endif
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) fail("Unable to open output terms temp file: " + tmp.u8string());

        auto mult = term_multiplier_text(p);
        if (p.opt.format == FileFormat::ABCD) {
            if (!p.opt.only_twins) fail("ABCD output requires twin mode");
            uint64_t first = p.candidate_count;
            for (uint64_t i = 0; i < p.candidate_count; ++i) if (bit_test(p.twin_bits, i)) { first = i; break; }
            if (first == p.candidate_count) {
                // Preserve valid empty ABC header with sieved_to metadata instead of 0-byte unresumable file!
                out << "ABC $a*" << mult << "+1 & $a*" << mult << "-1 // Sieved to " << largest_prime << "\n";
            } else {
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
            fail("Unsupported output format for GFPPSV mul mode");
        }
        out.flush();
        if (!out) { out.close(); std::error_code ec; std::filesystem::remove(tmp, ec); fail("Failed writing output terms file"); }
    }
#if defined(_WIN32)
    bool moved = false;
    for (int att = 0; att < 8; ++att) {
        if (MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { moved = true; break; }
        Sleep(static_cast<DWORD>(5 * (att + 1)));
    }
    if (!moved) { std::error_code ec; std::filesystem::remove(tmp, ec); fail("Unable to replace output terms file: " + p.opt.output_terms); }
#else
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) { std::filesystem::remove(tmp, ec); fail("Unable to replace output terms file: " + p.opt.output_terms); }
#endif
}

static uint64_t write_factors(const Problem& p) {
    if (p.opt.output_factors.empty()) return 0;
    std::ofstream out(std::filesystem::u8path(p.opt.output_factors), std::ios::app);
    if (!out) fail("Unable to open output factor file: " + p.opt.output_factors);
    uint64_t count = 0;
    for (uint64_t i = 0; i < p.candidate_count; ++i) {
        uint64_t k = index_to_k(p, i);
        if (p.opt.only_twins) {
            uint64_t enc = p.twin_factor[static_cast<size_t>(i)];
            if (!enc) continue;
            int c = (enc & SIGN_BIT) ? 1 : -1;
            uint64_t q = enc & ~SIGN_BIT;
            if (p.opt.verify_factors && !factor_is_valid(p, q, k, c))
                fail("GPU factor verification failed: " + std::to_string(q) + " | " + term_text(p,k,c));
            out << q << " | " << term_text(p, k, c) << '\n'; ++count;
        } else {
            uint64_t qm = p.minus_factor[static_cast<size_t>(i)];
            uint64_t qp = p.plus_factor[static_cast<size_t>(i)];
            if (qm) {
                if (p.opt.verify_factors && !factor_is_valid(p, qm, k, -1)) fail("Factor verification failed");
                out << qm << " | " << term_text(p, k, -1) << '\n'; ++count;
            }
            if (qp) {
                if (p.opt.verify_factors && !factor_is_valid(p, qp, k, +1)) fail("Factor verification failed");
                out << qp << " | " << term_text(p, k, +1) << '\n'; ++count;
            }
        }
    }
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
    if (!std::isfinite(seconds) || seconds < 0.0) return "n/a";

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

    // Prevent an accidentally absurd estimate from overflowing system_clock/time_t.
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
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M %Z", &local_tm) == 0)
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

        // Both limits use strict greater-than, matching the command wording
        // "exceeds S". The no-factor timer is active during window warm-up.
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
    double gpu_kernel_ms = 0.0, gpu_d2h_ms = 0.0, gpu_total_ms = 0.0;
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

    if (p.opt.max_prime <= p.opt.min_prime) return p.opt.min_prime;

    // Auto-select pure-VRAM GPU BPSW prime generator for deep ranges (pmin >= 1e11 or pmax >= 1e12)
    // where CPU libprimesieve + PCIe H2D would bottleneck GPU Reverse-Horner!
    const bool use_gpu_bpsw = (p.opt.prime_mode == PrimeMode::Gpu) ||
        (p.opt.prime_mode == PrimeMode::Auto && p.opt.prime_threads == 0 &&
         (p.opt.min_prime >= 100000000000ULL || (p.opt.max_prime >= 1000000000000ULL && (p.opt.max_prime - p.opt.min_prime) >= 5000000000ULL)));

    if (use_gpu_bpsw) {
        // Handle any low primes <= cpu_small_prime on CPU before uploading bitmap to GPU
        uint64_t cur_lo = p.opt.min_prime + 1ULL;
        const uint64_t cpu_cut = std::min<uint64_t>(p.opt.max_prime, std::max<uint64_t>(p.opt.cpu_small_prime, 12ULL));
        if (cur_lo <= cpu_cut) {
            auto small_p = segmented_base_primes(static_cast<uint32_t>(cpu_cut), p.opt.segment_mib);
            for (uint32_t q : small_p) {
                if (q < cur_lo || q > cpu_cut) continue;
                if (is_interrupted()) break;
                factors_found += sieve_prime_host(p, q);
                ++primes_tested;
                ++cpu_primes;
                largest_prime = q;
            }
            cur_lo = cpu_cut + 1ULL;
        }
        std::unique_ptr<GpuSieve> gpu_vram;
        if (cur_lo <= p.opt.max_prime && !is_interrupted()) {
            gpu_vram = std::make_unique<GpuSieve>(p);
            if (!p.opt.quiet) {
                std::cout << "Prime generator: deterministic 64-bit GPU BPSW in VRAM (zero CPU/H2D)\n";
            }
            const uint64_t target_p = std::max<uint64_t>(p.opt.batch_primes, UINT64_C(1) << 21);
            while (cur_lo <= p.opt.max_prime && !is_interrupted() && !efficiency_stopped) {
                const double lx = std::max(3.0, std::log(static_cast<double>(std::max<uint64_t>(cur_lo, 1000ULL))));
                const uint64_t span = std::max<uint64_t>(UINT64_C(1) << 20,
                    static_cast<uint64_t>(std::min<double>(static_cast<double>(target_p) * lx, static_cast<double>(UINT64_C(1) << 34))));
                const uint64_t cur_hi = (p.opt.max_prime - cur_lo < span) ? p.opt.max_prime : (cur_lo + span - 1ULL);
                GpuCompletion c = gpu_vram->sieve_gpu_bpsw_range(cur_lo, cur_hi);
                primes_tested += c.prime_count;
                gpu_primes += c.prime_count;
                factors_found += c.removed;
                largest_prime = cur_hi;
                ++gpu_batches;
                gpu_kernel_ms += c.kernel_ms;
                gpu_total_ms += c.total_device_ms;
                if (efficiency.enabled() && !is_interrupted()) {
                    efficiency_status = efficiency.observe(std::chrono::steady_clock::now(), c.removed);
                    if (efficiency_status.stop) { efficiency_stopped = true; efficiency_trigger_prime = largest_prime; }
                }
                maybe_report(false);
                cur_lo = cur_hi + 1ULL;
            }
            gpu_vram->download();
        }
        maybe_report(true);
        if (efficiency_stopped) {
            std::cout << "Stopped by lowest acceptable efficiency at p=" << efficiency_trigger_prime
                      << ": " << efficiency_status.reason << ".\n";
        } else if (is_interrupted()) {
            std::cout << "Interrupted by signal after p=" << largest_prime << ".\n";
        }
        uint64_t remaining = active_terms(p);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "Finished through p=" << largest_prime << " in " << format_duration(sec)
                  << "; primes tested=" << primes_tested << " (CPU " << cpu_primes
                  << ", GPU " << gpu_primes << "); removed=" << (initial_terms - remaining)
                  << "; remaining=" << remaining << ".\n";
        if (!p.opt.quiet && gpu_batches != 0) {
            double kernel_rate = gpu_kernel_ms > 0.0 ? static_cast<double>(gpu_primes) / (gpu_kernel_ms / 1000.0) : 0.0;
            double pg_ms = gpu_vram ? gpu_vram->gpu_primegen_ms() : 0.0;
            double wall_rate = sec > 0.0 ? static_cast<double>(primes_tested) / sec : 0.0;
            std::cout << "GPU BPSW+RH (" << gpu_batches << " segments): primegen=" << std::fixed << std::setprecision(3)
                      << pg_ms / 1000.0 << "s, kernel=" << gpu_kernel_ms / 1000.0 << "s ("
                      << std::setprecision(2) << kernel_rate / 1.0e6 << "M p/s), wall="
                      << std::setprecision(2) << wall_rate / 1.0e6 << "M p/s.\n";
        }
        return largest_prime;
    }

    // For an all-GPU range, construct the CUDA context before starting prime
    // production.  If low primes are present, creation remains lazy so the CPU
    // changes the host bitmap before its one-time upload to the device.
    std::unique_ptr<GpuSieve> gpu;
    if (p.opt.min_prime >= p.opt.cpu_small_prime && p.opt.max_prime > p.opt.cpu_small_prime)
        gpu = std::make_unique<GpuSieve>(p);

    PrimeStream stream(p.opt.min_prime, p.opt.max_prime, p.opt.batch_primes,
                       p.opt.prime_mode, p.opt.mr_switch_sqrt, p.opt.segment_mib,
                       p.opt.prime_threads, p.opt.prime_region_batches,
                       p.opt.prime_prefetch, p.opt.cuda_streams, p.opt.quiet,
                       p.opt.prime_library);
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

    auto observe_efficiency = [&](uint64_t newly_removed) {
        if (!efficiency.enabled() || efficiency_stopped || is_interrupted()) return;
        efficiency_status = efficiency.observe(std::chrono::steady_clock::now(), newly_removed);
        if (efficiency_status.stop) {
            efficiency_stopped = true;
            efficiency_trigger_prime = largest_prime;
        }
    };

    auto retire_one = [&](bool evaluate_efficiency) {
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
        gpu_reset_ms += c.reset_ms;
        gpu_kernel_ms += c.kernel_ms;
        gpu_d2h_ms += c.d2h_ms;
        gpu_total_ms += c.total_device_ms;
        if (evaluate_efficiency) observe_efficiency(c.removed);
        maybe_report(false);
    };

    auto drain_gpu = [&](bool evaluate_efficiency) {
        while (gpu && gpu->in_flight() != 0) retire_one(evaluate_efficiency);
    };

    PrimeBatch batch;
    while (!is_interrupted() && !efficiency_stopped &&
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
            // Prime order is monotone.  CPU primes can only occur before the
            // first GPU submission, or in the single cutoff-crossing batch.
            // Draining here keeps the committed sieve boundary unambiguous.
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
                retire_one(true);
            if (efficiency_stopped) break;
            // libprimesieve batches already live in page-locked region
            // storage.  submit() holds the region owner until the stream
            // finishes, so H2D uses the producer's memory directly.
            gpu->submit(batch, first_gpu_index, batch.count - first_gpu_index);
        }
    }

    // CUDA work already submitted cannot be cancelled safely because all
    // streams update the shared candidate bitmap. Retire it without changing
    // the first stop decision and report the actual committed prime boundary.
    drain_gpu(!is_interrupted() && !efficiency_stopped);
    if (gpu) gpu->download();
    maybe_report(true);

    if (efficiency_stopped) {
        std::cout << "Stopped by lowest acceptable efficiency at p="
                  << efficiency_trigger_prime << ": " << efficiency_status.reason << ".";
        if (largest_prime > efficiency_trigger_prime)
            std::cout << " Drained already submitted CUDA work through p="
                      << largest_prime << ".";
        std::cout << "\n";
    } else if (is_interrupted()) {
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
        if (stream.pinned_region_buffers() != 0) {
            double gib = static_cast<double>(stream.pinned_region_bytes()) /
                         (1024.0 * 1024.0 * 1024.0);
            std::cout << "Prime host pool: " << stream.pinned_region_buffers()
                      << "/" << stream.pinned_region_pool_limit()
                      << " pinned regions, " << std::setprecision(2) << gib
                      << " GiB allocated, growths="
                      << stream.pinned_region_growths() << ".\n";
        }
        if (gpu) {
            std::cout << "Prime batch path: direct pinned="
                      << gpu->direct_pinned_batches()
                      << ", fallback staged=" << gpu->fallback_staged_batches()
                      << ".\n";
        }
        if (gpu_batches != 0) {
            double kernel_rate = gpu_kernel_ms > 0.0
                ? static_cast<double>(gpu_primes) / (gpu_kernel_ms / 1000.0) : 0.0;
            double h2d_gbps = gpu_h2d_ms > 0.0
                ? (static_cast<double>(gpu_primes) * sizeof(uint64_t) / 1.0e9) /
                  (gpu_h2d_ms / 1000.0) : 0.0;
            std::cout << "CUDA events (summed across " << p.opt.cuda_streams
                      << " stream" << (p.opt.cuda_streams == 1 ? "" : "s") << ", "
                      << gpu_batches << " batches): H2D=" << gpu_h2d_ms / 1000.0
                      << "s (" << std::setprecision(2) << h2d_gbps << " GB/s), reset="
                      << std::setprecision(3) << gpu_reset_ms / 1000.0
                      << "s, kernel=" << gpu_kernel_ms / 1000.0
                      << "s (" << std::setprecision(2) << kernel_rate / 1.0e6
                      << "M p/s), D2H=" << std::setprecision(3) << gpu_d2h_ms / 1000.0
                      << "s, stream-total=" << gpu_total_ms / 1000.0 << "s.\n";
        }
    }
    return largest_prime;
}


static int run_mul_selftest() {
    CUDA_CHECK(cudaSetDevice(0));
    std::vector<uint64_t> primes = {
        3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 31ULL, 997ULL, 65537ULL,
        4294967291ULL, 4294967311ULL
    };
    auto add_primes_near = [&](uint64_t start, int64_t step, int want) {
        int found = 0;
        uint64_t x = start | 1ULL;
        while (found < want) {
            if (x >= 3 && x <= PMAX_MAX && is_prime_mr(x)) {
                primes.push_back(x);
                ++found;
            }
            x = static_cast<uint64_t>(static_cast<int64_t>(x) + 2 * step);
        }
    };
    add_primes_near((UINT64_C(1) << 44) - 1, -1, 6);
    add_primes_near((UINT64_C(1) << 44) + 1, +1, 6);
    add_primes_near((UINT64_C(1) << 61) - 1, -1, 4);
    add_primes_near(PMAX_MAX, -1, 6);

    struct Case { TermType type; uint32_t n; bool include_p2; };
    const std::vector<Case> cases = {
        {TermType::Factorial, 1u, true},
        {TermType::Factorial, 15u, false},
        {TermType::Factorial, 200u, false},
        {TermType::Primorial, 13u, false},
        {TermType::Primorial, 1009u, false},
    };

    size_t comparisons = 0;
    for (const auto& c : cases) {
        std::vector<uint64_t> chunks = build_product_chunks_for(c.type, c.n, 8u);
        auto rhp = gfp_mul_rh::build_mul_rh_plan(c.type == TermType::Factorial, c.n, 4);
        std::vector<uint64_t> test_p = primes;
        if (c.include_p2) test_p.insert(test_p.begin(), 2ULL);

        DeviceBuffer<uint64_t> d_p(test_p.size());
        DeviceBuffer<uint64_t> d_l(std::max<size_t>(1, rhp.all_limbs.size()));
        DeviceBuffer<gfp_mul_rh::MulRhGroupMeta> d_m(std::max<size_t>(1, rhp.metas.size()));
        DeviceBuffer<uint64_t> d_out(test_p.size());
        CUDA_CHECK(cudaMemcpy(d_p.ptr, test_p.data(), test_p.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        if (!rhp.all_limbs.empty())
            CUDA_CHECK(cudaMemcpy(d_l.ptr, rhp.all_limbs.data(), rhp.all_limbs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        if (!rhp.metas.empty())
            CUDA_CHECK(cudaMemcpy(d_m.ptr, rhp.metas.data(), rhp.metas.size() * sizeof(gfp_mul_rh::MulRhGroupMeta), cudaMemcpyHostToDevice));
        const unsigned blocks = static_cast<unsigned>((test_p.size() + 127) / 128);
        // Test BOTH Tier 1 (64-bit) and Tier 0 (32-bit for p<=2^32-1) RH + Stein Binary-XGCD paths!
        for (int tier_pass = 0; tier_pass < 2; ++tier_pass) {
            gfp_mul_rh::mul_selftest_rh_kernel<<<blocks, 128>>>(
                d_p.ptr, test_p.size(), d_l.ptr, d_m.ptr, static_cast<uint32_t>(rhp.metas.size()),
                rhp.deferred_e64, rhp.deferred_e32, tier_pass == 0, d_out.ptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint64_t> actual(test_p.size(), 0);
            CUDA_CHECK(cudaMemcpy(actual.data(), d_out.ptr, test_p.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < test_p.size(); ++i) {
                const uint64_t p = test_p[i];
                const uint64_t bmod = multiplier_mod_host(chunks, p);
                const uint64_t expected = (p == 2ULL) ? (bmod & 1ULL) : inverse_mod_host(bmod, p);
                if (actual[i] != expected) {
                    std::ostringstream oss;
                    oss << "mul RH+Stein selftest mismatch (tier_pass=" << tier_pass << ") for n=" << c.n
                        << (c.type == TermType::Factorial ? "!" : "#")
                        << " p=" << p << " got=" << actual[i] << " expected=" << expected;
                    fail(oss.str());
                }
                ++comparisons;
            }
        }
    }
    // End-to-end production mul_sieve_rh_kernel test (FastP=true & false, twin & independent, exact_B self-divisibility!)
    for (int only_twins : {1, 0}) {
        Problem pr;
        pr.opt.term_type = TermType::Factorial; pr.opt.n = 6; pr.opt.min_k = 1; pr.opt.max_k = 200;
        pr.opt.only_twins = (only_twins != 0); pr.opt.min_prime = 6; pr.opt.max_prime = 2000;
        pr.opt.cpu_small_prime = 0; pr.opt.quiet = true;
        initialize_generated_terms(pr);
        build_product_chunks(pr);
        pr.exact_multiplier_known = true; pr.exact_multiplier = 720ULL; // 6! = 720 (tests 1*6!+1=721=7*103, 1*6!-1=719 prime!)
        Problem ref = pr;
        std::vector<uint64_t> small_ps;
        for (uint64_t x = 7; x <= 2000; x += 2) if (is_prime_mr(x)) { small_ps.push_back(x); sieve_prime_host(ref, x); }
        {
            GpuSieve gpu(pr);
            auto owner = std::make_shared<std::vector<uint64_t>>(small_ps);
            gpu.submit(owner->data(), owner->size(), owner, false);
            (void)gpu.retire_oldest();
            gpu.download();
        }
        if (only_twins ? (pr.twin_bits != ref.twin_bits) : (pr.minus_bits != ref.minus_bits || pr.plus_bits != ref.plus_bits))
            fail("mul end-to-end production kernel bitmap mismatch (only_twins=" + std::to_string(only_twins) + ")");
        comparisons += small_ps.size();
    }
    std::cout << "MUL_SELFTEST_PASS comparisons=" << comparisons
              << " (Deferred-R RH Tier0/Tier1 + Stein XGCD + production FastP/exact_B bitmap, p=2..2^62-1)\n";
    return 0;
}

} // namespace gfppsv_mul_impl

namespace gfppsv_mul {

int selftest() {
    return gfppsv_mul_impl::run_mul_selftest();
}

int run(int argc, char** argv) {
    using namespace gfppsv_mul_impl;
    Options opt;
    parse_options(argc, argv, opt);
    if (opt.help) { print_help(); return 0; }
    if (opt.version) {
        std::cout << "GFPPSV " << gfppsv::APP_VERSION
                  << " CUDA (mul, " << gfppsv::APP_DATE << ")\n";
        return 0;
    }
    if (opt.selftest) { return run_mul_selftest(); }

    Problem p; p.opt = std::move(opt);
    normalize_and_validate_problem(p);
    apply_factor_file(p);

    if (!p.opt.quiet) {
        std::cout << "GFPPSV " << gfppsv::APP_VERSION << " (mul)\n"
                  << p.opt.min_k << " <= k <= " << p.opt.max_k
                  << ", multiplier=" << term_multiplier_text(p)
                  << ", candidates=" << active_terms(p)
                  << ", p in (" << p.opt.min_prime << ", " << p.opt.max_prime << "]\n";
    }

    uint64_t largest = p.opt.min_prime;
    if (!p.opt.apply_and_exit) largest = run_sieve(p);
    write_terms(p, largest);
    uint64_t factors = write_factors(p);
    if (!p.opt.output_factors.empty())
        std::cout << "Wrote " << factors << " new factors to " << p.opt.output_factors << ".\n";
    std::cout << "Wrote remaining terms to " << p.opt.output_terms << ".\n";
    return is_interrupted() ? 130 : 0;
}

} // namespace gfppsv_mul
