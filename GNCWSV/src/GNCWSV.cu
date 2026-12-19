/*
   GNCWSV.cu

   SPDX-License-Identifier: GPL-2.0-or-later
   Copyright (C) 2026 AstralPrisma (A.P.).

   CUDA sieve for Generalized Cullen / Woodall and Generalized Near
   Cullen / Near Woodall candidates with fixed base b and variable a:
       a*b^a-1, a*b^a+1,
       a*b^(a+1)-1, a*b^(a-1)-1, a*b^(a+1)+1, a*b^(a-1)+1.

   Prime generation / CUDA infrastructure is derived from the GPLv2-or-later
   GPRSV/mtsieve-based implementation.  The recurrence used for varying
   exponents follows the standard Generalized Cullen/Woodall sieve idea:
   test (-c)*b^(-e) == a (mod p) and update powers by fixed exponent gaps.

   Distributed under the GNU General Public License, version 2 or later.
*/

#include <cuda_runtime.h>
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
#include <filesystem>
#include <set>
#include "sha256.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef small
#undef small
#endif
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif

// Round 1/2 micro-optimization feature toggles (for bundling + Leave-One-Out ablation)
#ifndef GNCWSV_OPT_FUSE_MULTI
#define GNCWSV_OPT_FUSE_MULTI 1
#endif
#ifndef GNCWSV_OPT_BARRETT5
#define GNCWSV_OPT_BARRETT5 1
#endif
#ifndef GNCWSV_OPT_SHOUP
#define GNCWSV_OPT_SHOUP 1
#endif
#ifndef GNCWSV_OPT_HOT_SLOTS
#define GNCWSV_OPT_HOT_SLOTS 6
#endif
#ifndef GNCWSV_OPT_BRIDGE_ONLY
#define GNCWSV_OPT_BRIDGE_ONLY 0
#endif
#ifndef GNCWSV_OPT_DENSE_ILP2
#define GNCWSV_OPT_DENSE_ILP2 1
#endif
#ifndef GNCWSV_OPT_LUT2
#define GNCWSV_OPT_LUT2 1
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace gncw_cuda {
constexpr uint64_t PMAX_MAX = (UINT64_C(1) << 62) - 1;
constexpr uint32_t BMAX_MAX = (UINT32_C(1) << 31);
constexpr uint64_t AMAX_MAX = UINT64_C(0xfffffffe); // keeps a+1 in uint32 range
constexpr const char* APP_VERSION = "1.3.0";
constexpr const char* BUILD_ID = "20261219-fused-barrett5-shoup64";
enum class PrimeMode : int { Auto = 0, PrimeSieve, Segmented, MillerRabin };
enum class GncwMode : int {
    Unknown = 0,
    Woodall      = 1, // a*b^a-1      generalized Woodall
    Cullen       = 2, // a*b^a+1      generalized Cullen
    NearWoodall1 = 3, // a*b^(a+1)-1  == (n-1)*b^n-1
    NearWoodall2 = 4, // a*b^(a-1)-1  == (n+1)*b^n-1
    NearCullen1  = 5, // a*b^(a+1)+1  == (n-1)*b^n+1
    NearCullen2  = 6  // a*b^(a-1)+1  == (n+1)*b^n+1
};

struct Options {
    uint64_t min_a = 0;
    uint64_t max_a = 0;
    bool min_a_explicit = false;
    bool max_a_explicit = false;
    uint32_t base = 0;
    bool base_explicit = false;
    GncwMode mode = GncwMode::Unknown;
    bool mode_explicit = false;
    uint32_t mode_mask = 0;
    bool cpu_reference = false;
    uint32_t checkpoint_seconds = 60;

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
    int threads = 256;               // one CUDA block cooperates on one prime
    uint32_t sparse_hot_gaps = 6;    // compact path: specialized shared cache; RTX 4060 benchmark sweet spot; allowed 0,2,4,6,8,12,16
    uint32_t gpu_prime_chunk = 0; // auto: validated sm89/24SM sparse profile, baseline elsewhere
    bool force_generic_mont = false;
    int blocks = 0;                  // 0 = SM count * 8 resident/grid blocks
    uint64_t batch_primes = UINT64_C(1) << 18;
    uint64_t cpu_small_prime = 2;    // p=2 is structural after parity normalization
    uint32_t segment_mib = 8;
    PrimeMode prime_mode = PrimeMode::Auto;
    uint64_t mr_switch_sqrt = 100000000;
    uint32_t prime_prefetch = 16;
    uint32_t prime_threads = 0;
    uint32_t prime_region_batches = 4;
    uint32_t cuda_streams = 2;
    uint32_t progress_seconds = 60;
    bool verify_factors = false;
    bool quiet = false;

    bool help = false;
    bool version = false;
    bool engine_info = false;
    bool selftest = false;
};

struct Problem {
    Options opt;
    uint64_t stride = 1;             // 2 for odd base (only even a can survive parity)
    uint64_t candidate_count = 0;
    std::vector<uint32_t> term_bits;

    // Allocated only when -O/--outputfactors is used. Stores first new factor.
    std::vector<uint64_t> factor;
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
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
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

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::ostringstream _oss; \
        _oss << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": " \
             << cudaGetErrorString(_e); \
        ::gncw_cuda::fail(_oss.str()); \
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

static std::string option_value(int& i, int argc, char** argv, const std::string& arg) {
    size_t eq = arg.find('=');
    if (eq != std::string::npos) return arg.substr(eq + 1);
    if (i + 1 >= argc) fail("Missing value after " + arg);
    return argv[++i];
}

static uint32_t parse_mode_selection(const std::string& text) {
    if (text.empty() || text.size() > 6) fail("--mode requires distinct digits 1..6, e.g. 34, 135, 3456");
    uint32_t mask = 0;
    for (const char c : text) {
        if (c < '1' || c > '6') fail("--mode accepts only digits 1..6");
        const uint32_t bit = 1U << (c - '1');
        if (mask & bit) fail("Repeated digit in --mode selection");
        mask |= bit;
    }
    return mask;
}
static std::string mode_selection_text(uint32_t mask) {
    std::string result;
    for (int n = 1; n <= 6; ++n) if (mask & (1U << (n - 1))) result += char('0' + n);
    return result;
}
static void set_mode_selection(Options& o, const std::string& text) {
    o.mode_mask = parse_mode_selection(text);
    o.mode = static_cast<GncwMode>(mode_selection_text(o.mode_mask).front() - '0');
    o.mode_explicit = true;
}

static void parse_options(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { o.help = true; continue; }
        if (arg == "--version") { o.version = true; continue; }
        if (arg == "--engine-info") { o.engine_info = true; continue; }
        if (arg == "--selftest") { o.selftest = true; continue; }
        if (arg == "--applyandexit") { o.apply_and_exit = true; continue; }
        if (arg == "--verify") { o.verify_factors = true; continue; }
        if (arg == "--quiet") { o.quiet = true; continue; }
        if (arg == "--cpu-reference") { o.cpu_reference = true; continue; }

        auto is_long = [&](const char* name) {
            std::string n(name);
            return arg == n || arg.rfind(n + "=", 0) == 0;
        };
        auto short_value = [&](char c) -> std::string {
            if (arg.size() > 2) return arg.substr(2);
            if (i + 1 >= argc) fail(std::string("Missing value after -") + c);
            return argv[++i];
        };

        if (arg.rfind("-a", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.min_a = parse_u64(short_value('a'), 1, AMAX_MAX, "amin");
            o.min_a_explicit = true;
        } else if (is_long("--amin")) {
            o.min_a = parse_u64(option_value(i, argc, argv, arg), 1, AMAX_MAX, "amin");
            o.min_a_explicit = true;
        } else if (arg.rfind("-A", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.max_a = parse_u64(short_value('A'), 1, AMAX_MAX, "amax");
            o.max_a_explicit = true;
        } else if (is_long("--amax")) {
            o.max_a = parse_u64(option_value(i, argc, argv, arg), 1, AMAX_MAX, "amax");
            o.max_a_explicit = true;
        } else if (arg.rfind("-b", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.base = static_cast<uint32_t>(parse_u64(short_value('b'), 2, BMAX_MAX, "base"));
            o.base_explicit = true;
        } else if (is_long("--base")) {
            o.base = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 2, BMAX_MAX, "base"));
            o.base_explicit = true;
        } else if (arg.rfind("-m", 0) == 0 && arg.rfind("--", 0) != 0) {
            set_mode_selection(o, short_value('m'));
        } else if (is_long("--mode")) {
            set_mode_selection(o, option_value(i, argc, argv, arg));
        } else if (is_long("--checkpoint-seconds")) {
            o.checkpoint_seconds = static_cast<uint32_t>(parse_int(option_value(i, argc, argv, arg), 1, 86400, "checkpoint-seconds"));
        } else if (arg.rfind("-p", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.min_prime = parse_u64(short_value('p'), 1, PMAX_MAX, "pmin");
            o.min_prime_explicit = true;
        } else if (is_long("--pmin")) {
            o.min_prime = parse_u64(option_value(i, argc, argv, arg), 1, PMAX_MAX, "pmin");
            o.min_prime_explicit = true;
        } else if (arg.rfind("-P", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.max_prime = parse_u64(short_value('P'), 2, PMAX_MAX, "pmax");
            o.max_prime_explicit = true;
        } else if (is_long("--pmax")) {
            o.max_prime = parse_u64(option_value(i, argc, argv, arg), 2, PMAX_MAX, "pmax");
            o.max_prime_explicit = true;
        } else if (arg.rfind("-w", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.batch_primes = parse_u64(short_value('w'), 128, UINT64_C(1) << 30, "batch-primes");
        } else if (is_long("--worksize") || is_long("--batch-primes")) {
            o.batch_primes = parse_u64(option_value(i, argc, argv, arg), 128, UINT64_C(1) << 30, "batch-primes");
        } else if (arg.rfind("-i", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.input_terms = short_value('i');
        } else if (is_long("--inputterms") || is_long("--input")) {
            o.input_terms = option_value(i, argc, argv, arg);
        } else if (arg.rfind("-o", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.output_terms = short_value('o');
        } else if (is_long("--outputterms") || is_long("--output")) {
            o.output_terms = option_value(i, argc, argv, arg);
        } else if (arg.rfind("-I", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.input_factors = short_value('I');
        } else if (is_long("--inputfactors")) {
            o.input_factors = option_value(i, argc, argv, arg);
        } else if (arg.rfind("-O", 0) == 0 && arg.rfind("--", 0) != 0) {
            o.output_factors = short_value('O');
        } else if (is_long("--outputfactors")) {
            o.output_factors = option_value(i, argc, argv, arg);
        } else if (is_long("--device")) {
            o.device = parse_int(option_value(i, argc, argv, arg), 0, 255, "device");
        } else if (is_long("--threads")) {
            o.threads = parse_int(option_value(i, argc, argv, arg), 32, 1024, "threads");
        } else if (is_long("--gpu-prime-chunk")) {
            const auto value=option_value(i, argc, argv, arg);
            o.gpu_prime_chunk=value=="auto"?0:static_cast<uint32_t>(parse_u64(value, 128, 262144, "gpu-prime-chunk"));
        } else if (is_long("--montgomery")) {
            const auto value=option_value(i, argc, argv, arg);
            if(value!="auto" && value!="generic")fail("--montgomery must be auto or generic");
            o.force_generic_mont=value=="generic";
        } else if (is_long("--hot-gaps")) {
            const uint64_t h = parse_u64(option_value(i, argc, argv, arg), 0, 16, "hot-gaps");
            if (!(h == 0 || h == 2 || h == 4 || h == 6 || h == 8 || h == 12 || h == 16))
                fail("--hot-gaps must be one of 0, 2, 4, 6, 8, 12, or 16");
            o.sparse_hot_gaps = static_cast<uint32_t>(h);
        } else if (is_long("--blocks") || is_long("--gpuworkgroups")) {
            o.blocks = parse_int(option_value(i, argc, argv, arg), 0, 1000000, "blocks");
        } else if (is_long("--cpu-small-prime")) {
            o.cpu_small_prime = parse_u64(option_value(i, argc, argv, arg), 0, PMAX_MAX, "cpu-small-prime");
        } else if (is_long("--segment-mib")) {
            o.segment_mib = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 1, 2048, "segment-mib"));
        } else if (is_long("--mr-switch-sqrt")) {
            o.mr_switch_sqrt = parse_u64(option_value(i, argc, argv, arg), 1000, UINT32_MAX, "mr-switch-sqrt");
        } else if (is_long("--prime-generator")) {
            std::string v = option_value(i, argc, argv, arg);
            if (v == "auto") o.prime_mode = PrimeMode::Auto;
            else if (v == "primesieve" || v == "ps") o.prime_mode = PrimeMode::PrimeSieve;
            else if (v == "segmented") o.prime_mode = PrimeMode::Segmented;
            else if (v == "mr") o.prime_mode = PrimeMode::MillerRabin;
            else fail("prime-generator must be auto, primesieve, segmented, or mr");
        } else if (is_long("--prime-prefetch")) {
            o.prime_prefetch = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 1, 64, "prime-prefetch"));
        } else if (is_long("--prime-region-batches")) {
            o.prime_region_batches = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 1, 256, "prime-region-batches"));
        } else if (is_long("--cuda-streams")) {
            o.cuda_streams = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 1, 4, "cuda-streams"));
        } else if (is_long("--prime-threads")) {
            o.prime_threads = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 0, 64, "prime-threads"));
        } else if (arg == "--workers" || arg.rfind("--workers=", 0) == 0) {
            o.prime_threads = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 0, 64, "workers"));
        } else if (is_long("--progress-seconds") || is_long("--report-seconds")) {
            o.progress_seconds = static_cast<uint32_t>(parse_u64(option_value(i, argc, argv, arg), 1, 86400, "progress-seconds"));
        } else {
            fail("Unknown option: " + arg);
        }
    }

    if (o.threads % 32 != 0) fail("--threads must be a multiple of 32");
}

static void print_help() {
    std::cout
        << "GNCWSV v" << APP_VERSION << "\n"
        << "CUDA sieve for Generalized Cullen/Woodall and Near Cullen/Woodall forms with fixed base b.\n\n"
        << "Candidate modes (a varies; exponent is derived automatically):\n"
        << "  --mode 1   a*b^a-1       Generalized Woodall\n"
        << "  --mode 2   a*b^a+1       Generalized Cullen\n"
        << "  --mode 3   a*b^(a+1)-1   Near Woodall, 1st kind: (n-1)*b^n-1\n"
        << "  --mode 4   a*b^(a-1)-1   Near Woodall, 2nd kind: (n+1)*b^n-1\n"
        << "  --mode 5   a*b^(a+1)+1   Near Cullen,  1st kind: (n-1)*b^n+1\n"
        << "  --mode 6   a*b^(a-1)+1   Near Cullen,  2nd kind: (n+1)*b^n+1\n\n"
        << "Core options:\n"
        << "  -a, --amin A0            minimum a\n"
        << "  -A, --amax A1            maximum a\n"
        << "  -b, --base B              fixed base b\n"
        << "  -m, --mode DIGITS         select 1..6; 34, 135, 3456, 123456 combine modes\n"
        << "      --checkpoint-seconds N  multi-mode atomic checkpoint interval (default 60)\n"
        << "      --cpu-reference       bounded host-only correctness test; no CUDA calls\n"
        << "  -p, --pmin P0             test primes p > P0\n"
        << "  -P, --pmax P1             test primes p <= P1 (e.g. 1e12)\n"
        << "  -i, --inputterms FILE     resume from plain expression-per-line file\n"
        << "  -o, --outputterms FILE    write survivors, one full expression per line\n"
        << "  -I, --inputfactors FILE   apply existing 'p | expression' factors\n"
        << "  -O, --outputfactors FILE  append newly found 'p | expression' factors\n"
        << "      --applyandexit        apply -I and write output without sieving\n\n"
        << "Input/output expression syntax:\n"
        << "  879536*3^879537-1\n"
        << "  864194*3^864195+1\n"
        << "Output starts with a '# GNCWSV ...' resume header, then one expression per line.\n"
        << "Multi-mode files record modes/count/shared p and SHA-256; resume checks them strictly.\n"
        << "Single-mode legacy files remain supported. A multi-mode resume must keep the saved selection.\n\n"
        << "CUDA / prime-generation options:\n"
        << "      --device D             CUDA device index (default 0)\n"
        << "      --threads T            CUDA threads/block; dense uses a block/prime, compact a thread/prime (default 256)\n"
        << "      --hot-gaps H           compact shared hot-gap specialization: 0, 2, 4, 6, 8, 12, or 16 (default 6)\n"
        << "      --gpu-prime-chunk N    shared-mode GPU group size: auto(default) or128..262144\n"
        << "      --montgomery MODE     auto (per-chunk fast44) or generic (comparison)\n"
        << "      --blocks B             grid blocks; 0=auto (8/SM dense, 24/SM compact)\n"
        << "  -w, --batch-primes N       primes per producer batch (default 262144)\n"
        << "      --cpu-small-prime P    CPU handles p <= P (default 2)\n"
        << "      --prime-generator M    auto, primesieve, segmented, or mr\n"
        << "      --prime-prefetch N     queued prime batches (default 16)\n"
        << "      --prime-threads N      prime-generator workers; 0=auto\n"
        << "      --prime-region-batches N  batches per libprimesieve region (default 12)\n"
        << "      --cuda-streams N       CUDA streams/buffers, 1-4 (default 1)\n"
        << "      --progress-seconds N   progress/ETA print interval; rate is always last 60s (default 60)\n"
        << "      --segment-mib M        MiB per built-in worker segment (default 8)\n"
        << "      --verify               verify every reported factor on CPU\n"
        << "      --quiet                reduce progress output\n\n"
        << "The former efficiency/no-factor timeout system is intentionally removed.\n";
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
    return count_bits(p.term_bits);
}

static bool a_to_index(const Problem& p, uint64_t a, uint64_t& idx) {
    if (a < p.opt.min_a || a > p.opt.max_a) return false;
    uint64_t d = a - p.opt.min_a;
    if (d % p.stride != 0) return false;
    idx = d / p.stride;
    return idx < p.candidate_count;
}

static uint64_t index_to_a(const Problem& p, uint64_t idx) {
    return p.opt.min_a + idx * p.stride;
}

static int mode_offset(GncwMode mode) {
    switch (mode) {
        case GncwMode::Woodall:
        case GncwMode::Cullen:       return 0;
        case GncwMode::NearWoodall1:
        case GncwMode::NearCullen1:  return +1;
        case GncwMode::NearWoodall2:
        case GncwMode::NearCullen2:  return -1;
        default: fail("Internal invalid GNCW mode");
    }
}

static int mode_sign(GncwMode mode) {
    switch (mode) {
        case GncwMode::Woodall:
        case GncwMode::NearWoodall1:
        case GncwMode::NearWoodall2: return -1;
        case GncwMode::Cullen:
        case GncwMode::NearCullen1:
        case GncwMode::NearCullen2:  return +1;
        default: fail("Internal invalid GNCW mode");
    }
}

static const char* mode_name(GncwMode mode) {
    switch (mode) {
        case GncwMode::Woodall:      return "Generalized Woodall";
        case GncwMode::Cullen:       return "Generalized Cullen";
        case GncwMode::NearWoodall1: return "Near Woodall 1st";
        case GncwMode::NearWoodall2: return "Near Woodall 2nd";
        case GncwMode::NearCullen1:  return "Near Cullen 1st";
        case GncwMode::NearCullen2:  return "Near Cullen 2nd";
        default: return "unknown";
    }
}

static uint64_t exponent_for_a(const Problem& p, uint64_t a) {
    const int off = mode_offset(p.opt.mode);
    if (off > 0) return a + 1;
    if (off == 0) return a;
    if (a == 0) fail("Internal exponent underflow");
    return a - 1;
}

static void append_u64_dec(std::string& dst, uint64_t v) {
    char buf[24];
    int n = 0;
    do { buf[n++] = static_cast<char>('0' + (v % 10ULL)); v /= 10ULL; } while (v != 0ULL);
    while (n > 0) dst.push_back(buf[--n]);
}

static void append_term_line(std::string& dst, uint64_t a, uint32_t base, uint64_t exp_val, int sign) {
    append_u64_dec(dst, a);
    dst.push_back('*');
    append_u64_dec(dst, base);
    dst.push_back('^');
    append_u64_dec(dst, exp_val);
    dst.push_back(sign > 0 ? '+' : '-');
    dst.push_back('1');
    dst.push_back('\n');
}

static std::string term_text(const Problem& p, uint64_t a) {
    std::string s;
    s.reserve(40);
    append_u64_dec(s, a);
    s.push_back('*');
    append_u64_dec(s, p.opt.base);
    s.push_back('^');
    append_u64_dec(s, exponent_for_a(p, a));
    s.push_back(mode_sign(p.opt.mode) > 0 ? '+' : '-');
    s.push_back('1');
    return s;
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

static bool quotient_is_exact_power(uint64_t q, uint32_t base, uint64_t exponent) {
    if (exponent == 0) return q == 1;
    uint64_t used = 0;
    while (q > 1 && used < exponent) {
        if (q % base != 0) return false;
        q /= base;
        ++used;
    }
    return q == 1 && used == exponent;
}

static bool term_equals_prime_host(const Problem& pr, uint64_t p, uint64_t a) {
    const int sign = mode_sign(pr.opt.mode);
    uint64_t product = 0;
    if (sign > 0) {
        if (p == 0) return false;
        product = p - 1;
    } else {
        if (p == std::numeric_limits<uint64_t>::max()) return false;
        product = p + 1;
    }
    if (a == 0 || product % a != 0) return false;
    return quotient_is_exact_power(product / a, pr.opt.base, exponent_for_a(pr, a));
}

static bool factor_is_valid(const Problem& pr, uint64_t factor, uint64_t a) {
    if (factor < 2) return false;
    uint64_t power = pow_mod_host(pr.opt.base, exponent_for_a(pr, a), factor);
    uint64_t r = mul_mod_host(a % factor, power, factor);
    if (mode_sign(pr.opt.mode) > 0)
        r = (r + 1 == factor) ? 0 : r + 1;
    else
        r = (r == 0) ? factor - 1 : r - 1;
    return r == 0 && !term_equals_prime_host(pr, factor, a);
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

    void load() {
#if defined(_WIN32)
        static const char* names[] = {
            "primesieve.dll", "libprimesieve.dll"
        };
        for (const char* name : names) {
            handle_ = LoadLibraryA(name);
            if (handle_) { loaded_name_ = name; break; }
        }
        if (!handle_) {
            error_text_ = "primesieve.dll was not found";
            return;
        }
#else
#if defined(__linux__)
        {
            char exe_buf[4096];
            const ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf));
            if (n > 0 && static_cast<size_t>(n) < sizeof(exe_buf)) {
                std::string dir(exe_buf, static_cast<size_t>(n));
                const auto sl = dir.rfind('/');
                if (sl != std::string::npos) {
                    dir.resize(sl + 1);
                    for (const char* rel : {"lib/libprimesieve.so.12", "libprimesieve.so.12"}) {
                        std::string cand = dir + rel;
                        if (access(cand.c_str(), F_OK) == 0) {
                            dlerror();
                            handle_ = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
                            if (handle_) { loaded_name_ = cand; break; }
                        }
                    }
                }
            }
        }
#endif
        static const char* names[] = {
            "libprimesieve.so.13", "libprimesieve.so.12",
            "libprimesieve.so.11", "libprimesieve.so"
#if defined(__APPLE__)
            , "libprimesieve.dylib"
#endif
        };
        if (!handle_) {
            for (const char* name : names) {
                dlerror();
                handle_ = dlopen(name, RTLD_NOW | RTLD_LOCAL);
                if (handle_) { loaded_name_ = name; break; }
            }
        }
        if (!handle_) {
            const char* e = dlerror();
            error_text_ = e ? e : "libprimesieve was not found";
            return;
        }
#endif
        using VerFn = const char* (*)();
        if (auto ver_fn = symbol<VerFn>("primesieve_version")) {
            const char* vstr = ver_fn();
            int maj = vstr ? std::atoi(vstr) : 0;
            if (maj < 7 || maj > 13) {
                error_text_ = std::string("unsupported libprimesieve ABI version: ") + (vstr ? vstr : "null");
                close();
                return;
            }
        }
        init_ = symbol<InitFn>("primesieve_init");
        free_ = symbol<FreeFn>("primesieve_free_iterator");
        jump_ = symbol<JumpFn>("primesieve_jump_to");
        skip_ = symbol<JumpFn>("primesieve_skipto");
        generate_ = symbol<GenerateFn>("primesieve_generate_next_primes");
        if (!available()) {
            error_text_ = "loaded library is missing the primesieve iterator API";
            close();
        }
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
                                 cudaHostAllocPortable));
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
                                 cudaHostAllocPortable));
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
                bool quiet, int cuda_device = 0)
        : pmin_(pmin), pmax_(pmax), batch_size_(batch_size),
          segment_mib_(segment_mib),
          ps_region_batches_(std::max<uint32_t>(1, prime_region_batches)),
          prime_prefetch_(std::max<uint32_t>(1, prime_prefetch)),
          cuda_streams_(std::max<uint32_t>(1, cuda_streams)),
          quiet_(quiet), cuda_device_(cuda_device) {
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

                // Each iterator owns one coarse region.  Regions are filled
                // directly into page-locked memory, so libprimesieve output
                // can be copied to the device without the old vector->pinned
                // staging memcpy.  Additional pool entries cover batches
                // already queued for the consumer and CUDA streams whose H2D
                // copies are still in flight.
                ps_max_outstanding_regions_ = std::max<size_t>(2, prime_threads_) + 2;
                size_t queued_regions =
                    (static_cast<size_t>(prime_prefetch_) + ps_region_batches_ - 1) /
                    ps_region_batches_;
                size_t max_pinned_regions = ps_max_outstanding_regions_ +
                    queued_regions + static_cast<size_t>(cuda_streams_) + 1;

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
        (void)cudaSetDevice(cuda_device_);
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

                bool wake = false;
                {
                    std::lock_guard<std::mutex> lock(ps_mu_);
                    ps_completed_regions_.emplace(region.id, std::move(result));
                    wake = (region.id == ps_next_consume_id_);
                }
                if (wake) ps_cv_ready_.notify_one();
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
    uint32_t cuda_streams_ = 2;
    bool quiet_;
    int cuda_device_ = 0;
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

// ------------------------- candidate construction and plain-text parsing -------------------------

struct ParsedExpression {
    uint64_t a = 0;
    uint32_t base = 0;
    uint64_t exponent = 0;
    int sign = 0;
    GncwMode mode = GncwMode::Unknown;
};

struct ResumeHeader {
    bool present = false;
    uint64_t p = 0;
    uint32_t base = 0;
    GncwMode mode = GncwMode::Unknown;
    uint64_t amin = 0;
    uint64_t amax = 0;
};

struct InputTermsData {
    std::vector<ParsedExpression> entries;
    ResumeHeader header;
};

static GncwMode mode_from_offset_sign(int offset, int sign) {
    if (offset == 0  && sign == -1) return GncwMode::Woodall;
    if (offset == 0  && sign == +1) return GncwMode::Cullen;
    if (offset == +1 && sign == -1) return GncwMode::NearWoodall1;
    if (offset == -1 && sign == -1) return GncwMode::NearWoodall2;
    if (offset == +1 && sign == +1) return GncwMode::NearCullen1;
    if (offset == -1 && sign == +1) return GncwMode::NearCullen2;
    fail("Internal invalid offset/sign pair");
}

static bool scan_u64_dec(const char*& p, const char* end, uint64_t& out) {
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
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

static ParsedExpression parse_expression_line(const std::string& raw, uint64_t line_number = 0) {
    const char* p = raw.data();
    const char* end = p + raw.size();
    for (const char* q = p; q + 1 < end; ++q) {
        if (q[0] == '/' && q[1] == '/') { end = q; break; }
    }
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;

    auto bad = [&]() {
        std::ostringstream oss;
        if (line_number) oss << "line " << line_number << ": ";
        oss << "expected full expression like 879536*3^879537-1, got '" << raw << "'";
        fail(oss.str());
    };

    uint64_t a_val = 0, b_val = 0, e_val = 0;
    if (!scan_u64_dec(p, end, a_val)) bad();
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end || *p != '*') bad();
    ++p;
    if (!scan_u64_dec(p, end, b_val)) bad();
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end || *p != '^') bad();
    ++p;
    if (!scan_u64_dec(p, end, e_val)) bad();
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end || (*p != '+' && *p != '-')) bad();
    const int sign = (*p == '+') ? +1 : -1;
    ++p;
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end || *p != '1') bad();
    ++p;
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p != end) bad();

    if (a_val < 1 || a_val > AMAX_MAX) fail("a out of range");
    if (b_val < 2 || b_val > BMAX_MAX) fail("base out of range");
    if (e_val > UINT64_C(0xffffffff)) fail("exponent out of range");

    ParsedExpression x;
    x.a = a_val;
    x.base = static_cast<uint32_t>(b_val);
    x.exponent = e_val;
    x.sign = sign;

    int offset = 0;
    if (x.exponent == x.a) offset = 0;
    else if (x.exponent == x.a + 1) offset = +1;
    else if (x.a >= 1 && x.exponent + 1 == x.a) offset = -1;
    else {
        std::ostringstream oss;
        if (line_number) oss << "line " << line_number << ": ";
        oss << "exponent must be a, a+1, or a-1: " << raw;
        fail(oss.str());
    }
    if (offset == -1 && x.a < 2) {
        std::ostringstream oss;
        if (line_number) oss << "line " << line_number << ": ";
        oss << "2nd-kind Near Cullen/Woodall requires a>=2 (positive exponent): " << raw;
        fail(oss.str());
    }
    x.mode = mode_from_offset_sign(offset, x.sign);
    return x;
}

static void configure_candidate_lattice(Problem& p) {
    p.stride = 1;
    if (p.opt.base & 1U) {
        // For odd b, b^e is odd. Odd a would make a*b^e +/- 1 even (>2),
        // so only even a need to enter the sieve.
        p.stride = 2;
        if (p.opt.min_a & 1ULL) ++p.opt.min_a;
        if (p.opt.max_a & 1ULL) --p.opt.max_a;
    }
    if (p.opt.max_a < p.opt.min_a)
        fail("No candidates remain after parity normalization");
    p.candidate_count = (p.opt.max_a - p.opt.min_a) / p.stride + 1;
}

static ResumeHeader parse_resume_header(const std::string& stripped, uint64_t line_number) {
    ResumeHeader h;
    static const std::regex re(
        R"(^#\s*GNCWSV\s+p=(\d+)\s+base=(\d+)\s+mode=(\d+)\s+amin=(\d+)\s+amax=(\d+)\s*$)",
        std::regex::icase);
    std::smatch m;
    if (!std::regex_match(stripped, m, re)) return h;

    h.present = true;
    h.p = parse_u64(m[1].str(), 1, PMAX_MAX, "resume p");
    h.base = static_cast<uint32_t>(parse_u64(m[2].str(), 2, BMAX_MAX, "resume base"));
    // Current GNCWSV output writes the public six-mode numbering directly
    // (1..6).  The previous parser accidentally classified the same GNCWSV
    // tag as a four-mode legacy format, which made valid mode 5/6 resume
    // files impossible to reload.
    h.mode = static_cast<GncwMode>(parse_int(m[3].str(), 1, 6, "resume mode"));
    h.amin = parse_u64(m[4].str(), 1, AMAX_MAX, "resume amin");
    h.amax = parse_u64(m[5].str(), 1, AMAX_MAX, "resume amax");
    if (h.amin > h.amax) {
        std::ostringstream oss;
        oss << "line " << line_number << ": resume header amin exceeds amax";
        fail(oss.str());
    }
    return h;
}

static InputTermsData read_expression_file(const std::string& filename) {
    std::ifstream in(filename);
    if (!in) fail("Unable to open input terms file: " + filename);
    InputTermsData data;
    std::string raw;
    uint64_t line_number = 0;
    while (std::getline(in, raw)) {
        ++line_number;
        std::string stripped = trim(raw);
        if (stripped.empty() || stripped.rfind("//", 0) == 0) continue;
        if (stripped.rfind("#", 0) == 0) {
            ResumeHeader h = parse_resume_header(stripped, line_number);
            if (h.present) {
                if (data.header.present)
                    fail("Multiple GNCWSV resume headers in input terms file");
                data.header = h;
            }
            continue; // all # lines are comments for expression parsing
        }
        data.entries.push_back(parse_expression_line(raw, line_number));
    }
    if (data.entries.empty()) fail("Input terms file contains no candidate expressions");
    return data;
}

static void load_input_terms(Problem& p) {
    InputTermsData input = read_expression_file(p.opt.input_terms);
    std::vector<ParsedExpression>& entries = input.entries;
    const uint32_t file_base = entries.front().base;
    const GncwMode file_mode = entries.front().mode;

    for (const auto& x : entries) {
        if (x.base != file_base)
            fail("Input file contains multiple bases; GNCWSV requires one fixed base per run");
        if (x.mode != file_mode)
            fail("Input file contains multiple GNCW modes; use one --mode per run");
    }

    if (input.header.present) {
        if (input.header.base != file_base)
            fail("Resume header base does not match expressions in input file");
        if (input.header.mode != file_mode)
            fail("Resume header mode does not match expressions in input file");
        for (const auto& x : entries) {
            if (x.a < input.header.amin || x.a > input.header.amax)
                fail("Resume header a-range does not contain every expression in input file");
        }

        if (p.opt.min_prime_explicit && p.opt.min_prime > input.header.p) {
            std::ostringstream oss;
            oss << "--pmin=" << p.opt.min_prime << " is above resume header p="
                << input.header.p << "; this would skip an unsieved prime interval";
            fail(oss.str());
        }
        if (p.opt.min_prime < input.header.p) {
            if (p.opt.min_prime_explicit && !p.opt.quiet)
                std::cout << "Raising --pmin from " << p.opt.min_prime
                          << " to resume header p=" << input.header.p << ".\n";
            p.opt.min_prime = input.header.p;
        }
    }

    if (p.opt.base_explicit && p.opt.base != file_base)
        fail("--base does not match expressions in input file");
    if (p.opt.mode_explicit && p.opt.mode != file_mode)
        fail("--mode does not match expressions in input file");
    p.opt.base = file_base;
    p.opt.mode = file_mode;

    uint64_t file_min = AMAX_MAX, file_max = 0;
    for (const auto& x : entries) {
        file_min = std::min(file_min, x.a);
        file_max = std::max(file_max, x.a);
    }
    // Candidate files are explicit lists.  On resume, the historical amin/amax
    // in the header does not need to be kept as live lattice space: terms that
    // are no longer present can never reappear.  Shrink the implicit bounds to
    // the current file contents unless the user explicitly requested bounds.
    // The resume prime p is still honored above, so no prime interval is skipped.
    if (!p.opt.min_a_explicit) p.opt.min_a = file_min;
    if (!p.opt.max_a_explicit) p.opt.max_a = file_max;
    if (p.opt.min_a > p.opt.max_a) fail("amin must not exceed amax");
    if (mode_offset(p.opt.mode) < 0 && p.opt.min_a < 2)
        fail("Modes 4 and 6 require a>=2");

    configure_candidate_lattice(p);
    fill_bits(p.term_bits, p.candidate_count, false);

    uint64_t kept = 0, parity_dropped = 0;
    for (const auto& x : entries) {
        if (x.a < p.opt.min_a || x.a > p.opt.max_a) continue;
        uint64_t idx = 0;
        if (!a_to_index(p, x.a, idx)) {
            ++parity_dropped;
            continue;
        }
        if (!bit_test(p.term_bits, idx)) {
            bit_set(p.term_bits, idx);
            ++kept;
        }
    }
    if (kept == 0) fail("No input candidates remain in the selected range");
    if (parity_dropped && !p.opt.quiet)
        std::cout << "Discarded " << parity_dropped
                  << " trivially even input candidate(s) by parity.\n";
}

static void initialize_generated_terms(Problem& p) {
    if (!p.opt.min_a_explicit || !p.opt.max_a_explicit)
        fail("--amin and --amax are required without -i/--inputterms");
    if (!p.opt.base_explicit) fail("--base is required without -i/--inputterms");
    if (!p.opt.mode_explicit) fail("--mode {1|2|3|4|5|6} is required without -i/--inputterms");
    if (p.opt.min_a > p.opt.max_a) fail("amin must not exceed amax");
    if (mode_offset(p.opt.mode) < 0 && p.opt.min_a < 2)
        fail("Modes 4 and 6 require a>=2");

    configure_candidate_lattice(p);
    fill_bits(p.term_bits, p.candidate_count, true);
}

static void allocate_factor_storage(Problem& p) {
    if (p.opt.output_factors.empty()) return;
    p.factor.assign(static_cast<size_t>(p.candidate_count), 0);
}

static void normalize_and_validate_problem(Problem& p) {
    if (!p.opt.input_terms.empty()) load_input_terms(p);
    else initialize_generated_terms(p);

    // p=2 cannot divide any parity-surviving candidate.
    p.opt.min_prime = std::max<uint64_t>(p.opt.min_prime, 2);
    if (p.opt.max_prime <= p.opt.min_prime) fail("pmax must be greater than pmin");

    allocate_factor_storage(p);

    if (p.opt.output_terms.empty()) {
        std::ostringstream name;
        name << "gncw_b" << p.opt.base << "_m" << static_cast<int>(p.opt.mode)
             << "_a" << p.opt.min_a << '_' << p.opt.max_a << ".txt";
        p.opt.output_terms = name.str();
    }
}

// ------------------------- apply factor file -------------------------

static void apply_factor_file(Problem& p) {
    if (p.opt.input_factors.empty()) return;
    std::ifstream in(p.opt.input_factors);
    if (!in) fail("Unable to open factor file: " + p.opt.input_factors);

    std::string line;
    uint64_t line_number = 0, read = 0, applied = 0, unrelated = 0;
    while (std::getline(in, line)) {
        ++line_number;
        std::string stripped = trim(line);
        if (stripped.empty() || stripped.rfind("//", 0) == 0 || stripped.rfind("#", 0) == 0)
            continue;

        size_t bar = stripped.find('|');
        if (bar == std::string::npos)
            fail("Malformed factor line " + std::to_string(line_number) + ": " + line);

        uint64_t factor = parse_u64(trim(stripped.substr(0, bar)), 2, PMAX_MAX, "factor");
        ParsedExpression x = parse_expression_line(trim(stripped.substr(bar + 1)), line_number);
        ++read;

        // Factor files may contain several GNCW jobs.  Ignore other families/bases.
        if (x.base != p.opt.base || x.mode != p.opt.mode) {
            ++unrelated;
            continue;
        }

        uint64_t idx = 0;
        if (!a_to_index(p, x.a, idx)) continue;
        if (!bit_test(p.term_bits, idx)) continue;
        if (!factor_is_valid(p, factor, x.a))
            fail("Invalid factor on line " + std::to_string(line_number) + ": " + line);
        if (bit_clear(p.term_bits, idx)) ++applied;
    }

    if (!p.opt.quiet) {
        std::cout << "Applied " << applied << " of " << read << " input factor line(s)";
        if (unrelated) std::cout << " (ignored " << unrelated << " other base/mode line(s))";
        std::cout << ".\n";
    }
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

__device__ __forceinline__ uint64_t d_mont64_ninv(uint64_t n) {
    uint32_t x32 = (3u * static_cast<uint32_t>(n)) ^ 2u;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    uint64_t x = static_cast<uint64_t>(x32);
    x *= 2ULL - n * x;
    return 0ULL - x;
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

// Exact 8-byte Montgomery multiply for p < 2^44 (a, b < p -> exact result in [0, p))
__device__ __forceinline__ uint64_t mm44_mul(uint64_t a, uint64_t b, uint64_t p, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b);
    const uint32_t b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(p);
    const uint32_t n1 = static_cast<uint32_t>(p >> 32);

    const uint64_t p00 = static_cast<uint64_t>(a0) * b0;
    const uint64_t cross = (p00 >> 32)
                         + static_cast<uint64_t>(a0) * b1
                         + static_cast<uint64_t>(a1) * b0;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    uint32_t t1 = static_cast<uint32_t>(cross);
    uint64_t t2 = (cross >> 32) + static_cast<uint64_t>(a1) * b1;

    const uint32_t m0 = t0 * ni32;
    const uint64_t u0 = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(t1)
                      + static_cast<uint64_t>(m0) * n1
                      + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1);
    t2 += (u1 >> 32);

    const uint32_t m1 = t1 * ni32;
    const uint64_t v0 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m1) * n0;
    uint64_t r = t2 + static_cast<uint64_t>(m1) * n1 + (v0 >> 32);
    if (r >= p) r -= p;
    return r;
}

__device__ __forceinline__ uint64_t d_pow_mont44(uint64_t x, uint64_t e, uint64_t rmod, uint64_t p, uint32_t ni32) {
    uint64_t r = rmod;
    while (e) {
        if (e & 1ULL) r = mm44_mul(r, x, p, ni32);
        e >>= 1;
        if (e) x = mm44_mul(x, x, p, ni32);
    }
    return r;
}

// Carry-safe 64-bit Shoup lazy mul (GFNSV 1.6 exact __umul64hi, exact for ALL p < 2^62!)
__device__ __forceinline__ uint64_t shoup64_lazy1(uint64_t r, uint64_t c, uint64_t w, uint64_t neg_p) {
    const uint64_t q = __umul64hi(r, w);
    return r * c + q * neg_p;
}

// 5-mul-IMAD Small-c Barrett lazy step (proven closed on [0, 2*p) for c <= 2^27 and p * c < 2^63!)
__device__ __forceinline__ uint64_t barrett5_lazy(
    uint64_t r, uint32_t c32, uint32_t sh_b, uint32_t inv32, uint64_t neg_p) {
    const uint64_t v = r * static_cast<uint64_t>(c32);
    const uint32_t vh = static_cast<uint32_t>(v >> sh_b);
    const uint32_t q = __umulhi(vh, inv32);
    return v + static_cast<uint64_t>(q) * neg_p;
}

__device__ __forceinline__ uint64_t barrett5_exact(
    uint64_t r, uint32_t c32, uint32_t sh_b, uint32_t inv32, uint64_t p, uint64_t neg_p) {
    uint64_t res = barrett5_lazy(r, c32, sh_b, inv32, neg_p);
    if (res >= p) res -= p;
    return res;
}

__device__ __forceinline__ uint64_t newton64_x2(uint64_t p, int& out_s) {
    const int s = __clzll(p);
    out_s = s;
    const uint64_t dn = p << s;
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

__device__ __forceinline__ uint64_t newton64_to_mont(uint64_t a, uint64_t p, uint64_t x2, int s) {
    if (a == 0ULL) return 0ULL;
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

__device__ __forceinline__ uint64_t newton64_shoup_q(uint64_t a, uint64_t p, uint64_t x2, int s) {
    if (a == 0ULL) return 0ULL;
    const uint64_t u = a << s;
    const uint64_t u_lo = u * x2;
    uint64_t q = (__umul64hi(u, x2) << 1) | (u_lo >> 63);
    int64_t rem_s = static_cast<int64_t>(UINT64_C(0) - q * p);
    if (rem_s < 0) {
        do { --q; rem_s += static_cast<int64_t>(p); } while (rem_s < 0);
    } else if (rem_s >= static_cast<int64_t>(p)) {
        do { ++q; rem_s -= static_cast<int64_t>(p); } while (rem_s >= static_cast<int64_t>(p));
    }
    return q;
}

__device__ __forceinline__ uint64_t udiv64_const_62(uint64_t x, uint64_t magic, uint32_t shift) {
    return __umul64hi(x, magic) >> shift;
}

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

__device__ __noinline__ uint64_t d_inv_base_slow(
    uint32_t base, uint64_t p, uint64_t magic, uint32_t shift, bool fast_p) {
    if (fast_p || static_cast<uint64_t>(base) < p) {
        const uint64_t q_p = udiv64_const_62(p, magic, shift);
        const uint32_t r = static_cast<uint32_t>(p - q_p * base);
        if (r == 0u) return 0ULL;
        const uint32_t inv_r = d_inv_u32_fast(r, base);
        if (inv_r == 0u) return 0ULL;
        const uint64_t s = static_cast<uint64_t>(base - inv_r);
        const uint64_t tail = udiv64_const_62(UINT64_C(1) + s * r, magic, shift);
        return s * q_p + tail;
    }
    const uint32_t b_mod = base % static_cast<uint32_t>(p);
    return static_cast<uint64_t>(d_inv_u32_fast(b_mod, static_cast<uint32_t>(p)));
}

template <bool FastP>
__device__ __forceinline__ uint64_t d_inv_base_62(
    uint32_t base, uint64_t p, BaseDivMagic bdiv, const uint2* __restrict__ inv_lut2) {
    if (base == 2u) return (p + 1ULL) >> 1;
    if constexpr (FastP) {
#if GNCWSV_OPT_LUT2
        if (inv_lut2 != nullptr) {
            const uint64_t q_p = udiv64_const_62(p, bdiv.magic, bdiv.shift);
            const uint32_t r = static_cast<uint32_t>(p - q_p * base);
            if (r == 0u) return 0ULL;
            const uint2 st = __ldg(inv_lut2 + r);
            if (st.x == 0u) return 0ULL;
            return static_cast<uint64_t>(st.x) * q_p + static_cast<uint64_t>(st.y);
        }
#endif
        return d_inv_base_slow(base, p, bdiv.magic, bdiv.shift, true);
    } else {
        if (static_cast<uint64_t>(base) < p) {
#if GNCWSV_OPT_LUT2
            if (inv_lut2 != nullptr) {
                const uint64_t q_p = udiv64_const_62(p, bdiv.magic, bdiv.shift);
                const uint32_t r = static_cast<uint32_t>(p - q_p * base);
                if (r == 0u) return 0ULL;
                const uint2 st = __ldg(inv_lut2 + r);
                if (st.x == 0u) return 0ULL;
                return static_cast<uint64_t>(st.x) * q_p + static_cast<uint64_t>(st.y);
            }
#endif
        }
        return d_inv_base_slow(base, p, bdiv.magic, bdiv.shift, false);
    }
}

__device__ __forceinline__ uint64_t d_pow_mont64(uint64_t x, uint64_t e, uint64_t rmod, uint64_t p, uint64_t ni64) {
    uint64_t r = rmod;
    while (e) {
        if (e & 1ULL) r = mm64_mul(r, x, p, ni64);
        e >>= 1;
        if (e) x = mm64_mul(x, x, p, ni64);
    }
    return r;
}

__device__ __noinline__ bool d_term_equals_prime_gncw(
    uint64_t p, uint64_t a, uint32_t base, uint64_t exponent, int sign) {
    if (exponent >= 62ULL) return false;
    const uint64_t target = (sign > 0) ? (p - 1ULL) : (p + 1ULL);
    if (target < a) return false;
    uint64_t v = a;
    for (uint64_t i = 0; i < exponent; ++i) {
        if (__umul64hi(v, static_cast<uint64_t>(base)) != 0ULL) return false;
        v *= static_cast<uint64_t>(base);
        if (v > target) return false;
    }
    return v == target;
}

struct FusedModeDesc {
    uint32_t num_modes;
    uint32_t base;
    uint32_t stride_shift;
    uint32_t step_c32;
    BaseDivMagic bdiv;
    const uint2* inv_lut2;
    uint64_t min_e;
    uint64_t max_e;
    uint64_t e_count;
    int8_t exp_off[6];
    int8_t sign[6];
    uint64_t min_a[6];
    uint64_t max_a[6];
    uint32_t* term_bits[6];
    uint64_t* factors[6];
    unsigned long long* removed_counts;
};

__device__ __forceinline__ void d_record_fused_hit(
    const FusedModeDesc& md, uint64_t p, uint64_t e, uint64_t rc, bool fast_p) {
    const uint64_t p_minus_rc = (rc == 0ULL) ? 0ULL : (p - rc);
    for (uint32_t s = 0u; s < md.num_modes; ++s) {
        const int64_t a_signed = static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[s]);
        if (a_signed < static_cast<int64_t>(md.min_a[s]) || a_signed > static_cast<int64_t>(md.max_a[s])) continue;
        const uint64_t a = static_cast<uint64_t>(a_signed);
        const uint64_t target = (md.sign[s] < 0) ? rc : p_minus_rc;
        const uint64_t a_cmp = fast_p ? a : (a < p ? a : (a % p));
        if (target != a_cmp) continue;
        const uint64_t idx = (a - md.min_a[s]) >> md.stride_shift;
        const uint64_t wi = idx >> 5;
        const uint32_t bit = UINT32_C(1) << (idx & 31u);
        if ((__ldg(md.term_bits[s] + wi) & bit) == 0u) continue;
        if (d_term_equals_prime_gncw(p, a, md.base, e, md.sign[s])) continue;
        const uint32_t old = atomicAnd(md.term_bits[s] + wi, ~bit);
        if (old & bit) {
            atomicAdd(md.removed_counts + s, 1ULL);
            if (md.factors[s]) md.factors[s][idx] = p;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define GNCW_DENSE_MIN_BLKS 4
#define GNCW_SPARSE_MIN_BLKS 4
#else
#define GNCW_DENSE_MIN_BLKS 5
#define GNCW_SPARSE_MIN_BLKS 4
#endif

template<bool SingleMode, bool UseBarrett, bool FastP>
__global__ __launch_bounds__(128, GNCW_DENSE_MIN_BLKS) void gncwsieve_dense_fused_kernel(
    const uint64_t* __restrict__ primes, uint64_t prime_count, FusedModeDesc md) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t tstride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t e_step = UINT64_C(1) << md.stride_shift;

    auto run_single_prime = [&](uint64_t p) {
        if (p <= 2ULL || !(p & 1ULL) || md.e_count == 0ULL) return;
        if constexpr (!FastP) {
            if (p <= static_cast<uint64_t>(md.base) && (static_cast<uint64_t>(md.base) % p) == 0ULL) return;
        }
        const uint64_t inv_b = d_inv_base_62<FastP>(md.base, p, md.bdiv, md.inv_lut2);
        if (inv_b == 0ULL) return;

        const uint64_t ni64 = d_mont64_ninv(p);
        int sh_x2;
        const uint64_t x2 = newton64_x2(p, sh_x2);
        const uint64_t rmod = newton64_to_mont(1ULL, p, x2, sh_x2);
        const uint64_t inv_bm = newton64_to_mont(inv_b, p, x2, sh_x2);
        uint64_t r = mm64_red(d_pow_mont64(inv_bm, md.max_e, rmod, p, ni64), p, ni64);
        const uint64_t neg_p = UINT64_C(0) - p;

        if constexpr (SingleMode) {
            if (md.sign[0] > 0 && r != 0ULL) r = p - r;
        }

        uint32_t sh_b = 0u, inv32 = 0u;
        uint64_t step_ord = 0ULL, step_sh = 0ULL;
        if constexpr (UseBarrett) {
            const uint32_t k_b = 64u - static_cast<uint32_t>(sh_x2);
            sh_b = k_b - 2u;
            inv32 = static_cast<uint32_t>(x2 >> 33) - 1u;
        } else {
            const uint64_t b_mod = FastP ? static_cast<uint64_t>(md.base)
                : ((static_cast<uint64_t>(md.base) < p) ? static_cast<uint64_t>(md.base) : (static_cast<uint64_t>(md.base) % p));
            const uint64_t b_m = newton64_to_mont(b_mod, p, x2, sh_x2);
            const uint64_t step_m = (md.stride_shift != 0u) ? mm64_mul(b_m, b_m, p, ni64) : b_m;
            step_ord = mm64_red(step_m, p, ni64);
            step_sh = GNCWSV_OPT_SHOUP ? newton64_shoup_q(step_ord, p, x2, sh_x2) : step_m;
#if !GNCWSV_OPT_SHOUP
            r = newton64_to_mont(r, p, x2, sh_x2);
#endif
        }

        uint64_t e = md.max_e;
        if constexpr (FastP) {
            if constexpr (SingleMode) {
                uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[0]));
                for (uint64_t iter = md.e_count; iter > 0ULL; --iter) {
                    const uint64_t rc = (r >= p) ? (r - p) : r;
                    if (rc == a_cur) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                    if (iter > 1ULL) {
                        if constexpr (UseBarrett) r = barrett5_lazy(r, md.step_c32, sh_b, inv32, neg_p);
#if GNCWSV_OPT_SHOUP
                        else r = shoup64_lazy1(r, step_ord, step_sh, neg_p);
#else
                        else r = mm64_mul(r, step_sh, p, ni64);
#endif
                        e -= e_step;
                        a_cur -= e_step;
                    }
                }
            } else {
                for (uint64_t iter = md.e_count; iter > 0ULL; --iter) {
                    const uint64_t rc = (r >= p) ? (r - p) : r;
                    const uint64_t u = rc - (e - 1ULL);
                    const uint64_t w = (p + 1ULL - e) - rc;
                    if ((u <= 2ULL) | (w <= 2ULL)) d_record_fused_hit(md, p, e, rc, true);
                    if (iter > 1ULL) {
                        if constexpr (UseBarrett) r = barrett5_lazy(r, md.step_c32, sh_b, inv32, neg_p);
#if GNCWSV_OPT_SHOUP
                        else r = shoup64_lazy1(r, step_ord, step_sh, neg_p);
#else
                        else r = mm64_mul(r, step_sh, p, ni64);
#endif
                        e -= e_step;
                    }
                }
            }
        } else {
            uint64_t e_mod = (e < p) ? e : (e % p);
            const uint64_t step_mod = (e_step < p) ? e_step : (e_step % p);
            for (uint64_t iter = md.e_count; iter > 0ULL; --iter) {
                const uint64_t rc = (r >= p) ? (r - p) : r;
                if constexpr (SingleMode) {
                    const uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[0]));
                    const uint64_t a_mod = (a_cur < p) ? a_cur : (a_cur % p);
                    if (rc == a_mod) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                } else {
                    const uint64_t am = (e_mod != 0ULL) ? (e_mod - 1ULL) : (p - 1ULL);
                    const uint64_t ap = (e_mod + 1ULL == p) ? 0ULL : (e_mod + 1ULL);
                    const uint64_t prc = (rc == 0ULL) ? 0ULL : (p - rc);
                    if (rc == am || rc == e_mod || rc == ap || prc == am || prc == e_mod || prc == ap) {
                        d_record_fused_hit(md, p, e, rc, false);
                    }
                }
                if (iter > 1ULL) {
                    if constexpr (UseBarrett) r = barrett5_lazy(r, md.step_c32, sh_b, inv32, neg_p);
#if GNCWSV_OPT_SHOUP
                    else r = shoup64_lazy1(r, step_ord, step_sh, neg_p);
#else
                    else r = mm64_mul(r, step_sh, p, ni64);
#endif
                    e -= e_step;
                    e_mod = (e_mod >= step_mod) ? (e_mod - step_mod) : (e_mod + p - step_mod);
                }
            }
        }
    };

#if GNCWSV_OPT_DENSE_ILP2
    if constexpr (UseBarrett && FastP) {
        if (md.e_count == 0ULL) return;
        for (uint64_t pi0 = tid; pi0 < prime_count; pi0 += 2ULL * tstride) {
            const uint64_t pi1 = pi0 + tstride;
            if (pi1 >= prime_count) {
                run_single_prime(__ldg(primes + pi0));
                break;
            }
            const uint64_t p0 = __ldg(primes + pi0);
            const uint64_t p1 = __ldg(primes + pi1);
            const uint64_t inv0 = (p0 > 2ULL && (p0 & 1ULL)) ? d_inv_base_62<true>(md.base, p0, md.bdiv, md.inv_lut2) : 0ULL;
            const uint64_t inv1 = (p1 > 2ULL && (p1 & 1ULL)) ? d_inv_base_62<true>(md.base, p1, md.bdiv, md.inv_lut2) : 0ULL;
            if (inv0 == 0ULL || inv1 == 0ULL) {
                if (inv0 != 0ULL) run_single_prime(p0);
                if (inv1 != 0ULL) run_single_prime(p1);
                continue;
            }
            const uint64_t ni0 = d_mont64_ninv(p0);
            int s0; const uint64_t x2_0 = newton64_x2(p0, s0);
            const uint64_t rmod0 = newton64_to_mont(1ULL, p0, x2_0, s0);
            uint64_t r0 = mm64_red(d_pow_mont64(newton64_to_mont(inv0, p0, x2_0, s0), md.max_e, rmod0, p0, ni0), p0, ni0);
            const uint32_t sh_b0 = (64u - static_cast<uint32_t>(s0)) - 2u;
            const uint32_t inv32_0 = static_cast<uint32_t>(x2_0 >> 33) - 1u;
            const uint64_t neg_p0 = UINT64_C(0) - p0;

            const uint64_t ni1 = d_mont64_ninv(p1);
            int s1; const uint64_t x2_1 = newton64_x2(p1, s1);
            const uint64_t rmod1 = newton64_to_mont(1ULL, p1, x2_1, s1);
            uint64_t r1 = mm64_red(d_pow_mont64(newton64_to_mont(inv1, p1, x2_1, s1), md.max_e, rmod1, p1, ni1), p1, ni1);
            const uint32_t sh_b1 = (64u - static_cast<uint32_t>(s1)) - 2u;
            const uint32_t inv32_1 = static_cast<uint32_t>(x2_1 >> 33) - 1u;
            const uint64_t neg_p1 = UINT64_C(0) - p1;

            if constexpr (SingleMode) {
                if (md.sign[0] > 0) {
                    if (r0 != 0ULL) r0 = p0 - r0;
                    if (r1 != 0ULL) r1 = p1 - r1;
                }
                uint64_t e = md.max_e;
                uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[0]));
                for (uint64_t iter = md.e_count; iter > 0ULL; --iter) {
                    const uint64_t rc0 = (r0 >= p0) ? (r0 - p0) : r0;
                    const uint64_t rc1 = (r1 >= p1) ? (r1 - p1) : r1;
                    if ((rc0 == a_cur) | (rc1 == a_cur)) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if (rc0 == a_cur && (__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p0, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) { atomicAdd(md.removed_counts, 1ULL); if (md.factors[0]) md.factors[0][idx] = p0; }
                        }
                        if (rc1 == a_cur && (__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p1, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) { atomicAdd(md.removed_counts, 1ULL); if (md.factors[0]) md.factors[0][idx] = p1; }
                        }
                    }
                    if (iter > 1ULL) {
                        r0 = barrett5_lazy(r0, md.step_c32, sh_b0, inv32_0, neg_p0);
                        r1 = barrett5_lazy(r1, md.step_c32, sh_b1, inv32_1, neg_p1);
                        e -= e_step;
                        a_cur -= e_step;
                    }
                }
            } else {
                uint64_t e = md.max_e;
                for (uint64_t iter = md.e_count; iter > 0ULL; --iter) {
                    const uint64_t rc0 = (r0 >= p0) ? (r0 - p0) : r0;
                    const uint64_t rc1 = (r1 >= p1) ? (r1 - p1) : r1;
                    const uint64_t em1 = e - 1ULL;
                    const bool h0 = ((rc0 - em1) <= 2ULL) | (((p0 + 1ULL - e) - rc0) <= 2ULL);
                    const bool h1 = ((rc1 - em1) <= 2ULL) | (((p1 + 1ULL - e) - rc1) <= 2ULL);
                    if (h0 | h1) {
                        if (h0) d_record_fused_hit(md, p0, e, rc0, true);
                        if (h1) d_record_fused_hit(md, p1, e, rc1, true);
                    }
                    if (iter > 1ULL) {
                        r0 = barrett5_lazy(r0, md.step_c32, sh_b0, inv32_0, neg_p0);
                        r1 = barrett5_lazy(r1, md.step_c32, sh_b1, inv32_1, neg_p1);
                        e -= e_step;
                    }
                }
            }
        }
    } else
#endif
    {
        for (uint64_t pi = tid; pi < prime_count; pi += tstride) {
            run_single_prime(__ldg(primes + pi));
        }
    }
}

constexpr uint32_t SPARSE_HOT_SLOTS = static_cast<uint32_t>(GNCWSV_OPT_HOT_SLOTS);
constexpr uint32_t SPARSE_MAX_GAP_L2 = 64u;

// SparseKind: 0 = Shoup64 + Barrett5 on g=1 (high g==1 density, e.g. fused Near 3456)
//             1 = Shoup64 unified (g=1..HOT_SLOTS in SMEM -> single branch! best for deep sparse)
//             2 = MM64 (LOO ablation baseline without Shoup)
template<bool SingleMode, int SparseKind, bool FastP, bool HasBridges>
__global__ __launch_bounds__(128, GNCW_SPARSE_MIN_BLKS) void gncwsieve_sparse_fast_kernel(
    const uint64_t* __restrict__ primes, uint64_t prime_count,
    const uint8_t* __restrict__ step_codes, uint32_t step_count,
    uint32_t max_gap, uint64_t first_e,
    FusedModeDesc md,
    ulonglong2* __restrict__ cold_table) {

    extern __shared__ ulonglong2 smem_hot[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint64_t first_pi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t pi_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t warp_id = first_pi >> 5;
    constexpr bool UseBarrett1 = (SparseKind == 0);
    constexpr bool UseShoup = (SparseKind != 2);
    constexpr uint32_t HOT_MAX = UseBarrett1 ? (SPARSE_HOT_SLOTS + 1u) : SPARSE_HOT_SLOTS;
    const uint32_t cold_rows = (max_gap > HOT_MAX) ? (max_gap - HOT_MAX) : 0u;
    ulonglong2* const warp_cold = cold_table ? (cold_table + (warp_id * cold_rows) * 32ULL) : nullptr;

    for (uint64_t pi = first_pi; pi < prime_count; pi += pi_stride) {
        const uint64_t p = __ldg(primes + pi);
        if (p <= 2ULL || !(p & 1ULL)) continue;
        if constexpr (!FastP) {
            if (p <= static_cast<uint64_t>(md.base) && (static_cast<uint64_t>(md.base) % p) == 0ULL) continue;
        }
        const uint64_t inv_b = d_inv_base_62<FastP>(md.base, p, md.bdiv, md.inv_lut2);
        if (inv_b == 0ULL) continue;

        const uint64_t ni64 = d_mont64_ninv(p);
        int sh_x2;
        const uint64_t x2 = newton64_x2(p, sh_x2);
        const uint64_t rmod = newton64_to_mont(1ULL, p, x2, sh_x2);
        const uint64_t inv_bm = newton64_to_mont(inv_b, p, x2, sh_x2);
        const uint64_t b_mod = FastP ? static_cast<uint64_t>(md.base)
            : ((static_cast<uint64_t>(md.base) < p) ? static_cast<uint64_t>(md.base) : (static_cast<uint64_t>(md.base) % p));
        const uint64_t neg_p = UINT64_C(0) - p;

        uint32_t sh_b = 0u, inv32 = 0u;
        uint64_t step_ord;
        if constexpr (UseBarrett1) {
            const uint32_t k_b = 64u - static_cast<uint32_t>(sh_x2);
            sh_b = k_b - 2u;
            inv32 = static_cast<uint32_t>(x2 >> 33) - 1u;
            step_ord = static_cast<uint64_t>(md.step_c32);
            if constexpr (!FastP) { if (step_ord >= p) step_ord %= p; }
        } else {
            const uint64_t b_m = newton64_to_mont(b_mod, p, x2, sh_x2);
            const uint64_t step_m = (md.stride_shift != 0u) ? mm64_mul(b_m, b_m, p, ni64) : b_m;
            step_ord = mm64_red(step_m, p, ni64);
        }

        if constexpr (UseShoup) {
            const uint64_t step_sh = newton64_shoup_q(step_ord, p, x2, sh_x2);
            if constexpr (!UseBarrett1) {
                smem_hot[tid] = make_ulonglong2(step_ord, step_sh);
            }
            if (max_gap >= 2u) {
                uint64_t cur = step_ord;
                for (uint32_t g = 2u; g <= max_gap; ++g) {
                    if constexpr (UseBarrett1) {
                        cur = barrett5_exact(cur, md.step_c32, sh_b, inv32, p, neg_p);
                    } else {
                        cur = shoup64_lazy1(cur, step_ord, step_sh, neg_p);
                        if (cur >= p) cur -= p;
                    }
                    const uint64_t cur_sh = newton64_shoup_q(cur, p, x2, sh_x2);
                    const ulonglong2 entry = make_ulonglong2(cur, cur_sh);
                    if (g <= HOT_MAX) {
                        const uint32_t slot = UseBarrett1 ? (g - 2u) : (g - 1u);
                        smem_hot[slot * blockDim.x + tid] = entry;
                    } else if (warp_cold) {
                        warp_cold[static_cast<uint64_t>(g - HOT_MAX - 1u) * 32ULL + lane] = entry;
                    }
                }
            }
        } else {
            const uint64_t step_m = newton64_to_mont(step_ord, p, x2, sh_x2);
            uint64_t pow_m = step_m;
            smem_hot[tid] = make_ulonglong2(pow_m, 0ULL);
            for (uint32_t g = 2u; g <= max_gap; ++g) {
                pow_m = mm64_mul(pow_m, step_m, p, ni64);
                const ulonglong2 entry = make_ulonglong2(pow_m, 0ULL);
                if (g <= HOT_MAX) {
                    smem_hot[(g - 1u) * blockDim.x + tid] = entry;
                } else if (warp_cold) {
                    warp_cold[static_cast<uint64_t>(g - HOT_MAX - 1u) * 32ULL + lane] = entry;
                }
            }
        }

        uint64_t r = mm64_red(d_pow_mont64(inv_bm, first_e, rmod, p, ni64), p, ni64);
        if constexpr (SingleMode) {
            if (md.sign[0] > 0 && r != 0ULL) r = p - r;
        }

        auto do_step = [&](uint32_t g) {
            if constexpr (UseBarrett1) {
                if (g == 1u) {
                    r = barrett5_lazy(r, md.step_c32, sh_b, inv32, neg_p);
                } else if (g <= HOT_MAX) {
                    const ulonglong2 pw = smem_hot[(g - 2u) * blockDim.x + tid];
                    r = shoup64_lazy1(r, pw.x, pw.y, neg_p);
                } else {
                    const ulonglong2 pw = warp_cold[static_cast<uint64_t>(g - HOT_MAX - 1u) * 32ULL + lane];
                    r = shoup64_lazy1(r, pw.x, pw.y, neg_p);
                }
            } else {
                const ulonglong2 pw = (g <= HOT_MAX)
                    ? smem_hot[(g - 1u) * blockDim.x + tid]
                    : warp_cold[static_cast<uint64_t>(g - HOT_MAX - 1u) * 32ULL + lane];
                if constexpr (UseShoup) {
                    r = shoup64_lazy1(r, pw.x, pw.y, neg_p);
                } else {
                    r = mm64_mul(r, pw.x, p, ni64);
                }
            }
        };

        uint64_t e = first_e;
        if constexpr (FastP) {
            if constexpr (SingleMode) {
                uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[0]));
                auto test1 = [&]() {
                    const uint64_t rc = (r >= p) ? (r - p) : r;
                    if (rc == a_cur) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                };
                test1();
                for (uint32_t pos = 0u; pos < step_count; ++pos) {
                    const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                    const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                    do_step(g);
                    const uint64_t de = static_cast<uint64_t>(g) << md.stride_shift;
                    e -= de;
                    a_cur -= de;
                    if constexpr (HasBridges) {
                        if ((code & 0x80u) == 0u) test1();
                    } else {
                        test1();
                    }
                }
            } else {
                auto testm = [&]() {
                    const uint64_t rc = (r >= p) ? (r - p) : r;
                    const uint64_t u = rc - (e - 1ULL);
                    const uint64_t w = (p + 1ULL - e) - rc;
                    if ((u <= 2ULL) | (w <= 2ULL)) d_record_fused_hit(md, p, e, rc, true);
                };
                testm();
                for (uint32_t pos = 0u; pos < step_count; ++pos) {
                    const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                    const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                    do_step(g);
                    e -= static_cast<uint64_t>(g) << md.stride_shift;
                    if constexpr (HasBridges) {
                        if ((code & 0x80u) == 0u) testm();
                    } else {
                        testm();
                    }
                }
            }
        } else {
            auto check_slow = [&](uint64_t e_cur, uint64_t r_cur) {
                const uint64_t rc = (r_cur >= p) ? (r_cur - p) : r_cur;
                if constexpr (SingleMode) {
                    const uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e_cur) - static_cast<int64_t>(md.exp_off[0]));
                    const uint64_t a_mod = (a_cur < p) ? a_cur : (a_cur % p);
                    if (rc == a_mod) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e_cur, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                } else {
                    const uint64_t e_mod = (e_cur < p) ? e_cur : (e_cur % p);
                    const uint64_t am = (e_mod != 0ULL) ? (e_mod - 1ULL) : (p - 1ULL);
                    const uint64_t ap = (e_mod + 1ULL == p) ? 0ULL : (e_mod + 1ULL);
                    const uint64_t prc = (rc == 0ULL) ? 0ULL : (p - rc);
                    if (rc == am || rc == e_mod || rc == ap || prc == am || prc == e_mod || prc == ap) {
                        d_record_fused_hit(md, p, e_cur, rc, false);
                    }
                }
            };
            check_slow(e, r);
            for (uint32_t pos = 0u; pos < step_count; ++pos) {
                const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                do_step(g);
                e -= static_cast<uint64_t>(g) << md.stride_shift;
                if constexpr (HasBridges) {
                    if ((code & 0x80u) == 0u) check_slow(e, r);
                } else {
                    check_slow(e, r);
                }
            }
        }
    }
}

// High-occupancy 8-byte Montgomery sparse kernel (256 threads/block, 10 SMEM hot gaps = 20 KiB/block -> 5 blks/SM = 40 warps/SM on sm_89!)
// Beats 16-byte Shoup on deep-sparse single-mode worksets (avg_gap > 6, max_gap up to 127 without bridge overhead).
constexpr uint32_t HOT8_GAPS = 10u;

template<bool SingleMode, bool Fast44, bool FastP, bool HasBridges>
__global__ __launch_bounds__(256, 4) void gncwsieve_sparse_hot8_kernel(
    const uint64_t* __restrict__ primes, uint64_t prime_count,
    const uint8_t* __restrict__ step_codes, uint32_t step_count,
    uint32_t max_gap, uint64_t first_e,
    FusedModeDesc md,
    uint64_t* __restrict__ cold_table) {

    extern __shared__ uint64_t hot8[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint64_t first_pi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t pi_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t warp_id = first_pi >> 5;
    const uint32_t cold_rows = (max_gap > HOT8_GAPS) ? (max_gap - HOT8_GAPS) : 0u;
    uint64_t* const warp_cold = cold_table ? (cold_table + (warp_id * cold_rows) * 32ULL) : nullptr;

    for (uint64_t pi = first_pi; pi < prime_count; pi += pi_stride) {
        const uint64_t p = __ldg(primes + pi);
        if (p <= 2ULL || !(p & 1ULL)) continue;
        if constexpr (!FastP) {
            if (p <= static_cast<uint64_t>(md.base) && (static_cast<uint64_t>(md.base) % p) == 0ULL) continue;
        }
        const uint64_t inv_b = d_inv_base_62<FastP>(md.base, p, md.bdiv, md.inv_lut2);
        if (inv_b == 0ULL) continue;

        const uint64_t ni64 = d_mont64_ninv(p);
        const uint32_t ni32 = static_cast<uint32_t>(ni64);
        int sh_x2;
        const uint64_t x2 = newton64_x2(p, sh_x2);
        const uint64_t rmod = newton64_to_mont(1ULL, p, x2, sh_x2);
        const uint64_t inv_bm = newton64_to_mont(inv_b, p, x2, sh_x2);
        const uint64_t b_mod = FastP ? static_cast<uint64_t>(md.base)
            : ((static_cast<uint64_t>(md.base) < p) ? static_cast<uint64_t>(md.base) : (static_cast<uint64_t>(md.base) % p));
        const uint64_t b_m = newton64_to_mont(b_mod, p, x2, sh_x2);
        uint64_t step_m;
        if constexpr (Fast44) step_m = (md.stride_shift != 0u) ? mm44_mul(b_m, b_m, p, ni32) : b_m;
        else                  step_m = (md.stride_shift != 0u) ? mm64_mul(b_m, b_m, p, ni64) : b_m;

        uint64_t pow_m = step_m;
        hot8[tid] = pow_m;
        for (uint32_t g = 2u; g <= max_gap; ++g) {
            if constexpr (Fast44) pow_m = mm44_mul(pow_m, step_m, p, ni32);
            else                  pow_m = mm64_mul(pow_m, step_m, p, ni64);
            if (g <= HOT8_GAPS) {
                hot8[(g - 1u) * blockDim.x + tid] = pow_m;
            } else if (warp_cold) {
                warp_cold[static_cast<uint64_t>(g - HOT8_GAPS - 1u) * 32ULL + lane] = pow_m;
            }
        }

        uint64_t r;
        if constexpr (Fast44) r = mm44_mul(d_pow_mont44(inv_bm, first_e, rmod, p, ni32), 1ULL, p, ni32);
        else                  r = mm64_red(d_pow_mont64(inv_bm, first_e, rmod, p, ni64), p, ni64);
        if constexpr (SingleMode) {
            if (md.sign[0] > 0 && r != 0ULL) r = p - r;
        }

        uint64_t e = first_e;
        if constexpr (FastP) {
            if constexpr (SingleMode) {
                uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e) - static_cast<int64_t>(md.exp_off[0]));
                auto test1 = [&]() {
                    if (r == a_cur) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                };
                test1();
                for (uint32_t pos = 0u; pos < step_count; ++pos) {
                    const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                    const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                    const uint64_t mult = (g <= HOT8_GAPS)
                        ? hot8[(g - 1u) * blockDim.x + tid]
                        : warp_cold[static_cast<uint64_t>(g - HOT8_GAPS - 1u) * 32ULL + lane];
                    if constexpr (Fast44) r = mm44_mul(r, mult, p, ni32);
                    else                  r = mm64_mul(r, mult, p, ni64);
                    const uint64_t de = static_cast<uint64_t>(g) << md.stride_shift;
                    e -= de;
                    a_cur -= de;
                    if constexpr (HasBridges) { if ((code & 0x80u) == 0u) test1(); }
                    else { test1(); }
                }
            } else {
                auto testm = [&]() {
                    const uint64_t u = r - (e - 1ULL);
                    const uint64_t w = (p + 1ULL - e) - r;
                    if ((u <= 2ULL) | (w <= 2ULL)) d_record_fused_hit(md, p, e, r, true);
                };
                testm();
                for (uint32_t pos = 0u; pos < step_count; ++pos) {
                    const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                    const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                    const uint64_t mult = (g <= HOT8_GAPS)
                        ? hot8[(g - 1u) * blockDim.x + tid]
                        : warp_cold[static_cast<uint64_t>(g - HOT8_GAPS - 1u) * 32ULL + lane];
                    if constexpr (Fast44) r = mm44_mul(r, mult, p, ni32);
                    else                  r = mm64_mul(r, mult, p, ni64);
                    e -= static_cast<uint64_t>(g) << md.stride_shift;
                    if constexpr (HasBridges) { if ((code & 0x80u) == 0u) testm(); }
                    else { testm(); }
                }
            }
        } else {
            auto check_slow = [&](uint64_t e_cur, uint64_t rc) {
                if constexpr (SingleMode) {
                    const uint64_t a_cur = static_cast<uint64_t>(static_cast<int64_t>(e_cur) - static_cast<int64_t>(md.exp_off[0]));
                    const uint64_t a_mod = (a_cur < p) ? a_cur : (a_cur % p);
                    if (rc == a_mod) {
                        const uint64_t idx = (a_cur - md.min_a[0]) >> md.stride_shift;
                        const uint64_t wi = idx >> 5;
                        const uint32_t bit = UINT32_C(1) << (idx & 31u);
                        if ((__ldg(md.term_bits[0] + wi) & bit) != 0u &&
                            !d_term_equals_prime_gncw(p, a_cur, md.base, e_cur, md.sign[0])) {
                            const uint32_t old = atomicAnd(md.term_bits[0] + wi, ~bit);
                            if (old & bit) {
                                atomicAdd(md.removed_counts, 1ULL);
                                if (md.factors[0]) md.factors[0][idx] = p;
                            }
                        }
                    }
                } else {
                    const uint64_t e_mod = (e_cur < p) ? e_cur : (e_cur % p);
                    const uint64_t am = (e_mod != 0ULL) ? (e_mod - 1ULL) : (p - 1ULL);
                    const uint64_t ap = (e_mod + 1ULL == p) ? 0ULL : (e_mod + 1ULL);
                    const uint64_t prc = (rc == 0ULL) ? 0ULL : (p - rc);
                    if (rc == am || rc == e_mod || rc == ap || prc == am || prc == e_mod || prc == ap) {
                        d_record_fused_hit(md, p, e_cur, rc, false);
                    }
                }
            };
            check_slow(e, r);
            for (uint32_t pos = 0u; pos < step_count; ++pos) {
                const uint32_t code = static_cast<uint32_t>(__ldg(step_codes + pos));
                const uint32_t g = HasBridges ? (code & 0x7Fu) : code;
                const uint64_t mult = (g <= HOT8_GAPS)
                    ? hot8[(g - 1u) * blockDim.x + tid]
                    : warp_cold[static_cast<uint64_t>(g - HOT8_GAPS - 1u) * 32ULL + lane];
                if constexpr (Fast44) r = mm44_mul(r, mult, p, ni32);
                else                  r = mm64_mul(r, mult, p, ni64);
                e -= static_cast<uint64_t>(g) << md.stride_shift;
                if constexpr (HasBridges) { if ((code & 0x80u) == 0u) check_slow(e, r); }
                else { check_slow(e, r); }
            }
        }
    }
}

// ------------------------- CPU small-prime sieve -------------------------

static uint64_t sieve_prime_host(Problem& pr, uint64_t p) {
    if (p < 2 || pr.opt.base % p == 0) return 0;

    const uint64_t inv_base = inverse_mod_host(pr.opt.base, p);
    if (inv_base == 0) return 0;
    uint64_t x = pow_mod_host(inv_base, exponent_for_a(pr, pr.opt.max_a), p);
    if (mode_sign(pr.opt.mode) > 0 && x != 0) x = p - x;
    const uint64_t step = pow_mod_host(pr.opt.base, pr.stride, p);

    uint64_t removed = 0;
    for (uint64_t idx = pr.candidate_count; idx-- > 0;) {
        const uint64_t a = index_to_a(pr, idx);
        if (bit_test(pr.term_bits, idx) && x == a % p && !term_equals_prime_host(pr, p, a)) {
            if (bit_clear(pr.term_bits, idx)) {
                ++removed;
                if (!pr.factor.empty()) pr.factor[static_cast<size_t>(idx)] = p;
            }
        }
        if (idx != 0) x = mul_mod_host(x, step, p);
    }
    return removed;
}

// ------------------------- GPU storage and Unified Fused Engine -------------------------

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

struct FusedCompletion {
    uint64_t prime_count = 0;
    uint64_t last_prime = 0;
    uint64_t removed_total = 0;
    uint64_t removed_per_mode[6]{};
    double h2d_ms = 0.0;
    double reset_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_device_ms = 0.0;
};

static uint64_t fast44_dispatches = 0, generic_dispatches = 0;
static void print_mont_dispatches() {
    std::cout << "Arithmetic dispatch: barrett5_chunks=" << fast44_dispatches
              << ", shoup64_chunks=" << generic_dispatches << "\n";
}

class FusedGpuSieve {
public:
    explicit FusedGpuSieve(const std::vector<Problem*>& jobs) : jobs_(jobs) {
        if (jobs_.empty() || jobs_.size() > 6) fail("FusedGpuSieve expects 1..6 modes");
        const Options& opt = jobs_[0]->opt;
        CUDA_CHECK(cudaSetDevice(opt.device));
        CUDA_CHECK(cudaGetDeviceProperties(&prop_, opt.device));

        md_ = FusedModeDesc{};
        md_.num_modes = static_cast<uint32_t>(jobs_.size());
        md_.base = opt.base;
        md_.stride_shift = (jobs_[0]->stride == 2) ? 1u : 0u;
        const uint64_t step_c64 = (md_.stride_shift != 0u)
            ? (static_cast<uint64_t>(md_.base) * md_.base) : static_cast<uint64_t>(md_.base);
        md_.step_c32 = (step_c64 <= (UINT64_C(1) << 27)) ? static_cast<uint32_t>(step_c64) : 0u;
        barrett_p_limit_ = (md_.step_c32 != 0u) ? ((UINT64_C(1) << 63) / static_cast<uint64_t>(md_.step_c32)) : 0ULL;
        md_.bdiv = make_base_div_magic(md_.base);

#if GNCWSV_OPT_LUT2
        if (md_.base > 2u && md_.base <= 1048576u) {
            std::vector<uint2> h_lut(md_.base, make_uint2(0u, 0u));
            for (uint32_t r = 1u; r < md_.base; ++r) {
                const uint32_t inv_r = host_inv_u32(r, md_.base);
                if (inv_r != 0u) {
                    const uint32_t s = md_.base - inv_r;
                    const uint32_t tail = static_cast<uint32_t>((UINT64_C(1) + static_cast<uint64_t>(s) * r) / md_.base);
                    h_lut[r] = make_uint2(s, tail);
                }
            }
            d_inv_lut2_.allocate(h_lut.size());
            CUDA_CHECK(cudaMemcpy(d_inv_lut2_.ptr, h_lut.data(), h_lut.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        }
#endif
        md_.inv_lut2 = d_inv_lut2_.ptr;

        uint64_t min_e = std::numeric_limits<uint64_t>::max();
        uint64_t max_e = 0;
        for (size_t s = 0; s < jobs_.size(); ++s) {
            Problem& pr = *jobs_[s];
            md_.exp_off[s] = static_cast<int8_t>(mode_offset(pr.opt.mode));
            md_.sign[s] = static_cast<int8_t>(mode_sign(pr.opt.mode));
            md_.min_a[s] = pr.opt.min_a;
            md_.max_a[s] = pr.opt.max_a;
            const uint64_t e_lo = exponent_for_a(pr, pr.opt.min_a);
            const uint64_t e_hi = exponent_for_a(pr, pr.opt.max_a);
            min_e = std::min(min_e, e_lo);
            max_e = std::max(max_e, e_hi);

            const size_t words = static_cast<size_t>(words_for_bits(pr.candidate_count));
            d_terms_[s].allocate(words);
            CUDA_CHECK(cudaMemcpy(d_terms_[s].ptr, pr.term_bits.data(),
                                  words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            md_.term_bits[s] = d_terms_[s].ptr;
            if (!pr.factor.empty()) {
                d_factors_[s].allocate(static_cast<size_t>(pr.candidate_count));
                CUDA_CHECK(cudaMemcpy(d_factors_[s].ptr, pr.factor.data(),
                                      pr.factor.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                md_.factors[s] = d_factors_[s].ptr;
            }
        }
        md_.min_e = min_e;
        md_.max_e = max_e;
        md_.e_count = (max_e >= min_e) ? (((max_e - min_e) >> md_.stride_shift) + 1ULL) : 0ULL;

        std::vector<uint64_t> union_e;
        if (md_.e_count > 0) {
            std::vector<uint8_t> live_flag(static_cast<size_t>(md_.e_count), 0u);
            for (size_t s = 0; s < jobs_.size(); ++s) {
                Problem& pr = *jobs_[s];
                for (uint64_t idx = 0; idx < pr.candidate_count; ++idx) {
                    if (!bit_test(pr.term_bits, idx)) continue;
                    const uint64_t e = exponent_for_a(pr, index_to_a(pr, idx));
                    const size_t eidx = static_cast<size_t>((e - min_e) >> md_.stride_shift);
                    live_flag[eidx] = 1u;
                }
            }
            for (size_t eidx = live_flag.size(); eidx-- > 0;) {
                if (live_flag[eidx]) union_e.push_back(min_e + (static_cast<uint64_t>(eidx) << md_.stride_shift));
            }
        }
        initial_union_live_ = union_e.size();
        initial_sum_live_ = 0;
        for (Problem* pr : jobs_) initial_sum_live_ += active_terms(*pr);

        sparse_mode_ = (initial_union_live_ != 0 && md_.e_count >= 16 &&
                        initial_union_live_ * 100ULL <= md_.e_count * 45ULL);

        kernel_threads_ = 128;
        if (sparse_mode_) {
            first_e_ = union_e.front();
            const uint32_t nstreams_est = std::max<uint32_t>(1u, opt.cuda_streams);
            uint64_t g1_cnt = 0;
            uint64_t raw_max_gap = 0;
            for (size_t i = 1; i < union_e.size(); ++i) {
                const uint64_t dg = (union_e[i - 1] - union_e[i]) >> md_.stride_shift;
                if (dg == 1ULL) ++g1_cnt;
                if (dg > raw_max_gap) raw_max_gap = dg;
            }
            sparse_use_b5_ = (GNCWSV_OPT_BARRETT5 != 0) && (union_e.size() > 1) && (g1_cnt * 10ULL >= (union_e.size() - 1));
            // Use 256-thread 8-byte Hot8 Montgomery (40 warps/SM, 0-bridge up to gap 127) on deep-sparse worksets (g1 < 10% & max_gap > 40);
            // use 128-thread Shoup64+Barrett5 on higher-density fused sparse worksets (e.g. Near 3456).
            sparse_use_hot8_ = (!sparse_use_b5_) && (raw_max_gap > 40ULL);
            if (sparse_use_hot8_) kernel_threads_ = 256;
            const uint32_t hot_max = sparse_use_hot8_ ? HOT8_GAPS : (sparse_use_b5_ ? (SPARSE_HOT_SLOTS + 1u) : SPARSE_HOT_SLOTS);
            const uint32_t max_allowed_gap = sparse_use_hot8_ ? 127u : (GNCWSV_OPT_BRIDGE_ONLY ? hot_max : SPARSE_MAX_GAP_L2);
            std::vector<uint8_t> step_codes;
            step_codes.reserve(union_e.size());
            uint32_t obs_max_gap = 0;
            sparse_has_bridges_ = false;
            for (size_t i = 1; i < union_e.size(); ++i) {
                uint64_t rem_g = (union_e[i - 1] - union_e[i]) >> md_.stride_shift;
                while (rem_g > max_allowed_gap) {
                    step_codes.push_back(static_cast<uint8_t>(0x80u | max_allowed_gap));
                    obs_max_gap = std::max(obs_max_gap, max_allowed_gap);
                    rem_g -= max_allowed_gap;
                    sparse_has_bridges_ = true;
                }
                const uint32_t g = static_cast<uint32_t>(rem_g);
                obs_max_gap = std::max(obs_max_gap, g);
                step_codes.push_back(static_cast<uint8_t>(g));
            }
            sparse_step_count_ = static_cast<uint32_t>(step_codes.size());
            sparse_max_gap_ = obs_max_gap;
            if (!step_codes.empty()) {
                d_step_codes_.allocate(step_codes.size());
                CUDA_CHECK(cudaMemcpy(d_step_codes_.ptr, step_codes.data(),
                                      step_codes.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
            }
            hot_smem_bytes_ = sparse_use_hot8_
                ? (static_cast<size_t>(HOT8_GAPS) * kernel_threads_ * sizeof(uint64_t))
                : (static_cast<size_t>(SPARSE_HOT_SLOTS) * kernel_threads_ * sizeof(ulonglong2));
            auto cfg_sm = [&](auto fn) {
                CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared));
            };
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  0, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  0, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  1, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  1, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  2, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  2, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 0, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 0, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 1, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 1, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 2, true,  false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 2, true,  true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  0, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  0, false, true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  1, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  1, false, true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  2, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<true,  2, false, true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 0, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 0, false, true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 1, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 1, false, true>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 2, false, false>);
            cfg_sm(gncwsieve_sparse_fast_kernel<false, 2, false, true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  true,  true,  false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  true,  true,  true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  false, true,  false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  false, true,  true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, true,  true,  false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, true,  true,  true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, false, true,  false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, false, true,  true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  true,  false, false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  true,  false, true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  false, false, false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<true,  false, false, true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, true,  false, false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, true,  false, true>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, false, false, false>);
            cfg_sm(gncwsieve_sparse_hot8_kernel<false, false, false, true>);

            int bpsm = 0;
            if (sparse_use_hot8_) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &bpsm, gncwsieve_sparse_hot8_kernel<true, true, true, false>, kernel_threads_, hot_smem_bytes_));
                if (bpsm <= 0) bpsm = 4;
                grid_blocks_ = (opt.blocks != 0) ? opt.blocks : (prop_.multiProcessorCount * bpsm);
            } else {
                if (md_.num_modes == 1u) {
                    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &bpsm, gncwsieve_sparse_fast_kernel<true, 1, true, true>, kernel_threads_, hot_smem_bytes_));
                } else {
                    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &bpsm, gncwsieve_sparse_fast_kernel<false, 0, true, false>, kernel_threads_, hot_smem_bytes_));
                }
                if (bpsm <= 0) bpsm = 4;
                const uint32_t cold_rows_est = (sparse_max_gap_ > SPARSE_HOT_SLOTS) ? (sparse_max_gap_ - SPARSE_HOT_SLOTS) : 0u;
                int max_l2_blocks = prop_.multiProcessorCount * bpsm;
                if (cold_rows_est > 0u && prop_.l2CacheSize > 0) {
                    const size_t l2_budget = (static_cast<size_t>(prop_.l2CacheSize) * 75u) / (100u * nstreams_est);
                    const size_t bytes_per_blk = static_cast<size_t>(kernel_threads_) * cold_rows_est * sizeof(ulonglong2);
                    if (bytes_per_blk > 0) {
                        const int fit_blks = static_cast<int>(l2_budget / bytes_per_blk);
                        if (fit_blks >= prop_.multiProcessorCount * 4) {
                            max_l2_blocks = std::min(max_l2_blocks, (fit_blks / prop_.multiProcessorCount) * prop_.multiProcessorCount);
                        }
                    }
                }
                grid_blocks_ = (opt.blocks != 0) ? opt.blocks : max_l2_blocks;
            }
        } else {
            int bpsm = 0;
            if (md_.num_modes == 1u) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &bpsm, gncwsieve_dense_fused_kernel<true, true, true>, kernel_threads_, 0));
            } else {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &bpsm, gncwsieve_dense_fused_kernel<false, true, true>, kernel_threads_, 0));
            }
            if (bpsm <= 0) bpsm = 5;
            grid_blocks_ = (opt.blocks != 0) ? opt.blocks : (prop_.multiProcessorCount * bpsm);
        }

        const uint32_t nstreams = std::max<uint32_t>(1u, opt.cuda_streams);
        slots_.reserve(nstreams);
        for (uint32_t i = 0; i < nstreams; ++i) {
            auto slot = std::make_unique<Slot>();
            CUDA_CHECK(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreate(&slot->start));
            CUDA_CHECK(cudaEventCreate(&slot->h2d_done));
            CUDA_CHECK(cudaEventCreate(&slot->kernel_done));
            CUDA_CHECK(cudaEventCreate(&slot->done));
            slot->d_removed.allocate(6);
            slot->h_removed.allocate(6);
            CUDA_CHECK(cudaMemset(slot->d_removed.ptr, 0, 6 * sizeof(unsigned long long)));
            for (int k = 0; k < 6; ++k) {
                slot->h_removed.ptr[k] = 0;
                slot->prev_removed[k] = 0;
            }
            if (sparse_mode_) {
                if (sparse_use_hot8_ && sparse_max_gap_ > HOT8_GAPS) {
                    const size_t cold_rows = static_cast<size_t>(sparse_max_gap_ - HOT8_GAPS);
                    const size_t active_threads = static_cast<size_t>(grid_blocks_) * static_cast<size_t>(kernel_threads_);
                    slot->d_cold_table8.allocate(active_threads * cold_rows);
                } else if (!sparse_use_hot8_ && sparse_max_gap_ > SPARSE_HOT_SLOTS) {
                    const size_t cold_rows = static_cast<size_t>(sparse_max_gap_ - SPARSE_HOT_SLOTS);
                    const size_t active_threads = static_cast<size_t>(grid_blocks_) * static_cast<size_t>(kernel_threads_);
                    slot->d_cold_table.allocate(active_threads * cold_rows);
                }
            }
            slots_.push_back(std::move(slot));
        }

        if (!opt.quiet) {
            const double density = md_.e_count ? (100.0 * static_cast<double>(initial_union_live_) / static_cast<double>(md_.e_count)) : 0.0;
            std::cout << "CUDA device " << opt.device << ": " << prop_.name
                      << ", SMs=" << prop_.multiProcessorCount
                      << ", fused modes=" << md_.num_modes
                      << ", launch=" << grid_blocks_ << "x" << kernel_threads_
                      << ", kernel=" << (sparse_mode_ ? (sparse_use_hot8_ ? "sparse-hot8-256t" : "sparse-shoup64-l2") : "dense-barrett5-ilp2")
                      << ", union_e=" << initial_union_live_ << "/" << md_.e_count
                      << " (" << std::fixed << std::setprecision(2) << density << "%)";
            if (sparse_mode_) std::cout << ", steps=" << sparse_step_count_ << ", max_gap=" << sparse_max_gap_;
            std::cout << ".\n";
        }
    }

    ~FusedGpuSieve() {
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
    bool sparse_mode() const { return sparse_mode_; }
    double staging_seconds() const { return staging_seconds_; }
    uint64_t direct_pinned_batches() const { return direct_pinned_batches_; }
    uint64_t fallback_staged_batches() const { return fallback_staged_batches_; }

    bool should_rebuild(uint64_t cur_sum_live) const {
        if (cur_sum_live == 0) return false;
        if (!sparse_mode_) {
            return md_.e_count >= 16 && cur_sum_live * 100ULL <= md_.e_count * 45ULL * md_.num_modes;
        }
        return initial_sum_live_ >= 8 && cur_sum_live * 5ULL <= initial_sum_live_ * 4ULL;
    }
    bool should_rebuild_compact(uint64_t cur_sum_live) const { return should_rebuild(cur_sum_live); }

    void submit(const PrimeBatch& batch, size_t offset, size_t prime_count) {
        if (prime_count == 0) return;
        submit(batch.data + offset, prime_count, batch.owner, batch.pinned);
    }

    void submit(const uint64_t* primes, size_t prime_count,
                std::shared_ptr<void> owner, bool source_is_pinned) {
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
        ensure_device_capacity(s, prime_count);

        const uint64_t* h_source = primes;
        if (source_is_pinned) {
            ++direct_pinned_batches_;
        } else {
            ensure_staging_capacity(s, prime_count);
            auto t0 = std::chrono::steady_clock::now();
            std::memcpy(s.h_primes.ptr, primes, prime_count * sizeof(uint64_t));
            staging_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            h_source = s.h_primes.ptr;
            ++fallback_staged_batches_;
        }

        CUDA_CHECK(cudaEventRecord(s.start, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.d_primes.ptr, h_source,
                                   prime_count * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaEventRecord(s.h2d_done, s.stream));

        FusedModeDesc md = md_;
        md.removed_counts = s.d_removed.ptr;

        const uint64_t p_first = primes[0];
        const uint64_t p_last = primes[prime_count - 1];
        const bool single_m = (md.num_modes == 1u);
        const bool use_b5 = (GNCWSV_OPT_BARRETT5 != 0) && (!jobs_[0]->opt.force_generic_mont) &&
                            (md.step_c32 != 0u) && (p_last < barrett_p_limit_);
        const bool fast_p = (p_first > md.max_e + 1ULL) && (p_first > static_cast<uint64_t>(md.base));
        if (use_b5) ++fast44_dispatches; else ++generic_dispatches;

        const int launch_blocks = static_cast<int>(std::max<uint64_t>(1ULL, std::min<uint64_t>(
            static_cast<uint64_t>(grid_blocks_),
            (prime_count + static_cast<size_t>(kernel_threads_) - 1u) / static_cast<size_t>(kernel_threads_))));

        if (sparse_mode_) {
            if (sparse_use_hot8_) {
                const bool use_f44 = (!jobs_[0]->opt.force_generic_mont) && (p_last < (UINT64_C(1) << 44));
                auto disp_h8 = [&](auto sm_tag, auto f44_tag, auto fp_tag, auto hb_tag) {
                    constexpr bool SM = decltype(sm_tag)::value;
                    constexpr bool F44 = decltype(f44_tag)::value;
                    constexpr bool FP = decltype(fp_tag)::value;
                    constexpr bool HB = decltype(hb_tag)::value;
                    gncwsieve_sparse_hot8_kernel<SM, F44, FP, HB><<<launch_blocks, kernel_threads_, hot_smem_bytes_, s.stream>>>(
                        s.d_primes.ptr, prime_count, d_step_codes_.ptr, sparse_step_count_,
                        sparse_max_gap_, first_e_, md, s.d_cold_table8.ptr);
                };
                auto disp_h8_hb = [&](auto sm_tag, auto f44_tag, auto fp_tag) {
                    if (sparse_has_bridges_) disp_h8(sm_tag, f44_tag, fp_tag, std::true_type{});
                    else                     disp_h8(sm_tag, f44_tag, fp_tag, std::false_type{});
                };
                auto disp_h8_fp = [&](auto sm_tag, auto f44_tag) {
                    if (fast_p) disp_h8_hb(sm_tag, f44_tag, std::true_type{});
                    else        disp_h8_hb(sm_tag, f44_tag, std::false_type{});
                };
                auto disp_h8_f44 = [&](auto sm_tag) {
                    if (use_f44) disp_h8_fp(sm_tag, std::true_type{});
                    else         disp_h8_fp(sm_tag, std::false_type{});
                };
                if (single_m) disp_h8_f44(std::true_type{});
                else          disp_h8_f44(std::false_type{});
            } else {
                const int skind = (GNCWSV_OPT_SHOUP == 0) ? 2 : ((sparse_use_b5_ && use_b5) ? 0 : 1);
                auto disp_sp = [&](auto sm_tag, auto fp_tag, auto hb_tag) {
                    constexpr bool SM = decltype(sm_tag)::value;
                    constexpr bool FP = decltype(fp_tag)::value;
                    constexpr bool HB = decltype(hb_tag)::value;
                    if (skind == 0) {
                        gncwsieve_sparse_fast_kernel<SM, 0, FP, HB><<<launch_blocks, kernel_threads_, hot_smem_bytes_, s.stream>>>(
                            s.d_primes.ptr, prime_count, d_step_codes_.ptr, sparse_step_count_,
                            sparse_max_gap_, first_e_, md, s.d_cold_table.ptr);
                    } else if (skind == 1) {
                        gncwsieve_sparse_fast_kernel<SM, 1, FP, HB><<<launch_blocks, kernel_threads_, hot_smem_bytes_, s.stream>>>(
                            s.d_primes.ptr, prime_count, d_step_codes_.ptr, sparse_step_count_,
                            sparse_max_gap_, first_e_, md, s.d_cold_table.ptr);
                    } else {
                        gncwsieve_sparse_fast_kernel<SM, 2, FP, HB><<<launch_blocks, kernel_threads_, hot_smem_bytes_, s.stream>>>(
                            s.d_primes.ptr, prime_count, d_step_codes_.ptr, sparse_step_count_,
                            sparse_max_gap_, first_e_, md, s.d_cold_table.ptr);
                    }
                };
                auto disp_hb = [&](auto sm_tag, auto fp_tag) {
                    if (sparse_has_bridges_) disp_sp(sm_tag, fp_tag, std::true_type{});
                    else                     disp_sp(sm_tag, fp_tag, std::false_type{});
                };
                if (single_m) {
                    if (fast_p) disp_hb(std::true_type{}, std::true_type{});
                    else        disp_hb(std::true_type{}, std::false_type{});
                } else {
                    if (fast_p) disp_hb(std::false_type{}, std::true_type{});
                    else        disp_hb(std::false_type{}, std::false_type{});
                }
            }
        } else {
            auto disp_dn = [&](auto sm_tag, auto b5_tag, auto fp_tag) {
                constexpr bool SM = decltype(sm_tag)::value;
                constexpr bool B5 = decltype(b5_tag)::value;
                constexpr bool FP = decltype(fp_tag)::value;
                gncwsieve_dense_fused_kernel<SM, B5, FP><<<launch_blocks, kernel_threads_, 0, s.stream>>>(
                    s.d_primes.ptr, prime_count, md);
            };
            auto disp_fp = [&](auto sm_tag, auto b5_tag) {
                if (fast_p) disp_dn(sm_tag, b5_tag, std::true_type{});
                else        disp_dn(sm_tag, b5_tag, std::false_type{});
            };
            auto disp_b5 = [&](auto sm_tag) {
                if (use_b5) disp_fp(sm_tag, std::true_type{});
                else        disp_fp(sm_tag, std::false_type{});
            };
            if (single_m) disp_b5(std::true_type{});
            else          disp_b5(std::false_type{});
        }

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(s.kernel_done, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_removed.ptr, s.d_removed.ptr,
                                   6 * sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));

        s.host_owner = std::move(owner);
        s.prime_count = prime_count;
        s.last_prime = p_last;
        s.in_flight = true;
        order_.push_back(slot_index);
    }

    FusedCompletion retire_oldest() {
        if (order_.empty()) fail("Internal CUDA pipeline underflow");
        const size_t slot_index = order_.front();
        order_.pop_front();
        Slot& s = *slots_[slot_index];
        CUDA_CHECK(cudaEventSynchronize(s.done));

        auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
            return static_cast<double>(ms);
        };

        FusedCompletion c;
        c.prime_count = s.prime_count;
        c.last_prime = s.last_prime;
        for (size_t k = 0; k < jobs_.size(); ++k) {
            const uint64_t now_v = static_cast<uint64_t>(s.h_removed.ptr[k]);
            if (now_v < s.prev_removed[k]) fail("Internal CUDA removed counter moved backwards");
            c.removed_per_mode[k] = now_v - s.prev_removed[k];
            s.prev_removed[k] = now_v;
            c.removed_total += c.removed_per_mode[k];
        }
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
        for (size_t s = 0; s < jobs_.size(); ++s) {
            Problem& pr = *jobs_[s];
            const size_t words = static_cast<size_t>(words_for_bits(pr.candidate_count));
            CUDA_CHECK(cudaMemcpy(pr.term_bits.data(), d_terms_[s].ptr,
                                  words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (!pr.factor.empty()) {
                CUDA_CHECK(cudaMemcpy(pr.factor.data(), d_factors_[s].ptr,
                                      pr.factor.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            }
        }
    }

private:
    struct Slot {
        DeviceBuffer<uint64_t> d_primes;
        DeviceBuffer<ulonglong2> d_cold_table;
        DeviceBuffer<uint64_t> d_cold_table8;
        DeviceBuffer<unsigned long long> d_removed;
        PinnedBuffer<uint64_t> h_primes;
        PinnedBuffer<unsigned long long> h_removed;
        uint64_t prev_removed[6]{};
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t h2d_done = nullptr;
        cudaEvent_t kernel_done = nullptr;
        cudaEvent_t done = nullptr;
        bool in_flight = false;
        uint64_t prime_count = 0;
        uint64_t last_prime = 0;
        std::shared_ptr<void> host_owner;
    };

    void ensure_device_capacity(Slot& s, size_t needed) {
        if (s.d_primes.count >= needed) return;
        s.d_primes.allocate(needed + needed / 4 + 4096);
    }

    void ensure_staging_capacity(Slot& s, size_t needed) {
        if (s.h_primes.count >= needed) return;
        s.h_primes.allocate(needed + needed / 4 + 4096);
    }

    std::vector<Problem*> jobs_;
    cudaDeviceProp prop_{};
    FusedModeDesc md_{};
    uint64_t barrett_p_limit_ = 0;
    DeviceBuffer<uint2> d_inv_lut2_;
    DeviceBuffer<uint32_t> d_terms_[6];
    DeviceBuffer<uint64_t> d_factors_[6];
    DeviceBuffer<uint8_t> d_step_codes_;
    bool sparse_mode_ = false;
    bool sparse_use_b5_ = false;
    bool sparse_use_hot8_ = false;
    bool sparse_has_bridges_ = false;
    uint64_t initial_union_live_ = 0;
    uint64_t initial_sum_live_ = 0;
    uint64_t first_e_ = 0;
    uint32_t sparse_step_count_ = 0;
    uint32_t sparse_max_gap_ = 0;
    size_t hot_smem_bytes_ = 0;
    int kernel_threads_ = 128;
    int grid_blocks_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::deque<size_t> order_;
    size_t next_slot_ = 0;
    double staging_seconds_ = 0.0;
    uint64_t direct_pinned_batches_ = 0;
    uint64_t fallback_staged_batches_ = 0;
};

using GpuSieve = FusedGpuSieve;

// ------------------------- output and verification -------------------------

static void atomic_write_single(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".tmp." + std::to_string(
#if defined(_WIN32)
        static_cast<unsigned long>(GetCurrentProcessId())
#else
        static_cast<unsigned long>(getpid())
#endif
    );
#if defined(_WIN32)
    auto to_w = [](const std::string& s) -> std::wstring {
        if (s.empty()) return {};
        int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        if (n <= 1) return {};
        std::wstring w(static_cast<size_t>(n - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
        return w;
    };
    const std::wstring wtmp = to_w(tmp), wdst = to_w(path);
    HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail("Unable to create temp output file: " + tmp);
    const char* ptr = content.data(); size_t rem = content.size();
    while (rem > 0) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 1u << 26)), wr = 0;
        if (!WriteFile(h, ptr, chunk, &wr, nullptr) || wr != chunk) { CloseHandle(h); DeleteFileW(wtmp.c_str()); fail("Write failed: " + tmp); }
        ptr += wr; rem -= wr;
    }
    if (!FlushFileBuffers(h)) { CloseHandle(h); DeleteFileW(wtmp.c_str()); fail("Flush failed: " + tmp); }
    CloseHandle(h);
    bool moved = false;
    for (int att = 0; att < 20; ++att) {
        if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { moved = true; break; }
        DWORD err = GetLastError();
        if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION) break;
        Sleep(25u * static_cast<DWORD>(att + 1));
    }
    if (!moved) { DeleteFileW(wtmp.c_str()); fail("Atomic replace failed: " + path); }
#else
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) fail("Unable to open temp output file: " + tmp);
    const char* ptr = content.data(); size_t rem = content.size();
    while (rem > 0) {
        ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) { if (errno == EINTR) continue; ::close(fd); ::unlink(tmp.c_str()); fail("Write failed: " + tmp); }
        ptr += n; rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); fail("fsync failed: " + tmp); }
    if (::close(fd) != 0) { ::unlink(tmp.c_str()); fail("close failed: " + tmp); }
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); fail("rename failed: " + path); }
#endif
}

static void write_terms(const Problem& p, uint64_t largest_prime) {
    std::string out;
    out.reserve(static_cast<size_t>(active_terms(p)) * 22u + 128u);
    out += "# GNCWSV p="; append_u64_dec(out, largest_prime);
    out += " base="; append_u64_dec(out, p.opt.base);
    out += " mode="; append_u64_dec(out, static_cast<uint64_t>(static_cast<int>(p.opt.mode)));
    out += " amin="; append_u64_dec(out, p.opt.min_a);
    out += " amax="; append_u64_dec(out, p.opt.max_a);
    out.push_back('\n');
    const uint32_t base = p.opt.base;
    const int off = mode_offset(p.opt.mode);
    const int sgn = mode_sign(p.opt.mode);
    for (uint64_t i = 0; i < p.candidate_count; ++i) {
        if (bit_test(p.term_bits, i)) {
            const uint64_t a = index_to_a(p, i);
            const uint64_t e = static_cast<uint64_t>(static_cast<int64_t>(a) + static_cast<int64_t>(off));
            append_term_line(out, a, base, e, sgn);
        }
    }
    atomic_write_single(p.opt.output_terms, out);
}

static uint64_t write_factors(const Problem& p) {
    if (p.opt.output_factors.empty()) return 0;
    std::ofstream out(p.opt.output_factors, std::ios::app);
    if (!out) fail("Unable to open output factor file: " + p.opt.output_factors);
    uint64_t count = 0;
    for (uint64_t i = 0; i < p.candidate_count; ++i) {
        const uint64_t q = p.factor[static_cast<size_t>(i)];
        if (!q) continue;
        const uint64_t a = index_to_a(p, i);
        if (p.opt.verify_factors && !factor_is_valid(p, q, a))
            fail("Factor verification failed: " + std::to_string(q) + " | " + term_text(p, a));
        out << q << " | " << term_text(p, a) << '\n';
        ++count;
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

static std::string format_eta_duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return "n/a";
    uint64_t total = static_cast<uint64_t>(std::llround(seconds));
    uint64_t days = total / 86400; total %= 86400;
    uint64_t hours = total / 3600; total %= 3600;
    uint64_t minutes = total / 60;
    uint64_t secs = total % 60;
    std::ostringstream oss;
    if (days > 0) oss << days << "d " << hours << "h";
    else if (hours > 0) oss << hours << "h " << minutes << "m";
    else if (minutes > 0) oss << minutes << "m " << secs << "s";
    else oss << secs << "s";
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
#if defined(_WIN32)
    // MSVC strftime("%Z") can return an ANSI-encoded localized zone name.
    // Use an ASCII UTC offset so redirected progress remains valid UTF-8.
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M", &local_tm) == 0)
        return {};
    std::tm wall_as_utc = local_tm;
    const auto offset = static_cast<long long>(_mkgmtime64(&wall_as_utc))
                      - static_cast<long long>(finish_time);
    const auto magnitude = offset < 0 ? -offset : offset;
    std::ostringstream zone;
    zone << buffer << " UTC" << (offset < 0 ? '-' : '+') << std::setfill('0')
         << std::setw(2) << magnitude / 3600 << ':' << std::setw(2) << (magnitude / 60) % 60;
    return zone.str();
#else
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M %Z", &local_tm) == 0)
        return {};
    return buffer;
#endif
}

static double estimate_eta_seconds(uint64_t current, uint64_t pmax, double p_range_per_second) {
    if (current >= pmax) return 0.0;
    if (!(p_range_per_second > 0.0) || !std::isfinite(p_range_per_second))
        return std::numeric_limits<double>::quiet_NaN();
    long double eta = static_cast<long double>(pmax - current)
                    / static_cast<long double>(p_range_per_second);
    if (!(eta >= 0.0L) || eta > static_cast<long double>(std::numeric_limits<double>::max()))
        return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(eta);
}

static double percent_done(uint64_t pmin, uint64_t pmax, uint64_t current) {
    if (pmax <= pmin || current <= pmin) return 0.0;
    long double result = 100.0L * static_cast<long double>(current - pmin)
                       / static_cast<long double>(pmax - pmin);
    if (result < 0.0L) result = 0.0L;
    if (result > 100.0L) result = 100.0L;
    return static_cast<double>(result);
}

static void print_progress_line(uint64_t largest_prime,
                                uint64_t pmin,
                                uint64_t pmax,
                                double prime_rate,
                                double p_range_per_second,
                                uint64_t removed,
                                uint64_t remaining) {
    std::ostringstream line;
    line << "  p=" << largest_prime << ", rate60=" << format_prime_rate(prime_rate)
         << ", removed=" << removed << ", remaining=" << remaining
         << ", " << std::fixed << std::setprecision(1)
         << percent_done(pmin, pmax, largest_prime) << "% done, ETA ";
    const double eta_seconds = estimate_eta_seconds(largest_prime, pmax, p_range_per_second);
    if (std::isfinite(eta_seconds)) {
        line << format_eta_duration(eta_seconds);
        const std::string finish_time = format_eta_finish_time(eta_seconds);
        if (!finish_time.empty()) line << " (finish " << finish_time << ")";
    } else {
        line << "n/a";
    }
    line << '.';
    std::cout << line.str() << '\n' << std::flush;
}

static uint64_t run_sieve(Problem& p) {
    const uint64_t initial_terms = active_terms(p);
    uint64_t largest_prime = p.opt.min_prime;
    uint64_t primes_tested = 0;
    uint64_t factors_found = 0;
    uint64_t gpu_primes = 0, cpu_primes = 0;
    uint64_t gpu_batches = 0;
    double generator_wait_seconds = 0.0;
    double gpu_backpressure_seconds = 0.0;
    double gpu_h2d_ms = 0.0, gpu_reset_ms = 0.0;
    double gpu_kernel_ms = 0.0, gpu_d2h_ms = 0.0, gpu_total_ms = 0.0;
    double gpu_staging_seconds_acc = 0.0;
    uint64_t gpu_direct_pinned_acc = 0, gpu_fallback_staged_acc = 0;
    const auto start = std::chrono::steady_clock::now();
    auto next_report_wall = start + std::chrono::seconds(p.opt.progress_seconds);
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

    // Progress speed is a true time-based rolling window, not a fixed number
    // of report points.  Samples are recorded whenever completed prime work is
    // retired, so --progress-seconds does not change the meaning of the rate.
    constexpr auto rate_window = std::chrono::seconds(60);
    std::deque<RateSample> rate_samples;
    rate_samples.push_back({start, 0, p.opt.min_prime});

    auto record_rate_sample = [&](std::chrono::steady_clock::time_point now) {
        if (!rate_samples.empty() &&
            rate_samples.back().primes_tested == primes_tested &&
            rate_samples.back().largest_prime == largest_prime)
            return;

        rate_samples.push_back({now, primes_tested, largest_prime});
        const auto cutoff = now - rate_window;

        // Keep the last sample at/before the 60-second cutoff plus all newer
        // samples.  That lets rolling_rates interpolate an exact cutoff even
        // though completions arrive in batches.
        while (rate_samples.size() >= 3 && rate_samples[1].wall <= cutoff)
            rate_samples.pop_front();
    };

    auto rolling_rates = [&](std::chrono::steady_clock::time_point now) {
        record_rate_sample(now);
        RollingRates result;
        if (rate_samples.empty()) return result;

        const auto cutoff = now - rate_window;
        long double base_primes = 0.0L;
        long double base_prime_value = static_cast<long double>(p.opt.min_prime);
        std::chrono::steady_clock::time_point base_wall = rate_samples.front().wall;

        if (rate_samples.front().wall > cutoff) {
            // The run is younger than 60 seconds (or there was no completed
            // sample old enough).  Use all available elapsed time.
            base_primes = static_cast<long double>(rate_samples.front().primes_tested);
            base_prime_value = static_cast<long double>(rate_samples.front().largest_prime);
        } else {
            // Normally the deque contains one sample on/before the cutoff and
            // the next sample after it.  Interpolate between those completion
            // points so the denominator is exactly 60 seconds.
            base_wall = cutoff;
            const RateSample& a = rate_samples.front();
            if (rate_samples.size() >= 2 && rate_samples[1].wall > a.wall) {
                const RateSample& b = rate_samples[1];
                const long double span = static_cast<long double>(
                    std::chrono::duration<double>(b.wall - a.wall).count());
                long double f = static_cast<long double>(
                    std::chrono::duration<double>(cutoff - a.wall).count()) / span;
                if (f < 0.0L) f = 0.0L;
                if (f > 1.0L) f = 1.0L;
                base_primes = static_cast<long double>(a.primes_tested)
                            + f * static_cast<long double>(b.primes_tested - a.primes_tested);
                base_prime_value = static_cast<long double>(a.largest_prime)
                                 + f * static_cast<long double>(b.largest_prime - a.largest_prime);
            } else {
                base_wall = a.wall;
                base_primes = static_cast<long double>(a.primes_tested);
                base_prime_value = static_cast<long double>(a.largest_prime);
            }
        }

        const double seconds = std::chrono::duration<double>(now - base_wall).count();
        if (seconds > 0.0) {
            long double tested_delta = static_cast<long double>(primes_tested) - base_primes;
            if (tested_delta < 0.0L) tested_delta = 0.0L;
            result.primes_per_second = static_cast<double>(tested_delta / seconds);

            long double p_delta = static_cast<long double>(largest_prime) - base_prime_value;
            if (p_delta < 0.0L) p_delta = 0.0L;
            result.p_range_per_second = static_cast<double>(p_delta / seconds);
        }
        return result;
    };

    auto maybe_report = [&](bool force) {
        if (p.opt.quiet) return;
        const auto now = std::chrono::steady_clock::now();
        if (!force && now < next_report_wall) return;
        if (primes_tested == last_report_primes) return;
        const RollingRates rates = rolling_rates(now);
        const uint64_t remaining = factors_found <= initial_terms
            ? initial_terms - factors_found : 0;
        print_progress_line(largest_prime, p.opt.min_prime, p.opt.max_prime,
                            rates.primes_per_second, rates.p_range_per_second,
                            factors_found, remaining);
        last_report_primes = primes_tested;
        next_report_wall = now + std::chrono::seconds(p.opt.progress_seconds);
    };

    // If all primes go to CUDA, upload the initial bitmap before production.
    // Otherwise construction stays lazy until the CPU cutoff has been handled.
    std::unique_ptr<GpuSieve> gpu;
    if (p.opt.min_prime >= p.opt.cpu_small_prime && p.opt.max_prime > p.opt.cpu_small_prime)
        gpu = std::make_unique<FusedGpuSieve>(std::vector<Problem*>{&p});

    PrimeStream stream(p.opt.min_prime, p.opt.max_prime, p.opt.batch_primes,
                       p.opt.prime_mode, p.opt.mr_switch_sqrt, p.opt.segment_mib,
                       p.opt.prime_threads, p.opt.prime_region_batches,
                       p.opt.prime_prefetch, p.opt.cuda_streams, p.opt.quiet, p.opt.device);
    if (!p.opt.quiet) {
        std::cout << "Prime generator: " << stream.description() << "\n"
                  << "Prime pipeline: " << p.opt.prime_prefetch
                  << " prefetched batch" << (p.opt.prime_prefetch == 1 ? "" : "es") << "\n";
    }

    PrimeBatchPipeline pipeline(stream, p.opt.prime_prefetch);

    auto retire_one = [&]() {
        const auto wait_start = std::chrono::steady_clock::now();
        FusedCompletion c = gpu->retire_oldest();
        gpu_backpressure_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wait_start).count();
        primes_tested += c.prime_count;
        gpu_primes += c.prime_count;
        factors_found += c.removed_total;
        largest_prime = c.last_prime;
        ++gpu_batches;
        gpu_h2d_ms += c.h2d_ms;
        gpu_reset_ms += c.reset_ms;
        gpu_kernel_ms += c.kernel_ms;
        gpu_d2h_ms += c.d2h_ms;
        gpu_total_ms += c.total_device_ms;
        record_rate_sample(std::chrono::steady_clock::now());
        maybe_report(false);
    };

    auto drain_gpu = [&]() {
        while (gpu && gpu->in_flight() != 0) retire_one();
    };

    auto maybe_rebuild_gpu_for_compaction = [&]() {
        if (!gpu) return;
        uint64_t remaining = factors_found <= initial_terms
            ? initial_terms - factors_found : 0;
        if (!gpu->should_rebuild_compact(remaining)) return;

        // In-flight batches may remove more terms.  Drain first, then decide
        // again using the exact bitmap before paying for a rebuild.
        drain_gpu();
        remaining = factors_found <= initial_terms
            ? initial_terms - factors_found : 0;
        if (!gpu->should_rebuild_compact(remaining)) return;

        gpu->download();
        gpu_staging_seconds_acc += gpu->staging_seconds();
        gpu_direct_pinned_acc += gpu->direct_pinned_batches();
        gpu_fallback_staged_acc += gpu->fallback_staged_batches();
        if (!p.opt.quiet) {
            std::cout << "Rebuilding candidate workset at " << remaining
                      << " live term" << (remaining == 1 ? "" : "s")
                      << " to skip newly empty lattice positions.\n";
        }
        gpu.reset();
        gpu = std::make_unique<FusedGpuSieve>(std::vector<Problem*>{&p});
    };

    PrimeBatch batch;
    while (!g_interrupted && pipeline.next(batch, generator_wait_seconds)) {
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
            drain_gpu();
            for (size_t i = 0; i < first_gpu_index; ++i) {
                const uint64_t q = batch.data[i];
                factors_found += sieve_prime_host(p, q);
                ++primes_tested;
                ++cpu_primes;
                largest_prime = q;
            }
            record_rate_sample(std::chrono::steady_clock::now());
            maybe_report(false);
        }

        if (first_gpu_index != batch.count) {
            size_t gpu_offset = first_gpu_index;
            while (gpu_offset < batch.count && !g_interrupted) {
                if (!gpu) gpu = std::make_unique<FusedGpuSieve>(std::vector<Problem*>{&p});
                while (gpu->in_flight() >= gpu->capacity()) retire_one();
                maybe_rebuild_gpu_for_compaction();

                size_t submit_count = batch.count - gpu_offset;
                // A large producer batch amortizes pinned-buffer/event costs in
                // sparse mode.  While still dense, retire every 32768 primes so
                // the bitmap can compact at essentially the old responsiveness.
                if (!gpu->sparse_mode())
                    submit_count = std::min<size_t>(submit_count, size_t(1) << 17);

                gpu->submit(batch, gpu_offset, submit_count);
                gpu_offset += submit_count;
            }
        }
    }

    // Submitted streams share the bitmap, so retire them before download even after SIGINT.
    drain_gpu();
    if (gpu) gpu->download();
    maybe_report(true);

    if (g_interrupted)
        std::cout << "Interrupted by signal after p=" << largest_prime << ".\n";

    const uint64_t remaining = active_terms(p);
    const double sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "Finished through p=" << largest_prime << " in " << format_duration(sec)
              << "; primes tested=" << primes_tested << " (CPU " << cpu_primes
              << ", GPU " << gpu_primes << "); removed=" << (initial_terms - remaining)
              << "; remaining=" << remaining << ".\n";

    if (!p.opt.quiet) {
        const double staging_seconds = gpu_staging_seconds_acc
            + (gpu ? gpu->staging_seconds() : 0.0);
        const double host_active_seconds = std::max(
            0.0, sec - generator_wait_seconds - gpu_backpressure_seconds);
        std::cout << "Timing (overlap-aware; fields are not additive): producer wait="
                  << std::fixed << std::setprecision(2) << generator_wait_seconds
                  << "s, GPU backpressure wait=" << gpu_backpressure_seconds
                  << "s, host active=" << host_active_seconds
                  << "s, fallback staging=" << staging_seconds << "s.\n";
        if (stream.pinned_region_buffers() != 0) {
            const double gib = static_cast<double>(stream.pinned_region_bytes()) /
                               (1024.0 * 1024.0 * 1024.0);
            std::cout << "Prime host pool: " << stream.pinned_region_buffers()
                      << "/" << stream.pinned_region_pool_limit()
                      << " pinned regions, " << std::setprecision(2) << gib
                      << " GiB allocated, growths="
                      << stream.pinned_region_growths() << ".\n";
        }
        if (gpu) {
            std::cout << "Prime batch path: direct pinned="
                      << (gpu_direct_pinned_acc + gpu->direct_pinned_batches())
                      << ", fallback staged="
                      << (gpu_fallback_staged_acc + gpu->fallback_staged_batches()) << ".\n";
        }
        if (gpu_batches != 0) {
            const double kernel_rate = gpu_kernel_ms > 0.0
                ? static_cast<double>(gpu_primes) / (gpu_kernel_ms / 1000.0) : 0.0;
            const double h2d_gbps = gpu_h2d_ms > 0.0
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

static int run_selftest(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    size_t checks = 0;

    std::vector<uint64_t> small_ps;
    for (uint64_t q = 3; q <= 25000; q += 2) if (is_prime_mr(q)) small_ps.push_back(q);

    auto test_fused = [&](uint32_t base, uint64_t amin, uint64_t amax,
                          const std::vector<GncwMode>& modes, const std::vector<uint64_t>& primes,
                          bool pre_sparse) {
        std::vector<Problem> cpu_jobs(modes.size()), gpu_jobs(modes.size());
        std::vector<Problem*> gpu_ptrs;
        for (size_t i = 0; i < modes.size(); ++i) {
            auto init_p = [&](Problem& pr) {
                pr.opt.base = base; pr.opt.mode = modes[i]; pr.opt.mode_mask = 1u << (static_cast<int>(modes[i]) - 1);
                pr.opt.min_a = amin; pr.opt.max_a = amax;
                pr.opt.device = device; pr.opt.quiet = true; pr.opt.verify_factors = true;
                pr.opt.output_factors = "mem";
                configure_candidate_lattice(pr);
                fill_bits(pr.term_bits, pr.candidate_count, true);
                if (pre_sparse) {
                    for (uint64_t k = 0; k < pr.candidate_count; ++k) {
                        if ((k % 9ULL) != (i % 9ULL)) bit_clear(pr.term_bits, k);
                    }
                }
                pr.factor.assign(static_cast<size_t>(pr.candidate_count), 0ULL);
            };
            init_p(cpu_jobs[i]);
            init_p(gpu_jobs[i]);
            gpu_ptrs.push_back(&gpu_jobs[i]);
        }
        for (uint64_t q : primes) {
            for (auto& cj : cpu_jobs) (void)sieve_prime_host(cj, q);
        }
        {
            FusedGpuSieve fg(gpu_ptrs);
            fg.submit(primes.data(), primes.size(), nullptr, false);
            (void)fg.retire_oldest();
            fg.download();
        }
        for (size_t i = 0; i < modes.size(); ++i) {
            if (cpu_jobs[i].term_bits != gpu_jobs[i].term_bits) {
                fail("GNCWSV selftest bit mismatch base=" + std::to_string(base) +
                     " mode=" + std::to_string(static_cast<int>(modes[i])) +
                     " sparse=" + std::to_string(pre_sparse));
            }
            for (uint64_t idx = 0; idx < gpu_jobs[i].candidate_count; ++idx) {
                uint64_t q = gpu_jobs[i].factor[static_cast<size_t>(idx)];
                if (q != 0ULL) {
                    uint64_t a = index_to_a(gpu_jobs[i], idx);
                    if (!factor_is_valid(gpu_jobs[i], q, a) || term_equals_prime_host(gpu_jobs[i], q, a))
                        fail("GNCWSV selftest invalid factor q=" + std::to_string(q));
                }
            }
            ++checks;
        }
    };

    test_fused(77u, 100u, 1200u, {GncwMode::Woodall}, small_ps, false);
    test_fused(77u, 100u, 1200u, {GncwMode::Woodall}, small_ps, true);
    test_fused(77u, 100u, 1200u, {GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, small_ps, false);
    test_fused(77u, 100u, 1200u, {GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, small_ps, true);
    test_fused(2u,  2u,   600u,  {GncwMode::Woodall, GncwMode::Cullen, GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, small_ps, false);
    test_fused(2u,  2u,   600u,  {GncwMode::Woodall, GncwMode::Cullen, GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, small_ps, true);

    auto find_p = [](uint64_t start, int64_t dir) {
        uint64_t x = start | 1ULL;
        while (!is_prime_mr(x)) x = static_cast<uint64_t>(static_cast<int64_t>(x) + 2 * dir);
        return x;
    };
    std::vector<uint64_t> high_hit_ps = {
        find_p(UINT64_C(100000000000001), +1),
        find_p(UINT64_C(31000000000000001), +1),
        find_p((UINT64_C(1) << 61) - 1ULL, -1),
        find_p(PMAX_MAX, -1),
    };
    // Dynamically find exact 55..61-bit prime factors (> 3e16!) of a*2^(a+off) +/- 1!
    for (uint64_t a_try = 48; a_try <= 57; ++a_try) {
        for (int off : {-1, 0, +1}) {
            uint64_t e = static_cast<uint64_t>(static_cast<int64_t>(a_try) + off);
            if (e > 57) continue;
            for (int sg : {-1, +1}) {
                uint64_t val = (a_try << e) + (sg > 0 ? UINT64_C(1) : ~UINT64_C(0));
                uint64_t rem = val;
                for (uint64_t d = 3; d <= 10000; d += 2) {
                    while (rem % d == 0ULL) rem /= d;
                }
                if (rem > UINT64_C(30000000000000000) && rem <= PMAX_MAX && is_prime_mr(rem)) {
                    high_hit_ps.push_back(rem);
                }
            }
        }
    }
    std::sort(high_hit_ps.begin(), high_hit_ps.end());
    high_hit_ps.erase(std::unique(high_hit_ps.begin(), high_hit_ps.end()), high_hit_ps.end());
    test_fused(2u, 2u, 200u, {GncwMode::Woodall, GncwMode::Cullen, GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, high_hit_ps, false);
    test_fused(2u, 2u, 200u, {GncwMode::Woodall, GncwMode::Cullen, GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, high_hit_ps, true);
    test_fused(77u, 100u, 500u, {GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, high_hit_ps, false);
    test_fused(77u, 100u, 500u, {GncwMode::NearWoodall1, GncwMode::NearWoodall2, GncwMode::NearCullen1, GncwMode::NearCullen2}, high_hit_ps, true);

    std::cout << "GNCWSV_SELFTEST_PASS checks=" << checks
              << " high_bit_primes=" << high_hit_ps.size()
              << " (all 6 modes + fused Near 3456 + dense/sparse + Barrett5/Shoup64 + p>3e16..2^62-1 exact factors)\n";
    return 0;
}

#include "gncw_multi.hpp"

} // namespace gncw_cuda

void display_banner() {
    printf("%s\n","══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","        .oooooo.        ooooo      ooo       .oooooo.     oooooo   oooooo     oooo    .oooooo..o   oooooo     oooo        ");
    printf("%s\n","       d8P'  `Y8b       `888b.     `8'      d8P'  `Y8b     `888.    `888.     .8'    d8P'    `Y8    `888.     .8'         ");
    printf("%s\n","      888                8 `88b.    8      888              `888.   .8888.   .8'     Y88bo.          `888.   .8'          ");
    printf("%s\n","      888                8   `88b.  8      888               `888  .8'`888. .8'       `'Y8888o.       `888. .8'           ");
    printf("%s\n","      888     ooooo      8     `88b.8      888                `888.8'  `888.8'            `'Y88b       `888.8'            ");
    printf("%s\n","      `88.    .88'  .o.  8       `888  .o. `88b    ooo  .o.    `888'    `888'    .o. oo     .d8P .o.    `888'    .o.      ");
    printf("%s\n","       `Y8bood8P'   Y8P o8o        `8  Y8P  `Y8bood8P'  Y8P     `8'      `8'     Y8P 8''88888P'  Y8P     `8'     Y8P      ");
    printf("%s\n","══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","                                        Generalized (Near) Cullen / Woodall Siever                                        ");
    printf("                                           Version %s CUDA by A.P. Dec 2026                                            \n",
           gncw_cuda::APP_VERSION);
}

#include "console_utf8.hpp"

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    using namespace gncw_cuda;
    try {
        install_signal_handlers();
        Options opt;
        parse_options(argc, argv, opt);
        if (opt.version) { std::cout << APP_VERSION << '\n'; return 0; }
        if (opt.engine_info) {
            std::cout << "program=GNCWSV version=" << APP_VERSION
                      << " build=" << BUILD_ID
                      << " fuse_multi=" << GNCWSV_OPT_FUSE_MULTI
                      << " barrett5=" << GNCWSV_OPT_BARRETT5
                      << " shoup64=" << GNCWSV_OPT_SHOUP
                      << " hot_slots=" << GNCWSV_OPT_HOT_SLOTS
                      << " bridge_only=" << GNCWSV_OPT_BRIDGE_ONLY
                      << " dense_ilp2=" << GNCWSV_OPT_DENSE_ILP2
                      << " lut2=" << GNCWSV_OPT_LUT2
                      << " pmax_cap=2^62-1\n";
            return 0;
        }
        if (!opt.quiet) display_banner();
        if (opt.help) { print_help(); return 0; }
        if (opt.selftest) { return run_selftest(opt.device); }

        if (requires_multi_coordinator(opt)) {
            const bool quiet = opt.quiet;
            const int result = run_multi_coordinator(std::move(opt));
            if (!quiet) print_mont_dispatches();
            return result;
        }

        Problem p; p.opt = std::move(opt);
        normalize_and_validate_problem(p);
        apply_factor_file(p);

        if (!p.opt.quiet) {
            std::cout << "GNCWSV v" << APP_VERSION << "\n"
                      << "Build: " << BUILD_ID << "\n"
                      << "mode " << static_cast<int>(p.opt.mode) << " (" << mode_name(p.opt.mode) << ")"
                      << ", a=" << p.opt.min_a << ".." << p.opt.max_a
                      << ", base=" << p.opt.base
                      << ", lattice stride=" << p.stride
                      << ", live candidates=" << active_terms(p)
                      << ", lattice slots=" << p.candidate_count
                      << ", p in (" << p.opt.min_prime << ", " << p.opt.max_prime << "]\n";
        }

        uint64_t largest = p.opt.min_prime;
        if (!p.opt.apply_and_exit) largest = run_sieve(p);
        write_terms(p, largest);
        uint64_t factors = write_factors(p);
        if (!p.opt.output_factors.empty()) std::cout << "Wrote " << factors << " new factors to " << p.opt.output_factors << ".\n";
        std::cout << "Wrote remaining terms to " << p.opt.output_terms << ".\n";
        if (!p.opt.quiet) print_mont_dispatches();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }
}
