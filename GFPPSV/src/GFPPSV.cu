// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 AstralPrisma (A.P.).
//
// GFPPSV - Unified Generalized Factorial / Primorial Prime Siever
//   --op div : n!/d +/- 1, n#/q +/- 1 (factor-removal sieve, formerly GFPDIVSV)
//   --op mul : k*n! +/- 1, k*n# +/- 1 (multiplier sieve, migrated from GPRSV_K)

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif
#endif

#include "console_utf8.hpp"
#include "gfppsv_common.hpp"
#include "gfppsv_div.cuh"
#include "gfppsv_mul.cuh"

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void on_stop_signal(int) {
    gfppsv::request_stop();
}

#ifdef _WIN32
BOOL WINAPI on_console_stop(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
        gfppsv::request_stop();
        return TRUE;
    }
    return FALSE;
}
#endif

enum class OpMode { Auto, Div, Mul };

std::string trim_copy(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

void display_unified_banner() {
    std::printf("%s\n",
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    std::printf("                 GFPPSV %s CUDA (%s) by A.P.\n",
                gfppsv::APP_VERSION, gfppsv::APP_DATE);
    std::printf("      Generalized Factorial / Primorial Prime Siever (div + mul)\n");
    std::printf("%s\n",
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220"
        "\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    std::fflush(stdout);
}

void print_unified_help() {
    display_unified_banner();
    std::cout
        << "\nUnified CUDA sieve for factorial (!) and primorial (#) prime searches:\n"
        << "  --op div   Factor-removal sieve: n!/d +/- 1, n#/q +/- 1  (formerly GFPDIVSV)\n"
        << "  --op mul   Multiplier sieve:     k*n! +/- 1, k*n# +/- 1  (migrated from GPRSV_K)\n\n"
        << "Mode selection:\n"
        << "  Pass --op div or --op mul explicitly, or omit --op to auto-detect from\n"
        << "  command-line options or the -i input file header (GFPDIVSV 1 vs ABC/ABCD).\n\n"
        << "Examples (div mode):\n"
        << "  GFPPSV --op div --n 26951 --family factorial --sign both -P 1e9 -o div_26951.txt\n"
        << "  GFPPSV -i div_26951.txt -P 2e9\n\n"
        << "Examples (mul mode):\n"
        << "  GFPPSV --op mul -k 1 -K 10000 -n 500 -t 3 -P 1e9 -o twin_500f.pfgw\n"
        << "  GFPPSV -k 1 -K 10000 -n 1009 -t 2 -s -f A -P 1e9 -o ind_1009p.pfgw --verify\n"
        << "  GFPPSV -i twin_500f.pfgw -P 2e9 -o twin_500f_p2.pfgw\n\n"
        << "Diagnostics and per-mode help:\n"
        << "  GFPPSV --selftest            run both div (Reverse-Horner/legacy) and mul CUDA selftests\n"
        << "  GFPPSV --op div --help       show complete div-mode (GFPDIVSV-compatible) options\n"
        << "  GFPPSV --op mul --help       show complete mul-mode (GPRSV_K-compatible) options\n"
        << "  GFPPSV --version             print GFPPSV version\n\n"
        << "Note: k*b^n +/- 1 sieving belongs to GPRSV_K, not GFPPSV.\n";
}

bool match_long_opt(const std::string& arg, const char* name) {
    const std::string n(name);
    return arg == n || arg.rfind(n + "=", 0) == 0;
}

std::string peek_opt_value(const std::vector<std::string>& args, size_t& i, bool& has_value) {
    const std::string& a = args[i];
    const size_t eq = a.find('=');
    if (eq != std::string::npos) {
        has_value = true;
        return a.substr(eq + 1);
    }
    if (i + 1 < args.size()) {
        has_value = true;
        return args[++i];
    }
    has_value = false;
    return {};
}

std::string peek_short_value(const std::vector<std::string>& args, size_t& i, bool& has_value) {
    const std::string& a = args[i];
    if (a.size() > 2) {
        has_value = true;
        return a.substr(2);
    }
    if (i + 1 < args.size()) {
        has_value = true;
        return args[++i];
    }
    has_value = false;
    return {};
}

OpMode detect_from_input_file(const std::string& path, std::string& err_out) {
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) {
        err_out = "unable to open input file for mode detection: " + path;
        return OpMode::Auto;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::string t = trim_copy(line);
        if (!t.empty()) {
            line = t;
            break;
        }
    }
    if (line.empty()) {
        err_out = "input file is empty: " + path;
        return OpMode::Auto;
    }
    if (line.rfind("GFPDIVSV ", 0) == 0 || line == "GFPDIVSV") {
        return OpMode::Div;
    }
    // Check ABC/ABCD factorial or primorial headers (mul mode)
    static const std::regex mul_re(
        R"(^\s*ABCD?\s+\$a\*\d+[!#].*)", std::regex::icase);
    if (std::regex_match(line, mul_re)) {
        return OpMode::Mul;
    }
    // Reject k*b^n +/- 1 files with a clear migration pointer to GPRSV_K
    static const std::regex bn_abc_re(
        R"(^\s*ABCD?\s+\$a\*\d+\^\d+.*)", std::regex::icase);
    static const std::regex npg_re(
        R"(^\s*\d+:T:0:\d+:3\s*$)", std::regex::icase);
    if (std::regex_match(line, bn_abc_re) || std::regex_match(line, npg_re)) {
        err_out = "input file uses k*b^n +/- 1 format (" + line +
                  "), which is handled by GPRSV_K, not GFPPSV.";
        return OpMode::Auto;
    }
    err_out = "unrecognized input file header for mode auto-detection: " + line +
              " (pass --op div or --op mul explicitly)";
    return OpMode::Auto;
}

} // namespace

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf);
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);
#ifdef _WIN32
    SetConsoleCtrlHandler(on_console_stop, TRUE);
    std::vector<std::string> win_u8_args;
    std::vector<char*> win_u8_ptrs;
    {
        int wargc = 0;
        wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
        if (wargv) {
            win_u8_args.reserve(static_cast<size_t>(wargc));
            for (int wi = 0; wi < wargc; ++wi) {
                int len = WideCharToMultiByte(CP_UTF8, 0, wargv[wi], -1, nullptr, 0, nullptr, nullptr);
                std::string s(len > 1 ? static_cast<size_t>(len - 1) : 0, '\0');
                if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[wi], -1, &s[0], len, nullptr, nullptr);
                win_u8_args.push_back(std::move(s));
            }
            LocalFree(wargv);
            for (auto& s : win_u8_args) win_u8_ptrs.push_back(&s[0]);
            argc = static_cast<int>(win_u8_ptrs.size());
            argv = win_u8_ptrs.data();
        }
    }
#endif

    try {
        if (argc <= 1) {
            print_unified_help();
            return 0;
        }

        // Extract optional --op div|mul while preserving all other arguments verbatim.
        OpMode explicit_op = OpMode::Auto;
        std::vector<std::string> forwarded;
        forwarded.reserve(static_cast<size_t>(argc));
        forwarded.emplace_back(argv[0]);

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--op" || a.rfind("--op=", 0) == 0) {
                std::string val;
                if (a == "--op") {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for --op (expected div or mul)");
                    val = argv[++i];
                } else {
                    val = a.substr(5);
                }
                OpMode parsed = OpMode::Auto;
                if (val == "div") parsed = OpMode::Div;
                else if (val == "mul") parsed = OpMode::Mul;
                else throw std::runtime_error("invalid --op value: " + val + " (expected div or mul)");
                if (explicit_op != OpMode::Auto && explicit_op != parsed) {
                    throw std::runtime_error("conflicting --op values specified");
                }
                explicit_op = parsed;
            } else {
                forwarded.push_back(std::move(a));
            }
        }

        auto make_argv = [&](std::vector<std::string>& storage) {
            std::vector<char*> ptrs;
            ptrs.reserve(storage.size() + 1);
            for (auto& s : storage) ptrs.push_back(&s[0]);
            ptrs.push_back(nullptr);
            return ptrs;
        };

        // Top-level commands when --op is omitted
        if (explicit_op == OpMode::Auto) {
            if (forwarded.size() == 2) {
                const std::string& only = forwarded[1];
                if (only == "-h" || only == "--help") {
                    print_unified_help();
                    return 0;
                }
                if (only == "--version") {
                    std::cout << "GFPPSV " << gfppsv::APP_VERSION
                              << " CUDA (" << gfppsv::APP_DATE << ")\n";
                    return 0;
                }
                if (only == "--selftest") {
                    int rc_div = gfppsv_div::selftest();
                    if (rc_div != 0) return rc_div;
                    return gfppsv_mul::selftest();
                }
                if (only == "--selftest-cuda" || only == "--selftest-primes" ||
                    only == "--selftest-supplier") {
                    auto ptrs = make_argv(forwarded);
                    return gfppsv_div::run(static_cast<int>(forwarded.size()), ptrs.data());
                }
            }

            // Auto-detect mode from CLI flags and/or -i input file header
            bool has_div_only = false;
            bool has_mul_only = false;
            bool has_soft_div = false;
            bool has_help = false;
            bool has_version = false;
            std::string input_path;

            for (size_t i = 1; i < forwarded.size(); ++i) {
                const std::string& a = forwarded[i];
                bool has_val = false;

                if (a == "-h" || a == "--help") { has_help = true; continue; }
                if (a == "--version") { has_version = true; continue; }

                // Reject k*b^n +/- 1 options with explicit migration guidance
                if ((a.rfind("-b", 0) == 0 && a.rfind("--", 0) != 0) || match_long_opt(a, "--base") ||
                    a == "-r" || a == "--remove") {
                    throw std::runtime_error(
                        "k*b^n +/- 1 sieving (--base / --remove) is handled by GPRSV_K, not GFPPSV.");
                }

                // Unambiguously div-only options
                if (match_long_opt(a, "--divisor-min") || match_long_opt(a, "--divisor-max") ||
                    match_long_opt(a, "--stop-file") || match_long_opt(a, "--prime-span") ||
                    match_long_opt(a, "--tuning-cache") || match_long_opt(a, "--gpu-product") ||
                    match_long_opt(a, "--gpu-batch-primes") || match_long_opt(a, "--gpu-chains") ||
                    match_long_opt(a, "--gpu-tile-chunks") || match_long_opt(a, "--max-batches") ||
                    match_long_opt(a, "--checkpoint-seconds") || match_long_opt(a, "--backend")) {
                    has_div_only = true;
                    (void)peek_opt_value(forwarded, i, has_val);
                    continue;
                }
                if (a == "--verify-cuda" || a == "--retune" || a == "--selftest-cuda" ||
                    a == "--selftest-primes" || a == "--selftest-supplier") {
                    has_div_only = true;
                    continue;
                }

                // Soft div options (also accepted as aliases in mul mode when mul flags exist)
                if (match_long_opt(a, "--family") || match_long_opt(a, "--sign")) {
                    has_soft_div = true;
                    (void)peek_opt_value(forwarded, i, has_val);
                    continue;
                }

                // --prime-mode disambiguation: div uses array|iterator|pipeline, mul uses primesieve|segmented|mr
                if (match_long_opt(a, "--prime-mode")) {
                    std::string v = peek_opt_value(forwarded, i, has_val);
                    if (v == "array" || v == "iterator" || v == "pipeline") has_div_only = true;
                    else if (v == "primesieve" || v == "ps" || v == "segmented" || v == "mr") has_mul_only = true;
                    continue;
                }

                // Unambiguously mul-only options (short & long)
                if (a == "-s" || a == "--independent" || a == "-A" || a == "--applyandexit" ||
                    a == "--verify" || a == "--quiet") {
                    has_mul_only = true;
                    continue;
                }
                if ((a.rfind("-t", 0) == 0 && a.rfind("--", 0) != 0) || match_long_opt(a, "--termtype")) {
                    std::string v = (a.rfind("--", 0) == 0)
                        ? peek_opt_value(forwarded, i, has_val)
                        : peek_short_value(forwarded, i, has_val);
                    if (v == "1" || v == "bn" || v == "BN") {
                        throw std::runtime_error(
                            "k*b^n +/- 1 sieving (--termtype 1) is handled by GPRSV_K, not GFPPSV. "
                            "Use -t 2 (primorial) or -t 3 (factorial) with GFPPSV.");
                    }
                    has_mul_only = true;
                    continue;
                }
                if ((a.rfind("-f", 0) == 0 && a.rfind("--", 0) != 0) || match_long_opt(a, "--format")) {
                    std::string v = (a.rfind("--", 0) == 0)
                        ? peek_opt_value(forwarded, i, has_val)
                        : peek_short_value(forwarded, i, has_val);
                    if (v == "N") {
                        throw std::runtime_error(
                            "NewPGen format (-f N) supports only k*b^n +/- 1 and is handled by GPRSV_K, not GFPPSV.");
                    }
                    has_mul_only = true;
                    continue;
                }
                if ((a.rfind("-k", 0) == 0 || a.rfind("-K", 0) == 0 || a.rfind("-n", 0) == 0 ||
                     a.rfind("-p", 0) == 0 || a.rfind("-I", 0) == 0 || a.rfind("-w", 0) == 0 ||
                     a.rfind("-4", 0) == 0 || a.rfind("-5", 0) == 0 || a.rfind("-6", 0) == 0 ||
                     a.rfind("-W", 0) == 0) && a.rfind("--", 0) != 0) {
                    has_mul_only = true;
                    (void)peek_short_value(forwarded, i, has_val);
                    continue;
                }
                if (match_long_opt(a, "--kmin") || match_long_opt(a, "--kmax") ||
                    match_long_opt(a, "--exp") || match_long_opt(a, "--pmin") ||
                    match_long_opt(a, "--worksize") || match_long_opt(a, "--outputterms") ||
                    match_long_opt(a, "--inputfactors") || match_long_opt(a, "--outputfactors") ||
                    match_long_opt(a, "--threads") || match_long_opt(a, "--blocks") ||
                    match_long_opt(a, "--gpuworkgroups") || match_long_opt(a, "--cpu-small-prime") ||
                    match_long_opt(a, "--segment-mib") || match_long_opt(a, "--mr-switch-sqrt") ||
                    match_long_opt(a, "--prime-generator") || match_long_opt(a, "--prime-copy") ||
                    match_long_opt(a, "--prime-prefetch") || match_long_opt(a, "--prime-region-batches") ||
                    match_long_opt(a, "--cuda-streams") || match_long_opt(a, "--workers") ||
                    match_long_opt(a, "--report-seconds") || match_long_opt(a, "--max-factor-seconds") ||
                    match_long_opt(a, "--max-no-factor-seconds") ||
                    match_long_opt(a, "--max-average-factor-seconds") ||
                    match_long_opt(a, "--max-average-seconds-per-factor") ||
                    match_long_opt(a, "--spftarget") || match_long_opt(a, "--efficiency-window-minutes") ||
                    match_long_opt(a, "--minutesforspf") || match_long_opt(a, "--fpstarget")) {
                    has_mul_only = true;
                    (void)peek_opt_value(forwarded, i, has_val);
                    continue;
                }
                if (match_long_opt(a, "--inputterms")) {
                    has_mul_only = true;
                    input_path = peek_opt_value(forwarded, i, has_val);
                    continue;
                }

                // Shared input file options
                if (a.rfind("-i", 0) == 0 && a.rfind("--", 0) != 0) {
                    input_path = peek_short_value(forwarded, i, has_val);
                    continue;
                }
                if (match_long_opt(a, "--input")) {
                    input_path = peek_opt_value(forwarded, i, has_val);
                    continue;
                }

                // Shared value-taking options (consume value so filenames aren't misread as flags)
                if ((a.rfind("-o", 0) == 0 || a.rfind("-O", 0) == 0 || a.rfind("-P", 0) == 0) &&
                    a.rfind("--", 0) != 0) {
                    (void)peek_short_value(forwarded, i, has_val);
                    continue;
                }
                if (match_long_opt(a, "--out") || match_long_opt(a, "--factors") ||
                    match_long_opt(a, "--pmax") || match_long_opt(a, "--n") ||
                    match_long_opt(a, "--device") || match_long_opt(a, "--batch-primes") ||
                    match_long_opt(a, "--prime-threads") || match_long_opt(a, "--progress-seconds") ||
                    match_long_opt(a, "--primesieve-library")) {
                    (void)peek_opt_value(forwarded, i, has_val);
                    continue;
                }
            }

            if (has_div_only && has_mul_only) {
                throw std::runtime_error(
                    "conflicting div-only and mul-only options; specify --op div or --op mul with matching options");
            }
            if (has_div_only) {
                explicit_op = OpMode::Div;
            } else if (has_mul_only) {
                explicit_op = OpMode::Mul;
            } else if (!input_path.empty()) {
                std::string detect_err;
                explicit_op = detect_from_input_file(input_path, detect_err);
                if (explicit_op == OpMode::Auto) {
                    if (has_soft_div) {
                        explicit_op = OpMode::Div;
                    } else {
                        throw std::runtime_error(detect_err);
                    }
                }
            } else if (has_soft_div) {
                explicit_op = OpMode::Div;
            } else if (has_help) {
                print_unified_help();
                return 0;
            } else if (has_version) {
                std::cout << "GFPPSV " << gfppsv::APP_VERSION
                          << " CUDA (" << gfppsv::APP_DATE << ")\n";
                return 0;
            } else {
                throw std::runtime_error(
                    "unable to determine mode; pass --op div (n!/d +/- 1, n#/q +/- 1) "
                    "or --op mul (k*n! +/- 1, k*n# +/- 1), or run --help");
            }
        }

        auto ptrs = make_argv(forwarded);
        const int sub_argc = static_cast<int>(forwarded.size());
        if (explicit_op == OpMode::Div) {
            return gfppsv_div::run(sub_argc, ptrs.data());
        }
        return gfppsv_mul::run(sub_argc, ptrs.data());
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return gfppsv::is_stop_requested() ? 130 : 1;
    }
}
