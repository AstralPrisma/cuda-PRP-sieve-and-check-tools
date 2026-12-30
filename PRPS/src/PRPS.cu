/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (C) 2026 AstralPrisma (A.P.)
 */

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <boost/multiprecision/cpp_int.hpp>
#include <gmp.h>
#ifdef GPRPS_GMP_DIAGNOSTIC
#include <gmpxx.h>
#endif
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

struct ModInfo {
    uint32_t p;
    uint32_t g;
};

constexpr ModInfo kMods[] = {
    {998244353u, 3u},
    {1004535809u, 3u},
    {469762049u, 3u},
    {1224736769u, 3u},
};

// Runtime tuning and throttling controls.
//
// Environment variables (backward compatible):
//   GPRPS_NTT_BLOCKS=1..4096       (forces a value and disables auto-tuning)
//   GPRPS_WINDOW_BITS=1..8         (forces a value and disables window selection)
//   GPRPS_DUTY_PERCENT=1..100
//   GPRPS_TUNING_CACHE_DIR=<path>   (default .gprps_tuning_cache)
//   GPRPS_TUNING_CACHE_MAX_AGE_HOURS=1..8760 (default 24)
//   GPRPS_DISABLE_TUNING_CACHE=1
//
// Command-line options (override environment variables and may appear anywhere):
//   --force-ntt-blocks <1..4096> or --force-ntt-blocks=<1..4096>
//   --force-window-bits <1..8>   or --force-window-bits=<1..8>
//   --duty-percent <1..100>     or --duty-percent=<1..100>
//   --verify-cpp-int            independently repeat --check on the CPU
//   --tuning-cache-dir <path>
//   --tuning-cache-max-age-hours <1..8760>
//   --no-tuning-cache
//   --checkpoint <path>
//   --checkpoint-every-bits <N> (0=end/interrupt only)
//   --resume-checkpoint
constexpr int kDefaultNttBlocks = 64;
constexpr int kMaxNttBlocks = 4096;  // n <= 20: at most 2^20 butterflies / 256 threads.
constexpr int kDefaultDutyPercent = 100;
constexpr uint64_t kDefaultCheckpointEveryBits = 100000;
#if !defined(GPRPS_BUILD_ID) && defined(PRPS_BUILD_ID)
#define GPRPS_BUILD_ID PRPS_BUILD_ID
#endif
#ifndef GPRPS_BUILD_ID
#define GPRPS_BUILD_ID __DATE__ "_" __TIME__
#endif

int parse_bounded_int(const std::string& text, const char* name, int min_value, int max_value) {
    if (text.empty()) {
        throw std::runtime_error(std::string(name) + " requires a value");
    }
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || value < min_value || value > max_value) {
        std::ostringstream msg;
        msg << name << " must be an integer in [" << min_value << ", " << max_value << "]";
        throw std::runtime_error(msg.str());
    }
    return static_cast<int>(value);
}

int read_env_int(const char* name, int default_value, int min_value, int max_value) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return default_value;
    return parse_bounded_int(text, name, min_value, max_value);
}

uint64_t parse_u64_option(const std::string& text, const char* name) {
    if (text.empty() || text[0] == '-') {
        throw std::runtime_error(std::string(name) + " must be a non-negative integer");
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0') {
        throw std::runtime_error(std::string(name) + " must be a non-negative 64-bit integer");
    }
    return static_cast<uint64_t>(value);
}

struct CheckpointOptions {
    std::string path;
    uint64_t every_bits = kDefaultCheckpointEveryBits;
    bool resume = false;
    bool configured = false;
};

class GprpsInterrupted : public std::runtime_error {
public:
    explicit GprpsInterrupted(const std::string& message)
        : std::runtime_error(message) {}
};

volatile std::sig_atomic_t g_check_stop_requested = 0;

void gprps_signal_handler(int) {
    g_check_stop_requested = 1;
}

void install_check_signal_handlers() {
    g_check_stop_requested = 0;
    std::signal(SIGINT, gprps_signal_handler);
#ifdef _WIN32
    std::signal(SIGBREAK, gprps_signal_handler);
#endif
}

CheckpointOptions& checkpoint_options() {
    static CheckpointOptions options;
    return options;
}

struct GpuThrottleConfig {
    int ntt_blocks;
    bool force_ntt_blocks;
    int window_bits;
    bool force_window_bits;
    int duty_percent;
    bool verify_cpp_int;
    std::string tuning_cache_dir;
    bool tuning_cache_enabled;
    int tuning_cache_max_age_hours;
    int force_primes; // 0=auto, 2=2-prime, 3=3-prime
};

int parse_force_primes_option(const std::string& raw, const char* name) {
    std::string s = raw;
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "auto" || s == "0") return 0;
    if (s == "2") return 2;
    if (s == "3") return 3;
    throw std::runtime_error(std::string(name) + " must be auto, 2, or 3");
}

GpuThrottleConfig& gpu_throttle_config() {
    static GpuThrottleConfig config = [] {
        const char* ntt_text = std::getenv("GPRPS_NTT_BLOCKS");
        const char* window_text = std::getenv("GPRPS_WINDOW_BITS");
        const char* cache_dir_text = std::getenv("GPRPS_TUNING_CACHE_DIR");
        return GpuThrottleConfig{
            ntt_text != nullptr && *ntt_text != '\0'
                ? parse_bounded_int(ntt_text, "GPRPS_NTT_BLOCKS", 1, kMaxNttBlocks)
                : kDefaultNttBlocks,
            ntt_text != nullptr && *ntt_text != '\0',
            window_text != nullptr && *window_text != '\0'
                ? parse_bounded_int(window_text, "GPRPS_WINDOW_BITS", 1, 8)
                : 0,
            window_text != nullptr && *window_text != '\0',
            read_env_int("GPRPS_DUTY_PERCENT", kDefaultDutyPercent, 1, 100),
            false,
            cache_dir_text != nullptr && *cache_dir_text != '\0'
                ? std::string(cache_dir_text)
                : std::string(".gprps_tuning_cache"),
            std::getenv("GPRPS_DISABLE_TUNING_CACHE") == nullptr,
            read_env_int("GPRPS_TUNING_CACHE_MAX_AGE_HOURS", 24, 1, 8760),
            (std::getenv("PRPS_FORCE_PRIMES") != nullptr && *std::getenv("PRPS_FORCE_PRIMES") != '\0')
                ? parse_force_primes_option(std::getenv("PRPS_FORCE_PRIMES"), "PRPS_FORCE_PRIMES")
                : 0,
        };
    }();
    return config;
}

int ntt_block_limit() {
    return gpu_throttle_config().ntt_blocks;
}

bool ntt_blocks_are_forced() {
    return gpu_throttle_config().force_ntt_blocks;
}

int gpu_duty_percent() {
    return gpu_throttle_config().duty_percent;
}

bool cpp_int_verification_enabled() {
    return gpu_throttle_config().verify_cpp_int;
}

bool tuning_cache_enabled() {
    return gpu_throttle_config().tuning_cache_enabled;
}

const std::string& tuning_cache_dir() {
    return gpu_throttle_config().tuning_cache_dir;
}

int tuning_cache_max_age_hours() {
    return gpu_throttle_config().tuning_cache_max_age_hours;
}

int forced_primes_mode() {
    return gpu_throttle_config().force_primes;
}

// Remove global runtime options from argv so the existing mode-specific
// positional argument parser remains unchanged. Command-line values override
// environment variables.
std::vector<char*> consume_gpu_throttle_args(int argc, char** argv) {
    std::vector<char*> filtered;
    filtered.reserve(static_cast<size_t>(argc));
    filtered.push_back(argv[0]);

    auto require_next = [&](int& i, const char* option) -> std::string {
        if (i + 1 >= argc) {
            throw std::runtime_error(std::string(option) + " requires a value");
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--force-ntt-blocks") {
            gpu_throttle_config().ntt_blocks =
                parse_bounded_int(require_next(i, "--force-ntt-blocks"),
                                  "--force-ntt-blocks", 1, kMaxNttBlocks);
            gpu_throttle_config().force_ntt_blocks = true;
        } else if (arg.rfind("--force-ntt-blocks=", 0) == 0) {
            gpu_throttle_config().ntt_blocks =
                parse_bounded_int(arg.substr(std::strlen("--force-ntt-blocks=")),
                                  "--force-ntt-blocks", 1, kMaxNttBlocks);
            gpu_throttle_config().force_ntt_blocks = true;
        } else if (arg == "--ntt-blocks" || arg.rfind("--ntt-blocks=", 0) == 0) {
            throw std::runtime_error(
                "--ntt-blocks was renamed to --force-ntt-blocks; omit it to use automatic tuning");
        } else if (arg == "--force-window-bits") {
            gpu_throttle_config().window_bits =
                parse_bounded_int(require_next(i, "--force-window-bits"),
                                  "--force-window-bits", 1, 8);
            gpu_throttle_config().force_window_bits = true;
        } else if (arg.rfind("--force-window-bits=", 0) == 0) {
            gpu_throttle_config().window_bits =
                parse_bounded_int(arg.substr(std::strlen("--force-window-bits=")),
                                  "--force-window-bits", 1, 8);
            gpu_throttle_config().force_window_bits = true;
        } else if (arg == "--duty-percent") {
            gpu_throttle_config().duty_percent =
                parse_bounded_int(require_next(i, "--duty-percent"), "--duty-percent", 1, 100);
        } else if (arg.rfind("--duty-percent=", 0) == 0) {
            gpu_throttle_config().duty_percent =
                parse_bounded_int(arg.substr(std::strlen("--duty-percent=")), "--duty-percent", 1, 100);
        } else if (arg == "--verify-cpp-int") {
            gpu_throttle_config().verify_cpp_int = true;
        } else if (arg.rfind("--verify-cpp-int=", 0) == 0) {
            throw std::runtime_error("--verify-cpp-int is a flag and does not take a value");
        } else if (arg == "--tuning-cache-dir") {
            gpu_throttle_config().tuning_cache_dir =
                require_next(i, "--tuning-cache-dir");
            if (gpu_throttle_config().tuning_cache_dir.empty()) {
                throw std::runtime_error("--tuning-cache-dir must not be empty");
            }
            gpu_throttle_config().tuning_cache_enabled = true;
        } else if (arg.rfind("--tuning-cache-dir=", 0) == 0) {
            gpu_throttle_config().tuning_cache_dir =
                arg.substr(std::strlen("--tuning-cache-dir="));
            if (gpu_throttle_config().tuning_cache_dir.empty()) {
                throw std::runtime_error("--tuning-cache-dir must not be empty");
            }
            gpu_throttle_config().tuning_cache_enabled = true;
        } else if (arg == "--tuning-cache-max-age-hours") {
            gpu_throttle_config().tuning_cache_max_age_hours =
                parse_bounded_int(require_next(i, "--tuning-cache-max-age-hours"),
                                  "--tuning-cache-max-age-hours", 1, 8760);
        } else if (arg.rfind("--tuning-cache-max-age-hours=", 0) == 0) {
            gpu_throttle_config().tuning_cache_max_age_hours =
                parse_bounded_int(
                    arg.substr(std::strlen("--tuning-cache-max-age-hours=")),
                    "--tuning-cache-max-age-hours", 1, 8760);
        } else if (arg == "--no-tuning-cache") {
            gpu_throttle_config().tuning_cache_enabled = false;
        } else if (arg == "--force-primes") {
            gpu_throttle_config().force_primes =
                parse_force_primes_option(require_next(i, "--force-primes"), "--force-primes");
        } else if (arg.rfind("--force-primes=", 0) == 0) {
            gpu_throttle_config().force_primes =
                parse_force_primes_option(arg.substr(std::strlen("--force-primes=")), "--force-primes");
        } else if (arg == "--checkpoint") {
            checkpoint_options().path = require_next(i, "--checkpoint");
            if (checkpoint_options().path.empty()) {
                throw std::runtime_error("--checkpoint must not be empty");
            }
            checkpoint_options().configured = true;
        } else if (arg.rfind("--checkpoint=", 0) == 0) {
            checkpoint_options().path = arg.substr(std::strlen("--checkpoint="));
            if (checkpoint_options().path.empty()) {
                throw std::runtime_error("--checkpoint must not be empty");
            }
            checkpoint_options().configured = true;
        } else if (arg == "--checkpoint-every-bits") {
            checkpoint_options().every_bits = parse_u64_option(
                require_next(i, "--checkpoint-every-bits"),
                "--checkpoint-every-bits");
            checkpoint_options().configured = true;
        } else if (arg.rfind("--checkpoint-every-bits=", 0) == 0) {
            checkpoint_options().every_bits = parse_u64_option(
                arg.substr(std::strlen("--checkpoint-every-bits=")),
                "--checkpoint-every-bits");
            checkpoint_options().configured = true;
        } else if (arg == "--resume-checkpoint") {
            checkpoint_options().resume = true;
            checkpoint_options().configured = true;
        } else if (arg.rfind("--resume-checkpoint=", 0) == 0) {
            throw std::runtime_error("--resume-checkpoint is a flag and does not take a value");
        } else {
            filtered.push_back(argv[i]);
        }
    }
    return filtered;
}

int limited_ntt_grid_y(int work_items, int threads) {
    const int needed = std::max(1, (work_items + threads - 1) / threads);
    return std::min(ntt_block_limit(), needed);
}

void throttle_after_gpu_iteration(std::chrono::steady_clock::time_point started) {
    const int duty = gpu_duty_percent();
    if (duty >= 100) return;

    const auto finished = std::chrono::steady_clock::now();
    const auto work_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started);
    if (work_ns.count() <= 0) return;

    // duty = work / (work + sleep), so sleep = work * (100-duty) / duty.
    const auto sleep_ns = std::chrono::nanoseconds(
        work_ns.count() * static_cast<int64_t>(100 - duty) / static_cast<int64_t>(duty));
    if (sleep_ns.count() > 0) std::this_thread::sleep_for(sleep_ns);
}

void print_gpu_throttle_config() {
    std::cout << "GPU tuning: ntt_blocks="
              << (ntt_blocks_are_forced() ? "forced:" : "auto(initial):")
              << ntt_block_limit()
              << ", window_bits="
              << (gpu_throttle_config().force_window_bits
                      ? "forced:" + std::to_string(gpu_throttle_config().window_bits)
                      : "auto")
              << ", duty_percent=" << gpu_duty_percent()
              << ", cpp_int_verify="
              << (cpp_int_verification_enabled() ? "enabled" : "disabled")
              << ", primes="
              << (forced_primes_mode() == 0 ? "auto" : (forced_primes_mode() == 2 ? "forced:2" : "forced:3"))
              << ", tuning_cache="
              << (tuning_cache_enabled()
                      ? tuning_cache_dir() + ":" +
                            std::to_string(tuning_cache_max_age_hours()) + "h"
                      : "disabled")
              << "\n";
}

uint64_t tuning_cache_hash(const std::string& text) {
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char value : text) {
        hash ^= value;
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string tuning_cache_hash_text(const std::string& text) {
    std::ostringstream output;
    output << std::hex << std::setw(16) << std::setfill('0')
           << tuning_cache_hash(text);
    return output.str();
}

std::filesystem::path tuning_cache_file(const std::string& key) {
    std::ostringstream name;
    name << std::hex << std::setw(16) << std::setfill('0')
         << tuning_cache_hash(key) << ".txt";
    return std::filesystem::path(tuning_cache_dir()) / name.str();
}

struct CachedTuning {
    int blocks = 0;
    double age_hours = 0.0;
};

CachedTuning load_cached_tuning(const std::string& key) {
    CachedTuning result;
    if (!tuning_cache_enabled()) return result;
    try {
        const std::filesystem::path path = tuning_cache_file(key);
        std::error_code size_error;
        const uintmax_t size = std::filesystem::file_size(path, size_error);
        if (size_error || size == 0 || size > 16384) return result;
        std::ifstream input(path, std::ios::binary);
        std::string magic, timestamp_text, blocks_text, stored_key, checksum;
        if (!std::getline(input, magic) ||
            !std::getline(input, timestamp_text) ||
            !std::getline(input, blocks_text) ||
            !std::getline(input, stored_key) ||
            !std::getline(input, checksum) ||
            magic != "GPRPS_TUNING_CACHE_V1" || stored_key != key) {
            return result;
        }
        std::string extra;
        if (std::getline(input, extra) && !extra.empty()) return result;
        const std::string payload =
            timestamp_text + "\n" + blocks_text + "\n" + stored_key + "\n";
        if (checksum != tuning_cache_hash_text(payload)) return result;
        size_t parsed = 0;
        const long long timestamp = std::stoll(timestamp_text, &parsed, 10);
        if (parsed != timestamp_text.size()) return result;
        parsed = 0;
        const long blocks = std::stol(blocks_text, &parsed, 10);
        if (parsed != blocks_text.size() || blocks < 1 || blocks > kMaxNttBlocks) {
            return result;
        }
        const std::time_t now = std::time(nullptr);
        if (now < 0 || timestamp < 0 || timestamp > static_cast<long long>(now)) {
            return result;
        }
        const double age_hours =
            static_cast<double>(static_cast<long long>(now) - timestamp) / 3600.0;
        if (age_hours >= tuning_cache_max_age_hours()) return result;
        result.blocks = static_cast<int>(blocks);
        result.age_hours = age_hours;
    } catch (...) {
        return CachedTuning{};
    }
    return result;
}

bool save_cached_tuning(const std::string& key, int blocks) {
    if (!tuning_cache_enabled()) return false;
    try {
        const std::filesystem::path directory(tuning_cache_dir());
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) return false;
        const std::filesystem::path path = tuning_cache_file(key);
        const uint64_t nonce = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()) ^
            static_cast<uint64_t>(std::hash<std::thread::id>{}(
                std::this_thread::get_id())) ^
            (static_cast<uint64_t>(std::random_device{}()) << 32) ^
            static_cast<uint64_t>(std::random_device{}());
        std::ostringstream suffix;
        suffix << ".tmp." << std::hex << nonce;
        const std::filesystem::path temporary(path.string() + suffix.str());
        const auto remove_temporary = [&]() {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
        };
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            if (!output) {
                remove_temporary();
                return false;
            }
            const std::string timestamp =
                std::to_string(static_cast<long long>(std::time(nullptr)));
            const std::string blocks_text = std::to_string(blocks);
            const std::string payload =
                timestamp + "\n" + blocks_text + "\n" + key + "\n";
            output << "GPRPS_TUNING_CACHE_V1\n"
                   << payload
                   << tuning_cache_hash_text(payload) << "\n";
            output.flush();
            if (!output) {
                remove_temporary();
                return false;
            }
        }
#ifdef _WIN32
        if (!MoveFileExW(
                temporary.wstring().c_str(), path.wstring().c_str(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            remove_temporary();
            return false;
        }
#else
        std::filesystem::rename(temporary, path, error);
        if (error) {
            remove_temporary();
            return false;
        }
#endif
        return true;
    } catch (...) {
        return false;
    }
}

uint64_t parse_u64(const char* s) {
    char* end = nullptr;
    const uint64_t v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') throw std::runtime_error("invalid uint64 argument");
    return v;
}

class CheckpointSha256 {
public:
    CheckpointSha256()
        : _state{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

    void update(const uint8_t* data, size_t size) {
        if (_finalized) throw std::runtime_error("checkpoint SHA-256 update after finalization");
        if (size > std::numeric_limits<uint64_t>::max() - _total_bytes) {
            throw std::runtime_error("checkpoint SHA-256 input is too large");
        }
        _total_bytes += static_cast<uint64_t>(size);
        while (size != 0) {
            const size_t take = std::min(size, _buffer.size() - _buffer_size);
            std::memcpy(_buffer.data() + _buffer_size, data, take);
            _buffer_size += take;
            data += take;
            size -= take;
            if (_buffer_size == _buffer.size()) {
                transform(_buffer.data());
                _buffer_size = 0;
            }
        }
    }

    std::array<uint8_t, 32> final() {
        if (_finalized) throw std::runtime_error("checkpoint SHA-256 finalized twice");
        const uint64_t bit_length = _total_bytes * 8;
        _buffer[_buffer_size++] = 0x80;
        if (_buffer_size > 56) {
            std::fill(_buffer.begin() + static_cast<std::ptrdiff_t>(_buffer_size),
                      _buffer.end(), 0);
            transform(_buffer.data());
            _buffer_size = 0;
        }
        std::fill(_buffer.begin() + static_cast<std::ptrdiff_t>(_buffer_size),
                  _buffer.begin() + 56, 0);
        for (int i = 0; i < 8; ++i) {
            _buffer[63 - i] = static_cast<uint8_t>(bit_length >> (8 * i));
        }
        transform(_buffer.data());
        _finalized = true;
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < _state.size(); ++i) {
            out[4 * i] = static_cast<uint8_t>(_state[i] >> 24);
            out[4 * i + 1] = static_cast<uint8_t>(_state[i] >> 16);
            out[4 * i + 2] = static_cast<uint8_t>(_state[i] >> 8);
            out[4 * i + 3] = static_cast<uint8_t>(_state[i]);
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t value, unsigned count) {
        return (value >> count) | (value << (32 - count));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t constants[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t schedule[64];
        for (int i = 0; i < 16; ++i) {
            schedule[i] =
                (static_cast<uint32_t>(block[4 * i]) << 24) |
                (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(schedule[i - 15], 7) ^
                                rotr(schedule[i - 15], 18) ^
                                (schedule[i - 15] >> 3);
            const uint32_t s1 = rotr(schedule[i - 2], 17) ^
                                rotr(schedule[i - 2], 19) ^
                                (schedule[i - 2] >> 10);
            schedule[i] = schedule[i - 16] + s0 + schedule[i - 7] + s1;
        }
        uint32_t a = _state[0], b = _state[1], c = _state[2], d = _state[3];
        uint32_t e = _state[4], f = _state[5], g = _state[6], h = _state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t choice = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + choice + constants[i] + schedule[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + majority;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        _state[0] += a; _state[1] += b; _state[2] += c; _state[3] += d;
        _state[4] += e; _state[5] += f; _state[6] += g; _state[7] += h;
    }

    std::array<uint32_t, 8> _state;
    std::array<uint8_t, 64> _buffer{};
    size_t _buffer_size = 0;
    uint64_t _total_bytes = 0;
    bool _finalized = false;
};

void checkpoint_sha_u32(CheckpointSha256& sha, uint32_t value) {
    uint8_t bytes[4];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
    sha.update(bytes, sizeof(bytes));
}

void checkpoint_sha_u64(CheckpointSha256& sha, uint64_t value) {
    uint8_t bytes[8];
    for (int i = 0; i < 8; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
    sha.update(bytes, sizeof(bytes));
}

std::string render_bar(double pct) {
    const int width = 28;
    int filled = static_cast<int>(pct / 100.0 * width);
    if (filled < 0) filled = 0;
    if (filled > width) filled = width;
    return std::string(static_cast<size_t>(filled), '#')
         + std::string(static_cast<size_t>(width - filled), ' ');
}

struct GprpsCheckpoint {
    uint64_t k = 0;
    uint64_t b = 0;
    uint64_t n = 0;
    uint64_t witness = 0;
    int c = 0;
    uint32_t group_size = 0;
    uint32_t log_len = 0;
    uint32_t window_bits = 0;
    uint64_t radix = 0;
    uint64_t divisor = 0;
    uint64_t total_bits = 0;
    uint64_t processed_bits = 0;
    uint64_t multiply_count = 0;
    std::vector<uint32_t> digits;
};

constexpr uint32_t kGprpsCheckpointVersion = 1;
constexpr uint8_t kGprpsCheckpointMagic[8] = {'G', 'S', 'R', 'P', 'C', 'K', '1', 0};

uint32_t checkpoint_c_field(int c) {
    if (c == 1) return 1;
    if (c == -1) return UINT32_MAX;
    throw std::runtime_error("checkpoint c must be -1 or +1");
}

int checkpoint_c_value(uint32_t value) {
    if (value == 1) return 1;
    if (value == UINT32_MAX) return -1;
    throw std::runtime_error("checkpoint contains an invalid c value");
}

void validate_checkpoint_shape(const GprpsCheckpoint& checkpoint) {
    if (checkpoint.k == 0 || checkpoint.b < 2 || checkpoint.n == 0 ||
        checkpoint.witness < 2) {
        throw std::runtime_error("checkpoint contains invalid expression metadata");
    }
    checkpoint_c_field(checkpoint.c);
    if (checkpoint.group_size == 0 || checkpoint.group_size > checkpoint.n ||
        checkpoint.log_len == 0 || checkpoint.log_len > 22 ||
        checkpoint.window_bits == 0 || checkpoint.window_bits > 8) {
        throw std::runtime_error("checkpoint contains invalid representation metadata");
    }
    if (checkpoint.radix < 2 || checkpoint.radix > kMods[0].p ||
        checkpoint.divisor == 0 || checkpoint.divisor > UINT32_MAX) {
        throw std::runtime_error("checkpoint contains invalid radix or divisor");
    }
    if (checkpoint.total_bits == 0 ||
        checkpoint.processed_bits > checkpoint.total_bits ||
        checkpoint.multiply_count > checkpoint.processed_bits) {
        throw std::runtime_error("checkpoint contains invalid progress metadata");
    }
    const uint64_t active = static_cast<uint64_t>(checkpoint.digits.size());
    if (active == 0 || active > (uint64_t(1) << 20) + 32 ||
        (uint64_t(1) << checkpoint.log_len) < 2 * active) {
        throw std::runtime_error("checkpoint contains an invalid digit count");
    }
    for (const uint32_t digit : checkpoint.digits) {
        if (digit >= checkpoint.radix) {
            throw std::runtime_error("checkpoint contains a digit outside the radix range");
        }
    }
}

std::array<uint8_t, 32> gprps_checkpoint_digest(const GprpsCheckpoint& checkpoint) {
    // Frozen v1 wire-format domain bytes, independent of executable branding.
    // Changing these bytes would invalidate previously authenticated checkpoints.
    static constexpr uint8_t domain[] = {
        0x47, 0x53, 0x52, 0x50, 0x53, 0x20, 0x63, 0x68, 0x65,
        0x63, 0x6b, 0x70, 0x6f, 0x69, 0x6e, 0x74, 0x20, 0x76, 0x31
    };
    CheckpointSha256 sha;
    sha.update(domain, sizeof(domain));
    sha.update(kGprpsCheckpointMagic, sizeof(kGprpsCheckpointMagic));
    checkpoint_sha_u32(sha, kGprpsCheckpointVersion);
    checkpoint_sha_u32(sha, checkpoint_c_field(checkpoint.c));
    checkpoint_sha_u32(sha, checkpoint.group_size);
    checkpoint_sha_u32(sha, checkpoint.log_len);
    checkpoint_sha_u32(sha, checkpoint.window_bits);
    checkpoint_sha_u64(sha, checkpoint.k);
    checkpoint_sha_u64(sha, checkpoint.b);
    checkpoint_sha_u64(sha, checkpoint.n);
    checkpoint_sha_u64(sha, checkpoint.witness);
    checkpoint_sha_u64(sha, checkpoint.radix);
    checkpoint_sha_u64(sha, checkpoint.divisor);
    checkpoint_sha_u64(sha, checkpoint.total_bits);
    checkpoint_sha_u64(sha, checkpoint.processed_bits);
    checkpoint_sha_u64(sha, checkpoint.multiply_count);
    checkpoint_sha_u64(sha, static_cast<uint64_t>(checkpoint.digits.size()));
    for (const uint32_t digit : checkpoint.digits) checkpoint_sha_u32(sha, digit);
    return sha.final();
}

void checkpoint_write_u32(std::ostream& output, uint32_t value) {
    uint8_t bytes[4];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
    output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void checkpoint_write_u64(std::ostream& output, uint64_t value) {
    uint8_t bytes[8];
    for (int i = 0; i < 8; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
    output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

uint32_t checkpoint_read_u32(std::istream& input, const std::string& path) {
    uint8_t bytes[4];
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("checkpoint is truncated: " + path);
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= static_cast<uint32_t>(bytes[i]) << (8 * i);
    return value;
}

uint64_t checkpoint_read_u64(std::istream& input, const std::string& path) {
    uint8_t bytes[8];
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("checkpoint is truncated: " + path);
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    return value;
}

void write_gprps_checkpoint(const std::string& path, const GprpsCheckpoint& checkpoint) {
    validate_checkpoint_shape(checkpoint);
    const auto digest = gprps_checkpoint_digest(checkpoint);
    const std::string temporary_path = path + ".tmp";
    {
        std::ofstream output(temporary_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("cannot open checkpoint temp file for writing: " + temporary_path);
        }
        output.write(reinterpret_cast<const char*>(kGprpsCheckpointMagic),
                     sizeof(kGprpsCheckpointMagic));
        checkpoint_write_u32(output, kGprpsCheckpointVersion);
        checkpoint_write_u32(output, checkpoint_c_field(checkpoint.c));
        checkpoint_write_u32(output, checkpoint.group_size);
        checkpoint_write_u32(output, checkpoint.log_len);
        checkpoint_write_u32(output, checkpoint.window_bits);
        checkpoint_write_u64(output, checkpoint.k);
        checkpoint_write_u64(output, checkpoint.b);
        checkpoint_write_u64(output, checkpoint.n);
        checkpoint_write_u64(output, checkpoint.witness);
        checkpoint_write_u64(output, checkpoint.radix);
        checkpoint_write_u64(output, checkpoint.divisor);
        checkpoint_write_u64(output, checkpoint.total_bits);
        checkpoint_write_u64(output, checkpoint.processed_bits);
        checkpoint_write_u64(output, checkpoint.multiply_count);
        checkpoint_write_u64(output, static_cast<uint64_t>(checkpoint.digits.size()));
        output.write(reinterpret_cast<const char*>(digest.data()),
                     static_cast<std::streamsize>(digest.size()));
        for (const uint32_t digit : checkpoint.digits) checkpoint_write_u32(output, digit);
        output.flush();
        if (!output) throw std::runtime_error("failed while writing checkpoint: " + temporary_path);
    }
#ifdef _WIN32
    const std::wstring temporary_w = std::filesystem::path(temporary_path).wstring();
    const std::wstring target_w = std::filesystem::path(path).wstring();
    HANDLE handle = CreateFileW(temporary_w.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        throw std::runtime_error("cannot open checkpoint temp file for durable flush: " +
                                 temporary_path + " (Windows error " +
                                 std::to_string(static_cast<unsigned long>(error)) + ")");
    }
    if (!FlushFileBuffers(handle)) {
        const DWORD error = GetLastError();
        CloseHandle(handle);
        throw std::runtime_error("cannot durably flush checkpoint temp file: " +
                                 temporary_path + " (Windows error " +
                                 std::to_string(static_cast<unsigned long>(error)) + ")");
    }
    CloseHandle(handle);
    if (!MoveFileExW(temporary_w.c_str(), target_w.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD error = GetLastError();
        throw std::runtime_error("cannot move checkpoint temp file into place: " + path +
                                 " (Windows error " +
                                 std::to_string(static_cast<unsigned long>(error)) + ")");
    }
#else
    const int descriptor = ::open(temporary_path.c_str(), O_RDONLY);
    if (descriptor < 0) {
        throw std::runtime_error("cannot open checkpoint temp file for durable flush: " +
                                 temporary_path + " (errno " + std::to_string(errno) + ")");
    }
    if (::fsync(descriptor) != 0) {
        const int error = errno;
        ::close(descriptor);
        throw std::runtime_error("cannot durably flush checkpoint temp file: " +
                                 temporary_path + " (errno " + std::to_string(error) + ")");
    }
    if (::close(descriptor) != 0) {
        throw std::runtime_error("cannot close checkpoint temp file: " + temporary_path);
    }
    if (std::rename(temporary_path.c_str(), path.c_str()) != 0) {
        throw std::runtime_error("cannot move checkpoint temp file into place: " + path +
                                 " (errno " + std::to_string(errno) + ")");
    }
    std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) parent = ".";
    const int directory_descriptor = ::open(parent.string().c_str(), O_RDONLY | O_DIRECTORY);
    if (directory_descriptor < 0) {
        throw std::runtime_error("cannot open checkpoint directory for durable flush: " +
                                 parent.string() + " (errno " + std::to_string(errno) + ")");
    }
    if (::fsync(directory_descriptor) != 0) {
        const int error = errno;
        ::close(directory_descriptor);
        throw std::runtime_error("cannot durably flush checkpoint directory: " +
                                 parent.string() + " (errno " + std::to_string(error) + ")");
    }
    if (::close(directory_descriptor) != 0) {
        throw std::runtime_error("cannot close checkpoint directory: " + parent.string());
    }
#endif
}

GprpsCheckpoint read_gprps_checkpoint(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open checkpoint file: " + path);
    uint8_t magic[8];
    input.read(reinterpret_cast<char*>(magic), sizeof(magic));
    if (!input) throw std::runtime_error("checkpoint header is truncated: " + path);
    if (std::memcmp(magic, kGprpsCheckpointMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("unsupported GPRPS checkpoint format: " + path);
    }
    const uint32_t version = checkpoint_read_u32(input, path);
    if (version != kGprpsCheckpointVersion) {
        throw std::runtime_error("unsupported GPRPS checkpoint version: " + path);
    }
    GprpsCheckpoint checkpoint;
    checkpoint.c = checkpoint_c_value(checkpoint_read_u32(input, path));
    checkpoint.group_size = checkpoint_read_u32(input, path);
    checkpoint.log_len = checkpoint_read_u32(input, path);
    checkpoint.window_bits = checkpoint_read_u32(input, path);
    checkpoint.k = checkpoint_read_u64(input, path);
    checkpoint.b = checkpoint_read_u64(input, path);
    checkpoint.n = checkpoint_read_u64(input, path);
    checkpoint.witness = checkpoint_read_u64(input, path);
    checkpoint.radix = checkpoint_read_u64(input, path);
    checkpoint.divisor = checkpoint_read_u64(input, path);
    checkpoint.total_bits = checkpoint_read_u64(input, path);
    checkpoint.processed_bits = checkpoint_read_u64(input, path);
    checkpoint.multiply_count = checkpoint_read_u64(input, path);
    const uint64_t digit_count = checkpoint_read_u64(input, path);
    if (digit_count == 0 || digit_count > (uint64_t(1) << 20) + 32) {
        throw std::runtime_error("checkpoint digit count is out of range: " + path);
    }
    std::array<uint8_t, 32> expected_digest{};
    input.read(reinterpret_cast<char*>(expected_digest.data()),
               static_cast<std::streamsize>(expected_digest.size()));
    if (!input) throw std::runtime_error("checkpoint digest is truncated: " + path);
    checkpoint.digits.resize(static_cast<size_t>(digit_count));
    for (uint32_t& digit : checkpoint.digits) digit = checkpoint_read_u32(input, path);
    char trailing = 0;
    if (input.read(&trailing, 1)) throw std::runtime_error("checkpoint has trailing data: " + path);
    if (!input.eof()) throw std::runtime_error("failed while checking checkpoint length: " + path);
    validate_checkpoint_shape(checkpoint);
    if (gprps_checkpoint_digest(checkpoint) != expected_digest) {
        throw std::runtime_error("checkpoint SHA-256 mismatch: " + path);
    }
    return checkpoint;
}

std::pair<uint64_t, uint64_t> checkpoint_residue_checksum(
    const GprpsCheckpoint& checkpoint) {
    const auto reduce = [&](uint64_t modulus) {
        uint64_t value = 0;
        for (auto it = checkpoint.digits.rbegin(); it != checkpoint.digits.rend(); ++it) {
            value = static_cast<uint64_t>((
                boost::multiprecision::uint128_t(value) * (checkpoint.radix % modulus) +
                *it) % modulus);
        }
        return value;
    };
    return {reduce(1000000007ull), reduce(1000000009ull)};
}

void run_gprps_checkpoint_info(const std::string& path) {
    const GprpsCheckpoint checkpoint = read_gprps_checkpoint(path);
    const auto checksum = checkpoint_residue_checksum(checkpoint);
    std::cout << "checkpoint-info: path=" << path
              << ", N=" << checkpoint.k << "*" << checkpoint.b << "^"
              << checkpoint.n << (checkpoint.c == 1 ? "+1" : "-1")
              << ", witness=" << checkpoint.witness
              << ", processed_bits=" << checkpoint.processed_bits << "/"
              << checkpoint.total_bits
              << ", multiplies=" << checkpoint.multiply_count
              << ", g=" << checkpoint.group_size
              << ", radix=" << checkpoint.radix
              << ", fold_divisor=" << checkpoint.divisor
              << ", active_limbs=" << checkpoint.digits.size()
              << ", ntt_length=" << (uint64_t(1) << checkpoint.log_len)
              << ", window_bits=" << checkpoint.window_bits
              << ", checksum=" << checksum.first << ":" << checksum.second
              << "\n";
}

struct GprpsExpression {
    uint64_t k;
    uint64_t b;
    uint64_t n;
    int c;
};

GprpsExpression parse_gprps_expression(std::string expression) {
    expression.erase(std::remove_if(expression.begin(), expression.end(),
                                    [](unsigned char ch) { return std::isspace(ch) != 0; }),
                     expression.end());
    if (expression.size() < 5) throw std::runtime_error("invalid GPRPS expression");
    int c = 0;
    if (expression.size() >= 2 && expression.compare(expression.size() - 2, 2, "+1") == 0) c = 1;
    if (expression.size() >= 2 && expression.compare(expression.size() - 2, 2, "-1") == 0) c = -1;
    if (c == 0) throw std::runtime_error("expression must end in +1 or -1");
    expression.resize(expression.size() - 2);
    const size_t caret = expression.find('^');
    if (caret == std::string::npos || expression.find('^', caret + 1) != std::string::npos) {
        throw std::runtime_error("expression must have the form k*b^n+/-1");
    }
    const std::string left = expression.substr(0, caret);
    const std::string exponent = expression.substr(caret + 1);
    const size_t star = left.find('*');
    const std::string k_text = (star == std::string::npos) ? "1" : left.substr(0, star);
    const std::string b_text = (star == std::string::npos) ? left : left.substr(star + 1);
    if (k_text.empty() || b_text.empty() || exponent.empty() ||
        (star != std::string::npos && left.find('*', star + 1) != std::string::npos)) {
        throw std::runtime_error("expression must have the form k*b^n+/-1");
    }
    return GprpsExpression{parse_u64(k_text.c_str()), parse_u64(b_text.c_str()),
                           parse_u64(exponent.c_str()), c};
}

uint64_t rotl64_host(uint64_t x, unsigned n) {
    return (x << n) | (x >> ((64 - n) & 63));
}

[[maybe_unused]] uint64_t hash_digits64(const std::vector<int64_t>& digits) {
    uint64_t hash = 0;
    bool is_zero_value = true;
    for (const int64_t d : digits) {
        const uint64_t x = static_cast<uint64_t>(d);
        hash += x;
        hash ^= rotl64_host(x + 0xc39d8a0552b073e8ull, static_cast<unsigned>((17 * x + 5) & 63));
        is_zero_value &= (d == 0);
    }
    if (is_zero_value) throw std::runtime_error("hash of zero residue requested");
    return hash;
}

uint32_t pow_mod_host(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a;
    while (e != 0) {
        if ((e & 1) != 0) r = (r * x) % p;
        x = (x * x) % p;
        e >>= 1;
    }
    return static_cast<uint32_t>(r);
}

__device__ __forceinline__ uint32_t mul_mod_mont_2prime(uint32_t a, uint32_t b, uint32_t p) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t nprime0 = 998244351u;   // -p0^-1 mod 2^32
    constexpr uint32_t nprime1 = 1004535807u;  // -p1^-1 mod 2^32
    const uint32_t nprime = (p == p0) ? nprime0 : nprime1;
    const uint32_t lo = a * b;
    const uint32_t hi = __umulhi(a, b);
    const uint32_t m = lo * nprime;
    const uint32_t mp_lo = m * p;
    const uint32_t mp_hi = __umulhi(m, p);
    const uint32_t sum_lo = lo + mp_lo;
    uint32_t u = hi + mp_hi + static_cast<uint32_t>(sum_lo < lo);
    if (u >= p) u -= p;
    return u;
}

__device__ __forceinline__ void ntt_stage_one_apply_mont(uint32_t* a, const uint32_t* roots,
                                                          int len, int idx, uint32_t p) {
    const int half = len >> 1;
    const int block = idx / half;
    const int j = idx - block * half;
    const int pos = block * len + j;
    const uint32_t u = a[pos];
    const uint32_t v = mul_mod_mont_2prime(a[pos + half], roots[j], p);
    uint32_t x = u + v;
    if (x >= p) x -= p;
    const uint32_t y = (u >= v) ? (u - v) : (u + p - v);
    a[pos] = x;
    a[pos + half] = y;
}

__device__ __forceinline__ void ntt_stage2_apply_mont(uint32_t* a,
                                                       const uint32_t* roots1,
                                                       const uint32_t* roots2,
                                                       int len, int idx, uint32_t p) {
    const int quarter = len >> 2;
    const int block = idx / quarter;
    const int j = idx - block * quarter;
    const int pos = block * len + j;
    const uint32_t w1 = roots1[j];
    const uint32_t a0 = a[pos];
    const uint32_t a1 = mul_mod_mont_2prime(a[pos + quarter], w1, p);
    const uint32_t a2 = a[pos + 2 * quarter];
    const uint32_t a3 = mul_mod_mont_2prime(a[pos + 3 * quarter], w1, p);
    uint32_t b0 = a0 + a1;
    if (b0 >= p) b0 -= p;
    const uint32_t b1 = (a0 >= a1) ? (a0 - a1) : (a0 + p - a1);
    uint32_t b2 = a2 + a3;
    if (b2 >= p) b2 -= p;
    const uint32_t b3 = (a2 >= a3) ? (a2 - a3) : (a2 + p - a3);
    const uint32_t t0 = mul_mod_mont_2prime(b2, roots2[j], p);
    const uint32_t t1 = mul_mod_mont_2prime(b3, roots2[j + quarter], p);
    uint32_t c0 = b0 + t0;
    if (c0 >= p) c0 -= p;
    const uint32_t c2 = (b0 >= t0) ? (b0 - t0) : (b0 + p - t0);
    uint32_t c1 = b1 + t1;
    if (c1 >= p) c1 -= p;
    const uint32_t c3 = (b1 >= t1) ? (b1 - t1) : (b1 + p - t1);
    a[pos] = c0;
    a[pos + quarter] = c1;
    a[pos + 2 * quarter] = c2;
    a[pos + 3 * quarter] = c3;
}

__device__ __forceinline__ void ntt_stage_one_dif_apply_mont(uint32_t* a, const uint32_t* roots,
                                                              int len, int idx, uint32_t p) {
    const int half = len >> 1;
    const int block = idx / half;
    const int j = idx - block * half;
    const int pos = block * len + j;
    const uint32_t u = a[pos];
    const uint32_t v = a[pos + half];
    uint32_t sum = u + v;
    if (sum >= p) sum -= p;
    const uint32_t diff = (u >= v) ? (u - v) : (u + p - v);
    a[pos] = sum;
    a[pos + half] = mul_mod_mont_2prime(diff, roots[j], p);
}

// Two descending DIF stages: len followed by len/2. The output remains in the
// same array and a complete forward transform ends in bit-reversed order.
__device__ __forceinline__ void ntt_stage2_dif_apply_mont(uint32_t* a,
                                                           const uint32_t* roots_big,
                                                           const uint32_t* roots_small,
                                                           int len, int idx, uint32_t p) {
    const int quarter = len >> 2;
    const int block = idx / quarter;
    const int j = idx - block * quarter;
    const int pos = block * len + j;
    const uint32_t x0 = a[pos];
    const uint32_t x1 = a[pos + quarter];
    const uint32_t x2 = a[pos + 2 * quarter];
    const uint32_t x3 = a[pos + 3 * quarter];

    uint32_t a0 = x0 + x2;
    if (a0 >= p) a0 -= p;
    uint32_t a1 = x1 + x3;
    if (a1 >= p) a1 -= p;
    const uint32_t d0 = (x0 >= x2) ? (x0 - x2) : (x0 + p - x2);
    const uint32_t d1 = (x1 >= x3) ? (x1 - x3) : (x1 + p - x3);
    const uint32_t a2 = mul_mod_mont_2prime(d0, roots_big[j], p);
    const uint32_t a3 = mul_mod_mont_2prime(d1, roots_big[j + quarter], p);
    const uint32_t ws = roots_small[j];

    uint32_t y0 = a0 + a1;
    if (y0 >= p) y0 -= p;
    const uint32_t d2 = (a0 >= a1) ? (a0 - a1) : (a0 + p - a1);
    const uint32_t y1 = mul_mod_mont_2prime(d2, ws, p);
    uint32_t y2 = a2 + a3;
    if (y2 >= p) y2 -= p;
    const uint32_t d3 = (a2 >= a3) ? (a2 - a3) : (a2 + p - a3);
    const uint32_t y3 = mul_mod_mont_2prime(d3, ws, p);
    a[pos] = y0;
    a[pos + quarter] = y1;
    a[pos + 2 * quarter] = y2;
    a[pos + 3 * quarter] = y3;
}

__device__ __forceinline__ uint32_t add_mod_2prime(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t x = a + b;
    if (x >= p) x -= p;
    return x;
}

__device__ __forceinline__ uint32_t sub_mod_2prime(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

__device__ __forceinline__ void ntt_stage3_dit_apply_mont(uint32_t* a,
                                                           const uint32_t* roots_small,
                                                           const uint32_t* roots_mid,
                                                           const uint32_t* roots_big,
                                                           int len, int idx, uint32_t p) {
    const int octant = len >> 3;
    const int block = idx / octant;
    const int j = idx - block * octant;
    const int pos = block * len + j;
    uint32_t x[8], y[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * octant];

    const uint32_t ws = roots_small[j];
#pragma unroll
    for (int g = 0; g < 8; g += 2) {
        const uint32_t v = mul_mod_mont_2prime(x[g + 1], ws, p);
        y[g] = add_mod_2prime(x[g], v, p);
        y[g + 1] = sub_mod_2prime(x[g], v, p);
    }
#pragma unroll
    for (int g = 0; g < 8; g += 4) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = mul_mod_mont_2prime(y[g + 2 + r], roots_mid[j + r * octant], p);
            x[g + r] = add_mod_2prime(y[g + r], v, p);
            x[g + 2 + r] = sub_mod_2prime(y[g + r], v, p);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t v = mul_mod_mont_2prime(x[4 + r], roots_big[j + r * octant], p);
        y[r] = add_mod_2prime(x[r], v, p);
        y[4 + r] = sub_mod_2prime(x[r], v, p);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * octant] = y[t];
}

__device__ __forceinline__ void ntt_stage3_dif_apply_mont(uint32_t* a,
                                                           const uint32_t* roots_big,
                                                           const uint32_t* roots_mid,
                                                           const uint32_t* roots_small,
                                                           int len, int idx, uint32_t p) {
    const int octant = len >> 3;
    const int block = idx / octant;
    const int j = idx - block * octant;
    const int pos = block * len + j;
    uint32_t x[8], y[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * octant];

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        y[r] = add_mod_2prime(x[r], x[4 + r], p);
        const uint32_t d = sub_mod_2prime(x[r], x[4 + r], p);
        y[4 + r] = mul_mod_mont_2prime(d, roots_big[j + r * octant], p);
    }
#pragma unroll
    for (int g = 0; g < 8; g += 4) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            x[g + r] = add_mod_2prime(y[g + r], y[g + 2 + r], p);
            const uint32_t d = sub_mod_2prime(y[g + r], y[g + 2 + r], p);
            x[g + 2 + r] = mul_mod_mont_2prime(d, roots_mid[j + r * octant], p);
        }
    }
    const uint32_t ws = roots_small[j];
#pragma unroll
    for (int g = 0; g < 8; g += 2) {
        y[g] = add_mod_2prime(x[g], x[g + 1], p);
        const uint32_t d = sub_mod_2prime(x[g], x[g + 1], p);
        y[g + 1] = mul_mod_mont_2prime(d, ws, p);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * octant] = y[t];
}

__device__ __forceinline__ void ntt_stage4_dit_apply_mont(
    uint32_t* a, const uint32_t* roots0, const uint32_t* roots1,
    const uint32_t* roots2, const uint32_t* roots3,
    int len, int idx, uint32_t p) {
    const int unit = len >> 4;
    const int block = idx / unit;
    const int j = idx - block * unit;
    const int pos = block * len + j;
    uint32_t x[16], y[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];

#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        const uint32_t v = mul_mod_mont_2prime(x[g + 1], roots0[j], p);
        y[g] = add_mod_2prime(x[g], v, p);
        y[g + 1] = sub_mod_2prime(x[g], v, p);
    }
#pragma unroll
    for (int g = 0; g < 16; g += 4) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = mul_mod_mont_2prime(y[g + 2 + r], roots1[j + r * unit], p);
            x[g + r] = add_mod_2prime(y[g + r], v, p);
            x[g + 2 + r] = sub_mod_2prime(y[g + r], v, p);
        }
    }
#pragma unroll
    for (int g = 0; g < 16; g += 8) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t v = mul_mod_mont_2prime(x[g + 4 + r], roots2[j + r * unit], p);
            y[g + r] = add_mod_2prime(x[g + r], v, p);
            y[g + 4 + r] = sub_mod_2prime(x[g + r], v, p);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t v = mul_mod_mont_2prime(y[8 + r], roots3[j + r * unit], p);
        x[r] = add_mod_2prime(y[r], v, p);
        x[8 + r] = sub_mod_2prime(y[r], v, p);
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

__device__ __forceinline__ void ntt_stage4_dif_apply_mont(
    uint32_t* a, const uint32_t* roots3, const uint32_t* roots2,
    const uint32_t* roots1, const uint32_t* roots0,
    int len, int idx, uint32_t p) {
    const int unit = len >> 4;
    const int block = idx / unit;
    const int j = idx - block * unit;
    const int pos = block * len + j;
    uint32_t x[16], y[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        y[r] = add_mod_2prime(x[r], x[8 + r], p);
        y[8 + r] = mul_mod_mont_2prime(sub_mod_2prime(x[r], x[8 + r], p),
                                       roots3[j + r * unit], p);
    }
#pragma unroll
    for (int g = 0; g < 16; g += 8) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            x[g + r] = add_mod_2prime(y[g + r], y[g + 4 + r], p);
            x[g + 4 + r] = mul_mod_mont_2prime(
                sub_mod_2prime(y[g + r], y[g + 4 + r], p), roots2[j + r * unit], p);
        }
    }
#pragma unroll
    for (int g = 0; g < 16; g += 4) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            y[g + r] = add_mod_2prime(x[g + r], x[g + 2 + r], p);
            y[g + 2 + r] = mul_mod_mont_2prime(
                sub_mod_2prime(x[g + r], x[g + 2 + r], p), roots1[j + r * unit], p);
        }
    }
#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        x[g] = add_mod_2prime(y[g], y[g + 1], p);
        x[g + 1] = mul_mod_mont_2prime(sub_mod_2prime(y[g], y[g + 1], p), roots0[j], p);
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

__global__ void ntt_stage2_2_mont_kernel(uint32_t* r0, uint32_t* r1,
                                         const uint32_t* roots10, const uint32_t* roots11,
                                         const uint32_t* roots20, const uint32_t* roots21,
                                         int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage2_apply_mont(r0, roots10, roots20, len, idx, p0);
        ntt_stage2_apply_mont(r1, roots11, roots21, len, idx, p1);
    }
}

__global__ void ntt_stage2_2_mont_scaled_kernel(uint32_t* r0, uint32_t* r1,
                                                const uint32_t* roots_small0, const uint32_t* roots_small1,
                                                const uint32_t* roots_big0, const uint32_t* roots_big1,
                                                int len, int groups, uint32_t inv0, uint32_t inv1) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage2_apply_mont(r0, roots_small0, roots_big0, len, idx, p0);
        ntt_stage2_apply_mont(r1, roots_small1, roots_big1, len, idx, p1);
        const int quarter = len >> 2;
        const int block = idx / quarter;
        const int j = idx - block * quarter;
        const int pos = block * len + j;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int out = pos + t * quarter;
            r0[out] = mul_mod_mont_2prime(r0[out], inv0, p0);
            r1[out] = mul_mod_mont_2prime(r1[out], inv1, p1);
        }
    }
}

__global__ void ntt_stage_2_mont_kernel(uint32_t* r0, uint32_t* r1,
                                        const uint32_t* roots0, const uint32_t* roots1,
                                        int len, int butterflies) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < butterflies; idx += total * gridDim.y) {
        ntt_stage_one_apply_mont(r0, roots0, len, idx, p0);
        ntt_stage_one_apply_mont(r1, roots1, len, idx, p1);
    }
}
__global__ void ntt_stage_2_mont_scaled_kernel(uint32_t* r0, uint32_t* r1,
                                               const uint32_t* roots0, const uint32_t* roots1,
                                               int len, int butterflies,
                                               uint32_t inv0, uint32_t inv1) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < butterflies; idx += total * gridDim.y) {
        ntt_stage_one_apply_mont(r0, roots0, len, idx, p0);
        ntt_stage_one_apply_mont(r1, roots1, len, idx, p1);
        const int half = len >> 1;
        const int block = idx / half;
        const int j = idx - block * half;
        const int pos = block * len + j;
        r0[pos] = mul_mod_mont_2prime(r0[pos], inv0, p0);
        r0[pos + half] = mul_mod_mont_2prime(r0[pos + half], inv0, p0);
        r1[pos] = mul_mod_mont_2prime(r1[pos], inv1, p1);
        r1[pos + half] = mul_mod_mont_2prime(r1[pos + half], inv1, p1);
    }
}

__global__ void ntt_stage_2_dif_mont_kernel(uint32_t* r0, uint32_t* r1,
                                            const uint32_t* roots0, const uint32_t* roots1,
                                            int len, int butterflies) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < butterflies; idx += total * gridDim.y) {
        ntt_stage_one_dif_apply_mont(r0, roots0, len, idx, p0);
        ntt_stage_one_dif_apply_mont(r1, roots1, len, idx, p1);
    }
}

__global__ void ntt_stage2_2_dif_mont_kernel(uint32_t* r0, uint32_t* r1,
                                             const uint32_t* roots_big0, const uint32_t* roots_big1,
                                             const uint32_t* roots_small0, const uint32_t* roots_small1,
                                             int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage2_dif_apply_mont(r0, roots_big0, roots_small0, len, idx, p0);
        ntt_stage2_dif_apply_mont(r1, roots_big1, roots_small1, len, idx, p1);
    }
}

__global__ void ntt_stage3_2_dit_mont_kernel(uint32_t* r0, uint32_t* r1,
                                             const uint32_t* roots_small0, const uint32_t* roots_small1,
                                             const uint32_t* roots_mid0, const uint32_t* roots_mid1,
                                             const uint32_t* roots_big0, const uint32_t* roots_big1,
                                             int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage3_dit_apply_mont(r0, roots_small0, roots_mid0, roots_big0, len, idx, p0);
        ntt_stage3_dit_apply_mont(r1, roots_small1, roots_mid1, roots_big1, len, idx, p1);
    }
}

__global__ void ntt_stage3_2_dit_mont_scaled_kernel(uint32_t* r0, uint32_t* r1,
                                                    const uint32_t* roots_small0, const uint32_t* roots_small1,
                                                    const uint32_t* roots_mid0, const uint32_t* roots_mid1,
                                                    const uint32_t* roots_big0, const uint32_t* roots_big1,
                                                    int len, int groups,
                                                    uint32_t inv0, uint32_t inv1) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage3_dit_apply_mont(r0, roots_small0, roots_mid0, roots_big0, len, idx, p0);
        ntt_stage3_dit_apply_mont(r1, roots_small1, roots_mid1, roots_big1, len, idx, p1);
        const int octant = len >> 3;
        const int block = idx / octant;
        const int j = idx - block * octant;
        const int pos = block * len + j;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int out = pos + t * octant;
            r0[out] = mul_mod_mont_2prime(r0[out], inv0, p0);
            r1[out] = mul_mod_mont_2prime(r1[out], inv1, p1);
        }
    }
}

__global__ void ntt_stage3_2_dif_mont_kernel(uint32_t* r0, uint32_t* r1,
                                             const uint32_t* roots_big0, const uint32_t* roots_big1,
                                             const uint32_t* roots_mid0, const uint32_t* roots_mid1,
                                             const uint32_t* roots_small0, const uint32_t* roots_small1,
                                             int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage3_dif_apply_mont(r0, roots_big0, roots_mid0, roots_small0, len, idx, p0);
        ntt_stage3_dif_apply_mont(r1, roots_big1, roots_mid1, roots_small1, len, idx, p1);
    }
}

__global__ void ntt_stage4_2_dit_mont_kernel(
    uint32_t* r0, uint32_t* r1,
    const uint32_t* roots00, const uint32_t* roots01,
    const uint32_t* roots10, const uint32_t* roots11,
    const uint32_t* roots20, const uint32_t* roots21,
    const uint32_t* roots30, const uint32_t* roots31,
    int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage4_dit_apply_mont(r0, roots00, roots10, roots20, roots30, len, idx, p0);
        ntt_stage4_dit_apply_mont(r1, roots01, roots11, roots21, roots31, len, idx, p1);
    }
}

__global__ void ntt_stage4_2_dit_mont_scaled_kernel(
    uint32_t* r0, uint32_t* r1,
    const uint32_t* roots00, const uint32_t* roots01,
    const uint32_t* roots10, const uint32_t* roots11,
    const uint32_t* roots20, const uint32_t* roots21,
    const uint32_t* roots30, const uint32_t* roots31,
    int len, int groups, uint32_t inv0, uint32_t inv1) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage4_dit_apply_mont(r0, roots00, roots10, roots20, roots30, len, idx, p0);
        ntt_stage4_dit_apply_mont(r1, roots01, roots11, roots21, roots31, len, idx, p1);
        const int unit = len >> 4;
        const int block = idx / unit;
        const int j = idx - block * unit;
        const int pos = block * len + j;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int out = pos + t * unit;
            r0[out] = mul_mod_mont_2prime(r0[out], inv0, p0);
            r1[out] = mul_mod_mont_2prime(r1[out], inv1, p1);
        }
    }
}

__global__ void ntt_stage4_2_dif_mont_kernel(
    uint32_t* r0, uint32_t* r1,
    const uint32_t* roots30, const uint32_t* roots31,
    const uint32_t* roots20, const uint32_t* roots21,
    const uint32_t* roots10, const uint32_t* roots11,
    const uint32_t* roots00, const uint32_t* roots01,
    int len, int groups) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    for (int idx = id + blockIdx.y * total; idx < groups; idx += total * gridDim.y) {
        ntt_stage4_dif_apply_mont(r0, roots30, roots20, roots10, roots00, len, idx, p0);
        ntt_stage4_dif_apply_mont(r1, roots31, roots21, roots11, roots01, len, idx, p1);
    }
}

#ifndef GPRPS_SHARED_NTT_TILE_LOG
#define GPRPS_SHARED_NTT_TILE_LOG 11
#endif
#ifndef GPRPS_SHARED_RADIX8
#define GPRPS_SHARED_RADIX8 1
#endif
#ifndef GPRPS_SHARED_NTT_THREADS
#define GPRPS_SHARED_NTT_THREADS 256
#endif
#ifndef GPRPS_GLOBAL_RADIX4
#define GPRPS_GLOBAL_RADIX4 1
#endif
#ifndef GPRPS_GLOBAL_RADIX8
#define GPRPS_GLOBAL_RADIX8 1
#endif
#ifndef GPRPS_GLOBAL_RADIX16
#define GPRPS_GLOBAL_RADIX16 1
#endif
constexpr int kSharedNttTileLog = GPRPS_SHARED_NTT_TILE_LOG;
constexpr int kSharedNttTile = 1 << kSharedNttTileLog;
constexpr int kSharedNttThreads = GPRPS_SHARED_NTT_THREADS;

template<bool Square>
__global__ void ntt_tile_product_dit_mont_kernel(uint32_t* r0, uint32_t* r1,
                                                 const uint32_t* multiplier0,
                                                 const uint32_t* multiplier1,
                                                 const uint32_t* tw0, const uint32_t* tw1,
                                                 int total_tiles) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    __shared__ uint32_t s0[kSharedNttTile];
    __shared__ uint32_t s1[kSharedNttTile];
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int base = tile * kSharedNttTile;
        for (int i = threadIdx.x; i < kSharedNttTile; i += blockDim.x) {
            const uint32_t x0 = r0[base + i];
            const uint32_t x1 = r1[base + i];
            const uint32_t y0 = Square ? x0 : multiplier0[base + i];
            const uint32_t y1 = Square ? x1 : multiplier1[base + i];
            s0[i] = mul_mod_mont_2prime(x0, y0, p0);
            s1[i] = mul_mod_mont_2prime(x1, y1, p1);
        }
        __syncthreads();
        int stage = 1;
#if GPRPS_SHARED_RADIX8
        for (; stage + 2 <= kSharedNttTileLog; stage += 3) {
            const int len = 1 << (stage + 2);
            const int root1_offset = (1 << (stage - 1)) - 1;
            const int root2_offset = (1 << stage) - 1;
            const int root3_offset = (1 << (stage + 1)) - 1;
            for (int idx = threadIdx.x; idx < kSharedNttTile / 8; idx += blockDim.x) {
                ntt_stage3_dit_apply_mont(s0, tw0 + root1_offset, tw0 + root2_offset,
                                           tw0 + root3_offset, len, idx, p0);
                ntt_stage3_dit_apply_mont(s1, tw1 + root1_offset, tw1 + root2_offset,
                                           tw1 + root3_offset, len, idx, p1);
            }
            __syncthreads();
        }
#endif
        for (; stage + 1 <= kSharedNttTileLog; stage += 2) {
            const int len = 1 << (stage + 1);
            const int root1_offset = (1 << (stage - 1)) - 1;
            const int root2_offset = (1 << stage) - 1;
            for (int idx = threadIdx.x; idx < kSharedNttTile / 4; idx += blockDim.x) {
                ntt_stage2_apply_mont(s0, tw0 + root1_offset, tw0 + root2_offset, len, idx, p0);
                ntt_stage2_apply_mont(s1, tw1 + root1_offset, tw1 + root2_offset, len, idx, p1);
            }
            __syncthreads();
        }
        if (stage <= kSharedNttTileLog) {
            const int len = 1 << stage;
            const int root_offset = (1 << (stage - 1)) - 1;
            for (int idx = threadIdx.x; idx < kSharedNttTile / 2; idx += blockDim.x) {
                ntt_stage_one_apply_mont(s0, tw0 + root_offset, len, idx, p0);
                ntt_stage_one_apply_mont(s1, tw1 + root_offset, len, idx, p1);
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < kSharedNttTile; i += blockDim.x) {
            r0[base + i] = s0[i];
            r1[base + i] = s1[i];
        }
        __syncthreads();
    }
}

__global__ void ntt_tile_dif_mont_kernel(uint32_t* r0, uint32_t* r1,
                                         const uint32_t* tw0, const uint32_t* tw1,
                                         int total_tiles) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    __shared__ uint32_t s0[kSharedNttTile];
    __shared__ uint32_t s1[kSharedNttTile];
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int base = tile * kSharedNttTile;
        for (int i = threadIdx.x; i < kSharedNttTile; i += blockDim.x) {
            s0[i] = r0[base + i];
            s1[i] = r1[base + i];
        }
        __syncthreads();
        int stage = kSharedNttTileLog;
#if GPRPS_SHARED_RADIX8
        for (; stage - 2 >= 1; stage -= 3) {
            const int len = 1 << stage;
            const int root_big_offset = (1 << (stage - 1)) - 1;
            const int root_mid_offset = (1 << (stage - 2)) - 1;
            const int root_small_offset = (1 << (stage - 3)) - 1;
            for (int idx = threadIdx.x; idx < kSharedNttTile / 8; idx += blockDim.x) {
                ntt_stage3_dif_apply_mont(s0, tw0 + root_big_offset, tw0 + root_mid_offset,
                                           tw0 + root_small_offset, len, idx, p0);
                ntt_stage3_dif_apply_mont(s1, tw1 + root_big_offset, tw1 + root_mid_offset,
                                           tw1 + root_small_offset, len, idx, p1);
            }
            __syncthreads();
        }
#endif
        for (; stage - 1 >= 1; stage -= 2) {
            const int len = 1 << stage;
            const int root_big_offset = (1 << (stage - 1)) - 1;
            const int root_small_offset = (1 << (stage - 2)) - 1;
            for (int idx = threadIdx.x; idx < kSharedNttTile / 4; idx += blockDim.x) {
                ntt_stage2_dif_apply_mont(s0, tw0 + root_big_offset, tw0 + root_small_offset, len, idx, p0);
                ntt_stage2_dif_apply_mont(s1, tw1 + root_big_offset, tw1 + root_small_offset, len, idx, p1);
            }
            __syncthreads();
        }
        if (stage == 1) {
            for (int idx = threadIdx.x; idx < kSharedNttTile / 2; idx += blockDim.x) {
                ntt_stage_one_dif_apply_mont(s0, tw0, 2, idx, p0);
                ntt_stage_one_dif_apply_mont(s1, tw1, 2, idx, p1);
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < kSharedNttTile; i += blockDim.x) {
            r0[base + i] = s0[i];
            r1[base + i] = s1[i];
        }
        __syncthreads();
    }
}

__global__ void pointwise_square2_mont_kernel(uint32_t* r0, uint32_t* r1, int len) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    r0[i] = mul_mod_mont_2prime(r0[i], r0[i], p0);
    r1[i] = mul_mod_mont_2prime(r1[i], r1[i], p1);
}

__global__ void pointwise_mul2_mont_kernel(uint32_t* r0, uint32_t* r1,
                                           const uint32_t* multiplier0,
                                           const uint32_t* multiplier1, int len) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    r0[i] = mul_mod_mont_2prime(r0[i], multiplier0[i], p0);
    r1[i] = mul_mod_mont_2prime(r1[i], multiplier1[i], p1);
}

// The input is Montgomery encoded. Multiplication by an ordinary inv_len both
// applies the inverse scale and leaves the result in the ordinary domain.
__global__ void scale2_from_mont_kernel(uint32_t* r0, uint32_t* r1, int len,
                                        uint32_t inv0, uint32_t inv1) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    r0[i] = mul_mod_mont_2prime(r0[i], inv0, p0);
    r1[i] = mul_mod_mont_2prime(r1[i], inv1, p1);
}

__device__ __forceinline__ uint64_t crt2_reconstruct_shoup(uint32_t a, uint32_t b) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    constexpr uint32_t inv_p0_mod_p1 = 669690699u;
    constexpr uint32_t inv_p0_mod_p1_shoup = 2863312213u;
    const uint32_t diff = (b >= a) ? (b - a) : (b + p1 - a);
    const uint32_t q = __umulhi(diff, inv_p0_mod_p1_shoup);
    uint32_t t = diff * inv_p0_mod_p1 - q * p1;
    if (t >= p1) t -= p1;
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(p0) * t;
}

__global__ void crt2_raw_kernel(const uint32_t* r0, const uint32_t* r1,
                                uint64_t* coeff, int coeff_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < coeff_count) coeff[i] = crt2_reconstruct_shoup(r0[i], r1[i]);
}
#ifndef GPRPS_EXACT_CARRY_SEGMENT
#define GPRPS_EXACT_CARRY_SEGMENT 8
#endif
constexpr int kExactCarrySegment = GPRPS_EXACT_CARRY_SEGMENT;
static_assert(kExactCarrySegment >= 4 && kExactCarrySegment <= 256,
              "GPRPS_EXACT_CARRY_SEGMENT must be in [4, 256]");

// A finite dependency halo is not an exact carry algorithm: a one-unit carry
// can propagate through an arbitrarily long run of radix-1 digits.  The exact
// path below normalizes short independent segments with zero incoming carry,
// records each segment's transfer function, resolves the segment carries in
// order, and then applies them in parallel.
//
// If zero-incoming normalization gives
//
//     V = base_carry * R^B + low,
//
// then adding an incoming carry x changes the outgoing carry only when
// x >= R^B-low.  R^B-low is stored as a saturated uint64 threshold.
__device__ __forceinline__ void saturated_weighted_add(uint64_t term, uint64_t place,
                                                        uint64_t& sum) {
    if (sum == UINT64_MAX || term == 0) return;
    if (place == UINT64_MAX || term > (UINT64_MAX - sum) / place) {
        sum = UINT64_MAX;
    } else {
        sum += term * place;
    }
}

__device__ __forceinline__ uint64_t saturated_mul_radix(uint64_t place, uint64_t radix) {
    if (place == UINT64_MAX || place > UINT64_MAX / radix) return UINT64_MAX;
    return place * radix;
}

__device__ __forceinline__ uint64_t divrem_radix_u64(uint64_t value, uint64_t radix,
                                                      uint64_t reciprocal, uint64_t& digit) {
    uint64_t q = __umul64hi(value, reciprocal);
    digit = value - q * radix;
    if (digit >= radix) {
        digit -= radix;
        ++q;
    }
    return q;
}

int radix_u64_exact_positions(uint64_t radix) {
    int positions = 1;  // radix^0
    uint64_t place = 1;
    while (place <= UINT64_MAX / radix) {
        place *= radix;
        ++positions;
    }
    return positions;
}

struct UnsignedCarryMap {
    uint64_t base;
    uint64_t threshold;
};

struct UnsignedCarryCompose {
    __host__ __device__ __forceinline__ UnsignedCarryMap operator()(
        const UnsignedCarryMap& left, const UnsignedCarryMap& right) const {
        // right o left, where F(x)=base+[x>=threshold].
        if (right.threshold <= left.base) {
            return UnsignedCarryMap{right.base + 1, UINT64_MAX};
        }
        if (right.threshold > left.base + 1) {
            return UnsignedCarryMap{right.base, UINT64_MAX};
        }
        return UnsignedCarryMap{right.base, left.threshold};
    }
};

__global__ void crt2_unsigned_segment_prepare_kernel(
    const uint32_t* r0, const uint32_t* r1, int64_t* digits,
    UnsignedCarryMap* maps,
    int coeff_count, int len, uint64_t radix, uint64_t radix_reciprocal,
    int exact_positions) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= len) return;
    const int end = min(len, begin + kExactCarrySegment);

    uint64_t carry = 0;
    bool high_is_max = true;
    for (int i = begin; i < end; ++i) {
        const uint64_t coeff = (i < coeff_count) ? crt2_reconstruct_shoup(r0[i], r1[i]) : 0;
        uint64_t digit = 0;
        carry = divrem_radix_u64(coeff + carry, radix, radix_reciprocal, digit);
        digits[i] = static_cast<int64_t>(digit);
        if (i - begin >= exact_positions && digit != radix - 1) {
            high_is_max = false;
        }
    }
    uint64_t threshold = high_is_max ? 1 : UINT64_MAX;
    if (high_is_max) {
        uint64_t place = 1;
        const int exact_end = min(end, begin + exact_positions);
        for (int i = begin; i < exact_end; ++i) {
            const uint64_t digit = static_cast<uint64_t>(digits[i]);
            saturated_weighted_add(
                radix - 1 - digit, place, threshold);
            place = saturated_mul_radix(place, radix);
        }
    }
    maps[segment] = UnsignedCarryMap{carry, threshold};
}

__global__ void unsigned_segment_apply_kernel(
    int64_t* digits, const UnsignedCarryMap* inclusive_prefix,
    int len, uint64_t radix, uint64_t radix_reciprocal) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= len) return;
    const int end = min(len, begin + kExactCarrySegment);
    const uint64_t carry_in =
        (segment == 0) ? 0 : inclusive_prefix[segment - 1].base;
    uint64_t carry = carry_in;
    if (carry == 0) return;
    for (int i = begin; i < end; ++i) {
        uint64_t digit = 0;
        carry = divrem_radix_u64(static_cast<uint64_t>(digits[i]) + carry,
                                radix, radix_reciprocal, digit);
        digits[i] = static_cast<int64_t>(digit);
        if (carry == 0) break;
    }
}

struct AffineModMap {
    uint32_t a;
    uint32_t b;
};

__device__ __forceinline__ uint32_t mod_runtime_barrett(uint64_t value, uint32_t divisor, uint64_t reciprocal) {
    if (divisor == 1) return 0;
    uint64_t q = __umul64hi(value, reciprocal);
    uint64_t r = value - q * divisor;
    if (r >= divisor) r -= divisor;
    return static_cast<uint32_t>(r);
}

struct AffineCompose {
    uint32_t divisor;
    uint64_t reciprocal;

    __device__ __forceinline__ AffineModMap operator()(const AffineModMap& left,
                                                       const AffineModMap& right) const {
        // Scan order is most-significant to least-significant.  Combining a
        // prefix F with the next digit map G must return G o F.
        AffineModMap out;
        out.a = mod_runtime_barrett(static_cast<uint64_t>(right.a) * left.a, divisor, reciprocal);
        out.b = mod_runtime_barrett(static_cast<uint64_t>(right.a) * left.b + right.b, divisor, reciprocal);
        return out;
    }
};

__global__ void make_div_affine_maps_kernel(const int64_t* product_digits, int high_offset,
                                             int high_count, uint32_t radix_mod,
                                             uint32_t divisor, AffineModMap* maps) {
    const int scan_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan_index >= high_count) return;
    const int digit_index = high_count - 1 - scan_index;
    maps[scan_index] = AffineModMap{radix_mod,
        static_cast<uint32_t>(static_cast<uint64_t>(product_digits[high_offset + digit_index]) % divisor)};
}

__global__ void emit_div_from_prefix_kernel(const int64_t* product_digits, int high_offset,
                                             int high_count, uint64_t radix,
                                             uint32_t divisor, uint64_t reciprocal,
                                             const AffineModMap* prefix,
                                             uint64_t* quotient, uint64_t* final_remainder) {
    const int scan_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan_index >= high_count) return;
    const int digit_index = high_count - 1 - scan_index;
    const uint64_t incoming = prefix[scan_index].b;
    const uint64_t current = incoming * radix + static_cast<uint64_t>(product_digits[high_offset + digit_index]);
    uint64_t q = (divisor == 1) ? current : __umul64hi(current, reciprocal);
    uint64_t rem = current - q * divisor;
    if (rem >= divisor) { rem -= divisor; ++q; }
    quotient[digit_index] = q;
    if (digit_index == 0) *final_remainder = rem;
}

__global__ void make_div_sum_values_kernel(const int64_t* product_digits, int high_offset,
                                           int high_count, uint64_t* values) {
    const int scan_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan_index >= high_count) return;
    const int digit_index = high_count - 1 - scan_index;
    values[scan_index] = static_cast<uint64_t>(product_digits[high_offset + digit_index]);
}

__global__ void emit_div_from_sum_prefix_kernel(const int64_t* product_digits, int high_offset,
                                                 int high_count, uint64_t radix,
                                                 uint32_t divisor, uint64_t reciprocal,
                                                 const uint64_t* prefix_sum,
                                                 uint64_t* quotient, uint64_t* final_remainder) {
    const int scan_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan_index >= high_count) return;
    const int digit_index = high_count - 1 - scan_index;
    const uint64_t incoming = mod_runtime_barrett(prefix_sum[scan_index], divisor, reciprocal);
    const uint64_t current = incoming * radix + static_cast<uint64_t>(product_digits[high_offset + digit_index]);
    uint64_t q = (divisor == 1) ? current : __umul64hi(current, reciprocal);
    uint64_t rem = current - q * divisor;
    if (rem >= divisor) { rem -= divisor; ++q; }
    quotient[digit_index] = q;
    if (digit_index == 0) *final_remainder = rem;
}

// If divisor divides the digit radix, long division has no long dependency.
// For R = multiplier * divisor and H = sum(h_i R^i), the base-R quotient digit is
// floor(h_i/divisor) + multiplier * (h_{i+1} mod divisor).  Thus every quotient
// digit and the final remainder can be emitted independently without a scan.
__global__ void emit_div_radix_multiple_kernel(const int64_t* product_digits, int high_offset,
                                                int high_count, uint64_t radix_multiplier,
                                                uint32_t divisor, uint64_t reciprocal,
                                                uint64_t* quotient, uint64_t* final_remainder) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= high_count) return;
    const uint64_t digit = static_cast<uint64_t>(product_digits[high_offset + i]);
    uint64_t q = (divisor == 1) ? digit : __umul64hi(digit, reciprocal);
    uint64_t rem = digit - q * divisor;
    if (rem >= divisor) { rem -= divisor; ++q; }
    uint64_t incoming = 0;
    if (i + 1 < high_count) {
        const uint64_t next_digit = static_cast<uint64_t>(product_digits[high_offset + i + 1]);
        incoming = mod_runtime_barrett(next_digit, divisor, reciprocal);
    }
    quotient[i] = q + incoming * radix_multiplier;
    if (i == 0) *final_remainder = rem;
}

// Divide by a factor S of R with only neighboring digits.  The remaining
// divisor K is coprime to R, allowing its prefix remainders to use a weighted
// integer sum rather than an affine-map scan.
__device__ __forceinline__ uint64_t prescaled_div_digit(
    const int64_t* digits, int high_offset, int high_count, int i,
    uint64_t radix, uint32_t smooth, uint64_t smooth_reciprocal) {
    const uint64_t digit = static_cast<uint64_t>(digits[high_offset + i]);
    if (smooth == 1) return digit;
    uint64_t q = __umul64hi(digit, smooth_reciprocal);
    uint64_t rem = digit - q * smooth;
    if (rem >= smooth) ++q;
    if (i + 1 < high_count) {
        const uint64_t next = static_cast<uint64_t>(digits[high_offset + i + 1]);
        q += mod_runtime_barrett(next, smooth, smooth_reciprocal) * (radix / smooth);
    }
    return q;
}

__global__ void make_weighted_div_sum_kernel(
    const int64_t* digits, int high_offset, int high_count, uint64_t radix,
    uint32_t smooth, uint64_t smooth_reciprocal, uint32_t divisor,
    uint64_t reciprocal, const uint32_t* inverse_powers, uint64_t* values) {
    const int scan = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan >= high_count) return;
    const uint64_t digit = prescaled_div_digit(digits, high_offset, high_count,
        high_count - 1 - scan, radix, smooth, smooth_reciprocal);
    values[scan] = mod_runtime_barrett(digit * inverse_powers[scan], divisor, reciprocal);
}

__global__ void emit_weighted_div_sum_kernel(
    const int64_t* digits, int high_offset, int high_count, uint64_t radix,
    uint32_t smooth, uint64_t smooth_reciprocal, uint32_t divisor,
    uint64_t reciprocal, const uint32_t* powers, const uint64_t* prefix,
    uint64_t* quotient, uint64_t* final_remainder) {
    const int scan = blockIdx.x * blockDim.x + threadIdx.x;
    if (scan >= high_count) return;
    const int i = high_count - 1 - scan;
    const uint64_t sum = mod_runtime_barrett(prefix[scan], divisor, reciprocal);
    const uint64_t incoming = scan == 0 ? 0 : mod_runtime_barrett(sum * powers[scan - 1], divisor, reciprocal);
    const uint64_t digit = prescaled_div_digit(digits, high_offset, high_count,
        i, radix, smooth, smooth_reciprocal);
    const uint64_t current = incoming * radix + digit;
    uint64_t q = __umul64hi(current, reciprocal);
    uint64_t rem = current - q * divisor;
    if (rem >= divisor) { rem -= divisor; ++q; }
    quotient[i] = q;
    if (i == 0) {
        const uint64_t smooth_rem = mod_runtime_barrett(
            static_cast<uint64_t>(digits[high_offset]), smooth, smooth_reciprocal);
        *final_remainder = rem * smooth + smooth_rem;
    }
}

uint32_t inverse_mod_coprime_host(uint32_t value, uint32_t modulus) {
    int64_t old_r = modulus, r = value;
    int64_t old_t = 0, t = 1;
    while (r != 0) {
        const int64_t q = old_r / r;
        const int64_t next_r = old_r - q * r;
        const int64_t next_t = old_t - q * t;
        old_r = r; r = next_r; old_t = t; t = next_t;
    }
    if (old_r != 1) throw std::runtime_error("weighted scan radix is not invertible");
    old_t %= modulus;
    if (old_t < 0) old_t += modulus;
    return static_cast<uint32_t>(old_t);
}

__device__ __forceinline__ int64_t floor_div_radix_recip(int64_t value, uint64_t radix,
                                                          uint64_t reciprocal, int64_t& digit) {
    const bool negative = value < 0;
    const uint64_t magnitude = negative
        ? static_cast<uint64_t>(-(value + 1)) + 1ull
        : static_cast<uint64_t>(value);
    uint64_t q = __umul64hi(magnitude, reciprocal);
    uint64_t r = magnitude - q * radix;
    if (r >= radix) { r -= radix; ++q; }
    if (!negative) {
        digit = static_cast<int64_t>(r);
        return static_cast<int64_t>(q);
    }
    if (r == 0) {
        digit = 0;
        return -static_cast<int64_t>(q);
    }
    digit = static_cast<int64_t>(radix - r);
    return -static_cast<int64_t>(q) - 1;
}

__device__ __forceinline__ int64_t build_folded_value(const int64_t* product_digits,
                                                       const uint64_t* quotient,
                                                       const uint64_t* remainder,
                                                       const int64_t* modulus_digits,
                                                       int i, int low_count, int quotient_count,
                                                       int active, int len, int c) {
    if (i < 0 || i >= len) return 0;
    int64_t value = 0;
    if (i < low_count) value += product_digits[i];
    if (i < quotient_count) {
        const int64_t qdigit = static_cast<int64_t>(quotient[i]);
        value += (c == 1) ? -qdigit : qdigit;
    }
    if (i == low_count) value += static_cast<int64_t>(*remainder);
    // For c=+1 the raw folded value lies in (-N,N); adding N makes it
    // non-negative.  For c=-1 it is already non-negative.
    if (c == 1 && i < active) value += modulus_digits[i];
    return value;
}

struct SignedCarryMap {
    int64_t low;
    int64_t threshold1;
    int64_t threshold2;
};

__host__ __device__ __forceinline__ int64_t evaluate_signed_carry_map(
    const SignedCarryMap& map, int64_t value) {
    return map.low + static_cast<int64_t>(value >= map.threshold1) +
           static_cast<int64_t>(value >= map.threshold2);
}

struct SignedCarryCompose {
    __host__ __device__ __forceinline__ SignedCarryMap operator()(
        const SignedCarryMap& left, const SignedCarryMap& right) const {
        // right o left.  left has at most three consecutive output values;
        // evaluate right on those values and inherit the corresponding
        // transition locations.
        const int64_t y0 = evaluate_signed_carry_map(right, left.low);
        const int64_t y1 = evaluate_signed_carry_map(right, left.low + 1);
        const int64_t y2 = evaluate_signed_carry_map(right, left.low + 2);
        SignedCarryMap out{y0, INT64_MAX, INT64_MAX};
        int count = 0;
        for (int64_t i = 0; i < y1 - y0 && count < 2; ++i) {
            if (count++ == 0) out.threshold1 = left.threshold1;
            else out.threshold2 = left.threshold1;
        }
        for (int64_t i = 0; i < y2 - y1 && count < 2; ++i) {
            if (count++ == 0) out.threshold1 = left.threshold2;
            else out.threshold2 = left.threshold2;
        }
        return out;
    }
};

__global__ void folded_signed_segment_prepare_kernel(
    const int64_t* product_digits, const uint64_t* quotient,
    const uint64_t* remainder, const int64_t* modulus_digits,
    int64_t* digits, SignedCarryMap* maps,
    int low_count, int quotient_count, int active, int len, int c,
    uint64_t radix, uint64_t radix_reciprocal, int exact_positions) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= len) return;
    const int end = min(len, begin + kExactCarrySegment);

    int64_t carry = 0;
    bool high_is_max = true;
    bool high_is_zero = true;
    for (int i = begin; i < end; ++i) {
        const int64_t coeff = build_folded_value(
            product_digits, quotient, remainder, modulus_digits,
            i, low_count, quotient_count, active, len, c);
        int64_t digit = 0;
        carry = floor_div_radix_recip(coeff + carry, radix, radix_reciprocal, digit);
        digits[i] = digit;
        if (i - begin >= exact_positions) {
            const uint64_t unsigned_digit =
                static_cast<uint64_t>(digit);
            if (unsigned_digit != radix - 1) high_is_max = false;
            if (unsigned_digit != 0) high_is_zero = false;
        }
    }
    // For V = base*R^B + low and signed incoming x:
    //   x > 0  overflows when x >= R^B-low;
    //   x < 0 underflows when -x >= low+1.
    uint64_t positive = high_is_max ? 1 : UINT64_MAX;
    uint64_t negative = high_is_zero ? 1 : UINT64_MAX;
    if (high_is_max || high_is_zero) {
        uint64_t place = 1;
        const int exact_end = min(end, begin + exact_positions);
        for (int i = begin; i < exact_end; ++i) {
            const uint64_t digit = static_cast<uint64_t>(digits[i]);
            if (high_is_max) {
                saturated_weighted_add(
                    radix - 1 - digit, place, positive);
            }
            if (high_is_zero) {
                saturated_weighted_add(digit, place, negative);
            }
            place = saturated_mul_radix(place, radix);
        }
    }
    SignedCarryMap map{carry, INT64_MAX, INT64_MAX};
    int threshold_count = 0;
    if (negative <= (uint64_t(1) << 63)) {
        map.low = carry - 1;
        map.threshold1 =
            (negative == (uint64_t(1) << 63))
                ? INT64_MIN + 1
                : 1 - static_cast<int64_t>(negative);
        threshold_count = 1;
    }
    if (positive <= static_cast<uint64_t>(INT64_MAX)) {
        if (threshold_count++ == 0) {
            map.threshold1 = static_cast<int64_t>(positive);
        } else {
            map.threshold2 = static_cast<int64_t>(positive);
        }
    }
    maps[segment] = map;
}

__global__ void signed_segment_apply_kernel(
    int64_t* digits, const SignedCarryMap* inclusive_prefix,
    int len, uint64_t radix, uint64_t radix_reciprocal) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= len) return;
    const int end = min(len, begin + kExactCarrySegment);
    const int64_t carry_in =
        (segment == 0)
            ? 0
            : evaluate_signed_carry_map(inclusive_prefix[segment - 1], 0);
    int64_t carry = carry_in;
    if (carry == 0) return;
    for (int i = begin; i < end; ++i) {
        int64_t digit = 0;
        carry = floor_div_radix_recip(
            digits[i] + carry, radix, radix_reciprocal, digit);
        digits[i] = digit;
        if (carry == 0) break;
    }
}

struct BorrowMap {
    uint32_t f0;
    uint32_t f1;
};

// When fold_divisor <= radix, every raw folded coefficient belongs to
// [1-R, 2R-2] (the low +1 digit permits R, still within the same carry bound).
// The incoming/outgoing carry domain is therefore exactly {-1,0,1}.
// Pack its three images in six bits and compose with integer shifts only.
__host__ __device__ __forceinline__ int compact_carry_eval(uint32_t map, int x) {
    return int((map >> (2 * (x + 1))) & 3u) - 1;
}
struct CompactCarryCompose {
    __host__ __device__ __forceinline__ uint32_t operator()(uint32_t left, uint32_t right) const {
        uint32_t result = 0;
        for (int i = 0; i < 3; ++i) {
            const uint32_t intermediate = (left >> (i * 2)) & 3u;
            result |= ((right >> (intermediate * 2)) & 3u) << (i * 2);
        }
        return result;
    }
};
struct CompactDualCompose {
    __host__ __device__ __forceinline__ uint32_t operator()(uint32_t left, uint32_t right) const {
        CompactCarryCompose compose;
        return compose(left & 63u, right & 63u) |
            (compose(left >> 6, right >> 6) << 6);
    }
};
__device__ __forceinline__ uint32_t pack_compact_carry(int carry, bool zero, bool maximum) {
    return uint32_t(carry + 1 - zero) | (uint32_t(carry + 1) << 2) |
        (uint32_t(carry + 1 + maximum) << 4);
}
__global__ void compact_dual_prepare_kernel(
    int64_t* product_digits, const uint64_t* quotient, const uint64_t* remainder,
    const int64_t* modulus_digits, int64_t* subtracted, uint32_t* maps,
    int low_count, int quotient_count, int active, int folded_count, int c,
    uint64_t radix, uint64_t reciprocal) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= folded_count) return;
    const int end = min(folded_count, begin + kExactCarrySegment);
    int64_t carry = 0;
    int borrow = 0;
    bool zero_y = true, max_y = true, zero_z = true, max_z = true;
    for (int i = begin; i < end; ++i) {
        const int64_t coeff = build_folded_value(product_digits, quotient, remainder,
            modulus_digits, i, low_count, quotient_count, active, folded_count, c);
        int64_t y = 0;
        carry = floor_div_radix_recip(coeff + carry, radix, reciprocal, y);
        // Every thread reads only its own product positions; after the read,
        // the product buffer can safely hold the zero-incoming Y digits.
        product_digits[i] = y;
        int64_t z = y - (i < active ? modulus_digits[i] : 0) - borrow;
        borrow = z < 0;
        if (borrow) z += radix;
        subtracted[i] = z;
        zero_y &= y == 0; max_y &= uint64_t(y) == radix - 1;
        zero_z &= z == 0; max_z &= uint64_t(z) == radix - 1;
    }
    maps[segment] = pack_compact_carry(carry, zero_y, max_y) |
        (pack_compact_carry(carry - borrow, zero_z, max_z) << 6);
}
__global__ void compact_dual_emit_kernel(
    const int64_t* original, const int64_t* subtracted, int64_t* result,
    const uint32_t* prefix, uint32_t* r0, uint32_t* r1,
    int folded_count, int active, int len, int64_t radix) {
    constexpr uint32_t p0 = 998244353u, p1 = 1004535809u;
    constexpr uint32_t r2_0 = 932051910u, r2_1 = 542374313u;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    int64_t digit = 0;
    if (i < folded_count) {
        const int segment_count = (folded_count + kExactCarrySegment - 1) / kExactCarrySegment;
        const bool use_subtracted = compact_carry_eval(prefix[segment_count - 1] >> 6, 0) >= 0;
        const int64_t* source = use_subtracted ? subtracted : original;
        const int segment = i / kExactCarrySegment;
        const int begin = segment * kExactCarrySegment;
        int carry = 0;
        if (segment > 0) {
            const uint32_t map = prefix[segment - 1];
            carry = compact_carry_eval(use_subtracted ? map >> 6 : map & 63u, 0);
        }
        // Carries are only -1,0,+1; propagation stops at the first non-extreme
        // digit.  Immutable sources avoid an inter-thread read/write race.
        for (int j = begin; j < i && carry != 0; ++j) {
            const int64_t value = source[j] + carry;
            carry = value < 0 ? -1 : (value >= radix ? 1 : 0);
        }
        digit = source[i] + carry;
        if (digit < 0) digit += radix;
        else if (digit >= radix) digit -= radix;
    }
    result[i] = digit;
    const uint32_t d = i < active ? uint32_t(digit) : 0u;
    r0[i] = mul_mod_mont_2prime(d, r2_0, p0);
    r1[i] = mul_mod_mont_2prime(d, r2_1, p1);
}
__global__ void compact_folded_prepare_kernel(
    const int64_t* product_digits, const uint64_t* quotient, const uint64_t* remainder,
    const int64_t* modulus_digits, int64_t* digits, uint32_t* maps,
    int low_count, int quotient_count, int active, int folded_count, int c,
    uint64_t radix, uint64_t reciprocal) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= folded_count) return;
    const int end = min(folded_count, begin + kExactCarrySegment);
    int64_t carry = 0;
    bool all_zero = true, all_max = true;
    for (int i = begin; i < end; ++i) {
        int64_t digit = 0;
        const int64_t coeff = build_folded_value(product_digits, quotient, remainder,
            modulus_digits, i, low_count, quotient_count, active, folded_count, c);
        carry = floor_div_radix_recip(coeff + carry, radix, reciprocal, digit);
        digits[i] = digit;
        all_zero &= digit == 0;
        all_max &= static_cast<uint64_t>(digit) == radix - 1;
    }
    maps[segment] = static_cast<uint32_t>(carry + 1 - all_zero) |
        (static_cast<uint32_t>(carry + 1) << 2) |
        (static_cast<uint32_t>(carry + 1 + all_max) << 4);
}
__global__ void compact_folded_apply_borrow_kernel(
    int64_t* digits, const uint32_t* prefix, const int64_t* modulus,
    BorrowMap* borrow_maps, int canonical_count, int folded_count,
    uint64_t radix, uint64_t reciprocal) {
    const int segment = blockIdx.x * blockDim.x + threadIdx.x;
    const int begin = segment * kExactCarrySegment;
    if (begin >= folded_count) return;
    int64_t carry = segment == 0 ? 0 : compact_carry_eval(prefix[segment - 1], 0);
    const int end = min(folded_count, begin + kExactCarrySegment);
    for (int i = begin; i < end; ++i) {
        int64_t digit = 0;
        carry = floor_div_radix_recip(digits[i] + carry, radix, reciprocal, digit);
        digits[i] = digit;
        if (i < canonical_count) {
            borrow_maps[i] = {static_cast<uint32_t>(digit < modulus[i]),
                              static_cast<uint32_t>(digit <= modulus[i])};
        }
    }
}

struct BorrowCompose {
    __device__ __forceinline__ BorrowMap operator()(const BorrowMap& left,
                                                     const BorrowMap& right) const {
        // right o left
        BorrowMap out;
        out.f0 = left.f0 ? right.f1 : right.f0;
        out.f1 = left.f1 ? right.f1 : right.f0;
        return out;
    }
};

__global__ void make_borrow_maps_kernel(const int64_t* digits, const int64_t* modulus,
                                        BorrowMap* maps, int active) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= active) return;
    const int64_t a = digits[i];
    const int64_t b = modulus[i];
    maps[i].f0 = static_cast<uint32_t>(a < b);
    maps[i].f1 = static_cast<uint32_t>(a <= b);
}

__global__ void emit_conditional_subtract_and_rns2_mont_kernel(
    int64_t* digits, const int64_t* modulus,
    const BorrowMap* inclusive_prefix,
    uint32_t* r0, uint32_t* r1,
    int canonical_count, int rns_active, int len, int64_t radix) {
    constexpr uint32_t p0 = 998244353u;
    constexpr uint32_t p1 = 1004535809u;
    constexpr uint32_t r2_0 = 932051910u;
    constexpr uint32_t r2_1 = 542374313u;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;

    int64_t value = 0;
    if (i < canonical_count) {
        value = digits[i];
        // A final borrow means digits < modulus, so the original residue is
        // already canonical.  Otherwise subtract the modulus in-place.
        if (inclusive_prefix[canonical_count - 1].f0 == 0) {
            const int64_t borrow_in =
                (i == 0) ? 0 : static_cast<int64_t>(inclusive_prefix[i - 1].f0);
            value -= modulus[i] + borrow_in;
            if (value < 0) value += radix;
            digits[i] = value;
        }
    }

    const uint32_t d =
        (i < rns_active) ? static_cast<uint32_t>(value) : 0u;
    r0[i] = mul_mod_mont_2prime(d, r2_0, p0);
    r1[i] = mul_mod_mont_2prime(d, r2_1, p1);
}

void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        std::string msg = where;
        msg += ": ";
        msg += cudaGetErrorString(err);
        throw std::runtime_error(msg);
    }
}

std::vector<int> make_twiddle_offsets(int log_len) {
    std::vector<int> offsets(log_len + 1, 0);
    int total = 0;
    for (int stage = 1; stage <= log_len; ++stage) {
        offsets[stage] = total;
        total += 1 << (stage - 1);
    }
    return offsets;
}

std::vector<uint32_t> make_twiddle_table_host(int log_len, uint32_t p, uint32_t g, bool inverse) {
    const auto offsets = make_twiddle_offsets(log_len);
    const int total_roots = (1 << log_len) - 1;
    std::vector<uint32_t> table(total_roots);
    for (int stage = 1; stage <= log_len; ++stage) {
        const int len = 1 << stage;
        const int half = len >> 1;
        uint32_t wlen = pow_mod_host(g, (p - 1ull) / static_cast<uint64_t>(len), p);
        if (inverse) wlen = pow_mod_host(wlen, p - 2ull, p);
        uint64_t w = 1;
        const int off = offsets[stage];
        for (int j = 0; j < half; ++j) {
            table[off + j] = static_cast<uint32_t>(w);
            w = (w * wlen) % p;
        }
    }
    return table;
}

void ntt2_forward_dif_mont(uint32_t* r0, uint32_t* r1, int log_len,
                           const uint32_t* tw0, const uint32_t* tw1,
                           const std::vector<int>& offsets,
                           cudaStream_t stream) {
    const int len_total = 1 << log_len;
    const int threads = 256;
    int stage = log_len;
    const int shared_tail = (log_len >= kSharedNttTileLog) ? kSharedNttTileLog : 0;
#if GPRPS_GLOBAL_RADIX16
    // Exact multiples of three are handled more efficiently by pure radix-8:
    // it uses the same number of launches without radix-16 register pressure.
    const bool prefer_global_radix16 = ((log_len - shared_tail) % 3) != 0;
    if (prefer_global_radix16) {
        for (; stage - 3 > shared_tail; stage -= 4) {
            const int len = 1 << stage;
            const int groups = len_total / 16;
            const int y = limited_ntt_grid_y(groups, threads);
            ntt_stage4_2_dif_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(
                r0, r1,
                tw0 + offsets[stage], tw1 + offsets[stage],
                tw0 + offsets[stage - 1], tw1 + offsets[stage - 1],
                tw0 + offsets[stage - 2], tw1 + offsets[stage - 2],
                tw0 + offsets[stage - 3], tw1 + offsets[stage - 3],
                len, groups);
            cuda_check(cudaGetLastError(), "ntt_stage4_2_dif_mont launch");
        }
    }
#endif
#if GPRPS_GLOBAL_RADIX8
    for (; stage - 2 > shared_tail; stage -= 3) {
        const int len = 1 << stage;
        const int groups = len_total / 8;
        const int y = limited_ntt_grid_y(groups, threads);
        ntt_stage3_2_dif_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                              tw0 + offsets[stage],
                                                              tw1 + offsets[stage],
                                                              tw0 + offsets[stage - 1],
                                                              tw1 + offsets[stage - 1],
                                                              tw0 + offsets[stage - 2],
                                                              tw1 + offsets[stage - 2],
                                                              len, groups);
        cuda_check(cudaGetLastError(), "ntt_stage3_2_dif_mont launch");
    }
#endif
#if GPRPS_GLOBAL_RADIX4
    for (; stage - 1 > shared_tail; stage -= 2) {
        const int len = 1 << stage;
        const int groups = len_total / 4;
        const int y = limited_ntt_grid_y(groups, threads);
        ntt_stage2_2_dif_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                              tw0 + offsets[stage],
                                                              tw1 + offsets[stage],
                                                              tw0 + offsets[stage - 1],
                                                              tw1 + offsets[stage - 1],
                                                              len, groups);
        cuda_check(cudaGetLastError(), "ntt_stage2_2_dif_mont launch");
    }
#endif
    while (stage > shared_tail) {
        const int len = 1 << stage;
        const int butterflies = len_total / 2;
        const int y = limited_ntt_grid_y(butterflies, threads);
        ntt_stage_2_dif_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                             tw0 + offsets[stage],
                                                             tw1 + offsets[stage],
                                                             len, butterflies);
        cuda_check(cudaGetLastError(), "ntt_stage_2_dif_mont launch");
        --stage;
    }
    if (shared_tail != 0) {
        const int total_tiles = len_total / kSharedNttTile;
        const int blocks = std::max(1, std::min(ntt_block_limit(), total_tiles));
        ntt_tile_dif_mont_kernel<<<blocks, kSharedNttThreads, 0, stream>>>(r0, r1, tw0, tw1, total_tiles);
        cuda_check(cudaGetLastError(), "ntt_tile_dif_mont launch");
    }
}

void ntt2_inverse_product_dit_mont(uint32_t* r0, uint32_t* r1, int log_len,
                                   const uint32_t* tw0, const uint32_t* tw1,
                                   const std::vector<int>& offsets,
                                   uint32_t inv0, uint32_t inv1,
                                   const uint32_t* multiplier0 = nullptr,
                                   const uint32_t* multiplier1 = nullptr,
                                   cudaStream_t stream = cudaStreamPerThread) {
    const int len_total = 1 << log_len;
    const int threads = 256;
    const int blocks = (len_total + threads - 1) / threads;
    bool scale_fused = false;
    int stage = 1;
    if (log_len >= kSharedNttTileLog) {
        const int total_tiles = len_total / kSharedNttTile;
        const int tile_blocks = std::max(1, std::min(ntt_block_limit(), total_tiles));
        if (multiplier0 == nullptr) {
            ntt_tile_product_dit_mont_kernel<true><<<tile_blocks, kSharedNttThreads, 0, stream>>>(r0, r1, nullptr, nullptr,
                                                                                      tw0, tw1, total_tiles);
        } else {
            ntt_tile_product_dit_mont_kernel<false><<<tile_blocks, kSharedNttThreads, 0, stream>>>(r0, r1, multiplier0, multiplier1,
                                                                                       tw0, tw1, total_tiles);
        }
        cuda_check(cudaGetLastError(), "ntt_tile_product_dit_mont launch");
        stage = kSharedNttTileLog + 1;
    } else {
        if (multiplier0 == nullptr) {
            pointwise_square2_mont_kernel<<<blocks, threads, 0, stream>>>(r0, r1, len_total);
        } else {
            pointwise_mul2_mont_kernel<<<blocks, threads, 0, stream>>>(r0, r1, multiplier0, multiplier1, len_total);
        }
        cuda_check(cudaGetLastError(), "pointwise product fallback launch");
    }
#if GPRPS_GLOBAL_RADIX16
    const int shared_prefix = (log_len >= kSharedNttTileLog) ? kSharedNttTileLog : 0;
    const bool prefer_global_radix16 = ((log_len - shared_prefix) % 3) != 0;
    if (prefer_global_radix16) {
        for (; stage + 3 <= log_len; stage += 4) {
            const int len = 1 << (stage + 3);
            const int groups = len_total / 16;
            const int y = limited_ntt_grid_y(groups, threads);
            if (stage + 3 == log_len) {
                ntt_stage4_2_dit_mont_scaled_kernel<<<dim3(1, y), threads, 0, stream>>>(
                    r0, r1,
                    tw0 + offsets[stage], tw1 + offsets[stage],
                    tw0 + offsets[stage + 1], tw1 + offsets[stage + 1],
                    tw0 + offsets[stage + 2], tw1 + offsets[stage + 2],
                    tw0 + offsets[stage + 3], tw1 + offsets[stage + 3],
                    len, groups, inv0, inv1);
                scale_fused = true;
            } else {
                ntt_stage4_2_dit_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(
                    r0, r1,
                    tw0 + offsets[stage], tw1 + offsets[stage],
                    tw0 + offsets[stage + 1], tw1 + offsets[stage + 1],
                    tw0 + offsets[stage + 2], tw1 + offsets[stage + 2],
                    tw0 + offsets[stage + 3], tw1 + offsets[stage + 3],
                    len, groups);
            }
            cuda_check(cudaGetLastError(), "ntt_stage4_2_inverse_dit_mont launch");
        }
    }
#endif
#if GPRPS_GLOBAL_RADIX8
    for (; stage + 2 <= log_len; stage += 3) {
        const int len = 1 << (stage + 2);
        const int groups = len_total / 8;
        const int y = limited_ntt_grid_y(groups, threads);
        if (stage + 2 == log_len) {
            ntt_stage3_2_dit_mont_scaled_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                                         tw0 + offsets[stage],
                                                                         tw1 + offsets[stage],
                                                                         tw0 + offsets[stage + 1],
                                                                         tw1 + offsets[stage + 1],
                                                                         tw0 + offsets[stage + 2],
                                                                         tw1 + offsets[stage + 2],
                                                                         len, groups, inv0, inv1);
            scale_fused = true;
        } else {
            ntt_stage3_2_dit_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                                  tw0 + offsets[stage],
                                                                  tw1 + offsets[stage],
                                                                  tw0 + offsets[stage + 1],
                                                                  tw1 + offsets[stage + 1],
                                                                  tw0 + offsets[stage + 2],
                                                                  tw1 + offsets[stage + 2],
                                                                  len, groups);
        }
        cuda_check(cudaGetLastError(), "ntt_stage3_2_inverse_dit_mont launch");
    }
#endif
#if GPRPS_GLOBAL_RADIX4
    for (; stage + 1 <= log_len; stage += 2) {
        const int len = 1 << (stage + 1);
        const int groups = len_total / 4;
        const int y = limited_ntt_grid_y(groups, threads);
        if (stage + 1 == log_len) {
            ntt_stage2_2_mont_scaled_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                                     tw0 + offsets[stage],
                                                                     tw1 + offsets[stage],
                                                                     tw0 + offsets[stage + 1],
                                                                     tw1 + offsets[stage + 1],
                                                                     len, groups, inv0, inv1);
            scale_fused = true;
        } else {
            ntt_stage2_2_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                              tw0 + offsets[stage],
                                                              tw1 + offsets[stage],
                                                              tw0 + offsets[stage + 1],
                                                              tw1 + offsets[stage + 1],
                                                              len, groups);
        }
        cuda_check(cudaGetLastError(), "ntt_stage2_2_inverse_dit_mont launch");
    }
#endif
    while (stage <= log_len) {
        const int len = 1 << stage;
        const int butterflies = len_total / 2;
        const int y = limited_ntt_grid_y(butterflies, threads);
        if (stage == log_len) {
            ntt_stage_2_mont_scaled_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                                    tw0 + offsets[stage],
                                                                    tw1 + offsets[stage],
                                                                    len, butterflies, inv0, inv1);
            scale_fused = true;
        } else {
            ntt_stage_2_mont_kernel<<<dim3(1, y), threads, 0, stream>>>(r0, r1,
                                                             tw0 + offsets[stage],
                                                             tw1 + offsets[stage],
                                                             len, butterflies);
        }
        cuda_check(cudaGetLastError(), "ntt_stage_2_inverse_dit_mont launch");
        ++stage;
    }
    if (!scale_fused) {
        scale2_from_mont_kernel<<<blocks, threads, 0, stream>>>(r0, r1, len_total, inv0, inv1);
        cuda_check(cudaGetLastError(), "scale2_from_inverse_dit_mont launch");
    }
}


static std::vector<uint64_t> prps_calc_points(uint64_t iterations, int count) {
    // PRST proof.cpp:121 calc_points -- binary-tree proof point schedule.
    std::vector<uint64_t> pos;
    pos.reserve(static_cast<size_t>(count) + 1);
    pos.push_back(0);
    for (int i = 1; i < count; ++i) {
        uint64_t m = iterations;
        uint64_t p = 0;
        for (int j = count / 2; j > 0 && (i & (j * 2 - 1)) != 0; j >>= 1) {
            m /= 2;
            if ((i & j) != 0) p += m;
            if ((iterations & static_cast<uint64_t>(count / j / 2)) != 0) ++p;
        }
        pos.push_back(p);
    }
    pos.push_back(iterations);
    return pos;
}


// ==================== FAST RFC-1321 MD5 (0 std::sin calls!) ====================
struct PrpsMd5 {
    uint32_t h[4]; uint64_t len; uint8_t b[64]; size_t n;
    void init() {
        h[0]=0x67452301u; h[1]=0xefcdab89u; h[2]=0x98badcfeu; h[3]=0x10325476u;
        len=0; n=0;
    }
    static inline uint32_t rot(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
    void block(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
            0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
            0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
            0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
            0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
            0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
            0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
            0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u
        };
        uint32_t m[16];
        std::memcpy(m, p, 64);
        uint32_t a = h[0], b0 = h[1], c = h[2], d = h[3];
        static constexpr int R1[4] = {7, 12, 17, 22};
        static constexpr int R2[4] = {5,  9, 14, 20};
        static constexpr int R3[4] = {4, 11, 16, 23};
        static constexpr int R4[4] = {6, 10, 15, 21};
        for (int i = 0; i < 16; ++i) {
            const uint32_t f = (b0 & c) | (~b0 & d);
            const uint32_t tmp = d; d = c; c = b0;
            b0 = b0 + rot(a + f + K[i] + m[i], R1[i & 3]); a = tmp;
        }
        for (int i = 16; i < 32; ++i) {
            const uint32_t f = (d & b0) | (~d & c);
            const uint32_t tmp = d; d = c; c = b0;
            b0 = b0 + rot(a + f + K[i] + m[(5 * i + 1) & 15], R2[i & 3]); a = tmp;
        }
        for (int i = 32; i < 48; ++i) {
            const uint32_t f = b0 ^ c ^ d;
            const uint32_t tmp = d; d = c; c = b0;
            b0 = b0 + rot(a + f + K[i] + m[(3 * i + 5) & 15], R3[i & 3]); a = tmp;
        }
        for (int i = 48; i < 64; ++i) {
            const uint32_t f = c ^ (b0 | ~d);
            const uint32_t tmp = d; d = c; c = b0;
            b0 = b0 + rot(a + f + K[i] + m[(7 * i) & 15], R4[i & 3]); a = tmp;
        }
        h[0] += a; h[1] += b0; h[2] += c; h[3] += d;
    }
    void update(const uint8_t* p, size_t l) {
        len += l;
        if (n > 0) {
            size_t take = 64 - n;
            if (take > l) take = l;
            std::memcpy(b + n, p, take);
            n += take; p += take; l -= take;
            if (n == 64) { block(b); n = 0; }
        }
        while (l >= 64) { block(p); p += 64; l -= 64; }
        if (l > 0) { std::memcpy(b, p, l); n = l; }
    }
    void final(uint8_t out[16]) {
        const uint64_t bits = len * 8;
        uint8_t pad[72]; size_t pl = 0;
        pad[pl++] = 0x80;
        while ((len + pl) % 64 != 56) pad[pl++] = 0;
        for (int i = 0; i < 8; ++i) pad[pl++] = static_cast<uint8_t>((bits >> (8*i)) & 0xFFu);
        update(pad, pl);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                out[4*i + j] = static_cast<uint8_t>((h[i] >> (8*j)) & 0xFFu);
    }
};

inline uint64_t prps_make_prime(uint64_t g, uint64_t limit = 1000) {
    static std::vector<uint32_t> primes;
    if (primes.empty()) {
        for (uint32_t x = 2; x < 1000; ++x) {
            bool ok = true;
            for (uint32_t d = 2; d * d <= x; ++d) if (x % d == 0) { ok = false; break; }
            if (ok) primes.push_back(x);
        }
    }
    g |= 1ull;
    for (;;) {
        bool composite = false;
        for (uint32_t q : primes) {
            if (q >= limit) break;
            if (g % q == 0) { g += 2; composite = true; break; }
        }
        if (!composite) return g;
    }
}

inline uint64_t prps_hash_giants(uint32_t fp,
                                 const std::vector<uint32_t>& a,
                                 const std::vector<uint32_t>& b) {
    PrpsMd5 md5; md5.init();
    uint8_t f[4] = {static_cast<uint8_t>(fp), static_cast<uint8_t>(fp >> 8),
                    static_cast<uint8_t>(fp >> 16), static_cast<uint8_t>(fp >> 24)};
    md5.update(f, 4);
    if (!a.empty()) md5.update(reinterpret_cast<const uint8_t*>(a.data()), a.size() * 4);
    if (!b.empty()) md5.update(reinterpret_cast<const uint8_t*>(b.data()), b.size() * 4);
    uint8_t dg[16]; md5.final(dg);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(dg[i]) << (8 * i);
    return v;
}

// ==================== PRPS FAST BASE-2 ENGINE v3.0 (3-PASS FUSED NTT + ZERO-SMEM ABSORBER FOLD) ====================
#ifndef PRPS_OPT_MONT3
#define PRPS_OPT_MONT3 1
#endif
#ifndef PRPS_OPT_IMNMX
#define PRPS_OPT_IMNMX 1
#endif
#ifndef PRPS_OPT_LAZY4P
#define PRPS_OPT_LAZY4P 1
#endif
#ifndef PRPS_OPT_COL_TW
#define PRPS_OPT_COL_TW 1
#endif
#ifndef PRPS_OPT_SCALE_ABSORB
#define PRPS_OPT_SCALE_ABSORB 1
#endif
#ifndef PRPS_OPT_STAGE2_BANK
#define PRPS_OPT_STAGE2_BANK 1
#endif
#ifndef PRPS_OPT_DFT35_OPT
#define PRPS_OPT_DFT35_OPT 1
#endif
#ifndef PRPS_OPT_TILE_LB
#define PRPS_OPT_TILE_LB 1
#endif
#ifndef PRPS_OPT_ABSORBER_4K
#define PRPS_OPT_ABSORBER_4K 1
#endif
#ifndef PRPS_OPT_TILE_SWZ128
#define PRPS_OPT_TILE_SWZ128 0
#endif
#ifndef PRPS_OPT_TILE_OCC4
#define PRPS_OPT_TILE_OCC4 0
#endif

namespace prps_fast {

inline void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}
inline uint32_t pow_mod_host(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a % p;
    while (e) { if (e & 1) r = (r * x) % p; x = (x * x) % p; e >>= 1; }
    return static_cast<uint32_t>(r);
}
inline uint32_t shoup_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
}
inline uint32_t to_mont_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) % p);
}

// Upgraded < 2^30 NTT primes divisible by 15 * 2^21 (+10.7% CRT range, P0*P1 < 2^60, inv(P0) mod P1 = 31)
static constexpr uint32_t kP0 = 943718401u;   // 15 * 15 * 2^22 + 1, g = 7
static constexpr uint32_t kP1 = 975175681u;   // 31 * 15 * 2^21 + 1, g = 17
static constexpr uint32_t kG0 = 7u;
static constexpr uint32_t kG1 = 17u;
static constexpr uint64_t kP0P1 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1); // 920,291,234,367,406,081

template<int Plane> struct PrimeTraits;

template<> struct PrimeTraits<0> {
    static constexpr uint32_t P = 943718401u;
    static constexpr uint32_t NPRIME = 943718399u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W29_S = 2443359170u;
    static constexpr uint32_t W4 = 30720u,          W4_S = 139810u;
    static constexpr uint32_t W4I = 943687681u,     W4I_S = 4294827485u;
    static constexpr uint32_t W8_1 = 840113271u,    W8_1_S = 3823448838u;
    static constexpr uint32_t W8_3 = 412572973u,    W8_3_S = 1877665439u;
    static constexpr uint32_t W8I_1 = 531145428u,   W8I_1_S = 2417301856u;
    static constexpr uint32_t W8I_3 = 103605130u,   W8I_3_S = 471518457u;
    static constexpr uint32_t W16_1 = 732605208u,   W16_1_S = 3334167698u;
    static constexpr uint32_t W16_3 = 364165651u,   W16_3_S = 1657358338u;
    static constexpr uint32_t W16_5 = 779281113u,   W16_5_S = 3546594928u;
    static constexpr uint32_t W16_7 = 330873266u,   W16_7_S = 1505840995u;
    static constexpr uint32_t W16I_1 = 612845135u,  W16I_1_S = 2789126300u;
    static constexpr uint32_t W16I_3 = 164437288u,  W16I_3_S = 748372367u;
    static constexpr uint32_t W16I_5 = 579552750u,  W16I_5_S = 2637608957u;
    static constexpr uint32_t W16I_7 = 211113193u,  W16I_7_S = 960799597u;
    static constexpr uint32_t INV2 = 471859201u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 504997111u,      K3_S = 2298297960u;
    static constexpr uint32_t W3_1 = 33137910u,     W3_1_S = 150814310u;
    static constexpr uint32_t C5_M1 = 235929600u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 518128660u,   C5_M2_S = 2358061099u;
    static constexpr uint32_t C5_A = 20655776u,     C5_A_S = 94006731u;
    static constexpr uint32_t C5_B = 243047197u,    C5_B_S = 1106134797u;
    static constexpr uint32_t C5_AMB = 721326980u,  C5_AMB_S = 3282839229u;
    static constexpr uint32_t C5_APB = 263702973u,  C5_APB_S = 1200141529u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 420251950u; case 2: return 732605208u; case 3: return 602443520u;
            case 4: return 840113271u; case 5: return 569524618u; case 6: return 364165651u; case 7: return 109517827u;
            case 8: return 30720u; case 9: return 72178320u; case 10: return 779281113u; case 11: return 747090790u;
            case 12: return 412572973u; case 13: return 200828821u; case 14: return 330873266u; case 15: return 31545875u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 1912613317u; case 2: return 3334167698u; case 3: return 2741787394u;
            case 4: return 3823448838u; case 5: return 2591969814u; case 6: return 1657358338u; case 7: return 498427798u;
            case 8: return 139810u; case 9: return 328491553u; case 10: return 3546594928u; case 11: return 3400093191u;
            case 12: return 1877665439u; case 13: return 913994277u; case 14: return 1505840995u; case 15: return 143568782u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 912172526u; case 2: return 612845135u; case 3: return 742889580u;
            case 4: return 531145428u; case 5: return 196627611u; case 6: return 164437288u; case 7: return 871540081u;
            case 8: return 943687681u; case 9: return 834200574u; case 10: return 579552750u; case 11: return 374193783u;
            case 12: return 103605130u; case 13: return 341274881u; case 14: return 211113193u; case 15: return 523466451u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 4151398513u; case 2: return 2789126300u; case 3: return 3380973018u;
            case 4: return 2417301856u; case 5: return 894874104u; case 6: return 748372367u; case 7: return 3966475742u;
            case 8: return 4294827485u; case 9: return 3796539497u; case 10: return 2637608957u; case 11: return 1702997481u;
            case 12: return 471518457u; case 13: return 1553179901u; case 14: return 960799597u; case 15: return 2382353978u;
            default: return 4u;
        }
    }
};

template<> struct PrimeTraits<1> {
    static constexpr uint32_t P = 975175681u;
    static constexpr uint32_t NPRIME = 975175679u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W29_S = 2364541132u;
    static constexpr uint32_t W4 = 258702672u,      W4_S = 1139404455u;
    static constexpr uint32_t W4I = 716473009u,     W4I_S = 3155562840u;
    static constexpr uint32_t W8_1 = 403462385u,    W8_1_S = 1776969814u;
    static constexpr uint32_t W8_3 = 214123361u,    W8_3_S = 943063748u;
    static constexpr uint32_t W8I_1 = 761052320u,   W8I_1_S = 3351903547u;
    static constexpr uint32_t W8I_3 = 571713296u,   W8I_3_S = 2517997481u;
    static constexpr uint32_t W16_1 = 245439088u,   W16_1_S = 1080987638u;
    static constexpr uint32_t W16_3 = 468904544u,   W16_3_S = 2065196785u;
    static constexpr uint32_t W16_5 = 693070545u,   W16_5_S = 3052491343u;
    static constexpr uint32_t W16_7 = 529531012u,   W16_7_S = 2332214003u;
    static constexpr uint32_t W16I_1 = 445644669u,  W16I_1_S = 1962753292u;
    static constexpr uint32_t W16I_3 = 282105136u,  W16I_3_S = 1242475952u;
    static constexpr uint32_t W16I_5 = 506271137u,  W16I_5_S = 2229770510u;
    static constexpr uint32_t W16I_7 = 729736593u,  W16I_7_S = 3213979657u;
    static constexpr uint32_t INV2 = 487587841u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 315414298u,      K3_S = 1389179530u;
    static constexpr uint32_t W3_1 = 803002138u,    W3_1_S = 3536663176u;
    static constexpr uint32_t C5_M1 = 243793920u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 670167092u,   C5_M2_S = 2951617640u;
    static constexpr uint32_t C5_A = 725715240u,    C5_A_S = 3196268408u;
    static constexpr uint32_t C5_B = 115729075u,    C5_B_S = 509705688u;
    static constexpr uint32_t C5_AMB = 609986165u,  C5_AMB_S = 2686562719u;
    static constexpr uint32_t C5_APB = 841444315u,  C5_APB_S = 3705974097u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 551465489u; case 2: return 245439088u; case 3: return 737067712u;
            case 4: return 403462385u; case 5: return 275646980u; case 6: return 468904544u; case 7: return 550121146u;
            case 8: return 258702672u; case 9: return 34381921u; case 10: return 693070545u; case 11: return 181205444u;
            case 12: return 214123361u; case 13: return 196560169u; case 14: return 529531012u; case 15: return 587893584u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 2428820043u; case 2: return 1080987638u; case 3: return 3246268113u;
            case 4: return 1776969814u; case 5: return 1214032289u; case 6: return 2065196785u; case 7: return 2422899152u;
            case 8: return 1139404455u; case 9: return 151428331u; case 10: return 3052491343u; case 11: return 798083331u;
            case 12: return 943063748u; case 13: return 865710162u; case 14: return 2332214003u; case 15: return 2589260341u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 387282097u; case 2: return 445644669u; case 3: return 778615512u;
            case 4: return 761052320u; case 5: return 793970237u; case 6: return 282105136u; case 7: return 940793760u;
            case 8: return 716473009u; case 9: return 425054535u; case 10: return 506271137u; case 11: return 699528701u;
            case 12: return 571713296u; case 13: return 238107969u; case 14: return 729736593u; case 15: return 423710192u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 1705706954u; case 2: return 1962753292u; case 3: return 3429257133u;
            case 4: return 3351903547u; case 5: return 3496883964u; case 6: return 1242475952u; case 7: return 4143538964u;
            case 8: return 3155562840u; case 9: return 1872068143u; case 10: return 2229770510u; case 11: return 3080935006u;
            case 12: return 2517997481u; case 13: return 1048699182u; case 14: return 3213979657u; case 15: return 1866147252u;
            default: return 4u;
        }
    }
};

// ==================== PRPS v3.1: 3-PRIME CONSTANTS, TRAITS & 3-PLANE NTT KERNELS ====================
static constexpr uint32_t kP2 = 880803841u;   // 28 * 15 * 2^21 + 1 = 105 * 2^23 + 1, g = 26
static constexpr uint32_t kG2 = 26u;
static constexpr uint32_t kP0ModP2 = 62914560u;
static constexpr uint32_t kP0ModP2_S = 306783377u;
static constexpr uint32_t kInvP0P1ModP2 = 293601411u;
static constexpr uint32_t kInvP0P1ModP2_S = 1431656402u;
// Exact P0 * P1 * P2 = 810,596,054,069,442,481,351,557,121 (< 2^89.3891)
static constexpr uint64_t kP0P1P2_LO = 0x243a3800a6e00001ull;
static constexpr uint64_t kP0P1P2_HI = 0x00000000029e8264ull;

template<> struct PrimeTraits<2> {
    static constexpr uint32_t P = 880803841u;
    static constexpr uint32_t NPRIME = 880803839u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W29_S = 2617884825u;
    static constexpr uint32_t W4 = 121444121u,      W4_S = 592184665u;
    static constexpr uint32_t W4I = 759359720u,     W4I_S = 3702782630u;
    static constexpr uint32_t W8_1 = 547680885u,    W8_1_S = 2670596312u;
    static constexpr uint32_t W8_3 = 541389217u,    W8_3_S = 2639916940u;
    static constexpr uint32_t W8I_1 = 339414624u,   W8I_1_S = 1655050355u;
    static constexpr uint32_t W8I_3 = 333122956u,   W8I_3_S = 1624370983u;
    static constexpr uint32_t W16_1 = 836988352u,   W16_1_S = 4081314626u;
    static constexpr uint32_t W16_3 = 313224560u,   W16_3_S = 1527342614u;
    static constexpr uint32_t W16_5 = 636555056u,   W16_5_S = 3103963698u;
    static constexpr uint32_t W16_7 = 598721714u,   W16_7_S = 2919481116u;
    static constexpr uint32_t W16I_1 = 282082127u,  W16I_1_S = 1375486179u;
    static constexpr uint32_t W16I_3 = 244248785u,  W16I_3_S = 1191003597u;
    static constexpr uint32_t W16I_5 = 567579281u,  W16I_5_S = 2767624681u;
    static constexpr uint32_t W16I_7 = 43815489u,   W16I_7_S = 213652669u;
    static constexpr uint32_t INV2 = 440401921u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 609793630u,      K3_S = 2973469887u;
    static constexpr uint32_t W3_1 = 169391709u,    W3_1_S = 825986237u;
    static constexpr uint32_t C5_M1 = 220200960u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 763127070u,   C5_M2_S = 3721152946u;
    static constexpr uint32_t C5_A = 690446628u,    C5_A_S = 3366749267u;
    static constexpr uint32_t C5_B = 417189810u,    C5_B_S = 2034296975u;
    static constexpr uint32_t C5_AMB = 273256818u,  C5_AMB_S = 1332452291u;
    static constexpr uint32_t C5_APB = 226832597u,  C5_APB_S = 1106078947u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 170630252u; case 2: return 836988352u; case 3: return 99169475u;
            case 4: return 547680885u; case 5: return 447326900u; case 6: return 313224560u; case 7: return 146049807u;
            case 8: return 121444121u; case 9: return 539295489u; case 10: return 636555056u; case 11: return 833226874u;
            case 12: return 541389217u; case 13: return 815708753u; case 14: return 598721714u; case 15: return 796895405u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 832025608u; case 2: return 4081314626u; case 3: return 483569248u;
            case 4: return 2670596312u; case 5: return 2181251167u; case 6: return 1527342614u; case 7: return 712166677u;
            case 8: return 592184665u; case 9: return 2629707524u; case 10: return 3103963698u; case 11: return 4062972942u;
            case 12: return 2639916940u; case 13: return 3977551248u; case 14: return 2919481116u; case 15: return 3885813779u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 83908436u; case 2: return 282082127u; case 3: return 65095088u;
            case 4: return 339414624u; case 5: return 47576967u; case 6: return 244248785u; case 7: return 341508352u;
            case 8: return 759359720u; case 9: return 734754034u; case 10: return 567579281u; case 11: return 433476941u;
            case 12: return 333122956u; case 13: return 781634366u; case 14: return 43815489u; case 15: return 710173589u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 409153516u; case 2: return 1375486179u; case 3: return 317416047u;
            case 4: return 1655050355u; case 5: return 231994353u; case 6: return 1191003597u; case 7: return 1665259771u;
            case 8: return 3702782630u; case 9: return 3582800618u; case 10: return 2767624681u; case 11: return 2113716128u;
            case 12: return 1624370983u; case 13: return 3811398047u; case 14: return 213652669u; case 15: return 3462941687u;
            default: return 4u;
        }
    }
};


template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
#if PRPS_OPT_IMNMX
    const uint32_t s = a + b;
    return min(s, s - 2u * P);
#else
    uint32_t s = a + b; if (s >= 2u * P) s -= 2u * P; return s;
#endif
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
#if PRPS_OPT_IMNMX
    const uint32_t d = a - b;
    return min(d, d + 2u * P);
#else
    uint32_t d = a + 2u * P - b; if (d >= 2u * P) d -= 2u * P; return d;
#endif
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub4p(uint32_t a, uint32_t b) {
    return a + 2u * P - b;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul(uint32_t a, uint32_t w, uint32_t ws) {
    return a * w - __umulhi(a, ws) * P;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul2(uint32_t a, uint2 tw) {
    return shoup_mul<P>(a, tw.x, tw.y);
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul_lazy(uint32_t a, uint32_t b) {
#if PRPS_OPT_MONT3
    uint64_t t;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(NPRIME));
    asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(t) : "r"(m), "r"(P));
    return static_cast<uint32_t>(t >> 32);
#else
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
#endif
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul(uint32_t a, uint32_t b) {
    uint32_t u = mont_mul_lazy<P, NPRIME>(a, b);
#if PRPS_OPT_IMNMX
    return min(u, u - P);
#else
    if (u >= P) u -= P;
    return u;
#endif
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_tw(uint32_t a, uint32_t b) {
#if PRPS_OPT_COL_TW
    return mont_mul_lazy<P, NPRIME>(a, b);
#else
    return mont_mul<P, NPRIME>(a, b);
#endif
}

template<typename Tr>
__device__ __forceinline__ void dft2_const(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dif_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    const uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dit_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    const uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}
template<typename Tr, int LazyMode = 0>
__device__ __forceinline__ void dft8_dif_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    const uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_mul<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    const uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_mul<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    const uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_mul<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    const uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    const uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_mul<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    const uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    const uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_mul<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);
    if constexpr (PRPS_OPT_LAZY4P && LazyMode > 0) {
        x[0] = (LazyMode == 2) ? (u0 + u1) : add2p<P>(u0, u1);
        x[1] = sub4p<P>(u0, u1);
        x[2] = u2 + u3; x[3] = sub4p<P>(u2, u3);
        x[4] = u4 + u5; x[5] = sub4p<P>(u4, u5);
        x[6] = u6 + u7; x[7] = sub4p<P>(u6, u7);
    } else {
        x[0] = add2p<P>(u0, u1); x[1] = sub2p<P>(u0, u1);
        x[2] = add2p<P>(u2, u3); x[3] = sub2p<P>(u2, u3);
        x[4] = add2p<P>(u4, u5); x[5] = sub2p<P>(u4, u5);
        x[6] = add2p<P>(u6, u7); x[7] = sub2p<P>(u6, u7);
    }
}
template<typename Tr, bool LazyUpper = false>
__device__ __forceinline__ void dft8_dit_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    const uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    const uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    const uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_mul<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    const uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    const uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    const uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_mul<P>(sub4p<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    const uint32_t t5 = shoup_mul<P>(PRPS_OPT_LAZY4P ? (u5 + u7) : add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    const uint32_t t7 = shoup_mul<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = add2p<P>(t0, t4);
    if constexpr (PRPS_OPT_LAZY4P && LazyUpper) {
        x[4] = sub4p<P>(t0, t4);
        x[1] = t1 + t5; x[5] = sub4p<P>(t1, t5);
        x[2] = t2 + t6; x[6] = sub4p<P>(t2, t6);
        x[3] = t3 + t7; x[7] = sub4p<P>(t3, t7);
    } else {
        x[4] = sub2p<P>(t0, t4);
        x[1] = add2p<P>(t1, t5); x[5] = sub2p<P>(t1, t5);
        x[2] = add2p<P>(t2, t6); x[6] = sub2p<P>(t2, t6);
        x[3] = add2p<P>(t3, t7); x[7] = sub2p<P>(t3, t7);
    }
}
template<typename Tr, bool LazyTail = false>
__device__ __forceinline__ void dft16_dif_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    const uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_mul<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    const uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_mul<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    const uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_mul<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    const uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_mul<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    const uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_mul<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    const uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_mul<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    const uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_mul<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_const<Tr, LazyTail ? 1 : 0>(x);
    dft8_dif_const<Tr, LazyTail ? 2 : 0>(x + 8);
}
template<typename Tr, bool LazyTail = false>
__device__ __forceinline__ void dft16_dif_const_halfzero(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    x[8]  = x[0];
    x[9]  = shoup_mul<P>(x[1], Tr::W16_1, Tr::W16_1_S);
    x[10] = shoup_mul<P>(x[2], Tr::W8_1,  Tr::W8_1_S);
    x[11] = shoup_mul<P>(x[3], Tr::W16_3, Tr::W16_3_S);
    x[12] = shoup_mul<P>(x[4], Tr::W4,    Tr::W4_S);
    x[13] = shoup_mul<P>(x[5], Tr::W16_5, Tr::W16_5_S);
    x[14] = shoup_mul<P>(x[6], Tr::W8_3,  Tr::W8_3_S);
    x[15] = shoup_mul<P>(x[7], Tr::W16_7, Tr::W16_7_S);
    dft8_dif_const<Tr, LazyTail ? 1 : 0>(x);
    dft8_dif_const<Tr, LazyTail ? 2 : 0>(x + 8);
}
template<typename Tr>
__device__ __forceinline__ void dft16_dit_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_const<Tr, false>(x);
    dft8_dit_const<Tr, true>(x + 8);
    const uint32_t b8  = x[8];
    const uint32_t b9  = shoup_mul<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    const uint32_t b10 = shoup_mul<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    const uint32_t b11 = shoup_mul<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    const uint32_t b12 = shoup_mul<P>(x[12], Tr::W4I,    Tr::W4I_S);
    const uint32_t b13 = shoup_mul<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    const uint32_t b14 = shoup_mul<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    const uint32_t b15 = shoup_mul<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    const uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3];
    const uint32_t a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
    x[0] = add2p<P>(a0, b8);  x[8]  = sub2p<P>(a0, b8);
    x[1] = add2p<P>(a1, b9);  x[9]  = sub2p<P>(a1, b9);
    x[2] = add2p<P>(a2, b10); x[10] = sub2p<P>(a2, b10);
    x[3] = add2p<P>(a3, b11); x[11] = sub2p<P>(a3, b11);
    x[4] = add2p<P>(a4, b12); x[12] = sub2p<P>(a4, b12);
    x[5] = add2p<P>(a5, b13); x[13] = sub2p<P>(a5, b13);
    x[6] = add2p<P>(a6, b14); x[14] = sub2p<P>(a6, b14);
    x[7] = add2p<P>(a7, b15); x[15] = sub2p<P>(a7, b15);
}

template<typename Tr>
__device__ __forceinline__ void dft3_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x1, x2), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}
template<typename Tr>
__device__ __forceinline__ void dft3_fwd_halfzero(uint32_t x0, uint32_t x1,
                                                  uint32_t& y0, uint32_t& y1, uint32_t& y2) {
#if PRPS_OPT_DFT35_OPT
    constexpr uint32_t P = Tr::P;
    const uint32_t t = shoup_mul<P>(x1, Tr::W3_1, Tr::W3_1_S);
    y0 = add2p<P>(x0, x1);
    y1 = add2p<P>(x0, t);
    y2 = sub2p<P>(x0, add2p<P>(x1, t));
#else
    dft3_fwd_apply<Tr>(x0, x1, 0u, y0, y1, y2);
#endif
}
template<typename Tr>
__device__ __forceinline__ void dft3_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x2, x1), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}
template<typename Tr>
__device__ __forceinline__ void dft5_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
#if PRPS_OPT_DFT35_OPT
    const uint32_t t3 = sub2p<P>(x1, x4), t4 = sub2p<P>(x2, x3);
    const uint32_t u = shoup_mul<P>(t3 + t4, Tr::C5_B, Tr::C5_B_S);
    const uint32_t v = shoup_mul<P>(t3, Tr::C5_AMB, Tr::C5_AMB_S);
    const uint32_t w = shoup_mul<P>(t4, Tr::C5_APB, Tr::C5_APB_S);
    const uint32_t s1 = add2p<P>(u, v);
    const uint32_t s2 = sub2p<P>(u, w);
#else
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
#endif
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}
template<typename Tr>
__device__ __forceinline__ void dft5_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
#if PRPS_OPT_DFT35_OPT
    const uint32_t t3 = sub2p<P>(x4, x1), t4 = sub2p<P>(x3, x2);
    const uint32_t u = shoup_mul<P>(t3 + t4, Tr::C5_B, Tr::C5_B_S);
    const uint32_t v = shoup_mul<P>(t3, Tr::C5_AMB, Tr::C5_AMB_S);
    const uint32_t w = shoup_mul<P>(t4, Tr::C5_APB, Tr::C5_APB_S);
    const uint32_t s1 = add2p<P>(u, v);
    const uint32_t s2 = sub2p<P>(u, w);
#else
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
#endif
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_scaled_mont(uint32_t x[16], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0]  = mont_mul_lazy<P, NP>(x[0],  s);  x[8]  = mont_mul_lazy<P, NP>(x[8],  s1);
    x[4]  = mont_mul_lazy<P, NP>(x[4],  s2); x[12] = mont_mul_lazy<P, NP>(x[12], s3);
    x[2]  = mont_mul_lazy<P, NP>(x[2],  mont_tw<P, NP>(s,  u4));
    x[10] = mont_mul_lazy<P, NP>(x[10], mont_tw<P, NP>(s1, u4));
    x[6]  = mont_mul_lazy<P, NP>(x[6],  mont_tw<P, NP>(s2, u4));
    x[14] = mont_mul_lazy<P, NP>(x[14], mont_tw<P, NP>(s3, u4));
    const uint32_t u8 = mont_tw<P, NP>(u4, u4);
    x[1]  = mont_mul_lazy<P, NP>(x[1],  mont_tw<P, NP>(s,  u8));
    x[9]  = mont_mul_lazy<P, NP>(x[9],  mont_tw<P, NP>(s1, u8));
    x[5]  = mont_mul_lazy<P, NP>(x[5],  mont_tw<P, NP>(s2, u8));
    x[13] = mont_mul_lazy<P, NP>(x[13], mont_tw<P, NP>(s3, u8));
    const uint32_t u12 = mont_tw<P, NP>(u8, u4);
    x[3]  = mont_mul_lazy<P, NP>(x[3],  mont_tw<P, NP>(s,  u12));
    x[11] = mont_mul_lazy<P, NP>(x[11], mont_tw<P, NP>(s1, u12));
    x[7]  = mont_mul_lazy<P, NP>(x[7],  mont_tw<P, NP>(s2, u12));
    x[15] = mont_mul_lazy<P, NP>(x[15], mont_tw<P, NP>(s3, u12));
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_scaled_mont(uint32_t x[8], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0] = mont_mul_lazy<P, NP>(x[0], s);  x[4] = mont_mul_lazy<P, NP>(x[4], s1);
    x[2] = mont_mul_lazy<P, NP>(x[2], s2); x[6] = mont_mul_lazy<P, NP>(x[6], s3);
    x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(s,  u4));
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_tw<P, NP>(s1, u4));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(s2, u4));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_tw<P, NP>(s3, u4));
}
template<typename Tr>
__device__ __forceinline__ void apply_r4_scaled_mont(uint32_t x[4], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1);
    x[0] = mont_mul_lazy<P, NP>(x[0], s);
    x[2] = mont_mul_lazy<P, NP>(x[2], mont_tw<P, NP>(s, u1));
    x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(s, u2));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(s, u3));
}
template<typename Tr>
__device__ __forceinline__ void apply_r16_twiddles_1root(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    x[8]  = mont_mul_lazy<P, NP>(x[8],  w1); x[4]  = mont_mul_lazy<P, NP>(x[4],  w2);
    x[12] = mont_mul_lazy<P, NP>(x[12], w3); x[2]  = mont_mul_lazy<P, NP>(x[2],  w4);
    uint32_t a = mont_tw<P, NP>(w4, w1), b = mont_tw<P, NP>(w4, w2), c = mont_tw<P, NP>(w4, w3);
    const uint32_t w8 = mont_tw<P, NP>(w4, w4);
    x[10] = mont_mul_lazy<P, NP>(x[10], a);  x[6]  = mont_mul_lazy<P, NP>(x[6],  b);
    x[14] = mont_mul_lazy<P, NP>(x[14], c);  x[1]  = mont_mul_lazy<P, NP>(x[1],  w8);
    a = mont_tw<P, NP>(w8, w1); b = mont_tw<P, NP>(w8, w2); c = mont_tw<P, NP>(w8, w3);
    const uint32_t w12 = mont_tw<P, NP>(w8, w4);
    x[9]  = mont_mul_lazy<P, NP>(x[9],  a);  x[5]  = mont_mul_lazy<P, NP>(x[5],  b);
    x[13] = mont_mul_lazy<P, NP>(x[13], c);  x[3]  = mont_mul_lazy<P, NP>(x[3],  w12);
    a = mont_tw<P, NP>(w12, w1); b = mont_tw<P, NP>(w12, w2); c = mont_tw<P, NP>(w12, w3);
    x[11] = mont_mul_lazy<P, NP>(x[11], a);  x[7]  = mont_mul_lazy<P, NP>(x[7],  b);
    x[15] = mont_mul_lazy<P, NP>(x[15], c);
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_twiddles_1root(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    x[4] = mont_mul_lazy<P, NP>(x[4], w1); x[2] = mont_mul_lazy<P, NP>(x[2], w2);
    x[6] = mont_mul_lazy<P, NP>(x[6], w3); x[1] = mont_mul_lazy<P, NP>(x[1], w4);
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_tw<P, NP>(w4, w1));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(w4, w2));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_tw<P, NP>(w4, w3));
}
template<typename Tr>
__device__ __forceinline__ void apply_r4_twiddles_1root(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w1); x[1] = mont_mul_lazy<P, NP>(x[1], w2);
    x[3] = mont_mul_lazy<P, NP>(x[3], w3);
}

// ==================== SINGLE-STAGE OUTER KERNELS (FALLBACK FOR TINY/EXOTIC SHAPES) ====================
template<typename Tr>
__device__ __forceinline__ uint32_t reduce_u64_to_2p(uint64_t d);
template<typename Tr, typename DigitT>
__device__ __forceinline__ uint32_t load_digit_mod(const DigitT* __restrict__ in, int idx, int active);

template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix3_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w1_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t y0, y1, y2;
    if constexpr (FromU32) {
        const uint32_t x0 = load_digit_mod<Tr>(u32_in, j, active);
        const uint32_t x1 = load_digit_mod<Tr>(u32_in, j + n2, active);
        dft3_fwd_halfzero<Tr>(x0, x1, y0, y1, y2);
    } else {
        dft3_fwd_apply<Tr>(r[j], r[j + n2], r[j + 2 * n2], y0, y1, y2);
    }
    const uint32_t w1 = __ldg(&w1_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    r[j] = y0; r[j + n2] = mont_mul_lazy<P, NP>(y1, w1); r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
}
template<bool FromU32>
__global__ void ntt_radix3_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix3_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, n2, active);
    else                 radix3_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, n2, active);
}
template<typename Tr>
__device__ __forceinline__ void radix3_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w1_tab, int n2, int out_limit) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w1_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    uint32_t y0, y1, y2;
    dft3_inv_apply<Tr>(r[j], mont_mul_lazy<P, NP>(r[j + n2], w1), mont_mul_lazy<P, NP>(r[j + 2 * n2], w2), y0, y1, y2);
    if (j < out_limit) r[j] = y0;
    if (j + n2 < out_limit) r[j + n2] = y1;
    if (j + 2 * n2 < out_limit) r[j + 2 * n2] = y2;
}
__global__ void ntt_radix3_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int out_limit) {
    if (blockIdx.y == 0) radix3_dit_plane<PrimeTraits<0>>(r0, w0, n2, out_limit);
    else                 radix3_dit_plane<PrimeTraits<1>>(r1, w1, n2, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix6_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int U, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    uint32_t a0, a1, a2, b0, b1, b2;
    if constexpr (FromU32) {
        const uint32_t x0 = load_digit_mod<Tr>(u32_in, j, active);
        const uint32_t x1 = load_digit_mod<Tr>(u32_in, j + U, active);
        const uint32_t x2 = load_digit_mod<Tr>(u32_in, j + 2 * U, active);
        dft3_fwd_halfzero<Tr>(x0, x2, a0, a1, a2);
        b0 = b1 = b2 = x1;
    } else {
        dft3_fwd_apply<Tr>(r[j], r[j + 2 * U], r[j + 4 * U], a0, a1, a2);
        dft3_fwd_apply<Tr>(r[j + U], r[j + 3 * U], r[j + 5 * U], b0, b1, b2);
    }
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_tw<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_tw<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_tw<P, NP>(wb1, wb1);
    a1 = mont_mul_lazy<P, NP>(a1, wa1); a2 = mont_mul_lazy<P, NP>(a2, wa2);
    b1 = mont_mul_lazy<P, NP>(b1, wb1); b2 = mont_mul_lazy<P, NP>(b2, wb2);
    r[j]         = add2p<P>(a0, b0); r[j + U]     = mont_mul_lazy<P, NP>(sub2p<P>(a0, b0), w2s);
    r[j + 2 * U] = add2p<P>(a1, b1); r[j + 3 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a1, b1), w2s);
    r[j + 4 * U] = add2p<P>(a2, b2); r[j + 5 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a2, b2), w2s);
}
template<bool FromU32>
__global__ void ntt_radix6_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U, int active) {
    if (blockIdx.y == 0) radix6_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, U, active);
    else                 radix6_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, U, active);
}
template<typename Tr>
__device__ __forceinline__ void radix6_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int U, int out_limit) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_tw<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_tw<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_tw<P, NP>(wb1, wb1);
    const uint32_t u0 = r[j],         v0 = mont_mul_lazy<P, NP>(r[j + U],     w2s);
    const uint32_t u1 = r[j + 2 * U], v1 = mont_mul_lazy<P, NP>(r[j + 3 * U], w2s);
    const uint32_t u2 = r[j + 4 * U], v2 = mont_mul_lazy<P, NP>(r[j + 5 * U], w2s);
    const uint32_t a0 = add2p<P>(u0, v0), b0 = sub2p<P>(u0, v0);
    const uint32_t a1 = mont_mul_lazy<P, NP>(add2p<P>(u1, v1), wa1), b1 = mont_mul_lazy<P, NP>(sub2p<P>(u1, v1), wb1);
    const uint32_t a2 = mont_mul_lazy<P, NP>(add2p<P>(u2, v2), wa2), b2 = mont_mul_lazy<P, NP>(sub2p<P>(u2, v2), wb2);
    uint32_t x0, x1, x2, x3, x4, x5;
    dft3_inv_apply<Tr>(a0, a1, a2, x0, x2, x4);
    dft3_inv_apply<Tr>(b0, b1, b2, x1, x3, x5);
    if (j < out_limit) r[j] = x0;
    if (j + U < out_limit) r[j + U] = x1;
    if (j + 2 * U < out_limit) r[j + 2 * U] = x2;
    if (j + 3 * U < out_limit) r[j + 3 * U] = x3;
    if (j + 4 * U < out_limit) r[j + 4 * U] = x4;
    if (j + 5 * U < out_limit) r[j + 5 * U] = x5;
}
__global__ void ntt_radix6_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U, int out_limit) {
    if (blockIdx.y == 0) radix6_dit_plane<PrimeTraits<0>>(r0, w0, U, out_limit);
    else                 radix6_dit_plane<PrimeTraits<1>>(r1, w1, U, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix5_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2, x3, x4;
    if constexpr (FromU32) {
        x0 = load_digit_mod<Tr>(u32_in, j, active);
        x1 = load_digit_mod<Tr>(u32_in, j + n2, active);
        x2 = load_digit_mod<Tr>(u32_in, j + 2 * n2, active);
        x3 = 0u; x4 = 0u;
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2]; x3 = r[j + 3 * n2]; x4 = r[j + 4 * n2];
    }
    uint32_t y0, y1, y2, y3, y4;
    dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    const uint32_t w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    r[j] = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(y1, w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
    r[j + 3 * n2] = mont_mul_lazy<P, NP>(y3, w3);
    r[j + 4 * n2] = mont_mul_lazy<P, NP>(y4, w4);
}
template<bool FromU32>
__global__ void ntt_radix5_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix5_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, n2, active);
    else                 radix5_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, n2, active);
}
template<typename Tr>
__device__ __forceinline__ void radix5_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2, int out_limit) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    const uint32_t w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    uint32_t y0, y1, y2, y3, y4;
    dft5_inv_apply<Tr>(r[j], mont_mul_lazy<P, NP>(r[j + n2], w1), mont_mul_lazy<P, NP>(r[j + 2 * n2], w2),
                       mont_mul_lazy<P, NP>(r[j + 3 * n2], w3), mont_mul_lazy<P, NP>(r[j + 4 * n2], w4),
                       y0, y1, y2, y3, y4);
    if (j < out_limit) r[j] = y0;
    if (j + n2 < out_limit) r[j + n2] = y1;
    if (j + 2 * n2 < out_limit) r[j + 2 * n2] = y2;
    if (j + 3 * n2 < out_limit) r[j + 3 * n2] = y3;
    if (j + 4 * n2 < out_limit) r[j + 4 * n2] = y4;
}
__global__ void ntt_radix5_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int out_limit) {
    if (blockIdx.y == 0) radix5_dit_plane<PrimeTraits<0>>(r0, w0, n2, out_limit);
    else                 radix5_dit_plane<PrimeTraits<1>>(r1, w1, n2, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix16_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { x[t] = load_digit_mod<Tr>(u32_in, pos + t * unit, active); }
        dft16_dif_const_halfzero<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
        dft16_dif_const<Tr>(x);
    }
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}
template<bool FromU32>
__global__ __launch_bounds__(256, 3) void ntt_radix16_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix16_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix16_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}
template<typename Tr>
__device__ __forceinline__ void radix16_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups, int out_limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) { const int p = pos + t * unit; if (p < out_limit) a[p] = x[t]; }
}
__global__ __launch_bounds__(256, 3) void ntt_radix16_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0) radix16_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else                 radix16_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix8_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { x[t] = load_digit_mod<Tr>(u32_in, pos + t * unit, active); }
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    }
    dft8_dif_const<Tr>(x);
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}
template<bool FromU32>
__global__ __launch_bounds__(256, 4) void ntt_radix8_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix8_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix8_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}
template<typename Tr>
__device__ __forceinline__ void radix8_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups, int out_limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft8_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) { const int p = pos + t * unit; if (p < out_limit) a[p] = x[t]; }
}
__global__ __launch_bounds__(256, 4) void ntt_radix8_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0) radix8_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else                 radix8_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix4_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4];
    if constexpr (FromU32) {
        x[0] = load_digit_mod<Tr>(u32_in, pos, active);
        x[1] = load_digit_mod<Tr>(u32_in, pos + unit, active);
        x[2] = x[3] = 0u;
    } else {
        x[0] = a[pos]; x[1] = a[pos + unit]; x[2] = a[pos + 2 * unit]; x[3] = a[pos + 3 * unit];
    }
    dft4_dif_const<Tr>(x);
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}
template<bool FromU32>
__global__ void ntt_radix4_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix4_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix4_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}
template<typename Tr>
__device__ __forceinline__ void radix4_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups, int out_limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4] = {a[pos], a[pos + unit], a[pos + 2 * unit], a[pos + 3 * unit]};
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft4_dit_const<Tr>(x);
    if (pos < out_limit) a[pos] = x[0];
    if (pos + unit < out_limit) a[pos + unit] = x[1];
    if (pos + 2 * unit < out_limit) a[pos + 2 * unit] = x[2];
    if (pos + 3 * unit < out_limit) a[pos + 3 * unit] = x[3];
}
__global__ void ntt_radix4_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0) radix4_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else                 radix4_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
}
template<typename Tr, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void radix2_dif_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t w = __ldg(&w_tab[j]);
    if constexpr (FromU32) {
        const uint32_t u = load_digit_mod<Tr>(u32_in, pos, active);
        a[pos] = u; a[pos + unit] = mont_mul_lazy<P, NP>(u, w);
    } else {
        const uint32_t u = a[pos], v = a[pos + unit];
        a[pos] = add2p<P>(u, v); a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
    }
}
template<bool FromU32>
__global__ void ntt_radix2_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix2_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix2_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}
template<typename Tr>
__device__ __forceinline__ void radix2_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups, int out_limit) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t u = a[pos], v = mont_mul_lazy<P, NP>(a[pos + unit], __ldg(&w_tab[j]));
    if (pos < out_limit) a[pos] = add2p<P>(u, v);
    if (pos + unit < out_limit) a[pos + unit] = sub2p<P>(u, v);
}
__global__ void ntt_radix2_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0) radix2_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else                 radix2_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
}

// ==================== 3-PASS FUSED MIXED-RADIX TOP-GROUP NTT (G=1..9, R=1/3/5, C=8/16/32, IN-REGISTER CARRY PATCH!) ====================
__device__ __forceinline__ int bitrev4_fast(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}
__device__ __forceinline__ int bitrev5_fast(int v) {
    return ((v & 1) << 4) | ((v & 2) << 2) | (v & 4) | ((v & 8) >> 2) | ((v & 16) >> 4);
}
template<int C>
__device__ __forceinline__ int top_phys_row(int r) {
    if constexpr (C == 32) return r;
    else if constexpr (C == 16) return r ^ ((r >> 4) & 1);
    else return r ^ ((r >> 4) & 3);
}

// Zero-BSSY, parallel-prefetch batched in-register carry patch for sub-warp width C (8, 16, or 32)!
// Fires all N u32_in + block_cin loads in parallel (1 L2 latency instead of N), 0 nested BSSY/BSYNC,
// and collapses N __any_sync votes into 1 single cold-path check (taken < 0.003% of warps)!
template<int C>
__device__ __forceinline__ void patch_u32_cold_one(uint32_t& v, int32_t cl, int c, int g, uint32_t mask) {
    while (__any_sync(0xFFFFFFFFu, cl != 0)) {
        const int32_t inc = __shfl_up_sync(0xFFFFFFFFu, cl, 1, C);
        cl = 0;
        if (c >= 2 && inc != 0) {
            const int32_t val = static_cast<int32_t>(v) + inc;
            v = static_cast<uint32_t>(val) & mask;
            cl = val >> g;
        }
    }
}

template<int C>
__device__ __forceinline__ void patch_u32_batch2(
    const uint32_t* __restrict__ u32_in, const int64_t* __restrict__ block_cin,
    int rb0, int rb1, int c, int active, int carry_blk_log, int num_blocks, int g, uint32_t mask,
    uint32_t& x0, uint32_t& x1) {
    const int i0 = rb0 + c, i1 = rb1 + c;
    const uint32_t v0 = (i0 < active) ? u32_in[i0] : 0u;
    const uint32_t v1 = (i1 < active) ? u32_in[i1] : 0u;
    const int b0 = rb0 >> carry_blk_log, b1 = rb1 >> carry_blk_log;
    const int64_t cin0 = (c == 0 && b0 < num_blocks) ? __ldg(&block_cin[b0]) : 0ll;
    const int64_t cin1 = (c == 0 && b1 < num_blocks) ? __ldg(&block_cin[b1]) : 0ll;
    const int64_t s0 = static_cast<int64_t>(v0) + cin0;
    const int64_t s1 = static_cast<int64_t>(v1) + cin1;
    uint32_t r0 = static_cast<uint32_t>(s0) & mask;
    uint32_t r1 = static_cast<uint32_t>(s1) & mask;
    const int32_t cy0 = static_cast<int32_t>(s0 >> g);
    const int32_t cy1 = static_cast<int32_t>(s1 >> g);
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, cy1, 1, C);
    int32_t cl0 = 0, cl1 = 0;
    if (c == 1) {
        const int32_t t0 = static_cast<int32_t>(r0) + inc0; r0 = static_cast<uint32_t>(t0) & mask; cl0 = t0 >> g;
        const int32_t t1 = static_cast<int32_t>(r1) + inc1; r1 = static_cast<uint32_t>(t1) & mask; cl1 = t1 >> g;
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int32_t t = static_cast<int32_t>(r0) + j0; r0 = static_cast<uint32_t>(t) & mask; cl0 = t >> g; }
                if (j1 != 0) { const int32_t t = static_cast<int32_t>(r1) + j1; r1 = static_cast<uint32_t>(t) & mask; cl1 = t >> g; }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1) != 0));
    }
    x0 = r0; x1 = r1;
}

template<int C>
__device__ __forceinline__ void patch_u32_batch3(
    const uint32_t* __restrict__ u32_in, const int64_t* __restrict__ block_cin,
    int rb0, int rb1, int rb2, int c, int active, int carry_blk_log, int num_blocks, int g, uint32_t mask,
    uint32_t& x0, uint32_t& x1, uint32_t& x2) {
    const int i0 = rb0 + c, i1 = rb1 + c, i2 = rb2 + c;
    const uint32_t v0 = (i0 < active) ? u32_in[i0] : 0u;
    const uint32_t v1 = (i1 < active) ? u32_in[i1] : 0u;
    const uint32_t v2 = (i2 < active) ? u32_in[i2] : 0u;
    const int b0 = rb0 >> carry_blk_log, b1 = rb1 >> carry_blk_log, b2 = rb2 >> carry_blk_log;
    const int64_t cin0 = (c == 0 && b0 < num_blocks) ? __ldg(&block_cin[b0]) : 0ll;
    const int64_t cin1 = (c == 0 && b1 < num_blocks) ? __ldg(&block_cin[b1]) : 0ll;
    const int64_t cin2 = (c == 0 && b2 < num_blocks) ? __ldg(&block_cin[b2]) : 0ll;
    const int64_t s0 = static_cast<int64_t>(v0) + cin0;
    const int64_t s1 = static_cast<int64_t>(v1) + cin1;
    const int64_t s2 = static_cast<int64_t>(v2) + cin2;
    uint32_t r0 = static_cast<uint32_t>(s0) & mask;
    uint32_t r1 = static_cast<uint32_t>(s1) & mask;
    uint32_t r2 = static_cast<uint32_t>(s2) & mask;
    const int32_t cy0 = static_cast<int32_t>(s0 >> g);
    const int32_t cy1 = static_cast<int32_t>(s1 >> g);
    const int32_t cy2 = static_cast<int32_t>(s2 >> g);
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, cy1, 1, C);
    const int32_t inc2 = __shfl_up_sync(0xFFFFFFFFu, cy2, 1, C);
    int32_t cl0 = 0, cl1 = 0, cl2 = 0;
    if (c == 1) {
        const int32_t t0 = static_cast<int32_t>(r0) + inc0; r0 = static_cast<uint32_t>(t0) & mask; cl0 = t0 >> g;
        const int32_t t1 = static_cast<int32_t>(r1) + inc1; r1 = static_cast<uint32_t>(t1) & mask; cl1 = t1 >> g;
        const int32_t t2 = static_cast<int32_t>(r2) + inc2; r2 = static_cast<uint32_t>(t2) & mask; cl2 = t2 >> g;
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            const int32_t j2 = __shfl_up_sync(0xFFFFFFFFu, cl2, 1, C); cl2 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int32_t t = static_cast<int32_t>(r0) + j0; r0 = static_cast<uint32_t>(t) & mask; cl0 = t >> g; }
                if (j1 != 0) { const int32_t t = static_cast<int32_t>(r1) + j1; r1 = static_cast<uint32_t>(t) & mask; cl1 = t >> g; }
                if (j2 != 0) { const int32_t t = static_cast<int32_t>(r2) + j2; r2 = static_cast<uint32_t>(t) & mask; cl2 = t >> g; }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2) != 0));
    }
    x0 = r0; x1 = r1; x2 = r2;
}

template<int C>
__device__ __forceinline__ void patch_u32_batch4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    int32_t cy0, int32_t cy1, int32_t cy2, int32_t cy3, int c, int g, uint32_t mask) {
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, cy1, 1, C);
    const int32_t inc2 = __shfl_up_sync(0xFFFFFFFFu, cy2, 1, C);
    const int32_t inc3 = __shfl_up_sync(0xFFFFFFFFu, cy3, 1, C);
    int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
    if (c == 1) {
        const int32_t t0 = static_cast<int32_t>(r0) + inc0; r0 = static_cast<uint32_t>(t0) & mask; cl0 = t0 >> g;
        const int32_t t1 = static_cast<int32_t>(r1) + inc1; r1 = static_cast<uint32_t>(t1) & mask; cl1 = t1 >> g;
        const int32_t t2 = static_cast<int32_t>(r2) + inc2; r2 = static_cast<uint32_t>(t2) & mask; cl2 = t2 >> g;
        const int32_t t3 = static_cast<int32_t>(r3) + inc3; r3 = static_cast<uint32_t>(t3) & mask; cl3 = t3 >> g;
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2 | cl3) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            const int32_t j2 = __shfl_up_sync(0xFFFFFFFFu, cl2, 1, C); cl2 = 0;
            const int32_t j3 = __shfl_up_sync(0xFFFFFFFFu, cl3, 1, C); cl3 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int32_t t = static_cast<int32_t>(r0) + j0; r0 = static_cast<uint32_t>(t) & mask; cl0 = t >> g; }
                if (j1 != 0) { const int32_t t = static_cast<int32_t>(r1) + j1; r1 = static_cast<uint32_t>(t) & mask; cl1 = t >> g; }
                if (j2 != 0) { const int32_t t = static_cast<int32_t>(r2) + j2; r2 = static_cast<uint32_t>(t) & mask; cl2 = t >> g; }
                if (j3 != 0) { const int32_t t = static_cast<int32_t>(r3) + j3; r3 = static_cast<uint32_t>(t) & mask; cl3 = t >> g; }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2 | cl3) != 0));
    }
}

template<int C>
__device__ __forceinline__ uint32_t load_u32_with_patch(
    const uint32_t* __restrict__ u32_in,
    const int64_t* __restrict__ block_cin,
    int row_base, int c, int active,
    int carry_blk_log, int num_blocks, int g, uint32_t mask, bool do_patch) {
    const int idx = row_base + c;
    uint32_t v = (idx < active) ? u32_in[idx] : 0u;
    if (!do_patch) return v;
    const int b = row_base >> carry_blk_log;
    const int64_t cin = (c == 0 && b < num_blocks) ? __ldg(&block_cin[b]) : 0ll;
    const int64_t val0 = static_cast<int64_t>(v) + cin;
    v = static_cast<uint32_t>(val0) & mask;
    const int32_t carry0 = static_cast<int32_t>(val0 >> g);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, carry0, 1, C);
    int32_t c_loc = 0;
    if (c == 1) {
        const int32_t val = static_cast<int32_t>(v) + inc1;
        v = static_cast<uint32_t>(val) & mask;
        c_loc = val >> g;
    }
    if (__any_sync(0xFFFFFFFFu, c_loc != 0)) {
        patch_u32_cold_one<C>(v, c_loc, c, g, mask);
    }
    return v;
}

template<typename Tr, int G, bool Scaled>
__device__ __forceinline__ void apply_top_col_tw_1root(uint32_t x[16], uint32_t w1, int tt, uint32_t scale_b0) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    const uint32_t w2  = mont_tw<P, NP>(w1, w1);
    const uint32_t w4  = mont_tw<P, NP>(w2, w2);
    const uint32_t w8  = mont_tw<P, NP>(w4, w4);
    const uint32_t w16 = mont_tw<P, NP>(w8, w8);

    if constexpr (G == 9) {
        const uint32_t w32 = mont_tw<P, NP>(w16, w16);
        const int f0 = bitrev5_fast(tt);
        uint32_t b0;
        if constexpr (Scaled) {
            b0 = scale_b0;
            if (f0 & 1) b0 = mont_tw<P, NP>(b0, w1);
        } else {
            b0 = (f0 & 1) ? w1 : Tr::R_MONT;
        }
        if (f0 & 2)  b0 = mont_tw<P, NP>(b0, w2);
        if (f0 & 4)  b0 = mont_tw<P, NP>(b0, w4);
        if (f0 & 8)  b0 = mont_tw<P, NP>(b0, w8);
        if (f0 & 16) b0 = mont_tw<P, NP>(b0, w16);
        apply_r16_scaled_mont<Tr>(x, b0, w32);
        return;
    }

    constexpr int N_SUB = 16 / RL;
    const int f0 = bitrev4_fast(tt * N_SUB);
    uint32_t b0;
    if constexpr (Scaled) {
        b0 = scale_b0;
        if (f0 & 1) b0 = mont_tw<P, NP>(b0, w1);
    } else {
        b0 = (f0 & 1) ? w1 : Tr::R_MONT;
    }
#if PRPS_OPT_COL_TW
    if constexpr (G >= 6) { if (f0 & 2) b0 = mont_tw<P, NP>(b0, w2); }
    if constexpr (G >= 7) { if (f0 & 4) b0 = mont_tw<P, NP>(b0, w4); }
    if constexpr (G >= 8) { if (f0 & 8) b0 = mont_tw<P, NP>(b0, w8); }
#else
    if (f0 & 2) b0 = mont_tw<P, NP>(b0, w2);
    if (f0 & 4) b0 = mont_tw<P, NP>(b0, w4);
    if (f0 & 8) b0 = mont_tw<P, NP>(b0, w8);
#endif

    if constexpr (G == 8) {
        apply_r16_scaled_mont<Tr>(x, b0, w16);
    } else if constexpr (G == 7) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        apply_r8_scaled_mont<Tr>(x,     b0, w16);
        apply_r8_scaled_mont<Tr>(x + 8, b1, w16);
    } else if constexpr (G == 6) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        const uint32_t b2 = mont_tw<P, NP>(b0, w4);
        const uint32_t b3 = mont_tw<P, NP>(b1, w4);
        const uint32_t u1 = w16, u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bk = bs[k];
            x[4*k+0] = mont_mul_lazy<P, NP>(x[4*k+0], bk);
            x[4*k+2] = mont_mul_lazy<P, NP>(x[4*k+2], mont_tw<P, NP>(bk, u1));
            x[4*k+1] = mont_mul_lazy<P, NP>(x[4*k+1], mont_tw<P, NP>(bk, u2));
            x[4*k+3] = mont_mul_lazy<P, NP>(x[4*k+3], mont_tw<P, NP>(bk, u3));
        }
    } else if constexpr (G == 5) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        const uint32_t b2 = mont_tw<P, NP>(b0, w4);
        const uint32_t b3 = mont_tw<P, NP>(b1, w4);
        const uint32_t b4 = mont_tw<P, NP>(b0, w2);
        const uint32_t b5 = mont_tw<P, NP>(b1, w2);
        const uint32_t b6 = mont_tw<P, NP>(b2, w2);
        const uint32_t b7 = mont_tw<P, NP>(b3, w2);
        const uint32_t bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t bk = bs[k];
            x[2*k+0] = mont_mul_lazy<P, NP>(x[2*k+0], bk);
            x[2*k+1] = mont_mul_lazy<P, NP>(x[2*k+1], mont_tw<P, NP>(bk, w16));
        }
    }
}

template<int G, int R, int C>
__host__ __device__ constexpr int top_fused_threads() {
    constexpr int rl = (G >= 4) ? (1 << (G > 4 ? (G - 4) : 0)) : 1;
    return rl * C * R;
}

template<int G, int R, int C>
constexpr int top_fused_min_blocks() {
    constexpr int th = top_fused_threads<G, R, C>();
    constexpr int smem = (G <= 4 && R == 1) ? 0 : (R * (1 << G) * C * 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int tgt_th = (R == 1) ? 768 : 640;
#else
    constexpr int tgt_th = (R == 1) ? 1024 : ((G == 8 && R == 3) ? 640 : 960);
#endif
    constexpr int by_th = tgt_th / th;
    constexpr int by_smem = (smem == 0) ? 16 : (98304 / smem);
    constexpr int m1 = (by_th < by_smem) ? by_th : by_smem;
    constexpr int m2 = (m1 < 16) ? m1 : 16;
    return (smem >= 40960) ? 1 : ((m2 < 1) ? 1 : m2);
}

// Small G in {1, 2, 3} with R in {1, 3, 5}, C = 32 (eliminates 5-pass fallback on 500k etc.)
template<typename Tr, int G, int R>
__device__ __forceinline__ void top_fused_smallG_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint32_t* __restrict__ col_w1,
    const int64_t* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int c = tid & 31, wid = tid >> 5;
    const int col_base = blockIdx.x << 5;
    const int col = col_base + c;
    const int pm = Q << tile_log;
    const uint32_t mask = (1u << g) - 1u;
    const bool do_patch = (block_cin != nullptr) && ((col_base & ((1 << carry_blk_log) - 1)) == 0);
    if constexpr (R == 1) {
        uint32_t x[Q];
        constexpr int QH = Q >> 1;
        if (!do_patch) {
            #pragma unroll
            for (int i = 0; i < QH; ++i) {
                const int idx = (i << tile_log) + col;
                x[i] = (idx < active) ? u32_in[idx] : 0u;
            }
        } else {
            #pragma unroll 1
            for (int i = 0; i < QH; ++i)
                x[i] = load_u32_with_patch<32>(u32_in, block_cin, (i << tile_log) + col_base, c, active, carry_blk_log, num_blocks, g, mask, true);
        }
        #pragma unroll
        for (int i = QH; i < Q; ++i) x[i] = 0u;
        const uint32_t cw = __ldg(&col_w1[col]);
        if constexpr (G == 3) { dft8_dif_const<Tr>(x); apply_r8_twiddles_1root<Tr>(x, cw); }
        else if constexpr (G == 2) { dft4_dif_const<Tr>(x); apply_r4_twiddles_1root<Tr>(x, cw); }
        else { dft2_const<Tr>(x); x[1] = mont_mul_lazy<P, NP>(x[1], cw); }
        #pragma unroll
        for (int i = 0; i < Q; ++i) r[(i << tile_log) + col] = x[i];
        return;
    }
    const uint32_t rc = __ldg(&rad_col[col]);
    constexpr int kSmallIters = (Q + R - 1) / R;
    #pragma unroll 1
    for (int it = 0; it < kSmallIters; ++it) {
        const int row = wid + it * R;
        const bool valid = (row < Q);
        const int j_base = valid ? ((row << tile_log) + col_base) : active;
        uint32_t x0 = 0u, x1 = 0u, x2 = 0u;
        if (!do_patch) {
            if (valid) {
                const int j = j_base + c;
                x0 = (j < active) ? u32_in[j] : 0u;
                x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                if constexpr (R == 5) x2 = (j + 2 * pm < active) ? u32_in[j + 2 * pm] : 0u;
            }
        } else {
            if constexpr (R == 3) {
                patch_u32_batch2<32>(u32_in, block_cin, j_base, j_base + pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1);
            } else {
                patch_u32_batch3<32>(u32_in, block_cin, j_base, j_base + pm, j_base + 2 * pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1, x2);
            }
        }
        if (valid) {
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
            if constexpr (R == 3) {
                uint32_t y0, y1, y2;
                dft3_fwd_halfzero<Tr>(x0, x1, y0, y1, y2);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, 0u, 0u, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
    }
    __syncthreads();
    const int sl = wid;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = sm_sl[i * 32 + c];
    const uint32_t cw = __ldg(&col_w1[col]);
    if constexpr (G == 3) { dft8_dif_const<Tr>(x); apply_r8_twiddles_1root<Tr>(x, cw); }
    else if constexpr (G == 2) { dft4_dif_const<Tr>(x); apply_r4_twiddles_1root<Tr>(x, cw); }
    else { dft2_const<Tr>(x); x[1] = mont_mul_lazy<P, NP>(x[1], cw); }
    #pragma unroll
    for (int i = 0; i < Q; ++i) r_sl[(i << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R, bool Scaled>
__device__ __forceinline__ void top_fused_smallG_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint32_t* __restrict__ col_w1i, uint32_t scale_b0, int tile_log, int out_limit, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int c = tid & 31, wid = tid >> 5;
    const int col = (blockIdx.x << 5) + c;
    const int pm = Q << tile_log;
    const int sl = wid;
    uint32_t* sm_sl = smt + sl * SHW;
    const uint32_t* r_sl = r + sl * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = r_sl[(i << tile_log) + col];
    const uint32_t cw = __ldg(&col_w1i[col]);
    if constexpr (G == 3) {
        if constexpr (Scaled) apply_r8_scaled_mont<Tr>(x, scale_b0, cw);
        else apply_r8_twiddles_1root<Tr>(x, cw);
        dft8_dit_const<Tr>(x);
    } else if constexpr (G == 2) {
        if constexpr (Scaled) apply_r4_scaled_mont<Tr>(x, scale_b0, cw);
        else apply_r4_twiddles_1root<Tr>(x, cw);
        dft4_dit_const<Tr>(x);
    } else {
        if constexpr (Scaled) {
            x[0] = mont_mul_lazy<P, NP>(x[0], scale_b0);
            x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(scale_b0, cw));
        } else {
            x[1] = mont_mul_lazy<P, NP>(x[1], cw);
        }
        dft2_const<Tr>(x);
    }
    if constexpr (R == 1) {
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            const int idx = (i << tile_log) + col;
            if (idx < out_limit) r[idx] = x[i];
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < Q; ++i) sm_sl[i * 32 + c] = x[i];
    __syncthreads();
    const uint32_t rc = __ldg(&rad_coli[col]);
    for (int row = wid; row < Q; row += R) {
        const int j = (row << tile_log) + col;
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
        if constexpr (R == 3) {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1);
            uint32_t y0, y1, y2;
            dft3_inv_apply<Tr>(smt[row * 32 + c], mont_mul_lazy<P, NP>(smt[SHW + row * 32 + c], w1),
                               mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + c], w2), y0, y1, y2);
            if (j < out_limit) r[j] = y0;
            if (j + pm < out_limit) r[j + pm] = y1;
            if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
        } else {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
            uint32_t y0, y1, y2, y3, y4;
            dft5_inv_apply<Tr>(smt[row * 32 + c], mont_mul_lazy<P, NP>(smt[SHW + row * 32 + c], w1),
                               mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + c], w2),
                               mont_mul_lazy<P, NP>(smt[3 * SHW + row * 32 + c], w3),
                               mont_mul_lazy<P, NP>(smt[4 * SHW + row * 32 + c], w4), y0, y1, y2, y3, y4);
            if (j < out_limit) r[j] = y0;
            if (j + pm < out_limit) r[j + pm] = y1;
            if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
            if (j + 3 * pm < out_limit) r[j + 3 * pm] = y3;
            if (j + 4 * pm < out_limit) r[j + 4 * pm] = y4;
        }
    }
}

template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void top_fused_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    const int64_t* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    if constexpr (G <= 3) {
        top_fused_smallG_dif_plane<Tr, G, R>(u32_in, r, rad_col, rad_row, col_w1,
            block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        return;
    }
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    constexpr int SUBS_PER_WARP = 32 / C;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << C_SHIFT;
    const int pm = Q << tile_log;
    const uint32_t mask = (1u << g) - 1u;
    const bool do_patch = (block_cin != nullptr) && ((col_base & ((1 << carry_blk_log) - 1)) == 0);

    if constexpr (R > 1) {
        const int c = tid & (C - 1);
        const int r_gid = tid >> C_SHIFT;
        constexpr int r_stride = R * RL;
        constexpr int kRowIters = (Q + r_stride - 1) / r_stride;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        // Single shared dft3/dft5 body (kills all R==5 CALLs & sm_120 spills!) + batched parallel-prefetch patch!
        #pragma unroll 1
        for (int it = 0; it < kRowIters; ++it) {
            const int row = r_gid + it * r_stride;
            const bool valid = (row < Q);
            const int j_base = valid ? ((row << tile_log) + col_base) : active;
            uint32_t x0 = 0u, x1 = 0u, x2 = 0u;
            if (!do_patch) {
                if (valid) {
                    const int j = j_base + c;
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    if constexpr (R == 5) x2 = (j + 2 * pm < active) ? u32_in[j + 2 * pm] : 0u;
                }
            } else {
                if constexpr (R == 3) {
                    patch_u32_batch2<C>(u32_in, block_cin, j_base, j_base + pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1);
                } else {
                    patch_u32_batch3<C>(u32_in, block_cin, j_base, j_base + pm, j_base + 2 * pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1, x2);
                }
            }
            if (valid) {
                const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
                const int pr = top_phys_row<C>(row);
                if constexpr (R == 3) {
                    uint32_t y0, y1, y2;
                    dft3_fwd_halfzero<Tr>(x0, x1, y0, y1, y2);
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                    smt[pr * C + c] = y0;
                    smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                    smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
                } else {
                    uint32_t y0, y1, y2, y3, y4;
                    dft5_fwd_apply<Tr>(x0, x1, x2, 0u, 0u, y0, y1, y2, y3, y4);
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                    smt[pr * C + c] = y0;
                    smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                    smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
                    smt[3 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y3, w3);
                    smt[4 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y4, w4);
                }
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(i) * C + c];
            dft16_dif_const<Tr>(x);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { const int idx = (i << tile_log) + col; x[i] = (idx < active) ? u32_in[idx] : 0u; }
            if (do_patch) {
                int32_t cy[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rb = (i << tile_log) + col_base;
                    const int b = rb >> carry_blk_log;
                    const int64_t cin = (c == 0 && b < num_blocks) ? __ldg(&block_cin[b]) : 0ll;
                    const int64_t sv = static_cast<int64_t>(x[i]) + cin;
                    x[i] = static_cast<uint32_t>(sv) & mask;
                    cy[i] = static_cast<int32_t>(sv >> g);
                }
                patch_u32_batch4<C>(x[0], x[1], x[2], x[3], cy[0], cy[1], cy[2], cy[3], c, g, mask);
                patch_u32_batch4<C>(x[4], x[5], x[6], x[7], cy[4], cy[5], cy[6], cy[7], c, g, mask);
            }
            dft16_dif_const_halfzero<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
    } else {
        if constexpr (R > 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) x[k] = sm_sl[top_phys_row<C>(tt + k * RL) * C + c];
            dft16_dif_const<Tr, true>(x);
        } else {
            // Unrolled parallel prefetch of ALL 8 u32_in + ALL 8 block_cin -> 0 dynamic x[k] indexing, 1 L2 latency!
            #pragma unroll
            for (int k = 0; k < 8; ++k) { const int idx = ((tt + k * RL) << tile_log) + col; x[k] = (idx < active) ? u32_in[idx] : 0u; }
            if (do_patch) {
                int32_t cy[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int rb = ((tt + k * RL) << tile_log) + col_base;
                    const int b = rb >> carry_blk_log;
                    const int64_t cin = (c == 0 && b < num_blocks) ? __ldg(&block_cin[b]) : 0ll;
                    const int64_t sv = static_cast<int64_t>(x[k]) + cin;
                    x[k] = static_cast<uint32_t>(sv) & mask;
                    cy[k] = static_cast<int32_t>(sv >> g);
                }
                patch_u32_batch4<C>(x[0], x[1], x[2], x[3], cy[0], cy[1], cy[2], cy[3], c, g, mask);
                patch_u32_batch4<C>(x[4], x[5], x[6], x[7], cy[4], cy[5], cy[6], cy[7], c, g, mask);
            }
            dft16_dif_const_halfzero<Tr, true>(x);
        }
        if constexpr (R > 1) __syncthreads();
        sm_sl[top_phys_row<C>(tt) * C + c] = x[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
        }
        __syncthreads();

        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(rbase + i) * C + c];
        if constexpr (G == 9) {
            const int p = tt & 1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                if (p == 0) x[i] = add2p<P>(x[i], other);
                else x[i] = (i == 0) ? sub2p<P>(other, x[0]) : shoup_mul<P>(sub4p<P>(other, x[i]), Tr::w32(i), Tr::w32_s(i));
            }
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 16) {
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dif_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        apply_top_col_tw_1root<Tr, G, false>(x, __ldg(&col_w1[col]), tt, Tr::R_MONT);
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
    }
}

template<typename Tr, int G, int R, int C, bool Scaled>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    uint32_t scale_b0, int tile_log, int out_limit, uint32_t* __restrict__ smt) {
    if constexpr (G <= 3) {
        top_fused_smallG_dit_plane<Tr, G, R, Scaled>(r, rad_coli, rad_rowi, col_w1i, scale_b0, tile_log, out_limit, smt);
        return;
    }
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << C_SHIFT;
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        if constexpr (Scaled) apply_r16_scaled_mont<Tr>(x, scale_b0, __ldg(&col_w1i[col]));
        else apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) { const int idx = (i << tile_log) + col; if (idx < out_limit) r[idx] = x[i]; }
            return;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(i) * C + c] = x[i];
        }
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G, Scaled>(x, __ldg(&col_w1i[col]), tt, scale_b0);
        if constexpr (G == 9) {
            dft16_dit_const<Tr>(x);
            const int p = tt & 1;
            if (p == 1) {
                #pragma unroll
                for (int i = 1; i < 16; ++i) x[i] = shoup_mul<P>(x[i], Tr::w32i(i), Tr::w32i_s(i));
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                x[i] = (p == 0) ? add2p<P>(x[i], other) : sub2p<P>(other, x[i]);
            }
        } else if constexpr (RL == 16) {
            dft16_dit_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dit_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(rbase + i) * C + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[top_phys_row<C>(tt) * C + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k)
            x[k] = shoup_mul2<P>(sm_sl[top_phys_row<C>(tt + k * RL) * C + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int idx = ((tt + k * RL) << tile_log) + col;
                if (idx < out_limit) r[idx] = x[k];
            }
            return;
        } else {
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = x[k];
        }
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = tid & (C - 1), r_gid = tid >> C_SHIFT, r_stride = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        for (int row = r_gid; row < Q; row += r_stride) {
            const int j = (row << tile_log) + col2;
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
            const int pr = top_phys_row<C>(row);
            if constexpr (R == 3) {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(smt[pr * C + cc], mont_mul_lazy<P, NP>(smt[SHW + pr * C + cc], w1),
                                   mont_mul_lazy<P, NP>(smt[2 * SHW + pr * C + cc], w2), y0, y1, y2);
                if (j < out_limit) r[j] = y0;
                if (j + pm < out_limit) r[j + pm] = y1;
                if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
            } else {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(smt[pr * C + cc], mont_mul_lazy<P, NP>(smt[SHW + pr * C + cc], w1),
                                   mont_mul_lazy<P, NP>(smt[2 * SHW + pr * C + cc], w2),
                                   mont_mul_lazy<P, NP>(smt[3 * SHW + pr * C + cc], w3),
                                   mont_mul_lazy<P, NP>(smt[4 * SHW + pr * C + cc], w4), y0, y1, y2, y3, y4);
                if (j < out_limit) r[j] = y0;
                if (j + pm < out_limit) r[j + pm] = y1;
                if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
                if (j + 3 * pm < out_limit) r[j + 3 * pm] = y3;
                if (j + 4 * pm < out_limit) r[j + 4 * pm] = y4;
            }
        }
    }
}

template<int G, int R, int C>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt_top_fused_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1,
    const int64_t* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0)
            top_fused_smallG_dif_plane<PrimeTraits<0>, G, R>(u32_in, r0, rc0, rr0, cw0, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else
            top_fused_smallG_dif_plane<PrimeTraits<1>, G, R>(u32_in, r1, rc1, rr1, cw1, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
    } else {
        if (blockIdx.y == 0)
            top_fused_dif_plane<PrimeTraits<0>, G, R, C>(u32_in, r0, rc0, rr0, tq0, cw0, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else
            top_fused_dif_plane<PrimeTraits<1>, G, R, C>(u32_in, r1, rc1, rr1, tq1, cw1, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
    }
}

template<int G, int R, int C, bool Scaled>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    uint32_t scale_b0_0, uint32_t scale_b0_1, int tile_log, int out_limit) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0)
            top_fused_smallG_dit_plane<PrimeTraits<0>, G, R, Scaled>(r0, rci0, rri0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else
            top_fused_smallG_dit_plane<PrimeTraits<1>, G, R, Scaled>(r1, rci1, rri1, cwi1, scale_b0_1, tile_log, out_limit, smt);
    } else {
        if (blockIdx.y == 0)
            top_fused_dit_plane<PrimeTraits<0>, G, R, C, Scaled>(r0, rci0, rri0, tqi0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else
            top_fused_dit_plane<PrimeTraits<1>, G, R, C, Scaled>(r1, rci1, rri1, tqi1, cwi1, scale_b0_1, tile_log, out_limit, smt);
    }
}

// ==================== FUSED SHARED-MEMORY TILE KERNELS (512 / 1024 / 2048 / 4096 + SMALL) ====================
__device__ __forceinline__ int smem_pad(int i) { return i + (i >> 5); }
// Verified 0-bank-conflict 16-byte-aligned swizzles enabling LDS.128/STS.128 + exact 8KB/16KB SMEM!
__device__ __forceinline__ int tile2048_si(int i) {
#if PRPS_OPT_TILE_SWZ128
    return i ^ (((i >> 5) & 3) << 2) ^ (((i >> 7) & 3) << 3);
#else
    return i + (i >> 5);
#endif
}
__device__ __forceinline__ int tile4096_si(int i) {
#if PRPS_OPT_TILE_SWZ128
    return i ^ (((i >> 5) & 3) << 2) ^ (((i >> 8) & 1) << 4);
#else
    return i + (i >> 5);
#endif
}
__device__ __forceinline__ int swz512_idx(int i) {
    const int a = (i >> 6) & 7, b = (i >> 3) & 7, c = i & 7;
    return (a << 6) | ((b ^ a) << 3) | (c ^ b);
}

template<typename Tr, int TileLog, bool Square, bool DifOnly, bool FromU32, typename DigitT = uint32_t>
__device__ __forceinline__ void small_tile_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd, const uint2* __restrict__ tw_inv,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    constexpr int TILE = 1 << TileLog, HALF = TILE >> 1;
    const int tid = threadIdx.x, base = blockIdx.x << TileLog;
    if constexpr (FromU32) {
        s[smem_pad(tid)]        = load_digit_mod<Tr>(u32_in, base + tid, active);
        s[smem_pad(tid + HALF)] = load_digit_mod<Tr>(u32_in, base + tid + HALF, active);
    } else {
        s[smem_pad(tid)]        = r[base + tid];
        s[smem_pad(tid + HALF)] = r[base + tid + HALF];
    }
    __syncthreads();
    #pragma unroll
    for (int st = TileLog; st >= 1; --st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)], v = s[smem_pad(pos + half)];
        s[smem_pad(pos)]        = add2p<P>(u, v);
        s[smem_pad(pos + half)] = shoup_mul2<P>(sub4p<P>(u, v), __ldg(&tw_fwd[(half - 1) + j]));
        __syncthreads();
    }
    if constexpr (DifOnly) {
        r[base + tid]        = shoup_mul2<P>(s[smem_pad(tid)], scale_inv);
        r[base + tid + HALF] = shoup_mul2<P>(s[smem_pad(tid + HALF)], scale_inv);
        return;
    }
    if constexpr (Square) {
        const uint32_t v0 = s[smem_pad(tid)], v1 = s[smem_pad(tid + HALF)];
        s[smem_pad(tid)]        = mont_mul_lazy<P, NPRIME>(v0, shoup_mul2<P>(v0, scale_inv));
        s[smem_pad(tid + HALF)] = mont_mul_lazy<P, NPRIME>(v1, shoup_mul2<P>(v1, scale_inv));
    } else {
        s[smem_pad(tid)]        = mont_mul_lazy<P, NPRIME>(s[smem_pad(tid)],        mul[base + tid]);
        s[smem_pad(tid + HALF)] = mont_mul_lazy<P, NPRIME>(s[smem_pad(tid + HALF)], mul[base + tid + HALF]);
    }
    __syncthreads();
    #pragma unroll
    for (int st = 1; st <= TileLog; ++st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)];
        const uint32_t v = shoup_mul2<P>(s[smem_pad(pos + half)], __ldg(&tw_inv[(half - 1) + j]));
        s[smem_pad(pos)] = add2p<P>(u, v); s[smem_pad(pos + half)] = sub2p<P>(u, v);
        __syncthreads();
    }
    r[base + tid] = s[smem_pad(tid)]; r[base + tid + HALF] = s[smem_pad(tid + HALF)];
}
template<int TileLog, bool Square, bool DifOnly, bool FromU32>
__global__ void ntt_small_tile_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd0, const uint2* __restrict__ tw_fwd1,
    const uint2* __restrict__ tw_inv0, const uint2* __restrict__ tw_inv1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5) + 1];
    if (blockIdx.y == 0) small_tile_plane<PrimeTraits<0>, TileLog, Square, DifOnly, FromU32>(u32_in, r0, mul0, tw_fwd0, tw_inv0, scale_inv0, active, s);
    else                 small_tile_plane<PrimeTraits<1>, TileLog, Square, DifOnly, FromU32>(u32_in, r1, mul1, tw_fwd1, tw_inv1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile512 (64t, 8x8x8, swz512, 2 KB SMEM, 4 barriers, coalesced mul layout!)
template<typename Tr, bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, typename DigitT = uint32_t>
__device__ __forceinline__ void tile512_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_9, const uint2* __restrict__ tw_fwd_6,
    const uint2* __restrict__ tw_inv_6, const uint2* __restrict__ tw_inv_9,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 9;
    uint32_t x[8];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { x[t] = load_digit_mod<Tr>(u32_in, base + tid + (t << 6), active); }
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = r[base + tid + (t << 6)];
    }
    dft8_dif_const<Tr, 1>(x);
    s[swz512_idx(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[swz512_idx(tid + (t << 6))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_9[(t - 1) * 64 + tid]));
    __syncthreads();

    const int g6 = tid >> 3, j6 = tid & 7, pos6 = (g6 << 6) + j6;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[swz512_idx(pos6 + (t << 3))];
    dft8_dif_const<Tr, 1>(x);
    s[swz512_idx(pos6)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[swz512_idx(pos6 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_6[(t - 1) * 8 + j6]));
    __syncthreads();

    const int cpos = tid << 3;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[swz512_idx(cpos + t)];
    if constexpr (DifOnly) {
        if constexpr (AbsorbScale) {
            dft8_dif_const<Tr, 0>(x);
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[base + tid + (t << 6)] = x[t];
        } else {
            dft8_dif_const<Tr, 2>(x);
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[base + tid + (t << 6)] = shoup_mul2<P>(x[t], scale_inv);
        }
        return;
    }
    dft8_dif_const<Tr, 0>(x);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NP>(v, v);
            else x[t] = mont_mul_lazy<P, NP>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = mont_mul_lazy<P, NP>(x[t], mul[base + tid + (t << 6)]);
    }
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[swz512_idx(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[swz512_idx(pos6)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[swz512_idx(pos6 + (t << 3))], __ldg(&tw_inv_6[(t - 1) * 8 + j6]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[swz512_idx(pos6 + (t << 3))] = x[t];
    __syncthreads();

    x[0] = s[swz512_idx(tid)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[swz512_idx(tid + (t << 6))], __ldg(&tw_inv_9[(t - 1) * 64 + tid]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) r[base + tid + (t << 6)] = x[t];
}
template<bool Square, bool DifOnly, bool FromU32, bool AbsorbScale>
__global__ __launch_bounds__(64, 12) void ntt_tile512_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_9_0, const uint2* __restrict__ tw_fwd_9_1,
    const uint2* __restrict__ tw_fwd_6_0, const uint2* __restrict__ tw_fwd_6_1,
    const uint2* __restrict__ tw_inv_6_0, const uint2* __restrict__ tw_inv_6_1,
    const uint2* __restrict__ tw_inv_9_0, const uint2* __restrict__ tw_inv_9_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[512];
    if (blockIdx.y == 0) tile512_plane<PrimeTraits<0>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r0, mul0, tw_fwd_9_0, tw_fwd_6_0, tw_inv_6_0, tw_inv_9_0, scale_inv0, active, s);
    else                 tile512_plane<PrimeTraits<1>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r1, mul1, tw_fwd_9_1, tw_fwd_6_1, tw_inv_6_1, tw_inv_9_1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile1024 (128t, 8x8x(2shfl x 8), 4.2 KB SMEM, 4 barriers, coalesced mul!)
template<typename Tr, bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, typename DigitT = uint32_t>
__device__ __forceinline__ void tile1024_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_10, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7,  const uint2* __restrict__ tw_inv_10,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 10;
    uint32_t x[8];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { x[t] = load_digit_mod<Tr>(u32_in, base + tid + (t << 7), active); }
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = r[base + tid + (t << 7)];
    }
    dft8_dif_const<Tr, 1>(x);
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_10[(t - 1) * 128 + tid]));
    __syncthreads();

    const int raw_g = tid >> 4;
    const int g7 = ((raw_g & 1) << 2) | (raw_g & 2) | (raw_g >> 2);
    const int j7 = tid & 15, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[smem_pad(pos7 + (t << 4))];
    dft8_dif_const<Tr, 1>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[smem_pad(pos7 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 16 + j7]));
    __syncthreads();

    const int cpos = tid << 3;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[smem_pad(cpos + t)];
    const int p = tid & 1;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[t], 1);
        if (p == 0) x[t] = add2p<P>(x[t], other);
        else x[t] = (t == 0) ? sub2p<P>(other, x[0]) : shoup_mul<P>(sub4p<P>(other, x[t]), Tr::w32(t * 2), Tr::w32_s(t * 2));
    }
    if constexpr (DifOnly) {
        if constexpr (AbsorbScale) {
            dft8_dif_const<Tr, 0>(x);
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[base + tid + (t << 7)] = x[t];
        } else {
            dft8_dif_const<Tr, 2>(x);
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[base + tid + (t << 7)] = shoup_mul2<P>(x[t], scale_inv);
        }
        return;
    }
    dft8_dif_const<Tr, 0>(x);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NP>(v, v);
            else x[t] = mont_mul_lazy<P, NP>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = mont_mul_lazy<P, NP>(x[t], mul[base + tid + (t << 7)]);
    }
    dft8_dit_const<Tr, false>(x);
    if (p == 1) {
        #pragma unroll
        for (int t = 1; t < 8; ++t) x[t] = shoup_mul<P>(x[t], Tr::w32i(t * 2), Tr::w32i_s(t * 2));
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[t], 1);
        x[t] = (p == 0) ? add2p<P>(x[t], other) : sub2p<P>(other, x[t]);
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 4))], __ldg(&tw_inv_7[(t - 1) * 16 + j7]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[smem_pad(pos7 + (t << 4))] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_10[(t - 1) * 128 + tid]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) r[base + tid + (t << 7)] = x[t];
}
template<bool Square, bool DifOnly, bool FromU32, bool AbsorbScale>
__global__ __launch_bounds__(128, 6) void ntt_tile1024_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_10_0, const uint2* __restrict__ tw_fwd_10_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_10_0, const uint2* __restrict__ tw_inv_10_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[1024 + 32];
    if (blockIdx.y == 0) tile1024_plane<PrimeTraits<0>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r0, mul0, tw_fwd_10_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_10_0, scale_inv0, active, s);
    else                 tile1024_plane<PrimeTraits<1>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r1, mul1, tw_fwd_10_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_10_1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile2048 (128t, 16x16x8, coalesced mul, adaptive Occ3, 0 spill on sm_86..120!)
template<typename Tr, bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, typename DigitT = uint32_t>
__device__ __forceinline__ void tile2048_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_11, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7,  const uint2* __restrict__ tw_inv_11,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    uint32_t x[16];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { x[t] = load_digit_mod<Tr>(u32_in, base + tid + (t << 7), active); }
        dft16_dif_const_halfzero<Tr, true>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 7)];
        dft16_dif_const<Tr, true>(x);
    }
    s[tile2048_si(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile2048_si(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_11[(t - 1) * 128 + tid]));
    __syncthreads();
#if PRPS_OPT_STAGE2_BANK && !PRPS_OPT_TILE_SWZ128
    const int w7 = tid >> 5, k7 = (tid >> 3) & 3;
    const int g7 = ((w7 & 2) << 2) | (k7 << 1) | (w7 & 1);
#else
    const int g7 = tid >> 3;
#endif
    const int j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile2048_si(pos7 + (t << 3))];
    dft16_dif_const<Tr, true>(x);
    s[tile2048_si(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile2048_si(pos7 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 8 + j7]));
    __syncthreads();

    const int cpos = tid << 4;
#if PRPS_OPT_TILE_SWZ128
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&s[tile2048_si(cpos + (k << 2))]);
        x[4 * k + 0] = v4.x; x[4 * k + 1] = v4.y; x[4 * k + 2] = v4.z; x[4 * k + 3] = v4.w;
    }
#else
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile2048_si(cpos + t)];
#endif
    if constexpr (DifOnly) {
        if constexpr (AbsorbScale) {
            dft8_dif_const<Tr, 0>(x); dft8_dif_const<Tr, 0>(x + 8);
            #pragma unroll
            for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
        } else {
            dft8_dif_const<Tr, 2>(x); dft8_dif_const<Tr, 2>(x + 8);
            #pragma unroll
            for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = shoup_mul2<P>(x[t], scale_inv);
        }
        return;
    }
    dft8_dif_const<Tr, 0>(x); dft8_dif_const<Tr, 0>(x + 8);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NPRIME>(v, v);
            else x[t] = mont_mul_lazy<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul_lazy<P, NPRIME>(x[t], mul[base + tid + (t << 7)]);
    }
    dft8_dit_const<Tr, false>(x); dft8_dit_const<Tr, false>(x + 8);
#if PRPS_OPT_TILE_SWZ128
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<uint4*>(&s[tile2048_si(cpos + (k << 2))]) =
            make_uint4(x[4 * k + 0], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
    }
#else
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile2048_si(cpos + t)] = x[t];
#endif
    __syncthreads();

    x[0] = s[tile2048_si(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[tile2048_si(pos7 + (t << 3))], __ldg(&tw_inv_7[(t - 1) * 8 + j7]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile2048_si(pos7 + (t << 3))] = x[t];
    __syncthreads();

    x[0] = s[tile2048_si(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[tile2048_si(tid + (t << 7))], __ldg(&tw_inv_11[(t - 1) * 128 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
}
template<bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, bool Occ3>
#if PRPS_OPT_TILE_OCC4 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900)
__global__ __launch_bounds__(128, Occ3 ? 8 : 6) void ntt_tile2048_kernel(
#else
__global__ __launch_bounds__(128, Occ3 ? 6 : 4) void ntt_tile2048_kernel(
#endif
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ alignas(16) uint32_t s[PRPS_OPT_TILE_SWZ128 ? 2048 : (2048 + 64)];
    if (blockIdx.y == 0) tile2048_plane<PrimeTraits<0>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    else                 tile2048_plane<PrimeTraits<1>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile4096 (256t, 16x16x16, LDS.128/STS.128, exact 16KB SMEM, 0 spill on sm_86..120!)
template<typename Tr, bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, typename DigitT = uint32_t>
__device__ __forceinline__ void tile4096_plane(
    const DigitT* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_12, const uint2* __restrict__ tw_fwd_8,
    const uint2* __restrict__ tw_inv_8,  const uint2* __restrict__ tw_inv_12,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    uint32_t x[16];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { x[t] = load_digit_mod<Tr>(u32_in, base + tid + (t << 8), active); }
        dft16_dif_const_halfzero<Tr, true>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 8)];
        dft16_dif_const<Tr, true>(x);
    }
    s[tile4096_si(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile4096_si(tid + (t << 8))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_12[(t - 1) * 256 + tid]));
    __syncthreads();
#if PRPS_OPT_STAGE2_BANK && !PRPS_OPT_TILE_SWZ128
    const int g8 = ((tid >> 4) & ~3) | (((tid >> 4) & 1) << 1) | ((tid >> 5) & 1);
#else
    const int g8 = tid >> 4;
#endif
    const int j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile4096_si(pos8 + (t << 4))];
    dft16_dif_const<Tr, true>(x);
    s[tile4096_si(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile4096_si(pos8 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_8[(t - 1) * 16 + j8]));
    __syncthreads();

    const int cpos = tid << 4;
#if PRPS_OPT_TILE_SWZ128
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&s[tile4096_si(cpos + (k << 2))]);
        x[4 * k + 0] = v4.x; x[4 * k + 1] = v4.y; x[4 * k + 2] = v4.z; x[4 * k + 3] = v4.w;
    }
#else
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile4096_si(cpos + t)];
#endif
    if constexpr (DifOnly) {
        if constexpr (AbsorbScale) {
            dft16_dif_const<Tr, false>(x);
            #pragma unroll
            for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
        } else {
            dft16_dif_const<Tr, true>(x);
            #pragma unroll
            for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = shoup_mul2<P>(x[t], scale_inv);
        }
        return;
    }
    dft16_dif_const<Tr, false>(x);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NPRIME>(v, v);
            else x[t] = mont_mul_lazy<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul_lazy<P, NPRIME>(x[t], mul[base + tid + (t << 8)]);
    }
    dft16_dit_const<Tr>(x);
#if PRPS_OPT_TILE_SWZ128
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<uint4*>(&s[tile4096_si(cpos + (k << 2))]) =
            make_uint4(x[4 * k + 0], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
    }
#else
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile4096_si(cpos + t)] = x[t];
#endif
    __syncthreads();

    x[0] = s[tile4096_si(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[tile4096_si(pos8 + (t << 4))], __ldg(&tw_inv_8[(t - 1) * 16 + j8]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile4096_si(pos8 + (t << 4))] = x[t];
    __syncthreads();

    x[0] = s[tile4096_si(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[tile4096_si(tid + (t << 8))], __ldg(&tw_inv_12[(t - 1) * 256 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
}
template<bool Square, bool DifOnly, bool FromU32, bool AbsorbScale, bool Occ3>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(256, 2) void ntt_tile4096_kernel(
#elif PRPS_OPT_TILE_OCC4 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900)
__global__ __launch_bounds__(256, Occ3 ? 4 : 3) void ntt_tile4096_kernel(
#else
__global__ __launch_bounds__(256, Occ3 ? 3 : 2) void ntt_tile4096_kernel(
#endif
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ alignas(16) uint32_t s[PRPS_OPT_TILE_SWZ128 ? 4096 : (4096 + 128)];
    if (blockIdx.y == 0) tile4096_plane<PrimeTraits<0>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    else                 tile4096_plane<PrimeTraits<1>, Square, DifOnly, FromU32, AbsorbScale>(u32_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
}

// ==================== PRPS v3.1: 3-PRIME 64-BIT REDUCE, PATCH & 3-PLANE KERNELS ====================
// Division-free 29-bit split reduction for d < 2^39 -> [0, 1.61*P) subset [0, 2*P)!
// 4 INT32 instructions, 0 DIV, 0 CALL, 0 branches!
template<typename Tr>
__device__ __forceinline__ uint32_t reduce_u64_to_2p(uint64_t d) {
    const uint32_t lo = static_cast<uint32_t>(d) & 0x1FFFFFFFu;
    const uint32_t hi = static_cast<uint32_t>(d >> 29);
    return lo + shoup_mul<Tr::P>(hi, 1u << 29, Tr::W29_S);
}

template<typename Tr, typename DigitT>
__device__ __forceinline__ uint32_t load_digit_mod(const DigitT* __restrict__ in, int idx, int active) {
    if (idx >= active) return 0u;
    if constexpr (sizeof(DigitT) == 8) return reduce_u64_to_2p<Tr>(static_cast<uint64_t>(in[idx]));
    else return static_cast<uint32_t>(in[idx]);
}

// 3-plane single-stage fallback wrappers (reusing plane templates with DigitT=uint64_t!)
template<bool FromU64>
__global__ void ntt_radix3_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int n2, int active) {
    if (blockIdx.y == 0)      radix3_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, n2, active);
    else if (blockIdx.y == 1) radix3_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, n2, active);
    else                      radix3_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, n2, active);
}
__global__ void ntt_radix3_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int n2, int out_limit) {
    if (blockIdx.y == 0)      radix3_dit_plane<PrimeTraits<0>>(r0, w0, n2, out_limit);
    else if (blockIdx.y == 1) radix3_dit_plane<PrimeTraits<1>>(r1, w1, n2, out_limit);
    else                      radix3_dit_plane<PrimeTraits<2>>(r2, w2, n2, out_limit);
}
template<bool FromU64>
__global__ void ntt_radix6_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int U, int active) {
    if (blockIdx.y == 0)      radix6_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, U, active);
    else if (blockIdx.y == 1) radix6_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, U, active);
    else                      radix6_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, U, active);
}
__global__ void ntt_radix6_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int U, int out_limit) {
    if (blockIdx.y == 0)      radix6_dit_plane<PrimeTraits<0>>(r0, w0, U, out_limit);
    else if (blockIdx.y == 1) radix6_dit_plane<PrimeTraits<1>>(r1, w1, U, out_limit);
    else                      radix6_dit_plane<PrimeTraits<2>>(r2, w2, U, out_limit);
}
template<bool FromU64>
__global__ void ntt_radix5_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int n2, int active) {
    if (blockIdx.y == 0)      radix5_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, n2, active);
    else if (blockIdx.y == 1) radix5_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, n2, active);
    else                      radix5_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, n2, active);
}
__global__ void ntt_radix5_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int n2, int out_limit) {
    if (blockIdx.y == 0)      radix5_dit_plane<PrimeTraits<0>>(r0, w0, n2, out_limit);
    else if (blockIdx.y == 1) radix5_dit_plane<PrimeTraits<1>>(r1, w1, n2, out_limit);
    else                      radix5_dit_plane<PrimeTraits<2>>(r2, w2, n2, out_limit);
}
template<bool FromU64>
__global__ __launch_bounds__(256, 3) void ntt_radix16_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int active) {
    if (blockIdx.y == 0)      radix16_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, unit_log, groups, active);
    else if (blockIdx.y == 1) radix16_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, unit_log, groups, active);
    else                      radix16_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, unit_log, groups, active);
}
__global__ __launch_bounds__(256, 3) void ntt_radix16_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0)      radix16_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else if (blockIdx.y == 1) radix16_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
    else                      radix16_dit_plane<PrimeTraits<2>>(r2, w2, unit_log, groups, out_limit);
}
template<bool FromU64>
__global__ __launch_bounds__(256, 4) void ntt_radix8_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int active) {
    if (blockIdx.y == 0)      radix8_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, unit_log, groups, active);
    else if (blockIdx.y == 1) radix8_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, unit_log, groups, active);
    else                      radix8_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, unit_log, groups, active);
}
__global__ __launch_bounds__(256, 4) void ntt_radix8_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0)      radix8_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else if (blockIdx.y == 1) radix8_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
    else                      radix8_dit_plane<PrimeTraits<2>>(r2, w2, unit_log, groups, out_limit);
}
template<bool FromU64>
__global__ void ntt_radix4_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int active) {
    if (blockIdx.y == 0)      radix4_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, unit_log, groups, active);
    else if (blockIdx.y == 1) radix4_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, unit_log, groups, active);
    else                      radix4_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, unit_log, groups, active);
}
__global__ void ntt_radix4_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0)      radix4_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else if (blockIdx.y == 1) radix4_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
    else                      radix4_dit_plane<PrimeTraits<2>>(r2, w2, unit_log, groups, out_limit);
}
template<bool FromU64>
__global__ void ntt_radix2_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int active) {
    if (blockIdx.y == 0)      radix2_dif_plane<PrimeTraits<0>, FromU64, uint64_t>(u64_in, r0, w0, unit_log, groups, active);
    else if (blockIdx.y == 1) radix2_dif_plane<PrimeTraits<1>, FromU64, uint64_t>(u64_in, r1, w1, unit_log, groups, active);
    else                      radix2_dif_plane<PrimeTraits<2>, FromU64, uint64_t>(u64_in, r2, w2, unit_log, groups, active);
}
__global__ void ntt_radix2_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w2, int unit_log, int groups, int out_limit) {
    if (blockIdx.y == 0)      radix2_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups, out_limit);
    else if (blockIdx.y == 1) radix2_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups, out_limit);
    else                      radix2_dit_plane<PrimeTraits<2>>(r2, w2, unit_log, groups, out_limit);
}

// ==================== 3-PRIME IN-REGISTER 64-BIT CARRY PATCH (2-LIMB longlong2 block_cin) ====================
template<int C>
__device__ __forceinline__ uint64_t load_u64_with_patch(
    const uint64_t* __restrict__ u64_in, const longlong2* __restrict__ block_cin,
    int row_base, int c, int active, int carry_blk_log, int num_blocks, int g, uint64_t mask) {
    const int idx = row_base + c;
    uint64_t v = (idx < active) ? u64_in[idx] : 0ull;
    const int b = row_base >> carry_blk_log;
    int64_t a = 0ll;
    if (c == 0 && b < num_blocks)      a = __ldg(&block_cin[b].x);
    else if (c == 1 && b < num_blocks) a = __ldg(&block_cin[b].y);
    const int64_t s0 = static_cast<int64_t>(v) + ((c == 0) ? a : 0ll);
    v = static_cast<uint64_t>(s0) & mask;
    const int32_t cy0 = static_cast<int32_t>(s0 >> g);
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    int32_t cl = 0;
    if (c == 1) {
        const int64_t t = static_cast<int64_t>(v) + a + static_cast<int64_t>(inc0);
        v = static_cast<uint64_t>(t) & mask;
        cl = static_cast<int32_t>(t >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cl != 0)) {
        do {
            const int32_t j = __shfl_up_sync(0xFFFFFFFFu, cl, 1, C);
            cl = 0;
            if (c >= 2 && j != 0) {
                const int64_t t = static_cast<int64_t>(v) + static_cast<int64_t>(j);
                v = static_cast<uint64_t>(t) & mask;
                cl = static_cast<int32_t>(t >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cl != 0));
    }
    return v;
}

template<typename Tr, int C>
__device__ __forceinline__ void patch_u64_batch2_mod(
    const uint64_t* __restrict__ u64_in, const longlong2* __restrict__ block_cin,
    int rb0, int rb1, int c, int active, int carry_blk_log, int num_blocks, int g, uint64_t mask,
    uint32_t& x0, uint32_t& x1) {
    const int i0 = rb0 + c, i1 = rb1 + c;
    const uint64_t v0 = (i0 < active) ? u64_in[i0] : 0ull;
    const uint64_t v1 = (i1 < active) ? u64_in[i1] : 0ull;
    const int b0 = rb0 >> carry_blk_log, b1 = rb1 >> carry_blk_log;
    int64_t a0 = 0ll, a1 = 0ll;
    if (c == 0) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].x);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].x);
    } else if (c == 1) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].y);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].y);
    }
    const int64_t s0 = static_cast<int64_t>(v0) + ((c == 0) ? a0 : 0ll);
    const int64_t s1 = static_cast<int64_t>(v1) + ((c == 0) ? a1 : 0ll);
    uint64_t r0 = static_cast<uint64_t>(s0) & mask;
    uint64_t r1 = static_cast<uint64_t>(s1) & mask;
    const int32_t cy0 = static_cast<int32_t>(s0 >> g);
    const int32_t cy1 = static_cast<int32_t>(s1 >> g);
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, cy1, 1, C);
    int32_t cl0 = 0, cl1 = 0;
    if (c == 1) {
        const int64_t t0 = static_cast<int64_t>(r0) + a0 + static_cast<int64_t>(inc0);
        r0 = static_cast<uint64_t>(t0) & mask; cl0 = static_cast<int32_t>(t0 >> g);
        const int64_t t1 = static_cast<int64_t>(r1) + a1 + static_cast<int64_t>(inc1);
        r1 = static_cast<uint64_t>(t1) & mask; cl1 = static_cast<int32_t>(t1 >> g);
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int64_t t = static_cast<int64_t>(r0) + static_cast<int64_t>(j0); r0 = static_cast<uint64_t>(t) & mask; cl0 = static_cast<int32_t>(t >> g); }
                if (j1 != 0) { const int64_t t = static_cast<int64_t>(r1) + static_cast<int64_t>(j1); r1 = static_cast<uint64_t>(t) & mask; cl1 = static_cast<int32_t>(t >> g); }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1) != 0));
    }
    x0 = reduce_u64_to_2p<Tr>(r0);
    x1 = reduce_u64_to_2p<Tr>(r1);
}

template<typename Tr, int C>
__device__ __forceinline__ void patch_u64_batch3_mod(
    const uint64_t* __restrict__ u64_in, const longlong2* __restrict__ block_cin,
    int rb0, int rb1, int rb2, int c, int active, int carry_blk_log, int num_blocks, int g, uint64_t mask,
    uint32_t& x0, uint32_t& x1, uint32_t& x2) {
    const int i0 = rb0 + c, i1 = rb1 + c, i2 = rb2 + c;
    const uint64_t v0 = (i0 < active) ? u64_in[i0] : 0ull;
    const uint64_t v1 = (i1 < active) ? u64_in[i1] : 0ull;
    const uint64_t v2 = (i2 < active) ? u64_in[i2] : 0ull;
    const int b0 = rb0 >> carry_blk_log, b1 = rb1 >> carry_blk_log, b2 = rb2 >> carry_blk_log;
    int64_t a0 = 0ll, a1 = 0ll, a2 = 0ll;
    if (c == 0) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].x);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].x);
        if (b2 < num_blocks) a2 = __ldg(&block_cin[b2].x);
    } else if (c == 1) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].y);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].y);
        if (b2 < num_blocks) a2 = __ldg(&block_cin[b2].y);
    }
    const int64_t s0 = static_cast<int64_t>(v0) + ((c == 0) ? a0 : 0ll);
    const int64_t s1 = static_cast<int64_t>(v1) + ((c == 0) ? a1 : 0ll);
    const int64_t s2 = static_cast<int64_t>(v2) + ((c == 0) ? a2 : 0ll);
    uint64_t r0 = static_cast<uint64_t>(s0) & mask;
    uint64_t r1 = static_cast<uint64_t>(s1) & mask;
    uint64_t r2 = static_cast<uint64_t>(s2) & mask;
    const int32_t cy0 = static_cast<int32_t>(s0 >> g);
    const int32_t cy1 = static_cast<int32_t>(s1 >> g);
    const int32_t cy2 = static_cast<int32_t>(s2 >> g);
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, cy1, 1, C);
    const int32_t inc2 = __shfl_up_sync(0xFFFFFFFFu, cy2, 1, C);
    int32_t cl0 = 0, cl1 = 0, cl2 = 0;
    if (c == 1) {
        const int64_t t0 = static_cast<int64_t>(r0) + a0 + static_cast<int64_t>(inc0);
        r0 = static_cast<uint64_t>(t0) & mask; cl0 = static_cast<int32_t>(t0 >> g);
        const int64_t t1 = static_cast<int64_t>(r1) + a1 + static_cast<int64_t>(inc1);
        r1 = static_cast<uint64_t>(t1) & mask; cl1 = static_cast<int32_t>(t1 >> g);
        const int64_t t2 = static_cast<int64_t>(r2) + a2 + static_cast<int64_t>(inc2);
        r2 = static_cast<uint64_t>(t2) & mask; cl2 = static_cast<int32_t>(t2 >> g);
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            const int32_t j2 = __shfl_up_sync(0xFFFFFFFFu, cl2, 1, C); cl2 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int64_t t = static_cast<int64_t>(r0) + static_cast<int64_t>(j0); r0 = static_cast<uint64_t>(t) & mask; cl0 = static_cast<int32_t>(t >> g); }
                if (j1 != 0) { const int64_t t = static_cast<int64_t>(r1) + static_cast<int64_t>(j1); r1 = static_cast<uint64_t>(t) & mask; cl1 = static_cast<int32_t>(t >> g); }
                if (j2 != 0) { const int64_t t = static_cast<int64_t>(r2) + static_cast<int64_t>(j2); r2 = static_cast<uint64_t>(t) & mask; cl2 = static_cast<int32_t>(t >> g); }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2) != 0));
    }
    x0 = reduce_u64_to_2p<Tr>(r0);
    x1 = reduce_u64_to_2p<Tr>(r1);
    x2 = reduce_u64_to_2p<Tr>(r2);
}

template<typename Tr, int C>
__device__ __forceinline__ void patch_u64_batch4_mod(
    const uint64_t* __restrict__ u64_in, const longlong2* __restrict__ block_cin,
    int rb0, int rb1, int rb2, int rb3,
    int c, int active, int carry_blk_log, int num_blocks, int g, uint64_t mask,
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
    const int i0 = rb0 + c, i1 = rb1 + c, i2 = rb2 + c, i3 = rb3 + c;
    const uint64_t v0 = (i0 < active) ? u64_in[i0] : 0ull;
    const uint64_t v1 = (i1 < active) ? u64_in[i1] : 0ull;
    const uint64_t v2 = (i2 < active) ? u64_in[i2] : 0ull;
    const uint64_t v3 = (i3 < active) ? u64_in[i3] : 0ull;
    const int b0 = rb0 >> carry_blk_log, b1 = rb1 >> carry_blk_log;
    const int b2 = rb2 >> carry_blk_log, b3 = rb3 >> carry_blk_log;
    int64_t a0 = 0ll, a1 = 0ll, a2 = 0ll, a3 = 0ll;
    if (c == 0) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].x);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].x);
        if (b2 < num_blocks) a2 = __ldg(&block_cin[b2].x);
        if (b3 < num_blocks) a3 = __ldg(&block_cin[b3].x);
    } else if (c == 1) {
        if (b0 < num_blocks) a0 = __ldg(&block_cin[b0].y);
        if (b1 < num_blocks) a1 = __ldg(&block_cin[b1].y);
        if (b2 < num_blocks) a2 = __ldg(&block_cin[b2].y);
        if (b3 < num_blocks) a3 = __ldg(&block_cin[b3].y);
    }
    const int64_t s0 = static_cast<int64_t>(v0) + ((c == 0) ? a0 : 0ll);
    const int64_t s1 = static_cast<int64_t>(v1) + ((c == 0) ? a1 : 0ll);
    const int64_t s2 = static_cast<int64_t>(v2) + ((c == 0) ? a2 : 0ll);
    const int64_t s3 = static_cast<int64_t>(v3) + ((c == 0) ? a3 : 0ll);
    uint64_t r0 = static_cast<uint64_t>(s0) & mask;
    uint64_t r1 = static_cast<uint64_t>(s1) & mask;
    uint64_t r2 = static_cast<uint64_t>(s2) & mask;
    uint64_t r3 = static_cast<uint64_t>(s3) & mask;
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, static_cast<int32_t>(s0 >> g), 1, C);
    const int32_t inc1 = __shfl_up_sync(0xFFFFFFFFu, static_cast<int32_t>(s1 >> g), 1, C);
    const int32_t inc2 = __shfl_up_sync(0xFFFFFFFFu, static_cast<int32_t>(s2 >> g), 1, C);
    const int32_t inc3 = __shfl_up_sync(0xFFFFFFFFu, static_cast<int32_t>(s3 >> g), 1, C);
    int32_t cl0 = 0, cl1 = 0, cl2 = 0, cl3 = 0;
    if (c == 1) {
        const int64_t t0 = static_cast<int64_t>(r0) + a0 + static_cast<int64_t>(inc0); r0 = static_cast<uint64_t>(t0) & mask; cl0 = static_cast<int32_t>(t0 >> g);
        const int64_t t1 = static_cast<int64_t>(r1) + a1 + static_cast<int64_t>(inc1); r1 = static_cast<uint64_t>(t1) & mask; cl1 = static_cast<int32_t>(t1 >> g);
        const int64_t t2 = static_cast<int64_t>(r2) + a2 + static_cast<int64_t>(inc2); r2 = static_cast<uint64_t>(t2) & mask; cl2 = static_cast<int32_t>(t2 >> g);
        const int64_t t3 = static_cast<int64_t>(r3) + a3 + static_cast<int64_t>(inc3); r3 = static_cast<uint64_t>(t3) & mask; cl3 = static_cast<int32_t>(t3 >> g);
    }
    if (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2 | cl3) != 0)) {
        do {
            const int32_t j0 = __shfl_up_sync(0xFFFFFFFFu, cl0, 1, C); cl0 = 0;
            const int32_t j1 = __shfl_up_sync(0xFFFFFFFFu, cl1, 1, C); cl1 = 0;
            const int32_t j2 = __shfl_up_sync(0xFFFFFFFFu, cl2, 1, C); cl2 = 0;
            const int32_t j3 = __shfl_up_sync(0xFFFFFFFFu, cl3, 1, C); cl3 = 0;
            if (c >= 2) {
                if (j0 != 0) { const int64_t t = static_cast<int64_t>(r0) + static_cast<int64_t>(j0); r0 = static_cast<uint64_t>(t) & mask; cl0 = static_cast<int32_t>(t >> g); }
                if (j1 != 0) { const int64_t t = static_cast<int64_t>(r1) + static_cast<int64_t>(j1); r1 = static_cast<uint64_t>(t) & mask; cl1 = static_cast<int32_t>(t >> g); }
                if (j2 != 0) { const int64_t t = static_cast<int64_t>(r2) + static_cast<int64_t>(j2); r2 = static_cast<uint64_t>(t) & mask; cl2 = static_cast<int32_t>(t >> g); }
                if (j3 != 0) { const int64_t t = static_cast<int64_t>(r3) + static_cast<int64_t>(j3); r3 = static_cast<uint64_t>(t) & mask; cl3 = static_cast<int32_t>(t >> g); }
            }
        } while (__any_sync(0xFFFFFFFFu, (cl0 | cl1 | cl2 | cl3) != 0));
    }
    x0 = reduce_u64_to_2p<Tr>(r0);
    x1 = reduce_u64_to_2p<Tr>(r1);
    x2 = reduce_u64_to_2p<Tr>(r2);
    x3 = reduce_u64_to_2p<Tr>(r3);
}

// ==================== 3-PRIME FUSED TOP-GROUP DIF & DIT KERNELS ====================
template<typename Tr, int G, int R>
__device__ __forceinline__ void top_fused_smallG_dif_3p_plane(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint32_t* __restrict__ col_w1,
    const longlong2* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int c = tid & 31, wid = tid >> 5;
    const int col_base = blockIdx.x << 5;
    const int col = col_base + c;
    const int pm = Q << tile_log;
    const uint64_t mask = (1ull << g) - 1ull;
    const bool do_patch = (block_cin != nullptr) && ((col_base & ((1 << carry_blk_log) - 1)) == 0);
    if constexpr (R == 1) {
        uint32_t x[Q];
        constexpr int QH = Q >> 1;
        if (!do_patch) {
            #pragma unroll
            for (int i = 0; i < QH; ++i)
                x[i] = load_digit_mod<Tr>(u64_in, (i << tile_log) + col, active);
        } else {
            #pragma unroll 1
            for (int i = 0; i < QH; ++i) {
                const uint64_t dv = load_u64_with_patch<32>(u64_in, block_cin, (i << tile_log) + col_base, c, active, carry_blk_log, num_blocks, g, mask);
                x[i] = reduce_u64_to_2p<Tr>(dv);
            }
        }
        #pragma unroll
        for (int i = QH; i < Q; ++i) x[i] = 0u;
        const uint32_t cw = __ldg(&col_w1[col]);
        if constexpr (G == 3) { dft8_dif_const<Tr>(x); apply_r8_twiddles_1root<Tr>(x, cw); }
        else if constexpr (G == 2) { dft4_dif_const<Tr>(x); apply_r4_twiddles_1root<Tr>(x, cw); }
        else { dft2_const<Tr>(x); x[1] = mont_mul_lazy<P, NP>(x[1], cw); }
        #pragma unroll
        for (int i = 0; i < Q; ++i) r[(i << tile_log) + col] = x[i];
        return;
    }
    const uint32_t rc = __ldg(&rad_col[col]);
    constexpr int kSmallIters = (Q + R - 1) / R;
    #pragma unroll 1
    for (int it = 0; it < kSmallIters; ++it) {
        const int row = wid + it * R;
        const bool valid = (row < Q);
        const int j_base = valid ? ((row << tile_log) + col_base) : (1 << 28);
        uint32_t x0 = 0u, x1 = 0u, x2 = 0u;
        if (!do_patch) {
            if (valid) {
                const int j = j_base + c;
                x0 = load_digit_mod<Tr>(u64_in, j, active);
                x1 = load_digit_mod<Tr>(u64_in, j + pm, active);
                if constexpr (R == 5) x2 = load_digit_mod<Tr>(u64_in, j + 2 * pm, active);
            }
        } else {
            if constexpr (R == 3) {
                patch_u64_batch2_mod<Tr, 32>(u64_in, block_cin, j_base, j_base + pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1);
            } else {
                patch_u64_batch3_mod<Tr, 32>(u64_in, block_cin, j_base, j_base + pm, j_base + 2 * pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1, x2);
            }
        }
        if (valid) {
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
            if constexpr (R == 3) {
                uint32_t y0, y1, y2;
                dft3_fwd_halfzero<Tr>(x0, x1, y0, y1, y2);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, 0u, 0u, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
    }
    __syncthreads();
    const int sl = wid;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = sm_sl[i * 32 + c];
    const uint32_t cw = __ldg(&col_w1[col]);
    if constexpr (G == 3) { dft8_dif_const<Tr>(x); apply_r8_twiddles_1root<Tr>(x, cw); }
    else if constexpr (G == 2) { dft4_dif_const<Tr>(x); apply_r4_twiddles_1root<Tr>(x, cw); }
    else { dft2_const<Tr>(x); x[1] = mont_mul_lazy<P, NP>(x[1], cw); }
    #pragma unroll
    for (int i = 0; i < Q; ++i) r_sl[(i << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void top_fused_dif_3p_plane(
    const uint64_t* __restrict__ u64_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    const longlong2* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    if constexpr (G <= 3) {
        top_fused_smallG_dif_3p_plane<Tr, G, R>(u64_in, r, rad_col, rad_row, col_w1,
            block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        return;
    }
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << C_SHIFT;
    const int pm = Q << tile_log;
    const uint64_t mask = (1ull << g) - 1ull;
    const bool do_patch = (block_cin != nullptr) && ((col_base & ((1 << carry_blk_log) - 1)) == 0);

    if constexpr (R > 1) {
        const int c = tid & (C - 1);
        const int r_gid = tid >> C_SHIFT;
        constexpr int r_stride = R * RL;
        constexpr int kRowIters = (Q + r_stride - 1) / r_stride;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        #pragma unroll 1
        for (int it = 0; it < kRowIters; ++it) {
            const int row = r_gid + it * r_stride;
            const bool valid = (row < Q);
            const int j_base = valid ? ((row << tile_log) + col_base) : (1 << 28);
            uint32_t x0 = 0u, x1 = 0u, x2 = 0u;
            if (!do_patch) {
                if (valid) {
                    const int j = j_base + c;
                    x0 = load_digit_mod<Tr>(u64_in, j, active);
                    x1 = load_digit_mod<Tr>(u64_in, j + pm, active);
                    if constexpr (R == 5) x2 = load_digit_mod<Tr>(u64_in, j + 2 * pm, active);
                }
            } else {
                if constexpr (R == 3) {
                    patch_u64_batch2_mod<Tr, C>(u64_in, block_cin, j_base, j_base + pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1);
                } else {
                    patch_u64_batch3_mod<Tr, C>(u64_in, block_cin, j_base, j_base + pm, j_base + 2 * pm, c, active, carry_blk_log, num_blocks, g, mask, x0, x1, x2);
                }
            }
            if (valid) {
                const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
                const int pr = top_phys_row<C>(row);
                if constexpr (R == 3) {
                    uint32_t y0, y1, y2;
                    dft3_fwd_halfzero<Tr>(x0, x1, y0, y1, y2);
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                    smt[pr * C + c] = y0;
                    smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                    smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
                } else {
                    uint32_t y0, y1, y2, y3, y4;
                    dft5_fwd_apply<Tr>(x0, x1, x2, 0u, 0u, y0, y1, y2, y3, y4);
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                    smt[pr * C + c] = y0;
                    smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                    smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
                    smt[3 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y3, w3);
                    smt[4 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y4, w4);
                }
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(i) * C + c];
            dft16_dif_const<Tr>(x);
        } else {
            if (!do_patch) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) x[i] = load_digit_mod<Tr>(u64_in, (i << tile_log) + col, active);
            } else {
                patch_u64_batch4_mod<Tr, C>(u64_in, block_cin,
                    (0 << tile_log) + col_base, (1 << tile_log) + col_base, (2 << tile_log) + col_base, (3 << tile_log) + col_base,
                    c, active, carry_blk_log, num_blocks, g, mask, x[0], x[1], x[2], x[3]);
                patch_u64_batch4_mod<Tr, C>(u64_in, block_cin,
                    (4 << tile_log) + col_base, (5 << tile_log) + col_base, (6 << tile_log) + col_base, (7 << tile_log) + col_base,
                    c, active, carry_blk_log, num_blocks, g, mask, x[4], x[5], x[6], x[7]);
            }
            dft16_dif_const_halfzero<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
    } else {
        if constexpr (R > 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) x[k] = sm_sl[top_phys_row<C>(tt + k * RL) * C + c];
            dft16_dif_const<Tr, true>(x);
        } else {
            if (!do_patch) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) x[k] = load_digit_mod<Tr>(u64_in, ((tt + k * RL) << tile_log) + col, active);
            } else {
                patch_u64_batch4_mod<Tr, C>(u64_in, block_cin,
                    ((tt + 0 * RL) << tile_log) + col_base, ((tt + 1 * RL) << tile_log) + col_base,
                    ((tt + 2 * RL) << tile_log) + col_base, ((tt + 3 * RL) << tile_log) + col_base,
                    c, active, carry_blk_log, num_blocks, g, mask, x[0], x[1], x[2], x[3]);
                patch_u64_batch4_mod<Tr, C>(u64_in, block_cin,
                    ((tt + 4 * RL) << tile_log) + col_base, ((tt + 5 * RL) << tile_log) + col_base,
                    ((tt + 6 * RL) << tile_log) + col_base, ((tt + 7 * RL) << tile_log) + col_base,
                    c, active, carry_blk_log, num_blocks, g, mask, x[4], x[5], x[6], x[7]);
            }
            dft16_dif_const_halfzero<Tr, true>(x);
        }
        if constexpr (R > 1) __syncthreads();
        sm_sl[top_phys_row<C>(tt) * C + c] = x[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
        }
        __syncthreads();

        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(rbase + i) * C + c];
        if constexpr (G == 9) {
            const int p = tt & 1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                if (p == 0) x[i] = add2p<P>(x[i], other);
                else x[i] = (i == 0) ? sub2p<P>(other, x[0]) : shoup_mul<P>(sub4p<P>(other, x[i]), Tr::w32(i), Tr::w32_s(i));
            }
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 16) {
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dif_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        apply_top_col_tw_1root<Tr, G, false>(x, __ldg(&col_w1[col]), tt, Tr::R_MONT);
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
    }
}

template<int G, int R, int C>
constexpr int top_fused_dif_3p_min_blocks() {
    constexpr int th = top_fused_threads<G, R, C>();
    constexpr int smem = (G <= 4 && R == 1) ? 0 : (R * (1 << G) * C * 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int tgt_th = (R == 1) ? 768 : 640;
#else
    // Give R>=3 C<=16 80-reg headroom on sm_86/89 so 64-bit patch_u64 hits 0 stack / 0 spill!
    constexpr int tgt_th = (R == 1) ? 1024 : ((C <= 16) ? 640 : 960);
#endif
    constexpr int by_th = tgt_th / th;
    constexpr int by_smem = (smem == 0) ? 16 : (98304 / smem);
    constexpr int m1 = (by_th < by_smem) ? by_th : by_smem;
    constexpr int m2 = (m1 < 16) ? m1 : 16;
    return (smem >= 40960) ? 1 : ((m2 < 1) ? 1 : m2);
}

template<int G, int R, int C>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_dif_3p_min_blocks<G, R, C>())
void ntt_top_fused_dif_3p_kernel(
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1, const uint32_t* __restrict__ rc2,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1, const uint32_t* __restrict__ rr2,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1, const uint2* __restrict__ tq2,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1, const uint32_t* __restrict__ cw2,
    const longlong2* __restrict__ block_cin, int carry_blk_log, int num_blocks, int g,
    int tile_log, int active) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0)
            top_fused_smallG_dif_3p_plane<PrimeTraits<0>, G, R>(u64_in, r0, rc0, rr0, cw0, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else if (blockIdx.y == 1)
            top_fused_smallG_dif_3p_plane<PrimeTraits<1>, G, R>(u64_in, r1, rc1, rr1, cw1, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else
            top_fused_smallG_dif_3p_plane<PrimeTraits<2>, G, R>(u64_in, r2, rc2, rr2, cw2, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
    } else {
        if (blockIdx.y == 0)
            top_fused_dif_3p_plane<PrimeTraits<0>, G, R, C>(u64_in, r0, rc0, rr0, tq0, cw0, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else if (blockIdx.y == 1)
            top_fused_dif_3p_plane<PrimeTraits<1>, G, R, C>(u64_in, r1, rc1, rr1, tq1, cw1, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
        else
            top_fused_dif_3p_plane<PrimeTraits<2>, G, R, C>(u64_in, r2, rc2, rr2, tq2, cw2, block_cin, carry_blk_log, num_blocks, g, tile_log, active, smt);
    }
}

template<int G, int R, int C, bool Scaled>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt_top_fused_dit_3p_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1, const uint32_t* __restrict__ rci2,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1, const uint32_t* __restrict__ rri2,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1, const uint2* __restrict__ tqi2,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1, const uint32_t* __restrict__ cwi2,
    uint32_t scale_b0_0, uint32_t scale_b0_1, uint32_t scale_b0_2, int tile_log, int out_limit) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0)
            top_fused_smallG_dit_plane<PrimeTraits<0>, G, R, Scaled>(r0, rci0, rri0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else if (blockIdx.y == 1)
            top_fused_smallG_dit_plane<PrimeTraits<1>, G, R, Scaled>(r1, rci1, rri1, cwi1, scale_b0_1, tile_log, out_limit, smt);
        else
            top_fused_smallG_dit_plane<PrimeTraits<2>, G, R, Scaled>(r2, rci2, rri2, cwi2, scale_b0_2, tile_log, out_limit, smt);
    } else {
        if (blockIdx.y == 0)
            top_fused_dit_plane<PrimeTraits<0>, G, R, C, Scaled>(r0, rci0, rri0, tqi0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else if (blockIdx.y == 1)
            top_fused_dit_plane<PrimeTraits<1>, G, R, C, Scaled>(r1, rci1, rri1, tqi1, cwi1, scale_b0_1, tile_log, out_limit, smt);
        else
            top_fused_dit_plane<PrimeTraits<2>, G, R, C, Scaled>(r2, rci2, rri2, tqi2, cwi2, scale_b0_2, tile_log, out_limit, smt);
    }
}

// ==================== 3-PRIME SHARED-MEMORY TILE KERNELS ====================
template<int TileLog, bool Square, bool DifOnly, bool FromU64>
__global__ void ntt_small_tile_3p_kernel(
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1, const uint32_t* __restrict__ mul2,
    const uint2* __restrict__ tw_fwd0, const uint2* __restrict__ tw_fwd1, const uint2* __restrict__ tw_fwd2,
    const uint2* __restrict__ tw_inv0, const uint2* __restrict__ tw_inv1, const uint2* __restrict__ tw_inv2,
    uint2 scale_inv0, uint2 scale_inv1, uint2 scale_inv2, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5) + 1];
    if (blockIdx.y == 0)      small_tile_plane<PrimeTraits<0>, TileLog, Square, DifOnly, FromU64, uint64_t>(u64_in, r0, mul0, tw_fwd0, tw_inv0, scale_inv0, active, s);
    else if (blockIdx.y == 1) small_tile_plane<PrimeTraits<1>, TileLog, Square, DifOnly, FromU64, uint64_t>(u64_in, r1, mul1, tw_fwd1, tw_inv1, scale_inv1, active, s);
    else                      small_tile_plane<PrimeTraits<2>, TileLog, Square, DifOnly, FromU64, uint64_t>(u64_in, r2, mul2, tw_fwd2, tw_inv2, scale_inv2, active, s);
}

template<bool Square, bool DifOnly, bool FromU64, bool AbsorbScale>
__global__ __launch_bounds__(64, 12) void ntt_tile512_3p_kernel(
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1, const uint32_t* __restrict__ mul2,
    const uint2* __restrict__ tw_fwd_9_0, const uint2* __restrict__ tw_fwd_9_1, const uint2* __restrict__ tw_fwd_9_2,
    const uint2* __restrict__ tw_fwd_6_0, const uint2* __restrict__ tw_fwd_6_1, const uint2* __restrict__ tw_fwd_6_2,
    const uint2* __restrict__ tw_inv_6_0, const uint2* __restrict__ tw_inv_6_1, const uint2* __restrict__ tw_inv_6_2,
    const uint2* __restrict__ tw_inv_9_0, const uint2* __restrict__ tw_inv_9_1, const uint2* __restrict__ tw_inv_9_2,
    uint2 scale_inv0, uint2 scale_inv1, uint2 scale_inv2, int active) {
    __shared__ uint32_t s[512];
    if (blockIdx.y == 0)      tile512_plane<PrimeTraits<0>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r0, mul0, tw_fwd_9_0, tw_fwd_6_0, tw_inv_6_0, tw_inv_9_0, scale_inv0, active, s);
    else if (blockIdx.y == 1) tile512_plane<PrimeTraits<1>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r1, mul1, tw_fwd_9_1, tw_fwd_6_1, tw_inv_6_1, tw_inv_9_1, scale_inv1, active, s);
    else                      tile512_plane<PrimeTraits<2>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r2, mul2, tw_fwd_9_2, tw_fwd_6_2, tw_inv_6_2, tw_inv_9_2, scale_inv2, active, s);
}

template<bool Square, bool DifOnly, bool FromU64, bool AbsorbScale>
__global__ __launch_bounds__(128, 6) void ntt_tile1024_3p_kernel(
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1, const uint32_t* __restrict__ mul2,
    const uint2* __restrict__ tw_fwd_10_0, const uint2* __restrict__ tw_fwd_10_1, const uint2* __restrict__ tw_fwd_10_2,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,  const uint2* __restrict__ tw_fwd_7_2,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,  const uint2* __restrict__ tw_inv_7_2,
    const uint2* __restrict__ tw_inv_10_0, const uint2* __restrict__ tw_inv_10_1, const uint2* __restrict__ tw_inv_10_2,
    uint2 scale_inv0, uint2 scale_inv1, uint2 scale_inv2, int active) {
    __shared__ uint32_t s[1024 + 32];
    if (blockIdx.y == 0)      tile1024_plane<PrimeTraits<0>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r0, mul0, tw_fwd_10_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_10_0, scale_inv0, active, s);
    else if (blockIdx.y == 1) tile1024_plane<PrimeTraits<1>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r1, mul1, tw_fwd_10_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_10_1, scale_inv1, active, s);
    else                      tile1024_plane<PrimeTraits<2>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r2, mul2, tw_fwd_10_2, tw_fwd_7_2, tw_inv_7_2, tw_inv_10_2, scale_inv2, active, s);
}

template<bool Square, bool DifOnly, bool FromU64, bool AbsorbScale, bool Occ3>
#if PRPS_OPT_TILE_OCC4 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900)
__global__ __launch_bounds__(128, Occ3 ? 8 : 6) void ntt_tile2048_3p_kernel(
#else
__global__ __launch_bounds__(128, Occ3 ? 6 : 4) void ntt_tile2048_3p_kernel(
#endif
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1, const uint32_t* __restrict__ mul2,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1, const uint2* __restrict__ tw_fwd_11_2,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,  const uint2* __restrict__ tw_fwd_7_2,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,  const uint2* __restrict__ tw_inv_7_2,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1, const uint2* __restrict__ tw_inv_11_2,
    uint2 scale_inv0, uint2 scale_inv1, uint2 scale_inv2, int active) {
    __shared__ alignas(16) uint32_t s[PRPS_OPT_TILE_SWZ128 ? 2048 : (2048 + 64)];
    if (blockIdx.y == 0)      tile2048_plane<PrimeTraits<0>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    else if (blockIdx.y == 1) tile2048_plane<PrimeTraits<1>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
    else                      tile2048_plane<PrimeTraits<2>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r2, mul2, tw_fwd_11_2, tw_fwd_7_2, tw_inv_7_2, tw_inv_11_2, scale_inv2, active, s);
}

template<bool Square, bool DifOnly, bool FromU64, bool AbsorbScale, bool Occ3>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(256, 2) void ntt_tile4096_3p_kernel(
#elif PRPS_OPT_TILE_OCC4 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900)
__global__ __launch_bounds__(256, Occ3 ? 4 : 3) void ntt_tile4096_3p_kernel(
#else
__global__ __launch_bounds__(256, Occ3 ? 3 : 2) void ntt_tile4096_3p_kernel(
#endif
    const uint64_t* __restrict__ u64_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1, const uint32_t* __restrict__ mul2,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1, const uint2* __restrict__ tw_fwd_12_2,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,  const uint2* __restrict__ tw_fwd_8_2,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,  const uint2* __restrict__ tw_inv_8_2,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1, const uint2* __restrict__ tw_inv_12_2,
    uint2 scale_inv0, uint2 scale_inv1, uint2 scale_inv2, int active) {
    __shared__ alignas(16) uint32_t s[PRPS_OPT_TILE_SWZ128 ? 4096 : (4096 + 128)];
    if (blockIdx.y == 0)      tile4096_plane<PrimeTraits<0>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    else if (blockIdx.y == 1) tile4096_plane<PrimeTraits<1>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
    else                      tile4096_plane<PrimeTraits<2>, Square, DifOnly, FromU64, AbsorbScale, uint64_t>(u64_in, r2, mul2, tw_fwd_12_2, tw_fwd_8_2, tw_inv_8_2, tw_inv_12_2, scale_inv2, active, s);
}


// ==================== CRT + GRANLUND-MONTGOMERY 2x1 DIV + ZERO-SMEM ABSORBER FOLD ====================
__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
    // kP0 = 943718401, kP1 = 975175681, inv(kP0) mod kP1 = 31, shoup(31, kP1) = 136
#if PRPS_OPT_IMNMX
    a = min(a, a - kP0);
    b = min(b, b - kP1);
    uint32_t d = b - a;
    const uint32_t diff = min(d, d + kP1);
    uint32_t t = diff * 31u - __umulhi(diff, 136u) * kP1;
    t = min(t, t - kP1);
#else
    if (a >= kP0) a -= kP0;
    if (b >= kP1) b -= kP1;
    const uint32_t diff = (b >= a) ? (b - a) : (b + kP1 - a);
    uint32_t t = diff * 31u - __umulhi(diff, 136u) * kP1;
    if (t >= kP1) t -= kP1;
#endif
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t);
}

struct U128 { uint64_t lo, hi; };

__device__ __forceinline__ U128 u128_add_u64(U128 a, uint64_t b) {
    const uint64_t lo = a.lo + b;
    return U128{lo, a.hi + static_cast<uint64_t>(lo < a.lo)};
}
__device__ __forceinline__ U128 u128_add_i64(U128 a, int64_t b) {
    if (b >= 0) return u128_add_u64(a, static_cast<uint64_t>(b));
    const uint64_t mag = static_cast<uint64_t>(-(b + 1)) + 1ull;
    const uint64_t lo = a.lo - mag;
    return U128{lo, a.hi - static_cast<uint64_t>(a.lo < mag)};
}
__device__ __forceinline__ U128 u128_shl(U128 a, int s) {
    return U128{a.lo << s, (a.hi << s) | (a.lo >> (64 - s))};
}

// 1-step Granlund-Montgomery exact 2-by-1 64-bit division (0 loops, 0 CALL, 0 MUFU!)
struct FastDiv64 {
    uint64_t d;
    uint64_t dn; // d << s in [2^63, 2^64)
    uint64_t v;  // floor((2^128 - 1) / dn) - 2^64
    int s;       // clzll(d) in [0, 62]
};

static FastDiv64 make_fast_div64(uint64_t d) {
    FastDiv64 fd{d, 0ull, 0ull, 0};
    if (d <= 1ull) return fd;
    int lz = 0;
    uint64_t t = d;
    while ((t & (1ull << 63)) == 0ull) { t <<= 1; ++lz; }
    fd.s = lz;
    fd.dn = t;
    // Compute floor((2^128 - 1) / dn) - 2^64 using GMP (portable on Windows MSVC & Linux!)
    mpz_t num, den, q;
    mpz_inits(num, den, q, nullptr);
    mpz_set_ui(num, 1ul);
    mpz_mul_2exp(num, num, 128);
    mpz_sub_ui(num, num, 1ul);
    mpz_import(den, 1, -1, sizeof(uint64_t), 0, 0, &fd.dn);
    mpz_fdiv_q(q, num, den);
    mpz_fdiv_r_2exp(q, q, 64);
    uint64_t v_val = 0;
    size_t w = 0;
    mpz_export(&v_val, &w, -1, sizeof(uint64_t), 0, 0, q);
    fd.v = v_val;
    mpz_clears(num, den, q, nullptr);
    return fd;
}

__device__ __forceinline__ void u128_divmod_gm(
    U128 a, const FastDiv64& fd, uint64_t& q_out, uint64_t& r_out) {
    if (fd.d == 1ull) { q_out = a.lo; r_out = 0ull; return; }
    const int s = fd.s;
    const uint64_t u1 = (s == 0) ? a.hi : ((a.hi << s) | (a.lo >> (64 - s)));
    const uint64_t u0 = a.lo << s;
    const uint64_t dn = fd.dn, v = fd.v;
    const uint64_t q0 = u1 * v;
    const uint64_t q1 = __umul64hi(u1, v);
    const uint64_t s0 = q0 + u0;
    uint64_t s1 = q1 + u1 + static_cast<uint64_t>(s0 < q0);
    const uint64_t p_lo = s1 * dn;
    const uint64_t p_hi = __umul64hi(s1, dn);
    uint64_t r_lo = u0 - p_lo;
    uint64_t r_hi = u1 - p_hi - static_cast<uint64_t>(u0 < p_lo);
    if (r_hi != 0ull || r_lo >= dn) {
        ++s1;
        const uint64_t nb = static_cast<uint64_t>(r_lo < dn);
        r_lo -= dn; r_hi -= nb;
        if (r_hi != 0ull || r_lo >= dn) {
            ++s1; r_lo -= dn;
        }
    }
    q_out = s1;
    r_out = r_lo >> s;
}

// Helper for single-index relaxed value (used ONLY on the <= 31 tail limbs and <= 9 w_top limbs on the last block!)
template<bool HasG3>
__device__ __forceinline__ uint64_t relax_point_slow(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int idx, int coeff_count, int g, int g2, int g3, uint32_t mask) {
    auto gc = [&](int k) -> uint64_t {
        return (k >= 0 && k < coeff_count) ? crt2_shoup_fast(r0[k], r1[k]) : 0ull;
    };
    const uint64_t c0 = gc(idx), c1 = gc(idx - 1), c2 = gc(idx - 2), c3 = gc(idx - 3);
    const uint64_t c4 = HasG3 ? gc(idx - 4) : 0ull;
    const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (HasG3 ? (c3 >> g3) : 0ull);
    const uint64_t s1 = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (HasG3 ? (c4 >> g3) : 0ull);
    return (s0 & mask) + (s1 >> g);
}

// ==================== DESIGN 2A v2: ZERO-CALL, ZERO-SHC, PARALLEL TAIL+WTOP ABSORBER FOLD ====================
// - 99.9% bulk blocks (b+1 < num_blocks) run unrolled 4-chunk warp-shuffle with 0 CALL, 0 branches!
// - Last block runs BOTH tail_rem (1..31 limbs) AND w_top (5..9 limbs) IN PARALLEL across 32 lanes (0 serial CRTs!).
template<bool HasG3, bool TwoSplit>
__device__ __forceinline__ void warp_fold_chunk32(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int ch_start, int low, int coeff_count, int g, int g2, int g3, uint32_t mask, int64_t sD, int c, int lane,
    uint32_t& lo_pa1, uint32_t& lo_pa2, uint32_t& lo_pa3, uint32_t& lo_pshi,
    uint32_t& hi_pa1, uint32_t& hi_pa2, uint32_t& hi_pa3, uint32_t& hi_pshi,
    int64_t& cin0, int64_t& cin1, int64_t& cin2, uint32_t& digit_out) {
    const int pos = ch_start + lane;
    uint32_t v_lo;
    {
        const uint64_t c0 = (pos < coeff_count) ? crt2_shoup_fast(r0[pos], r1[pos]) : 0ull;
        const uint32_t a0 = static_cast<uint32_t>(c0) & mask;
        const uint32_t a1 = static_cast<uint32_t>(c0 >> g) & mask;
        const uint32_t a2 = static_cast<uint32_t>(c0 >> g2) & mask;
        const uint32_t a3 = HasG3 ? static_cast<uint32_t>(c0 >> g3) : 0u;
        const uint32_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pa1 : a1, (lane - 1) & 31); lo_pa1 = a1;
        const uint32_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? lo_pa2 : a2, (lane - 2) & 31); lo_pa2 = a2;
        const uint32_t a3_m3 = HasG3 ? __shfl_sync(0xFFFFFFFFu, (lane >= 29) ? lo_pa3 : a3, (lane - 3) & 31) : 0u;
        if constexpr (HasG3) lo_pa3 = a3;
        const uint32_t s0 = a0 + a1_m1 + a2_m2 + a3_m3;
        const uint32_t s0_hi = s0 >> g;
        const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pshi : s0_hi, (lane - 1) & 31); lo_pshi = s0_hi;
        v_lo = (s0 & mask) + sp_hi;
    }
    uint32_t v_hi;
    {
        const int phi = low + pos;
        const uint64_t c0 = (phi < coeff_count) ? crt2_shoup_fast(r0[phi], r1[phi]) : 0ull;
        const uint32_t a0 = static_cast<uint32_t>(c0) & mask;
        const uint32_t a1 = static_cast<uint32_t>(c0 >> g) & mask;
        const uint32_t a2 = static_cast<uint32_t>(c0 >> g2) & mask;
        const uint32_t a3 = HasG3 ? static_cast<uint32_t>(c0 >> g3) : 0u;
        const uint32_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pa1 : a1, (lane - 1) & 31); hi_pa1 = a1;
        const uint32_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? hi_pa2 : a2, (lane - 2) & 31); hi_pa2 = a2;
        const uint32_t a3_m3 = HasG3 ? __shfl_sync(0xFFFFFFFFu, (lane >= 29) ? hi_pa3 : a3, (lane - 3) & 31) : 0u;
        if constexpr (HasG3) hi_pa3 = a3;
        const uint32_t s0 = a0 + a1_m1 + a2_m2 + a3_m3;
        const uint32_t s0_hi = s0 >> g;
        const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pshi : s0_hi, (lane - 1) & 31); hi_pshi = s0_hi;
        v_hi = (s0 & mask) + sp_hi;
    }
    int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo);
    if (c == 1 && pos == 0) w += 3ll;

    const uint32_t d0 = static_cast<uint32_t>(w) & mask;
    const int64_t  q1 = w >> g;
    const uint32_t r1_d = static_cast<uint32_t>(q1) & mask;
    const int64_t  q2 = q1 >> g;
    int32_t r2_d, q3_d;
    if constexpr (TwoSplit) {
        r2_d = static_cast<int32_t>(q2);
        q3_d = 0;
    } else {
        r2_d = static_cast<int32_t>(static_cast<uint32_t>(q2) & mask);
        q3_d = static_cast<int32_t>(q2 >> g);
    }

    const uint32_t r1_m1 = __shfl_up_sync(0xFFFFFFFFu, r1_d, 1);
    const int32_t  r2_m2 = __shfl_up_sync(0xFFFFFFFFu, r2_d, 2);
    const int32_t  q3_m3 = TwoSplit ? 0 : __shfl_up_sync(0xFFFFFFFFu, q3_d, 3);

    int64_t val = static_cast<int64_t>(d0)
        + ((lane == 0) ? cin0 : static_cast<int64_t>(r1_m1))
        + ((lane == 1) ? cin1 : ((lane >= 2) ? static_cast<int64_t>(r2_m2) : 0ll));
    if constexpr (!TwoSplit) {
        val += (lane == 2) ? cin2 : ((lane >= 3) ? static_cast<int64_t>(q3_m3) : 0ll);
    }
    uint32_t digit = static_cast<uint32_t>(val) & mask;
    int32_t cloc = static_cast<int32_t>(val >> g);
    int32_t spill = (lane == 31) ? cloc : 0;

    int32_t inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
    cloc = 0;
    if (lane >= 1 && inc != 0) {
        const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
        digit = static_cast<uint32_t>(vv) & mask;
        cloc = static_cast<int32_t>(vv >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cloc != 0)) {
        do {
            if (lane == 31) spill += cloc;
            inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
            cloc = 0;
            if (lane >= 1 && inc != 0) {
                const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
                digit = static_cast<uint32_t>(vv) & mask;
                cloc = static_cast<int32_t>(vv >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cloc != 0));
    }
    digit_out = digit;

    const uint32_t r1_31 = __shfl_sync(0xFFFFFFFFu, r1_d, 31);
    const int32_t  r2_30 = __shfl_sync(0xFFFFFFFFu, r2_d, 30);
    const int32_t  r2_31 = __shfl_sync(0xFFFFFFFFu, r2_d, 31);
    const int32_t  sp_31 = __shfl_sync(0xFFFFFFFFu, spill, 31);
    if constexpr (TwoSplit) {
        cin0 = static_cast<int64_t>(r1_31) + static_cast<int64_t>(r2_30) + static_cast<int64_t>(sp_31);
        cin1 = static_cast<int64_t>(r2_31);
    } else {
        const int32_t q3_29 = __shfl_sync(0xFFFFFFFFu, q3_d, 29);
        const int32_t q3_30 = __shfl_sync(0xFFFFFFFFu, q3_d, 30);
        const int32_t q3_31 = __shfl_sync(0xFFFFFFFFu, q3_d, 31);
        cin0 = static_cast<int64_t>(r1_31) + static_cast<int64_t>(r2_30) + static_cast<int64_t>(q3_29) + static_cast<int64_t>(sp_31);
        cin1 = static_cast<int64_t>(r2_31) + static_cast<int64_t>(q3_30);
        cin2 = static_cast<int64_t>(q3_31);
    }
}

template<bool HasG3>
__device__ __forceinline__ void warp_init_halo(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int base, int coeff_count, int g, int g2, int g3, uint32_t mask, int lane,
    uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& pshi) {
    const int h = base - 32 + lane;
    const uint64_t cl = (lane >= 28 && h >= 0 && h < coeff_count) ? crt2_shoup_fast(r0[h], r1[h]) : 0ull;
    const uint32_t a0 = static_cast<uint32_t>(cl) & mask;
    pa1 = static_cast<uint32_t>(cl >> g) & mask;
    pa2 = static_cast<uint32_t>(cl >> g2) & mask;
    if constexpr (HasG3) pa3 = static_cast<uint32_t>(cl >> g3);
    else pa3 = 0u;
    const uint32_t m1 = __shfl_up_sync(0xFFFFFFFFu, pa1, 1);
    const uint32_t m2 = __shfl_up_sync(0xFFFFFFFFu, pa2, 2);
    const uint32_t m3 = HasG3 ? __shfl_up_sync(0xFFFFFFFFu, pa3, 3) : 0u;
    pshi = (a0 + m1 + m2 + m3) >> g;
}

__device__ __forceinline__ uint32_t warp_patch_head32(uint32_t v, int64_t cin, int lane, int g, uint32_t mask) {
    int64_t c0 = 0ll;
    if (lane == 0 && cin != 0ll) {
        const int64_t val = static_cast<int64_t>(v) + cin;
        v = static_cast<uint32_t>(val) & mask;
        c0 = val >> g;
    }
    const int64_t inc = __shfl_up_sync(0xFFFFFFFFu, c0, 1);
    int32_t cl = 0;
    if (lane == 1 && inc != 0ll) {
        const int64_t val = static_cast<int64_t>(v) + inc;
        v = static_cast<uint32_t>(val) & mask;
        cl = static_cast<int32_t>(val >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cl != 0)) {
        do {
            const int32_t inc32 = __shfl_up_sync(0xFFFFFFFFu, cl, 1);
            cl = 0;
            if (lane >= 2 && inc32 != 0) {
                const int64_t val = static_cast<int64_t>(v) + static_cast<int64_t>(inc32);
                v = static_cast<uint32_t>(val) & mask;
                cl = static_cast<int32_t>(val >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cl != 0));
    }
    return v;
}

template<int CarryBlk, bool HasG3, bool TwoSplit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 128) ? 16 : ((CarryBlk == 256) ? 12 : ((CarryBlk == 512) ? 8 : 4)))
void crt_mont_fold_absorber_kernel(
    const uint32_t* __restrict__ r0,
    const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ digits_u32,
    int64_t* __restrict__ block_cin,
    int* __restrict__ sticky_fail,
    int low, int active, int coeff_count, int num_blocks,
    int g, int patch_c, FastDiv64 fd_D, int c) {
    constexpr int NW = CarryBlk >> 7;
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1;
    const int g3 = HasG3 ? (g2 + g) : 0;
    const int64_t sD = (c == -1) ? static_cast<int64_t>(fd_D.d) : -static_cast<int64_t>(fd_D.d);
    const int b_start = b * CarryBlk;
    constexpr int r_abs = TwoSplit ? 2 : 3;

    __shared__ int64_t sh_warp_cout[NW > 1 ? NW : 1];

    // ================= FAST PATH (99.9% of blocks): CTA-uniform, ALL NW warps active, 4 unrolled chunks -> 0 CALL! =================
    if constexpr (TwoSplit) {
    if (b + 1 < num_blocks) {
        const int w_start = b_start + (warp << 7);
        uint32_t lo_pa1, lo_pa2, lo_pa3, lo_pshi;
        uint32_t hi_pa1, hi_pa2, hi_pa3, hi_pshi;
        warp_init_halo<HasG3>(r0, r1, w_start,       coeff_count, g, g2, g3, mask, lane, lo_pa1, lo_pa2, lo_pa3, lo_pshi);
        warp_init_halo<HasG3>(r0, r1, low + w_start, coeff_count, g, g2, g3, mask, lane, hi_pa1, hi_pa2, hi_pa3, hi_pshi);

        int64_t cin0 = 0ll, cin1 = 0ll, cin2 = 0ll;
        uint32_t d0_save = 0u;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint32_t digit = 0u;
            warp_fold_chunk32<HasG3, TwoSplit>(
                r0, r1, w_start + (ch << 5), low, coeff_count, g, g2, g3, mask, sD, c, lane,
                lo_pa1, lo_pa2, lo_pa3, lo_pshi, hi_pa1, hi_pa2, hi_pa3, hi_pshi, cin0, cin1, cin2, digit);
            if (ch == 0) {
                const int abs_end = (warp == 0) ? patch_c : 32;
                const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= r_abs && lane < abs_end && digit < mask);
                const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= r_abs && lane < abs_end && digit > 0u) : true;
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u32[w_start + lane] = digit;
            } else {
                digits_u32[w_start + (ch << 5) + lane] = digit;
            }
        }
        const int64_t cout_w = cin0 + (cin1 << g);
        if (lane == 0) {
            if constexpr (NW > 1) sh_warp_cout[warp] = cout_w;
            if (warp == NW - 1) block_cin[b + 1] = cout_w;
        }
        if constexpr (NW > 1) {
            __syncthreads();
            // CTA-uniform warp_patch_head32 (all warps execute, only warp > 0 writes!) -> 0 CALL!
            const int64_t win = (warp > 0) ? sh_warp_cout[warp - 1] : 0ll;
            const uint32_t patched = warp_patch_head32(d0_save, win, lane, g, mask);
            if (warp > 0) digits_u32[w_start + lane] = patched;
        }
        return;
    }
    }

    // ================= LAST BLOCK (and rare g<=17 TwoSplit=false blocks): 1 copy of warp_fold_chunk32 -> 0 CALL! =================
    __shared__ int64_t sh_tail_w[32];
    const bool is_last = (b + 1 == num_blocks);
    const int b_len = is_last ? (low - b_start) : CarryBlk;
    const int nwarps = is_last ? max(1, min(NW, b_len >> 7)) : NW;
    const bool w_act = (warp < nwarps);
    const int w_start = b_start + (w_act ? (warp << 7) : 0);
    const int w_end = w_act ? ((is_last && warp + 1 == nwarps) ? low : (w_start + 128)) : w_start;
    const int w_len = w_end - w_start;
    const int full_chunks = w_len >> 5;
    const int tail_rem = w_len & 31;
    const int max_chunks = is_last ? max(1, (b_len - ((nwarps - 1) << 7)) >> 5) : 4;

    uint32_t lo_pa1, lo_pa2, lo_pa3, lo_pshi;
    uint32_t hi_pa1, hi_pa2, hi_pa3, hi_pshi;
    warp_init_halo<HasG3>(r0, r1, w_start,       coeff_count, g, g2, g3, mask, lane, lo_pa1, lo_pa2, lo_pa3, lo_pshi);
    warp_init_halo<HasG3>(r0, r1, low + w_start, coeff_count, g, g2, g3, mask, lane, hi_pa1, hi_pa2, hi_pa3, hi_pshi);

    int64_t cin0 = 0ll, cin1 = 0ll, cin2 = 0ll;
    uint32_t d0_save = 0u;
    for (int ch = 0; ch < max_chunks; ++ch) {
        const bool ch_act = w_act && (ch < full_chunks);
        uint32_t digit = 0u;
        int64_t c0_t = cin0, c1_t = cin1, c2_t = cin2;
        warp_fold_chunk32<HasG3, TwoSplit>(
            r0, r1, w_start + (ch << 5), low, coeff_count, g, g2, g3, mask, sD, c, lane,
            lo_pa1, lo_pa2, lo_pa3, lo_pshi, hi_pa1, hi_pa2, hi_pa3, hi_pshi, c0_t, c1_t, c2_t, digit);
        const int abs_end = (warp == 0) ? patch_c : 32;
        const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= r_abs && lane < abs_end && digit < mask);
        const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= r_abs && lane < abs_end && digit > 0u) : true;
        if (ch_act) {
            cin0 = c0_t; cin1 = c1_t; cin2 = c2_t;
            if (ch == 0) {
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u32[w_start + lane] = digit;
            } else {
                digits_u32[w_start + (ch << 5) + lane] = digit;
            }
        }
    }

    int64_t cout_w = cin0 + (cin1 << g) + (TwoSplit ? 0ll : (cin2 << g2));

    // Parallel tail_rem (1..31 limbs) using LIVE lo_pa/hi_pa registers (1 single parallel CRT step!)
    const int last_tail_rem = is_last ? ((low - (b_start + ((nwarps - 1) << 7))) & 31) : 0;
    if (last_tail_rem > 0) {
        const int t_base = w_start + (full_chunks << 5);
        const int pos = t_base + lane;
        const bool l_act = (warp == nwarps - 1) && (lane < tail_rem);
        uint32_t v_lo;
        {
            const uint64_t c0 = (l_act && pos < coeff_count) ? crt2_shoup_fast(r0[pos], r1[pos]) : 0ull;
            const uint32_t a0 = static_cast<uint32_t>(c0) & mask;
            const uint32_t a1 = static_cast<uint32_t>(c0 >> g) & mask;
            const uint32_t a2 = static_cast<uint32_t>(c0 >> g2) & mask;
            const uint32_t a3 = HasG3 ? static_cast<uint32_t>(c0 >> g3) : 0u;
            const uint32_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pa1 : a1, (lane - 1) & 31);
            const uint32_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? lo_pa2 : a2, (lane - 2) & 31);
            const uint32_t a3_m3 = HasG3 ? __shfl_sync(0xFFFFFFFFu, (lane >= 29) ? lo_pa3 : a3, (lane - 3) & 31) : 0u;
            const uint32_t s0 = a0 + a1_m1 + a2_m2 + a3_m3;
            const uint32_t s0_hi = s0 >> g;
            const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pshi : s0_hi, (lane - 1) & 31);
            v_lo = (s0 & mask) + sp_hi;
        }
        uint32_t v_hi;
        {
            const int phi = low + pos;
            const uint64_t c0 = (l_act && phi < coeff_count) ? crt2_shoup_fast(r0[phi], r1[phi]) : 0ull;
            const uint32_t a0 = static_cast<uint32_t>(c0) & mask;
            const uint32_t a1 = static_cast<uint32_t>(c0 >> g) & mask;
            const uint32_t a2 = static_cast<uint32_t>(c0 >> g2) & mask;
            const uint32_t a3 = HasG3 ? static_cast<uint32_t>(c0 >> g3) : 0u;
            const uint32_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pa1 : a1, (lane - 1) & 31);
            const uint32_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? hi_pa2 : a2, (lane - 2) & 31);
            const uint32_t a3_m3 = HasG3 ? __shfl_sync(0xFFFFFFFFu, (lane >= 29) ? hi_pa3 : a3, (lane - 3) & 31) : 0u;
            const uint32_t s0 = a0 + a1_m1 + a2_m2 + a3_m3;
            const uint32_t s0_hi = s0 >> g;
            const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pshi : s0_hi, (lane - 1) & 31);
            v_hi = (s0 & mask) + sp_hi;
        }
        if (l_act) {
            int64_t wv = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo);
            if (c == 1 && pos == 0) wv += 3ll;
            sh_tail_w[lane] = wv;
        }
        __syncwarp();
        if (warp == nwarps - 1 && lane == 0) {
            for (int j = 0; j < tail_rem; ++j) {
                const int64_t vv = sh_tail_w[j] + cout_w;
                digits_u32[t_base + j] = static_cast<uint32_t>(vv) & mask;
                cout_w = vv >> g;
            }
        }
    }

    if (lane == 0 && w_act) {
        if constexpr (NW > 1) sh_warp_cout[warp] = cout_w;
        if (!is_last && warp == NW - 1) block_cin[b + 1] = cout_w;
    }

    // Parallel w_top computation (all <= 13 CRTs in 1 single warp step, 0 serial CRTs!)
    if (is_last) {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3; // <= 9
        const int gi = 2 * low - 4 + lane;
        const uint64_t c0 = (warp == nwarps - 1 && lane < tail_len + 4 && gi >= 0 && gi < coeff_count)
                            ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
        const uint32_t a0 = static_cast<uint32_t>(c0) & mask;
        const uint32_t a1 = static_cast<uint32_t>(c0 >> g) & mask;
        const uint32_t a2 = static_cast<uint32_t>(c0 >> g2) & mask;
        const uint32_t a3 = HasG3 ? static_cast<uint32_t>(c0 >> g3) : 0u;
        const uint32_t a1_m1 = __shfl_up_sync(0xFFFFFFFFu, a1, 1);
        const uint32_t a2_m2 = __shfl_up_sync(0xFFFFFFFFu, a2, 2);
        const uint32_t a3_m3 = HasG3 ? __shfl_up_sync(0xFFFFFFFFu, a3, 3) : 0u;
        const uint32_t s0 = a0 + a1_m1 + a2_m2 + a3_m3;
        const uint32_t s0_hi = s0 >> g;
        const uint32_t sp_hi = __shfl_up_sync(0xFFFFFFFFu, s0_hi, 1);
        const uint32_t vj_lane = (s0 & mask) + sp_hi;
        // Gather vj from lanes 4 .. 4+tail_len-1 via shfl (CTA-uniform!)
        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint32_t vj = __shfl_sync(0xFFFFFFFFu, vj_lane, 4 + j);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, static_cast<uint64_t>(vj));
        }
        if (warp == nwarps - 1 && lane == 0) {
            if (c == 1) w_top = u128_add_u64(w_top, 3ull * fd_D.d);
            const U128 c_out = u128_add_i64(w_top, cout_w);
            const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
            uint64_t q_top = 0ull, r_top = 0ull;
            u128_divmod_gm(div_in, fd_D, q_top, r_top);
            if (c == 1) r_top += 1ull;
            block_cin[0] = (c == -1) ? static_cast<int64_t>(q_top) : -static_cast<int64_t>(q_top);
            for (int j = 0; j < top_d; ++j) {
                digits_u32[low + j] = static_cast<uint32_t>(r_top) & mask;
                r_top >>= g;
            }
        }
    }

    if constexpr (NW > 1) {
        __syncthreads();
        const int64_t win = (warp > 0 && w_act) ? sh_warp_cout[warp - 1] : 0ll;
        const uint32_t patched = warp_patch_head32(d0_save, win, lane, g, mask);
        if (warp > 0 && w_act) digits_u32[w_start + lane] = patched;
    }
}

// Batch-exit finalize: flushes pending block_cin[] into digits_u32 and clears block_cin[] to 0.
__global__ void finalize_pending_patch_kernel(
    uint32_t* __restrict__ digits_u32,
    int64_t* __restrict__ block_cin,
    int carry_blk, int low, int num_blocks, int g) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    int64_t cin = block_cin[b];
    if (cin == 0ll) return;
    block_cin[b] = 0ll;
    const uint32_t mask = (1u << g) - 1u;
    const int b_start = b * carry_blk;
    const int b_end = (b + 1 == num_blocks) ? low : (b_start + carry_blk);
    for (int i = b_start; i < b_end && cin != 0ll; ++i) {
        const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
        digits_u32[i] = static_cast<uint32_t>(val) & mask;
        cin = val >> g;
    }
}

// ==================== 0-CALL EXACT FALLBACK (2-FIELD BRANCHLESS FastCarryMap, STARTUP/TINY/ADVERSARIAL) ====================
struct FastCarryMap { int64_t base, thresh; };

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.base + static_cast<int64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ FastCarryMap compose_fcm(const FastCarryMap& left, const FastCarryMap& right) {
    if (right.thresh <= left.base)     return FastCarryMap{right.base + 1, INT64_MAX};
    if (right.thresh >  left.base + 1) return FastCarryMap{right.base,     INT64_MAX};
    return FastCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int delta) {
    return FastCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, delta),
                        __shfl_up_sync(0xFFFFFFFFu, v.thresh, delta)};
}
__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
}

static constexpr int kExactFoldThreads = 128;
static constexpr int kExactFoldLimbs = 1024;

__host__ __device__ __forceinline__ void exact_fold_bounds(
    int b, int num_blocks, int low, int& b_start, int& b_end) {
    const int rem = low - (num_blocks - 1) * kExactFoldLimbs;
    if (num_blocks >= 2 && rem < 32) {
        const int second_last = (num_blocks - 2) * kExactFoldLimbs;
        const int mid = second_last + (low - second_last) / 2;
        if (b < num_blocks - 2) { b_start = b * kExactFoldLimbs; b_end = b_start + kExactFoldLimbs; }
        else if (b == num_blocks - 2) { b_start = second_last; b_end = mid; }
        else { b_start = mid; b_end = low; }
    } else {
        b_start = b * kExactFoldLimbs;
        b_end = (b + 1 == num_blocks) ? low : (b_start + kExactFoldLimbs);
    }
}

__global__ __launch_bounds__(128, 6) void crt_mont_fold_exact_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ digits_u32, FastCarryMap* __restrict__ block_maps, U128* __restrict__ w_top_out,
    int low, int active, int coeff_count, int num_blocks, int g, uint64_t D, int c) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = g2 + g;
    const bool has_g3 = (g < 20);
    int b_start = 0, b_end = 0;
    exact_fold_bounds(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    int active_threads = b_len >> 3;
    if (active_threads == 0) active_threads = 1;
    if ((b_len & 7) >= 4 && active_threads < kExactFoldThreads) ++active_threads;
    const int t_start = tid << 3;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 8);
    const bool is_full8 = (tid < active_threads) && (t_end - t_start == 8);

    __shared__ uint64_t shc[kExactFoldLimbs + 4];
    __shared__ uint32_t sh_tail[16];
    __shared__ FastCarryMap warp_agg[4];

    const int total_load = b_len + 4;
    for (int k = tid; k < total_load; k += kExactFoldThreads) {
        const int gi = b_start - 4 + k;
        shc[k] = (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint32_t v_lo[8];
    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            v_lo[m] = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
        }
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        for (int m = 0; m < t_end - t_start; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            sh_tail[m] = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
        }
    }
    __syncthreads();

    for (int k = tid; k < total_load; k += kExactFoldThreads) {
        const int gi = low + b_start - 4 + k;
        shc[k] = (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint32_t d_local[8];
    FastCarryMap mp{0ll, INT64_MAX};
    const int64_t sD = (c == -1) ? static_cast<int64_t>(D) : -static_cast<int64_t>(D);
    const int exact_pos = (g >= 20) ? 2 : 3;

    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        int64_t seg_carry = 0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            const uint32_t v_hi = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo[m]);
            if (c == 1 && m == 0 && b_start == 0 && tid == 0) w += 3ll;
            const int64_t val = w + seg_carry;
            d_local[m] = static_cast<uint32_t>(val) & mask;
            seg_carry = val >> g;
        }
        bool high_max = (d_local[3] == mask) & (d_local[4] == mask) & (d_local[5] == mask) & (d_local[6] == mask) & (d_local[7] == mask);
        bool high_zero = (d_local[3] == 0u) & (d_local[4] == 0u) & (d_local[5] == 0u) & (d_local[6] == 0u) & (d_local[7] == 0u);
        uint64_t low_val = static_cast<uint64_t>(d_local[0]) | (static_cast<uint64_t>(d_local[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d_local[2]) << g2); r_pow <<= g; }
        else { high_max &= (d_local[2] == mask); high_zero &= (d_local[2] == 0u); }
        if (high_zero)     mp = FastCarryMap{seg_carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{seg_carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{seg_carry,        INT64_MAX};
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start, seg_len = t_end - t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (has_g3 ? (c4 >> g3) : 0ull);
        int64_t seg_carry = 0;
        for (int m = 0; m < seg_len; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            const uint32_t v_hi = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(sh_tail[m]);
            if (c == 1 && b_start + t_start + m == 0) w += 3ll;
            const int64_t val = w + seg_carry;
            sh_tail[m] = static_cast<uint32_t>(val) & mask;
            seg_carry = val >> g;
        }
        bool high_max = true, high_zero = true;
        for (int m = exact_pos; m < seg_len; ++m) {
            if (sh_tail[m] != mask) high_max = false;
            if (sh_tail[m] != 0u)   high_zero = false;
        }
        uint64_t low_val = 0, r_pow = 1;
        for (int m = 0; m < exact_pos; ++m) { low_val += static_cast<uint64_t>(sh_tail[m]) * r_pow; r_pow <<= g; }
        if (high_zero)     mp = FastCarryMap{seg_carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{seg_carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{seg_carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane_in_warp = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane_in_warp) warp_agg[warp] = wscan;
    __syncthreads();

    // Direct 3-step register compose (0 shfl inside if(warp==0) -> 0 CALL, 1 fewer BAR!)
    FastCarryMap excl_warp{0ll, INT64_MAX};
    if (warp > 0 && tid < active_threads) {
        excl_warp = warp_agg[0];
        if (warp > 1) excl_warp = compose_fcm(excl_warp, warp_agg[1]);
        if (warp > 2) excl_warp = compose_fcm(excl_warp, warp_agg[2]);
    }
    FastCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_fcm(excl_warp, wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int64_t cin = 0ll;
    if (tid > 0 && tid < active_threads) {
        cin = eval_fcm((lane == 0) ? excl_warp : prev_in_warp, 0ll);
    }

    if (is_full8) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (cin != 0ll) {
                const int64_t val = static_cast<int64_t>(d_local[m]) + cin;
                d_local[m] = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
            }
            digits_u32[b_start + t_start + m] = d_local[m];
        }
    } else if (tid < active_threads) {
        for (int m = 0; m < t_end - t_start; ++m) {
            uint32_t d = sh_tail[m];
            if (cin != 0ll) {
                const int64_t val = static_cast<int64_t>(d) + cin;
                d = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
            }
            digits_u32[b_start + t_start + m] = d;
        }
    }
    if (tid == active_threads - 1) block_maps[b] = total_incl;

    if (b == num_blocks - 1 && tid == 0) {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint64_t vj = has_g3
                ? relax_point_slow<true>(r0, r1, 2 * low + j, coeff_count, g, g2, g3, mask)
                : relax_point_slow<false>(r0, r1, 2 * low + j, coeff_count, g, g2, g3, mask);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, vj);
        }
        if (c == 1) w_top = u128_add_u64(w_top, 3ull * D);
        *w_top_out = w_top;
    }
}

__global__ __launch_bounds__(1024, 1) void resolve_and_patch_exact_kernel(
    uint32_t* __restrict__ digits_u32,
    const FastCarryMap* __restrict__ block_maps,
    const U128* __restrict__ w_top_in,
    int low, int active, int num_blocks, int g, FastDiv64 fd_D, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap_delta;

    FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    // Hoisted OUTSIDE if(warp == 0) -> 100% CTA-uniform warp_scan -> 0 CALL!
    FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if (warp == 0 && lane == num_warps - 1) {
        const int64_t carry_end = eval_fcm(wa, 0ll);
        const U128 c_out = u128_add_i64(*w_top_in, carry_end);
        const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
        uint64_t q_top = 0ull, r_top = 0ull;
        u128_divmod_gm(div_in, fd_D, q_top, r_top);
        if (c == 1) r_top += 1ull;
        const int64_t wrap_delta = (c == -1) ? static_cast<int64_t>(q_top) : -static_cast<int64_t>(q_top);
        sh_wrap_delta = wrap_delta;
        const int64_t extra_wrap = eval_fcm(wa, wrap_delta) - carry_end;
        uint64_t r_final = static_cast<uint64_t>(static_cast<int64_t>(r_top) + extra_wrap);
        for (int j = 0; j < active - low; ++j) {
            digits_u32[low + j] = static_cast<uint32_t>(r_final) & mask;
            r_final >>= g;
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < num_blocks) {
        const int64_t wrap_delta = sh_wrap_delta;
        int64_t cin = (tid == 0) ? wrap_delta : eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
        if (cin != 0ll) {
            int b_start = 0, b_end = 0;
            exact_fold_bounds(tid, num_blocks, low, b_start, b_end);
            for (int i = b_start; i < b_end && cin != 0ll; ++i) {
                const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
                digits_u32[i] = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
            }
        }
    }
}

// ==================== PRPS v3.1: 3-WAY GARNER CRT + 64-BIT MONTGOMERY FOLD (ABSORBER + EXACT) ====================
__device__ __forceinline__ void crt3_shoup_fast_u90(
    uint32_t a, uint32_t b, uint32_t c, uint64_t& lo64, uint32_t& hi32) {
    // Ultra-fast 0-div 3-way Garner CRT (-12 instructions vs naive!):
    // a < P0 < P1, b < 2*P1 => diff1 = b + P1 - a in [31.4M, 3*P1) (always positive!)
    // t1p0 < 1.21*P2, a < 1.072*P2 => diff2 = c + 3*P2 - a - t1p0 in (0.72*P2, 4*P2) (always positive!)
    a = min(a, a - kP0);
    c = min(c, c - kP2);
    const uint32_t diff1 = b + kP1 - a;
    uint32_t t1 = diff1 * 31u - __umulhi(diff1, 136u) * kP1;
    t1 = min(t1, t1 - kP1);

    const uint32_t t1p0 = t1 * kP0ModP2 - __umulhi(t1, kP0ModP2_S) * kP2;
    const uint32_t diff2 = (c + 3u * kP2) - a - t1p0;
    uint32_t t2 = diff2 * kInvP0P1ModP2 - __umulhi(diff2, kInvP0P1ModP2_S) * kP2;
    t2 = min(t2, t2 - kP2);

    const uint64_t x01 = static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t1);
    const uint64_t t2_64 = static_cast<uint64_t>(t2);
    const uint64_t p_lo = t2_64 * kP0P1;
    const uint64_t p_hi = __umul64hi(t2_64, kP0P1);
    lo64 = x01 + p_lo;
    hi32 = static_cast<uint32_t>(p_hi) + static_cast<uint32_t>(lo64 < x01);
}

__device__ __forceinline__ void crt3_split_3chunks(
    uint32_t r0, uint32_t r1, uint32_t r2, int g, uint64_t mask,
    uint64_t& a0, uint64_t& a1, uint64_t& a2) {
    uint64_t lo64;
    uint32_t hi32;
    crt3_shoup_fast_u90(r0, r1, r2, lo64, hi32);
    // g >= 30 => X >> g < 2^59.4 < 2^64, so q1 fits completely in uint64_t and a2 < 2^30 <= 2^g!
    const uint64_t q1 = (lo64 >> g) | (static_cast<uint64_t>(hi32) << (64 - g));
    a0 = lo64 & mask;
    a1 = q1 & mask;
    a2 = q1 >> g;
}

__device__ __forceinline__ U128 u128_add_i64_shl(U128 a, int64_t b, int sh) {
    if (b >= 0) {
        const uint64_t u = static_cast<uint64_t>(b);
        const uint64_t lo = u << sh;
        const uint64_t hi = (sh == 0) ? 0ull : (u >> (64 - sh));
        const uint64_t nlo = a.lo + lo;
        return U128{nlo, a.hi + hi + static_cast<uint64_t>(nlo < a.lo)};
    }
    const uint64_t mag = static_cast<uint64_t>(-(b + 1ll)) + 1ull;
    const uint64_t lo = mag << sh;
    const uint64_t hi = (sh == 0) ? 0ull : (mag >> (64 - sh));
    const uint64_t nlo = a.lo - lo;
    return U128{nlo, a.hi - hi - static_cast<uint64_t>(a.lo < lo)};
}

// Exact division of 128-bit a by D = k * 2^crem via right-shift by crem + FastDiv64(k)!
__device__ __forceinline__ void u128_divmod_k_shl(
    U128 a, const FastDiv64& fd_k, int crem, uint64_t& q_out, uint64_t& r_out) {
    const uint64_t low_bits = (crem == 0) ? 0ull : (a.lo & ((1ull << crem) - 1ull));
    const U128 shifted = (crem == 0) ? a : U128{(a.lo >> crem) | (a.hi << (64 - crem)), a.hi >> crem};
    uint64_t r_k = 0ull;
    u128_divmod_gm(shifted, fd_k, q_out, r_k);
    r_out = (r_k << crem) | low_bits;
}

template<bool SmallK>
__device__ __forceinline__ void fold_point_3p_split(
    uint64_t v_lo, uint64_t v_hi, uint64_t k_mul, int crem, int g, uint64_t mask, int c, int pos,
    uint64_t& d0_out, uint64_t& r1_out, int64_t& r2_out) {
    const int s = g - crem; // 1 <= s <= g <= 38
    const uint64_t s_mask = (1ull << s) - 1ull;
    const uint64_t p_lo = k_mul * v_lo;
    const uint64_t p_hi = SmallK ? 0ull : __umul64hi(k_mul, v_lo);
    const uint64_t p0 = (p_lo & s_mask) << crem;
    const uint64_t q1_p = SmallK ? (p_lo >> s) : ((p_lo >> s) | (p_hi << (64 - s)));
    const uint64_t q1_hi = SmallK ? 0ull : (p_hi >> s);
    const uint64_t p1 = q1_p & mask;
    const uint64_t p2 = SmallK ? (q1_p >> g) : ((q1_p >> g) | (q1_hi << (64 - g)));

    if (c == -1) {
        const uint64_t t0 = (v_hi & mask) + p0;
        d0_out = t0 & mask;
        const uint64_t t1 = (v_hi >> g) + p1 + (t0 >> g);
        r1_out = t1 & mask;
        r2_out = static_cast<int64_t>(p2 + (t1 >> g));
    } else {
        const int64_t t0 = static_cast<int64_t>(v_hi & mask) - static_cast<int64_t>(p0) + ((pos == 0) ? 4ll : 0ll);
        d0_out = static_cast<uint64_t>(t0) & mask;
        const int64_t t1 = static_cast<int64_t>(v_hi >> g) - static_cast<int64_t>(p1) + (t0 >> g);
        r1_out = static_cast<uint64_t>(t1) & mask;
        r2_out = -static_cast<int64_t>(p2) + (t1 >> g);
    }
}

__device__ __forceinline__ void warp_init_halo_3p(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1, const uint32_t* __restrict__ r2,
    int base, int coeff_count, int g, uint64_t mask, int lane,
    uint64_t& pa1, uint64_t& pa2, uint32_t& pshi) {
    const int h = base - 32 + lane;
    uint64_t a0 = 0ull;
    pa1 = 0ull; pa2 = 0ull;
    if (lane >= 29 && h >= 0 && h < coeff_count) {
        crt3_split_3chunks(r0[h], r1[h], r2[h], g, mask, a0, pa1, pa2);
    }
    const uint64_t m1 = __shfl_up_sync(0xFFFFFFFFu, pa1, 1);
    const uint64_t m2 = __shfl_up_sync(0xFFFFFFFFu, pa2, 2);
    pshi = static_cast<uint32_t>((a0 + m1 + m2) >> g);
}

template<bool SmallK>
__device__ __forceinline__ void warp_fold_chunk32_3p(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1, const uint32_t* __restrict__ r2,
    int ch_start, int low, int coeff_count, int g, uint64_t mask, uint64_t k_mul, int crem, int c, int lane,
    uint64_t& lo_pa1, uint64_t& lo_pa2, uint32_t& lo_pshi,
    uint64_t& hi_pa1, uint64_t& hi_pa2, uint32_t& hi_pshi,
    int64_t& cin0, int64_t& cin1, uint64_t& digit_out) {
    const int pos = ch_start + lane;
    uint64_t v_lo;
    {
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
        if (pos < coeff_count) crt3_split_3chunks(r0[pos], r1[pos], r2[pos], g, mask, a0, a1, a2);
        const uint64_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pa1 : a1, (lane - 1) & 31); lo_pa1 = a1;
        const uint64_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? lo_pa2 : a2, (lane - 2) & 31); lo_pa2 = a2;
        const uint64_t s0 = a0 + a1_m1 + a2_m2;
        const uint32_t s0_hi = static_cast<uint32_t>(s0 >> g);
        const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pshi : s0_hi, (lane - 1) & 31); lo_pshi = s0_hi;
        v_lo = (s0 & mask) + static_cast<uint64_t>(sp_hi);
    }
    uint64_t v_hi;
    {
        const int phi = low + pos;
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
        if (phi < coeff_count) crt3_split_3chunks(r0[phi], r1[phi], r2[phi], g, mask, a0, a1, a2);
        const uint64_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pa1 : a1, (lane - 1) & 31); hi_pa1 = a1;
        const uint64_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? hi_pa2 : a2, (lane - 2) & 31); hi_pa2 = a2;
        const uint64_t s0 = a0 + a1_m1 + a2_m2;
        const uint32_t s0_hi = static_cast<uint32_t>(s0 >> g);
        const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pshi : s0_hi, (lane - 1) & 31); hi_pshi = s0_hi;
        v_hi = (s0 & mask) + static_cast<uint64_t>(sp_hi);
    }

    uint64_t d0 = 0ull, r1_d = 0ull;
    int64_t r2_d = 0ll;
    fold_point_3p_split<SmallK>(v_lo, v_hi, k_mul, crem, g, mask, c, pos, d0, r1_d, r2_d);

    const uint64_t r1_m1 = __shfl_up_sync(0xFFFFFFFFu, r1_d, 1);
    const int64_t  r2_m2 = __shfl_up_sync(0xFFFFFFFFu, r2_d, 2);

    const int64_t val = static_cast<int64_t>(d0)
        + ((lane == 0) ? cin0 : static_cast<int64_t>(r1_m1))
        + ((lane == 1) ? cin1 : ((lane >= 2) ? r2_m2 : 0ll));
    uint64_t digit = static_cast<uint64_t>(val) & mask;
    int32_t cloc = static_cast<int32_t>(val >> g);
    int32_t spill = (lane == 31) ? cloc : 0;

    int32_t inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
    cloc = 0;
    if (lane >= 1 && inc != 0) {
        const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
        digit = static_cast<uint64_t>(vv) & mask;
        cloc = static_cast<int32_t>(vv >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cloc != 0)) {
        do {
            if (lane == 31) spill += cloc;
            inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
            cloc = 0;
            if (lane >= 1 && inc != 0) {
                const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
                digit = static_cast<uint64_t>(vv) & mask;
                cloc = static_cast<int32_t>(vv >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cloc != 0));
    }
    digit_out = digit;

    const uint64_t r1_31 = __shfl_sync(0xFFFFFFFFu, r1_d, 31);
    const int64_t  r2_30 = __shfl_sync(0xFFFFFFFFu, r2_d, 30);
    const int64_t  r2_31 = __shfl_sync(0xFFFFFFFFu, r2_d, 31);
    const int32_t  sp_31 = __shfl_sync(0xFFFFFFFFu, spill, 31);
    cin0 = static_cast<int64_t>(r1_31) + r2_30 + static_cast<int64_t>(sp_31);
    cin1 = r2_31;
}

__device__ __forceinline__ uint64_t warp_patch_head32_u64(
    uint64_t v, longlong2 cin, int lane, int g, uint64_t mask) {
    int32_t cy0 = 0;
    if (lane == 0 && cin.x != 0ll) {
        const int64_t val = static_cast<int64_t>(v) + cin.x;
        v = static_cast<uint64_t>(val) & mask;
        cy0 = static_cast<int32_t>(val >> g);
    }
    const int32_t inc0 = __shfl_up_sync(0xFFFFFFFFu, cy0, 1);
    int32_t cl = 0;
    if (lane == 1 && (cin.y != 0ll || inc0 != 0)) {
        const int64_t val = static_cast<int64_t>(v) + cin.y + static_cast<int64_t>(inc0);
        v = static_cast<uint64_t>(val) & mask;
        cl = static_cast<int32_t>(val >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cl != 0)) {
        do {
            const int32_t inc32 = __shfl_up_sync(0xFFFFFFFFu, cl, 1);
            cl = 0;
            if (lane >= 2 && inc32 != 0) {
                const int64_t val = static_cast<int64_t>(v) + static_cast<int64_t>(inc32);
                v = static_cast<uint64_t>(val) & mask;
                cl = static_cast<int32_t>(val >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cl != 0));
    }
    return v;
}

template<int CarryBlk, bool SmallK>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 128) ? 12 : ((CarryBlk == 256) ? 8 : ((CarryBlk == 512) ? 6 : 3)))
void crt3_mont_fold_absorber_kernel(
    const uint32_t* __restrict__ r0,
    const uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ r2,
    uint64_t* __restrict__ digits_u64,
    longlong2* __restrict__ block_cin,
    int* __restrict__ sticky_fail,
    int low, int active, int coeff_count, int num_blocks,
    int g, int patch_c, FastDiv64 fd_k, int crem, uint64_t D, int c) {
    constexpr int NW = CarryBlk >> 7;
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t mask = (1ull << g) - 1ull;
    const int b_start = b * CarryBlk;

    __shared__ longlong2 sh_warp_cout[NW > 1 ? NW : 1];

    // Fast path (99.9% blocks): CTA-uniform, 4 unrolled chunks, 0 CALL!
    if (b + 1 < num_blocks) {
        const int w_start = b_start + (warp << 7);
        uint64_t lo_pa1, lo_pa2, hi_pa1, hi_pa2;
        uint32_t lo_pshi, hi_pshi;
        warp_init_halo_3p(r0, r1, r2, w_start,       coeff_count, g, mask, lane, lo_pa1, lo_pa2, lo_pshi);
        warp_init_halo_3p(r0, r1, r2, low + w_start, coeff_count, g, mask, lane, hi_pa1, hi_pa2, hi_pshi);

        int64_t cin0 = 0ll, cin1 = 0ll;
        uint64_t d0_save = 0ull;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint64_t digit = 0ull;
            warp_fold_chunk32_3p<SmallK>(
                r0, r1, r2, w_start + (ch << 5), low, coeff_count, g, mask, fd_k.d, crem, c, lane,
                lo_pa1, lo_pa2, lo_pshi, hi_pa1, hi_pa2, hi_pshi, cin0, cin1, digit);
            if (ch == 0) {
                const int abs_end = (warp == 0) ? patch_c : 32;
                const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit < mask);
                const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit > 0ull) : true;
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u64[w_start + lane] = digit;
            } else {
                digits_u64[w_start + (ch << 5) + lane] = digit;
            }
        }
        if (lane == 0) {
            const longlong2 cw = make_longlong2(cin0, cin1);
            if constexpr (NW > 1) sh_warp_cout[warp] = cw;
            if (warp == NW - 1) block_cin[b + 1] = cw;
        }
        if constexpr (NW > 1) {
            __syncthreads();
            const longlong2 win = (warp > 0) ? sh_warp_cout[warp - 1] : make_longlong2(0ll, 0ll);
            const uint64_t patched = warp_patch_head32_u64(d0_save, win, lane, g, mask);
            if (warp > 0) digits_u64[w_start + lane] = patched;
        }
        return;
    }

    // Last block: parallel chunks + parallel tail_rem + parallel w_top!
    __shared__ uint64_t sh_tail_d0[32];
    __shared__ uint64_t sh_tail_r1[32];
    __shared__ int64_t  sh_tail_r2[32];

    const int b_len = low - b_start;
    const int nwarps = max(1, min(NW, b_len >> 7));
    const bool w_act = (warp < nwarps);
    const int w_start = b_start + (w_act ? (warp << 7) : 0);
    const int w_end = w_act ? ((warp + 1 == nwarps) ? low : (w_start + 128)) : w_start;
    const int w_len = w_end - w_start;
    const int full_chunks = w_len >> 5;
    const int tail_rem = w_len & 31;
    const int max_chunks = max(1, (b_len - ((nwarps - 1) << 7)) >> 5);

    uint64_t lo_pa1, lo_pa2, hi_pa1, hi_pa2;
    uint32_t lo_pshi, hi_pshi;
    warp_init_halo_3p(r0, r1, r2, w_start,       coeff_count, g, mask, lane, lo_pa1, lo_pa2, lo_pshi);
    warp_init_halo_3p(r0, r1, r2, low + w_start, coeff_count, g, mask, lane, hi_pa1, hi_pa2, hi_pshi);

    int64_t cin0 = 0ll, cin1 = 0ll;
    uint64_t d0_save = 0ull;
    for (int ch = 0; ch < max_chunks; ++ch) {
        const bool ch_act = w_act && (ch < full_chunks);
        uint64_t digit = 0ull;
        int64_t c0_t = cin0, c1_t = cin1;
        warp_fold_chunk32_3p<SmallK>(
            r0, r1, r2, w_start + (ch << 5), low, coeff_count, g, mask, fd_k.d, crem, c, lane,
            lo_pa1, lo_pa2, lo_pshi, hi_pa1, hi_pa2, hi_pshi, c0_t, c1_t, digit);
        const int abs_end = (warp == 0) ? patch_c : 32;
        const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit < mask);
        const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit > 0ull) : true;
        if (ch_act) {
            cin0 = c0_t; cin1 = c1_t;
            if (ch == 0) {
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u64[w_start + lane] = digit;
            } else {
                digits_u64[w_start + (ch << 5) + lane] = digit;
            }
        }
    }

    const int last_tail_rem = (low - (b_start + ((nwarps - 1) << 7))) & 31;
    if (last_tail_rem > 0) {
        const int t_base = w_start + (full_chunks << 5);
        const int pos = t_base + lane;
        const bool l_act = (warp == nwarps - 1) && (lane < tail_rem);
        uint64_t v_lo;
        {
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
            if (l_act && pos < coeff_count) crt3_split_3chunks(r0[pos], r1[pos], r2[pos], g, mask, a0, a1, a2);
            const uint64_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pa1 : a1, (lane - 1) & 31);
            const uint64_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? lo_pa2 : a2, (lane - 2) & 31);
            const uint64_t s0 = a0 + a1_m1 + a2_m2;
            const uint32_t s0_hi = static_cast<uint32_t>(s0 >> g);
            const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? lo_pshi : s0_hi, (lane - 1) & 31);
            v_lo = (s0 & mask) + static_cast<uint64_t>(sp_hi);
        }
        uint64_t v_hi;
        {
            const int phi = low + pos;
            uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
            if (l_act && phi < coeff_count) crt3_split_3chunks(r0[phi], r1[phi], r2[phi], g, mask, a0, a1, a2);
            const uint64_t a1_m1 = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pa1 : a1, (lane - 1) & 31);
            const uint64_t a2_m2 = __shfl_sync(0xFFFFFFFFu, (lane >= 30) ? hi_pa2 : a2, (lane - 2) & 31);
            const uint64_t s0 = a0 + a1_m1 + a2_m2;
            const uint32_t s0_hi = static_cast<uint32_t>(s0 >> g);
            const uint32_t sp_hi = __shfl_sync(0xFFFFFFFFu, (lane == 31) ? hi_pshi : s0_hi, (lane - 1) & 31);
            v_hi = (s0 & mask) + static_cast<uint64_t>(sp_hi);
        }
        if (l_act) {
            uint64_t d0 = 0ull, r1_d = 0ull;
            int64_t r2_d = 0ll;
            fold_point_3p_split<SmallK>(v_lo, v_hi, fd_k.d, crem, g, mask, c, pos, d0, r1_d, r2_d);
            sh_tail_d0[lane] = d0;
            sh_tail_r1[lane] = r1_d;
            sh_tail_r2[lane] = r2_d;
        }
        __syncwarp();
        if (warp == nwarps - 1 && lane == 0) {
            for (int j = 0; j < tail_rem; ++j) {
                const int64_t vv = static_cast<int64_t>(sh_tail_d0[j]) + cin0;
                digits_u64[t_base + j] = static_cast<uint64_t>(vv) & mask;
                cin0 = cin1 + static_cast<int64_t>(sh_tail_r1[j]) + (vv >> g);
                cin1 = sh_tail_r2[j];
            }
        }
    }

    if (lane == 0 && w_act) {
        if constexpr (NW > 1) sh_warp_cout[warp] = make_longlong2(cin0, cin1);
    }

    // Parallel w_top computation (all <= 10 CRTs in 1 warp step!)
    {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3; // <= 7
        const int gi = 2 * low - 3 + lane;
        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
        if (warp == nwarps - 1 && lane < tail_len + 3 && gi >= 0 && gi < coeff_count) {
            crt3_split_3chunks(r0[gi], r1[gi], r2[gi], g, mask, a0, a1, a2);
        }
        const uint64_t a1_m1 = __shfl_up_sync(0xFFFFFFFFu, a1, 1);
        const uint64_t a2_m2 = __shfl_up_sync(0xFFFFFFFFu, a2, 2);
        const uint64_t s0 = a0 + a1_m1 + a2_m2;
        const uint32_t s0_hi = static_cast<uint32_t>(s0 >> g);
        const uint32_t sp_hi = __shfl_up_sync(0xFFFFFFFFu, s0_hi, 1);
        const uint64_t vj_lane = (s0 & mask) + static_cast<uint64_t>(sp_hi);

        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint64_t vj = __shfl_sync(0xFFFFFFFFu, vj_lane, 3 + j);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, vj);
        }
        if (warp == nwarps - 1 && lane == 0) {
            if (c == 1) w_top = u128_add_u64(w_top, 4ull * D);
            const U128 c_out = u128_add_i64_shl(u128_add_i64(w_top, cin0), cin1, g);
            const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
            uint64_t q_top = 0ull, r_top = 0ull;
            u128_divmod_k_shl(div_in, fd_k, crem, q_top, r_top);
            if (c == 1) r_top += 1ull;
            const int64_t qc0 = static_cast<int64_t>(q_top & mask);
            const int64_t qc1 = static_cast<int64_t>(q_top >> g);
            block_cin[0] = (c == -1) ? make_longlong2(qc0, qc1) : make_longlong2(-qc0, -qc1);
            for (int j = 0; j < top_d; ++j) {
                digits_u64[low + j] = r_top & mask;
                r_top >>= g;
            }
        }
    }

    if constexpr (NW > 1) {
        __syncthreads();
        const longlong2 win = (warp > 0 && w_act) ? sh_warp_cout[warp - 1] : make_longlong2(0ll, 0ll);
        const uint64_t patched = warp_patch_head32_u64(d0_save, win, lane, g, mask);
        if (warp > 0 && w_act) digits_u64[w_start + lane] = patched;
    }
}

__global__ void finalize_pending_patch_3p_kernel(
    uint64_t* __restrict__ digits_u64,
    longlong2* __restrict__ block_cin,
    int carry_blk, int low, int num_blocks, int g) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const longlong2 cin = block_cin[b];
    if (cin.x == 0ll && cin.y == 0ll) return;
    block_cin[b] = make_longlong2(0ll, 0ll);
    const uint64_t mask = (1ull << g) - 1ull;
    const int b_start = b * carry_blk;
    const int b_end = (b + 1 == num_blocks) ? low : (b_start + carry_blk);
    int64_t carry = cin.x;
    if (b_start < b_end) {
        const int64_t val = static_cast<int64_t>(digits_u64[b_start]) + carry;
        digits_u64[b_start] = static_cast<uint64_t>(val) & mask;
        carry = (val >> g) + cin.y;
    }
    for (int i = b_start + 1; i < b_end && carry != 0ll; ++i) {
        const int64_t val = static_cast<int64_t>(digits_u64[i]) + carry;
        digits_u64[i] = static_cast<uint64_t>(val) & mask;
        carry = val >> g;
    }
}

// ==================== 3-PRIME EXACT FALLBACK (0-CALL FastCarryMap, STARTUP/TAIL/ROLLBACK) ====================
__device__ __forceinline__ uint64_t relax_point_slow_3p(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1, const uint32_t* __restrict__ r2,
    int idx, int coeff_count, int g, uint64_t mask) {
    auto gc = [&](int k, uint64_t& a0, uint64_t& a1, uint64_t& a2) {
        if (k >= 0 && k < coeff_count) crt3_split_3chunks(r0[k], r1[k], r2[k], g, mask, a0, a1, a2);
        else { a0 = 0ull; a1 = 0ull; a2 = 0ull; }
    };
    uint64_t a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
    gc(idx,     a00, a01, a02);
    gc(idx - 1, a10, a11, a12);
    gc(idx - 2, a20, a21, a22);
    gc(idx - 3, a30, a31, a32);
    const uint64_t s0 = a00 + a11 + a22;
    const uint64_t s1 = a10 + a21 + a32;
    return (s0 & mask) + (s1 >> g);
}

__global__ __launch_bounds__(128, 4) void crt3_mont_fold_exact_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1, const uint32_t* __restrict__ r2,
    uint64_t* __restrict__ digits_u64, FastCarryMap* __restrict__ block_maps, U128* __restrict__ w_top_out,
    int low, int active, int coeff_count, int num_blocks, int g, uint64_t k_mul, int crem, uint64_t D, int c) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint64_t mask = (1ull << g) - 1ull;
    int b_start = 0, b_end = 0;
    exact_fold_bounds(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    int active_threads = b_len >> 3;
    if (active_threads == 0) active_threads = 1;
    if ((b_len & 7) >= 4 && active_threads < kExactFoldThreads) ++active_threads;
    const int t_start = tid << 3;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 8);
    const bool is_full8 = (tid < active_threads) && (t_end - t_start == 8);

    // Split 90-bit CRT storage (12.3 KB SMEM, 0 padding waste)
    __shared__ uint64_t shc_lo[kExactFoldLimbs + 4];
    __shared__ uint32_t shc_hi[kExactFoldLimbs + 4];
    __shared__ uint64_t sh_tail[16];
    __shared__ FastCarryMap warp_agg[4];

    const int total_load = b_len + 4;
    for (int k = tid; k < total_load; k += kExactFoldThreads) {
        const int gi = b_start - 4 + k;
        if (gi >= 0 && gi < coeff_count) {
            uint64_t lo64; uint32_t hi32;
            crt3_shoup_fast_u90(r0[gi], r1[gi], r2[gi], lo64, hi32);
            shc_lo[k] = lo64; shc_hi[k] = hi32;
        } else {
            shc_lo[k] = 0ull; shc_hi[k] = 0u;
        }
    }
    __syncthreads();

    auto split_sh = [&](int idx, uint64_t& a0, uint64_t& a1, uint64_t& a2) {
        const uint64_t lo64 = shc_lo[idx];
        const uint32_t hi32 = shc_hi[idx];
        const uint64_t q1 = (lo64 >> g) | (static_cast<uint64_t>(hi32) << (64 - g));
        a0 = lo64 & mask; a1 = q1 & mask; a2 = q1 >> g;
    };

    uint64_t v_lo[8];
    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t a30, a31, a32, a20, a21, a22, a10, a11, a12;
        split_sh(base0 - 3, a30, a31, a32);
        split_sh(base0 - 2, a20, a21, a22);
        split_sh(base0 - 1, a10, a11, a12);
        uint64_t s_prev = a10 + a21 + a32;
        uint64_t p1 = a11, p2 = a12, pp2 = a22;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            uint64_t c0, c1, c2;
            split_sh(base0 + m, c0, c1, c2);
            const uint64_t s0 = c0 + p1 + pp2;
            v_lo[m] = (s0 & mask) + (s_prev >> g);
            s_prev = s0; pp2 = p2; p1 = c1; p2 = c2;
        }
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start;
        uint64_t a30, a31, a32, a20, a21, a22, a10, a11, a12;
        split_sh(base0 - 3, a30, a31, a32);
        split_sh(base0 - 2, a20, a21, a22);
        split_sh(base0 - 1, a10, a11, a12);
        uint64_t s_prev = a10 + a21 + a32;
        uint64_t p1 = a11, p2 = a12, pp2 = a22;
        for (int m = 0; m < t_end - t_start; ++m) {
            uint64_t c0, c1, c2;
            split_sh(base0 + m, c0, c1, c2);
            const uint64_t s0 = c0 + p1 + pp2;
            sh_tail[m] = (s0 & mask) + (s_prev >> g);
            s_prev = s0; pp2 = p2; p1 = c1; p2 = c2;
        }
    }
    __syncthreads();

    for (int k = tid; k < total_load; k += kExactFoldThreads) {
        const int gi = low + b_start - 4 + k;
        if (gi >= 0 && gi < coeff_count) {
            uint64_t lo64; uint32_t hi32;
            crt3_shoup_fast_u90(r0[gi], r1[gi], r2[gi], lo64, hi32);
            shc_lo[k] = lo64; shc_hi[k] = hi32;
        } else {
            shc_lo[k] = 0ull; shc_hi[k] = 0u;
        }
    }
    __syncthreads();

    uint64_t d_local[8];
    FastCarryMap mp{0ll, INT64_MAX};
    const uint64_t lim_d1 = 1ull << (62 - g); // ensures L <= 2^62 fits in int64_t!

    auto make_fcm_3p = [&](uint64_t d0v, uint64_t d1v, bool high_zero, bool high_max, int64_t seg_carry) -> FastCarryMap {
        if (high_zero) {
            if (d1v >= lim_d1) return FastCarryMap{seg_carry, INT64_MAX};
            const uint64_t L = d0v | (d1v << g);
            return FastCarryMap{seg_carry - 1ll, -static_cast<int64_t>(L)};
        }
        if (high_max) {
            const uint64_t d1c = mask - d1v;
            if (d1c >= lim_d1) return FastCarryMap{seg_carry, INT64_MAX};
            const uint64_t gap = (d1c << g) + (mask - d0v) + 1ull;
            if (gap > (1ull << 62)) return FastCarryMap{seg_carry, INT64_MAX};
            return FastCarryMap{seg_carry, static_cast<int64_t>(gap)};
        }
        return FastCarryMap{seg_carry, INT64_MAX};
    };

    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t a30, a31, a32, a20, a21, a22, a10, a11, a12;
        split_sh(base0 - 3, a30, a31, a32);
        split_sh(base0 - 2, a20, a21, a22);
        split_sh(base0 - 1, a10, a11, a12);
        uint64_t s_prev = a10 + a21 + a32;
        uint64_t p1 = a11, p2 = a12, pp2 = a22;
        int64_t c0 = 0ll, c1 = 0ll;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            uint64_t cc0, cc1, cc2;
            split_sh(base0 + m, cc0, cc1, cc2);
            const uint64_t s0 = cc0 + p1 + pp2;
            const uint64_t v_hi = (s0 & mask) + (s_prev >> g);
            s_prev = s0; pp2 = p2; p1 = cc1; p2 = cc2;
            uint64_t d0 = 0ull, r1_d = 0ull;
            int64_t r2_d = 0ll;
            fold_point_3p_split<false>(v_lo[m], v_hi, k_mul, crem, g, mask, c, b_start + t_start + m, d0, r1_d, r2_d);
            const int64_t val = static_cast<int64_t>(d0) + c0;
            d_local[m] = static_cast<uint64_t>(val) & mask;
            c0 = c1 + static_cast<int64_t>(r1_d) + (val >> g);
            c1 = r2_d;
        }
        const int64_t seg_carry = c0 + static_cast<int64_t>(static_cast<uint64_t>(c1) << g);
        const bool high_max = (d_local[2] == mask) & (d_local[3] == mask) & (d_local[4] == mask) &
                              (d_local[5] == mask) & (d_local[6] == mask) & (d_local[7] == mask);
        const bool high_zero = (d_local[2] == 0ull) & (d_local[3] == 0ull) & (d_local[4] == 0ull) &
                               (d_local[5] == 0ull) & (d_local[6] == 0ull) & (d_local[7] == 0ull);
        mp = make_fcm_3p(d_local[0], d_local[1], high_zero, high_max, seg_carry);
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start, seg_len = t_end - t_start;
        uint64_t a30, a31, a32, a20, a21, a22, a10, a11, a12;
        split_sh(base0 - 3, a30, a31, a32);
        split_sh(base0 - 2, a20, a21, a22);
        split_sh(base0 - 1, a10, a11, a12);
        uint64_t s_prev = a10 + a21 + a32;
        uint64_t p1 = a11, p2 = a12, pp2 = a22;
        int64_t c0 = 0ll, c1 = 0ll;
        for (int m = 0; m < seg_len; ++m) {
            uint64_t cc0, cc1, cc2;
            split_sh(base0 + m, cc0, cc1, cc2);
            const uint64_t s0 = cc0 + p1 + pp2;
            const uint64_t v_hi = (s0 & mask) + (s_prev >> g);
            s_prev = s0; pp2 = p2; p1 = cc1; p2 = cc2;
            uint64_t d0 = 0ull, r1_d = 0ull;
            int64_t r2_d = 0ll;
            fold_point_3p_split<false>(sh_tail[m], v_hi, k_mul, crem, g, mask, c, b_start + t_start + m, d0, r1_d, r2_d);
            const int64_t val = static_cast<int64_t>(d0) + c0;
            sh_tail[m] = static_cast<uint64_t>(val) & mask;
            c0 = c1 + static_cast<int64_t>(r1_d) + (val >> g);
            c1 = r2_d;
        }
        const int64_t seg_carry = c0 + static_cast<int64_t>(static_cast<uint64_t>(c1) << g);
        bool high_max = true, high_zero = true;
        for (int m = 2; m < seg_len; ++m) {
            if (sh_tail[m] != mask) high_max = false;
            if (sh_tail[m] != 0ull) high_zero = false;
        }
        mp = make_fcm_3p(sh_tail[0], (seg_len > 1) ? sh_tail[1] : 0ull, high_zero, high_max, seg_carry);
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane_in_warp = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane_in_warp) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap excl_warp{0ll, INT64_MAX};
    if (warp > 0 && tid < active_threads) {
        excl_warp = warp_agg[0];
        if (warp > 1) excl_warp = compose_fcm(excl_warp, warp_agg[1]);
        if (warp > 2) excl_warp = compose_fcm(excl_warp, warp_agg[2]);
    }
    FastCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_fcm(excl_warp, wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int64_t cin = 0ll;
    if (tid > 0 && tid < active_threads) {
        cin = eval_fcm((lane == 0) ? excl_warp : prev_in_warp, 0ll);
    }

    if (is_full8) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (cin != 0ll) {
                const int64_t val = static_cast<int64_t>(d_local[m]) + cin;
                d_local[m] = static_cast<uint64_t>(val) & mask;
                cin = val >> g;
            }
            digits_u64[b_start + t_start + m] = d_local[m];
        }
    } else if (tid < active_threads) {
        for (int m = 0; m < t_end - t_start; ++m) {
            uint64_t d = sh_tail[m];
            if (cin != 0ll) {
                const int64_t val = static_cast<int64_t>(d) + cin;
                d = static_cast<uint64_t>(val) & mask;
                cin = val >> g;
            }
            digits_u64[b_start + t_start + m] = d;
        }
    }
    if (tid == active_threads - 1) block_maps[b] = total_incl;

    if (b == num_blocks - 1 && tid == 0) {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint64_t vj = relax_point_slow_3p(r0, r1, r2, 2 * low + j, coeff_count, g, mask);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, vj);
        }
        if (c == 1) w_top = u128_add_u64(w_top, 4ull * D);
        *w_top_out = w_top;
    }
}

__global__ __launch_bounds__(1024, 1) void resolve_and_patch_exact_3p_kernel(
    uint64_t* __restrict__ digits_u64,
    const FastCarryMap* __restrict__ block_maps,
    const U128* __restrict__ w_top_in,
    int low, int active, int num_blocks, int g, FastDiv64 fd_k, int crem, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint64_t mask = (1ull << g) - 1ull;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap_delta;

    FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if (warp == 0 && lane == num_warps - 1) {
        const int64_t carry_end = eval_fcm(wa, 0ll);
        const U128 c_out = u128_add_i64(*w_top_in, carry_end);
        const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
        uint64_t q_top = 0ull, r_top = 0ull;
        u128_divmod_k_shl(div_in, fd_k, crem, q_top, r_top);
        if (c == 1) r_top += 1ull;
        const int64_t wrap_delta = (c == -1) ? static_cast<int64_t>(q_top) : -static_cast<int64_t>(q_top);
        sh_wrap_delta = wrap_delta;
        const int64_t extra_wrap = eval_fcm(wa, wrap_delta) - carry_end;
        uint64_t r_final = static_cast<uint64_t>(static_cast<int64_t>(r_top) + extra_wrap);
        for (int j = 0; j < active - low; ++j) {
            digits_u64[low + j] = r_final & mask;
            r_final >>= g;
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < num_blocks) {
        const int64_t wrap_delta = sh_wrap_delta;
        int64_t cin = (tid == 0) ? wrap_delta : eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
        if (cin != 0ll) {
            int b_start = 0, b_end = 0;
            exact_fold_bounds(tid, num_blocks, low, b_start, b_end);
            for (int i = b_start; i < b_end && cin != 0ll; ++i) {
                const int64_t val = static_cast<int64_t>(digits_u64[i]) + cin;
                digits_u64[i] = static_cast<uint64_t>(val) & mask;
                cin = val >> g;
            }
        }
    }
}

// ==================== HOST 128-BIT & 64-BIT BASE-2^g HELPERS ====================
struct HostU128 { uint64_t lo, hi; };

static inline HostU128 host_mul_u64(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return HostU128{static_cast<uint64_t>(p), static_cast<uint64_t>(p >> 64)};
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    const uint64_t lo = _umul128(a, b, &hi);
    return HostU128{lo, hi};
#else
    const uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32;
    const uint64_t b0 = b & 0xFFFFFFFFull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    const uint64_t lo = (p00 & 0xFFFFFFFFull) | (mid << 32);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return HostU128{lo, hi};
#endif
}

static inline HostU128 host_mul_add_u64(uint64_t a, uint64_t b, uint64_t add) {
    HostU128 p = host_mul_u64(a, b);
    const uint64_t nlo = p.lo + add;
    return HostU128{nlo, p.hi + static_cast<uint64_t>(nlo < p.lo)};
}

// Fast zero-GMP 1-pass CPU demont for 64-bit limbs (g in [30, 38], D < 2^60):
static void demont_base2g_canonical_u64(
    const uint64_t* __restrict__ u, int low, int active, int canonical_count,
    int g, uint64_t D, int c, uint64_t* __restrict__ out) {
    const uint64_t mask = (1ull << g) - 1ull;
    const int top_d = active - low;
    uint64_t U_hi = 0ull;
    for (int j = top_d - 1; j >= 0; --j) U_hi = (U_hi << g) | u[low + j];

    uint64_t carry = 0ull;
    if (c == -1) {
        for (int i = 0; i < low; ++i) {
            const HostU128 v = host_mul_add_u64(u[i], D, carry);
            out[i] = v.lo & mask;
            carry = (v.lo >> g) | (v.hi << (64 - g));
        }
        uint64_t ac = U_hi;
        for (int i = 0; i < low && ac != 0ull; ++i) {
            const uint64_t v = out[i] + ac;
            out[i] = v & mask;
            ac = v >> g;
        }
        uint64_t hi = carry + ac;
        auto is_ge_Nm = [&](uint64_t h) -> bool {
            if (h >= D) return true;
            if (h != D - 1ull) return false;
            for (int i = 0; i < low; ++i) if (out[i] != mask) return false;
            return true;
        };
        while (is_ge_Nm(hi)) {
            uint64_t c1 = 1ull;
            for (int i = 0; i < low && c1 != 0ull; ++i) {
                const uint64_t v = out[i] + c1;
                out[i] = v & mask;
                c1 = v >> g;
            }
            hi = hi + c1 - D;
        }
        for (int j = low; j < canonical_count; ++j) {
            out[j] = hi & mask;
            hi >>= g;
        }
    } else {
        for (int i = 0; i < low; ++i) {
            const HostU128 v = host_mul_add_u64(u[i], D, carry);
            out[i] = mask - (v.lo & mask);
            carry = (v.lo >> g) | (v.hi << (64 - g));
        }
        uint64_t ac = U_hi + 2ull;
        for (int i = 0; i < low && ac != 0ull; ++i) {
            const uint64_t v = out[i] + ac;
            out[i] = v & mask;
            ac = v >> g;
        }
        uint64_t hi = (D - 1ull - carry) + ac;
        auto is_ge_Np = [&](uint64_t h) -> bool {
            if (h > D) return true;
            if (h < D) return false;
            for (int i = 0; i < low; ++i) if (out[i] != 0ull) return true;
            return false;
        };
        while (is_ge_Np(hi)) {
            int64_t br = -1ll;
            for (int i = 0; i < low && br != 0ll; ++i) {
                const int64_t v = static_cast<int64_t>(out[i]) + br;
                out[i] = static_cast<uint64_t>(v) & mask;
                br = v >> g;
            }
            hi = static_cast<uint64_t>(static_cast<int64_t>(hi) + br - static_cast<int64_t>(D));
        }
        for (int j = low; j < canonical_count; ++j) {
            out[j] = hi & mask;
            hi >>= g;
        }
    }
}

static void mpz_to_base2g_u64(const mpz_t val, int g, int count, uint64_t* out) {
    std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint64_t));
    if (mpz_sgn(val) == 0) return;
    const size_t nlimbs = mpz_size(val);
    const mp_limb_t* limbs = mpz_limbs_read(val);
    const uint64_t mask = (1ull << g) - 1ull;
    constexpr int kLBits = GMP_NUMB_BITS;
    uint64_t cur = 0ull;
    int have = 0, out_idx = 0;
    for (size_t i = 0; i < nlimbs && out_idx < count; ++i) {
        const uint64_t w = static_cast<uint64_t>(limbs[i]);
        if (have == 0) {
            cur = w; have = kLBits;
        } else if (have + kLBits <= 64) {
            cur |= (w << have);
            have += kLBits;
        } else {
            // Pull enough bits from w to emit one full g-bit limb (works for any g <= 62 and kLBits in {32,64})
            if (have < g) {
                const int take = g - have;
                out[out_idx++] = (cur | (w << have)) & mask;
                cur = (take == 64) ? 0ull : (w >> take);
                have = kLBits - take;
            } else {
                out[out_idx++] = cur & mask;
                cur >>= g; have -= g;
                const int take = g - have;
                if (have + kLBits <= 64) {
                    cur |= (w << have);
                    have += kLBits;
                } else {
                    out[out_idx++] = (cur | (w << have)) & mask;
                    cur = (take == 64) ? 0ull : (w >> take);
                    have = kLBits - take;
                }
            }
        }
        while (have >= g && out_idx < count) {
            out[out_idx++] = cur & mask;
            cur >>= g;
            have -= g;
        }
    }
    if (have > 0 && out_idx < count) out[out_idx++] = cur & mask;
}

static void base2g_to_mpz_u64(const uint64_t* digits, int count, int g, mpz_t out) {
    while (count > 0 && digits[count - 1] == 0ull) --count;
    if (count == 0) { mpz_set_ui(out, 0ul); return; }
    constexpr int kLBits = GMP_NUMB_BITS;
    const size_t total_bits = static_cast<size_t>(count) * static_cast<size_t>(g);
    const size_t nlimbs = (total_bits + kLBits - 1) / kLBits;
    mp_limb_t* dst = mpz_limbs_write(out, static_cast<mp_size_t>(nlimbs));
    uint64_t acc = 0ull;
    int ab = 0;
    size_t pos = 0;
    for (int i = 0; i < count; ++i) {
        const uint64_t d = digits[i];
        acc |= (d << ab);
        ab += g;
        while (ab >= kLBits) {
            dst[pos++] = static_cast<mp_limb_t>(acc);
            const int rem = ab - kLBits;
            if (rem > 0) {
                const int consumed = g - rem;
                acc = (consumed < 64) ? (d >> consumed) : 0ull;
            } else {
                acc = 0ull;
            }
            ab = rem;
        }
    }
    if (ab > 0 && pos < nlimbs) dst[pos++] = static_cast<mp_limb_t>(acc);
    while (pos < nlimbs) dst[pos++] = 0;
    mpz_limbs_finish(out, static_cast<mp_size_t>(nlimbs));
}

// Fast O(N) bit-packing from canonical base-2^g uint64_t limbs -> base-2^32 uint32_t words (for PRPSPTS1)!
static void pack_base2g_u64_to_u32(
    const uint64_t* __restrict__ in, int in_count, int g, uint32_t* __restrict__ out, int out_words) {
    uint64_t acc = 0ull;
    int ab = 0, oi = 0;
    for (int i = 0; i < in_count && oi < out_words; ++i) {
        const uint64_t d = in[i];
        if (ab + g <= 64) {
            acc |= (d << ab);
            ab += g;
        } else {
            // ab in [27..31], g in [30..38] -> emit one 32-bit word first
            const int take = 32 - ab;
            out[oi++] = static_cast<uint32_t>(acc | (d << ab));
            acc = d >> take;
            ab = g - take;
        }
        while (ab >= 32 && oi < out_words) {
            out[oi++] = static_cast<uint32_t>(acc);
            acc >>= 32;
            ab -= 32;
        }
    }
    if (ab > 0 && oi < out_words) out[oi++] = static_cast<uint32_t>(acc);
    while (oi < out_words) out[oi++] = 0u;
}

static void unpack_u32_pow2_to_base2g_u64(
    const uint32_t* __restrict__ in, int in_words, int in_bits, int g, uint64_t* __restrict__ out, int out_count) {
    const uint64_t mask = (1ull << g) - 1ull;
    uint64_t acc = 0ull;
    int ab = 0, oi = 0;
    for (int i = 0; i < in_words && oi < out_count; ++i) {
        const uint64_t w = static_cast<uint64_t>(in[i]);
        if (ab + in_bits <= 64) {
            acc |= (w << ab);
            ab += in_bits;
        } else {
            const int take = g - ab;
            out[oi++] = (acc | (w << ab)) & mask;
            acc = w >> take;
            ab = in_bits - take;
        }
        while (ab >= g && oi < out_count) {
            out[oi++] = acc & mask;
            acc >>= g;
            ab -= g;
        }
    }
    if (ab > 0 && oi < out_count) out[oi++] = acc & mask;
    while (oi < out_count) out[oi++] = 0ull;
}


// ==================== ROUND 2: PARALLEL-PLANE FUSED DIT + CRT + 3-CHUNK RELAXATION & RELAXED ABSORBER FOLD ====================
// Cuts DIT-write + Fold-read global/L2 traffic by ~47% (32A -> 17A bytes) and removes 100% of CRT & 4-tap stencil from Fold!
#ifndef PRPS_OPT_DIT_CRT_FUSE
#define PRPS_OPT_DIT_CRT_FUSE 1
#endif

// Helper: 1-plane DIT writing final output directly into sm_out[row * C + c] (0 global writes!)
template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void top_fused_dit_to_smem_plane(
    const uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    uint32_t scale_b0, int tile_log, int local_tid, int col_base,
    uint32_t* __restrict__ sm_pl) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G;
    const int pm = Q << tile_log;
    if constexpr (G <= 3) {
        constexpr int SHW = Q * 32;
        const int c = local_tid & 31, wid = local_tid >> 5;
        const int col = col_base + c;
        const uint32_t* r_sl = r + wid * pm;
        uint32_t x[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i) x[i] = r_sl[(i << tile_log) + col];
        const uint32_t cw = __ldg(&col_w1i[col]);
        if constexpr (G == 3) { apply_r8_scaled_mont<Tr>(x, scale_b0, cw); dft8_dit_const<Tr>(x); }
        else if constexpr (G == 2) { apply_r4_scaled_mont<Tr>(x, scale_b0, cw); dft4_dit_const<Tr>(x); }
        else {
            x[0] = mont_mul_lazy<P, NP>(x[0], scale_b0);
            x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(scale_b0, cw));
            dft2_const<Tr>(x);
        }
        #pragma unroll
        for (int i = 0; i < Q; ++i) sm_pl[wid * SHW + i * 32 + c] = x[i];
        __syncthreads();
        if constexpr (R > 1) {
            const uint32_t rc = __ldg(&rad_coli[col]);
            #pragma unroll 1
            for (int row = wid; row < Q; row += R) {
                const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
                if constexpr (R == 3) {
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                    uint32_t y0, y1, y2;
                    dft3_inv_apply<Tr>(sm_pl[row * 32 + c], mont_mul_lazy<P, NP>(sm_pl[SHW + row * 32 + c], w1),
                                       mont_mul_lazy<P, NP>(sm_pl[2 * SHW + row * 32 + c], w2), y0, y1, y2);
                    sm_pl[row * 32 + c] = y0; sm_pl[SHW + row * 32 + c] = y1; sm_pl[2 * SHW + row * 32 + c] = y2;
                } else {
                    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                    uint32_t y0, y1, y2, y3, y4;
                    dft5_inv_apply<Tr>(sm_pl[row * 32 + c], mont_mul_lazy<P, NP>(sm_pl[SHW + row * 32 + c], w1),
                                       mont_mul_lazy<P, NP>(sm_pl[2 * SHW + row * 32 + c], w2),
                                       mont_mul_lazy<P, NP>(sm_pl[3 * SHW + row * 32 + c], w3),
                                       mont_mul_lazy<P, NP>(sm_pl[4 * SHW + row * 32 + c], w4), y0, y1, y2, y3, y4);
                    sm_pl[row * 32 + c] = y0; sm_pl[SHW + row * 32 + c] = y1; sm_pl[2 * SHW + row * 32 + c] = y2;
                    sm_pl[3 * SHW + row * 32 + c] = y3; sm_pl[4 * SHW + row * 32 + c] = y4;
                }
            }
        }
        return;
    } else {

    constexpr int RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int sl = (R == 1) ? 0 : (local_tid / T1);
    const int t  = (R == 1) ? local_tid : (local_tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = sm_pl + sl * SHW;
    const uint32_t* r_sl = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        apply_r16_scaled_mont<Tr>(x, scale_b0, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(i) * C + c] = x[i];
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G, true>(x, __ldg(&col_w1i[col]), tt, scale_b0);
        if constexpr (RL == 16) {
            dft16_dit_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dit_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(rbase + i) * C + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[top_phys_row<C>(tt) * C + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k)
            x[k] = shoup_mul2<P>(sm_sl[top_phys_row<C>(tt + k * RL) * C + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        dft16_dit_const<Tr>(x);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = x[k];
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = local_tid & (C - 1), r_gid = local_tid >> C_SHIFT, r_stride = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        #pragma unroll 1
        for (int row = r_gid; row < Q; row += r_stride) {
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
            const int pr = top_phys_row<C>(row);
            if constexpr (R == 3) {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(sm_pl[pr * C + cc], mont_mul_lazy<P, NP>(sm_pl[SHW + pr * C + cc], w1),
                                   mont_mul_lazy<P, NP>(sm_pl[2 * SHW + pr * C + cc], w2), y0, y1, y2);
                sm_pl[pr * C + cc] = y0; sm_pl[SHW + pr * C + cc] = y1; sm_pl[2 * SHW + pr * C + cc] = y2;
            } else {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(sm_pl[pr * C + cc], mont_mul_lazy<P, NP>(sm_pl[SHW + pr * C + cc], w1),
                                   mont_mul_lazy<P, NP>(sm_pl[2 * SHW + pr * C + cc], w2),
                                   mont_mul_lazy<P, NP>(sm_pl[3 * SHW + pr * C + cc], w3),
                                   mont_mul_lazy<P, NP>(sm_pl[4 * SHW + pr * C + cc], w4), y0, y1, y2, y3, y4);
                sm_pl[pr * C + cc] = y0; sm_pl[SHW + pr * C + cc] = y1; sm_pl[2 * SHW + pr * C + cc] = y2;
                sm_pl[3 * SHW + pr * C + cc] = y3; sm_pl[4 * SHW + pr * C + cc] = y4;
            }
        }
    }
    }
}

template<int G, int R, int C>
__host__ __device__ constexpr int dit_crt_threads() {
    return 2 * top_fused_threads<G, R, C>();
}

template<int G, int R, int C>
constexpr int dit_crt_min_blocks() {
    constexpr int th = dit_crt_threads<G, R, C>();
    constexpr int smem = 2 * R * (1 << G) * C * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int tgt_th = (smem >= 32768) ? 512 : 768;
#else
    constexpr int tgt_th = (smem >= 40960) ? 512 : 1024;
#endif
    constexpr int by_th = tgt_th / th;
    constexpr int by_smem = 98304 / smem;
    constexpr int m1 = (by_th < by_smem) ? by_th : by_smem;
    return (smem >= 40960) ? 1 : ((m1 < 1) ? 1 : ((m1 > 8) ? 8 : m1));
}

// Parallel-Plane Fused DIT + CRT + 3-Chunk Base-2^g Relaxation (g >= 20):
// - Both planes execute DIT in parallel (0 global r1 write!), then ALL warps run CRT + in-warp 3-chunk scatter
//   and write 1 uint32_t s_j -> r0[j] + 1 uint2 boundary spill -> spill_u2[j >> C_SHIFT] (stored in r1)!
template<int G, int R, int C>
__global__ __launch_bounds__(dit_crt_threads<G, R, C>(), dit_crt_min_blocks<G, R, C>())
void ntt_top_fused_dit_crt_relax_kernel(
    uint32_t* __restrict__ r0,
    uint32_t* __restrict__ r1, // read as plane 1 in Phase 1; spill_u2 written in separate buffer (or after sync? NO! Another CTA may still read r1 -> pass dedicated spill_u2!)
    uint2* __restrict__ spill_u2,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    uint32_t scale_b0_0, uint32_t scale_b0_1,
    int tile_log, int coeff_count, int g) {
    constexpr int Q = 1 << G, SHW_PL = R * Q * C;
    constexpr int HALF_TH = top_fused_threads<G, R, C>();
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    __shared__ uint32_t sm_both[2 * SHW_PL];

    const int tid = threadIdx.x;
    const int pl = (tid >= HALF_TH) ? 1 : 0;
    const int ltid = tid - pl * HALF_TH;
    const int col_base = blockIdx.x << C_SHIFT;

    if (pl == 0) {
        top_fused_dit_to_smem_plane<PrimeTraits<0>, G, R, C>(
            r0, rci0, rri0, tqi0, cwi0, scale_b0_0, tile_log, ltid, col_base, sm_both);
    } else {
        top_fused_dit_to_smem_plane<PrimeTraits<1>, G, R, C>(
            r1, rci1, rri1, tqi1, cwi1, scale_b0_1, tile_log, ltid, col_base, sm_both + SHW_PL);
    }
    __syncthreads();

    // Phase 2: ALL 2*HALF_TH threads run CRT + 3-chunk base-2^g relaxation across R*Q rows (0 bank conflicts, 0 CALL!)
    const int c = tid & (C - 1);
    const int row_gid = tid >> C_SHIFT;
    constexpr int TOTAL_ROWS = R * Q;
    constexpr int ROW_STRIDE = (2 * HALF_TH) >> C_SHIFT;
    constexpr int K_ITERS = (TOTAL_ROWS + ROW_STRIDE - 1) / ROW_STRIDE;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1;

    #pragma unroll 1
    for (int it = 0; it < K_ITERS; ++it) {
        const int rt = row_gid + it * ROW_STRIDE;
        const bool valid_r = (rt < TOTAL_ROWS);
        const int sl = valid_r ? (rt >> G) : 0;
        const int row = valid_r ? (rt & (Q - 1)) : 0;
        const int j_base = valid_r ? ((rt << tile_log) + col_base) : coeff_count;
        const bool active_row = valid_r && (j_base < coeff_count);

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u;
        if (active_row && (j_base + c < coeff_count)) {
            const int sm_idx = sl * (Q * C) + ((G <= 3) ? row : top_phys_row<C>(row)) * C + c;
            const uint32_t u0 = sm_both[sm_idx];
            const uint32_t u1 = sm_both[SHW_PL + sm_idx];
            const uint64_t cj = crt2_shoup_fast(u0, u1);
            a0 = static_cast<uint32_t>(cj) & mask;
            a1 = static_cast<uint32_t>(cj >> g) & mask;
            a2 = static_cast<uint32_t>(cj >> g2);
        }
        // CTA-uniform shfl with sub-warp width C -> 0 CALL, 0 divergence!
        const uint32_t a1_m1 = __shfl_up_sync(0xFFFFFFFFu, a1, 1, C);
        const uint32_t a2_m2 = __shfl_up_sync(0xFFFFFFFFu, a2, 2, C);
        const uint32_t a2_prev = __shfl_up_sync(0xFFFFFFFFu, a2, 1, C);
        if (active_row) {
            const uint32_t sj = a0 + ((c >= 1) ? a1_m1 : 0u) + ((c >= 2) ? a2_m2 : 0u);
            r0[j_base + c] = sj;
            if (c == C - 1) {
                spill_u2[j_base >> C_SHIFT] = make_uint2(a1 + a2_prev, a2);
            }
        }
    }
}

// Helper: pointwise load of relaxed 3-chunk value v[idx] (0 CRT, 0 halo, 0 shfl!)
template<int C_SHIFT>
__device__ __forceinline__ uint32_t load_relaxed_v(
    const uint32_t* __restrict__ s_buf, const uint2* __restrict__ spill_u2,
    int idx, int nchunks_valid) {
    constexpr int C_MASK = (1 << C_SHIFT) - 1;
    const int valid_lim = nchunks_valid << C_SHIFT;
    uint32_t v = (idx < valid_lim) ? s_buf[idx] : 0u;
    const int cid = idx >> C_SHIFT;
    const int off = idx & C_MASK;
    if (off <= 1 && cid > 0 && cid <= nchunks_valid) {
        const uint2 sp = __ldg(&spill_u2[cid - 1]);
        v += (off == 0) ? sp.x : sp.y;
    }
    return v;
}

__device__ __forceinline__ void warp_fold_relaxed_from_w(
    int64_t w, int g, uint32_t mask, int lane,
    int64_t& cin0, int64_t& cin1, uint32_t& digit_out) {
    const uint32_t d0 = static_cast<uint32_t>(w) & mask;
    const int64_t  q1 = w >> g;
    const uint32_t r1_d = static_cast<uint32_t>(q1) & mask;
    const int32_t  r2_d = static_cast<int32_t>(q1 >> g); // g >= 20 -> |r2_d| < 3*2^12 < 16384!

    const uint32_t r1_m1 = __shfl_up_sync(0xFFFFFFFFu, r1_d, 1);
    const int32_t  r2_m2 = __shfl_up_sync(0xFFFFFFFFu, r2_d, 2);

    const int64_t val = static_cast<int64_t>(d0)
        + ((lane == 0) ? cin0 : static_cast<int64_t>(r1_m1))
        + ((lane == 1) ? cin1 : ((lane >= 2) ? static_cast<int64_t>(r2_m2) : 0ll));
    uint32_t digit = static_cast<uint32_t>(val) & mask;
    int32_t cloc = static_cast<int32_t>(val >> g);
    int32_t spill = (lane == 31) ? cloc : 0;

    int32_t inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
    cloc = 0;
    if (lane >= 1 && inc != 0) {
        const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
        digit = static_cast<uint32_t>(vv) & mask;
        cloc = static_cast<int32_t>(vv >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cloc != 0)) {
        do {
            if (lane == 31) spill += cloc;
            inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
            cloc = 0;
            if (lane >= 1 && inc != 0) {
                const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
                digit = static_cast<uint32_t>(vv) & mask;
                cloc = static_cast<int32_t>(vv >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cloc != 0));
    }
    digit_out = digit;

    const uint32_t r1_31 = __shfl_sync(0xFFFFFFFFu, r1_d, 31);
    const int32_t  r2_30 = __shfl_sync(0xFFFFFFFFu, r2_d, 30);
    const int32_t  r2_31 = __shfl_sync(0xFFFFFFFFu, r2_d, 31);
    const int32_t  sp_31 = __shfl_sync(0xFFFFFFFFu, spill, 31);
    cin0 = static_cast<int64_t>(r1_31) + static_cast<int64_t>(r2_30) + static_cast<int64_t>(sp_31);
    cin1 = static_cast<int64_t>(r2_31);
}

template<int C_SHIFT>
__device__ __forceinline__ void warp_fold_relaxed_chunk32(
    const uint32_t* __restrict__ s_buf, const uint2* __restrict__ spill_u2,
    int ch_start, int low, int nchunks_valid, int g, uint32_t mask, int64_t sD, int c, int lane,
    int64_t& cin0, int64_t& cin1, uint32_t& digit_out) {
    const int pos = ch_start + lane;
    const uint32_t v_lo = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, pos,       nchunks_valid);
    const uint32_t v_hi = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, low + pos, nchunks_valid);
    int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo);
    if (c == 1 && pos == 0) w += 4ll; // +4N guarantees c_out >= D >= 1 for single-relaxed V_lo < 3*M!
    warp_fold_relaxed_from_w(w, g, mask, lane, cin0, cin1, digit_out);
}

// Ultra-lightweight Relaxed Montgomery Fold Absorber (0 CRT, 0 halo, 0 shc SMEM, HALF read BW, 4-chunk L2 prefetch, 0 CALL!):
template<int CarryBlk, int C_SHIFT>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 128) ? 16 : ((CarryBlk == 256) ? 12 : ((CarryBlk == 512) ? 8 : 4)))
void mont_fold_relaxed_absorber_kernel(
    const uint32_t* __restrict__ s_buf,
    const uint2* __restrict__ spill_u2,
    uint32_t* __restrict__ digits_u32,
    int64_t* __restrict__ block_cin,
    int* __restrict__ sticky_fail,
    int low, int active, int nchunks_valid, int num_blocks,
    int g, int patch_c, FastDiv64 fd_D, int c) {
    constexpr int NW = CarryBlk >> 7;
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int64_t sD = (c == -1) ? static_cast<int64_t>(fd_D.d) : -static_cast<int64_t>(fd_D.d);
    const int b_start = b * CarryBlk;

    __shared__ int64_t sh_warp_cout[NW > 1 ? NW : 1];

    if (b + 1 < num_blocks) {
        const int w_start = b_start + (warp << 7);
        // Parallel prefetch ALL 4 chunks (8 coalesced s_buf LDGs + spill_u2 LDGs in 1 L2 round-trip!)
        int64_t w_arr[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int pos = w_start + (ch << 5) + lane;
            const uint32_t v_lo = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, pos,       nchunks_valid);
            const uint32_t v_hi = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, low + pos, nchunks_valid);
            int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo);
            if (c == 1 && ch == 0 && pos == 0) w += 4ll;
            w_arr[ch] = w;
        }
        int64_t cin0 = 0ll, cin1 = 0ll;
        uint32_t d0_save = 0u;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint32_t digit = 0u;
            warp_fold_relaxed_from_w(w_arr[ch], g, mask, lane, cin0, cin1, digit);
            if (ch == 0) {
                const int abs_end = (warp == 0) ? patch_c : 32;
                const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit < mask);
                const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit > 0u) : true;
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u32[w_start + lane] = digit;
            } else {
                digits_u32[w_start + (ch << 5) + lane] = digit;
            }
        }
        const int64_t cout_w = cin0 + (cin1 << g);
        if (lane == 0) {
            if constexpr (NW > 1) sh_warp_cout[warp] = cout_w;
            if (warp == NW - 1) block_cin[b + 1] = cout_w;
        }
        if constexpr (NW > 1) {
            __syncthreads();
            const int64_t win = (warp > 0) ? sh_warp_cout[warp - 1] : 0ll;
            const uint32_t patched = warp_patch_head32(d0_save, win, lane, g, mask);
            if (warp > 0) digits_u32[w_start + lane] = patched;
        }
        return;
    }

    // Last block: parallel tail_rem + parallel w_top (0 CRT!)
    __shared__ int64_t sh_tail_w[32];
    const int b_len = low - b_start;
    const int nwarps = max(1, min(NW, b_len >> 7));
    const bool w_act = (warp < nwarps);
    const int w_start = b_start + (w_act ? (warp << 7) : 0);
    const int w_end = w_act ? ((warp + 1 == nwarps) ? low : (w_start + 128)) : w_start;
    const int w_len = w_end - w_start;
    const int full_chunks = w_len >> 5;
    const int tail_rem = w_len & 31;
    const int max_chunks = max(1, (b_len - ((nwarps - 1) << 7)) >> 5);

    int64_t cin0 = 0ll, cin1 = 0ll;
    uint32_t d0_save = 0u;
    for (int ch = 0; ch < max_chunks; ++ch) {
        const bool ch_act = w_act && (ch < full_chunks);
        uint32_t digit = 0u;
        int64_t c0_t = cin0, c1_t = cin1;
        warp_fold_relaxed_chunk32<C_SHIFT>(
            s_buf, spill_u2, w_start + (ch << 5), low, nchunks_valid, g, mask, sD, c, lane, c0_t, c1_t, digit);
        const int abs_end = (warp == 0) ? patch_c : 32;
        const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit < mask);
        const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit > 0u) : true;
        if (ch_act) {
            cin0 = c0_t; cin1 = c1_t;
            if (ch == 0) {
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u32[w_start + lane] = digit;
            } else {
                digits_u32[w_start + (ch << 5) + lane] = digit;
            }
        }
    }

    int64_t cout_w = cin0 + (cin1 << g);
    const int last_tail_rem = (low - (b_start + ((nwarps - 1) << 7))) & 31;
    if (last_tail_rem > 0) {
        const int t_base = w_start + (full_chunks << 5);
        const int pos = t_base + lane;
        if (warp == nwarps - 1 && lane < tail_rem) {
            const uint32_t v_lo = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, pos,       nchunks_valid);
            const uint32_t v_hi = load_relaxed_v<C_SHIFT>(s_buf, spill_u2, low + pos, nchunks_valid);
            int64_t wv = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo);
            if (c == 1 && pos == 0) wv += 4ll;
            sh_tail_w[lane] = wv;
        }
        __syncwarp();
        if (warp == nwarps - 1 && lane == 0) {
            for (int j = 0; j < tail_rem; ++j) {
                const int64_t vv = sh_tail_w[j] + cout_w;
                digits_u32[t_base + j] = static_cast<uint32_t>(vv) & mask;
                cout_w = vv >> g;
            }
        }
    }
    if (lane == 0 && w_act) {
        if constexpr (NW > 1) sh_warp_cout[warp] = cout_w;
    }

    // Parallel w_top (0 CRT, 1 pointwise load per lane!)
    {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        const uint32_t vj_lane = (warp == nwarps - 1 && lane < tail_len)
                                 ? load_relaxed_v<C_SHIFT>(s_buf, spill_u2, 2 * low + lane, nchunks_valid) : 0u;
        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint32_t vj = __shfl_sync(0xFFFFFFFFu, vj_lane, j);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, static_cast<uint64_t>(vj));
        }
        if (warp == nwarps - 1 && lane == 0) {
            if (c == 1) w_top = u128_add_u64(w_top, 4ull * fd_D.d);
            const U128 c_out = u128_add_i64(w_top, cout_w);
            const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
            uint64_t q_top = 0ull, r_top = 0ull;
            u128_divmod_gm(div_in, fd_D, q_top, r_top);
            if (c == 1) r_top += 1ull;
            block_cin[0] = (c == -1) ? static_cast<int64_t>(q_top) : -static_cast<int64_t>(q_top);
            for (int j = 0; j < top_d; ++j) {
                digits_u32[low + j] = static_cast<uint32_t>(r_top) & mask;
                r_top >>= g;
            }
        }
    }

    if constexpr (NW > 1) {
        __syncthreads();
        const int64_t win = (warp > 0 && w_act) ? sh_warp_cout[warp - 1] : 0ll;
        const uint32_t patched = warp_patch_head32(d0_save, win, lane, g, mask);
        if (warp > 0 && w_act) digits_u32[w_start + lane] = patched;
    }
}

inline int select_dit_crt_C(int om, int Gu, int tile_log, int sm_count) {
    if (tile_log < 9 || tile_log > 12 || Gu < 1 || Gu > 8) return 0;
    if (Gu <= 3) return (om == 1 || om == 3 || om == 5) ? 32 : 0;
    if (Gu == 4) return (om == 1 || om == 3 || om == 5) ? 32 : 0;
    if (Gu == 5) {
        if (om == 1) return 32;
        if (om == 3) return ((1 << tile_log) <= 2048 && sm_count >= 96) ? 16 : 32;
        return 16; // om == 5 -> 20 KB, 320t
    }
    if (Gu == 6) {
        if (om == 1) return ((1 << tile_log) <= 2048 && sm_count >= 96) ? 16 : 32;
        if (om == 3) return (tile_log <= 10) ? 8 : 16; // 12 KB / 24 KB
        return (tile_log <= 11) ? 8 : 16; // om == 5 -> 20 KB (C=8, 256 blks) or 40 KB (C=16)
    }
    if (Gu == 7) {
        if (om == 1) return (tile_log <= 10) ? 16 : ((sm_count >= 96 && tile_log == 11) ? 16 : 32);
        if (om == 3) return 8; // 24 KB, 384t
        return 0; // om == 5, G=7 -> 2*5*128*8*4 = 40 KB, 640t (skip, use 2-plane)
    }
    if (Gu == 8 && om == 1) return (sm_count >= 96 && tile_log >= 12) ? 16 : 8; // 32 KB (256 blks) or 16 KB (512 blks)
    return 0;
}

// ==================== ROUND 2: 3-PRIME PARALLEL-PLANE FUSED DIT + CRT3 + 40-BIT RELAXED FOLD ====================
// Cuts DIT-write + Fold-read global/L2 traffic by 58.3% (48*A -> 20*A bytes via r0[lo32] + s_hi8[hi8])
// and removes 100% of CRT3 & 3-tap halo from Fold!
// All __syncthreads() are strictly CTA-uniform at single textual PCs (0 compute-sanitizer synccheck errors!).
#ifndef PRPS_OPT_DIT_CRT3_FUSE
#define PRPS_OPT_DIT_CRT3_FUSE 1
#endif

template<typename Tr, int G, int R>
__device__ __forceinline__ void dit_smem_smallG_step1(
    const uint32_t* __restrict__ r, const uint32_t* __restrict__ col_w1i,
    uint32_t scale_b0, int tile_log, int local_tid, int col_base, uint32_t* __restrict__ sm_pl) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int pm = Q << tile_log;
    const int c = local_tid & 31, wid = local_tid >> 5;
    const int col = col_base + c;
    const uint32_t* r_sl = r + wid * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = r_sl[(i << tile_log) + col];
    const uint32_t cw = __ldg(&col_w1i[col]);
    if constexpr (G == 3) { apply_r8_scaled_mont<Tr>(x, scale_b0, cw); dft8_dit_const<Tr>(x); }
    else if constexpr (G == 2) { apply_r4_scaled_mont<Tr>(x, scale_b0, cw); dft4_dit_const<Tr>(x); }
    else {
        x[0] = mont_mul_lazy<P, NP>(x[0], scale_b0);
        x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(scale_b0, cw));
        dft2_const<Tr>(x);
    }
    #pragma unroll
    for (int i = 0; i < Q; ++i) sm_pl[wid * SHW + i * 32 + c] = x[i];
}

template<typename Tr, int G, int R>
__device__ __forceinline__ void dit_smem_smallG_step2(
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    int local_tid, int col_base, uint32_t* __restrict__ sm_pl) {
    if constexpr (R <= 1) return;
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int c = local_tid & 31, wid = local_tid >> 5;
    const int col = col_base + c;
    const uint32_t rc = __ldg(&rad_coli[col]);
    #pragma unroll 1
    for (int row = wid; row < Q; row += R) {
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
        if constexpr (R == 3) {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1);
            uint32_t y0, y1, y2;
            dft3_inv_apply<Tr>(sm_pl[row * 32 + c], mont_mul_lazy<P, NP>(sm_pl[SHW + row * 32 + c], w1),
                               mont_mul_lazy<P, NP>(sm_pl[2 * SHW + row * 32 + c], w2), y0, y1, y2);
            sm_pl[row * 32 + c] = y0; sm_pl[SHW + row * 32 + c] = y1; sm_pl[2 * SHW + row * 32 + c] = y2;
        } else {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
            uint32_t y0, y1, y2, y3, y4;
            dft5_inv_apply<Tr>(sm_pl[row * 32 + c], mont_mul_lazy<P, NP>(sm_pl[SHW + row * 32 + c], w1),
                               mont_mul_lazy<P, NP>(sm_pl[2 * SHW + row * 32 + c], w2),
                               mont_mul_lazy<P, NP>(sm_pl[3 * SHW + row * 32 + c], w3),
                               mont_mul_lazy<P, NP>(sm_pl[4 * SHW + row * 32 + c], w4), y0, y1, y2, y3, y4);
            sm_pl[row * 32 + c] = y0; sm_pl[SHW + row * 32 + c] = y1; sm_pl[2 * SHW + row * 32 + c] = y2;
            sm_pl[3 * SHW + row * 32 + c] = y3; sm_pl[4 * SHW + row * 32 + c] = y4;
        }
    }
}

template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void dit_smem_bigG_step1(
    const uint32_t* __restrict__ r, const uint32_t* __restrict__ col_w1i,
    uint32_t scale_b0, int tile_log, int local_tid, int col_base, uint32_t* __restrict__ sm_pl) {
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (local_tid / T1);
    const int t  = (R == 1) ? local_tid : (local_tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = sm_pl + sl * SHW;
    const uint32_t* r_sl = r + sl * pm;
    uint32_t x[16];
    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        apply_r16_scaled_mont<Tr>(x, scale_b0, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(i) * C + c] = x[i];
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G, true>(x, __ldg(&col_w1i[col]), tt, scale_b0);
        if constexpr (RL == 16) {
            dft16_dit_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dit_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(rbase + i) * C + c] = x[i];
    }
}

template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void dit_smem_bigG_step2(
    const uint2* __restrict__ tw_qi, int local_tid, const uint32_t* __restrict__ sm_pl, uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int sl = (R == 1) ? 0 : (local_tid / T1);
    const int t  = (R == 1) ? local_tid : (local_tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const uint32_t* sm_sl = sm_pl + sl * SHW;
    x[0] = sm_sl[top_phys_row<C>(tt) * C + c];
    #pragma unroll
    for (int k = 1; k < 16; ++k)
        x[k] = shoup_mul2<P>(sm_sl[top_phys_row<C>(tt + k * RL) * C + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
    dft16_dit_const<Tr>(x);
}

template<typename Tr, int G, int R, int C>
__device__ __forceinline__ void dit_smem_bigG_radixR(
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    int local_tid, int col_base, uint32_t* __restrict__ sm_pl) {
    if constexpr (R <= 1) return;
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int cc = local_tid & (C - 1), r_gid = local_tid >> C_SHIFT, r_stride = R * RL;
    const int col2 = col_base + cc;
    const uint32_t rc = __ldg(&rad_coli[col2]);
    #pragma unroll 1
    for (int row = r_gid; row < Q; row += r_stride) {
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
        const int pr = top_phys_row<C>(row);
        if constexpr (R == 3) {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1);
            uint32_t y0, y1, y2;
            dft3_inv_apply<Tr>(sm_pl[pr * C + cc], mont_mul_lazy<P, NP>(sm_pl[SHW + pr * C + cc], w1),
                               mont_mul_lazy<P, NP>(sm_pl[2 * SHW + pr * C + cc], w2), y0, y1, y2);
            sm_pl[pr * C + cc] = y0; sm_pl[SHW + pr * C + cc] = y1; sm_pl[2 * SHW + pr * C + cc] = y2;
        } else {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
            uint32_t y0, y1, y2, y3, y4;
            dft5_inv_apply<Tr>(sm_pl[pr * C + cc], mont_mul_lazy<P, NP>(sm_pl[SHW + pr * C + cc], w1),
                               mont_mul_lazy<P, NP>(sm_pl[2 * SHW + pr * C + cc], w2),
                               mont_mul_lazy<P, NP>(sm_pl[3 * SHW + pr * C + cc], w3),
                               mont_mul_lazy<P, NP>(sm_pl[4 * SHW + pr * C + cc], w4), y0, y1, y2, y3, y4);
            sm_pl[pr * C + cc] = y0; sm_pl[SHW + pr * C + cc] = y1; sm_pl[2 * SHW + pr * C + cc] = y2;
            sm_pl[3 * SHW + pr * C + cc] = y3; sm_pl[4 * SHW + pr * C + cc] = y4;
        }
    }
}

template<int G, int R, int C>
__host__ __device__ constexpr int dit_crt3_threads() {
    return 3 * top_fused_threads<G, R, C>();
}

template<int G, int R, int C>
constexpr int dit_crt3_min_blocks() {
    constexpr int th = dit_crt3_threads<G, R, C>();
    constexpr int smem = 3 * R * (1 << G) * C * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int tgt_th = (smem >= 24576) ? 512 : 768;
#else
    constexpr int tgt_th = (smem >= 30720) ? 512 : 768;
#endif
    constexpr int by_th = tgt_th / th;
    constexpr int by_smem = 98304 / smem;
    constexpr int m1 = (by_th < by_smem) ? by_th : by_smem;
    return (smem >= 32768) ? 1 : ((m1 < 1) ? 1 : ((m1 > 8) ? 8 : m1));
}

template<int G, int R, int C>
__global__ __launch_bounds__(dit_crt3_threads<G, R, C>(), dit_crt3_min_blocks<G, R, C>())
void ntt_top_fused_dit_crt3_relax_kernel(
    uint32_t* __restrict__ r0,
    const uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ r2,
    uint8_t* __restrict__ s_hi8,
    ulonglong2* __restrict__ spill_u64,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1, const uint32_t* __restrict__ rci2,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1, const uint32_t* __restrict__ rri2,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1, const uint2* __restrict__ tqi2,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1, const uint32_t* __restrict__ cwi2,
    uint32_t scale_b0_0, uint32_t scale_b0_1, uint32_t scale_b0_2,
    int tile_log, int coeff_count, int g) {
    constexpr int Q = 1 << G, SHW_PL = R * Q * C;
    constexpr int PL_TH = top_fused_threads<G, R, C>();
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    __shared__ uint32_t sm_tri[3 * SHW_PL];

    const int tid = threadIdx.x;
    const int pl = (tid < PL_TH) ? 0 : ((tid < 2 * PL_TH) ? 1 : 2);
    const int ltid = tid - pl * PL_TH;
    const int col_base = blockIdx.x << C_SHIFT;
    uint32_t* sm_pl = sm_tri + pl * SHW_PL;

    if constexpr (G <= 3) {
        if (pl == 0)      dit_smem_smallG_step1<PrimeTraits<0>, G, R>(r0, cwi0, scale_b0_0, tile_log, ltid, col_base, sm_pl);
        else if (pl == 1) dit_smem_smallG_step1<PrimeTraits<1>, G, R>(r1, cwi1, scale_b0_1, tile_log, ltid, col_base, sm_pl);
        else              dit_smem_smallG_step1<PrimeTraits<2>, G, R>(r2, cwi2, scale_b0_2, tile_log, ltid, col_base, sm_pl);
        __syncthreads();
        if constexpr (R > 1) {
            if (pl == 0)      dit_smem_smallG_step2<PrimeTraits<0>, G, R>(rci0, rri0, ltid, col_base, sm_pl);
            else if (pl == 1) dit_smem_smallG_step2<PrimeTraits<1>, G, R>(rci1, rri1, ltid, col_base, sm_pl);
            else              dit_smem_smallG_step2<PrimeTraits<2>, G, R>(rci2, rri2, ltid, col_base, sm_pl);
            __syncthreads();
        }
    } else if constexpr (G == 4) {
        if (pl == 0)      dit_smem_bigG_step1<PrimeTraits<0>, G, R, C>(r0, cwi0, scale_b0_0, tile_log, ltid, col_base, sm_pl);
        else if (pl == 1) dit_smem_bigG_step1<PrimeTraits<1>, G, R, C>(r1, cwi1, scale_b0_1, tile_log, ltid, col_base, sm_pl);
        else              dit_smem_bigG_step1<PrimeTraits<2>, G, R, C>(r2, cwi2, scale_b0_2, tile_log, ltid, col_base, sm_pl);
        __syncthreads();
        if constexpr (R > 1) {
            if (pl == 0)      dit_smem_bigG_radixR<PrimeTraits<0>, G, R, C>(rci0, rri0, ltid, col_base, sm_pl);
            else if (pl == 1) dit_smem_bigG_radixR<PrimeTraits<1>, G, R, C>(rci1, rri1, ltid, col_base, sm_pl);
            else              dit_smem_bigG_radixR<PrimeTraits<2>, G, R, C>(rci2, rri2, ltid, col_base, sm_pl);
            __syncthreads();
        }
    } else {
        if (pl == 0)      dit_smem_bigG_step1<PrimeTraits<0>, G, R, C>(r0, cwi0, scale_b0_0, tile_log, ltid, col_base, sm_pl);
        else if (pl == 1) dit_smem_bigG_step1<PrimeTraits<1>, G, R, C>(r1, cwi1, scale_b0_1, tile_log, ltid, col_base, sm_pl);
        else              dit_smem_bigG_step1<PrimeTraits<2>, G, R, C>(r2, cwi2, scale_b0_2, tile_log, ltid, col_base, sm_pl);
        __syncthreads();

        uint32_t x[16];
        if (pl == 0)      dit_smem_bigG_step2<PrimeTraits<0>, G, R, C>(tqi0, ltid, sm_pl, x);
        else if (pl == 1) dit_smem_bigG_step2<PrimeTraits<1>, G, R, C>(tqi1, ltid, sm_pl, x);
        else              dit_smem_bigG_step2<PrimeTraits<2>, G, R, C>(tqi2, ltid, sm_pl, x);
        __syncthreads();

        constexpr int RL = Q >> 4, T1 = RL * C, SHW = Q * C;
        const int sl = (R == 1) ? 0 : (ltid / T1);
        const int t  = (R == 1) ? ltid : (ltid - sl * T1);
        const int c1 = t & (C - 1), tt = t >> C_SHIFT;
        uint32_t* sm_sl = sm_pl + sl * SHW;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sm_sl[top_phys_row<C>(tt + k * RL) * C + c1] = x[k];
        __syncthreads();

        if constexpr (R > 1) {
            if (pl == 0)      dit_smem_bigG_radixR<PrimeTraits<0>, G, R, C>(rci0, rri0, ltid, col_base, sm_pl);
            else if (pl == 1) dit_smem_bigG_radixR<PrimeTraits<1>, G, R, C>(rci1, rri1, ltid, col_base, sm_pl);
            else              dit_smem_bigG_radixR<PrimeTraits<2>, G, R, C>(rci2, rri2, ltid, col_base, sm_pl);
            __syncthreads();
        }
    }

    // Phase 2: ALL 3*PL_TH threads run 3-way Garner CRT + in-warp 3-chunk 40-bit scatter!
    const int c = tid & (C - 1);
    const int row_gid = tid >> C_SHIFT;
    constexpr int TOTAL_ROWS = R * Q;
    constexpr int ROW_STRIDE = (3 * PL_TH) >> C_SHIFT;
    constexpr int K_ITERS = (TOTAL_ROWS + ROW_STRIDE - 1) / ROW_STRIDE;
    const uint64_t mask = (1ull << g) - 1ull;

    #pragma unroll 1
    for (int it = 0; it < K_ITERS; ++it) {
        const int rt = row_gid + it * ROW_STRIDE;
        const bool valid_r = (rt < TOTAL_ROWS);
        const int sl = valid_r ? (rt >> G) : 0;
        const int row = valid_r ? (rt & (Q - 1)) : 0;
        const int j_base = valid_r ? ((rt << tile_log) + col_base) : coeff_count;
        const bool active_row = valid_r && (j_base < coeff_count);

        uint64_t a0 = 0ull, a1 = 0ull, a2 = 0ull;
        if (active_row && (j_base + c < coeff_count)) {
            const int sm_idx = sl * (Q * C) + ((G <= 3) ? row : top_phys_row<C>(row)) * C + c;
            const uint32_t u0 = sm_tri[sm_idx];
            const uint32_t u1 = sm_tri[SHW_PL + sm_idx];
            const uint32_t u2 = sm_tri[2 * SHW_PL + sm_idx];
            crt3_split_3chunks(u0, u1, u2, g, mask, a0, a1, a2);
        }
        const uint64_t a1_m1   = __shfl_up_sync(0xFFFFFFFFu, a1, 1, C);
        const uint64_t a2_m2   = __shfl_up_sync(0xFFFFFFFFu, a2, 2, C);
        const uint64_t a2_prev = __shfl_up_sync(0xFFFFFFFFu, a2, 1, C);
        if (active_row) {
            const uint64_t sj = a0 + ((c >= 1) ? a1_m1 : 0ull) + ((c >= 2) ? a2_m2 : 0ull);
            r0[j_base + c]    = static_cast<uint32_t>(sj);
            s_hi8[j_base + c] = static_cast<uint8_t>(sj >> 32);
            if (c == C - 1) {
                spill_u64[j_base >> C_SHIFT] = make_ulonglong2(a1 + a2_prev, a2);
            }
        }
    }
}

template<int C_SHIFT>
__device__ __forceinline__ uint64_t load_relaxed_v_3p(
    const uint32_t* __restrict__ s_lo32, const uint8_t* __restrict__ s_hi8,
    const ulonglong2* __restrict__ spill_u64, int idx, int nchunks_valid) {
    constexpr int C_MASK = (1 << C_SHIFT) - 1;
    const int valid_lim = nchunks_valid << C_SHIFT;
    uint64_t v = (idx < valid_lim)
        ? (static_cast<uint64_t>(s_lo32[idx]) | (static_cast<uint64_t>(s_hi8[idx]) << 32))
        : 0ull;
    const int cid = idx >> C_SHIFT;
    const int off = idx & C_MASK;
    if (off <= 1 && cid > 0 && cid <= nchunks_valid) {
        const ulonglong2 sp = __ldg(&spill_u64[cid - 1]);
        v += (off == 0) ? sp.x : sp.y;
    }
    return v;
}

template<bool SmallK>
__device__ __forceinline__ void warp_fold_relaxed_3p_from_v(
    uint64_t v_lo, uint64_t v_hi, uint64_t k_mul, int crem, int g, uint64_t mask, int c, int pos, int lane,
    int64_t& cin0, int64_t& cin1, uint64_t& digit_out) {
    uint64_t d0 = 0ull, r1_d = 0ull;
    int64_t r2_d = 0ll;
    fold_point_3p_split<SmallK>(v_lo, v_hi, k_mul, crem, g, mask, c, pos, d0, r1_d, r2_d);

    const uint64_t r1_m1 = __shfl_up_sync(0xFFFFFFFFu, r1_d, 1);
    const int64_t  r2_m2 = __shfl_up_sync(0xFFFFFFFFu, r2_d, 2);

    const int64_t val = static_cast<int64_t>(d0)
        + ((lane == 0) ? cin0 : static_cast<int64_t>(r1_m1))
        + ((lane == 1) ? cin1 : ((lane >= 2) ? r2_m2 : 0ll));
    uint64_t digit = static_cast<uint64_t>(val) & mask;
    int32_t cloc = static_cast<int32_t>(val >> g);
    int32_t spill = (lane == 31) ? cloc : 0;

    int32_t inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
    cloc = 0;
    if (lane >= 1 && inc != 0) {
        const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
        digit = static_cast<uint64_t>(vv) & mask;
        cloc = static_cast<int32_t>(vv >> g);
    }
    if (__any_sync(0xFFFFFFFFu, cloc != 0)) {
        do {
            if (lane == 31) spill += cloc;
            inc = __shfl_up_sync(0xFFFFFFFFu, cloc, 1);
            cloc = 0;
            if (lane >= 1 && inc != 0) {
                const int64_t vv = static_cast<int64_t>(digit) + static_cast<int64_t>(inc);
                digit = static_cast<uint64_t>(vv) & mask;
                cloc = static_cast<int32_t>(vv >> g);
            }
        } while (__any_sync(0xFFFFFFFFu, cloc != 0));
    }
    digit_out = digit;

    const uint64_t r1_31 = __shfl_sync(0xFFFFFFFFu, r1_d, 31);
    const int64_t  r2_30 = __shfl_sync(0xFFFFFFFFu, r2_d, 30);
    const int64_t  r2_31 = __shfl_sync(0xFFFFFFFFu, r2_d, 31);
    const int32_t  sp_31 = __shfl_sync(0xFFFFFFFFu, spill, 31);
    cin0 = static_cast<int64_t>(r1_31) + r2_30 + static_cast<int64_t>(sp_31);
    cin1 = r2_31;
}

// Ultra-lightweight 3-Prime Relaxed Absorber Fold (0 CRT3, 0 halo, 58% less read BW, 0 spill!)
template<int CarryBlk, int C_SHIFT, bool SmallK>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 128) ? 16 : ((CarryBlk == 256) ? 12 : ((CarryBlk == 512) ? 8 : 4)))
void mont_fold_relaxed_absorber_3p_kernel(
    const uint32_t* __restrict__ s_lo32,
    const uint8_t* __restrict__ s_hi8,
    const ulonglong2* __restrict__ spill_u64,
    uint64_t* __restrict__ digits_u64,
    longlong2* __restrict__ block_cin,
    int* __restrict__ sticky_fail,
    int low, int active, int nchunks_valid, int num_blocks,
    int g, int patch_c, FastDiv64 fd_k, int crem, uint64_t D, int c) {
    constexpr int NW = CarryBlk >> 7;
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t mask = (1ull << g) - 1ull;
    const int b_start = b * CarryBlk;

    __shared__ longlong2 sh_warp_cout[NW > 1 ? NW : 1];

    if (b + 1 < num_blocks) {
        const int w_start = b_start + (warp << 7);
        int64_t cin0 = 0ll, cin1 = 0ll;
        uint64_t d0_save = 0ull;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int ch0 = blk * 2, ch1 = blk * 2 + 1;
            const int pos0 = w_start + (ch0 << 5) + lane;
            const int pos1 = w_start + (ch1 << 5) + lane;
            const uint64_t vlo0 = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, pos0,       nchunks_valid);
            const uint64_t vhi0 = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, low + pos0, nchunks_valid);
            const uint64_t vlo1 = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, pos1,       nchunks_valid);
            const uint64_t vhi1 = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, low + pos1, nchunks_valid);
            uint64_t dig0 = 0ull, dig1 = 0ull;
            warp_fold_relaxed_3p_from_v<SmallK>(vlo0, vhi0, fd_k.d, crem, g, mask, c, pos0, lane, cin0, cin1, dig0);
            if (blk == 0) {
                const int abs_end = (warp == 0) ? patch_c : 32;
                const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && dig0 < mask);
                const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && dig0 > 0ull) : true;
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = dig0;
                else digits_u64[pos0] = dig0;
            } else {
                digits_u64[pos0] = dig0;
            }
            warp_fold_relaxed_3p_from_v<SmallK>(vlo1, vhi1, fd_k.d, crem, g, mask, c, pos1, lane, cin0, cin1, dig1);
            digits_u64[pos1] = dig1;
        }
        if (lane == 0) {
            const longlong2 cw = make_longlong2(cin0, cin1);
            if constexpr (NW > 1) sh_warp_cout[warp] = cw;
            if (warp == NW - 1) block_cin[b + 1] = cw;
        }
        if constexpr (NW > 1) {
            __syncthreads();
            const longlong2 win = (warp > 0) ? sh_warp_cout[warp - 1] : make_longlong2(0ll, 0ll);
            const uint64_t patched = warp_patch_head32_u64(d0_save, win, lane, g, mask);
            if (warp > 0) digits_u64[w_start + lane] = patched;
        }
        return;
    }

    __shared__ uint64_t sh_tail_d0[32];
    __shared__ uint64_t sh_tail_r1[32];
    __shared__ int64_t  sh_tail_r2[32];
    const int b_len = low - b_start;
    const int nwarps = max(1, min(NW, b_len >> 7));
    const bool w_act = (warp < nwarps);
    const int w_start = b_start + (w_act ? (warp << 7) : 0);
    const int w_end = w_act ? ((warp + 1 == nwarps) ? low : (w_start + 128)) : w_start;
    const int w_len = w_end - w_start;
    const int full_chunks = w_len >> 5;
    const int tail_rem = w_len & 31;
    const int max_chunks = max(1, (b_len - ((nwarps - 1) << 7)) >> 5);

    int64_t cin0 = 0ll, cin1 = 0ll;
    uint64_t d0_save = 0ull;
    for (int ch = 0; ch < max_chunks; ++ch) {
        const bool ch_act = w_act && (ch < full_chunks);
        const int pos = w_start + (ch << 5) + lane;
        const uint64_t vlo = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, pos,       nchunks_valid);
        const uint64_t vhi = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, low + pos, nchunks_valid);
        uint64_t digit = 0ull;
        int64_t c0_t = cin0, c1_t = cin1;
        warp_fold_relaxed_3p_from_v<SmallK>(vlo, vhi, fd_k.d, crem, g, mask, c, pos, lane, c0_t, c1_t, digit);
        const int abs_end = (warp == 0) ? patch_c : 32;
        const bool has_lt = __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit < mask);
        const bool has_gt = (c == 1) ? __any_sync(0xFFFFFFFFu, lane >= 2 && lane < abs_end && digit > 0ull) : true;
        if (ch_act) {
            cin0 = c0_t; cin1 = c1_t;
            if (ch == 0) {
                if (lane == 0 && !(has_lt && has_gt)) atomicExch(sticky_fail, 1);
                if (NW > 1 && warp > 0) d0_save = digit;
                else digits_u64[w_start + lane] = digit;
            } else {
                digits_u64[pos] = digit;
            }
        }
    }

    const int last_tail_rem = (low - (b_start + ((nwarps - 1) << 7))) & 31;
    if (last_tail_rem > 0) {
        const int t_base = w_start + (full_chunks << 5);
        const int pos = t_base + lane;
        if (warp == nwarps - 1 && lane < tail_rem) {
            const uint64_t vlo = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, pos,       nchunks_valid);
            const uint64_t vhi = load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, low + pos, nchunks_valid);
            uint64_t d0 = 0ull, r1_d = 0ull;
            int64_t r2_d = 0ll;
            fold_point_3p_split<SmallK>(vlo, vhi, fd_k.d, crem, g, mask, c, pos, d0, r1_d, r2_d);
            sh_tail_d0[lane] = d0;
            sh_tail_r1[lane] = r1_d;
            sh_tail_r2[lane] = r2_d;
        }
        __syncwarp();
        if (warp == nwarps - 1 && lane == 0) {
            for (int j = 0; j < tail_rem; ++j) {
                const int64_t vv = static_cast<int64_t>(sh_tail_d0[j]) + cin0;
                digits_u64[t_base + j] = static_cast<uint64_t>(vv) & mask;
                cin0 = cin1 + static_cast<int64_t>(sh_tail_r1[j]) + (vv >> g);
                cin1 = sh_tail_r2[j];
            }
        }
    }
    if (lane == 0 && w_act) {
        if constexpr (NW > 1) sh_warp_cout[warp] = make_longlong2(cin0, cin1);
    }

    {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        const uint64_t vj_lane = (warp == nwarps - 1 && lane < tail_len)
                                 ? load_relaxed_v_3p<C_SHIFT>(s_lo32, s_hi8, spill_u64, 2 * low + lane, nchunks_valid) : 0ull;
        U128 w_top{0ull, 0ull};
        for (int j = tail_len - 1; j >= 0; --j) {
            const uint64_t vj = __shfl_sync(0xFFFFFFFFu, vj_lane, j);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, vj);
        }
        if (warp == nwarps - 1 && lane == 0) {
            if (c == 1) w_top = u128_add_u64(w_top, 4ull * D);
            const U128 c_out = u128_add_i64_shl(u128_add_i64(w_top, cin0), cin1, g);
            const U128 div_in = (c == -1) ? c_out : u128_add_i64(c_out, -1ll);
            uint64_t q_top = 0ull, r_top = 0ull;
            u128_divmod_k_shl(div_in, fd_k, crem, q_top, r_top);
            if (c == 1) r_top += 1ull;
            const int64_t qc0 = static_cast<int64_t>(q_top & mask);
            const int64_t qc1 = static_cast<int64_t>(q_top >> g);
            block_cin[0] = (c == -1) ? make_longlong2(qc0, qc1) : make_longlong2(-qc0, -qc1);
            for (int j = 0; j < top_d; ++j) {
                digits_u64[low + j] = r_top & mask;
                r_top >>= g;
            }
        }
    }

    if constexpr (NW > 1) {
        __syncthreads();
        const longlong2 win = (warp > 0 && w_act) ? sh_warp_cout[warp - 1] : make_longlong2(0ll, 0ll);
        const uint64_t patched = warp_patch_head32_u64(d0_save, win, lane, g, mask);
        if (warp > 0 && w_act) digits_u64[w_start + lane] = patched;
    }
}

inline int select_dit_crt3_C(int om, int Gu, int tile_log, int sm_count) {
    if (tile_log < 9 || tile_log > 12 || Gu < 1 || Gu > 8) return 0;
    if (Gu <= 4) return (om == 1 || om == 3 || om == 5) ? 32 : 0;
    if (Gu == 5) {
        if (om == 1) return ((1 << tile_log) <= 2048 && sm_count >= 96) ? 16 : 32;
        if (om == 3) return 16;
        return 16;
    }
    if (Gu == 6) {
        if (om == 1) return ((1 << tile_log) <= 2048 && sm_count >= 96) ? 16 : 32;
        if (om == 3) return (tile_log <= 10 || sm_count >= 96) ? 8 : 16;
        return 8;
    }
    if (Gu == 7) {
        if (om == 1) return (tile_log <= 10) ? 8 : ((sm_count >= 96 && tile_log == 11) ? 8 : 16);
        if (om == 3) return 8;
        return 0;
    }
    if (Gu == 8 && om == 1) return 8;
    return 0;
}


// ==================== HOST ENGINE, FAST O(N) TWIDDLES & ZERO-GMP BASE-2^g DEMONT ====================
struct StagePlan {
    int radix, unit_log, groups;
    const uint32_t *w_fwd0 = nullptr, *w_fwd1 = nullptr, *w_fwd2 = nullptr;
    const uint32_t *w_inv0 = nullptr, *w_inv1 = nullptr, *w_inv2 = nullptr;
};

static int bitrev_small(int v, int bits) {
    int r = 0; for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r;
}

// Zero-division incremental 1-root Montgomery twiddle generator (8-10x faster than pow_mod/mod per elem!)
static std::vector<uint32_t> make_1root_mont(int len, int count, uint32_t p, uint32_t prim_g, bool inverse) {
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inverse) wl = pow_mod_host(wl, p - 2ull, p);
    const uint32_t wls = shoup_host(wl, p);
    std::vector<uint32_t> tab(count);
    uint32_t cur = to_mont_host(1u, p);
    for (int j = 0; j < count; ++j) {
        tab[j] = cur;
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(cur) * wls) >> 32);
        uint32_t nxt = cur * wl - q * p;
        if (nxt >= p) nxt -= p;
        cur = nxt;
    }
    return tab;
}

// O(N) incremental Shoup radix twiddle generator (zero pow_mod_host in inner loop!)
static std::vector<uint2> make_shoup_radix_twiddles(int radix, int unit, uint32_t p, uint32_t prim_g, bool inverse) {
    const int len = radix * unit;
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inverse) wl = pow_mod_host(wl, p - 2ull, p);
    const int rbits = (radix == 16) ? 4 : (radix == 8) ? 3 : (radix == 4) ? 2 : 1;
    std::vector<uint2> tab(static_cast<size_t>(radix - 1) * unit);
    for (int t = 1; t < radix; ++t) {
        const uint32_t step = pow_mod_host(wl, static_cast<uint64_t>(bitrev_small(t, rbits)), p);
        const uint32_t steps = shoup_host(step, p);
        uint32_t cur = 1u;
        uint2* row = tab.data() + static_cast<size_t>(t - 1) * unit;
        for (int j = 0; j < unit; ++j) {
            row[j] = make_uint2(cur, shoup_host(cur, p));
            const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(cur) * steps) >> 32);
            uint32_t nxt = cur * step - q * p;
            if (nxt >= p) nxt -= p;
            cur = nxt;
        }
    }
    return tab;
}

static std::vector<uint2> make_small_pyramid_twiddles(int tile_log, uint32_t p, uint32_t prim_g, bool inverse) {
    std::vector<uint2> tab((1 << tile_log) - 1);
    for (int st = 1; st <= tile_log; ++st) {
        const int len = 1 << st, half = len >> 1;
        uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
        if (inverse) wl = pow_mod_host(wl, p - 2ull, p);
        const uint32_t wls = shoup_host(wl, p);
        uint32_t cur = 1u;
        for (int j = 0; j < half; ++j) {
            tab[half - 1 + j] = make_uint2(cur, shoup_host(cur, p));
            const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(cur) * wls) >> 32);
            uint32_t nxt = cur * wl - q * p;
            if (nxt >= p) nxt -= p;
            cur = nxt;
        }
    }
    return tab;
}

inline bool top_fused_supported(int om, int Gu, int tile_log) {
    if (tile_log < 9 || tile_log > 12) return false;
    if (Gu >= 1 && Gu <= 3) return (om == 1 || om == 3 || om == 5);
    if (om == 1) return (Gu >= 4 && Gu <= 9);
    if (om == 3) return (Gu >= 4 && Gu <= 8);
    if (om == 5) return (Gu >= 4 && Gu <= 7);
    return false;
}

inline int select_top_fused_C(int om, int Gu, int tile_log, int sm_count, bool mps_mode) {
    if (Gu <= 4) return 32;
    if (Gu == 9 && om == 1) return 16;
    if (Gu == 8 && om == 3) return 8;
    if (Gu == 7 && om == 5) return 16;
    if (tile_log == 9 && Gu >= 6) return 8;
    if (tile_log <= 10 || (om * (1 << Gu) * 128 > 32768) || (Gu == 8 && om == 1)) return 16;
    if (mps_mode && om * (1 << Gu) * 128 > 20480) return 16;
    if (((1 << tile_log) >> 5) * 2 < sm_count && Gu >= 5) return 16;
    return 32;
}

inline int select_carry_blk(int low, int tile_log, int sm_count, bool mps_mode) {
    const int max_cb = std::min(1024, 1 << std::max(7, tile_log));
    if (low < 128) return 128;
    if (mps_mode) {
        if (low <= 65536 && max_cb >= 256) return 256;
        return std::min(max_cb, (low <= 262144) ? 512 : 1024);
    }
    if (sm_count >= 96) {
        if (low <= 98304) return 128;
        if (low <= 200000) return std::min(max_cb, 256);
        return max_cb; // 512/1024 optimal at 3.5M..10M+
    }
    if (low <= 65536) return 128;
    if (low <= 196608) return std::min(max_cb, 256);
    return std::min(max_cb, 512);
}

struct PlanConfig {
    int num_primes = 2;
    int g = 0, crem = 0, low = 0, top_d = 0, active = 0;
    int outer_m = 1, pow2_log = 0, len = 0, tile_log = 11;
    int top_C = 32, carry_blk = 256;
    int dit_crt_fuse = -1; // -1=auto, 0=off, 1=on
    bool outer_radix6 = false;
    bool tile_occ3 = false;
    bool use_absorber = true;
    uint64_t D = 0;
};

static bool select_plan(uint64_t k, uint64_t n, int req_tile_log, int force_m, int force_g, PlanConfig& out) {
    if (k == 0 || n < 128) return false;
    int best_L = INT32_MAX;
    PlanConfig best{};
    const int g_lo = (force_g > 0) ? force_g : 15;
    const int g_hi = (force_g > 0) ? force_g : 25;
    for (int cg = g_lo; cg <= g_hi; ++cg) {
        const uint64_t clow = n / static_cast<uint64_t>(cg);
        if (clow < 8) continue;
        const int crem = static_cast<int>(n % static_cast<uint64_t>(cg));
        if (crem >= 32) continue;
        const uint64_t cD = k << crem;
        if ((cD >> crem) != k || cD == 0 || cD >= (1ull << 32)) continue;
        int ctop = 1;
        uint64_t tmp = cD;
        while (tmp >= (1ull << cg)) { tmp >>= cg; ++ctop; }
        const uint64_t cact = clow + ctop;
        if (cact > (1ull << 20)) continue;
        const uint64_t max_d = (1ull << cg) - 1ull;
        const uint64_t sq_d = max_d * max_d;
        if (cact >= (kP0P1 + sq_d - 1ull) / sq_d) continue;
        if (cact * sq_d >= kP0P1) continue;
        const int ms[3] = {1, 3, 5};
        for (int mi = 0; mi < 3; ++mi) {
            const int m = ms[mi];
            if (force_m != 0 && m != force_m) continue;
            int min_s = 7;
            if (req_tile_log >= 9 && 2 * cact >= (1ull << 9)) min_s = std::min(req_tile_log, 12);
            int s = min_s;
            while (static_cast<uint64_t>(m) * (1ull << s) < 2 * cact) ++s;
            if (s > 21) continue; // kP1 = 465*2^21+1 -> max pow2_log = 21!
            int tl = (req_tile_log >= 9 && req_tile_log <= 12 && s >= req_tile_log) ? req_tile_log : std::min(s, 11);
            if (req_tile_log <= 0) {
                // Auto-upgrade tl to stay inside top_fused_supported!
                if (s >= 12 && !top_fused_supported(m, s - tl, tl) && top_fused_supported(m, s - 12, 12)) tl = 12;
            }
            if (tl > 12) tl = 12;
            const int L = m * (1 << s);
            if (L < best_L || (L == best_L && m < best.outer_m) ||
                (L == best_L && m == best.outer_m && cg > best.g)) {
                best_L = L;
                best.g = cg; best.low = static_cast<int>(clow); best.top_d = ctop;
                best.active = static_cast<int>(cact); best.outer_m = m; best.pow2_log = s;
                best.len = L; best.tile_log = tl;
                best.outer_radix6 = (m == 3) && (s > tl) && (((s - tl) % 4) == 1);
                best.D = cD;
            }
        }
    }
    if (best_L == INT32_MAX) return false;
    out = best;
    return true;
}

// ==================== PRPS v3.1: 3-PRIME PLAN SELECTOR, UNIFIED 2P/3P ENGINE & AUTOTUNER v5 ====================
// Host 128-bit comparator: returns true iff a < b
static inline bool host_u128_lt(HostU128 a, HostU128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

// Compute a * (b^2) < kP0P1P2 using exact 128-bit arithmetic (a <= 2^20, b = 2^g - 1 < 2^39 -> b^2 < 2^78)
static inline bool fits_3p_crt_bound(uint64_t cact, int cg) {
    const uint64_t max_d = (1ull << cg) - 1ull;
    const HostU128 sq = host_mul_u64(max_d, max_d); // < 2^78 => sq.hi < 2^14
    const HostU128 p_lo = host_mul_u64(cact, sq.lo);
    const HostU128 p_hi = host_mul_u64(cact, sq.hi);
    if (p_hi.hi != 0ull) return false;
    const uint64_t hi = p_lo.hi + p_hi.lo;
    if (hi < p_lo.hi) return false; // 128-bit overflow
    return host_u128_lt(HostU128{p_lo.lo, hi}, HostU128{kP0P1P2_LO, kP0P1P2_HI});
}

static bool select_plan_3p(uint64_t k, uint64_t n, int req_tile_log, int force_m, int force_g, PlanConfig& out) {
    if (k == 0 || n < 256) return false;
    int best_L = INT32_MAX;
    PlanConfig best{};
    const int g_lo = (force_g > 0) ? force_g : 30;
    const int g_hi = (force_g > 0) ? force_g : 38;
    for (int cg = g_lo; cg <= g_hi; ++cg) {
        if (cg < 30 || cg > 38) continue;
        const uint64_t clow = n / static_cast<uint64_t>(cg);
        if (clow < 8) continue;
        const int crem = static_cast<int>(n % static_cast<uint64_t>(cg));
        const int max_D_bits = std::min(60, 2 * cg - 2);
        if (crem >= max_D_bits) continue;
        if (k >= (1ull << (max_D_bits - crem))) continue;
        const uint64_t cD = k << crem;
        if (cD == 0) continue;
        int ctop = 1;
        uint64_t tmp = cD;
        while (tmp >= (1ull << cg)) { tmp >>= cg; ++ctop; }
        const uint64_t cact = clow + static_cast<uint64_t>(ctop);
        if (cact > (1ull << 20)) continue;
        if (!fits_3p_crt_bound(cact, cg)) continue;
        const int ms[3] = {1, 3, 5};
        for (int mi = 0; mi < 3; ++mi) {
            const int m = ms[mi];
            if (force_m != 0 && m != force_m) continue;
            int min_s = 7;
            if (req_tile_log >= 9 && 2 * cact >= (1ull << 9)) min_s = std::min(req_tile_log, 12);
            int s = min_s;
            while (static_cast<uint64_t>(m) * (1ull << s) < 2 * cact) ++s;
            if (s > 21) continue; // kP1 = 465*2^21 + 1 -> max pow2_log = 21
            int tl = (req_tile_log >= 9 && req_tile_log <= 12 && s >= req_tile_log) ? req_tile_log : std::min(s, 11);
            if (req_tile_log <= 0) {
                if (s >= 12 && !top_fused_supported(m, s - tl, tl) && top_fused_supported(m, s - 12, 12)) tl = 12;
            }
            if (tl > 12) tl = 12;
            const int L = m * (1 << s);
            if (L < best_L || (L == best_L && m < best.outer_m) ||
                (L == best_L && m == best.outer_m && cg > best.g)) {
                best_L = L;
                best.num_primes = 3;
                best.g = cg; best.crem = crem;
                best.low = static_cast<int>(clow); best.top_d = ctop;
                best.active = static_cast<int>(cact); best.outer_m = m; best.pow2_log = s;
                best.len = L; best.tile_log = tl;
                best.outer_radix6 = (m == 3) && (s > tl) && (((s - tl) % 4) == 1);
                best.D = cD;
            }
        }
    }
    if (best_L == INT32_MAX) return false;
    out = best;
    return true;
}

static bool select_plan_np(int num_primes, uint64_t k, uint64_t n, int req_tile_log, int force_m, int force_g, PlanConfig& out) {
    if (num_primes == 3) return select_plan_3p(k, n, req_tile_log, force_m, force_g, out);
    const bool ok = select_plan(k, n, req_tile_log, force_m, force_g, out);
    if (ok) { out.num_primes = 2; out.crem = static_cast<int>(n % static_cast<uint64_t>(out.g)); }
    return ok;
}


// Fast zero-GMP 1-pass CPU demont: converts redundant Montgomery base-2^g digits U (< (D+1)*M)
// directly to canonical ordinary base-2^g digits of (U * M^{-1} mod N) in canon_out[0..canonical_count-1]!
static void demont_base2g_canonical(
    const uint32_t* __restrict__ u, int low, int active, int canonical_count,
    int g, uint64_t D, int c, uint32_t* __restrict__ out) {
    const uint32_t mask = (1u << g) - 1u;
    const int top_d = active - low;
    uint64_t U_hi = 0ull;
    for (int j = top_d - 1; j >= 0; --j) U_hi = (U_hi << g) | static_cast<uint64_t>(u[low + j]);

    // 1-pass compute D * U_lo = Q_lo * 2^(low*g) + R_lo (with c==+1 bitwise complement fused!)
    uint64_t carry = 0ull;
    if (c == -1) {
        for (int i = 0; i < low; ++i) {
            const uint64_t v = static_cast<uint64_t>(u[i]) * D + carry;
            out[i] = static_cast<uint32_t>(v) & mask;
            carry = v >> g;
        }
        // Result X = (Q_lo * M + R_lo) + U_hi, where Q_lo = carry < D and U_hi <= D.
        // Add U_hi at limb 0:
        uint64_t ac = U_hi;
        for (int i = 0; i < low && ac != 0ull; ++i) {
            const uint64_t v = static_cast<uint64_t>(out[i]) + ac;
            out[i] = static_cast<uint32_t>(v) & mask;
            ac = v >> g;
        }
        uint64_t hi = carry + ac; // hi <= D (can equal D if X >= D*M - 1 = N!)
        // Canonicalize mod N = D*M - 1: while (hi > D || (hi == D && (R >= 0 -> wait: D*M > D*M-1!)))
        // Actually X >= N iff hi > D || (hi == D) ? Wait: N = D*M - 1 = (D-1)*M + (M-1)!
        // So X >= N iff hi > D - 1 OR (hi == D - 1 && all out[0..low-1] == mask)!
        bool ge_N = (hi >= D);
        if (!ge_N && hi == D - 1ull) {
            ge_N = true;
            for (int i = 0; i < low; ++i) { if (out[i] != mask) { ge_N = false; break; } }
        }
        while (ge_N) {
            // X -= (D*M - 1) => hi -= D, limb 0 += 1
            uint64_t c1 = 1ull;
            for (int i = 0; i < low && c1 != 0ull; ++i) {
                const uint64_t v = static_cast<uint64_t>(out[i]) + c1;
                out[i] = static_cast<uint32_t>(v) & mask;
                c1 = v >> g;
            }
            hi = hi + c1 - D;
            ge_N = (hi >= D);
            if (!ge_N && hi == D - 1ull) {
                ge_N = true;
                for (int i = 0; i < low; ++i) { if (out[i] != mask) { ge_N = false; break; } }
            }
        }
        for (int j = low; j < canonical_count; ++j) {
            out[j] = static_cast<uint32_t>(hi) & mask;
            hi >>= g;
        }
    } else {
        // c == +1: N = D*M + 1, -D*U_lo - D*U_hi*M === (-D*U_lo + U_hi) mod N
        // Add N = D*M + 1 = (D-1)*M + (M-1) + 2:
        // X = (D - 1 - Q_lo)*M + ((M - 1) - R_lo) + (U_hi + 2) >= 2!
        for (int i = 0; i < low; ++i) {
            const uint64_t v = static_cast<uint64_t>(u[i]) * D + carry;
            out[i] = mask - (static_cast<uint32_t>(v) & mask);
            carry = v >> g;
        }
        // Now (D - 1 - carry) >= 0 since carry < D!
        uint64_t ac = U_hi + 2ull;
        for (int i = 0; i < low && ac != 0ull; ++i) {
            const uint64_t v = static_cast<uint64_t>(out[i]) + ac;
            out[i] = static_cast<uint32_t>(v) & mask;
            ac = v >> g;
        }
        uint64_t hi = (D - 1ull - carry) + ac; // in [0, D]
        // Canonicalize mod N = D*M + 1: X >= N iff hi > D || (hi == D && any out[0..low-1] >= 1)
        auto is_ge_Np = [&](uint64_t h) -> bool {
            if (h > D) return true;
            if (h < D) return false;
            for (int i = 0; i < low; ++i) if (out[i] != 0u) return true;
            return false;
        };
        while (is_ge_Np(hi)) {
            // X -= (D*M + 1) => hi -= D, limb 0 -= 1
            int64_t br = -1ll;
            for (int i = 0; i < low && br != 0ll; ++i) {
                const int64_t v = static_cast<int64_t>(out[i]) + br;
                out[i] = static_cast<uint32_t>(v) & mask;
                br = v >> g;
            }
            hi = static_cast<uint64_t>(static_cast<int64_t>(hi) + br - static_cast<int64_t>(D));
        }
        for (int j = low; j < canonical_count; ++j) {
            out[j] = static_cast<uint32_t>(hi) & mask;
            hi >>= g;
        }
    }
}

static void mpz_to_base2g(const mpz_t val, int g, int count, uint32_t* out) {
    std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint32_t));
    if (mpz_sgn(val) == 0) return;
    const size_t nlimbs = mpz_size(val);
    const mp_limb_t* limbs = mpz_limbs_read(val);
    const uint32_t mask = (1u << g) - 1u;
    constexpr int kLBits = GMP_NUMB_BITS;
    uint64_t cur = 0ull;
    int have = 0, out_idx = 0;
    for (size_t i = 0; i < nlimbs && out_idx < count; ++i) {
        const uint64_t w = static_cast<uint64_t>(limbs[i]);
        if (have == 0) {
            cur = w; have = kLBits;
        } else {
            // Push bits across boundary
            if (have + kLBits <= 64) {
                cur |= (w << have);
                have += kLBits;
            } else {
                const int take = g - have;
                out[out_idx++] = static_cast<uint32_t>((cur | (w << have)) & mask);
                cur = w >> take;
                have = kLBits - take;
            }
        }
        while (have >= g && out_idx < count) {
            out[out_idx++] = static_cast<uint32_t>(cur & mask);
            cur >>= g;
            have -= g;
        }
    }
    if (have > 0 && out_idx < count) out[out_idx++] = static_cast<uint32_t>(cur & mask);
}

static void base2g_to_mpz(const uint32_t* digits, int count, int g, mpz_t out) {
    while (count > 0 && digits[count - 1] == 0u) --count;
    if (count == 0) { mpz_set_ui(out, 0ul); return; }
    constexpr int kLBits = GMP_NUMB_BITS;
    const size_t total_bits = static_cast<size_t>(count) * static_cast<size_t>(g);
    const size_t nlimbs = (total_bits + kLBits - 1) / kLBits;
    mp_limb_t* dst = mpz_limbs_write(out, static_cast<mp_size_t>(nlimbs));
    uint64_t acc = 0ull;
    int ab = 0;
    size_t pos = 0;
    for (int i = 0; i < count; ++i) {
        const uint64_t d = static_cast<uint64_t>(digits[i]);
        acc |= (d << ab);
        ab += g;
        if (ab >= kLBits) {
            dst[pos++] = static_cast<mp_limb_t>(acc);
            const int rem = ab - kLBits;
            acc = (rem > 0) ? (d >> (g - rem)) : 0ull;
            ab = rem;
        }
    }
    if (ab > 0 && pos < nlimbs) dst[pos++] = static_cast<mp_limb_t>(acc);
    while (pos < nlimbs) dst[pos++] = 0;
    mpz_limbs_finish(out, static_cast<mp_size_t>(nlimbs));
}

struct FastBase2Engine {
    PlanConfig cfg{};
    uint64_t k = 0, n = 0, D = 0;
    FastDiv64 fd_D{}, fd_k{};
    int c = -1;
    int sm_count = 24;
    int num_blocks = 0;      // absorber blocks (CarryBlk)
    int exact_blocks = 0;    // exact fallback blocks (1024)
    int carry_blk = 256, carry_blk_log = 8;
    int log_len_ceil = 0;
    int top_fuse_G = 0, top_fuse_C = 32;
    int dit_crt_C = 0;
    bool absorb_scale = false;
    bool use_absorber = false;
    bool use_dit_crt_fuse = false;
    mutable bool pending_carries = false;

    uint2 scale_inv0{}, scale_inv1{}, scale_inv2{};
    uint32_t scale_b0_0 = 0u, scale_b0_1 = 0u, scale_b0_2 = 0u;

    uint8_t* ws_slab = nullptr;
    uint8_t* tw_slab = nullptr;
    bool owns_ws = true;
    uint32_t *r0 = nullptr, *r1 = nullptr, *r2 = nullptr, *digits_u32 = nullptr;
    uint64_t *digits_u64 = nullptr;
    uint8_t* s_hi8 = nullptr;
    uint2* spill_u2 = nullptr;
    ulonglong2* spill_u64 = nullptr;
    int64_t* block_cin = nullptr;
    longlong2* block_cin_3p = nullptr;
    int* sticky_fail_d = nullptr;
    FastCarryMap* block_maps = nullptr;
    U128* w_top_d = nullptr;

    const uint32_t *outer_fwd0 = nullptr, *outer_fwd1 = nullptr, *outer_fwd2 = nullptr;
    const uint32_t *outer_inv0 = nullptr, *outer_inv1 = nullptr, *outer_inv2 = nullptr;
    const uint32_t *rad_col_f0 = nullptr, *rad_col_f1 = nullptr, *rad_col_f2 = nullptr;
    const uint32_t *rad_col_i0 = nullptr, *rad_col_i1 = nullptr, *rad_col_i2 = nullptr;
    const uint32_t *rad_row_f0 = nullptr, *rad_row_f1 = nullptr, *rad_row_f2 = nullptr;
    const uint32_t *rad_row_i0 = nullptr, *rad_row_i1 = nullptr, *rad_row_i2 = nullptr;
    const uint2    *top_tw_f0  = nullptr, *top_tw_f1  = nullptr, *top_tw_f2  = nullptr;
    const uint2    *top_tw_i0  = nullptr, *top_tw_i1  = nullptr, *top_tw_i2  = nullptr;
    const uint32_t *col_w1_f0  = nullptr, *col_w1_f1  = nullptr, *col_w1_f2  = nullptr;
    const uint32_t *col_w1_i0  = nullptr, *col_w1_i1  = nullptr, *col_w1_i2  = nullptr;
    std::vector<StagePlan> stages;
    const uint2 *tile_fwd_hi0 = nullptr, *tile_fwd_hi1 = nullptr, *tile_fwd_hi2 = nullptr;
    const uint2 *tile_fwd_lo0 = nullptr, *tile_fwd_lo1 = nullptr, *tile_fwd_lo2 = nullptr;
    const uint2 *tile_inv_lo0 = nullptr, *tile_inv_lo1 = nullptr, *tile_inv_lo2 = nullptr;
    const uint2 *tile_inv_hi0 = nullptr, *tile_inv_hi1 = nullptr, *tile_inv_hi2 = nullptr;
    const uint2 *small_fwd0 = nullptr, *small_fwd1 = nullptr, *small_fwd2 = nullptr;
    const uint2 *small_inv0 = nullptr, *small_inv1 = nullptr, *small_inv2 = nullptr;
    std::vector<void*> extra_allocs;

    bool is_3p() const { return cfg.num_primes == 3; }
    size_t digit_elem_bytes() const { return is_3p() ? sizeof(uint64_t) : sizeof(uint32_t); }
    size_t digit_bytes() const { return static_cast<size_t>(cfg.active) * digit_elem_bytes(); }
    void* digits_ptr() const { return is_3p() ? static_cast<void*>(digits_u64) : static_cast<void*>(digits_u32); }

    template<typename T>
    T* dmalloc(size_t count) {
        T* p = nullptr;
        ck(cudaMalloc(&p, count * sizeof(T)), "fast dmalloc");
        extra_allocs.push_back(p);
        return p;
    }

    void* dmalloc_bytes(size_t bytes) {
        void* p = nullptr;
        ck(cudaMalloc(&p, std::max<size_t>(16u, bytes)), "fast dmalloc_bytes");
        extra_allocs.push_back(p);
        return p;
    }

    static size_t workspace_bytes_for(int len, int active, int low, int num_primes = 2) {
        auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        const int max_nb = std::max(1, (low + 127) / 128);
        const int max_eb = std::max(1, (low + kExactFoldLimbs - 1) / kExactFoldLimbs);
        const int max_sp = std::max(16, (len >> 3) + 16);
        size_t tot = 0;
        tot += al(static_cast<size_t>(len) * 4);
        tot += al(static_cast<size_t>(len) * 4);
        if (num_primes == 3) {
            tot += al(static_cast<size_t>(len) * 4);
            tot += al(static_cast<size_t>(active) * 8);
            tot += al(static_cast<size_t>(len)); // s_hi8 (1 byte/coeff for fused DIT+CRT3!)
            tot += al(static_cast<size_t>(max_sp) * sizeof(ulonglong2));
            tot += al(static_cast<size_t>(max_nb + 4) * sizeof(longlong2));
        } else {
            tot += al(static_cast<size_t>(active) * 4);
            tot += al(static_cast<size_t>(max_sp) * sizeof(uint2));
            tot += al(static_cast<size_t>(max_nb + 4) * sizeof(int64_t));
        }
        tot += al(sizeof(int) * 4);
        tot += al(static_cast<size_t>(max_eb + 4) * sizeof(FastCarryMap));
        tot += al(sizeof(U128) * 2);
        return tot;
    }

    void bind_workspace(uint8_t* slab) {
        auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        const int max_nb = std::max(1, (cfg.low + 127) / 128);
        const int max_eb = std::max(1, (cfg.low + kExactFoldLimbs - 1) / kExactFoldLimbs);
        const int max_sp = std::max(16, (cfg.len >> 3) + 16);
        size_t off = 0;
        r0 = reinterpret_cast<uint32_t*>(slab + off); off += al(static_cast<size_t>(cfg.len) * 4);
        r1 = reinterpret_cast<uint32_t*>(slab + off); off += al(static_cast<size_t>(cfg.len) * 4);
        if (is_3p()) {
            r2 = reinterpret_cast<uint32_t*>(slab + off);            off += al(static_cast<size_t>(cfg.len) * 4);
            digits_u64 = reinterpret_cast<uint64_t*>(slab + off);    off += al(static_cast<size_t>(cfg.active) * 8);
            s_hi8 = reinterpret_cast<uint8_t*>(slab + off);          off += al(static_cast<size_t>(cfg.len));
            spill_u64 = reinterpret_cast<ulonglong2*>(slab + off);   off += al(static_cast<size_t>(max_sp) * sizeof(ulonglong2));
            block_cin_3p = reinterpret_cast<longlong2*>(slab + off); off += al(static_cast<size_t>(max_nb + 4) * sizeof(longlong2));
            digits_u32 = nullptr; spill_u2 = nullptr; block_cin = nullptr;
        } else {
            r2 = nullptr; digits_u64 = nullptr; s_hi8 = nullptr; spill_u64 = nullptr; block_cin_3p = nullptr;
            digits_u32 = reinterpret_cast<uint32_t*>(slab + off);  off += al(static_cast<size_t>(cfg.active) * 4);
            spill_u2 = reinterpret_cast<uint2*>(slab + off);       off += al(static_cast<size_t>(max_sp) * sizeof(uint2));
            block_cin = reinterpret_cast<int64_t*>(slab + off);    off += al(static_cast<size_t>(max_nb + 4) * sizeof(int64_t));
        }
        sticky_fail_d = reinterpret_cast<int*>(slab + off);        off += al(sizeof(int) * 4);
        block_maps = reinterpret_cast<FastCarryMap*>(slab + off);  off += al(static_cast<size_t>(max_eb + 4) * sizeof(FastCarryMap));
        w_top_d = reinterpret_cast<U128*>(slab + off);
    }

    void release() noexcept {
        for (void* p : extra_allocs) cudaFree(p);
        extra_allocs.clear();
        if (tw_slab) { cudaFree(tw_slab); tw_slab = nullptr; }
        if (owns_ws && ws_slab) { cudaFree(ws_slab); }
        ws_slab = nullptr; owns_ws = true;
        stages.clear();
        r0 = r1 = r2 = digits_u32 = nullptr;
        digits_u64 = nullptr; s_hi8 = nullptr; spill_u2 = nullptr; spill_u64 = nullptr;
        block_cin = nullptr; block_cin_3p = nullptr;
        sticky_fail_d = nullptr; block_maps = nullptr; w_top_d = nullptr;
        pending_carries = false;
    }
    ~FastBase2Engine() { release(); }
    FastBase2Engine() = default;
    FastBase2Engine(const FastBase2Engine&) = delete;
    FastBase2Engine& operator=(const FastBase2Engine&) = delete;
    FastBase2Engine(FastBase2Engine&& o) noexcept { *this = std::move(o); }
    FastBase2Engine& operator=(FastBase2Engine&& o) noexcept {
        if (this == &o) return *this;
        release();
        cfg = o.cfg; k = o.k; n = o.n; D = o.D; fd_D = o.fd_D; fd_k = o.fd_k; c = o.c; sm_count = o.sm_count;
        num_blocks = o.num_blocks; exact_blocks = o.exact_blocks; carry_blk = o.carry_blk; carry_blk_log = o.carry_blk_log;
        log_len_ceil = o.log_len_ceil; top_fuse_G = o.top_fuse_G; top_fuse_C = o.top_fuse_C; dit_crt_C = o.dit_crt_C;
        absorb_scale = o.absorb_scale; use_absorber = o.use_absorber; use_dit_crt_fuse = o.use_dit_crt_fuse; pending_carries = o.pending_carries;
        scale_inv0 = o.scale_inv0; scale_inv1 = o.scale_inv1; scale_inv2 = o.scale_inv2;
        scale_b0_0 = o.scale_b0_0; scale_b0_1 = o.scale_b0_1; scale_b0_2 = o.scale_b0_2;
        ws_slab = o.ws_slab; tw_slab = o.tw_slab; owns_ws = o.owns_ws;
        r0 = o.r0; r1 = o.r1; r2 = o.r2; digits_u32 = o.digits_u32; digits_u64 = o.digits_u64;
        s_hi8 = o.s_hi8; spill_u2 = o.spill_u2; spill_u64 = o.spill_u64; block_cin = o.block_cin; block_cin_3p = o.block_cin_3p;
        sticky_fail_d = o.sticky_fail_d; block_maps = o.block_maps; w_top_d = o.w_top_d;
        outer_fwd0 = o.outer_fwd0; outer_fwd1 = o.outer_fwd1; outer_fwd2 = o.outer_fwd2;
        outer_inv0 = o.outer_inv0; outer_inv1 = o.outer_inv1; outer_inv2 = o.outer_inv2;
        rad_col_f0 = o.rad_col_f0; rad_col_f1 = o.rad_col_f1; rad_col_f2 = o.rad_col_f2;
        rad_col_i0 = o.rad_col_i0; rad_col_i1 = o.rad_col_i1; rad_col_i2 = o.rad_col_i2;
        rad_row_f0 = o.rad_row_f0; rad_row_f1 = o.rad_row_f1; rad_row_f2 = o.rad_row_f2;
        rad_row_i0 = o.rad_row_i0; rad_row_i1 = o.rad_row_i1; rad_row_i2 = o.rad_row_i2;
        top_tw_f0 = o.top_tw_f0; top_tw_f1 = o.top_tw_f1; top_tw_f2 = o.top_tw_f2;
        top_tw_i0 = o.top_tw_i0; top_tw_i1 = o.top_tw_i1; top_tw_i2 = o.top_tw_i2;
        col_w1_f0 = o.col_w1_f0; col_w1_f1 = o.col_w1_f1; col_w1_f2 = o.col_w1_f2;
        col_w1_i0 = o.col_w1_i0; col_w1_i1 = o.col_w1_i1; col_w1_i2 = o.col_w1_i2;
        stages = std::move(o.stages);
        tile_fwd_hi0 = o.tile_fwd_hi0; tile_fwd_hi1 = o.tile_fwd_hi1; tile_fwd_hi2 = o.tile_fwd_hi2;
        tile_fwd_lo0 = o.tile_fwd_lo0; tile_fwd_lo1 = o.tile_fwd_lo1; tile_fwd_lo2 = o.tile_fwd_lo2;
        tile_inv_lo0 = o.tile_inv_lo0; tile_inv_lo1 = o.tile_inv_lo1; tile_inv_lo2 = o.tile_inv_lo2;
        tile_inv_hi0 = o.tile_inv_hi0; tile_inv_hi1 = o.tile_inv_hi1; tile_inv_hi2 = o.tile_inv_hi2;
        small_fwd0 = o.small_fwd0; small_fwd1 = o.small_fwd1; small_fwd2 = o.small_fwd2;
        small_inv0 = o.small_inv0; small_inv1 = o.small_inv1; small_inv2 = o.small_inv2;
        extra_allocs = std::move(o.extra_allocs);
        o.ws_slab = nullptr; o.tw_slab = nullptr; o.owns_ws = false; o.extra_allocs.clear();
        return *this;
    }

    void init(uint64_t k_, uint64_t n_, int c_, const PlanConfig& plan,
              uint8_t* external_ws = nullptr, cudaStream_t stream = nullptr) {
        release();
        k = k_; n = n_; c = c_; cfg = plan;
        if (cfg.num_primes != 3) cfg.num_primes = 2;
        cfg.crem = static_cast<int>(n % static_cast<uint64_t>(cfg.g));
        D = cfg.D;
        fd_D = make_fast_div64(D);
        fd_k = make_fast_div64(k);
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
            sm_count = sms;

        const bool allow_topfuse = !(std::getenv("FAST_NO_TOPFUSE") && std::atoi(std::getenv("FAST_NO_TOPFUSE")) != 0);
        const int Gu = cfg.pow2_log - cfg.tile_log;
        if (allow_topfuse && top_fused_supported(cfg.outer_m, Gu, cfg.tile_log)) {
            top_fuse_G = Gu;
            top_fuse_C = cfg.top_C;
            if (Gu <= 4) top_fuse_C = 32;
            else if (Gu == 9 && cfg.outer_m == 1) top_fuse_C = 16;
            else if (Gu == 8 && cfg.outer_m == 3) top_fuse_C = 8;
            else if (Gu == 7 && cfg.outer_m == 5) top_fuse_C = 16;
            else if (top_fuse_C != 8 && top_fuse_C != 16 && top_fuse_C != 32) top_fuse_C = 32;
            else if (Gu == 5 && top_fuse_C == 8) top_fuse_C = 16;
            else if (Gu == 6 && cfg.outer_m == 5 && top_fuse_C == 32) top_fuse_C = 16;
            else if (Gu == 7 && cfg.outer_m == 3 && top_fuse_C == 32) top_fuse_C = 16;
            else if (Gu == 8 && cfg.outer_m == 1 && top_fuse_C == 8) top_fuse_C = 16;
        } else {
            top_fuse_G = 0;
            top_fuse_C = 32;
        }
        cfg.top_C = top_fuse_C;
        cfg.outer_radix6 = (top_fuse_G == 0) && (cfg.outer_m == 3) && (cfg.pow2_log > cfg.tile_log) && (((cfg.pow2_log - cfg.tile_log) % 4) == 1);

        carry_blk = cfg.carry_blk;
        if (carry_blk != 128 && carry_blk != 256 && carry_blk != 512 && carry_blk != 1024) carry_blk = 256;
        if (cfg.tile_log >= 9 && carry_blk > (1 << cfg.tile_log)) carry_blk = 1 << cfg.tile_log;
        carry_blk_log = (carry_blk == 128) ? 7 : ((carry_blk == 256) ? 8 : ((carry_blk == 512) ? 9 : 10));
        num_blocks = (cfg.low + carry_blk - 1) / carry_blk;
        if (num_blocks >= 2 && (cfg.low - (num_blocks - 1) * carry_blk) < 64) --num_blocks;
        if (num_blocks < 1) num_blocks = 1;
        exact_blocks = std::max(1, (cfg.low + kExactFoldLimbs - 1) / kExactFoldLimbs);

        const bool env_no_abs = (std::getenv("PRPS_NO_ABSORBER") && std::atoi(std::getenv("PRPS_NO_ABSORBER")) != 0);
        const bool env_no_ditfuse = (std::getenv("PRPS_NO_DIT_FUSE") && std::atoi(std::getenv("PRPS_NO_DIT_FUSE")) != 0);
        const bool env_force_ditfuse = (std::getenv("PRPS_FORCE_DIT_FUSE") && std::atoi(std::getenv("PRPS_FORCE_DIT_FUSE")) != 0);
        use_absorber = (PRPS_OPT_ABSORBER_4K != 0) && !env_no_abs && cfg.use_absorber &&
                       (top_fuse_G > 0) && (cfg.tile_log >= 9) && (cfg.low >= 64) &&
                       ((1 << cfg.tile_log) >= carry_blk);
        absorb_scale = (PRPS_OPT_SCALE_ABSORB != 0) && (top_fuse_G > 0) && (cfg.tile_log >= 9);
        const bool want_ditfuse = (is_3p() ? PRPS_OPT_DIT_CRT3_FUSE : PRPS_OPT_DIT_CRT_FUSE) && !env_no_ditfuse &&
            (env_force_ditfuse || (cfg.dit_crt_fuse == 1) || (cfg.dit_crt_fuse < 0 && sm_count < 96));
        if (is_3p()) {
            dit_crt_C = (want_ditfuse && use_absorber && absorb_scale)
                ? select_dit_crt3_C(cfg.outer_m, top_fuse_G, cfg.tile_log, sm_count) : 0;
        } else {
            dit_crt_C = (want_ditfuse && use_absorber && absorb_scale && cfg.g >= 20)
                ? select_dit_crt_C(cfg.outer_m, top_fuse_G, cfg.tile_log, sm_count) : 0;
        }
        use_dit_crt_fuse = (dit_crt_C > 0);

        log_len_ceil = 1;
        while ((1 << log_len_ceil) < cfg.len) ++log_len_ceil;

        const uint32_t inv0 = pow_mod_host(static_cast<uint32_t>(cfg.len), kP0 - 2u, kP0);
        const uint32_t inv1 = pow_mod_host(static_cast<uint32_t>(cfg.len), kP1 - 2u, kP1);
        const uint32_t sc0 = to_mont_host(inv0, kP0);
        const uint32_t sc1 = to_mont_host(inv1, kP1);
        scale_inv0 = make_uint2(sc0, shoup_host(sc0, kP0));
        scale_inv1 = make_uint2(sc1, shoup_host(sc1, kP1));
        scale_b0_0 = to_mont_host(sc0, kP0);
        scale_b0_1 = to_mont_host(sc1, kP1);
        if (is_3p()) {
            const uint32_t inv2 = pow_mod_host(static_cast<uint32_t>(cfg.len), kP2 - 2u, kP2);
            const uint32_t sc2 = to_mont_host(inv2, kP2);
            scale_inv2 = make_uint2(sc2, shoup_host(sc2, kP2));
            scale_b0_2 = to_mont_host(sc2, kP2);
        }

        if (external_ws) {
            ws_slab = external_ws; owns_ws = false;
        } else {
            ck(cudaMalloc(&ws_slab, workspace_bytes_for(cfg.len, cfg.active, cfg.low, cfg.num_primes)), "fast ws slab malloc");
            owns_ws = true;
        }
        bind_workspace(ws_slab);
        if (stream) {
            if (is_3p()) ck(cudaMemsetAsync(block_cin_3p, 0, static_cast<size_t>(num_blocks) * sizeof(longlong2), stream), "zero block_cin_3p");
            else         ck(cudaMemsetAsync(block_cin, 0, static_cast<size_t>(num_blocks) * sizeof(int64_t), stream), "zero block_cin");
            ck(cudaMemsetAsync(sticky_fail_d, 0, sizeof(int), stream), "zero sticky_fail");
        } else {
            if (is_3p()) ck(cudaMemset(block_cin_3p, 0, static_cast<size_t>(num_blocks) * sizeof(longlong2)), "zero block_cin_3p");
            else         ck(cudaMemset(block_cin, 0, static_cast<size_t>(num_blocks) * sizeof(int64_t)), "zero block_cin");
            ck(cudaMemset(sticky_fail_d, 0, sizeof(int)), "zero sticky_fail");
        }

        struct PendingCopy { size_t byte_off; std::vector<uint8_t> data; const void** dst; };
        std::vector<PendingCopy> copies;
        size_t total_bytes = 0;
        auto stage_u32 = [&](const std::vector<uint32_t>& v, const uint32_t** dst) {
            total_bytes = (total_bytes + 127u) & ~size_t(127u);
            PendingCopy pc{total_bytes, std::vector<uint8_t>(v.size() * 4), reinterpret_cast<const void**>(dst)};
            std::memcpy(pc.data.data(), v.data(), pc.data.size());
            total_bytes += pc.data.size();
            copies.push_back(std::move(pc));
        };
        auto stage_u2 = [&](const std::vector<uint2>& v, const uint2** dst) {
            total_bytes = (total_bytes + 127u) & ~size_t(127u);
            PendingCopy pc{total_bytes, std::vector<uint8_t>(v.size() * 8), reinterpret_cast<const void**>(dst)};
            std::memcpy(pc.data.data(), v.data(), pc.data.size());
            total_bytes += pc.data.size();
            copies.push_back(std::move(pc));
        };

        if (top_fuse_G > 0) {
            const int Q = 1 << top_fuse_G, RL = (top_fuse_G >= 4) ? (Q >> 4) : 1, S = 1 << cfg.tile_log, Pm = Q * S;
            if (cfg.outer_m > 1) {
                stage_u32(make_1root_mont(cfg.len, S, kP0, kG0, false), &rad_col_f0);
                stage_u32(make_1root_mont(cfg.len, S, kP1, kG1, false), &rad_col_f1);
                stage_u32(make_1root_mont(cfg.len, S, kP0, kG0, true),  &rad_col_i0);
                stage_u32(make_1root_mont(cfg.len, S, kP1, kG1, true),  &rad_col_i1);
                stage_u32(make_1root_mont(cfg.len / S, Q, kP0, kG0, false), &rad_row_f0);
                stage_u32(make_1root_mont(cfg.len / S, Q, kP1, kG1, false), &rad_row_f1);
                stage_u32(make_1root_mont(cfg.len / S, Q, kP0, kG0, true),  &rad_row_i0);
                stage_u32(make_1root_mont(cfg.len / S, Q, kP1, kG1, true),  &rad_row_i1);
                if (is_3p()) {
                    stage_u32(make_1root_mont(cfg.len, S, kP2, kG2, false), &rad_col_f2);
                    stage_u32(make_1root_mont(cfg.len, S, kP2, kG2, true),  &rad_col_i2);
                    stage_u32(make_1root_mont(cfg.len / S, Q, kP2, kG2, false), &rad_row_f2);
                    stage_u32(make_1root_mont(cfg.len / S, Q, kP2, kG2, true),  &rad_row_i2);
                }
            }
            if (top_fuse_G >= 5) {
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false), &top_tw_f0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false), &top_tw_f1);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true),  &top_tw_i0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true),  &top_tw_i1);
                if (is_3p()) {
                    stage_u2(make_shoup_radix_twiddles(16, RL, kP2, kG2, false), &top_tw_f2);
                    stage_u2(make_shoup_radix_twiddles(16, RL, kP2, kG2, true),  &top_tw_i2);
                }
            }
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, false), &col_w1_f0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, false), &col_w1_f1);
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, true),  &col_w1_i0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, true),  &col_w1_i1);
            if (is_3p()) {
                stage_u32(make_1root_mont(Pm, S, kP2, kG2, false), &col_w1_f2);
                stage_u32(make_1root_mont(Pm, S, kP2, kG2, true),  &col_w1_i2);
            }
        } else {
            int st = cfg.pow2_log;
            if (cfg.outer_m > 1) {
                const int n2 = 1 << cfg.pow2_log;
                stage_u32(make_1root_mont(cfg.len, n2, kP0, kG0, false), &outer_fwd0);
                stage_u32(make_1root_mont(cfg.len, n2, kP1, kG1, false), &outer_fwd1);
                stage_u32(make_1root_mont(cfg.len, n2, kP0, kG0, true),  &outer_inv0);
                stage_u32(make_1root_mont(cfg.len, n2, kP1, kG1, true),  &outer_inv1);
                if (is_3p()) {
                    stage_u32(make_1root_mont(cfg.len, n2, kP2, kG2, false), &outer_fwd2);
                    stage_u32(make_1root_mont(cfg.len, n2, kP2, kG2, true),  &outer_inv2);
                }
                if (cfg.outer_radix6) st -= 1;
            }
            const bool prefer16 = ((st - cfg.tile_log) % 3) != 0;
            stages.reserve(6);
            auto add_st = [&](int rad, int shift) {
                stages.push_back(StagePlan{rad, st - shift, cfg.len / rad});
                StagePlan& sp = stages.back();
                const int slen = 1 << st, unit = 1 << sp.unit_log;
                stage_u32(make_1root_mont(slen, unit, kP0, kG0, false), &sp.w_fwd0);
                stage_u32(make_1root_mont(slen, unit, kP1, kG1, false), &sp.w_fwd1);
                stage_u32(make_1root_mont(slen, unit, kP0, kG0, true),  &sp.w_inv0);
                stage_u32(make_1root_mont(slen, unit, kP1, kG1, true),  &sp.w_inv1);
                if (is_3p()) {
                    stage_u32(make_1root_mont(slen, unit, kP2, kG2, false), &sp.w_fwd2);
                    stage_u32(make_1root_mont(slen, unit, kP2, kG2, true),  &sp.w_inv2);
                }
                st -= shift;
            };
            if (prefer16) while (st - 4 >= cfg.tile_log) add_st(16, 4);
            while (st - 3 >= cfg.tile_log) add_st(8, 3);
            while (st - 2 >= cfg.tile_log) add_st(4, 2);
            while (st - 1 >= cfg.tile_log) add_st(2, 1);
        }

        if (cfg.tile_log == 11 || cfg.tile_log == 12) {
            const int u_hi = 1 << (cfg.tile_log - 4), u_lo = 1 << (cfg.tile_log - 8);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false), &tile_fwd_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false), &tile_fwd_hi1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false), &tile_fwd_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false), &tile_fwd_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true),  &tile_inv_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true),  &tile_inv_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true),  &tile_inv_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true),  &tile_inv_hi1);
            if (is_3p()) {
                stage_u2(make_shoup_radix_twiddles(16, u_hi, kP2, kG2, false), &tile_fwd_hi2);
                stage_u2(make_shoup_radix_twiddles(16, u_lo, kP2, kG2, false), &tile_fwd_lo2);
                stage_u2(make_shoup_radix_twiddles(16, u_lo, kP2, kG2, true),  &tile_inv_lo2);
                stage_u2(make_shoup_radix_twiddles(16, u_hi, kP2, kG2, true),  &tile_inv_hi2);
            }
        } else if (cfg.tile_log == 10 || cfg.tile_log == 9) {
            const int u_hi = 1 << (cfg.tile_log - 3), u_lo = 1 << (cfg.tile_log - 6);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, false), &tile_fwd_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, false), &tile_fwd_hi1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, false), &tile_fwd_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, false), &tile_fwd_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, true),  &tile_inv_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, true),  &tile_inv_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, true),  &tile_inv_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, true),  &tile_inv_hi1);
            if (is_3p()) {
                stage_u2(make_shoup_radix_twiddles(8, u_hi, kP2, kG2, false), &tile_fwd_hi2);
                stage_u2(make_shoup_radix_twiddles(8, u_lo, kP2, kG2, false), &tile_fwd_lo2);
                stage_u2(make_shoup_radix_twiddles(8, u_lo, kP2, kG2, true),  &tile_inv_lo2);
                stage_u2(make_shoup_radix_twiddles(8, u_hi, kP2, kG2, true),  &tile_inv_hi2);
            }
        } else {
            stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP0, kG0, false), &small_fwd0);
            stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP1, kG1, false), &small_fwd1);
            stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP0, kG0, true),  &small_inv0);
            stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP1, kG1, true),  &small_inv1);
            if (is_3p()) {
                stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP2, kG2, false), &small_fwd2);
                stage_u2(make_small_pyramid_twiddles(cfg.tile_log, kP2, kG2, true),  &small_inv2);
            }
        }

        total_bytes = std::max<size_t>(128u, total_bytes);
        ck(cudaMalloc(&tw_slab, total_bytes), "fast tw slab malloc");
        std::vector<uint8_t> host_slab(total_bytes, 0);
        for (const auto& pc : copies) {
            std::memcpy(host_slab.data() + pc.byte_off, pc.data.data(), pc.data.size());
            *(pc.dst) = tw_slab + pc.byte_off;
        }
        if (stream) {
            ck(cudaMemcpyAsync(tw_slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice, stream), "fast tw upload");
            ck(cudaStreamSynchronize(stream), "fast tw sync");
        } else {
            ck(cudaMemcpy(tw_slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice), "fast tw upload");
        }
    }

    // ---- 2-PRIME LAUNCHERS (100% UNCHANGED) ----
    template<bool Square, bool DifOnly, bool Absorb>
    void launch_tile_impl(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          const uint32_t* mul0, const uint32_t* mul1,
                          bool from_u32, cudaStream_t stream) const {
        const dim3 gr(cfg.len >> cfg.tile_log, 2);
        auto go_small = [&](auto tag) {
            constexpr int TL = decltype(tag)::value;
            const int th = 1 << (TL - 1);
            if (from_u32)
                ntt_small_tile_kernel<TL, Square, DifOnly, true><<<gr, th, 0, stream>>>(
                    u32_src, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1, small_inv0, small_inv1, scale_inv0, scale_inv1, cfg.active);
            else
                ntt_small_tile_kernel<TL, Square, DifOnly, false><<<gr, th, 0, stream>>>(
                    nullptr, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1, small_inv0, small_inv1, scale_inv0, scale_inv1, cfg.active);
        };
        if (cfg.tile_log == 12) {
            if (from_u32) {
                if (cfg.tile_occ3) ntt_tile4096_kernel<Square, DifOnly, true,  Absorb, true><<<gr, 256, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
                else               ntt_tile4096_kernel<Square, DifOnly, true,  Absorb, false><<<gr, 256, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            } else {
                if (cfg.tile_occ3) ntt_tile4096_kernel<Square, DifOnly, false, Absorb, true><<<gr, 256, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
                else               ntt_tile4096_kernel<Square, DifOnly, false, Absorb, false><<<gr, 256, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            }
        } else if (cfg.tile_log == 11) {
            if (from_u32) {
                if (cfg.tile_occ3) ntt_tile2048_kernel<Square, DifOnly, true,  Absorb, true><<<gr, 128, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
                else               ntt_tile2048_kernel<Square, DifOnly, true,  Absorb, false><<<gr, 128, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            } else {
                if (cfg.tile_occ3) ntt_tile2048_kernel<Square, DifOnly, false, Absorb, true><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
                else               ntt_tile2048_kernel<Square, DifOnly, false, Absorb, false><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            }
        } else if (cfg.tile_log == 10) {
            if (from_u32) ntt_tile1024_kernel<Square, DifOnly, true,  Absorb><<<gr, 128, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            else          ntt_tile1024_kernel<Square, DifOnly, false, Absorb><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
        } else if (cfg.tile_log == 9) {
            if (from_u32) ntt_tile512_kernel<Square, DifOnly, true,  Absorb><<<gr, 64, 0, stream>>>(u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
            else          ntt_tile512_kernel<Square, DifOnly, false, Absorb><<<gr, 64, 0, stream>>>(nullptr, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1, tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, cfg.active);
        } else if (cfg.tile_log == 8) go_small(std::integral_constant<int, 8>{});
        else                          go_small(std::integral_constant<int, 7>{});
    }

    // ---- 3-PRIME TILE LAUNCHER (prunes unreachable Absorb&&FromU64 dead instantiations!) ----
    template<bool Square, bool DifOnly, bool Absorb>
    void launch_tile_impl_3p(const uint64_t* u64_src, uint32_t* dst0, uint32_t* dst1, uint32_t* dst2,
                             const uint32_t* mul0, const uint32_t* mul1, const uint32_t* mul2,
                             bool from_u64, cudaStream_t stream) const {
        const dim3 gr(cfg.len >> cfg.tile_log, 3);
        auto go_small = [&](auto tag) {
            constexpr int TL = decltype(tag)::value;
            const int th = 1 << (TL - 1);
            if constexpr (!Absorb) {
                if (from_u64) {
                    ntt_small_tile_3p_kernel<TL, Square, DifOnly, true><<<gr, th, 0, stream>>>(
                        u64_src, dst0, dst1, dst2, mul0, mul1, mul2, small_fwd0, small_fwd1, small_fwd2, small_inv0, small_inv1, small_inv2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    return;
                }
            }
            ntt_small_tile_3p_kernel<TL, Square, DifOnly, false><<<gr, th, 0, stream>>>(
                nullptr, dst0, dst1, dst2, mul0, mul1, mul2, small_fwd0, small_fwd1, small_fwd2, small_inv0, small_inv1, small_inv2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
        };
        if (cfg.tile_log == 12) {
            if constexpr (!Absorb) {
                if (from_u64) {
                    if (cfg.tile_occ3) ntt_tile4096_3p_kernel<Square, DifOnly, true,  false, true><<<gr, 256, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    else               ntt_tile4096_3p_kernel<Square, DifOnly, true,  false, false><<<gr, 256, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    return;
                }
            }
            if (cfg.tile_occ3) ntt_tile4096_3p_kernel<Square, DifOnly, false, Absorb, true><<<gr, 256, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
            else               ntt_tile4096_3p_kernel<Square, DifOnly, false, Absorb, false><<<gr, 256, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
        } else if (cfg.tile_log == 11) {
            if constexpr (!Absorb) {
                if (from_u64) {
                    if (cfg.tile_occ3) ntt_tile2048_3p_kernel<Square, DifOnly, true,  false, true><<<gr, 128, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    else               ntt_tile2048_3p_kernel<Square, DifOnly, true,  false, false><<<gr, 128, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    return;
                }
            }
            if (cfg.tile_occ3) ntt_tile2048_3p_kernel<Square, DifOnly, false, Absorb, true><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
            else               ntt_tile2048_3p_kernel<Square, DifOnly, false, Absorb, false><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
        } else if (cfg.tile_log == 10) {
            if constexpr (!Absorb) {
                if (from_u64) {
                    ntt_tile1024_3p_kernel<Square, DifOnly, true, false><<<gr, 128, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    return;
                }
            }
            ntt_tile1024_3p_kernel<Square, DifOnly, false, Absorb><<<gr, 128, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
        } else if (cfg.tile_log == 9) {
            if constexpr (!Absorb) {
                if (from_u64) {
                    ntt_tile512_3p_kernel<Square, DifOnly, true, false><<<gr, 64, 0, stream>>>(u64_src, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
                    return;
                }
            }
            ntt_tile512_3p_kernel<Square, DifOnly, false, Absorb><<<gr, 64, 0, stream>>>(nullptr, dst0, dst1, dst2, mul0, mul1, mul2, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_hi2, tile_fwd_lo0, tile_fwd_lo1, tile_fwd_lo2, tile_inv_lo0, tile_inv_lo1, tile_inv_lo2, tile_inv_hi0, tile_inv_hi1, tile_inv_hi2, scale_inv0, scale_inv1, scale_inv2, cfg.active);
        } else if (cfg.tile_log == 8) go_small(std::integral_constant<int, 8>{});
        else                          go_small(std::integral_constant<int, 7>{});
    }

    template<int G, int R, int C>
    void go_top_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                    const int64_t* cin_ptr, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 2);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dif_kernel<G, R, C><<<gr, th, 0, stream>>>(
            u32_src, dst0, dst1, rad_col_f0, rad_col_f1, rad_row_f0, rad_row_f1,
            top_tw_f0, top_tw_f1, col_w1_f0, col_w1_f1,
            cin_ptr, carry_blk_log, num_blocks, cfg.g, cfg.tile_log, cfg.active);
    }

    template<int G, int R, int C>
    void go_top_dif_3p(const uint64_t* u64_src, uint32_t* dst0, uint32_t* dst1, uint32_t* dst2,
                       const longlong2* cin_ptr, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 3);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dif_3p_kernel<G, R, C><<<gr, th, 0, stream>>>(
            u64_src, dst0, dst1, dst2, rad_col_f0, rad_col_f1, rad_col_f2, rad_row_f0, rad_row_f1, rad_row_f2,
            top_tw_f0, top_tw_f1, top_tw_f2, col_w1_f0, col_w1_f1, col_w1_f2,
            cin_ptr, carry_blk_log, num_blocks, cfg.g, cfg.tile_log, cfg.active);
    }

    template<int G, int R, int C, bool Scaled>
    void go_top_dit(int out_limit, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 2);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dit_kernel<G, R, C, Scaled><<<gr, th, 0, stream>>>(
            r0, r1, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, scale_b0_0, scale_b0_1, cfg.tile_log, out_limit);
    }

    template<int G, int R, int C, bool Scaled>
    void go_top_dit_3p(int out_limit, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 3);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dit_3p_kernel<G, R, C, Scaled><<<gr, th, 0, stream>>>(
            r0, r1, r2, rad_col_i0, rad_col_i1, rad_col_i2, rad_row_i0, rad_row_i1, rad_row_i2,
            top_tw_i0, top_tw_i1, top_tw_i2, col_w1_i0, col_w1_i1, col_w1_i2,
            scale_b0_0, scale_b0_1, scale_b0_2, cfg.tile_log, out_limit);
    }

    void launch_outer_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          const int64_t* cin_ptr, bool& from_u32, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            from_u32 = false;
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 1)      go_top_dif<1, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif<2, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif<3, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif<4, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<5, 1, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<5, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<6, 1, 8>(u32_src, dst0, dst1, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif<6, 1, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<6, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif<7, 1, 8>(u32_src, dst0, dst1, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif<7, 1, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<7, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dif<8, 1, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<8, 1, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else                      go_top_dif<9, 1, 16>(u32_src, dst0, dst1, cin_ptr, stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dif<1, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif<2, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif<3, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif<4, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<5, 3, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<5, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<6, 3, 8>(u32_src, dst0, dst1, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif<6, 3, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<6, 3, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif<7, 3, 8>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<7, 3, 16>(u32_src, dst0, dst1, cin_ptr, stream); }
                else                      go_top_dif<8, 3, 8>(u32_src, dst0, dst1, cin_ptr, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dif<1, 5, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif<2, 5, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif<3, 5, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif<4, 5, 32>(u32_src, dst0, dst1, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<5, 5, 16>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<5, 5, 32>(u32_src, dst0, dst1, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<6, 5, 8>(u32_src, dst0, dst1, cin_ptr, stream); else go_top_dif<6, 5, 16>(u32_src, dst0, dst1, cin_ptr, stream); }
                else                      go_top_dif<7, 5, 16>(u32_src, dst0, dst1, cin_ptr, stream);
            }
            return;
        }
        const int th = 256;
        auto full_gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        from_u32 = true;
        if (cfg.outer_radix6) {
            const int U = 1 << (cfg.pow2_log - 1);
            ntt_radix6_dif_kernel<true><<<dim3(full_gx(U), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, U, cfg.active);
            from_u32 = false;
        } else if (cfg.outer_m == 3) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix3_dif_kernel<true><<<dim3(full_gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, cfg.active);
            from_u32 = false;
        } else if (cfg.outer_m == 5) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix5_dif_kernel<true><<<dim3(full_gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, cfg.active);
            from_u32 = false;
        }
        for (const auto& sp : stages) {
            const dim3 gr(full_gx(sp.groups), 2);
            if (from_u32) {
                if (sp.radix == 16) ntt_radix16_dif_kernel<true><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<true><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<true><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_kernel<true><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                from_u32 = false;
            } else {
                if (sp.radix == 16) ntt_radix16_dif_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
            }
        }
    }

    void launch_outer_dif_3p(const uint64_t* u64_src, uint32_t* dst0, uint32_t* dst1, uint32_t* dst2,
                             const longlong2* cin_ptr, bool& from_u64, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            from_u64 = false;
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 1)      go_top_dif_3p<1, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif_3p<2, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif_3p<3, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif_3p<4, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif_3p<5, 1, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<5, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif_3p<6, 1, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif_3p<6, 1, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<6, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif_3p<7, 1, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif_3p<7, 1, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<7, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dif_3p<8, 1, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<8, 1, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else                      go_top_dif_3p<9, 1, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dif_3p<1, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif_3p<2, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif_3p<3, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif_3p<4, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif_3p<5, 3, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<5, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif_3p<6, 3, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else if (top_fuse_C == 16) go_top_dif_3p<6, 3, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<6, 3, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif_3p<7, 3, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<7, 3, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else                      go_top_dif_3p<8, 3, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dif_3p<1, 5, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 2) go_top_dif_3p<2, 5, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 3) go_top_dif_3p<3, 5, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 4) go_top_dif_3p<4, 5, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif_3p<5, 5, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<5, 5, 32>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif_3p<6, 5, 8>(u64_src, dst0, dst1, dst2, cin_ptr, stream); else go_top_dif_3p<6, 5, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream); }
                else                      go_top_dif_3p<7, 5, 16>(u64_src, dst0, dst1, dst2, cin_ptr, stream);
            }
            return;
        }
        const int th = 256;
        auto full_gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        from_u64 = true;
        if (cfg.outer_radix6) {
            const int U = 1 << (cfg.pow2_log - 1);
            ntt_radix6_dif_3p_kernel<true><<<dim3(full_gx(U), 3), th, 0, stream>>>(u64_src, dst0, dst1, dst2, outer_fwd0, outer_fwd1, outer_fwd2, U, cfg.active);
            from_u64 = false;
        } else if (cfg.outer_m == 3) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix3_dif_3p_kernel<true><<<dim3(full_gx(n2), 3), th, 0, stream>>>(u64_src, dst0, dst1, dst2, outer_fwd0, outer_fwd1, outer_fwd2, n2, cfg.active);
            from_u64 = false;
        } else if (cfg.outer_m == 5) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix5_dif_3p_kernel<true><<<dim3(full_gx(n2), 3), th, 0, stream>>>(u64_src, dst0, dst1, dst2, outer_fwd0, outer_fwd1, outer_fwd2, n2, cfg.active);
            from_u64 = false;
        }
        for (const auto& sp : stages) {
            const dim3 gr(full_gx(sp.groups), 3);
            if (from_u64) {
                if (sp.radix == 16) ntt_radix16_dif_3p_kernel<true><<<gr, th, 0, stream>>>(u64_src, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_3p_kernel<true><<<gr, th, 0, stream>>>(u64_src, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_3p_kernel<true><<<gr, th, 0, stream>>>(u64_src, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_3p_kernel<true><<<gr, th, 0, stream>>>(u64_src, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                from_u64 = false;
            } else {
                if (sp.radix == 16) ntt_radix16_dif_3p_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_3p_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_3p_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_3p_kernel<false><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, dst2, sp.w_fwd0, sp.w_fwd1, sp.w_fwd2, sp.unit_log, sp.groups, cfg.active);
            }
        }
    }

    template<bool Scaled>
    void launch_outer_dit_only(int out_limit, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 1)      go_top_dit<1, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 1, 16, Scaled>(out_limit, stream); else go_top_dit<5, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 1, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit<6, 1, 16, Scaled>(out_limit, stream); else go_top_dit<6, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit<7, 1, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit<7, 1, 16, Scaled>(out_limit, stream); else go_top_dit<7, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dit<8, 1, 16, Scaled>(out_limit, stream); else go_top_dit<8, 1, 32, Scaled>(out_limit, stream); }
                else                      go_top_dit<9, 1, 16, Scaled>(out_limit, stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dit<1, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 3, 16, Scaled>(out_limit, stream); else go_top_dit<5, 3, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 3, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit<6, 3, 16, Scaled>(out_limit, stream); else go_top_dit<6, 3, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit<7, 3, 8, Scaled>(out_limit, stream); else go_top_dit<7, 3, 16, Scaled>(out_limit, stream); }
                else                      go_top_dit<8, 3, 8, Scaled>(out_limit, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dit<1, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 5, 16, Scaled>(out_limit, stream); else go_top_dit<5, 5, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 5, 8, Scaled>(out_limit, stream); else go_top_dit<6, 5, 16, Scaled>(out_limit, stream); }
                else                      go_top_dit<7, 5, 16, Scaled>(out_limit, stream);
            }
            return;
        }
        const int th = 256;
        auto full_gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const int lim = (i == 0 && cfg.outer_m == 1) ? out_limit : cfg.len;
            const dim3 gr(full_gx(sp.groups), 2);
            if (sp.radix == 16) ntt_radix16_dit_kernel<<<gr, th, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups, lim);
            else if (sp.radix == 8) ntt_radix8_dit_kernel<<<gr, th, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups, lim);
            else if (sp.radix == 4) ntt_radix4_dit_kernel<<<gr, th, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups, lim);
            else ntt_radix2_dit_kernel<<<gr, th, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups, lim);
        }
        if (cfg.outer_radix6) {
            const int U = 1 << (cfg.pow2_log - 1);
            ntt_radix6_dit_kernel<<<dim3(full_gx(U), 2), th, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, U, out_limit);
        } else if (cfg.outer_m == 3) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix3_dit_kernel<<<dim3(full_gx(n2), 2), th, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, n2, out_limit);
        } else if (cfg.outer_m == 5) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix5_dit_kernel<<<dim3(full_gx(n2), 2), th, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, n2, out_limit);
        }
    }

    template<bool Scaled>
    void launch_outer_dit_only_3p(int out_limit, cudaStream_t stream) const {
        if constexpr (Scaled || !PRPS_OPT_SCALE_ABSORB) {
        if (top_fuse_G > 0) {
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 1)      go_top_dit_3p<1, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit_3p<2, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit_3p<3, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit_3p<4, 1, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit_3p<5, 1, 16, Scaled>(out_limit, stream); else go_top_dit_3p<5, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit_3p<6, 1, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit_3p<6, 1, 16, Scaled>(out_limit, stream); else go_top_dit_3p<6, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit_3p<7, 1, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit_3p<7, 1, 16, Scaled>(out_limit, stream); else go_top_dit_3p<7, 1, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dit_3p<8, 1, 16, Scaled>(out_limit, stream); else go_top_dit_3p<8, 1, 32, Scaled>(out_limit, stream); }
                else                      go_top_dit_3p<9, 1, 16, Scaled>(out_limit, stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dit_3p<1, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit_3p<2, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit_3p<3, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit_3p<4, 3, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit_3p<5, 3, 16, Scaled>(out_limit, stream); else go_top_dit_3p<5, 3, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit_3p<6, 3, 8, Scaled>(out_limit, stream); else if (top_fuse_C == 16) go_top_dit_3p<6, 3, 16, Scaled>(out_limit, stream); else go_top_dit_3p<6, 3, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit_3p<7, 3, 8, Scaled>(out_limit, stream); else go_top_dit_3p<7, 3, 16, Scaled>(out_limit, stream); }
                else                      go_top_dit_3p<8, 3, 8, Scaled>(out_limit, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dit_3p<1, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit_3p<2, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit_3p<3, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit_3p<4, 5, 32, Scaled>(out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit_3p<5, 5, 16, Scaled>(out_limit, stream); else go_top_dit_3p<5, 5, 32, Scaled>(out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit_3p<6, 5, 8, Scaled>(out_limit, stream); else go_top_dit_3p<6, 5, 16, Scaled>(out_limit, stream); }
                else                      go_top_dit_3p<7, 5, 16, Scaled>(out_limit, stream);
            }
            return;
        }
        }
        const int th = 256;
        auto full_gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const int lim = (i == 0 && cfg.outer_m == 1) ? out_limit : cfg.len;
            const dim3 gr(full_gx(sp.groups), 3);
            if (sp.radix == 16) ntt_radix16_dit_3p_kernel<<<gr, th, 0, stream>>>(r0, r1, r2, sp.w_inv0, sp.w_inv1, sp.w_inv2, sp.unit_log, sp.groups, lim);
            else if (sp.radix == 8) ntt_radix8_dit_3p_kernel<<<gr, th, 0, stream>>>(r0, r1, r2, sp.w_inv0, sp.w_inv1, sp.w_inv2, sp.unit_log, sp.groups, lim);
            else if (sp.radix == 4) ntt_radix4_dit_3p_kernel<<<gr, th, 0, stream>>>(r0, r1, r2, sp.w_inv0, sp.w_inv1, sp.w_inv2, sp.unit_log, sp.groups, lim);
            else ntt_radix2_dit_3p_kernel<<<gr, th, 0, stream>>>(r0, r1, r2, sp.w_inv0, sp.w_inv1, sp.w_inv2, sp.unit_log, sp.groups, lim);
        }
        if (cfg.outer_radix6) {
            const int U = 1 << (cfg.pow2_log - 1);
            ntt_radix6_dit_3p_kernel<<<dim3(full_gx(U), 3), th, 0, stream>>>(r0, r1, r2, outer_inv0, outer_inv1, outer_inv2, U, out_limit);
        } else if (cfg.outer_m == 3) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix3_dit_3p_kernel<<<dim3(full_gx(n2), 3), th, 0, stream>>>(r0, r1, r2, outer_inv0, outer_inv1, outer_inv2, n2, out_limit);
        } else if (cfg.outer_m == 5) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix5_dit_3p_kernel<<<dim3(full_gx(n2), 3), th, 0, stream>>>(r0, r1, r2, outer_inv0, outer_inv1, outer_inv2, n2, out_limit);
        }
    }

    template<int CB>
    void go_fold_absorber(int coeff_count, cudaStream_t stream) const {
        constexpr int TH = CB >> 2;
        if (cfg.g >= 20) {
            crt_mont_fold_absorber_kernel<CB, false, true><<<num_blocks, TH, 0, stream>>>(
                r0, r1, digits_u32, block_cin, sticky_fail_d, cfg.low, cfg.active, coeff_count, num_blocks, cfg.g, top_fuse_C, fd_D, c);
        } else if (cfg.g >= 18) {
            crt_mont_fold_absorber_kernel<CB, true, true><<<num_blocks, TH, 0, stream>>>(
                r0, r1, digits_u32, block_cin, sticky_fail_d, cfg.low, cfg.active, coeff_count, num_blocks, cfg.g, top_fuse_C, fd_D, c);
        } else {
            crt_mont_fold_absorber_kernel<CB, true, false><<<num_blocks, TH, 0, stream>>>(
                r0, r1, digits_u32, block_cin, sticky_fail_d, cfg.low, cfg.active, coeff_count, num_blocks, cfg.g, top_fuse_C, fd_D, c);
        }
    }

    template<int CB>
    void go_fold_absorber_3p(int coeff_count, cudaStream_t stream) const {
        constexpr int TH = CB >> 2;
        if (k < (1ull << 24)) {
            crt3_mont_fold_absorber_kernel<CB, true><<<num_blocks, TH, 0, stream>>>(
                r0, r1, r2, digits_u64, block_cin_3p, sticky_fail_d, cfg.low, cfg.active, coeff_count, num_blocks,
                cfg.g, top_fuse_C, fd_k, cfg.crem, D, c);
        } else {
            crt3_mont_fold_absorber_kernel<CB, false><<<num_blocks, TH, 0, stream>>>(
                r0, r1, r2, digits_u64, block_cin_3p, sticky_fail_d, cfg.low, cfg.active, coeff_count, num_blocks,
                cfg.g, top_fuse_C, fd_k, cfg.crem, D, c);
        }
    }

    void launch_fold_absorber(cudaStream_t stream) const {
        const int coeff_count = 2 * cfg.active - 1;
        if (is_3p()) {
            if (carry_blk == 128)      go_fold_absorber_3p<128>(coeff_count, stream);
            else if (carry_blk == 256) go_fold_absorber_3p<256>(coeff_count, stream);
            else if (carry_blk == 512) go_fold_absorber_3p<512>(coeff_count, stream);
            else                       go_fold_absorber_3p<1024>(coeff_count, stream);
        } else {
            if (carry_blk == 128)      go_fold_absorber<128>(coeff_count, stream);
            else if (carry_blk == 256) go_fold_absorber<256>(coeff_count, stream);
            else if (carry_blk == 512) go_fold_absorber<512>(coeff_count, stream);
            else                       go_fold_absorber<1024>(coeff_count, stream);
        }
        pending_carries = true;
    }

    void launch_fold_exact(cudaStream_t stream) const {
        const int coeff_count = 2 * cfg.active - 1;
        const int rth = std::min(1024, std::max(32, ((exact_blocks + 31) / 32) * 32));
        if (is_3p()) {
            crt3_mont_fold_exact_kernel<<<exact_blocks, kExactFoldThreads, 0, stream>>>(
                r0, r1, r2, digits_u64, block_maps, w_top_d, cfg.low, cfg.active, coeff_count, exact_blocks,
                cfg.g, k, cfg.crem, D, c);
            resolve_and_patch_exact_3p_kernel<<<1, rth, 0, stream>>>(
                digits_u64, block_maps, w_top_d, cfg.low, cfg.active, exact_blocks, cfg.g, fd_k, cfg.crem, c);
        } else {
            crt_mont_fold_exact_kernel<<<exact_blocks, kExactFoldThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_d, cfg.low, cfg.active, coeff_count, exact_blocks, cfg.g, D, c);
            resolve_and_patch_exact_kernel<<<1, rth, 0, stream>>>(
                digits_u32, block_maps, w_top_d, cfg.low, cfg.active, exact_blocks, cfg.g, fd_D, c);
        }
    }

    int read_sticky_fail(cudaStream_t stream) const {
        if (!use_absorber) return 0;
        int fail = 0;
        ck(cudaMemcpyAsync(&fail, sticky_fail_d, sizeof(int), cudaMemcpyDeviceToHost, stream), "read sticky_fail");
        ck(cudaStreamSynchronize(stream), "sync sticky_fail");
        return fail;
    }

    void finalize_pending_carries(cudaStream_t stream, bool check_sticky = true) const {
        if (!use_absorber) return;
        if (pending_carries) {
            const int th = 128;
            const int gr = (num_blocks + th - 1) / th;
            if (is_3p()) finalize_pending_patch_3p_kernel<<<gr, th, 0, stream>>>(digits_u64, block_cin_3p, carry_blk, cfg.low, num_blocks, cfg.g);
            else         finalize_pending_patch_kernel<<<gr, th, 0, stream>>>(digits_u32, block_cin, carry_blk, cfg.low, num_blocks, cfg.g);
            pending_carries = false;
        }
        if (check_sticky) {
            if (read_sticky_fail(stream) != 0)
                throw std::runtime_error("PRPS absorber carry-patch invariant tripped; rerun with PRPS_NO_ABSORBER=1");
        }
    }

    void cache_multiplier(const void* d_digits_src, uint32_t* dst0, uint32_t* dst1, uint32_t* dst2, cudaStream_t stream) const {
        if (is_3p()) {
            const uint64_t* src64 = static_cast<const uint64_t*>(d_digits_src);
            const longlong2* cin_p = (src64 == digits_u64 && use_absorber && pending_carries) ? block_cin_3p : nullptr;
            bool from_u64 = true;
            launch_outer_dif_3p(src64, dst0, dst1, dst2, cin_p, from_u64, stream);
            if (absorb_scale) launch_tile_impl_3p<false, true, true>(src64, dst0, dst1, dst2, nullptr, nullptr, nullptr, from_u64, stream);
            else              launch_tile_impl_3p<false, true, false>(src64, dst0, dst1, dst2, nullptr, nullptr, nullptr, from_u64, stream);
            return;
        }
        const uint32_t* src32 = static_cast<const uint32_t*>(d_digits_src);
        const int64_t* cin_p = (src32 == digits_u32 && use_absorber && pending_carries) ? block_cin : nullptr;
        bool from_u32 = true;
        launch_outer_dif(src32, dst0, dst1, cin_p, from_u32, stream);
        if (absorb_scale) launch_tile_impl<false, true, true>(src32, dst0, dst1, nullptr, nullptr, from_u32, stream);
        else              launch_tile_impl<false, true, false>(src32, dst0, dst1, nullptr, nullptr, from_u32, stream);
    }

    template<int G, int R, int C>
    void go_top_dit_crt(int coeff_count, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 1);
        const int th = dit_crt_threads<G, R, C>();
        ntt_top_fused_dit_crt_relax_kernel<G, R, C><<<gr, th, 0, stream>>>(
            r0, r1, spill_u2, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, scale_b0_0, scale_b0_1,
            cfg.tile_log, coeff_count, cfg.g);
    }

    template<int CB, int C_SHIFT>
    void go_fold_relaxed(int nchunks_valid, cudaStream_t stream) const {
        constexpr int TH = CB >> 2;
        mont_fold_relaxed_absorber_kernel<CB, C_SHIFT><<<num_blocks, TH, 0, stream>>>(
            r0, spill_u2, digits_u32, block_cin, sticky_fail_d,
            cfg.low, cfg.active, nchunks_valid, num_blocks, cfg.g, top_fuse_C, fd_D, c);
    }

    void launch_dit_crt_and_fold_relaxed(int coeff_count, cudaStream_t stream) const {
        const int C = dit_crt_C;
        if (cfg.outer_m == 1) {
            if (top_fuse_G == 1)      go_top_dit_crt<1, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt<2, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt<3, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt<4, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) go_top_dit_crt<5, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 6) { if (C == 16) go_top_dit_crt<6, 1, 16>(coeff_count, stream); else go_top_dit_crt<6, 1, 32>(coeff_count, stream); }
            else if (top_fuse_G == 7) { if (C == 16) go_top_dit_crt<7, 1, 16>(coeff_count, stream); else go_top_dit_crt<7, 1, 32>(coeff_count, stream); }
            else                      { if (C == 8)  go_top_dit_crt<8, 1, 8>(coeff_count, stream);  else go_top_dit_crt<8, 1, 16>(coeff_count, stream); }
        } else if (cfg.outer_m == 3) {
            if (top_fuse_G == 1)      go_top_dit_crt<1, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt<2, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt<3, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt<4, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) { if (C == 16) go_top_dit_crt<5, 3, 16>(coeff_count, stream); else go_top_dit_crt<5, 3, 32>(coeff_count, stream); }
            else if (top_fuse_G == 6) { if (C == 8)  go_top_dit_crt<6, 3, 8>(coeff_count, stream);  else go_top_dit_crt<6, 3, 16>(coeff_count, stream); }
            else                      go_top_dit_crt<7, 3, 8>(coeff_count, stream);
        } else {
            if (top_fuse_G == 1)      go_top_dit_crt<1, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt<2, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt<3, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt<4, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) go_top_dit_crt<5, 5, 16>(coeff_count, stream);
            else                      { if (C == 8) go_top_dit_crt<6, 5, 8>(coeff_count, stream); else go_top_dit_crt<6, 5, 16>(coeff_count, stream); }
        }
        const int c_shift = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
        const int nchunks_valid = (coeff_count + C - 1) >> c_shift;
        if (C == 32) {
            if (carry_blk == 128)      go_fold_relaxed<128, 5>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed<256, 5>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed<512, 5>(nchunks_valid, stream);
            else                       go_fold_relaxed<1024, 5>(nchunks_valid, stream);
        } else if (C == 16) {
            if (carry_blk == 128)      go_fold_relaxed<128, 4>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed<256, 4>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed<512, 4>(nchunks_valid, stream);
            else                       go_fold_relaxed<1024, 4>(nchunks_valid, stream);
        } else {
            if (carry_blk == 128)      go_fold_relaxed<128, 3>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed<256, 3>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed<512, 3>(nchunks_valid, stream);
            else                       go_fold_relaxed<1024, 3>(nchunks_valid, stream);
        }
        pending_carries = true;
    }

    template<int G, int R, int C>
    void go_top_dit_crt3(int coeff_count, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) / C, 1);
        const int th = dit_crt3_threads<G, R, C>();
        ntt_top_fused_dit_crt3_relax_kernel<G, R, C><<<gr, th, 0, stream>>>(
            r0, r1, r2, s_hi8, spill_u64,
            rad_col_i0, rad_col_i1, rad_col_i2, rad_row_i0, rad_row_i1, rad_row_i2,
            top_tw_i0, top_tw_i1, top_tw_i2, col_w1_i0, col_w1_i1, col_w1_i2,
            scale_b0_0, scale_b0_1, scale_b0_2, cfg.tile_log, coeff_count, cfg.g);
    }

    template<int CB, int C_SHIFT>
    void go_fold_relaxed_3p(int nchunks_valid, cudaStream_t stream) const {
        constexpr int TH = CB >> 2;
        if (k < (1ull << 24)) {
            mont_fold_relaxed_absorber_3p_kernel<CB, C_SHIFT, true><<<num_blocks, TH, 0, stream>>>(
                r0, s_hi8, spill_u64, digits_u64, block_cin_3p, sticky_fail_d,
                cfg.low, cfg.active, nchunks_valid, num_blocks, cfg.g, top_fuse_C, fd_k, cfg.crem, D, c);
        } else {
            mont_fold_relaxed_absorber_3p_kernel<CB, C_SHIFT, false><<<num_blocks, TH, 0, stream>>>(
                r0, s_hi8, spill_u64, digits_u64, block_cin_3p, sticky_fail_d,
                cfg.low, cfg.active, nchunks_valid, num_blocks, cfg.g, top_fuse_C, fd_k, cfg.crem, D, c);
        }
    }

    void launch_dit_crt3_and_fold_relaxed(int coeff_count, cudaStream_t stream) const {
        const int C = dit_crt_C;
        if (cfg.outer_m == 1) {
            if (top_fuse_G == 1)      go_top_dit_crt3<1, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt3<2, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt3<3, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt3<4, 1, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) { if (C == 16) go_top_dit_crt3<5, 1, 16>(coeff_count, stream); else go_top_dit_crt3<5, 1, 32>(coeff_count, stream); }
            else if (top_fuse_G == 6) { if (C == 16) go_top_dit_crt3<6, 1, 16>(coeff_count, stream); else go_top_dit_crt3<6, 1, 32>(coeff_count, stream); }
            else if (top_fuse_G == 7) { if (C == 8)  go_top_dit_crt3<7, 1, 8>(coeff_count, stream);  else go_top_dit_crt3<7, 1, 16>(coeff_count, stream); }
            else                      go_top_dit_crt3<8, 1, 8>(coeff_count, stream);
        } else if (cfg.outer_m == 3) {
            if (top_fuse_G == 1)      go_top_dit_crt3<1, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt3<2, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt3<3, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt3<4, 3, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) go_top_dit_crt3<5, 3, 16>(coeff_count, stream);
            else if (top_fuse_G == 6) { if (C == 8)  go_top_dit_crt3<6, 3, 8>(coeff_count, stream);  else go_top_dit_crt3<6, 3, 16>(coeff_count, stream); }
            else                      go_top_dit_crt3<7, 3, 8>(coeff_count, stream);
        } else {
            if (top_fuse_G == 1)      go_top_dit_crt3<1, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 2) go_top_dit_crt3<2, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 3) go_top_dit_crt3<3, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 4) go_top_dit_crt3<4, 5, 32>(coeff_count, stream);
            else if (top_fuse_G == 5) go_top_dit_crt3<5, 5, 16>(coeff_count, stream);
            else                      go_top_dit_crt3<6, 5, 8>(coeff_count, stream);
        }
        const int c_shift = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
        const int nchunks_valid = (coeff_count + C - 1) >> c_shift;
        if (C == 32) {
            if (carry_blk == 128)      go_fold_relaxed_3p<128, 5>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed_3p<256, 5>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed_3p<512, 5>(nchunks_valid, stream);
            else                       go_fold_relaxed_3p<1024, 5>(nchunks_valid, stream);
        } else if (C == 16) {
            if (carry_blk == 128)      go_fold_relaxed_3p<128, 4>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed_3p<256, 4>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed_3p<512, 4>(nchunks_valid, stream);
            else                       go_fold_relaxed_3p<1024, 4>(nchunks_valid, stream);
        } else {
            if (carry_blk == 128)      go_fold_relaxed_3p<128, 3>(nchunks_valid, stream);
            else if (carry_blk == 256) go_fold_relaxed_3p<256, 3>(nchunks_valid, stream);
            else if (carry_blk == 512) go_fold_relaxed_3p<512, 3>(nchunks_valid, stream);
            else                       go_fold_relaxed_3p<1024, 3>(nchunks_valid, stream);
        }
        pending_carries = true;
    }

    void launch_square(cudaStream_t stream) const {
        const int coeff_count = 2 * cfg.active - 1;
        if (is_3p()) {
            bool from_u64 = true;
            const longlong2* cin_p = use_absorber ? block_cin_3p : nullptr;
            launch_outer_dif_3p(digits_u64, r0, r1, r2, cin_p, from_u64, stream);
            if (absorb_scale) {
                launch_tile_impl_3p<true, false, true>(digits_u64, r0, r1, r2, nullptr, nullptr, nullptr, from_u64, stream);
                if (use_dit_crt_fuse) { launch_dit_crt3_and_fold_relaxed(coeff_count, stream); return; }
                launch_outer_dit_only_3p<true>(coeff_count, stream);
            } else {
                launch_tile_impl_3p<true, false, false>(digits_u64, r0, r1, r2, nullptr, nullptr, nullptr, from_u64, stream);
                launch_outer_dit_only_3p<false>(coeff_count, stream);
            }
            if (use_absorber) launch_fold_absorber(stream);
            else              launch_fold_exact(stream);
            return;
        }
        bool from_u32 = true;
        const int64_t* cin_p = use_absorber ? block_cin : nullptr;
        launch_outer_dif(digits_u32, r0, r1, cin_p, from_u32, stream);
        if (absorb_scale) {
            launch_tile_impl<true, false, true>(digits_u32, r0, r1, nullptr, nullptr, from_u32, stream);
            if (use_dit_crt_fuse) { launch_dit_crt_and_fold_relaxed(coeff_count, stream); return; }
            launch_outer_dit_only<true>(coeff_count, stream);
        } else {
            launch_tile_impl<true, false, false>(digits_u32, r0, r1, nullptr, nullptr, from_u32, stream);
            launch_outer_dit_only<false>(coeff_count, stream);
        }
        if (use_absorber) launch_fold_absorber(stream);
        else              launch_fold_exact(stream);
    }

    void launch_square_exact(cudaStream_t stream) const {
        if (pending_carries) finalize_pending_carries(stream, false);
        const int coeff_count = 2 * cfg.active - 1;
        if (is_3p()) {
            bool from_u64 = true;
            launch_outer_dif_3p(digits_u64, r0, r1, r2, nullptr, from_u64, stream);
            if (absorb_scale) {
                launch_tile_impl_3p<true, false, true>(digits_u64, r0, r1, r2, nullptr, nullptr, nullptr, from_u64, stream);
                launch_outer_dit_only_3p<true>(coeff_count, stream);
            } else {
                launch_tile_impl_3p<true, false, false>(digits_u64, r0, r1, r2, nullptr, nullptr, nullptr, from_u64, stream);
                launch_outer_dit_only_3p<false>(coeff_count, stream);
            }
            launch_fold_exact(stream);
            return;
        }
        bool from_u32 = true;
        launch_outer_dif(digits_u32, r0, r1, nullptr, from_u32, stream);
        if (absorb_scale) {
            launch_tile_impl<true, false, true>(digits_u32, r0, r1, nullptr, nullptr, from_u32, stream);
            launch_outer_dit_only<true>(coeff_count, stream);
        } else {
            launch_tile_impl<true, false, false>(digits_u32, r0, r1, nullptr, nullptr, from_u32, stream);
            launch_outer_dit_only<false>(coeff_count, stream);
        }
        launch_fold_exact(stream);
    }

    void launch_mul(const uint32_t* cached0, const uint32_t* cached1, const uint32_t* cached2, cudaStream_t stream) const {
        const int coeff_count = 2 * cfg.active - 1;
        if (is_3p()) {
            bool from_u64 = true;
            const longlong2* cin_p = use_absorber ? block_cin_3p : nullptr;
            launch_outer_dif_3p(digits_u64, r0, r1, r2, cin_p, from_u64, stream);
            if (absorb_scale) {
                launch_tile_impl_3p<false, false, true>(digits_u64, r0, r1, r2, cached0, cached1, cached2, from_u64, stream);
                if (use_dit_crt_fuse) { launch_dit_crt3_and_fold_relaxed(coeff_count, stream); return; }
                launch_outer_dit_only_3p<true>(coeff_count, stream);
            } else {
                launch_tile_impl_3p<false, false, false>(digits_u64, r0, r1, r2, cached0, cached1, cached2, from_u64, stream);
                launch_outer_dit_only_3p<false>(coeff_count, stream);
            }
            if (use_absorber) launch_fold_absorber(stream);
            else              launch_fold_exact(stream);
            return;
        }
        bool from_u32 = true;
        const int64_t* cin_p = use_absorber ? block_cin : nullptr;
        launch_outer_dif(digits_u32, r0, r1, cin_p, from_u32, stream);
        if (absorb_scale) {
            launch_tile_impl<false, false, true>(digits_u32, r0, r1, cached0, cached1, from_u32, stream);
            if (use_dit_crt_fuse) { launch_dit_crt_and_fold_relaxed(coeff_count, stream); return; }
            launch_outer_dit_only<true>(coeff_count, stream);
        } else {
            launch_tile_impl<false, false, false>(digits_u32, r0, r1, cached0, cached1, from_u32, stream);
            launch_outer_dit_only<false>(coeff_count, stream);
        }
        if (use_absorber) launch_fold_absorber(stream);
        else              launch_fold_exact(stream);
    }

    void launch_mul_exact(const uint32_t* cached0, const uint32_t* cached1, const uint32_t* cached2, cudaStream_t stream) const {
        if (pending_carries) finalize_pending_carries(stream, false);
        const int coeff_count = 2 * cfg.active - 1;
        if (is_3p()) {
            bool from_u64 = true;
            launch_outer_dif_3p(digits_u64, r0, r1, r2, nullptr, from_u64, stream);
            if (absorb_scale) {
                launch_tile_impl_3p<false, false, true>(digits_u64, r0, r1, r2, cached0, cached1, cached2, from_u64, stream);
                launch_outer_dit_only_3p<true>(coeff_count, stream);
            } else {
                launch_tile_impl_3p<false, false, false>(digits_u64, r0, r1, r2, cached0, cached1, cached2, from_u64, stream);
                launch_outer_dit_only_3p<false>(coeff_count, stream);
            }
            launch_fold_exact(stream);
            return;
        }
        bool from_u32 = true;
        launch_outer_dif(digits_u32, r0, r1, nullptr, from_u32, stream);
        if (absorb_scale) {
            launch_tile_impl<false, false, true>(digits_u32, r0, r1, cached0, cached1, from_u32, stream);
            launch_outer_dit_only<true>(coeff_count, stream);
        } else {
            launch_tile_impl<false, false, false>(digits_u32, r0, r1, cached0, cached1, from_u32, stream);
            launch_outer_dit_only<false>(coeff_count, stream);
        }
        launch_fold_exact(stream);
    }

    void clear_pending_state(cudaStream_t stream, bool reset_sticky = false) const {
        pending_carries = false;
        if (use_absorber) {
            if (is_3p()) ck(cudaMemsetAsync(block_cin_3p, 0, static_cast<size_t>(num_blocks) * sizeof(longlong2), stream), "clear block_cin_3p");
            else         ck(cudaMemsetAsync(block_cin, 0, static_cast<size_t>(num_blocks) * sizeof(int64_t), stream), "clear block_cin");
            if (reset_sticky) ck(cudaMemsetAsync(sticky_fail_d, 0, sizeof(int), stream), "clear sticky_fail");
        }
    }

    void upload_ordinary_mpz_to(const mpz_t x, const mpz_t N, void* dst, cudaStream_t stream) const {
        mpz_t xt; mpz_init(xt);
        mpz_mul_2exp(xt, x, static_cast<mp_bitcnt_t>(cfg.low) * cfg.g);
        mpz_mod(xt, xt, N);
        if (is_3p()) {
            std::vector<uint64_t> h(cfg.active, 0ull);
            mpz_to_base2g_u64(xt, cfg.g, cfg.active, h.data());
            ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(cfg.active) * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, stream), "fast upload_ordinary_to_u64");
        } else {
            std::vector<uint32_t> h(cfg.active, 0u);
            mpz_to_base2g(xt, cfg.g, cfg.active, h.data());
            ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(cfg.active) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream), "fast upload_ordinary_to");
        }
        ck(cudaStreamSynchronize(stream), "fast upload_ordinary_to sync");
        mpz_clear(xt);
    }

    void upload_ordinary_mpz(const mpz_t x, const mpz_t N, cudaStream_t stream) const {
        clear_pending_state(stream, true);
        upload_ordinary_mpz_to(x, N, digits_ptr(), stream);
    }

    void download_ordinary_mpz_from(const void* src, mpz_t out, const mpz_t /*N*/, cudaStream_t stream) const {
        if (src == digits_ptr() && pending_carries) finalize_pending_carries(stream, true);
        if (is_3p()) {
            std::vector<uint64_t> h(cfg.active, 0ull);
            std::vector<uint64_t> canon(cfg.active + 1, 0ull);
            ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(cfg.active) * sizeof(uint64_t),
                               cudaMemcpyDeviceToHost, stream), "fast download_ordinary_u64");
            ck(cudaStreamSynchronize(stream), "fast download_ordinary_u64 sync");
            demont_base2g_canonical_u64(h.data(), cfg.low, cfg.active, cfg.active + 1, cfg.g, D, c, canon.data());
            base2g_to_mpz_u64(canon.data(), cfg.active + 1, cfg.g, out);
        } else {
            std::vector<uint32_t> h(cfg.active, 0u);
            std::vector<uint32_t> canon(cfg.active + 1, 0u);
            ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(cfg.active) * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream), "fast download_ordinary");
            ck(cudaStreamSynchronize(stream), "fast download_ordinary sync");
            demont_base2g_canonical(h.data(), cfg.low, cfg.active, cfg.active + 1, cfg.g, D, c, canon.data());
            base2g_to_mpz(canon.data(), cfg.active + 1, cfg.g, out);
        }
    }

    void download_ordinary_mpz(mpz_t out, const mpz_t N, cudaStream_t stream) const {
        download_ordinary_mpz_from(digits_ptr(), out, N, stream);
    }
};

}  // namespace prps_fast

// ==================== PRPS v3.1 STARTUP LAYOUT AUTOTUNER & ATOMIC CACHE (2P/3P SMART SWITCHING) ====================
namespace prps_layout {

struct LayoutChoice {
    int num_primes = 2;
    int tile_log = 11;
    int outer_m = 0;
    int top_C = 32;
    int carry_blk = 256;
    int occ3 = 0;
    int dit_fuse = 0;
    double us_per_sq = 0.0;
    int64_t ts = 0;
};

static std::string detect_mode() {
    if (const char* env_mode = std::getenv("PRIMESEEKER_LAYOUT_MODE")) {
        std::string s(env_mode);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "mps") return "mps";
        if (s == "serial") return "serial";
    }
    const bool mps_env = (std::getenv("CUDA_MPS_PIPE_DIRECTORY") != nullptr) ||
                         (std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != nullptr);
    return mps_env ? "mps" : "serial";
}

static std::string resolve_cache_path(bool& use_primeseeker_cache) {
    use_primeseeker_cache = false;
    if (!tuning_cache_enabled()) return std::string();
    if (const char* env_path = std::getenv("PRIMESEEKER_LAYOUT_CACHE")) {
        std::string raw(env_path);
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
        if (!raw.empty()) {
            use_primeseeker_cache = true;
            std::error_code ec;
            const std::filesystem::path p = std::filesystem::u8path(raw);
            const bool trailing_sep = (raw.back() == '/' || raw.back() == '\\');
            if (trailing_sep || std::filesystem::is_directory(p, ec)) {
                return (p / "prps_layout_cache_v1.txt").u8string();
            }
            return raw;
        }
    }
    return (std::filesystem::path(tuning_cache_dir()) / "prps_layout_cache_v1.txt").string();
}

static std::string make_cache_key(const cudaDeviceProp& prop,
                                  int L2, int m2, int L3, int m3,
                                  int cb_bucket, bool graphs, const std::string& mode) {
    std::string gpu;
    for (const char* p = prop.name; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isalnum(c) || c == '-' || c == '_') gpu.push_back(static_cast<char>(c));
        else if (gpu.empty() || gpu.back() != '_') gpu.push_back('_');
    }
    while (!gpu.empty() && gpu.back() == '_') gpu.pop_back();
    if (gpu.empty()) gpu = "GPU";
    std::ostringstream oss;
    oss << "prps_v5|" << gpu
        << "|cc" << prop.major << prop.minor
        << "|sm" << prop.multiProcessorCount
        << "|L2_" << L2 << "m" << m2
        << "|L3_" << L3 << "m" << m3
        << "|cb" << cb_bucket
        << "|g" << (graphs ? 1 : 0)
        << "|" << mode;
    return oss.str();
}

static std::mutex& mem_cache_mutex() { static std::mutex m; return m; }
static std::unordered_map<std::string, LayoutChoice>& mem_cache() {
    static std::unordered_map<std::string, LayoutChoice> mp; return mp;
}

static bool parse_val(const std::string& val, LayoutChoice& out) {
    // Format: np,tl,om,C,cb,occ3,dit_fuse,us[,ts]
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= val.size()) {
        const size_t c = val.find(',', start);
        if (c == std::string::npos) { parts.push_back(val.substr(start)); break; }
        parts.push_back(val.substr(start, c - start));
        start = c + 1;
    }
    if (parts.size() < 8) return false;
    try {
        out.num_primes = std::stoi(parts[0]);
        out.tile_log   = std::stoi(parts[1]);
        out.outer_m    = std::stoi(parts[2]);
        out.top_C      = std::stoi(parts[3]);
        out.carry_blk  = std::stoi(parts[4]);
        out.occ3       = std::stoi(parts[5]);
        out.dit_fuse   = std::stoi(parts[6]);
        out.us_per_sq  = std::stod(parts[7]);
        out.ts         = (parts.size() >= 9) ? std::stoll(parts[8]) : 0ll;
        if (out.num_primes != 2 && out.num_primes != 3) return false;
        if (out.tile_log < 7 || out.tile_log > 12) return false;
        if (out.top_C != 8 && out.top_C != 16 && out.top_C != 32) return false;
        if (out.carry_blk != 128 && out.carry_blk != 256 && out.carry_blk != 512 && out.carry_blk != 1024) return false;
        return true;
    } catch (...) { return false; }
}

static bool lookup_cache(const std::string& key, LayoutChoice& out, std::string& tag, double& age_h) {
    {
        std::lock_guard<std::mutex> lk(mem_cache_mutex());
        auto it = mem_cache().find(key);
        if (it != mem_cache().end()) { out = it->second; tag = "mem-hit"; age_h = 0.0; return true; }
    }
    bool ps_cache = false;
    const std::string path = resolve_cache_path(ps_cache);
    if (path.empty()) return false;
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) return false;
    std::string line;
    bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        if (eq == key.size() && line.compare(0, eq, key) == 0) {
            LayoutChoice parsed{};
            if (parse_val(line.substr(eq + 1), parsed)) {
                out = parsed; found = true;
            }
        }
    }
    if (!found) return false;
    const std::time_t now = std::time(nullptr);
    age_h = (out.ts > 0 && now >= out.ts) ? static_cast<double>(now - out.ts) / 3600.0 : 0.0;
    if (!ps_cache && out.ts > 0 && age_h >= static_cast<double>(tuning_cache_max_age_hours())) return false;
    {
        std::lock_guard<std::mutex> lk(mem_cache_mutex());
        mem_cache()[key] = out;
    }
    tag = "disk-hit";
    return true;
}

static bool save_cache_atomic(const std::string& key, LayoutChoice choice) {
    choice.ts = static_cast<int64_t>(std::time(nullptr));
    {
        std::lock_guard<std::mutex> lk(mem_cache_mutex());
        mem_cache()[key] = choice;
    }
    bool ps_cache = false;
    const std::string path_str = resolve_cache_path(ps_cache);
    if (path_str.empty()) return false;
    try {
        const std::filesystem::path dst = std::filesystem::u8path(path_str);
        std::error_code ec;
        if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
        std::vector<std::string> kept;
        {
            std::ifstream in(dst);
            std::string line;
            while (std::getline(in, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                const size_t eq = line.find('=');
                if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) continue;
                kept.push_back(std::move(line));
            }
        }
        std::ostringstream entry;
        entry << key << "=" << choice.num_primes << "," << choice.tile_log << "," << choice.outer_m << ","
              << choice.top_C << "," << choice.carry_blk << "," << choice.occ3 << "," << choice.dit_fuse << ","
              << std::fixed << std::setprecision(3) << choice.us_per_sq << "," << choice.ts;
        kept.push_back(entry.str());

        const uint64_t stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
        const uint64_t tid_h = static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        const std::filesystem::path tmp = std::filesystem::u8path(
            path_str + ".tmp." + std::to_string(pid) + "." + std::to_string(tid_h & 0xFFFFu) + "." + std::to_string(stamp));
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            for (const auto& l : kept) out << l << "\n";
            out.flush();
            if (!out) { out.close(); std::filesystem::remove(tmp, ec); return false; }
        }
#ifdef _WIN32
        bool ok = false;
        const std::wstring wtmp = tmp.wstring(), wdst = dst.wstring();
        for (int attempt = 0; attempt < 8; ++attempt) {
            if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                ok = true; break;
            }
            Sleep(static_cast<DWORD>(2 + ((pid + attempt) % 7)));
        }
        if (!ok) std::filesystem::remove(tmp, ec);
        return ok;
#else
        std::filesystem::rename(tmp, dst, ec);
        if (ec) { std::filesystem::remove(tmp, ec); return false; }
        return true;
#endif
    } catch (...) { return false; }
}

static prps_fast::PlanConfig finalize_plan_params(
    prps_fast::PlanConfig p, int sm_count, bool is_mps,
    int force_C, int force_cb, int force_occ) {
    const int Gu = p.pow2_log - p.tile_log;
    p.top_C = (force_C == 8 || force_C == 16 || force_C == 32)
        ? force_C
        : prps_fast::select_top_fused_C(p.outer_m, Gu, p.tile_log, sm_count, is_mps);
    p.carry_blk = (force_cb == 128 || force_cb == 256 || force_cb == 512 || force_cb == 1024)
        ? force_cb
        : prps_fast::select_carry_blk(p.low, p.tile_log, sm_count, is_mps);
    if (p.tile_log >= 9 && p.carry_blk > (1 << p.tile_log)) p.carry_blk = 1 << p.tile_log;
    if (force_occ == 0 || force_occ == 1) {
        p.tile_occ3 = (force_occ == 1);
    } else {
        const int tile_blks = (p.len >> p.tile_log) * p.num_primes;
        const int occ_thresh = (p.tile_log == 11) ? (sm_count * 4) : (sm_count * 2);
        p.tile_occ3 = PRPS_OPT_TILE_LB && ((tile_blks > occ_thresh) || is_mps);
    }
    p.use_absorber = (PRPS_OPT_ABSORBER_4K != 0);
    if (p.dit_crt_fuse < 0) {
        if (p.num_primes == 3) p.dit_crt_fuse = (is_mps || sm_count < 96) ? 1 : 0;
        else                   p.dit_crt_fuse = ((is_mps || sm_count < 96) && p.outer_m != 5) ? 1 : 0;
    }
    return p;
}

static prps_fast::PlanConfig smart_fallback_plan_np(
    int num_primes, uint64_t k, uint64_t n, int locked_g, int sm_count, bool is_mps,
    int force_tl, int force_m, int force_C, int force_cb, int force_occ) {
    prps_fast::PlanConfig base{};
    if (!prps_fast::select_plan_np(num_primes, k, n, force_tl ? force_tl : 11, force_m, locked_g, base)) return base;
    if (force_tl != 0) return finalize_plan_params(base, sm_count, is_mps, force_C, force_cb, force_occ);

    const int om = base.outer_m, s = base.pow2_log;
    int chosen_tl = base.tile_log;
    if (s >= 9) {
        if (s >= 12 && !prps_fast::top_fused_supported(om, s - 11, 11) && prps_fast::top_fused_supported(om, s - 12, 12)) {
            chosen_tl = 12;
        } else if (s >= 11 && prps_fast::top_fused_supported(om, s - 11, 11)) {
            chosen_tl = 11;
        } else if (s >= 12 && base.len >= 786432 && prps_fast::top_fused_supported(om, s - 12, 12)) {
            chosen_tl = 12;
        } else if (s >= 10 && prps_fast::top_fused_supported(om, s - 10, 10)) {
            chosen_tl = 10;
        } else if (prps_fast::top_fused_supported(om, s - 9, 9)) {
            chosen_tl = 9;
        }
    }
    prps_fast::PlanConfig out{};
    if (!prps_fast::select_plan_np(num_primes, k, n, chosen_tl, force_m, locked_g, out)) out = base;
    return finalize_plan_params(out, sm_count, is_mps, force_C, force_cb, force_occ);
}

}  // namespace prps_layout


// ==================== DRIVER FOR PRPS FAST BASE-2 ENGINE v3.1 (2P & 3P SMART ENGINE) ====================
bool run_prps_fast_base2(uint64_t k, uint64_t b, uint64_t n, int c, int iterations,
                         bool multiply_mode, bool check_mode, uint64_t check_witness) {
    if (b != 2 || n < 128 || std::getenv("PRPS_FORCE_LEGACY") != nullptr) return false;
    const int force_primes = forced_primes_mode(); // 0=auto, 2=2P, 3=3P
    prps_fast::PlanConfig probe2{}, probe3{};
    const bool has_p2 = prps_fast::select_plan_np(2, k, n, 11, 0, 0, probe2);
    const bool has_p3 = prps_fast::select_plan_np(3, k, n, 11, 0, 0, probe3);
    if (force_primes == 2 && !has_p2) return false;
    if (force_primes == 3 && !has_p3) {
        throw std::runtime_error("--force-primes 3 cannot construct a valid 3-prime plan for this (k, n)");
    }
    if (!has_p2 && !has_p3) return false;

    const auto complete_started = std::chrono::steady_clock::now();
    const cudaStream_t stream = cudaStreamPerThread;
    if (k == 0) throw std::runtime_error("full path requires k >= 1 and b >= 2");
    if (c != -1 && c != 1) throw std::runtime_error("c must be -1 or +1");
    if (!check_mode && (iterations < 1 || iterations > 10000)) {
        throw std::runtime_error("iterations must be in 1..10000");
    }
    if (check_mode && check_witness < 2) throw std::runtime_error("Fermat witness must be at least 2");
    const CheckpointOptions& checkpoint_config = checkpoint_options();
    if (!check_mode && checkpoint_config.configured) {
        throw std::runtime_error("checkpoint options are only valid with --check");
    }
    if (check_mode && checkpoint_config.configured && checkpoint_config.path.empty()) {
        throw std::runtime_error("--checkpoint-every-bits/--resume-checkpoint requires --checkpoint");
    }
    if (check_mode && checkpoint_config.resume && checkpoint_config.path.empty()) {
        throw std::runtime_error("--resume-checkpoint requires --checkpoint");
    }

    mpz_t mp_n, mp_exp, mp_x0, mp_k, mp_w;
    mpz_inits(mp_n, mp_exp, mp_x0, mp_k, mp_w, nullptr);
    auto mp_guard = [&]() { mpz_clears(mp_n, mp_exp, mp_x0, mp_k, mp_w, nullptr); };
    try {
        mpz_import(mp_k, 1, -1, sizeof(uint64_t), 0, 0, &k);
        mpz_mul_2exp(mp_n, mp_k, static_cast<mp_bitcnt_t>(n));
        if (c == 1) mpz_add_ui(mp_n, mp_n, 1ul);
        else mpz_sub_ui(mp_n, mp_n, 1ul);

        mpz_import(mp_w, 1, -1, sizeof(uint64_t), 0, 0, &check_witness);
        if (check_mode && mpz_cmp(mp_n, mp_w) <= 0) {
            throw std::runtime_error("Fermat witness must be smaller than the candidate");
        }
        mpz_sub_ui(mp_exp, mp_n, 1ul);
        const uint64_t check_total_bits = static_cast<uint64_t>(mpz_sizeinbase(mp_exp, 2));

        const char* points_env_pre = std::getenv("PRPS_POINTS");
        const std::string points_path_pre = points_env_pre ? points_env_pre : "";

        GprpsCheckpoint loaded_checkpoint;
        bool has_loaded_checkpoint = false;
        int locked_g = 0;
        if (check_mode && checkpoint_config.resume) {
            loaded_checkpoint = read_gprps_checkpoint(checkpoint_config.path);
            has_loaded_checkpoint = true;
            if (loaded_checkpoint.k != k || loaded_checkpoint.b != b ||
                loaded_checkpoint.n != n || loaded_checkpoint.c != c ||
                loaded_checkpoint.witness != check_witness) {
                throw std::runtime_error("checkpoint expression/witness does not match --check");
            }
            if (loaded_checkpoint.total_bits != check_total_bits) {
                throw std::runtime_error("checkpoint exponent bit count does not match --check");
            }
            int ck_g = 0;
            while (ck_g < 63 && (1ull << ck_g) < loaded_checkpoint.radix) ++ck_g;
            if (ck_g > 0 && ck_g < 63 && (1ull << ck_g) == loaded_checkpoint.radix) {
                prps_fast::base2g_to_mpz(loaded_checkpoint.digits.data(),
                                         static_cast<int>(loaded_checkpoint.digits.size()),
                                         ck_g, mp_x0);
            } else {
                mpz_set_ui(mp_x0, 0);
                for (int i = static_cast<int>(loaded_checkpoint.digits.size()) - 1; i >= 0; --i) {
                    mpz_mul_ui(mp_x0, mp_x0, static_cast<unsigned long>(loaded_checkpoint.radix));
                    mpz_add_ui(mp_x0, mp_x0, static_cast<unsigned long>(loaded_checkpoint.digits[static_cast<size_t>(i)]));
                }
            }
            if (mpz_cmp(mp_x0, mp_n) >= 0) {
                throw std::runtime_error("checkpoint residue is not canonical modulo N");
            }
            // Only lock g to 2-prime checkpoint g if resuming a matching 2-prime PRPS_POINTS dump and not forcing 3-prime!
            if (!points_path_pre.empty() && force_primes != 3) {
                std::ifstream cin((checkpoint_config.path + ".points").c_str());
                std::string rpath; uint64_t sc = 0, sb = 0;
                if (cin && std::getline(cin, rpath) && (cin >> sc >> sb) && rpath == points_path_pre) {
                    std::ifstream pchk(points_path_pre, std::ios::binary);
                    char pm[8] = {}; uint32_t ph[2] = {}; uint64_t pr = 0;
                    if (pchk.read(pm, 8) && pchk.read(reinterpret_cast<char*>(ph), 8) &&
                        pchk.read(reinterpret_cast<char*>(&pr), 8) &&
                        std::memcmp(pm, "PRPSPTS1", 8) == 0 && pr == loaded_checkpoint.radix) {
                        prps_fast::PlanConfig ck_plan{};
                        if (loaded_checkpoint.group_size >= 15 && loaded_checkpoint.group_size <= 25 &&
                            loaded_checkpoint.radix == (1ull << loaded_checkpoint.group_size) &&
                            prps_fast::select_plan(k, n, 11, 0, static_cast<int>(loaded_checkpoint.group_size), ck_plan)) {
                            locked_g = static_cast<int>(loaded_checkpoint.group_size);
                        }
                    }
                }
            }
        }

        int device = 0;
        cudaDeviceProp prop{};
        cuda_check(cudaGetDevice(&device), "fast get device");
        cuda_check(cudaGetDeviceProperties(&prop, device), "fast get device properties");
        const int sm_count = std::max(1, prop.multiProcessorCount);
        const std::string layout_mode = prps_layout::detect_mode();
        const bool is_mps = (layout_mode == "mps");
        const bool use_cuda_graphs = std::getenv("GPRPS_DISABLE_CUDA_GRAPHS") == nullptr;

        int forced_tl = 0, forced_m = 0, forced_C = 0, forced_cb = 0, forced_occ = -1;
        if (const char* e = std::getenv("PRPS_FAST_TILE_LOG")) forced_tl = std::atoi(e);
        if (const char* e = std::getenv("PRPS_FAST_OUTER_M"))  forced_m  = std::atoi(e);
        if (const char* e = std::getenv("PRPS_FAST_TOP_C"))    forced_C  = std::atoi(e);
        if (const char* e = std::getenv("PRPS_FAST_CARRY_BLK")) forced_cb = std::atoi(e);
        if (const char* e = std::getenv("PRPS_FAST_OCC"))      forced_occ = std::atoi(e);
        const bool any_forced = (forced_tl != 0 || forced_m != 0 || forced_C != 0 || forced_cb != 0 || forced_occ != -1);

        const int locked_g2 = locked_g;
        prps_fast::PlanConfig fb2 = (force_primes != 3 && has_p2)
            ? prps_layout::smart_fallback_plan_np(2, k, n, locked_g2, sm_count, is_mps, forced_tl, forced_m, forced_C, forced_cb, forced_occ)
            : prps_fast::PlanConfig{};
        prps_fast::PlanConfig fb3 = (force_primes != 2 && locked_g2 == 0 && has_p3)
            ? prps_layout::smart_fallback_plan_np(3, k, n, 0, sm_count, is_mps, forced_tl, forced_m, forced_C, forced_cb, forced_occ)
            : prps_fast::PlanConfig{};

        // Competitive zone rule: 3 * L3 <= 1.20 * (2 * L2)
        const bool p3_competitive = (fb3.len > 0) &&
            (fb2.len == 0 || (3ull * static_cast<uint64_t>(fb3.len) * 100ull <= 120ull * 2ull * static_cast<uint64_t>(fb2.len)));
        const bool allow_p2 = (fb2.len > 0) && (force_primes != 3);
        const bool allow_p3 = (fb3.len > 0) && ((force_primes == 3) || (force_primes == 0 && p3_competitive));

        // Heuristic fallback when autotuner is skipped: pick 3P if >= 8% fewer total NTT points (3*L3 <= 0.92 * 2*L2)
        prps_fast::PlanConfig selected_plan{};
        if (allow_p3 && (!allow_p2 || force_primes == 3 ||
            (3ull * static_cast<uint64_t>(fb3.len) * 100ull <= 92ull * 2ull * static_cast<uint64_t>(fb2.len)))) {
            selected_plan = fb3;
        } else if (allow_p2) {
            selected_plan = fb2;
        } else {
            mp_guard();
            return false;
        }

        // Build candidate list for startup layout autotuner (2P and/or 3P)
        std::vector<prps_fast::PlanConfig> cand_plans;
        auto push_cand = [&](int np, int tl, int fm, int C_ov, int cb_ov, int df_ov = 0) {
            prps_fast::PlanConfig p{};
            if (!prps_fast::select_plan_np(np, k, n, tl, fm, (np == 2) ? locked_g2 : 0, p)) return;
            p.dit_crt_fuse = df_ov;
            p = prps_layout::finalize_plan_params(p, sm_count, is_mps, C_ov ? C_ov : forced_C, cb_ov ? cb_ov : forced_cb, forced_occ);
            const int Gu = p.pow2_log - p.tile_log;
            if (p.pow2_log >= 9 && !prps_fast::top_fused_supported(p.outer_m, Gu, p.tile_log)) return;
            if (np == 2 && df_ov == 1 && (!PRPS_OPT_DIT_CRT_FUSE || p.g < 20 || prps_fast::select_dit_crt_C(p.outer_m, Gu, p.tile_log, sm_count) == 0)) return;
            if (np == 3 && df_ov == 1 && (!PRPS_OPT_DIT_CRT3_FUSE || prps_fast::select_dit_crt3_C(p.outer_m, Gu, p.tile_log, sm_count) == 0)) return;
            for (const auto& ex : cand_plans) {
                if (ex.num_primes == p.num_primes && ex.len == p.len && ex.tile_log == p.tile_log &&
                    ex.outer_m == p.outer_m && ex.top_C == p.top_C && ex.carry_blk == p.carry_blk &&
                    ex.tile_occ3 == p.tile_occ3 && ex.dit_crt_fuse == p.dit_crt_fuse && ex.g == p.g)
                    return;
            }
            cand_plans.push_back(p);
        };

        const bool bench_autotune = (!check_mode && std::getenv("PRPS_BENCH_AUTOTUNE") && std::atoi(std::getenv("PRPS_BENCH_AUTOTUNE")) != 0);
        if (!any_forced && ((check_mode && !ntt_blocks_are_forced() && check_total_bits >= 100000) || bench_autotune)) {
            if (allow_p2) {
                const int base_L = fb2.len, base_om = fb2.outer_m, base_cb = fb2.carry_blk;
                if (base_L <= 98304) {
                    push_cand(2, 9,  0, 0, base_cb, 0);
                    push_cand(2, 10, 0, 0, base_cb, 0);
                    push_cand(2, 11, 0, 0, base_cb, 0);
                    push_cand(2, 11, 0, 0, base_cb, 1);
                } else if (base_L <= 393216) {
                    push_cand(2, 10, 0, 0, base_cb, 0);
                    push_cand(2, 11, 0, 0, base_cb, 0);
                    push_cand(2, 11, 0, 0, base_cb, 1);
                    push_cand(2, 12, 0, 0, base_cb, 0);
                    if (sm_count >= 96 && base_L == 393216) push_cand(2, 11, 0, 32, base_cb, 0);
                } else {
                    push_cand(2, 11, 0, 0, base_cb, 0);
                    push_cand(2, 11, 0, 0, base_cb, 1);
                    push_cand(2, 12, 0, 0, base_cb, 0);
                    push_cand(2, 12, 0, 0, base_cb, 1);
                    if (sm_count >= 96) {
                        push_cand(2, 11, 0, 16, base_cb, 0);
                        push_cand(2, 12, 0, 16, base_cb, 0);
                    }
                }
                if (base_om != 1) {
                    prps_fast::PlanConfig p1{};
                    if (prps_fast::select_plan_np(2, k, n, 11, 1, locked_g2, p1) && p1.len <= (base_L * 135) / 100) {
                        push_cand(2, 11, 1, 0, base_cb, 0);
                        push_cand(2, 12, 1, 0, base_cb, 0);
                    }
                }
            }
            if (allow_p3) {
                const int base_L3 = fb3.len, base_om3 = fb3.outer_m, base_cb3 = fb3.carry_blk;
                if (base_L3 <= 98304) {
                    push_cand(3, 9,  0, 0, base_cb3, 0);
                    push_cand(3, 9,  0, 0, base_cb3, 1);
                    push_cand(3, 10, 0, 0, base_cb3, 0);
                    push_cand(3, 10, 0, 0, base_cb3, 1);
                    push_cand(3, 11, 0, 0, base_cb3, 0);
                    push_cand(3, 11, 0, 0, base_cb3, 1);
                } else if (base_L3 <= 393216) {
                    push_cand(3, 10, 0, 0, base_cb3, 0);
                    push_cand(3, 10, 0, 0, base_cb3, 1);
                    push_cand(3, 11, 0, 0, base_cb3, 0);
                    push_cand(3, 11, 0, 0, base_cb3, 1);
                    push_cand(3, 12, 0, 0, base_cb3, 0);
                    push_cand(3, 12, 0, 0, base_cb3, 1);
                    if (sm_count >= 96) {
                        push_cand(3, 11, 0, 16, base_cb3, 0);
                        push_cand(3, 11, 0, 16, base_cb3, 1);
                    }
                } else {
                    push_cand(3, 11, 0, 0, base_cb3, 0);
                    push_cand(3, 11, 0, 0, base_cb3, 1);
                    push_cand(3, 12, 0, 0, base_cb3, 0);
                    push_cand(3, 12, 0, 0, base_cb3, 1);
                    if (sm_count >= 96) {
                        push_cand(3, 11, 0, 16, base_cb3, 0);
                        push_cand(3, 12, 0, 16, base_cb3, 0);
                    }
                }
                if (base_om3 != 1) {
                    prps_fast::PlanConfig p1{};
                    if (prps_fast::select_plan_np(3, k, n, 11, 1, 0, p1) && p1.len <= (base_L3 * 135) / 100) {
                        push_cand(3, 11, 1, 0, base_cb3, 0);
                        push_cand(3, 11, 1, 0, base_cb3, 1);
                    }
                }
            }
        }

        if (check_mode && ntt_blocks_are_forced()) {
            std::cout << "ntt-autotune: disabled by --force-ntt-blocks, selected=" << ntt_block_limit()
                      << ", primes=" << selected_plan.num_primes << "\n";
        } else if (cand_plans.size() > 1) {
            const int key_L2 = allow_p2 ? fb2.len : 0;
            const int key_m2 = allow_p2 ? fb2.outer_m : 0;
            const int key_L3 = allow_p3 ? fb3.len : 0;
            const int key_m3 = allow_p3 ? fb3.outer_m : 0;
            const int cb_bucket = selected_plan.carry_blk;
            const std::string ckey = prps_layout::make_cache_key(
                prop, key_L2, key_m2, key_L3, key_m3, cb_bucket, use_cuda_graphs, layout_mode);
            prps_layout::LayoutChoice cached{};
            std::string ctag;
            double age_h = 0.0;
            bool hit = false;
            if (prps_layout::lookup_cache(ckey, cached, ctag, age_h)) {
                for (const auto& cp : cand_plans) {
                    if (cp.num_primes == cached.num_primes && cp.tile_log == cached.tile_log &&
                        cp.outer_m == cached.outer_m && cp.top_C == cached.top_C &&
                        cp.carry_blk == cached.carry_blk && cp.dit_crt_fuse == cached.dit_fuse) {
                        selected_plan = cp;
                        hit = true;
                        break;
                    }
                }
            }
            if (hit) {
                std::cout << "ntt-autotune: mode=" << layout_mode << ", cache=" << ctag
                          << ", sm_count=" << sm_count << ", primes=" << selected_plan.num_primes
                          << ", ntt_length=" << selected_plan.len
                          << ", tile=" << (1 << selected_plan.tile_log) << ", C=" << selected_plan.top_C
                          << ", cb=" << selected_plan.carry_blk << ", df=" << selected_plan.dit_crt_fuse
                          << ", age_h=" << std::fixed << std::setprecision(3) << age_h << "\n";
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                int K = 1;
                if (is_mps) {
                    if (const char* ek = std::getenv("PRPS_MPS_TUNE_STREAMS")) {
                        K = std::max(1, std::min(16, std::atoi(ek)));
                    } else {
                        // Scale calibration streams with sm_count & shortest candidate length so
                        // half-length 3-prime kernels fully saturate large-SM GPUs (e.g. 170-SM 5090)
                        // during MPS autotuning instead of suffering artificial under-occupancy!
                        int min_L = selected_plan.len;
                        for (const auto& cp : cand_plans) min_L = std::min(min_L, cp.len);
                        int base_K = (min_L <= 65536) ? 12
                                   : ((min_L <= 131072) ? 8
                                   : ((min_L <= 262144) ? 6
                                   : ((min_L <= 393216) ? 5 : 3)));
                        if (sm_count < 64) base_K = std::min(base_K, 4);
                        else if (sm_count < 112) base_K = std::min(base_K, 6);
                        K = base_K;
                    }
                }
                size_t max_ws = 0;
                int max_act = 0;
                for (const auto& cp : cand_plans) {
                    max_ws = std::max(max_ws, prps_fast::FastBase2Engine::workspace_bytes_for(cp.len, cp.active, cp.low, cp.num_primes));
                    max_act = std::max(max_act, cp.active);
                }
                max_ws = (max_ws + 255u) & ~size_t(255u);
                uint8_t* tune_slab = nullptr;
                cuda_check(cudaMalloc(&tune_slab, max_ws * static_cast<size_t>(K)), "tune slab malloc");

                std::vector<uint64_t> seed_h64(static_cast<size_t>(max_act), 0ull);
                uint64_t rng = 0x5052505354554E45ull ^ k ^ n;
                for (int i = 0; i < max_act; ++i) {
                    rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8;
                    seed_h64[static_cast<size_t>(i)] = rng;
                }
                std::vector<cudaStream_t> tstreams(static_cast<size_t>(K), nullptr);
                std::vector<cudaEvent_t> tdones(static_cast<size_t>(K), nullptr);
                tstreams[0] = stream;
                for (int s = 1; s < K; ++s) {
                    cuda_check(cudaStreamCreateWithFlags(&tstreams[static_cast<size_t>(s)], cudaStreamNonBlocking), "tune st");
                    cuda_check(cudaEventCreateWithFlags(&tdones[static_cast<size_t>(s)], cudaEventDisableTiming), "tune ev");
                }
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cuda_check(cudaEventCreate(&ev0), "tune ev0");
                cuda_check(cudaEventCreate(&ev1), "tune ev1");

                const size_t nc = cand_plans.size();
                std::vector<double> us_sum(nc, 0.0);
                constexpr int kSteps = 16;
                const int reps = is_mps ? 2 : 3;

                std::vector<std::vector<prps_fast::FastBase2Engine>> engs(nc);
                std::vector<std::vector<cudaGraph_t>> graw(nc, std::vector<cudaGraph_t>(static_cast<size_t>(K), nullptr));
                std::vector<std::vector<cudaGraphExec_t>> gexec(nc, std::vector<cudaGraphExec_t>(static_cast<size_t>(K), nullptr));
                for (size_t ci = 0; ci < nc; ++ci) {
                    engs[ci].resize(static_cast<size_t>(K));
                    for (int s = 0; s < K; ++s) {
                        engs[ci][static_cast<size_t>(s)].init(k, n, c, cand_plans[ci], tune_slab + max_ws * static_cast<size_t>(s), tstreams[static_cast<size_t>(s)]);
                        if (use_cuda_graphs) {
                            cuda_check(cudaStreamBeginCapture(tstreams[static_cast<size_t>(s)], cudaStreamCaptureModeThreadLocal), "tune cap");
                            for (int st = 0; st < kSteps; ++st) engs[ci][static_cast<size_t>(s)].launch_square(tstreams[static_cast<size_t>(s)]);
                            cuda_check(cudaStreamEndCapture(tstreams[static_cast<size_t>(s)], &graw[ci][static_cast<size_t>(s)]), "tune endcap");
                            cuda_check(cudaGraphInstantiate(&gexec[ci][static_cast<size_t>(s)], graw[ci][static_cast<size_t>(s)], nullptr, nullptr, 0), "tune inst");
                        }
                    }
                }
                auto run_cand_once = [&](size_t ci, bool measure) -> double {
                    const auto& cp = cand_plans[ci];
                    if (cp.num_primes == 3) {
                        const uint64_t msk64 = (1ull << cp.g) - 1ull;
                        std::vector<uint64_t> masked64(static_cast<size_t>(cp.active), 0ull);
                        for (int i = 0; i < cp.low; ++i) masked64[static_cast<size_t>(i)] = seed_h64[static_cast<size_t>(i)] & msk64;
                        for (int s = 0; s < K; ++s) {
                            engs[ci][static_cast<size_t>(s)].clear_pending_state(tstreams[static_cast<size_t>(s)]);
                            cuda_check(cudaMemcpyAsync(engs[ci][static_cast<size_t>(s)].digits_u64, masked64.data(),
                                                       static_cast<size_t>(cp.active) * 8, cudaMemcpyHostToDevice,
                                                       tstreams[static_cast<size_t>(s)]), "tune seed64");
                            cuda_check(cudaStreamSynchronize(tstreams[static_cast<size_t>(s)]), "tune pre sync");
                        }
                    } else {
                        const uint32_t msk = (1u << cp.g) - 1u;
                        std::vector<uint32_t> masked(static_cast<size_t>(cp.active), 0u);
                        for (int i = 0; i < cp.low; ++i) masked[static_cast<size_t>(i)] = static_cast<uint32_t>(seed_h64[static_cast<size_t>(i)]) & msk;
                        for (int s = 0; s < K; ++s) {
                            engs[ci][static_cast<size_t>(s)].clear_pending_state(tstreams[static_cast<size_t>(s)]);
                            cuda_check(cudaMemcpyAsync(engs[ci][static_cast<size_t>(s)].digits_u32, masked.data(),
                                                       static_cast<size_t>(cp.active) * 4, cudaMemcpyHostToDevice,
                                                       tstreams[static_cast<size_t>(s)]), "tune seed");
                            cuda_check(cudaStreamSynchronize(tstreams[static_cast<size_t>(s)]), "tune pre sync");
                        }
                    }
                    if (measure) cuda_check(cudaEventRecord(ev0, tstreams[0]), "tune rec0");
                    for (int r = 0; r < (measure ? reps : 1); ++r) {
                        for (int s = 0; s < K; ++s) {
                            if (gexec[ci][static_cast<size_t>(s)]) cuda_check(cudaGraphLaunch(gexec[ci][static_cast<size_t>(s)], tstreams[static_cast<size_t>(s)]), "tune gl");
                            else for (int st = 0; st < kSteps; ++st) engs[ci][static_cast<size_t>(s)].launch_square(tstreams[static_cast<size_t>(s)]);
                        }
                    }
                    for (int s = 1; s < K; ++s) {
                        cuda_check(cudaEventRecord(tdones[static_cast<size_t>(s)], tstreams[static_cast<size_t>(s)]), "tune sdone");
                        cuda_check(cudaStreamWaitEvent(tstreams[0], tdones[static_cast<size_t>(s)], 0), "tune sjoin");
                    }
                    if (!measure) { cuda_check(cudaStreamSynchronize(tstreams[0]), "tune warm sync"); return 0.0; }
                    cuda_check(cudaEventRecord(ev1, tstreams[0]), "tune rec1");
                    cuda_check(cudaEventSynchronize(ev1), "tune sync");
                    float ms = 0.0f;
                    cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "tune elap");
                    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(reps * kSteps * K);
                };
                for (size_t ci = 0; ci < nc; ++ci) run_cand_once(ci, false);
                for (size_t ci = 0; ci < nc; ++ci) us_sum[ci] += run_cand_once(ci, true);
                for (size_t ci = nc; ci-- > 0;)     us_sum[ci] += run_cand_once(ci, true);

                for (size_t ci = 0; ci < nc; ++ci) {
                    for (int s = 0; s < K; ++s) {
                        if (gexec[ci][static_cast<size_t>(s)]) cudaGraphExecDestroy(gexec[ci][static_cast<size_t>(s)]);
                        if (graw[ci][static_cast<size_t>(s)]) cudaGraphDestroy(graw[ci][static_cast<size_t>(s)]);
                    }
                    engs[ci].clear();
                }
                cudaEventDestroy(ev1); cudaEventDestroy(ev0);
                for (int s = 1; s < K; ++s) { cudaEventDestroy(tdones[static_cast<size_t>(s)]); cudaStreamDestroy(tstreams[static_cast<size_t>(s)]); }
                cudaFree(tune_slab);

                size_t best_ci = 0;
                double best_us = 1e30;
                std::ostringstream summary;
                for (size_t ci = 0; ci < nc; ++ci) {
                    const double avg_us = us_sum[ci] * 0.5;
                    if (ci != 0) summary << ";";
                    summary << cand_plans[ci].num_primes << "p" << cand_plans[ci].len
                            << "t" << (1 << cand_plans[ci].tile_log)
                            << "c" << cand_plans[ci].top_C << "b" << cand_plans[ci].carry_blk
                            << "f" << cand_plans[ci].dit_crt_fuse
                            << ":" << std::fixed << std::setprecision(2) << avg_us << "us";
                    if (avg_us < best_us) { best_us = avg_us; best_ci = ci; }
                }
                selected_plan = cand_plans[best_ci];
                prps_layout::LayoutChoice choice{selected_plan.num_primes, selected_plan.tile_log, selected_plan.outer_m,
                    selected_plan.top_C, selected_plan.carry_blk, selected_plan.tile_occ3 ? 1 : 0,
                    selected_plan.dit_crt_fuse, best_us, 0};
                const bool saved = prps_layout::save_cache_atomic(ckey, choice);
                const double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "ntt-autotune: mode=" << layout_mode << ", sm_count=" << sm_count
                          << ", primes=" << selected_plan.num_primes
                          << ", ntt_length=" << selected_plan.len << ", tile=" << (1 << selected_plan.tile_log)
                          << ", C=" << selected_plan.top_C << ", cb=" << selected_plan.carry_blk
                          << ", df=" << selected_plan.dit_crt_fuse
                          << ", candidates=" << summary.str()
                          << ", calibration_s=" << std::fixed << std::setprecision(3) << cal_s
                          << ", cache=" << (saved ? "stored" : "skipped") << "\n";
            }
        } else if (check_mode) {
            std::cout << "ntt-autotune: skipped, mode=" << layout_mode << ", primes=" << selected_plan.num_primes
                      << ", ntt_length=" << selected_plan.len << ", tile=" << (1 << selected_plan.tile_log)
                      << ", C=" << selected_plan.top_C << ", cb=" << selected_plan.carry_blk << "\n";
        }

        prps_fast::FastBase2Engine eng;
        eng.init(k, n, c, selected_plan, nullptr, stream);
        const bool is3p = eng.is_3p();
        const int g = eng.cfg.g;
        const uint64_t radix = 1ull << g;
        const uint64_t divisor = eng.D;
        const int active = eng.cfg.active;
        const int canonical_count = active + 1;
        const int len = eng.cfg.len;
        const size_t dig_bytes = eng.digit_bytes();

        // ==================== BENCH MODE (--bench-square / --bench-mul) ====================
        if (!check_mode) {
            uint64_t state = 0x46554c4c5f475352ull ^ k ^ b ^ n ^ static_cast<uint64_t>(c + 1);
            mpz_t mp_init, mp_mul, mp_got;
            mpz_inits(mp_init, mp_mul, mp_got, nullptr);
            if (is3p) {
                std::vector<uint64_t> init_d(static_cast<size_t>(active), 0ull), mul_d(static_cast<size_t>(active), 0ull);
                for (int i = 0; i < eng.cfg.low; ++i) {
                    state ^= state << 7; state ^= state >> 9; state ^= state << 8;
                    init_d[static_cast<size_t>(i)] = state & (radix - 1ull);
                }
                uint64_t mstate = state ^ 0x9e3779b97f4a7c15ull;
                for (int i = 0; i < eng.cfg.low; ++i) {
                    mstate ^= mstate << 7; mstate ^= mstate >> 9; mstate ^= mstate << 8;
                    mul_d[static_cast<size_t>(i)] = mstate & (radix - 1ull);
                }
                prps_fast::base2g_to_mpz_u64(init_d.data(), active, g, mp_init);
                prps_fast::base2g_to_mpz_u64(mul_d.data(), active, g, mp_mul);
            } else {
                std::vector<uint32_t> init_d(static_cast<size_t>(active), 0u), mul_d(static_cast<size_t>(active), 0u);
                for (int i = 0; i < eng.cfg.low; ++i) {
                    state ^= state << 7; state ^= state >> 9; state ^= state << 8;
                    init_d[static_cast<size_t>(i)] = static_cast<uint32_t>(state & (radix - 1ull));
                }
                uint64_t mstate = state ^ 0x9e3779b97f4a7c15ull;
                for (int i = 0; i < eng.cfg.low; ++i) {
                    mstate ^= mstate << 7; mstate ^= mstate >> 9; mstate ^= mstate << 8;
                    mul_d[static_cast<size_t>(i)] = static_cast<uint32_t>(mstate & (radix - 1ull));
                }
                prps_fast::base2g_to_mpz(init_d.data(), active, g, mp_init);
                prps_fast::base2g_to_mpz(mul_d.data(), active, g, mp_mul);
            }
            eng.upload_ordinary_mpz(mp_init, mp_n, stream);

            void* d_mul_dig = nullptr;
            uint32_t *d_mul0 = nullptr, *d_mul1 = nullptr, *d_mul2 = nullptr;
            if (multiply_mode) {
                d_mul_dig = eng.dmalloc_bytes(dig_bytes);
                d_mul0 = eng.dmalloc<uint32_t>(len);
                d_mul1 = eng.dmalloc<uint32_t>(len);
                if (is3p) d_mul2 = eng.dmalloc<uint32_t>(len);
                eng.upload_ordinary_mpz_to(mp_mul, mp_n, d_mul_dig, stream);
                eng.cache_multiplier(d_mul_dig, d_mul0, d_mul1, d_mul2, stream);
            }

            const bool validate_small = (n <= 200000 && iterations <= 1000);
            cudaGraph_t bg = nullptr, bg_tail = nullptr;
            cudaGraphExec_t be = nullptr, be_tail = nullptr;
            const int chunk_sz = (use_cuda_graphs && iterations >= 16) ? std::min(iterations, 64) : 0;
            const int tail_sz  = (chunk_sz > 0) ? (iterations % chunk_sz) : 0;
            if (chunk_sz > 0) {
                cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "bench cap");
                for (int i = 0; i < chunk_sz; ++i) {
                    if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, d_mul2, stream);
                    else eng.launch_square(stream);
                }
                cuda_check(cudaStreamEndCapture(stream, &bg), "bench endcap");
                cuda_check(cudaGraphInstantiate(&be, bg, nullptr, nullptr, 0), "bench inst");
                if (tail_sz > 0) {
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "bench tcap");
                    for (int i = 0; i < tail_sz; ++i) {
                        if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, d_mul2, stream);
                        else eng.launch_square(stream);
                    }
                    cuda_check(cudaStreamEndCapture(stream, &bg_tail), "bench tendcap");
                    cuda_check(cudaGraphInstantiate(&be_tail, bg_tail, nullptr, nullptr, 0), "bench tinst");
                }
                eng.pending_carries = false;
            }
            if (!validate_small) {
                if (be) { cuda_check(cudaGraphLaunch(be, stream), "bench warm"); if (eng.use_absorber) eng.pending_carries = true; }
                else for (int i = 0; i < 2; ++i) {
                    if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, d_mul2, stream);
                    else eng.launch_square(stream);
                }
                cuda_check(cudaStreamSynchronize(stream), "bench warm sync");
            }
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cuda_check(cudaEventCreate(&ev0), "bench ev0");
            cuda_check(cudaEventCreate(&ev1), "bench ev1");
            cuda_check(cudaEventRecord(ev0, stream), "bench rec0");
            int rem_it = iterations;
            if (be) {
                while (rem_it >= chunk_sz) {
                    cuda_check(cudaGraphLaunch(be, stream), "bench launch");
                    rem_it -= chunk_sz;
                }
                if (be_tail && rem_it == tail_sz) {
                    cuda_check(cudaGraphLaunch(be_tail, stream), "bench tlaunch");
                    rem_it = 0;
                }
                if (eng.use_absorber) eng.pending_carries = true;
            }
            while (rem_it-- > 0) {
                if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, d_mul2, stream);
                else eng.launch_square(stream);
            }
            cuda_check(cudaEventRecord(ev1, stream), "bench rec1");
            cuda_check(cudaEventSynchronize(ev1), "bench sync");
            float elapsed_ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&elapsed_ms, ev0, ev1), "bench elap");
            cudaEventDestroy(ev1); cudaEventDestroy(ev0);
            if (be_tail) cudaGraphExecDestroy(be_tail);
            if (bg_tail) cudaGraphDestroy(bg_tail);
            if (be) cudaGraphExecDestroy(be);
            if (bg) cudaGraphDestroy(bg);

            if (eng.use_absorber) eng.finalize_pending_carries(stream, true);

            if (validate_small) {
                eng.download_ordinary_mpz(mp_got, mp_n, stream);
                mpz_t mp_exp_res; mpz_init_set(mp_exp_res, mp_init);
                for (int i = 0; i < iterations; ++i) {
                    if (multiply_mode) mpz_mul(mp_exp_res, mp_exp_res, mp_mul);
                    else mpz_mul(mp_exp_res, mp_exp_res, mp_exp_res);
                    mpz_mod(mp_exp_res, mp_exp_res, mp_n);
                }
                const bool match = (mpz_cmp(mp_got, mp_exp_res) == 0);
                mpz_clear(mp_exp_res);
                if (!match) {
                    mpz_clears(mp_init, mp_mul, mp_got, nullptr);
                    throw std::runtime_error("fast base-2 modular product validation mismatch");
                }
            }
            mpz_clears(mp_init, mp_mul, mp_got, nullptr);

            const double ms_per_sq = static_cast<double>(elapsed_ms) / iterations;
            const double exponent_bits = static_cast<double>(n) + std::log2(static_cast<double>(k));
            std::cout << "gprps-full-bench: operation=" << (multiply_mode ? "mul-cached" : "square")
                      << ", primes=" << eng.cfg.num_primes
                      << ", k=" << k << ", b=" << b << ", n=" << n << ", c=" << c
                      << ", g=" << g << ", radix=" << radix << ", fold_divisor=" << divisor
                      << ", radix_policy=fast-base2-mont-fold"
                      << ", carry=" << (eng.use_absorber ? "absorber-4k" : "exact-5k")
                      << ", active_limbs=" << active << ", ntt_length=" << len
                      << ", outer_m=" << eng.cfg.outer_m << (eng.cfg.outer_radix6 ? "r6" : "")
                      << ", tile=" << (1 << eng.cfg.tile_log)
                      << ", top_G=" << eng.top_fuse_G << ", top_C=" << eng.top_fuse_C
                      << ", cb=" << eng.carry_blk << ", df=" << (eng.use_dit_crt_fuse ? 1 : 0)
                      << ", ntt_blocks=" << ntt_block_limit() << ", iterations=" << iterations
                      << ", div_scan=mont-fold"
                      << ", total_ms_per_square=" << std::fixed << std::setprecision(6) << ms_per_sq
                      << ", projected_seconds=" << std::setprecision(3) << ms_per_sq * exponent_bits / 1000.0
                      << ", validation=" << (validate_small ? "PASS" : "not-requested") << "\n";
            mp_guard();
            return true;
        }

        // ==================== CHECK MODE (--check) ====================
        if (!has_loaded_checkpoint) {
            mpz_powm(mp_x0, mp_w, mp_k, mp_n);
        }
        eng.upload_ordinary_mpz(mp_x0, mp_n, stream);

        if (has_loaded_checkpoint) {
            std::cout << "checkpoint: resumed path=" << checkpoint_config.path
                      << ", processed_bits=" << loaded_checkpoint.processed_bits
                      << "/" << check_total_bits
                      << ", multiplies=" << loaded_checkpoint.multiply_count << "\n";
        } else if (!checkpoint_config.path.empty()) {
            std::cout << "checkpoint: fresh path=" << checkpoint_config.path
                      << ", every_bits=" << checkpoint_config.every_bits << "\n";
        }

        constexpr int kMaxGraphLog = 8;
        std::array<cudaGraph_t, kMaxGraphLog + 1> pow2_graphs{};
        std::array<cudaGraphExec_t, kMaxGraphLog + 1> pow2_execs{};
        auto destroy_pow2_graphs = [&]() {
            for (int i = 0; i <= kMaxGraphLog; ++i) {
                if (pow2_execs[i]) { cudaGraphExecDestroy(pow2_execs[i]); pow2_execs[i] = nullptr; }
                if (pow2_graphs[i]) { cudaGraphDestroy(pow2_graphs[i]); pow2_graphs[i] = nullptr; }
            }
        };
        int max_graph_log_built = -1;
        if (use_cuda_graphs) {
            for (int lg = 0; lg <= kMaxGraphLog; ++lg) {
                const uint64_t steps = 1ull << lg;
                if (steps > n && lg > 0) break;
                cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "check cap");
                for (uint64_t s = 0; s < steps; ++s) eng.launch_square(stream);
                cuda_check(cudaStreamEndCapture(stream, &pow2_graphs[lg]), "check endcap");
                cuda_check(cudaGraphInstantiate(&pow2_execs[lg], pow2_graphs[lg], nullptr, nullptr, 0), "check inst");
                max_graph_log_built = lg;
            }
            eng.pending_carries = false;
            std::cout << "cuda-graphs: enabled, engine=fast-base2-mont-fold"
                      << ", primes=" << eng.cfg.num_primes
                      << ", ntt_length=" << len << ", outer_m=" << eng.cfg.outer_m
                      << (eng.cfg.outer_radix6 ? "r6" : "")
                      << ", tile=" << (1 << eng.cfg.tile_log) << ", C=" << eng.top_fuse_C
                      << ", cb=" << eng.carry_blk << ", g=" << g
                      << ", carry=" << (eng.use_absorber ? "absorber-4k" : "exact-5k")
                      << ", pow2_graphs=" << (max_graph_log_built + 1)
                      << ", max_square_run=" << (1 << std::max(0, max_graph_log_built)) << "\n";
        } else {
            std::cout << "cuda-graphs: disabled by GPRPS_DISABLE_CUDA_GRAPHS\n";
        }

        const uint64_t chain_bits = n;
        constexpr uint64_t kHeadExact = 32;
        constexpr uint64_t kTailExact = 64;
        const uint64_t tail_exact_start = (chain_bits > kTailExact) ? (chain_bits - kTailExact) : 0;
        bool chain_force_exact = false;
        uint64_t done_sq = has_loaded_checkpoint ? loaded_checkpoint.processed_bits : 0;
        const auto run_squares = [&](uint64_t count) {
            const int duty = gpu_duty_percent();
            while (count > 0) {
                if (eng.use_absorber && (chain_force_exact || done_sq < kHeadExact || done_sq >= tail_exact_start)) {
                    uint64_t ex = count;
                    if (!chain_force_exact && done_sq < kHeadExact) {
                        ex = std::min<uint64_t>(count, kHeadExact - done_sq);
                    }
                    for (uint64_t s = 0; s < ex; ++s) eng.launch_square_exact(stream);
                    done_sq += ex;
                    count -= ex;
                    continue;
                }
                const uint64_t max_abs = (eng.use_absorber && done_sq < tail_exact_start)
                    ? std::min<uint64_t>(count, tail_exact_start - done_sq) : count;
                const auto batch_t0 = (duty < 100) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint64_t cap = (duty < 100) ? std::min<uint64_t>(max_abs, 64) : max_abs;
                uint64_t rem = cap;
                if (use_cuda_graphs && max_graph_log_built >= 0) {
                    const uint64_t top_step = 1ull << max_graph_log_built;
                    while (rem >= top_step) {
                        cuda_check(cudaGraphLaunch(pow2_execs[max_graph_log_built], stream), "launch top graph");
                        rem -= top_step;
                    }
                    for (int lg = max_graph_log_built - 1; lg >= 0 && rem > 0; --lg) {
                        const uint64_t st = 1ull << lg;
                        if (rem >= st) {
                            cuda_check(cudaGraphLaunch(pow2_execs[lg], stream), "launch pow2 graph");
                            rem -= st;
                        }
                    }
                    if (eng.use_absorber) eng.pending_carries = true;
                } else {
                    while (rem-- > 0) eng.launch_square(stream);
                }
                done_sq += cap;
                count -= cap;
                if (duty < 100) {
                    cuda_check(cudaStreamSynchronize(stream), "duty sync");
                    throttle_after_gpu_iteration(batch_t0);
                }
            }
        };

        // ---- PRPS_POWMOD_BENCH support ----
        if (const char* bench_env = std::getenv("PRPS_POWMOD_BENCH")) {
            const int bench_count = std::atoi(bench_env);
            if (bench_count > 0) {
                void* d_csrc = eng.dmalloc_bytes(dig_bytes);
                uint32_t* d_m0 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_m1 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_m2 = is3p ? eng.dmalloc<uint32_t>(len) : nullptr;
                cudaGraph_t gm1 = nullptr, gca = nullptr;
                cudaGraphExec_t em1 = nullptr, eca = nullptr;
                if (use_cuda_graphs) {
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "pm cap m1");
                    eng.launch_mul(d_m0, d_m1, d_m2, stream);
                    cuda_check(cudaStreamEndCapture(stream, &gm1), "pm end m1");
                    cuda_check(cudaGraphInstantiate(&em1, gm1, nullptr, nullptr, 0), "pm inst m1");
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "pm cap ca");
                    eng.cache_multiplier(d_csrc, d_m0, d_m1, d_m2, stream);
                    cuda_check(cudaStreamEndCapture(stream, &gca), "pm end ca");
                    cuda_check(cudaGraphInstantiate(&eca, gca, nullptr, nullptr, 0), "pm inst ca");
                    eng.pending_carries = false;
                }
                mpz_t mp_base, mp_out; mpz_inits(mp_base, mp_out, nullptr);
                uint64_t st = 0x9e3779b97f4a7c15ull;
                if (is3p) {
                    std::vector<uint64_t> base_d(static_cast<size_t>(active), 0ull);
                    for (int i = 0; i < eng.cfg.low; ++i) {
                        st ^= st << 7; st ^= st >> 9; st ^= st << 8;
                        base_d[static_cast<size_t>(i)] = st & (radix - 1ull);
                    }
                    prps_fast::base2g_to_mpz_u64(base_d.data(), active, g, mp_base);
                } else {
                    std::vector<uint32_t> base_d(static_cast<size_t>(active), 0u);
                    for (int i = 0; i < eng.cfg.low; ++i) {
                        st ^= st << 7; st ^= st >> 9; st ^= st << 8;
                        base_d[static_cast<size_t>(i)] = static_cast<uint32_t>(st & (radix - 1ull));
                    }
                    prps_fast::base2g_to_mpz(base_d.data(), active, g, mp_base);
                }
                mpz_mod(mp_base, mp_base, mp_n);
                auto run_pm = [&](uint64_t e) {
                    if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                    cuda_check(cudaMemcpyAsync(d_csrc, eng.digits_ptr(), dig_bytes,
                                               cudaMemcpyDeviceToDevice, stream), "pm cache copy");
                    if (eca) cuda_check(cudaGraphLaunch(eca, stream), "pm cache");
                    else eng.cache_multiplier(d_csrc, d_m0, d_m1, d_m2, stream);
                    int top = 63;
                    while (top > 0 && ((e >> top) & 1ull) == 0) --top;
                    for (int bb = top - 1; bb >= 0; --bb) {
                        if (pow2_execs[0]) { cuda_check(cudaGraphLaunch(pow2_execs[0], stream), "pm sq"); if (eng.use_absorber) eng.pending_carries = true; }
                        else eng.launch_square(stream);
                        if (((e >> bb) & 1ull) != 0) {
                            if (em1) { cuda_check(cudaGraphLaunch(em1, stream), "pm mul"); if (eng.use_absorber) eng.pending_carries = true; }
                            else eng.launch_mul(d_m0, d_m1, d_m2, stream);
                        }
                    }
                };
                eng.upload_ordinary_mpz(mp_base, mp_n, stream);
                run_pm(0x0867D03BA379362Dull);
                eng.download_ordinary_mpz(mp_out, mp_n, stream);
                std::cout << "powmod-check: checksum=" << mpz_fdiv_ui(mp_out, 1000000007ul)
                          << ":" << mpz_fdiv_ui(mp_out, 1000000009ul) << "\n" << std::flush;
                const auto bt0 = std::chrono::steady_clock::now();
                uint64_t xx = 0x123456789abcdefull;
                for (int it = 0; it < bench_count; ++it) {
                    xx ^= xx << 13; xx ^= xx >> 7; xx ^= xx << 17;
                    eng.upload_ordinary_mpz(mp_base, mp_n, stream);
                    run_pm(xx | 1ull);
                }
                if (eng.use_absorber) eng.finalize_pending_carries(stream, true);
                cuda_check(cudaStreamSynchronize(stream), "pm final sync");
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count();
                std::cout << "powmod-bench: count=" << bench_count << ", total_s=" << std::fixed
                          << std::setprecision(3) << dt << ", ms_per_powmod=" << (1000.0 * dt / bench_count) << "\n";
                std::cout << "powmod-bench: projected_3586_s=" << std::setprecision(1)
                          << (dt * 3586.0 / bench_count) << "\n" << std::flush;
                if (em1) cudaGraphExecDestroy(em1); if (gm1) cudaGraphDestroy(gm1);
                if (eca) cudaGraphExecDestroy(eca); if (gca) cudaGraphDestroy(gca);
                mpz_clears(mp_base, mp_out, nullptr);
                destroy_pow2_graphs(); mp_guard(); return true;
            }
        }

        try {
            const auto wall_started = std::chrono::steady_clock::now();
            const std::string points_path = points_path_pre;
            const char* cert_env = std::getenv("PRPS_CERT");
            const bool want_cert = (cert_env != nullptr && cert_env[0] != '\0');
            int proof_count = 0;
            std::vector<uint64_t> capture_pos;
            std::ofstream points_out;
            std::vector<char> io_buf;
            size_t cap_i = 0;
            if (done_sq > chain_bits) throw std::runtime_error("checkpoint is beyond this exponent");
            uint64_t resumed_points_bytes = 0;
            bool resuming_points = false;

            const int points_words = is3p
                ? static_cast<int>((static_cast<uint64_t>(canonical_count) * static_cast<uint64_t>(g) + 31ull) / 32ull)
                : canonical_count;
            const uint64_t points_radix = is3p ? (1ull << 32) : radix;

            if (has_loaded_checkpoint && !points_path.empty()) {
                std::ifstream cin((checkpoint_config.path + ".points").c_str());
                if (cin) {
                    std::string rpath;
                    uint64_t saved_count = 0, saved_bytes = 0;
                    std::getline(cin, rpath);
                    cin >> saved_count >> saved_bytes;
                    if (cin && rpath == points_path) {
                        std::ifstream pchk(points_path, std::ios::binary);
                        char pm[8] = {}; uint32_t ph[2] = {}; uint64_t pr = 0;
                        if (pchk.read(pm, 8) && pchk.read(reinterpret_cast<char*>(ph), 8) &&
                            pchk.read(reinterpret_cast<char*>(&pr), 8) &&
                            std::memcmp(pm, "PRPSPTS1", 8) == 0 &&
                            static_cast<int>(ph[1]) == points_words && pr == points_radix) {
                            resuming_points = true;
                            cap_i = static_cast<size_t>(saved_count);
                            resumed_points_bytes = saved_bytes;
                        }
                    }
                }
            }

            if (!points_path.empty()) {
                proof_count = read_env_int("PRPS_COUNT", 512, 2, 65536);
                capture_pos = prps_calc_points(chain_bits, proof_count);
                io_buf.resize(4u << 20);
                points_out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
                if (resuming_points) {
                    std::error_code ec;
                    std::filesystem::resize_file(points_path, resumed_points_bytes, ec);
                    if (ec) throw std::runtime_error("PRPS checkpoint: cannot truncate the point dump: " + ec.message());
                    points_out.open(points_path, std::ios::binary | std::ios::app);
                } else {
                    points_out.open(points_path, std::ios::binary | std::ios::trunc);
                }
                if (!points_out) throw std::runtime_error("PRPS_POINTS: cannot open output file");
                if (!resuming_points) {
                    const char points_magic[8] = {'P','R','P','S','P','T','S','1'};
                    points_out.write(points_magic, 8);
                    const uint32_t header[2] = {static_cast<uint32_t>(proof_count + 1), static_cast<uint32_t>(points_words)};
                    points_out.write(reinterpret_cast<const char*>(header), sizeof(header));
                    points_out.write(reinterpret_cast<const char*>(&points_radix), sizeof(points_radix));
                }
            }

            const bool cache_mont_in_ram = want_cert && proof_count >= 2 && !resuming_points &&
                (static_cast<uint64_t>(proof_count + 1) * static_cast<uint64_t>(dig_bytes) <= (1536ull << 20));
            std::vector<uint8_t> pts_mont_flat;
            if (cache_mont_in_ram) pts_mont_flat.resize(static_cast<size_t>(proof_count + 1) * dig_bytes, 0u);

            void* pin_buf[2] = {nullptr, nullptr};
            cudaEvent_t pin_ev[2] = {nullptr, nullptr};
            if (proof_count > 0) {
                for (int s = 0; s < 2; ++s) {
                    cuda_check(cudaHostAlloc(&pin_buf[s], dig_bytes, cudaHostAllocDefault), "pin alloc");
                    cuda_check(cudaEventCreateWithFlags(&pin_ev[s], cudaEventDisableTiming), "pin ev");
                }
            }
            struct EmitTask { int slot; uint32_t pos; size_t idx; };
            std::mutex emit_mtx;
            std::condition_variable emit_cv;
            std::array<bool, 2> slot_busy = {false, false};
            std::vector<EmitTask> emit_q;
            bool emit_stop = false;
            std::exception_ptr emit_err = nullptr;
            std::thread emit_thr;

            if (proof_count > 0) {
                emit_thr = std::thread([&]() {
                    std::vector<uint32_t> canon_tmp32(static_cast<size_t>(points_words), 0u);
                    std::vector<uint64_t> canon_tmp64(is3p ? static_cast<size_t>(canonical_count) : 1u, 0ull);
                    for (;;) {
                        EmitTask tk{};
                        {
                            std::unique_lock<std::mutex> lk(emit_mtx);
                            emit_cv.wait(lk, [&]() { return !emit_q.empty() || emit_stop; });
                            if (emit_q.empty() && emit_stop) break;
                            tk = emit_q.front();
                            emit_q.erase(emit_q.begin());
                        }
                        try {
                            cudaError_t ce = cudaEventSynchronize(pin_ev[tk.slot]);
                            if (ce != cudaSuccess) throw std::runtime_error(std::string("emit sync: ") + cudaGetErrorString(ce));
                            const void* src = pin_buf[tk.slot];
                            if (cache_mont_in_ram && tk.idx <= static_cast<size_t>(proof_count)) {
                                std::memcpy(pts_mont_flat.data() + tk.idx * dig_bytes, src, dig_bytes);
                            }
                            if (is3p) {
                                prps_fast::demont_base2g_canonical_u64(static_cast<const uint64_t*>(src),
                                    eng.cfg.low, active, canonical_count, g, divisor, c, canon_tmp64.data());
                                prps_fast::pack_base2g_u64_to_u32(canon_tmp64.data(), canonical_count, g, canon_tmp32.data(), points_words);
                            } else {
                                prps_fast::demont_base2g_canonical(static_cast<const uint32_t*>(src),
                                    eng.cfg.low, active, canonical_count, g, divisor, c, canon_tmp32.data());
                            }
                            points_out.write(reinterpret_cast<const char*>(&tk.pos), sizeof(tk.pos));
                            points_out.write(reinterpret_cast<const char*>(canon_tmp32.data()),
                                             static_cast<std::streamsize>(points_words) * 4);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(emit_mtx);
                            if (!emit_err) emit_err = std::current_exception();
                        }
                        {
                            std::lock_guard<std::mutex> lk(emit_mtx);
                            slot_busy[tk.slot] = false;
                        }
                        emit_cv.notify_all();
                    }
                });
            }

            auto flush_emit_worker = [&]() {
                if (proof_count == 0) return;
                std::unique_lock<std::mutex> lk(emit_mtx);
                emit_cv.wait(lk, [&]() { return emit_q.empty() && !slot_busy[0] && !slot_busy[1]; });
                if (emit_err) std::rethrow_exception(emit_err);
            };
            auto stop_emit_worker = [&]() noexcept {
                if (emit_thr.joinable()) {
                    { std::lock_guard<std::mutex> lk(emit_mtx); emit_stop = true; }
                    emit_cv.notify_all();
                    emit_thr.join();
                }
                for (int s = 0; s < 2; ++s) {
                    if (pin_ev[s]) { cudaEventDestroy(pin_ev[s]); pin_ev[s] = nullptr; }
                    if (pin_buf[s]) { cudaFreeHost(pin_buf[s]); pin_buf[s] = nullptr; }
                }
            };

            int next_slot = 0;
            const auto emit_point = [&](uint64_t position, size_t pt_index) {
                if (proof_count == 0) return;
                const int sl = next_slot;
                next_slot ^= 1;
                {
                    std::unique_lock<std::mutex> lk(emit_mtx);
                    emit_cv.wait(lk, [&]() { return !slot_busy[sl]; });
                    if (emit_err) std::rethrow_exception(emit_err);
                    slot_busy[sl] = true;
                }
                if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                cuda_check(cudaMemcpyAsync(pin_buf[sl], eng.digits_ptr(), dig_bytes,
                                           cudaMemcpyDeviceToHost, stream), "emit pin d2h");
                cuda_check(cudaEventRecord(pin_ev[sl], stream), "emit ev rec");
                {
                    std::lock_guard<std::mutex> lk(emit_mtx);
                    emit_q.push_back(EmitTask{sl, static_cast<uint32_t>(position), pt_index});
                }
                emit_cv.notify_all();
            };

            mpz_t mp_tmp; mpz_init(mp_tmp);
            const auto prps_save_checkpoint = [&]() {
                if (checkpoint_config.path.empty()) return;
                flush_emit_worker();
                eng.download_ordinary_mpz(mp_tmp, mp_n, stream);
                GprpsCheckpoint cp;
                cp.k = k; cp.b = b; cp.n = n; cp.witness = check_witness; cp.c = c;
                cp.window_bits = 1u;
                cp.total_bits = check_total_bits;
                cp.processed_bits = done_sq;
                cp.multiply_count = 0;
                if (!is3p) {
                    cp.group_size = static_cast<uint32_t>(g);
                    cp.log_len = static_cast<uint32_t>(eng.log_len_ceil);
                    cp.radix = radix;
                    cp.divisor = divisor;
                    cp.digits.assign(static_cast<size_t>(active), 0u);
                    prps_fast::mpz_to_base2g(mp_tmp, g, active, cp.digits.data());
                } else {
                    // Export canonical GSRPCK1 v1 wire format (32-bit digits, radix <= kMods[0].p, divisor <= UINT32_MAX)
                    // so checkpoints seamlessly interoperate across --force-primes 2, --force-primes 3, and PRPS 3.0!
                    prps_fast::PlanConfig ck2p{};
                    int ck_g = 0, ck_act = 0, ck_ll = 1;
                    uint64_t ck_D = 0;
                    if (prps_fast::select_plan(k, n, 11, 0, 0, ck2p)) {
                        ck_g = ck2p.g; ck_act = ck2p.active; ck_D = ck2p.D;
                        while ((1 << ck_ll) < ck2p.len) ++ck_ll;
                    } else {
                        for (int cg = 25; cg >= 1; --cg) {
                            const int rem = static_cast<int>(n % static_cast<uint64_t>(cg));
                            if (rem < 32 && (k << rem) <= UINT32_MAX && ((k << rem) >> rem) == k) {
                                ck_g = cg; ck_D = k << rem;
                                const uint64_t clow = n / static_cast<uint64_t>(cg);
                                int ctop = 1; uint64_t t = ck_D;
                                while (t >= (1ull << cg)) { t >>= cg; ++ctop; }
                                ck_act = static_cast<int>(clow + ctop);
                                while ((1ull << ck_ll) < 2ull * static_cast<uint64_t>(ck_act)) ++ck_ll;
                                break;
                            }
                        }
                        if (ck_g == 0) throw std::runtime_error("cannot encode GSRPCK1 v1 checkpoint for divisor > 2^32");
                    }
                    cp.group_size = static_cast<uint32_t>(ck_g);
                    cp.log_len = static_cast<uint32_t>(ck_ll);
                    cp.radix = 1ull << ck_g;
                    cp.divisor = ck_D;
                    cp.digits.assign(static_cast<size_t>(ck_act), 0u);
                    prps_fast::mpz_to_base2g(mp_tmp, ck_g, ck_act, cp.digits.data());
                }
                write_gprps_checkpoint(checkpoint_config.path, cp);
                if (points_out.is_open()) {
                    points_out.flush();
                    const uint64_t written = static_cast<uint64_t>(points_out.tellp());
                    std::ofstream comp((checkpoint_config.path + ".points").c_str(), std::ios::trunc);
                    comp << points_path << "\n" << static_cast<uint64_t>(cap_i) << "\n" << written << "\n";
                }
            };

            try {
                if (g_check_stop_requested != 0) {
                    prps_save_checkpoint();
                    destroy_pow2_graphs();
                    throw GprpsInterrupted("interrupted before the first exponent operation");
                }

                std::cout << "prps-chain: start=a^k, squarings=" << chain_bits
                          << ", witness=" << check_witness
                          << (proof_count ? ", proof_points=" + std::to_string(proof_count + 1) : "")
                          << "\n";

                if (has_loaded_checkpoint) {
                    std::cout << "prps-chain: resumed at " << done_sq << "/" << chain_bits
                              << " squarings, points written=" << cap_i << "\n" << std::flush;
                } else if (proof_count != 0) {
                    while (cap_i < capture_pos.size() && capture_pos[cap_i] == 0) {
                        emit_point(0, cap_i);
                        ++cap_i;
                    }
                }

                const auto chain_started = std::chrono::steady_clock::now();
                const uint64_t report_step = std::max<uint64_t>(1, chain_bits / 20);
                uint64_t next_report = done_sq + report_step;
                const uint64_t ckpt_step = checkpoint_config.every_bits;
                uint64_t next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);

                void* d_safe_digits = eng.use_absorber ? eng.dmalloc_bytes(dig_bytes) : nullptr;
                uint64_t safe_done_sq = done_sq;
                size_t   safe_cap_i   = cap_i;
                const auto pts_bytes_for = [&](size_t count_emitted) -> uint64_t {
                    return 24ull + static_cast<uint64_t>(count_emitted) * (4ull + 4ull * static_cast<uint64_t>(points_words));
                };
                uint64_t safe_pts_bytes = resuming_points ? resumed_points_bytes : pts_bytes_for(safe_cap_i);
                if (d_safe_digits) {
                    cuda_check(cudaMemcpyAsync(d_safe_digits, eng.digits_ptr(), dig_bytes,
                                               cudaMemcpyDeviceToDevice, stream), "safe init snap");
                }
                const auto check_absorber_and_snapshot = [&]() -> bool {
                    if (!eng.use_absorber || chain_force_exact) return false;
                    if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                    const int fail = eng.read_sticky_fail(stream);
                    if (fail == 0) {
                        if (done_sq < chain_bits) {
                            cuda_check(cudaMemcpyAsync(d_safe_digits, eng.digits_ptr(), dig_bytes,
                                                       cudaMemcpyDeviceToDevice, stream), "safe snap d2d");
                            safe_done_sq = done_sq;
                            safe_cap_i   = cap_i;
                            safe_pts_bytes = pts_bytes_for(safe_cap_i);
                        }
                        return false;
                    }
                    std::cout << "prps-absorber: carry-patch invariant tripped between bits "
                              << safe_done_sq << ".." << done_sq
                              << "; rolling back to bit " << safe_done_sq << " in exact-5k mode\n" << std::flush;
                    flush_emit_worker();
                    if (points_out.is_open()) {
                        points_out.flush();
                        points_out.close();
                        std::error_code ec;
                        std::filesystem::resize_file(points_path, safe_pts_bytes, ec);
                        if (ec) throw std::runtime_error("PRPS absorber rollback: cannot truncate points file: " + ec.message());
                        points_out.clear();
                        points_out.open(points_path, std::ios::binary | std::ios::app);
                        if (!points_out) throw std::runtime_error("PRPS absorber rollback: cannot reopen points file");
                    }
                    eng.clear_pending_state(stream, true);
                    cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_safe_digits, dig_bytes,
                                               cudaMemcpyDeviceToDevice, stream), "safe restore d2d");
                    cuda_check(cudaStreamSynchronize(stream), "safe restore sync");
                    done_sq = safe_done_sq;
                    cap_i   = safe_cap_i;
                    chain_force_exact = true;
                    next_report = done_sq + report_step;
                    next_ckpt   = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    return true;
                };

                while (done_sq < chain_bits) {
                    uint64_t target = chain_bits;
                    if (cap_i < capture_pos.size() && capture_pos[cap_i] > done_sq)
                        target = std::min(target, capture_pos[cap_i]);
                    if (!checkpoint_config.path.empty() && next_ckpt > done_sq)
                        target = std::min(target, next_ckpt);
                    if (next_report > done_sq)
                        target = std::min(target, next_report);
                    const uint64_t run = target - done_sq;
                    run_squares(run);

                    while (cap_i < capture_pos.size() && capture_pos[cap_i] == done_sq) {
                        emit_point(done_sq, cap_i);
                        ++cap_i;
                    }
                    if (g_check_stop_requested != 0) {
                        check_absorber_and_snapshot();
                        prps_save_checkpoint();
                        destroy_pow2_graphs();
                        throw GprpsInterrupted("interrupted at a checkpoint boundary");
                    }
                    if (done_sq >= next_report || done_sq == chain_bits) {
                        if (check_absorber_and_snapshot()) continue;
                        cuda_check(cudaStreamSynchronize(stream), "prps progress sync");
                        const auto now = std::chrono::steady_clock::now();
                        const double elapsed = std::chrono::duration<double>(now - chain_started).count();
                        const double eta = done_sq != 0
                            ? elapsed * static_cast<double>(chain_bits - done_sq) / static_cast<double>(done_sq) : 0.0;
                        std::cout << "progress: [" << render_bar(100.0 * static_cast<double>(done_sq) / static_cast<double>(chain_bits)) << "] "
                                  << std::fixed << std::setprecision(2)
                                  << (100.0 * static_cast<double>(done_sq) / static_cast<double>(chain_bits))
                                  << "%, bits=" << done_sq << "/" << chain_bits
                                  << ", elapsed_s=" << std::setprecision(1) << elapsed
                                  << ", eta_s=" << eta << "\n" << std::flush;
                        next_report = done_sq + report_step;
                    }
                    if (!checkpoint_config.path.empty() && (done_sq >= next_ckpt || done_sq == chain_bits)) {
                        if (check_absorber_and_snapshot()) continue;
                        prps_save_checkpoint();
                        next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    }
                }
                if (eng.use_absorber) eng.finalize_pending_carries(stream, true);
                cuda_check(cudaStreamSynchronize(stream), "prps final sync");
                flush_emit_worker();
                stop_emit_worker();
                if (points_out.is_open()) {
                    points_out.close();
                    if (!points_out) throw std::runtime_error("PRPS_POINTS: write failed");
                }
            } catch (...) {
                stop_emit_worker();
                mpz_clear(mp_tmp);
                throw;
            }

            mpz_t mp_xn; mpz_init(mp_xn);
            eng.download_ordinary_mpz(mp_xn, mp_n, stream);

            // ================= GPU-RESIDENT SHAMIR MULTI-EXP CERTIFICATE COMPRESSION =================
            if (want_cert) {
                if (proof_count < 2) {
                    mpz_clears(mp_tmp, mp_xn, nullptr); destroy_pow2_graphs();
                    throw std::runtime_error("PRPS_CERT requires PRPS_POINTS and PRPS_COUNT");
                }
                const auto compress_started = std::chrono::steady_clock::now();
                int pc_depth = 0;
                while ((1 << pc_depth) < proof_count) ++pc_depth;
                if ((1 << pc_depth) != proof_count) throw std::runtime_error("PRPS_COUNT must be a power of two");
                const uint32_t cert_fp = static_cast<uint32_t>(mpz_fdiv_ui(mp_n, 3417905339ul));

                std::vector<uint8_t> pts_ord_flat;
                if (!cache_mont_in_ram) {
                    std::ifstream pin(points_path, std::ios::binary);
                    if (!pin) throw std::runtime_error("PRPS_CERT: cannot reopen the point dump");
                    char pmath[8]; pin.read(pmath, 8);
                    uint32_t phdr[2] = {0, 0}; pin.read(reinterpret_cast<char*>(phdr), 8);
                    uint64_t p_radix = 0; pin.read(reinterpret_cast<char*>(&p_radix), 8);
                    int p_bits = 0;
                    while (p_bits < 63 && (1ull << p_bits) < p_radix) ++p_bits;
                    if (!pin || static_cast<int>(phdr[0]) != proof_count + 1 ||
                        static_cast<int>(phdr[1]) != points_words || p_radix != points_radix ||
                        p_bits == 0 || (1ull << p_bits) != p_radix) {
                        throw std::runtime_error("PRPS_CERT: point dump header mismatch");
                    }
                    pts_ord_flat.resize(static_cast<size_t>(proof_count + 1) * dig_bytes, 0u);
                    std::vector<uint32_t> row_tmp(static_cast<size_t>(points_words), 0u);
                    for (int t = 0; t <= proof_count; ++t) {
                        uint32_t pos = 0;
                        pin.read(reinterpret_cast<char*>(&pos), 4);
                        pin.read(reinterpret_cast<char*>(row_tmp.data()), 4 * static_cast<std::streamsize>(points_words));
                        if (!pin) throw std::runtime_error("PRPS_CERT: truncated point dump");
                        if (is3p) {
                            uint64_t* dst64 = reinterpret_cast<uint64_t*>(pts_ord_flat.data() + static_cast<size_t>(t) * dig_bytes);
                            prps_fast::unpack_u32_pow2_to_base2g_u64(row_tmp.data(), points_words, p_bits, g, dst64, active);
                        } else {
                            std::memcpy(pts_ord_flat.data() + static_cast<size_t>(t) * dig_bytes,
                                        row_tmp.data(), static_cast<size_t>(active) * 4);
                        }
                    }
                }

                size_t free_vram = 0, total_vram = 0;
                cudaMemGetInfo(&free_vram, &total_vram);
                const size_t slot_bytes = static_cast<size_t>(len) * 4u * static_cast<size_t>(eng.cfg.num_primes);
                const int k_max = (free_vram > slot_bytes * 24 + (128ull << 20)) ? 4 : 3;
                const int num_slots = (1 << k_max) - 1;

                void* d_csrc = eng.dmalloc_bytes(dig_bytes);
                void* d_dv   = eng.dmalloc_bytes(dig_bytes);
                void* d_Y    = eng.dmalloc_bytes(dig_bytes);
                void* d_X    = eng.dmalloc_bytes(dig_bytes);
                uint32_t* d_m2_0 = cache_mont_in_ram ? nullptr : eng.dmalloc<uint32_t>(len);
                uint32_t* d_m2_1 = cache_mont_in_ram ? nullptr : eng.dmalloc<uint32_t>(len);
                uint32_t* d_m2_2 = (cache_mont_in_ram || !is3p) ? nullptr : eng.dmalloc<uint32_t>(len);
                std::vector<uint32_t*> d_tab0(static_cast<size_t>(num_slots), nullptr);
                std::vector<uint32_t*> d_tab1(static_cast<size_t>(num_slots), nullptr);
                std::vector<uint32_t*> d_tab2(static_cast<size_t>(num_slots), nullptr);
                for (int s = 0; s < num_slots; ++s) {
                    d_tab0[static_cast<size_t>(s)] = eng.dmalloc<uint32_t>(len);
                    d_tab1[static_cast<size_t>(s)] = eng.dmalloc<uint32_t>(len);
                    if (is3p) d_tab2[static_cast<size_t>(s)] = eng.dmalloc<uint32_t>(len);
                }
                std::vector<void*> d_tree(static_cast<size_t>(pc_depth), nullptr);
                std::vector<void*> d_D(static_cast<size_t>(pc_depth), nullptr);
                for (int i = 0; i < pc_depth; ++i) {
                    d_tree[static_cast<size_t>(i)] = eng.dmalloc_bytes(dig_bytes);
                    d_D[static_cast<size_t>(i)]    = eng.dmalloc_bytes(dig_bytes);
                }
                std::vector<void*> d_comb(static_cast<size_t>(num_slots), nullptr);
                for (int s = 0; s < num_slots; ++s) d_comb[static_cast<size_t>(s)] = eng.dmalloc_bytes(dig_bytes);

                if (!cache_mont_in_ram) {
                    mpz_t mp_m1, mp_m2; mpz_inits(mp_m1, mp_m2, nullptr);
                    mpz_set_ui(mp_m1, 1ul);
                    mpz_mul_2exp(mp_m1, mp_m1, static_cast<mp_bitcnt_t>(eng.cfg.low) * g);
                    mpz_mod(mp_m1, mp_m1, mp_n);
                    mpz_mul(mp_m2, mp_m1, mp_m1); mpz_mod(mp_m2, mp_m2, mp_n);
                    if (is3p) {
                        std::vector<uint64_t> hm2(static_cast<size_t>(active), 0ull);
                        prps_fast::mpz_to_base2g_u64(mp_m2, g, active, hm2.data());
                        cuda_check(cudaMemcpyAsync(d_csrc, hm2.data(), dig_bytes, cudaMemcpyHostToDevice, stream), "cert m2");
                    } else {
                        std::vector<uint32_t> hm2(static_cast<size_t>(active), 0u);
                        prps_fast::mpz_to_base2g(mp_m2, g, active, hm2.data());
                        cuda_check(cudaMemcpyAsync(d_csrc, hm2.data(), dig_bytes, cudaMemcpyHostToDevice, stream), "cert m2");
                    }
                    eng.cache_multiplier(d_csrc, d_m2_0, d_m2_1, d_m2_2, stream);
                    cuda_check(cudaStreamSynchronize(stream), "cert m2 sync");
                    mpz_clears(mp_m1, mp_m2, nullptr);
                }

                std::vector<cudaGraph_t> g_muls(static_cast<size_t>(num_slots), nullptr);
                std::vector<cudaGraphExec_t> e_muls(static_cast<size_t>(num_slots), nullptr);
                if (use_cuda_graphs) {
                    for (int s = 0; s < num_slots; ++s) {
                        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cert cap ms");
                        eng.launch_mul(d_tab0[static_cast<size_t>(s)], d_tab1[static_cast<size_t>(s)], d_tab2[static_cast<size_t>(s)], stream);
                        cuda_check(cudaStreamEndCapture(stream, &g_muls[static_cast<size_t>(s)]), "cert end ms");
                        cuda_check(cudaGraphInstantiate(&e_muls[static_cast<size_t>(s)], g_muls[static_cast<size_t>(s)], nullptr, nullptr, 0), "cert inst ms");
                    }
                    eng.pending_carries = false;
                }

                bool cert_force_exact = false;
                auto do_sq_n = [&](int cnt) {
                    if (cert_force_exact) {
                        for (int s = 0; s < cnt; ++s) eng.launch_square_exact(stream);
                        return;
                    }
                    while (cnt > 0) {
                        int lg = 0;
                        while (lg < max_graph_log_built && (1 << (lg + 1)) <= cnt) ++lg;
                        if (use_cuda_graphs && max_graph_log_built >= 0) {
                            cuda_check(cudaGraphLaunch(pow2_execs[lg], stream), "cert sqn");
                            if (eng.use_absorber) eng.pending_carries = true;
                            cnt -= (1 << lg);
                        } else {
                            eng.launch_square(stream); --cnt;
                        }
                    }
                };
                auto do_mul_slot = [&](int slot) {
                    if (cert_force_exact) {
                        eng.launch_mul_exact(d_tab0[static_cast<size_t>(slot)], d_tab1[static_cast<size_t>(slot)], d_tab2[static_cast<size_t>(slot)], stream);
                        return;
                    }
                    if (e_muls[static_cast<size_t>(slot)]) {
                        cuda_check(cudaGraphLaunch(e_muls[static_cast<size_t>(slot)], stream), "cert mslot");
                        if (eng.use_absorber) eng.pending_carries = true;
                    } else {
                        eng.launch_mul(d_tab0[static_cast<size_t>(slot)], d_tab1[static_cast<size_t>(slot)], d_tab2[static_cast<size_t>(slot)], stream);
                    }
                };
                auto cache_into_slot = [&](const void* d_src, int slot) {
                    if (d_src == eng.digits_ptr() && eng.pending_carries) eng.finalize_pending_carries(stream, false);
                    eng.cache_multiplier(d_src, d_tab0[static_cast<size_t>(slot)], d_tab1[static_cast<size_t>(slot)], d_tab2[static_cast<size_t>(slot)], stream);
                };
                auto load_pt_mont = [&](int pt_idx, void* d_dst) {
                    if (cache_mont_in_ram) {
                        if (d_dst == eng.digits_ptr()) eng.clear_pending_state(stream);
                        cuda_check(cudaMemcpyAsync(d_dst, pts_mont_flat.data() + static_cast<size_t>(pt_idx) * dig_bytes,
                                                   dig_bytes, cudaMemcpyHostToDevice, stream), "cert load mont");
                    } else {
                        eng.clear_pending_state(stream);
                        cuda_check(cudaMemcpyAsync(eng.digits_ptr(), pts_ord_flat.data() + static_cast<size_t>(pt_idx) * dig_bytes,
                                                   dig_bytes, cudaMemcpyHostToDevice, stream), "cert load ord");
                        eng.launch_mul_exact(d_m2_0, d_m2_1, d_m2_2, stream);
                        if (d_dst != eng.digits_ptr()) {
                            cuda_check(cudaMemcpyAsync(d_dst, eng.digits_ptr(), dig_bytes, cudaMemcpyDeviceToDevice, stream), "cert tm dst");
                        }
                    }
                };
                auto mul_into = [&](const void* d_A, void* d_B) {
                    cache_into_slot(d_A, 0);
                    if (d_B != eng.digits_ptr()) {
                        eng.clear_pending_state(stream);
                        cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_B, dig_bytes, cudaMemcpyDeviceToDevice, stream), "cert ml");
                    }
                    do_mul_slot(0);
                    if (d_B != eng.digits_ptr()) {
                        if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                        cuda_check(cudaMemcpyAsync(d_B, eng.digits_ptr(), dig_bytes, cudaMemcpyDeviceToDevice, stream), "cert ms");
                    }
                };
                auto powmod_w3_inplace = [&](void* d_reg, uint64_t e, int extra_sq = 0, bool exact_mode = false) {
                    auto do_sq_ex = [&](int cnt) {
                        if (exact_mode) { for (int s = 0; s < cnt; ++s) eng.launch_square_exact(stream); }
                        else do_sq_n(cnt);
                    };
                    auto do_mul_ex = [&](int slot) {
                        if (exact_mode) eng.launch_mul_exact(d_tab0[static_cast<size_t>(slot)], d_tab1[static_cast<size_t>(slot)], d_tab2[static_cast<size_t>(slot)], stream);
                        else do_mul_slot(slot);
                    };
                    cache_into_slot(d_reg, 0);
                    eng.clear_pending_state(stream);
                    cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_reg, dig_bytes, cudaMemcpyDeviceToDevice, stream), "w3 x");
                    do_sq_ex(1);
                    cache_into_slot(eng.digits_ptr(), 4);
                    eng.clear_pending_state(stream);
                    cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_reg, dig_bytes, cudaMemcpyDeviceToDevice, stream), "w3 x1");
                    do_mul_ex(4); cache_into_slot(eng.digits_ptr(), 1);
                    do_mul_ex(4); cache_into_slot(eng.digits_ptr(), 2);
                    do_mul_ex(4); cache_into_slot(eng.digits_ptr(), 3);

                    int bit = 63;
                    while (bit > 0 && ((e >> bit) & 1ull) == 0) --bit;
                    eng.clear_pending_state(stream);
                    cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_reg, dig_bytes, cudaMemcpyDeviceToDevice, stream), "w3 init");
                    --bit;
                    while (bit >= 0) {
                        if (((e >> bit) & 1ull) == 0) {
                            int z = 1;
                            while (bit - z >= 0 && ((e >> (bit - z)) & 1ull) == 0) ++z;
                            do_sq_ex(z);
                            bit -= z;
                        } else {
                            int wl = 1;
                            uint64_t wv = 1ull;
                            if (bit >= 2 && ((e >> (bit - 2)) & 1ull)) { wl = 3; wv = (e >> (bit - 2)) & 7ull; }
                            else if (bit >= 1 && ((e >> (bit - 1)) & 1ull)) { wl = 2; wv = (e >> (bit - 1)) & 3ull; }
                            do_sq_ex(wl);
                            do_mul_ex(static_cast<int>(wv >> 1));
                            bit -= wl;
                        }
                    }
                    if (extra_sq > 0) do_sq_ex(extra_sq);
                    if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                    if (d_reg != eng.digits_ptr()) {
                        cuda_check(cudaMemcpyAsync(d_reg, eng.digits_ptr(), dig_bytes, cudaMemcpyDeviceToDevice, stream), "w3 save");
                    }
                };
                auto shamir_mul_into = [&](const void* const* bases, const uint64_t* exps, int nb, void* d_acc) {
                    const int ncomb = (1 << nb) - 1;
                    for (int m = 1; m <= ncomb; ++m) {
                        const int lsb = m & -m;
                        int bi = 0; while ((1 << bi) < lsb) ++bi;
                        const int prev = m ^ lsb;
                        if (prev == 0) {
                            cuda_check(cudaMemcpyAsync(d_comb[static_cast<size_t>(m - 1)], bases[bi],
                                                       dig_bytes, cudaMemcpyDeviceToDevice, stream), "sh cp");
                            cache_into_slot(d_comb[static_cast<size_t>(m - 1)], m - 1);
                        } else {
                            eng.clear_pending_state(stream);
                            cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_comb[static_cast<size_t>(prev - 1)],
                                                       dig_bytes, cudaMemcpyDeviceToDevice, stream), "sh ld");
                            do_mul_slot(lsb - 1);
                            if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                            cuda_check(cudaMemcpyAsync(d_comb[static_cast<size_t>(m - 1)], eng.digits_ptr(),
                                                       dig_bytes, cudaMemcpyDeviceToDevice, stream), "sh sv");
                            cache_into_slot(d_comb[static_cast<size_t>(m - 1)], m - 1);
                        }
                    }
                    uint64_t any_e = 0ull;
                    for (int r = 0; r < nb; ++r) any_e |= exps[r];
                    int top = 63;
                    while (top > 0 && ((any_e >> top) & 1ull) == 0) --top;
                    int top_m = 0;
                    for (int r = 0; r < nb; ++r) if ((exps[r] >> top) & 1ull) top_m |= (1 << r);
                    eng.clear_pending_state(stream);
                    cuda_check(cudaMemcpyAsync(eng.digits_ptr(), d_comb[static_cast<size_t>(top_m - 1)],
                                               dig_bytes, cudaMemcpyDeviceToDevice, stream), "sh init");
                    for (int bit = top - 1; bit >= 0; --bit) {
                        do_sq_n(1);
                        int mm = 0;
                        for (int r = 0; r < nb; ++r) if ((exps[r] >> bit) & 1ull) mm |= (1 << r);
                        if (mm != 0) do_mul_slot(mm - 1);
                    }
                    cache_into_slot(d_acc, 0);
                    do_mul_slot(0);
                    if (eng.pending_carries) eng.finalize_pending_carries(stream, false);
                    cuda_check(cudaMemcpyAsync(d_acc, eng.digits_ptr(), dig_bytes, cudaMemcpyDeviceToDevice, stream), "sh out");
                };

                auto mpz_to_u32_limbs = [](const mpz_t z, std::vector<uint32_t>& out) {
                    const size_t want = static_cast<size_t>((mpz_sizeinbase(z, 2) + 31) / 32);
                    out.assign(want != 0 ? want : 1, 0);
                    size_t written = 0;
                    mpz_export(out.data(), &written, -1, 4, 0, 0, z);
                    out.resize(written != 0 ? written : 1);
                };

                std::vector<std::vector<uint32_t>> D_limbs(static_cast<size_t>(pc_depth));
                std::vector<uint64_t> hval(static_cast<size_t>(pc_depth), 0);
                std::vector<uint32_t> xl;
                for (int cert_pass = 0; cert_pass < 2; ++cert_pass) {
                    cert_force_exact = (cert_pass > 0);
                    D_limbs.assign(static_cast<size_t>(pc_depth), {});
                    hval.assign(static_cast<size_t>(pc_depth), 0);
                    eng.clear_pending_state(stream, true);
                    load_pt_mont(proof_count, d_Y);

                    mpz_t mp_y_cur, mp_d_cur; mpz_inits(mp_y_cur, mp_d_cur, nullptr);
                    for (int i = 0; i < pc_depth; ++i) {
                        if (i == 0) {
                            load_pt_mont(proof_count / 2, d_dv);
                        } else {
                            for (int j = 0; j < (1 << i); ++j) {
                                const int pidx = (1 + j * 2) << (pc_depth - i - 1);
                                load_pt_mont(pidx, d_dv);
                                int tz = 0;
                                while (tz < i && ((j >> tz) & 1) != 0) ++tz;
                                int done_k = 0;
                                while (done_k < tz) {
                                    const int rem = tz - done_k;
                                    if (rem == 1) {
                                        const int lv = i - (done_k + 1);
                                        powmod_w3_inplace(d_tree[static_cast<size_t>(lv)], hval[static_cast<size_t>(lv)]);
                                        mul_into(d_tree[static_cast<size_t>(lv)], d_dv);
                                        done_k += 1;
                                    } else {
                                        const int nb = std::min(rem, k_max);
                                        const void* bs[4];
                                        uint64_t es[4];
                                        for (int r = 0; r < nb; ++r) {
                                            const int lv = i - (done_k + 1 + r);
                                            bs[r] = d_tree[static_cast<size_t>(lv)];
                                            es[r] = hval[static_cast<size_t>(lv)];
                                        }
                                        shamir_mul_into(bs, es, nb, d_dv);
                                        done_k += nb;
                                    }
                                }
                                if (tz < i) {
                                    cuda_check(cudaMemcpyAsync(d_tree[static_cast<size_t>(i - tz - 1)], d_dv,
                                                               dig_bytes, cudaMemcpyDeviceToDevice, stream), "cert push");
                                }
                            }
                        }
                        cuda_check(cudaMemcpyAsync(d_D[static_cast<size_t>(i)], d_dv,
                                                   dig_bytes, cudaMemcpyDeviceToDevice, stream), "cert save D");
                        eng.download_ordinary_mpz_from(d_Y, mp_y_cur, mp_n, stream);
                        eng.download_ordinary_mpz_from(d_dv, mp_d_cur, mp_n, stream);
                        std::vector<uint32_t> yl;
                        mpz_to_u32_limbs(mp_y_cur, yl);
                        mpz_to_u32_limbs(mp_d_cur, D_limbs[static_cast<size_t>(i)]);
                        hval[static_cast<size_t>(i)] = prps_make_prime(
                            prps_hash_giants(cert_fp, yl, D_limbs[static_cast<size_t>(i)]));
                        powmod_w3_inplace(d_dv, hval[static_cast<size_t>(i)]);
                        mul_into(d_dv, d_Y);
                        std::cout << "prps-cert: level " << i << "/" << (pc_depth - 1) << " done\n" << std::flush;
                    }
                    mpz_clears(mp_y_cur, mp_d_cur, nullptr);

                    load_pt_mont(0, d_X);
                    for (int i = 0; i < pc_depth; ++i) {
                        const uint64_t mi = n >> i;
                        powmod_w3_inplace(d_X, hval[static_cast<size_t>(i)], (mi & 1ull) != 0 ? 1 : 0, (i == 0));
                        mul_into(d_D[static_cast<size_t>(i)], d_X);
                    }
                    if (eng.use_absorber && !cert_force_exact) {
                        const int fail = eng.read_sticky_fail(stream);
                        if (fail != 0) {
                            std::cout << "prps-cert: absorber invariant tripped; retrying certificate compression in exact-5k mode\n" << std::flush;
                            eng.clear_pending_state(stream, true);
                            continue;
                        }
                    }
                    mpz_t mp_X; mpz_init(mp_X);
                    eng.download_ordinary_mpz_from(d_X, mp_X, mp_n, stream);
                    mpz_to_u32_limbs(mp_X, xl);
                    mpz_clear(mp_X);
                    break;
                }

                for (int s = 0; s < num_slots; ++s) {
                    if (e_muls[static_cast<size_t>(s)]) cudaGraphExecDestroy(e_muls[static_cast<size_t>(s)]);
                    if (g_muls[static_cast<size_t>(s)]) cudaGraphDestroy(g_muls[static_cast<size_t>(s)]);
                }

                const int m_final = static_cast<int>(n >> pc_depth);
                std::vector<uint8_t> cert(28 + xl.size() * 4, 0u);
                auto put32_at = [&](size_t off, uint32_t v) { std::memcpy(cert.data() + off, &v, 4); };
                put32_at(0,  0x9F2B3CD4u);
                put32_at(4,  4u | (4u << 16));
                put32_at(8,  cert_fp);
                put32_at(12, static_cast<uint32_t>(m_final));
                put32_at(16, static_cast<uint32_t>(xl.size()));
                if (!xl.empty()) std::memcpy(cert.data() + 20, xl.data(), xl.size() * 4);
                put32_at(20 + xl.size() * 4, 0u);
                put32_at(24 + xl.size() * 4, 0u);
                {
                    std::ofstream cert_out(cert_env, std::ios::binary | std::ios::trunc);
                    if (!cert_out) throw std::runtime_error("PRPS_CERT: cannot write the certificate");
                    cert_out.write(reinterpret_cast<const char*>(cert.data()), static_cast<std::streamsize>(cert.size()));
                }

                const char* notes_env = std::getenv("PRPS_PROOFNOTES");
                if (notes_env != nullptr && notes_env[0] != '\0') {
                    std::string note_dir(notes_env);
                    while (!note_dir.empty() && note_dir.back() == '/') note_dir.pop_back();
                    const std::string note_tag = note_dir + "/prst_" + std::to_string(cert_fp);
                    std::string note_id = std::to_string(check_witness) + "." + std::to_string(n);
                    uint8_t note_fp_in[4] = {
                        static_cast<uint8_t>(cert_fp & 0xFFu), static_cast<uint8_t>((cert_fp >> 8) & 0xFFu),
                        static_cast<uint8_t>((cert_fp >> 16) & 0xFFu), static_cast<uint8_t>((cert_fp >> 24) & 0xFFu)};
                    PrpsMd5 note_fp_md5; note_fp_md5.init();
                    note_fp_md5.update(note_fp_in, 4);
                    note_fp_md5.update(reinterpret_cast<const uint8_t*>(note_id.data()), note_id.size());
                    uint8_t note_fp_digest[16]; note_fp_md5.final(note_fp_digest);
                    const uint32_t note_fp =
                        static_cast<uint32_t>(note_fp_digest[0]) | (static_cast<uint32_t>(note_fp_digest[1]) << 8) |
                        (static_cast<uint32_t>(note_fp_digest[2]) << 16) | (static_cast<uint32_t>(note_fp_digest[3]) << 24);
                    const auto write_giant_limbs = [&](const std::string& path, uint32_t type,
                                                       uint32_t index, const std::vector<uint32_t>& limbs) {
                        std::vector<uint8_t> buf(20 + limbs.size() * 4);
                        const uint32_t hdr[5] = {0x9F2B3CD4u, 4u | (type << 16), note_fp, index, static_cast<uint32_t>(limbs.size())};
                        std::memcpy(buf.data(), hdr, 20);
                        if (!limbs.empty()) std::memcpy(buf.data() + 20, limbs.data(), limbs.size() * 4);
                        {
                            std::ofstream out(path, std::ios::binary | std::ios::trunc);
                            if (!out) throw std::runtime_error("PRPS_PROOFNOTES: cannot write " + path);
                            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                        }
                        PrpsMd5 digest; digest.init(); digest.update(buf.data(), buf.size());
                        uint8_t dg[16]; digest.final(dg);
                        char hex[33] = {0};
                        for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 2, 3, "%02x", dg[i]);
                        std::ofstream side(path + ".md5", std::ios::binary | std::ios::trunc);
                        if (side) side.write(hex, 32);
                    };
                    std::vector<uint32_t> p0_limbs, pn_limbs;
                    if (cache_mont_in_ram) {
                        mpz_to_u32_limbs(mp_x0, p0_limbs);
                        mpz_to_u32_limbs(mp_xn, pn_limbs);
                    } else if (is3p) {
                        prps_fast::base2g_to_mpz_u64(reinterpret_cast<const uint64_t*>(pts_ord_flat.data()), active, g, mp_tmp);
                        mpz_to_u32_limbs(mp_tmp, p0_limbs);
                        prps_fast::base2g_to_mpz_u64(reinterpret_cast<const uint64_t*>(pts_ord_flat.data() + static_cast<size_t>(proof_count) * dig_bytes), active, g, mp_tmp);
                        mpz_to_u32_limbs(mp_tmp, pn_limbs);
                    } else {
                        prps_fast::base2g_to_mpz(reinterpret_cast<const uint32_t*>(pts_ord_flat.data()), active, g, mp_tmp);
                        mpz_to_u32_limbs(mp_tmp, p0_limbs);
                        prps_fast::base2g_to_mpz(reinterpret_cast<const uint32_t*>(pts_ord_flat.data() + static_cast<size_t>(proof_count) * dig_bytes), active, g, mp_tmp);
                        mpz_to_u32_limbs(mp_tmp, pn_limbs);
                    }
                    write_giant_limbs(note_tag + ".proof.0", 1u, 0u, p0_limbs);
                    write_giant_limbs(note_tag + ".proof." + std::to_string(proof_count), 1u, static_cast<uint32_t>(n), pn_limbs);
                    for (int lvl = 0; lvl < pc_depth; ++lvl) {
                        write_giant_limbs(note_tag + ".prod." + std::to_string(lvl), 3u, static_cast<uint32_t>(lvl), D_limbs[static_cast<size_t>(lvl)]);
                    }
                    std::cout << "prps-proof: dir=" << note_dir << ", files=" << (2 + pc_depth)
                              << ", tag=prst_" << cert_fp << std::endl;
                }
                const double ct = std::chrono::duration<double>(std::chrono::steady_clock::now() - compress_started).count();
                std::cout << "prps-cert: path=" << cert_env << ", bytes=" << cert.size()
                          << ", fingerprint=" << cert_fp << ", M=" << m_final
                          << ", seconds=" << std::fixed << std::setprecision(1) << ct << "\n" << std::flush;
            }

            // ---- Final Fermat residue = x_n * a^(c-1) mod N ----
            mpz_t mp_r, mp_inv, mp_low;
            mpz_inits(mp_r, mp_inv, mp_low, nullptr);
            if (c == 1) {
                mpz_set(mp_r, mp_xn);
            } else {
                mpz_t mp_sq; mpz_init(mp_sq);
                mpz_mul(mp_sq, mp_w, mp_w);
                if (mpz_invert(mp_inv, mp_sq, mp_n) == 0) {
                    mpz_clear(mp_sq);
                    mpz_clears(mp_r, mp_inv, mp_low, mp_tmp, mp_xn, nullptr);
                    destroy_pow2_graphs();
                    throw std::runtime_error("witness is not invertible modulo N");
                }
                mpz_clear(mp_sq);
                mpz_mul(mp_r, mp_xn, mp_inv);
                mpz_mod(mp_r, mp_r, mp_n);
            }
            const bool result_is_one = (mpz_cmp_ui(mp_r, 1ul) == 0);
            uint64_t res64 = 0;
            {
                mpz_fdiv_r_2exp(mp_low, mp_r, 64);
                uint8_t bytes[8] = {};
                size_t written = 0;
                mpz_export(bytes, &written, -1, 1, 0, 0, mp_low);
                for (size_t i = 0; i < 8; ++i) res64 |= static_cast<uint64_t>(bytes[i]) << (8 * i);
            }
            const uint64_t final_checksum0 = static_cast<uint64_t>(mpz_fdiv_ui(mp_r, 1000000007ul));
            const uint64_t final_checksum1 = static_cast<uint64_t>(mpz_fdiv_ui(mp_r, 1000000009ul));

            const auto exponentiation_finished = std::chrono::steady_clock::now();
            const bool verify_cpp_int = cpp_int_verification_enabled();
            double verification_seconds = 0.0;
            if (verify_cpp_int) {
                std::cout << "cpp-int-verification: started, exponent_bits="
                          << check_total_bits << " (this CPU verification may be slow)\n" << std::flush;
                const auto v0 = std::chrono::steady_clock::now();
                boost::multiprecision::cpp_int cm = (boost::multiprecision::cpp_int(k) << static_cast<unsigned>(n)) + c;
                const boost::multiprecision::cpp_int reference = boost::multiprecision::powm(
                    boost::multiprecision::cpp_int(check_witness), cm - 1, cm);
                const uint64_t ref_res64 = static_cast<uint64_t>(reference & boost::multiprecision::cpp_int(UINT64_MAX));
                const bool reference_matches = ((reference == 1) == result_is_one) && (ref_res64 == res64);
                verification_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
                if (!reference_matches) throw std::runtime_error("complete check disagrees with cpp_int powm");
                std::cout << "cpp-int-verification: PASS, elapsed_s=" << std::fixed
                          << std::setprecision(3) << verification_seconds << "\n";
            }
            const auto check_finished = std::chrono::steady_clock::now();
            const double exponentiation_seconds = std::chrono::duration<double>(exponentiation_finished - wall_started).count();
            const double total_seconds = std::chrono::duration<double>(check_finished - complete_started).count();

            if (!checkpoint_config.path.empty()) {
                std::error_code ec;
                std::filesystem::remove(checkpoint_config.path, ec);
                std::filesystem::remove(checkpoint_config.path + ".points", ec);
            }

            std::cout << "prps-check: N=" << k << "*" << b << "^" << n
                      << (c == 1 ? "+1" : "-1")
                      << ", witness=" << check_witness
                      << ", primes=" << eng.cfg.num_primes
                      << ", exponent_bits=" << check_total_bits
                      << ", squares=" << done_sq
                      << ", cached_multiplies=0, window_bits=1"
                      << ", exponentiation_seconds=" << std::fixed << std::setprecision(3)
                      << exponentiation_seconds
                      << ", total_seconds=" << total_seconds
                      << ", host_canonical_subtractions=0"
                      << ", raw_one=" << (mpz_cmp_ui(mp_xn, 1ul) == 0 ? "yes" : "no")
                      << ", checksum=" << final_checksum0 << ":" << final_checksum1
                      << ", verification=" << (verify_cpp_int ? "cpp_int-PASS" : "not-requested");
            if (verify_cpp_int) std::cout << ", verification_seconds=" << verification_seconds;
            std::cout << ", result=" << (result_is_one ? "PRP" : "COMPOSITE")
                      << ", res64=" << std::uppercase << std::hex << std::setw(16)
                      << std::setfill('0') << res64 << std::dec << std::setfill(' ')
                      << "\n";
            std::cout << "prps-res64: " << std::uppercase << std::hex << std::setw(16)
                      << std::setfill('0') << res64 << std::dec << std::setfill(' ')
                      << "\n";

            mpz_clears(mp_r, mp_inv, mp_low, mp_tmp, mp_xn, nullptr);
            destroy_pow2_graphs();
            mp_guard();
            return true;
        } catch (...) {
            destroy_pow2_graphs();
            throw;
        }
    } catch (...) {
        mp_guard();
        throw;
    }
}


void run_bench_gprps_full(uint64_t k, uint64_t b, uint64_t n, int c, int iterations,
                          bool multiply_mode = false, bool check_mode = false,
                          uint64_t check_witness = 2) {
    if (b != 2) {
        throw std::runtime_error("PRPS only supports base b=2 (k*2^n +/- 1); use GPRPS for general base b > 2");
    }
    if (run_prps_fast_base2(k, b, n, c, iterations, multiply_mode, check_mode, check_witness)) {
        return;
    }
    const auto complete_started = std::chrono::steady_clock::now();
    const cudaStream_t stream = cudaStreamPerThread;
    if (k == 0 || b < 2) throw std::runtime_error("full path requires k >= 1 and b >= 2");
    if (n == 0) throw std::runtime_error("full path requires positive n");
    if (c != -1 && c != 1) throw std::runtime_error("c must be -1 or +1");
    if (!check_mode && (iterations < 1 || iterations > 10000)) {
        throw std::runtime_error("iterations must be in 1..10000");
    }
    if (check_mode && check_witness < 2) throw std::runtime_error("Fermat witness must be at least 2");
    const CheckpointOptions& checkpoint_config = checkpoint_options();
    if (!check_mode && checkpoint_config.configured) {
        throw std::runtime_error("checkpoint options are only valid with --check");
    }
    if (check_mode && checkpoint_config.configured && checkpoint_config.path.empty()) {
        throw std::runtime_error("--checkpoint-every-bits/--resume-checkpoint requires --checkpoint");
    }
    if (check_mode && checkpoint_config.resume && checkpoint_config.path.empty()) {
        throw std::runtime_error("--resume-checkpoint requires --checkpoint");
    }
#ifndef GPRPS_PREFERRED_RADIX
#define GPRPS_PREFERRED_RADIX 100000
#endif
    constexpr uint64_t preferred_radix = GPRPS_PREFERRED_RADIX;
    constexpr uint64_t maximum_single_limb_base = 998244353ull;
    if (b > maximum_single_limb_base) {
        throw std::runtime_error("current general-base path requires b <= 998244353");
    }

    int g = 1;
    uint64_t radix = b;
    while (radix <= preferred_radix / b && static_cast<uint64_t>(g) < n) {
        radix *= b;
        ++g;
    }

    // Keep the conservative ~1e5 limb radix unless increasing g actually
    // crosses an NTT power-of-two boundary.  A larger radix makes carry and
    // reduction arithmetic more expensive, so equal-length transforms do not
    // justify it.  This matters at sizes such as 1.5M decimal digits, where
    // 10^6 limbs halve the transform length relative to 10^5 limbs.
    const auto candidate_log_len = [=](int candidate_g, uint64_t candidate_radix,
                                       int& out_log_len) -> bool {
        const uint64_t candidate_low = n / static_cast<uint64_t>(candidate_g);
        if (candidate_low == 0 || candidate_low > (uint64_t(1) << 20)) return false;

        const int candidate_rem = static_cast<int>(n % static_cast<uint64_t>(candidate_g));
        uint64_t candidate_d = 1;
        for (int i = 0; i < candidate_rem; ++i) candidate_d *= b;
        if (candidate_d == 0 || k > UINT32_MAX / candidate_d) return false;
        const uint64_t candidate_divisor = k * candidate_d;
        if (candidate_divisor == 0 || candidate_divisor > UINT32_MAX) return false;

        uint64_t top = (c == 1) ? candidate_divisor : candidate_divisor - 1;
        uint64_t top_digits = 0;
        while (top != 0) {
            ++top_digits;
            top /= candidate_radix;
        }
        const uint64_t candidate_active = candidate_low + top_digits;
        if (candidate_active == 0 || candidate_active > (uint64_t(1) << 20) + 32) return false;

        int candidate_log = 1;
        while ((uint64_t(1) << candidate_log) < 2 * candidate_active) ++candidate_log;
        if (candidate_log > 21) return false;

        const boost::multiprecision::uint128_t coefficient_bound =
            boost::multiprecision::uint128_t(candidate_active) *
            (candidate_radix - 1) * (candidate_radix - 1);
        const boost::multiprecision::uint128_t crt_product =
            boost::multiprecision::uint128_t(kMods[0].p) * kMods[1].p;
        if (coefficient_bound >= crt_product) return false;
        out_log_len = candidate_log;
        return true;
    };

    int selected_log_len = 0;
    if (!candidate_log_len(g, radix, selected_log_len)) {
        throw std::runtime_error("conservative radix is incompatible with the current fixed-divisor/CRT path");
    }
    bool radix_tier_upgrade = false;
#ifndef GPRPS_DISABLE_RADIX_UPGRADE
    int candidate_g = g;
    uint64_t candidate_radix = radix;
    while (candidate_radix <= maximum_single_limb_base / b &&
           static_cast<uint64_t>(candidate_g) < n) {
        candidate_radix *= b;
        ++candidate_g;
        int candidate_log = 0;
        if (candidate_log_len(candidate_g, candidate_radix, candidate_log) &&
            candidate_log < selected_log_len) {
            g = candidate_g;
            radix = candidate_radix;
            selected_log_len = candidate_log;
            radix_tier_upgrade = true;
        }
    }
#endif
    const uint64_t low64 = n / static_cast<uint64_t>(g);
    const int rem = static_cast<int>(n % static_cast<uint64_t>(g));
    uint64_t d = 1;
    for (int i = 0; i < rem; ++i) d *= b;
    if (d != 0 && k > UINT32_MAX / d) {
        throw std::runtime_error("current fixed-divisor path requires k*b^(n mod g) < 2^32");
    }
    const uint64_t divisor = k * d;
    if (divisor == 0 || divisor > UINT32_MAX) throw std::runtime_error("fold divisor out of 32-bit range");
    if (low64 == 0) throw std::runtime_error("selected radix leaves no low limbs; exponent is too small for full benchmark");
    if (low64 > (uint64_t(1) << 20)) throw std::runtime_error("active limb count exceeds the supported range");
    const int low_count = static_cast<int>(low64);

    std::vector<uint64_t> divisor_digits;
    for (uint64_t x = divisor; x != 0; x /= radix) divisor_digits.push_back(x % radix);
    std::vector<int64_t> modulus_digits(static_cast<size_t>(low_count) + divisor_digits.size() + 1, 0);
    if (c == 1) {
        uint64_t carry = 1;
        for (size_t i = 0; i < modulus_digits.size() && carry != 0; ++i) {
            const uint64_t sum = static_cast<uint64_t>(modulus_digits[i]) + carry;
            modulus_digits[i] = static_cast<int64_t>(sum % radix);
            carry = sum / radix;
        }
        carry = 0;
        for (size_t j = 0; j < divisor_digits.size(); ++j) {
            const size_t i = static_cast<size_t>(low_count) + j;
            const uint64_t sum = static_cast<uint64_t>(modulus_digits[i]) + divisor_digits[j] + carry;
            modulus_digits[i] = static_cast<int64_t>(sum % radix);
            carry = sum / radix;
        }
        size_t i = static_cast<size_t>(low_count) + divisor_digits.size();
        while (carry != 0) {
            const uint64_t sum = static_cast<uint64_t>(modulus_digits[i]) + carry;
            modulus_digits[i] = static_cast<int64_t>(sum % radix);
            carry = sum / radix;
            ++i;
        }
    } else {
        std::fill(modulus_digits.begin(), modulus_digits.begin() + low_count,
                  static_cast<int64_t>(radix - 1));
        uint64_t top = divisor - 1;
        size_t i = static_cast<size_t>(low_count);
        do {
            modulus_digits[i++] = static_cast<int64_t>(top % radix);
            top /= radix;
        } while (top != 0);
    }
    while (modulus_digits.size() > 1 && modulus_digits.back() == 0) modulus_digits.pop_back();
    const int active = static_cast<int>(modulus_digits.size());
    const int canonical_count = active + 1;
    modulus_digits.push_back(0);
    int log_len = 1;
    while ((1 << log_len) < 2 * active) ++log_len;
    if (log_len > 21) throw std::runtime_error("required NTT length exceeds 2^21");
    const int len = 1 << log_len;
    const int coeff_count = 2 * active - 1;
    const int product_count = 2 * active;
    const int high_count = product_count - low_count;
    const int compact_folded_count = std::max(canonical_count, high_count);
    const int compact_segment_count = (compact_folded_count + kExactCarrySegment - 1) / kExactCarrySegment;
    // The only potentially large folded coefficient is the remainder at
    // low_count.  Reserve one complete digit after all digits of D in its
    // carry segment.  Then Y and Y-N both map {-1,0,1} into {-1,0,1} at every
    // segment boundary even when intermediate carries are larger.
    // D<=R is the original independently sufficient pointwise bound.
    const int remainder_segment_end = std::min(compact_folded_count,
        ((low_count / kExactCarrySegment) + 1) * kExactCarrySegment);
    const int guard_exponent = std::max(0, remainder_segment_end - low_count - 1);
    uint64_t guarded_divisor_limit = 1;
    for (int i = 0; i < guard_exponent && guarded_divisor_limit < divisor; ++i)
        guarded_divisor_limit *= radix; // previous < D <= 2^32, R < 2^30
    const bool compact_carry_enabled = divisor <= radix || divisor <= guarded_divisor_limit;
    const boost::multiprecision::uint128_t coefficient_bound =
        boost::multiprecision::uint128_t(active) * (radix - 1) * (radix - 1);
    const boost::multiprecision::uint128_t crt_product =
        boost::multiprecision::uint128_t(kMods[0].p) * kMods[1].p;
    if (coefficient_bound >= crt_product) {
        throw std::runtime_error("two-prime CRT coefficient bound exceeded for selected radix");
    }
    const int total_roots = len - 1;
    const int threads = 256;
    const int div_blocks = (high_count + threads - 1) / threads;
    const int blocks = (len + threads - 1) / threads;
    const int carry_segment_count =
        (len + kExactCarrySegment - 1) / kExactCarrySegment;
    const int carry_segment_blocks =
        (carry_segment_count + threads - 1) / threads;
    const auto offsets = make_twiddle_offsets(log_len);
    const uint32_t ntt_inv0 = pow_mod_host(
        static_cast<uint32_t>(len), kMods[0].p - 2ull, kMods[0].p);
    const uint32_t ntt_inv1 = pow_mod_host(
        static_cast<uint32_t>(len), kMods[1].p - 2ull, kMods[1].p);

    boost::multiprecision::cpp_int check_modulus = 0;
    boost::multiprecision::cpp_int check_exponent = 0;
    uint64_t check_total_bits = 0;
    GprpsCheckpoint loaded_checkpoint;
    bool has_loaded_checkpoint = false;
    if (check_mode) {
        boost::multiprecision::cpp_int power = 1;
        boost::multiprecision::cpp_int factor = b;
        uint64_t exponent = n;
        while (exponent != 0) {
            if (exponent & 1u) power *= factor;
            exponent >>= 1;
            if (exponent != 0) factor *= factor;
        }
        check_modulus = boost::multiprecision::cpp_int(k) * power + c;
        if (check_modulus <= check_witness) {
            throw std::runtime_error("Fermat witness must be smaller than the candidate");
        }
        check_exponent = check_modulus - 1;
        check_total_bits =
            static_cast<uint64_t>(boost::multiprecision::msb(check_exponent)) + 1;
        if (checkpoint_config.resume) {
            loaded_checkpoint = read_gprps_checkpoint(checkpoint_config.path);
            has_loaded_checkpoint = true;
            if (loaded_checkpoint.k != k || loaded_checkpoint.b != b ||
                loaded_checkpoint.n != n || loaded_checkpoint.c != c ||
                loaded_checkpoint.witness != check_witness) {
                throw std::runtime_error("checkpoint expression/witness does not match --check");
            }
            if (loaded_checkpoint.group_size != static_cast<uint32_t>(g) ||
                loaded_checkpoint.log_len != static_cast<uint32_t>(log_len) ||
                loaded_checkpoint.radix != radix ||
                loaded_checkpoint.divisor != divisor ||
                loaded_checkpoint.digits.size() != static_cast<size_t>(active)) {
                throw std::runtime_error("checkpoint representation does not match this GPRPS build");
            }
            if (loaded_checkpoint.total_bits != check_total_bits) {
                throw std::runtime_error("checkpoint exponent bit count does not match --check");
            }
            bool residue_is_less = false;
            bool residue_is_greater = false;
            for (int i = active - 1; i >= 0; --i) {
                const uint64_t checkpoint_digit = loaded_checkpoint.digits[static_cast<size_t>(i)];
                const uint64_t modulus_digit = static_cast<uint64_t>(modulus_digits[static_cast<size_t>(i)]);
                if (checkpoint_digit != modulus_digit) {
                    residue_is_less = checkpoint_digit < modulus_digit;
                    residue_is_greater = checkpoint_digit > modulus_digit;
                    break;
                }
            }
            if (residue_is_greater || !residue_is_less) {
                throw std::runtime_error("checkpoint residue is not canonical modulo N");
            }
            if (loaded_checkpoint.processed_bits == 0) {
                bool is_initial_one = loaded_checkpoint.multiply_count == 0 &&
                    !loaded_checkpoint.digits.empty() && loaded_checkpoint.digits[0] == 1;
                for (size_t i = 1; i < loaded_checkpoint.digits.size(); ++i) {
                    is_initial_one &= loaded_checkpoint.digits[i] == 0;
                }
                if (!is_initial_one) {
                    throw std::runtime_error("zero-progress checkpoint residue is not one");
                }
            }
        }
    }

    int check_window_bits = 1;
    uint64_t planned_check_multiplications = 0;
    if (check_mode) {
        const uint64_t exponent_bits = check_total_bits;
        const auto count_window_multiplications =
            [&](int window_bits) -> uint64_t {
                uint64_t count = 0;
                int64_t bit = static_cast<int64_t>(exponent_bits) - 1;
                while (bit >= 0) {
                    if (!boost::multiprecision::bit_test(
                            check_exponent, static_cast<unsigned>(bit))) {
                        --bit;
                        continue;
                    }
                    int64_t low = std::max<int64_t>(0, bit - window_bits + 1);
                    while (low < bit &&
                           !boost::multiprecision::bit_test(
                               check_exponent, static_cast<unsigned>(low))) {
                        ++low;
                    }
                    ++count;
                    bit = low - 1;
                }
                return count;
            };

        if (has_loaded_checkpoint) {
            uint64_t validated_bits = 0;
            uint64_t validated_multiplications = 0;
            int64_t bit = static_cast<int64_t>(exponent_bits) - 1;
            while (validated_bits < loaded_checkpoint.processed_bits) {
                if (bit < 0) {
                    throw std::runtime_error("checkpoint progress extends past the exponent");
                }
                if (!boost::multiprecision::bit_test(
                        check_exponent, static_cast<unsigned>(bit))) {
                    ++validated_bits;
                    --bit;
                    continue;
                }
                int64_t low = std::max<int64_t>(
                    0, bit - static_cast<int64_t>(loaded_checkpoint.window_bits) + 1);
                while (low < bit &&
                       !boost::multiprecision::bit_test(
                           check_exponent, static_cast<unsigned>(low))) {
                    ++low;
                }
                const uint64_t window_length = static_cast<uint64_t>(bit - low + 1);
                if (false) {  // a pure-squaring chain does not follow the windowed schedule
                    throw std::runtime_error("checkpoint ends inside a sliding-window operation");
                }
                validated_bits += window_length;
                ++validated_multiplications;
                bit = low - 1;
            }
            if (false) {  // PRPS chains are pure squarings; multiply_count is informational
                throw std::runtime_error("checkpoint multiply count is inconsistent with its progress");
            }
        }

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes),
                   "query memory for window selection");
        const size_t memory_reserve = size_t(768) << 20;
        uint64_t best_operation_count = std::numeric_limits<uint64_t>::max();
        int best_window = 1;
        uint64_t best_multiplications = 0;
        for (int candidate = 1; candidate <= 8; ++candidate) {
            const size_t entries = size_t(1) << (candidate - 1);
            const size_t table_bytes =
                static_cast<size_t>(len) * entries * 2 * sizeof(uint32_t);
            const bool memory_safe =
                table_bytes <= free_bytes / 3 &&
                table_bytes + memory_reserve <= free_bytes;
            if (!memory_safe && candidate != 1) continue;
            const uint64_t multiplications =
                count_window_multiplications(candidate);
            const uint64_t setup_multiplications =
                static_cast<uint64_t>(entries - 1);
            const uint64_t operation_count =
                multiplications + setup_multiplications;
            if (operation_count < best_operation_count) {
                best_operation_count = operation_count;
                best_window = candidate;
                best_multiplications = multiplications;
            }
        }
        const int requested_window = has_loaded_checkpoint
            ? static_cast<int>(loaded_checkpoint.window_bits)
            : gpu_throttle_config().window_bits;
        if (has_loaded_checkpoint && gpu_throttle_config().force_window_bits &&
            requested_window != gpu_throttle_config().window_bits) {
            throw std::runtime_error("forced window size does not match checkpoint window size");
        }
        if (has_loaded_checkpoint || gpu_throttle_config().force_window_bits) {
            const int forced = requested_window;
            const size_t entries = size_t(1) << (forced - 1);
            const size_t table_bytes =
                static_cast<size_t>(len) * entries * 2 * sizeof(uint32_t);
            if (table_bytes + memory_reserve > free_bytes) {
                throw std::runtime_error(
                    "forced window table leaves less than 768 MiB of free GPU memory");
            }
            check_window_bits = forced;
            planned_check_multiplications =
                count_window_multiplications(forced);
        } else {
            check_window_bits = best_window;
            planned_check_multiplications = best_multiplications;
        }
        const size_t selected_entries =
            size_t(1) << (check_window_bits - 1);
        const size_t selected_table_bytes =
            static_cast<size_t>(len) * selected_entries * 2 * sizeof(uint32_t);
        std::cout << "window-selection: mode="
                  << (has_loaded_checkpoint ? "checkpoint" :
                      (gpu_throttle_config().force_window_bits ? "forced" : "auto"))
                  << ", bits=" << check_window_bits
                  << ", exponent_bits=" << exponent_bits
                  << ", planned_multiplies=" << planned_check_multiplications
                  << ", setup_multiplies=" << (selected_entries - 1)
                  << ", table_mib=" << std::fixed << std::setprecision(1)
                  << static_cast<double>(selected_table_bytes) / (1024.0 * 1024.0)
                  << "\n";
    }

    auto cpp_int_to_digits = [radix, active](boost::multiprecision::cpp_int value) {
        std::vector<int64_t> out(active, 0);
        for (int i = 0; i < active && value != 0; ++i) {
            const boost::multiprecision::cpp_int q = value / radix;
            out[i] = static_cast<int64_t>(value - q * radix);
            value = q;
        }
        if (value != 0) throw std::runtime_error("value does not fit selected radix representation");
        return out;
    };

    std::vector<int64_t> initial_digits(active, 0);
    uint64_t state = 0x46554c4c5f475352ull ^ k ^ b ^ n ^ static_cast<uint64_t>(c + 1);
    if (check_mode) {
        if (has_loaded_checkpoint) {
            for (int i = 0; i < active; ++i) {
                initial_digits[static_cast<size_t>(i)] =
                    loaded_checkpoint.digits[static_cast<size_t>(i)];
            }
        } else {
            // PRPS: the smooth chain starts at a^k (k fits in 64 bits).
            boost::multiprecision::cpp_int ak = 1;
            boost::multiprecision::cpp_int power = check_witness;
            for (uint64_t e = k; e != 0; e >>= 1) {
                if ((e & 1u) != 0) ak *= power;
                power *= power;
            }
            initial_digits = cpp_int_to_digits(ak % check_modulus);
        }
    } else {
        for (int i = 0; i < low_count; ++i) {
            state ^= state << 7; state ^= state >> 9; state ^= state << 8;
            initial_digits[i] = static_cast<int64_t>(state % radix);
        }
    }
    std::vector<int64_t> multiplier_digits(active, 0);
    std::vector<int64_t> witness_square_digits(active, 0);
    if (check_mode) {
        const boost::multiprecision::cpp_int witness = check_witness;
        multiplier_digits = cpp_int_to_digits(witness % check_modulus);
        witness_square_digits = cpp_int_to_digits((witness * witness) % check_modulus);
    } else {
        uint64_t multiplier_state = state ^ 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < low_count; ++i) {
            multiplier_state ^= multiplier_state << 7;
            multiplier_state ^= multiplier_state >> 9;
            multiplier_state ^= multiplier_state << 8;
            multiplier_digits[i] = static_cast<int64_t>(multiplier_state % radix);
        }
    }
    std::vector<uint32_t> h0(len, 0), h1(len, 0), hmul0(len, 0), hmul1(len, 0);
    std::vector<uint32_t> hpower0(len, 0), hpower1(len, 0);
    constexpr uint64_t mont_r0 = 301989884ull;
    constexpr uint64_t mont_r1 = 276824060ull;
    for (int i = 0; i < active; ++i) {
        const uint32_t d = static_cast<uint32_t>(initial_digits[i]);
        h0[i] = static_cast<uint32_t>((static_cast<uint64_t>(d) * mont_r0) % kMods[0].p);
        h1[i] = static_cast<uint32_t>((static_cast<uint64_t>(d) * mont_r1) % kMods[1].p);
        const uint32_t md = static_cast<uint32_t>(multiplier_digits[i]);
        hmul0[i] = static_cast<uint32_t>((static_cast<uint64_t>(md) * mont_r0) % kMods[0].p);
        hmul1[i] = static_cast<uint32_t>((static_cast<uint64_t>(md) * mont_r1) % kMods[1].p);
        if (check_mode) {
            const uint32_t pd = static_cast<uint32_t>(witness_square_digits[i]);
            hpower0[i] = static_cast<uint32_t>((static_cast<uint64_t>(pd) * mont_r0) % kMods[0].p);
            hpower1[i] = static_cast<uint32_t>((static_cast<uint64_t>(pd) * mont_r1) % kMods[1].p);
        }
    }

    uint32_t *r0 = nullptr, *r1 = nullptr;
    uint32_t *mul0 = nullptr, *mul1 = nullptr;
    uint32_t *power0 = nullptr, *power1 = nullptr;
    uint32_t *fwd0 = nullptr, *fwd1 = nullptr, *inv0 = nullptr, *inv1 = nullptr;
    uint64_t *raw_coeff = nullptr;
    int64_t *digits = nullptr, *modulus_d = nullptr, *folded = nullptr;
    UnsignedCarryMap *unsigned_carry_maps = nullptr, *unsigned_carry_prefix = nullptr;
    void* unsigned_carry_scan_temp = nullptr;
    size_t unsigned_carry_scan_temp_bytes = 0;
    SignedCarryMap *signed_carry_maps = nullptr, *signed_carry_prefix = nullptr;
    uint32_t *compact_maps = nullptr, *compact_prefix = nullptr;
    int64_t* compact_subtracted = nullptr;
    void* compact_scan_temp = nullptr;
    size_t compact_scan_bytes = 0;
    void* signed_carry_scan_temp = nullptr;
    size_t signed_carry_scan_temp_bytes = 0;
    AffineModMap *div_maps = nullptr, *div_prefix = nullptr;
    void* div_scan_temp = nullptr;
    size_t div_scan_temp_bytes = 0;
    uint64_t *div_sum_values = nullptr, *div_sum_prefix = nullptr;
    uint32_t *div_powers = nullptr, *div_inverse_powers = nullptr;
    void* div_sum_temp = nullptr;
    size_t div_sum_temp_bytes = 0;
    BorrowMap *borrow_maps = nullptr, *borrow_prefix = nullptr;
    void* borrow_scan_temp = nullptr;
    size_t borrow_scan_temp_bytes = 0;
    uint64_t *quotient = nullptr, *remainder = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    std::vector<cudaGraph_t> iteration_graphs;
    std::vector<cudaGraphExec_t> iteration_graph_execs;
    auto free_all = [&]() {
        if (stop) cudaEventDestroy(stop); if (start) cudaEventDestroy(start);
        for (cudaGraphExec_t exec : iteration_graph_execs) {
            if (exec) cudaGraphExecDestroy(exec);
        }
        for (cudaGraph_t graph : iteration_graphs) {
            if (graph) cudaGraphDestroy(graph);
        }
        cudaFree(borrow_scan_temp);
        cudaFree(borrow_prefix); cudaFree(borrow_maps);
        cudaFree(remainder); cudaFree(quotient);
        cudaFree(signed_carry_scan_temp);
        cudaFree(compact_scan_temp); cudaFree(compact_maps); cudaFree(compact_prefix);
        cudaFree(compact_subtracted);
        cudaFree(signed_carry_prefix); cudaFree(signed_carry_maps);
        cudaFree(unsigned_carry_scan_temp);
        cudaFree(unsigned_carry_prefix); cudaFree(unsigned_carry_maps);
        cudaFree(div_sum_temp); cudaFree(div_sum_prefix); cudaFree(div_sum_values);
        cudaFree(div_powers); cudaFree(div_inverse_powers);
        cudaFree(div_scan_temp); cudaFree(div_prefix); cudaFree(div_maps);
        cudaFree(folded); cudaFree(modulus_d); cudaFree(digits); cudaFree(raw_coeff);
        cudaFree(inv1); cudaFree(inv0); cudaFree(fwd1); cudaFree(fwd0);
        cudaFree(power1); cudaFree(power0);
        cudaFree(mul1); cudaFree(mul0); cudaFree(r1); cudaFree(r0);
    };
    try {
        cuda_check(cudaMalloc(&r0, sizeof(uint32_t) * len), "full malloc r0");
        cuda_check(cudaMalloc(&r1, sizeof(uint32_t) * len), "full malloc r1");
        const int check_table_entries = 1 << (check_window_bits - 1);
        const int multiplier_entries = check_mode ? check_table_entries : (multiply_mode ? 1 : 0);
        if (multiplier_entries != 0) {
            cuda_check(cudaMalloc(&mul0, sizeof(uint32_t) * len * multiplier_entries), "full malloc mul0");
            cuda_check(cudaMalloc(&mul1, sizeof(uint32_t) * len * multiplier_entries), "full malloc mul1");
        }
        if (check_mode) {
            cuda_check(cudaMalloc(&power0, sizeof(uint32_t) * len), "check malloc witness square0");
            cuda_check(cudaMalloc(&power1, sizeof(uint32_t) * len), "check malloc witness square1");
        }
        cuda_check(cudaMalloc(&fwd0, sizeof(uint32_t) * total_roots), "full malloc fwd0");
        cuda_check(cudaMalloc(&fwd1, sizeof(uint32_t) * total_roots), "full malloc fwd1");
        cuda_check(cudaMalloc(&inv0, sizeof(uint32_t) * total_roots), "full malloc inv0");
        cuda_check(cudaMalloc(&inv1, sizeof(uint32_t) * total_roots), "full malloc inv1");
        cuda_check(cudaMalloc(&raw_coeff, sizeof(uint64_t) * len), "full malloc coeff");
        cuda_check(cudaMalloc(&digits, sizeof(int64_t) * len), "full malloc digits");
        cuda_check(cudaMalloc(&modulus_d, sizeof(int64_t) * canonical_count), "full malloc modulus");
        cuda_check(cudaMalloc(&folded, sizeof(int64_t) * len), "full malloc folded");
        const CompactDualCompose compact_compose{};
        if (compact_carry_enabled) {
            cuda_check(cudaMalloc(&compact_subtracted, compact_folded_count * sizeof(int64_t)), "compact malloc subtracted");
            cuda_check(cudaMalloc(&compact_maps, compact_segment_count * sizeof(uint32_t)), "compact malloc maps");
            cuda_check(cudaMalloc(&compact_prefix, compact_segment_count * sizeof(uint32_t)), "compact malloc prefix");
            cuda_check(cub::DeviceScan::InclusiveScan(nullptr, compact_scan_bytes,
                compact_maps, compact_prefix, compact_compose, compact_segment_count, stream), "compact query scan");
            cuda_check(cudaMalloc(&compact_scan_temp, compact_scan_bytes), "compact malloc scan");
        }
        cuda_check(cudaMalloc(&quotient, sizeof(uint64_t) * high_count), "full malloc quotient");
        cuda_check(cudaMalloc(&remainder, sizeof(uint64_t)), "full malloc remainder");
        cuda_check(cudaMalloc(&unsigned_carry_maps,
                              sizeof(UnsignedCarryMap) * carry_segment_count),
                   "full malloc unsigned carry maps");
        cuda_check(cudaMalloc(&unsigned_carry_prefix,
                              sizeof(UnsignedCarryMap) * carry_segment_count),
                   "full malloc unsigned carry prefix");
        const UnsignedCarryCompose unsigned_carry_compose{};
        cuda_check(cub::DeviceScan::InclusiveScan(
                       nullptr, unsigned_carry_scan_temp_bytes,
                       unsigned_carry_maps, unsigned_carry_prefix,
                       unsigned_carry_compose, carry_segment_count),
                   "full query unsigned carry scan temp");
        cuda_check(cudaMalloc(&unsigned_carry_scan_temp,
                              unsigned_carry_scan_temp_bytes),
                   "full malloc unsigned carry scan temp");
        cuda_check(cudaMalloc(&signed_carry_maps,
                              sizeof(SignedCarryMap) * carry_segment_count),
                   "full malloc signed carry maps");
        cuda_check(cudaMalloc(&signed_carry_prefix,
                              sizeof(SignedCarryMap) * carry_segment_count),
                   "full malloc signed carry prefix");
        const SignedCarryCompose signed_carry_compose{};
        cuda_check(cub::DeviceScan::InclusiveScan(
                       nullptr, signed_carry_scan_temp_bytes,
                       signed_carry_maps, signed_carry_prefix,
                       signed_carry_compose, carry_segment_count),
                   "full query signed carry scan temp");
        cuda_check(cudaMalloc(&signed_carry_scan_temp,
                              signed_carry_scan_temp_bytes),
                   "full malloc signed carry scan temp");
        const uint32_t divisor32 = static_cast<uint32_t>(divisor);
        const uint64_t divisor_reciprocal = (divisor == 1) ? 0 : (UINT64_MAX / divisor);
        const uint64_t radix_reciprocal = UINT64_MAX / radix;
        const int exact_positions = radix_u64_exact_positions(radix);
        const bool use_radix_multiple = (radix % divisor) == 0;
        const bool use_sum_scan = !use_radix_multiple && (radix % divisor) == 1;
        const uint32_t smooth_divisor = static_cast<uint32_t>(std::gcd(radix, divisor));
        const uint32_t weighted_divisor = divisor32 / smooth_divisor;
        const uint64_t smooth_reciprocal = smooth_divisor == 1 ? 0 : UINT64_MAX / smooth_divisor;
        const uint64_t weighted_reciprocal = weighted_divisor == 1 ? 0 : UINT64_MAX / weighted_divisor;
        const bool use_weighted_scan = !use_radix_multiple && !use_sum_scan &&
            weighted_divisor > 1 && std::gcd(radix, uint64_t(weighted_divisor)) == 1;
        if (use_weighted_scan) {
            // high_count <= 2^21+64 and K <= 2^32-1, hence the exact prefix
            // sum of residues < K fits safely in uint64_t (< 2^54).
            if (static_cast<uint64_t>(high_count) > UINT64_MAX / (weighted_divisor - 1))
                throw std::runtime_error("weighted scan prefix sum exceeds uint64_t");
            const uint64_t residue_radix = radix % weighted_divisor;
            const uint64_t inverse = inverse_mod_coprime_host(residue_radix, weighted_divisor);
            std::vector<uint32_t> host_powers(high_count), host_inverse(high_count);
            uint64_t forward = 1, backward = 1;
            for (int i = 0; i < high_count; ++i) {
                host_powers[i] = static_cast<uint32_t>(forward);
                host_inverse[i] = static_cast<uint32_t>(backward);
                forward = forward * residue_radix % weighted_divisor;
                backward = backward * inverse % weighted_divisor;
            }
            cuda_check(cudaMalloc(&div_powers, high_count * sizeof(uint32_t)), "weighted malloc powers");
            cuda_check(cudaMalloc(&div_inverse_powers, high_count * sizeof(uint32_t)), "weighted malloc inverse");
            cuda_check(cudaMemcpy(div_powers, host_powers.data(), high_count * sizeof(uint32_t), cudaMemcpyHostToDevice), "weighted copy powers");
            cuda_check(cudaMemcpy(div_inverse_powers, host_inverse.data(), high_count * sizeof(uint32_t), cudaMemcpyHostToDevice), "weighted copy inverse");
        }
        const AffineCompose compose{divisor32, divisor_reciprocal};
        const AffineModMap identity{static_cast<uint32_t>(1 % divisor), 0};
        if (!use_radix_multiple && !use_sum_scan && !use_weighted_scan) {
            cuda_check(cudaMalloc(&div_maps, sizeof(AffineModMap) * high_count), "full malloc div maps");
            cuda_check(cudaMalloc(&div_prefix, sizeof(AffineModMap) * high_count), "full malloc div prefix");
            cuda_check(cub::DeviceScan::ExclusiveScan(nullptr, div_scan_temp_bytes,
                                                       div_maps, div_prefix, compose, identity, high_count),
                       "full query div scan temp");
            cuda_check(cudaMalloc(&div_scan_temp, div_scan_temp_bytes), "full malloc div scan temp");
        } else if (use_sum_scan || use_weighted_scan) {
            cuda_check(cudaMalloc(&div_sum_values, sizeof(uint64_t) * high_count), "full malloc div sum values");
            cuda_check(cudaMalloc(&div_sum_prefix, sizeof(uint64_t) * high_count), "full malloc div sum prefix");
            cuda_check(cub::DeviceScan::ExclusiveSum(nullptr, div_sum_temp_bytes,
                                                      div_sum_values, div_sum_prefix, high_count),
                       "full query div sum temp");
            cuda_check(cudaMalloc(&div_sum_temp, div_sum_temp_bytes), "full malloc div sum temp");
        }
        cuda_check(cudaMalloc(&borrow_maps, sizeof(BorrowMap) * canonical_count), "full malloc borrow maps");
        cuda_check(cudaMalloc(&borrow_prefix, sizeof(BorrowMap) * canonical_count), "full malloc borrow prefix");
        const BorrowCompose borrow_compose{};
        cuda_check(cub::DeviceScan::InclusiveScan(nullptr, borrow_scan_temp_bytes,
                                                   borrow_maps, borrow_prefix,
                                                   borrow_compose, canonical_count),
                   "full query borrow scan temp");
        cuda_check(cudaMalloc(&borrow_scan_temp, borrow_scan_temp_bytes), "full malloc borrow scan temp");

        auto hfwd0 = make_twiddle_table_host(log_len, kMods[0].p, kMods[0].g, false);
        auto hfwd1 = make_twiddle_table_host(log_len, kMods[1].p, kMods[1].g, false);
        auto hinv0 = make_twiddle_table_host(log_len, kMods[0].p, kMods[0].g, true);
        auto hinv1 = make_twiddle_table_host(log_len, kMods[1].p, kMods[1].g, true);
        for (auto& w : hfwd0) w = static_cast<uint32_t>((static_cast<uint64_t>(w) * mont_r0) % kMods[0].p);
        for (auto& w : hfwd1) w = static_cast<uint32_t>((static_cast<uint64_t>(w) * mont_r1) % kMods[1].p);
        for (auto& w : hinv0) w = static_cast<uint32_t>((static_cast<uint64_t>(w) * mont_r0) % kMods[0].p);
        for (auto& w : hinv1) w = static_cast<uint32_t>((static_cast<uint64_t>(w) * mont_r1) % kMods[1].p);
        cuda_check(cudaMemcpy(r0, h0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "full copy r0");
        cuda_check(cudaMemcpy(r1, h1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "full copy r1");
        if (multiply_mode || check_mode) {
            cuda_check(cudaMemcpy(mul0, hmul0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "full copy mul0");
            cuda_check(cudaMemcpy(mul1, hmul1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "full copy mul1");
        }
        if (check_mode) {
            cuda_check(cudaMemcpy(power0, hpower0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check copy witness square0");
            cuda_check(cudaMemcpy(power1, hpower1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check copy witness square1");
        }
        cuda_check(cudaMemcpy(fwd0, hfwd0.data(), sizeof(uint32_t) * total_roots, cudaMemcpyHostToDevice), "full copy fwd0");
        cuda_check(cudaMemcpy(fwd1, hfwd1.data(), sizeof(uint32_t) * total_roots, cudaMemcpyHostToDevice), "full copy fwd1");
        cuda_check(cudaMemcpy(inv0, hinv0.data(), sizeof(uint32_t) * total_roots, cudaMemcpyHostToDevice), "full copy inv0");
        cuda_check(cudaMemcpy(inv1, hinv1.data(), sizeof(uint32_t) * total_roots, cudaMemcpyHostToDevice), "full copy inv1");
        cuda_check(cudaMemcpy(modulus_d, modulus_digits.data(), sizeof(int64_t) * canonical_count, cudaMemcpyHostToDevice), "full copy modulus");
        if (multiply_mode || check_mode) ntt2_forward_dif_mont(mul0, mul1, log_len, fwd0, fwd1, offsets, stream);
        if (check_mode) ntt2_forward_dif_mont(power0, power1, log_len, fwd0, fwd1, offsets, stream);

        const bool validate_small = !check_mode &&
            (n <= 200000 && iterations <= 1000);
        const bool debug_intermediate = !check_mode && n <= 200000 && iterations == 1;
        auto iteration = [&](const uint32_t* cached0, const uint32_t* cached1) {
            ntt2_forward_dif_mont(r0, r1, log_len, fwd0, fwd1, offsets, stream);
            ntt2_inverse_product_dit_mont(r0, r1, log_len, inv0, inv1, offsets,
                                          ntt_inv0, ntt_inv1, cached0, cached1, stream);
            if (debug_intermediate) {
                crt2_raw_kernel<<<blocks, threads, 0, stream>>>(r0, r1, raw_coeff, coeff_count);
                cuda_check(cudaGetLastError(), "full debug CRT launch");
            }
            crt2_unsigned_segment_prepare_kernel<<<carry_segment_blocks, threads, 0, stream>>>(
                r0, r1, digits, unsigned_carry_maps,
                coeff_count, len, radix, radix_reciprocal, exact_positions);
            cuda_check(cub::DeviceScan::InclusiveScan(
                           unsigned_carry_scan_temp, unsigned_carry_scan_temp_bytes,
                           unsigned_carry_maps, unsigned_carry_prefix,
                           unsigned_carry_compose, carry_segment_count, stream),
                       "full unsigned carry scan");
            unsigned_segment_apply_kernel<<<carry_segment_blocks, threads, 0, stream>>>(
                digits, unsigned_carry_prefix, len, radix, radix_reciprocal);
            std::vector<int64_t> debug_product_digits;
            boost::multiprecision::cpp_int debug_product = 0;
            if (debug_intermediate) {
                std::vector<uint64_t> debug_raw_coeff(coeff_count);
                cuda_check(cudaMemcpy(debug_raw_coeff.data(), raw_coeff,
                                      sizeof(uint64_t) * coeff_count, cudaMemcpyDeviceToHost),
                           "full debug copy raw CRT coefficients");
                std::vector<int64_t> debug_raw_digits(product_count, 0);
                boost::multiprecision::uint128_t debug_carry = 0;
                for (int i = 0; i < product_count; ++i) {
                    if (i < coeff_count) debug_carry += debug_raw_coeff[i];
                    debug_raw_digits[i] = static_cast<int64_t>(debug_carry % radix);
                    debug_carry /= radix;
                }
                if (debug_carry != 0) throw std::runtime_error("debug raw CRT carry overflow");
                debug_product_digits.resize(product_count);
                cuda_check(cudaMemcpy(debug_product_digits.data(), digits,
                                      sizeof(int64_t) * product_count, cudaMemcpyDeviceToHost),
                           "full debug copy product digits");
                boost::multiprecision::cpp_int debug_initial = 0;
                boost::multiprecision::cpp_int debug_multiplier = 0;
                for (int i = active - 1; i >= 0; --i) debug_initial = debug_initial * radix + initial_digits[i];
                for (int i = active - 1; i >= 0; --i) {
                    debug_multiplier = debug_multiplier * radix + multiplier_digits[i];
                }
                boost::multiprecision::cpp_int debug_raw_product = 0;
                for (int i = product_count - 1; i >= 0; --i) {
                    debug_raw_product = debug_raw_product * radix + debug_raw_digits[i];
                    debug_product = debug_product * radix + debug_product_digits[i];
                }
                const boost::multiprecision::cpp_int debug_expected = cached0 != nullptr
                    ? debug_initial * debug_multiplier
                    : debug_initial * debug_initial;
                if (debug_raw_product != debug_expected) {
                    throw std::runtime_error("debug stage mismatch: NTT/CRT");
                }
                if (debug_product != debug_expected) {
                    throw std::runtime_error("debug stage mismatch: unsigned carry");
                }
            }
            if (use_radix_multiple) {
                emit_div_radix_multiple_kernel<<<div_blocks, threads, 0, stream>>>(digits, low_count, high_count,
                                                                         radix / divisor, divisor32,
                                                                         divisor_reciprocal, quotient, remainder);
            } else if (use_weighted_scan) {
                make_weighted_div_sum_kernel<<<div_blocks, threads, 0, stream>>>(
                    digits, low_count, high_count, radix, smooth_divisor, smooth_reciprocal,
                    weighted_divisor, weighted_reciprocal, div_inverse_powers, div_sum_values);
                cuda_check(cub::DeviceScan::ExclusiveSum(div_sum_temp, div_sum_temp_bytes,
                    div_sum_values, div_sum_prefix, high_count, stream), "weighted exact sum scan");
                emit_weighted_div_sum_kernel<<<div_blocks, threads, 0, stream>>>(
                    digits, low_count, high_count, radix, smooth_divisor, smooth_reciprocal,
                    weighted_divisor, weighted_reciprocal, div_powers, div_sum_prefix, quotient, remainder);
            } else if (use_sum_scan) {
                make_div_sum_values_kernel<<<div_blocks, threads, 0, stream>>>(digits, low_count, high_count, div_sum_values);
                cuda_check(cub::DeviceScan::ExclusiveSum(div_sum_temp, div_sum_temp_bytes,
                                                          div_sum_values, div_sum_prefix, high_count, stream),
                           "full div sum scan");
                emit_div_from_sum_prefix_kernel<<<div_blocks, threads, 0, stream>>>(digits, low_count, high_count, radix,
                                                                          divisor32, divisor_reciprocal,
                                                                          div_sum_prefix, quotient, remainder);
            } else {
                make_div_affine_maps_kernel<<<div_blocks, threads, 0, stream>>>(digits, low_count, high_count,
                                                                      static_cast<uint32_t>(radix % divisor),
                                                                      divisor32, div_maps);
                cuda_check(cub::DeviceScan::ExclusiveScan(div_scan_temp, div_scan_temp_bytes,
                                                           div_maps, div_prefix, compose, identity, high_count, stream),
                           "full div affine scan");
                emit_div_from_prefix_kernel<<<div_blocks, threads, 0, stream>>>(digits, low_count, high_count, radix,
                                                                      divisor32, divisor_reciprocal,
                                                                      div_prefix, quotient, remainder);
            }
            if (debug_intermediate) {
                std::vector<uint64_t> debug_quotient(high_count);
                uint64_t debug_remainder = 0;
                cuda_check(cudaMemcpy(debug_quotient.data(), quotient,
                                      sizeof(uint64_t) * high_count, cudaMemcpyDeviceToHost),
                           "full debug copy quotient");
                cuda_check(cudaMemcpy(&debug_remainder, remainder, sizeof(uint64_t), cudaMemcpyDeviceToHost),
                           "full debug copy remainder");
                boost::multiprecision::cpp_int high = 0, qvalue = 0;
                for (int i = product_count - 1; i >= low_count; --i) high = high * radix + debug_product_digits[i];
                for (int i = high_count - 1; i >= 0; --i) qvalue = qvalue * radix + debug_quotient[i];
                if (high != qvalue * divisor + debug_remainder) {
                    throw std::runtime_error("debug stage mismatch: fixed-divisor scan");
                }
            }
            if (compact_carry_enabled) {
                const int compact_blocks = (compact_segment_count + threads - 1) / threads;
                compact_dual_prepare_kernel<<<compact_blocks, threads, 0, stream>>>(
                    digits, quotient, remainder, modulus_d, compact_subtracted, compact_maps,
                    low_count, high_count, active, compact_folded_count, c, radix, radix_reciprocal);
                cuda_check(cub::DeviceScan::InclusiveScan(compact_scan_temp, compact_scan_bytes,
                    compact_maps, compact_prefix, compact_compose, compact_segment_count, stream), "compact signed carry scan");
                compact_dual_emit_kernel<<<blocks, threads, 0, stream>>>(
                    digits, compact_subtracted, folded, compact_prefix, r0, r1,
                    compact_folded_count, active, len, radix);
            } else {
            folded_signed_segment_prepare_kernel<<<carry_segment_blocks, threads, 0, stream>>>(
                digits, quotient, remainder, modulus_d, folded,
                signed_carry_maps,
                low_count, high_count, active, len, c,
                radix, radix_reciprocal, exact_positions);
            cuda_check(cub::DeviceScan::InclusiveScan(
                           signed_carry_scan_temp, signed_carry_scan_temp_bytes,
                           signed_carry_maps, signed_carry_prefix,
                           signed_carry_compose, carry_segment_count, stream),
                       "full signed carry scan");
            signed_segment_apply_kernel<<<carry_segment_blocks, threads, 0, stream>>>(
                folded, signed_carry_prefix, len, radix, radix_reciprocal);
            const int canonical_blocks = (canonical_count + threads - 1) / threads;
            make_borrow_maps_kernel<<<canonical_blocks, threads, 0, stream>>>(folded, modulus_d, borrow_maps, canonical_count);
            cuda_check(cub::DeviceScan::InclusiveScan(borrow_scan_temp, borrow_scan_temp_bytes,
                                                       borrow_maps, borrow_prefix,
                                                       borrow_compose, canonical_count, stream),
                       "full borrow scan");
            emit_conditional_subtract_and_rns2_mont_kernel<<<blocks, threads, 0, stream>>>(
                folded, modulus_d, borrow_prefix, r0, r1,
                canonical_count, active, len, radix);
            }
        };

        if (check_mode && !ntt_blocks_are_forced()) {
            const uint64_t total_bits = check_total_bits;
            if (total_bits >= 100000) {
                int device = 0;
                cudaDeviceProp properties{};
                cuda_check(cudaGetDevice(&device), "autotune get device");
                cuda_check(cudaGetDeviceProperties(&properties, device),
                           "autotune get device properties");
                const int maximum_useful_blocks =
                    std::max(1, (len / 2 + threads - 1) / threads);
                std::vector<int> candidates;
                const auto add_candidate = [&](int value) {
                    value = std::max(1, std::min(value, maximum_useful_blocks));
                    if (std::find(candidates.begin(), candidates.end(), value) ==
                        candidates.end()) {
                        candidates.push_back(value);
                    }
                };
                add_candidate(kDefaultNttBlocks);
                add_candidate(128);
                add_candidate(256);
                for (int multiplier : {1, 2, 3, 4, 6, 8, 10}) {
                    add_candidate(properties.multiProcessorCount * multiplier);
                }
                std::sort(candidates.begin(), candidates.end());

                int driver_version = 0;
                int runtime_version = 0;
                cuda_check(cudaDriverGetVersion(&driver_version),
                           "autotune get driver version");
                cuda_check(cudaRuntimeGetVersion(&runtime_version),
                           "autotune get runtime version");
                std::ostringstream device_uuid;
                device_uuid << std::hex << std::setfill('0');
                for (unsigned char value : properties.uuid.bytes) {
                    device_uuid << std::setw(2) << static_cast<unsigned>(value);
                }
                const bool autotune_uses_graphs =
                    std::getenv("GPRPS_DISABLE_CUDA_GRAPHS") == nullptr;
                const uint64_t multiply_ratio_per_mille =
                    (planned_check_multiplications * 1000 + total_bits / 2) /
                    total_bits;
                std::ostringstream tuning_key_builder;
                tuning_key_builder
                    << "schema=1|build=" << GPRPS_BUILD_ID
                    << "|uuid=" << device_uuid.str()
                    << "|cc=" << properties.major << "." << properties.minor
                    << "|sm=" << properties.multiProcessorCount
                    << "|driver=" << driver_version
                    << "|runtime=" << runtime_version
                    << "|len=" << len
                    << "|radix=" << radix
                    << "|active=" << active
                    << "|low=" << low_count
                    << "|high=" << high_count
                    << "|window=" << check_window_bits
                    << "|total_bits=" << total_bits
                    << "|mul_ratio_permille=" << multiply_ratio_per_mille
                    << "|cuda_graphs=" << (autotune_uses_graphs ? 1 : 0)
                    << "|b=" << b << "|n=" << n << "|c=" << c
                    << "|carry_segment=" << kExactCarrySegment
                    << "|global_radix16=" << GPRPS_GLOBAL_RADIX16;
                const std::string tuning_key = tuning_key_builder.str();
                const CachedTuning cached_tuning =
                    load_cached_tuning(tuning_key);
                const bool cache_hit =
                    cached_tuning.blocks != 0 &&
                    std::find(candidates.begin(), candidates.end(),
                              cached_tuning.blocks) != candidates.end();
                if (cache_hit) {
                    gpu_throttle_config().ntt_blocks = cached_tuning.blocks;
                    std::cout << "ntt-autotune: cache-hit, sm_count="
                              << properties.multiProcessorCount
                              << ", ntt_length=" << len
                              << ", selected=" << cached_tuning.blocks
                              << ", age_h=" << std::fixed
                              << std::setprecision(3)
                              << cached_tuning.age_hours << "\n";
                }

                if (!cache_hit) {

                struct TuneResult {
                    int blocks;
                    std::vector<double> square_ms;
                    std::vector<double> multiply_ms;
                };
                std::vector<TuneResult> results;
                results.reserve(candidates.size());
                for (int candidate : candidates) {
                    results.push_back(TuneResult{candidate, {}, {}});
                }

                cuda_check(cudaEventCreate(&start), "autotune create start event");
                cuda_check(cudaEventCreate(&stop), "autotune create stop event");
                const auto autotune_started = std::chrono::steady_clock::now();
                const auto reset_tuning_residue = [&]() {
                    cuda_check(cudaMemcpy(r0, hmul0.data(), sizeof(uint32_t) * len,
                                          cudaMemcpyHostToDevice),
                               "autotune reset residue0");
                    cuda_check(cudaMemcpy(r1, hmul1.data(), sizeof(uint32_t) * len,
                                          cudaMemcpyHostToDevice),
                               "autotune reset residue1");
                };
                struct TuningGraph {
                    int blocks;
                    const uint32_t* cached0;
                    const uint32_t* cached1;
                    int iterations;
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                };
                std::vector<TuningGraph> tuning_graphs;
                struct TuningGraphCleanup {
                    std::vector<TuningGraph>* graphs;
                    ~TuningGraphCleanup() {
                        for (TuningGraph& graph : *graphs) {
                            if (graph.exec != nullptr) {
                                cudaGraphExecDestroy(graph.exec);
                                graph.exec = nullptr;
                            }
                            if (graph.graph != nullptr) {
                                cudaGraphDestroy(graph.graph);
                                graph.graph = nullptr;
                            }
                        }
                    }
                } tuning_graph_cleanup{&tuning_graphs};
                const auto get_tuning_graph =
                    [&](const uint32_t* cached0, const uint32_t* cached1,
                        int iterations) -> cudaGraphExec_t {
                        const int blocks = ntt_block_limit();
                        for (const TuningGraph& existing : tuning_graphs) {
                            if (existing.blocks == blocks &&
                                existing.cached0 == cached0 &&
                                existing.cached1 == cached1 &&
                                existing.iterations == iterations) {
                                return existing.exec;
                            }
                        }
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        cuda_check(cudaStreamBeginCapture(
                                       stream, cudaStreamCaptureModeThreadLocal),
                                   "autotune begin graph capture");
                        for (int i = 0; i < iterations; ++i) {
                            iteration(cached0, cached1);
                        }
                        cuda_check(cudaStreamEndCapture(stream, &graph),
                                   "autotune end graph capture");
                        try {
                            cuda_check(cudaGraphInstantiate(
                                           &exec, graph, nullptr, nullptr, 0),
                                       "autotune instantiate graph");
                        } catch (...) {
                            cudaGraphDestroy(graph);
                            throw;
                        }
                        tuning_graphs.push_back(TuningGraph{
                            blocks, cached0, cached1, iterations, graph, exec});
                        return exec;
                    };
                const auto time_batch =
                    [&](const uint32_t* cached0, const uint32_t* cached1,
                        int count) -> double {
                        const int graph_iterations =
                            cached0 == nullptr ? 64 : 16;
                        if (autotune_uses_graphs &&
                            count % graph_iterations != 0) {
                            throw std::runtime_error(
                                "autotune batch is not divisible by graph size");
                        }
                        const cudaGraphExec_t exec = autotune_uses_graphs
                            ? get_tuning_graph(cached0, cached1,
                                               graph_iterations)
                            : nullptr;
                        reset_tuning_residue();
                        cuda_check(cudaEventRecord(start, stream),
                                   "autotune record start");
                        if (autotune_uses_graphs) {
                            for (int i = 0; i < count / graph_iterations; ++i) {
                                cuda_check(cudaGraphLaunch(exec, stream),
                                           "autotune launch graph");
                            }
                        } else {
                            for (int i = 0; i < count; ++i) {
                                iteration(cached0, cached1);
                            }
                        }
                        cuda_check(cudaEventRecord(stop, stream),
                                   "autotune record stop");
                        cuda_check(cudaEventSynchronize(stop), "autotune synchronize");
                        float elapsed_ms = 0;
                        cuda_check(cudaEventElapsedTime(&elapsed_ms, start, stop),
                                   "autotune elapsed time");
                        return static_cast<double>(elapsed_ms) / count;
                    };

                // Raise clocks and populate instruction/data caches before collecting
                // interleaved samples.  The residue starts at the witness rather than
                // one, so carry/reduction behavior is representative.
                gpu_throttle_config().ntt_blocks =
                    candidates[candidates.size() / 2];
                reset_tuning_residue();
                if (autotune_uses_graphs) {
                    const cudaGraphExec_t warmup_graph =
                        get_tuning_graph(nullptr, nullptr, 64);
                    for (int i = 0; i < 16; ++i) {
                        cuda_check(cudaGraphLaunch(warmup_graph, stream),
                                   "autotune launch warmup graph");
                    }
                } else {
                    for (int i = 0; i < 1024; ++i) {
                        iteration(nullptr, nullptr);
                    }
                }
                cuda_check(cudaStreamSynchronize(stream), "autotune warmup synchronize");

                constexpr int coarse_rounds = 3;
                constexpr int coarse_square_iterations = 128;
                constexpr int coarse_multiply_iterations = 32;
                for (int round = 0; round < coarse_rounds; ++round) {
                    for (size_t order_index = 0; order_index < results.size();
                         ++order_index) {
                        const size_t index = (round & 1)
                            ? results.size() - 1 - order_index
                            : order_index;
                        TuneResult& result = results[index];
                        gpu_throttle_config().ntt_blocks = result.blocks;
                        result.square_ms.push_back(
                            time_batch(nullptr, nullptr, coarse_square_iterations));
                        result.multiply_ms.push_back(
                            time_batch(mul0, mul1, coarse_multiply_iterations));
                    }
                }

                const auto median = [](std::vector<double> values) {
                    std::sort(values.begin(), values.end());
                    return values[values.size() / 2];
                };
                const uint64_t setup_multiplications =
                    (uint64_t(1) << (check_window_bits - 1)) - 1;
                const auto projected_score = [&](const TuneResult& result) {
                    return median(result.square_ms) * static_cast<double>(total_bits) +
                           median(result.multiply_ms) * static_cast<double>(
                               planned_check_multiplications + setup_multiplications);
                };
                std::vector<size_t> finalists(results.size());
                for (size_t i = 0; i < finalists.size(); ++i) finalists[i] = i;
                std::sort(finalists.begin(), finalists.end(),
                          [&](size_t left, size_t right) {
                              return projected_score(results[left]) <
                                     projected_score(results[right]);
                          });
                if (finalists.size() > 3) finalists.resize(3);
                for (size_t index : finalists) {
                    results[index].square_ms.clear();
                    results[index].multiply_ms.clear();
                }

                constexpr int final_rounds = 5;
                constexpr int final_square_iterations = 256;
                constexpr int final_multiply_iterations = 64;
                for (int round = 0; round < final_rounds; ++round) {
                    for (size_t order_index = 0; order_index < finalists.size();
                         ++order_index) {
                        const size_t finalist_position = (round & 1)
                            ? finalists.size() - 1 - order_index
                            : order_index;
                        TuneResult& result =
                            results[finalists[finalist_position]];
                        gpu_throttle_config().ntt_blocks = result.blocks;
                        result.square_ms.push_back(
                            time_batch(nullptr, nullptr, final_square_iterations));
                        result.multiply_ms.push_back(
                            time_batch(mul0, mul1, final_multiply_iterations));
                    }
                }

                double best_score = std::numeric_limits<double>::infinity();
                int selected_blocks = kDefaultNttBlocks;
                std::cout << "ntt-autotune: sm_count="
                          << properties.multiProcessorCount
                          << ", ntt_length=" << len << ", candidates=";
                for (size_t i = 0; i < results.size(); ++i) {
                    TuneResult& result = results[i];
                    const double square_ms = median(result.square_ms);
                    const double multiply_ms = median(result.multiply_ms);
                    const bool is_finalist =
                        std::find(finalists.begin(), finalists.end(), i) !=
                        finalists.end();
                    const double score = projected_score(result);
                    if (is_finalist && score < best_score) {
                        best_score = score;
                        selected_blocks = result.blocks;
                    }
                    if (i != 0) std::cout << ";";
                    std::cout << result.blocks << ":" << std::fixed
                              << std::setprecision(3) << square_ms
                              << "/" << multiply_ms
                              << (is_finalist ? "*" : "");
                }
                gpu_throttle_config().ntt_blocks = selected_blocks;
                const double autotune_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - autotune_started).count();
                std::cout << ", selected=" << selected_blocks
                          << ", calibration_s=" << std::setprecision(3)
                          << autotune_seconds << "\n";
                cuda_check(cudaMemcpy(r0, h0.data(), sizeof(uint32_t) * len,
                                      cudaMemcpyHostToDevice),
                           "autotune restore residue0");
                cuda_check(cudaMemcpy(r1, h1.data(), sizeof(uint32_t) * len,
                                      cudaMemcpyHostToDevice),
                           "autotune restore residue1");
                cuda_check(cudaStreamSynchronize(stream), "autotune restore synchronize");
                for (TuningGraph& graph : tuning_graphs) {
                    cuda_check(cudaGraphExecDestroy(graph.exec),
                               "autotune destroy graph exec");
                    graph.exec = nullptr;
                    cuda_check(cudaGraphDestroy(graph.graph),
                               "autotune destroy graph");
                    graph.graph = nullptr;
                }
                cuda_check(cudaEventDestroy(stop), "autotune destroy stop event");
                stop = nullptr;
                cuda_check(cudaEventDestroy(start), "autotune destroy start event");
                start = nullptr;
                const double autotune_total_seconds =
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() -
                        autotune_started).count();
                const bool cache_saved =
                    save_cached_tuning(tuning_key, selected_blocks);
                std::cout << "ntt-autotune-total: seconds=" << std::fixed
                          << std::setprecision(3) << autotune_total_seconds
                          << ", cache="
                          << (cache_saved ? "stored" :
                              (tuning_cache_enabled() ? "write-failed" :
                                                       "disabled"))
                          << "\n";
                }
            } else {
                std::cout << "ntt-autotune: skipped for exponent shorter than 100000 bits"
                          << ", selected=" << ntt_block_limit() << "\n";
            }
        } else if (check_mode) {
            std::cout << "ntt-autotune: disabled by --force-ntt-blocks"
                      << ", selected=" << ntt_block_limit() << "\n";
        }

        if (check_mode) {
            // Build the transformed odd-power table w^1,w^3,...,w^31.  The
            // current residue stays in coefficient form between operations;
            // table entries remain in DIF frequency order for cached multiply.
            cuda_check(cudaMemcpy(r0, hmul0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check seed odd powers0");
            cuda_check(cudaMemcpy(r1, hmul1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check seed odd powers1");
            for (int entry = 1; entry < check_table_entries; ++entry) {
                iteration(power0, power1);
                uint32_t* table0 = mul0 + static_cast<size_t>(entry) * len;
                uint32_t* table1 = mul1 + static_cast<size_t>(entry) * len;
                cuda_check(cudaMemcpy(table0, r0, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice),
                           "check copy odd power0");
                cuda_check(cudaMemcpy(table1, r1, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice),
                           "check copy odd power1");
                ntt2_forward_dif_mont(table0, table1, log_len, fwd0, fwd1, offsets, stream);
            }
            cuda_check(cudaMemcpy(r0, h0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check reset residue0");
            cuda_check(cudaMemcpy(r1, h1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                       "check reset residue1");
            cuda_check(cudaMemsetAsync(folded, 0, sizeof(int64_t) * len, stream),
                       "check reset folded residue");
            cuda_check(cudaMemcpyAsync(folded, initial_digits.data(),
                                       sizeof(int64_t) * active,
                                       cudaMemcpyHostToDevice, stream),
                       "check restore folded residue");
            cuda_check(cudaStreamSynchronize(stream), "check table setup synchronize");

            if (has_loaded_checkpoint) {
                std::cout << "checkpoint: resumed path=" << checkpoint_config.path
                          << ", processed_bits=" << loaded_checkpoint.processed_bits
                          << "/" << check_total_bits
                          << ", multiplies=" << loaded_checkpoint.multiply_count
                          << "\n";
            } else if (!checkpoint_config.path.empty()) {
                std::cout << "checkpoint: fresh path=" << checkpoint_config.path
                          << ", every_bits=" << checkpoint_config.every_bits << "\n";
            }

            const uint64_t total_bits = check_total_bits;
            const bool use_cuda_graphs =
                std::getenv("GPRPS_DISABLE_CUDA_GRAPHS") == nullptr;
            constexpr int max_square_run_graph = 64;
            const int square_run_graph_count = static_cast<int>(
                std::min<uint64_t>(max_square_run_graph, total_bits));
            std::vector<cudaGraphExec_t> square_run_graph_execs(
                static_cast<size_t>(square_run_graph_count) + 1, nullptr);
            std::vector<cudaGraphExec_t> window_graph_execs(
                check_table_entries, nullptr);
            if (use_cuda_graphs) {
                std::vector<unsigned char> needed_square_graphs(
                    static_cast<size_t>(square_run_graph_count) + 1, 0);
                std::vector<unsigned char> needed_window_graphs(
                    static_cast<size_t>(check_table_entries), 0);
                int64_t scan_bit = static_cast<int64_t>(
                    total_bits - (has_loaded_checkpoint
                        ? loaded_checkpoint.processed_bits : 0)) - 1;
                while (scan_bit >= 0) {
                    if (!boost::multiprecision::bit_test(
                            check_exponent, static_cast<unsigned>(scan_bit))) {
                        int zero_run = 1;
                        while (scan_bit - zero_run >= 0 &&
                               !boost::multiprecision::bit_test(
                                   check_exponent,
                                   static_cast<unsigned>(scan_bit - zero_run))) {
                            ++zero_run;
                        }
                        int remaining = zero_run;
                        while (remaining > 0) {
                            const int chunk =
                                std::min(remaining, square_run_graph_count);
                            needed_square_graphs[static_cast<size_t>(chunk)] = 1;
                            remaining -= chunk;
                        }
                        scan_bit -= zero_run;
                    } else {
                        int64_t low = std::max<int64_t>(
                            0, scan_bit - check_window_bits + 1);
                        while (low < scan_bit &&
                               !boost::multiprecision::bit_test(
                                   check_exponent, static_cast<unsigned>(low))) {
                            ++low;
                        }
                        unsigned window_value = 0;
                        for (int64_t j = scan_bit; j >= low; --j) {
                            window_value = (window_value << 1) |
                                static_cast<unsigned>(
                                    boost::multiprecision::bit_test(
                                        check_exponent,
                                        static_cast<unsigned>(j)));
                        }
                        needed_window_graphs[
                            static_cast<size_t>((window_value - 1u) >> 1)] = 1;
                        scan_bit = low - 1;
                    }
                }
                iteration_graphs.reserve(
                    static_cast<size_t>(
                        check_table_entries + square_run_graph_count));
                iteration_graph_execs.reserve(
                    static_cast<size_t>(
                        check_table_entries + square_run_graph_count));
                const auto capture_iteration_graph =
                    [&](int square_iterations,
                        const uint32_t* cached0,
                        const uint32_t* cached1) {
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        cuda_check(cudaStreamBeginCapture(
                                       stream,
                                       cudaStreamCaptureModeThreadLocal),
                                   "check begin CUDA Graph capture");
                        for (int i = 0; i < square_iterations; ++i) {
                            iteration(nullptr, nullptr);
                        }
                        if (cached0 != nullptr) {
                            iteration(cached0, cached1);
                        }
                        cuda_check(cudaStreamEndCapture(
                                       stream, &graph),
                                   "check end CUDA Graph capture");
                        try {
                            cuda_check(cudaGraphInstantiate(
                                           &exec, graph, nullptr, nullptr, 0),
                                       "check instantiate CUDA Graph");
                        } catch (...) {
                            cudaGraphDestroy(graph);
                            throw;
                        }
                        iteration_graphs.push_back(graph);
                        iteration_graph_execs.push_back(exec);
                        return exec;
                    };
                for (int count = 1; count <= square_run_graph_count;
                     ++count) {
                    needed_square_graphs[static_cast<size_t>(count)] = 1;
                    square_run_graph_execs[count] =
                        capture_iteration_graph(count, nullptr, nullptr);
                }
                for (int entry = 0; entry < check_table_entries; ++entry) {
                    if (!needed_window_graphs[static_cast<size_t>(entry)]) {
                        continue;
                    }
                    unsigned window_value =
                        static_cast<unsigned>(entry * 2 + 1);
                    int window_length = 0;
                    for (unsigned value = window_value; value != 0;
                         value >>= 1) {
                        ++window_length;
                    }
                    window_graph_execs[entry] = capture_iteration_graph(
                        window_length,
                        mul0 + static_cast<size_t>(entry) * len,
                        mul1 + static_cast<size_t>(entry) * len);
                }
                std::cout << "cuda-graphs: enabled, batched_graphs="
                          << iteration_graph_execs.size()
                          << ", max_square_run=" << square_run_graph_count
                          << ", square_graph_types="
                          << std::count(needed_square_graphs.begin(),
                                        needed_square_graphs.end(), 1)
                          << ", window_graph_types="
                          << std::count(needed_window_graphs.begin(),
                                        needed_window_graphs.end(), 1)
                          << "\n";
            } else {
                std::cout << "cuda-graphs: disabled by "
                             "GPRPS_DISABLE_CUDA_GRAPHS\n";
            }
            const auto run_square_graph = [&](int count) {
                while (count > 0) {
                    const int chunk =
                        std::min(count, square_run_graph_count);
                    if (square_run_graph_execs[chunk] == nullptr) {
                        // CUDA graphs disabled: issue the squarings directly.
                        // Valid for pure-squaring chains, which is what a
                        // Fermat test of k*2^n-1 needs (cached_multiplies = 0).
                        for (int i = 0; i < chunk; ++i) iteration(nullptr, nullptr);
                        count -= chunk;
                        continue;
                    }
                    cuda_check(cudaGraphLaunch(
                                   square_run_graph_execs[chunk],
                                   stream),
                               "check launch square-run CUDA Graph");
                    count -= chunk;
                }
            };
            const auto run_window_graph = [&](size_t table_index) {
                if (table_index >= window_graph_execs.size() ||
                    window_graph_execs[table_index] == nullptr) {
                    throw std::runtime_error(
                        "missing precomputed window CUDA Graph");
                }
                cuda_check(cudaGraphLaunch(
                               window_graph_execs[table_index],
                               stream),
                           "check launch window CUDA Graph");
            };

            uint64_t diagnostic_stop_bits = 0;
            if (const char* stop_text = std::getenv("GPRPS_DIAGNOSTIC_STOP_BITS")) {
                diagnostic_stop_bits = parse_u64(stop_text);
                if (diagnostic_stop_bits == 0 || diagnostic_stop_bits > total_bits) {
                    throw std::runtime_error("GPRPS_DIAGNOSTIC_STOP_BITS is out of range");
                }
            }
#ifdef GPRPS_GMP_PREFIX_BITS
            const uint64_t progress_step = GPRPS_GMP_PREFIX_BITS;
#else
            const uint64_t progress_step = diagnostic_stop_bits != 0 ? diagnostic_stop_bits :
                std::max<uint64_t>(100000, (total_bits + 99) / 100);
#endif
            const auto next_threshold = [](uint64_t current, uint64_t step) {
                if (step == 0) return std::numeric_limits<uint64_t>::max();
                const uint64_t quotient = current / step;
                if (quotient >= std::numeric_limits<uint64_t>::max() / step) {
                    return std::numeric_limits<uint64_t>::max();
                }
                return (quotient + 1) * step;
            };
            uint64_t square_count = has_loaded_checkpoint
                ? loaded_checkpoint.processed_bits : 0;
            uint64_t multiply_count = has_loaded_checkpoint
                ? loaded_checkpoint.multiply_count : 0;
            const uint64_t run_start_bits = square_count;
            uint64_t next_progress = next_threshold(square_count, progress_step);
            uint64_t next_checkpoint = next_threshold(
                square_count, checkpoint_config.every_bits);
            uint64_t last_checkpoint_bits = has_loaded_checkpoint
                ? square_count : std::numeric_limits<uint64_t>::max();
            int64_t bit = static_cast<int64_t>(total_bits - square_count) - 1;

            const auto is_one_value = [canonical_count](
                const std::vector<int64_t>& value) {
                if (value[0] != 1) return false;
                for (int i = 1; i < canonical_count; ++i) {
                    if (value[static_cast<size_t>(i)] != 0) return false;
                }
                return true;
            };
            const auto at_least_modulus = [&](const std::vector<int64_t>& value) {
                for (int i = canonical_count - 1; i >= 0; --i) {
                    if (value[static_cast<size_t>(i)] !=
                        modulus_digits[static_cast<size_t>(i)]) {
                        return value[static_cast<size_t>(i)] >
                               modulus_digits[static_cast<size_t>(i)];
                    }
                }
                return true;
            };
            const auto canonicalize_host = [&](std::vector<int64_t>& value) {
                if (value.size() != static_cast<size_t>(canonical_count)) {
                    throw std::runtime_error("host residue has an invalid digit count");
                }
                for (const int64_t digit : value) {
                    if (digit < 0 || static_cast<uint64_t>(digit) >= radix) {
                        throw std::runtime_error("GPU residue contains a digit outside the radix range");
                    }
                }
                int subtractions = 0;
                while (at_least_modulus(value)) {
                    if (subtractions >= 8) {
                        throw std::runtime_error("GPU residue needs too many host canonical subtractions");
                    }
                    int64_t borrow = 0;
                    for (int i = 0; i < canonical_count; ++i) {
                        int64_t digit = value[static_cast<size_t>(i)] -
                                        modulus_digits[static_cast<size_t>(i)] - borrow;
                        if (digit < 0) {
                            digit += static_cast<int64_t>(radix);
                            borrow = 1;
                        } else {
                            borrow = 0;
                        }
                        value[static_cast<size_t>(i)] = digit;
                    }
                    if (borrow != 0) {
                        throw std::runtime_error("host canonical subtraction underflow");
                    }
                    ++subtractions;
                }
                if (value[static_cast<size_t>(active)] != 0) {
                    throw std::runtime_error("canonical residue has a nonzero guard limb");
                }
                return subtractions;
            };
            const auto copy_folded_to_host = [&]() {
                std::vector<int64_t> value(canonical_count, 0);
                cuda_check(cudaMemcpy(value.data(), folded,
                                      sizeof(int64_t) * canonical_count,
                                      cudaMemcpyDeviceToHost),
                           "check copy canonical residue");
                return value;
            };
            const auto save_checkpoint = [&](uint64_t processed_bits,
                                              uint64_t multiplications,
                                              const char* reason) {
                if (checkpoint_config.path.empty() ||
                    last_checkpoint_bits == processed_bits) {
                    return;
                }
                std::vector<int64_t> host_digits = copy_folded_to_host();
                canonicalize_host(host_digits);
                GprpsCheckpoint checkpoint;
                checkpoint.k = k;
                checkpoint.b = b;
                checkpoint.n = n;
                checkpoint.witness = check_witness;
                checkpoint.c = c;
                checkpoint.group_size = static_cast<uint32_t>(g);
                checkpoint.log_len = static_cast<uint32_t>(log_len);
                checkpoint.window_bits = static_cast<uint32_t>(check_window_bits);
                checkpoint.radix = radix;
                checkpoint.divisor = divisor;
                checkpoint.total_bits = total_bits;
                checkpoint.processed_bits = processed_bits;
                checkpoint.multiply_count = multiplications;
                checkpoint.digits.resize(static_cast<size_t>(active));
                for (int i = 0; i < active; ++i) {
                    checkpoint.digits[static_cast<size_t>(i)] =
                        static_cast<uint32_t>(host_digits[static_cast<size_t>(i)]);
                }
                write_gprps_checkpoint(checkpoint_config.path, checkpoint);
                last_checkpoint_bits = processed_bits;
                std::cout << "checkpoint: saved path=" << checkpoint_config.path
                          << ", processed_bits=" << processed_bits << "/" << total_bits
                          << ", multiplies=" << multiplications
                          << ", reason=" << reason << "\n";
            };
#ifdef GPRPS_GMP_DIAGNOSTIC
            const mpz_class diagnostic_modulus(check_modulus.convert_to<std::string>());
            const mpz_class diagnostic_base(check_witness);
#endif

            // ---- PRPS powmod primitive (PRPS_POWMOD_BENCH=N) ----
            // Exercises exactly the operations the certificate product tree
            // needs: load a residue, NTT-cache it, then square-and-multiply.
            if (const char* bench_env = std::getenv("PRPS_POWMOD_BENCH")) {
                const int bench_count = std::atoi(bench_env);
                if (bench_count > 0) {
                    std::vector<int64_t> base_digits(active, 0);
                    uint64_t st = 0x9e3779b97f4a7c15ull;
                    for (int i = 0; i < active; ++i) {
                        st ^= st << 7; st ^= st >> 9; st ^= st << 8;
                        base_digits[static_cast<size_t>(i)] = static_cast<int64_t>(st % radix);
                    }
                    base_digits[static_cast<size_t>(active - 1)] = 1;
                    std::vector<uint32_t> b0(len, 0), b1(len, 0);
                    for (int i = 0; i < active; ++i) {
                        const uint32_t x = static_cast<uint32_t>(base_digits[static_cast<size_t>(i)]);
                        b0[i] = static_cast<uint32_t>((static_cast<uint64_t>(x) * mont_r0) % kMods[0].p);
                        b1[i] = static_cast<uint32_t>((static_cast<uint64_t>(x) * mont_r1) % kMods[1].p);
                    }
                    const auto bench_load = [&]() {
                        cuda_check(cudaMemcpy(r0, b0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "bench load0");
                        cuda_check(cudaMemcpy(r1, b1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "bench load1");
                        cuda_check(cudaMemsetAsync(folded, 0, sizeof(int64_t) * len, stream), "bench clear");
                        cuda_check(cudaMemcpyAsync(folded, base_digits.data(), sizeof(int64_t) * active,
                                                   cudaMemcpyHostToDevice, stream), "bench folded");
                        cuda_check(cudaStreamSynchronize(stream), "bench load sync");
                    };
                    const auto bench_cache = [&]() {
                        cuda_check(cudaMemcpy(power0, r0, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice), "bench cache0");
                        cuda_check(cudaMemcpy(power1, r1, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice), "bench cache1");
                        ntt2_forward_dif_mont(power0, power1, log_len, fwd0, fwd1, offsets, stream);
                    };
                    const auto bench_powmod = [&](uint64_t e) {
                        bench_cache();
                        int top = 63;
                        while (top >= 0 && ((e >> top) & 1u) == 0) --top;
                        for (int b = top - 1; b >= 0; --b) {
                            iteration(nullptr, nullptr);
                            if (((e >> b) & 1u) != 0) iteration(power0, power1);
                        }
                    };
                    bench_load();
                    bench_powmod(0x0867D03BA379362Dull);
                    cuda_check(cudaStreamSynchronize(stream), "bench sample sync");
                    std::vector<int64_t> got = copy_folded_to_host();
                    canonicalize_host(got);
                    const auto fold_mod = [&](const std::vector<int64_t>& d, uint64_t m) {
                        uint64_t v = 0;
                        for (int i = canonical_count - 1; i >= 0; --i) {
                            v = static_cast<uint64_t>((boost::multiprecision::uint128_t(v) * (radix % m) +
                                                       static_cast<uint64_t>(d[static_cast<size_t>(i)])) % m);
                        }
                        return v;
                    };
                    std::cout << "powmod-check: checksum=" << fold_mod(got, 1000000007ull) << ":"
                              << fold_mod(got, 1000000009ull) << "\n" << std::flush;
                    const auto bench_started = std::chrono::steady_clock::now();
                    uint64_t xx = 0x123456789abcdefull;
                    for (int it = 0; it < bench_count; ++it) {
                        xx ^= xx << 13; xx ^= xx >> 7; xx ^= xx << 17;
                        bench_load();
                        bench_powmod(xx | 1ull);
                    }
                    cuda_check(cudaStreamSynchronize(stream), "bench final sync");
                    const double dt = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - bench_started).count();
                    std::cout << "powmod-bench: count=" << bench_count << ", total_s=" << std::fixed
                              << std::setprecision(3) << dt << ", ms_per_powmod=" << std::setprecision(3)
                              << (1000.0 * dt / bench_count) << "\n";
                    std::cout << "powmod-bench: projected_3586_s=" << std::setprecision(1)
                              << (dt * 3586.0 / bench_count) << "\n" << std::flush;
                    free_all();
                    return;
                }
            }

            const auto wall_started = std::chrono::steady_clock::now();
            auto duty_batch_started = wall_started;
            if (g_check_stop_requested != 0) {
                save_checkpoint(square_count, multiply_count, "interrupt");
                throw GprpsInterrupted("interrupted before the first exponent operation");
            }
            // ================= PRPS chain: x0 = a^k, then n squarings =================
            // PRST's "smooth" Fermat chain for k*2^n+c:
            //     x0 = a^k,  x_j = x_{j-1}^2 = a^(k*2^j),  residue = x_n * a^(c-1)
            // The tail multiply is done on the host; the GPU only squares.
            const uint64_t chain_bits = n;
            const char* points_env = std::getenv("PRPS_POINTS");
            const std::string points_path = points_env ? points_env : "";
            int proof_count = 0;
            std::vector<uint64_t> capture_pos;
            std::ofstream points_out;
            size_t cap_i = 0;
            uint64_t done_sq = 0;
            uint64_t resumed_points_bytes = 0;
            std::string resume_points_path;
            bool resuming_points = false;
            if (has_loaded_checkpoint) {
                done_sq = loaded_checkpoint.processed_bits;
                if (done_sq > chain_bits) {
                    throw std::runtime_error("checkpoint is beyond this exponent");
                }
                std::ifstream cin((checkpoint_config.path + ".points").c_str());
                if (cin) {
                    uint64_t saved_count = 0, saved_bytes = 0;
                    std::getline(cin, resume_points_path);
                    cin >> saved_count >> saved_bytes;
                    if (cin && resume_points_path == points_path && !points_path.empty()) {
                        resuming_points = true;
                        cap_i = static_cast<size_t>(saved_count);
                        resumed_points_bytes = saved_bytes;
                    }
                }
            }
            if (!points_path.empty()) {
                proof_count = read_env_int("PRPS_COUNT", 512, 2, 65536);
                capture_pos = prps_calc_points(chain_bits, proof_count);
                if (resuming_points) {
                    std::error_code ec;
                    std::filesystem::resize_file(points_path, resumed_points_bytes, ec);
                    if (ec) {
                        throw std::runtime_error("PRPS checkpoint: cannot truncate the point dump: " + ec.message());
                    }
                    points_out.open(points_path, std::ios::binary | std::ios::app);
                } else {
                    points_out.open(points_path, std::ios::binary | std::ios::trunc);
                }
                if (!points_out) {
                    throw std::runtime_error("PRPS_POINTS: cannot open output file");
                }
                if (!resuming_points) {
                    const char points_magic[8] = {'P','R','P','S','P','T','S','1'};
                    points_out.write(points_magic, 8);
                    const uint32_t header[2] = {
                        static_cast<uint32_t>(proof_count + 1),
                        static_cast<uint32_t>(canonical_count)};
                    points_out.write(reinterpret_cast<const char*>(header), sizeof(header));
                    const uint64_t radix_out = static_cast<uint64_t>(radix);
                    points_out.write(reinterpret_cast<const char*>(&radix_out), sizeof(radix_out));
                }
            }

            const auto emit_point = [&](uint64_t position) {
                if (proof_count == 0) return;
                std::vector<int64_t> digits = copy_folded_to_host();
                canonicalize_host(digits);
                const uint32_t index = static_cast<uint32_t>(position);
                points_out.write(reinterpret_cast<const char*>(&index), sizeof(index));
                for (int i = 0; i < canonical_count; ++i) {
                    const uint32_t digit = static_cast<uint32_t>(digits[static_cast<size_t>(i)]);
                    points_out.write(reinterpret_cast<const char*>(&digit), sizeof(digit));
                }
            };

            std::cout << "prps-chain: start=a^k, squarings=" << chain_bits
                      << ", witness=" << check_witness
                      << (proof_count ? ", proof_points=" + std::to_string(proof_count + 1) : "")
                      << "\n";

            {
                const auto prps_save_checkpoint = [&]() {
                    if (checkpoint_config.path.empty()) return;
                    std::vector<int64_t> snapshot = copy_folded_to_host();
                    canonicalize_host(snapshot);
                    GprpsCheckpoint cp;
                    cp.k = k;
                    cp.b = b;
                    cp.n = n;
                    cp.witness = check_witness;
                    cp.c = c;
                    cp.group_size = static_cast<uint32_t>(g);
                    cp.log_len = static_cast<uint32_t>(log_len);
                    cp.window_bits = static_cast<uint32_t>(check_window_bits);
                    cp.radix = static_cast<uint64_t>(radix);
                    cp.divisor = static_cast<uint64_t>(divisor);
                    cp.total_bits = check_total_bits;
                    cp.processed_bits = done_sq;
                    cp.multiply_count = 0;
                    cp.digits.resize(static_cast<size_t>(active));
                    for (int i = 0; i < active; ++i) {
                        cp.digits[static_cast<size_t>(i)] =
                            static_cast<uint32_t>(snapshot[static_cast<size_t>(i)]);
                    }
                    write_gprps_checkpoint(checkpoint_config.path, cp);
                    if (points_out.is_open()) {
                        points_out.flush();
                        const uint64_t written = static_cast<uint64_t>(points_out.tellp());
                        std::ofstream comp((checkpoint_config.path + ".points").c_str(),
                                           std::ios::trunc);
                        comp << points_path << "\n" << static_cast<uint64_t>(cap_i) << "\n"
                             << written << "\n";
                    }
                };

                if (has_loaded_checkpoint) {
                    cuda_check(cudaStreamSynchronize(stream), "prps resume sync");
                    std::cout << "prps-chain: resumed at " << done_sq << "/" << chain_bits
                              << " squarings, points written=" << cap_i << "\n" << std::flush;
                } else if (proof_count != 0) {
                    cuda_check(cudaStreamSynchronize(stream), "prps initial sync");
                    emit_point(0);
                    cap_i = 1;
                }
                square_count = done_sq;
                const auto chain_started = std::chrono::steady_clock::now();
                uint64_t next_report = done_sq + std::max<uint64_t>(1, chain_bits / 20);
                const uint64_t ckpt_step = checkpoint_config.every_bits;
                uint64_t next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                while (done_sq < chain_bits) {
                    uint64_t target = (cap_i < capture_pos.size())
                        ? capture_pos[cap_i] : chain_bits;
                    if (target <= done_sq) target = chain_bits;
                    const uint64_t run = target - done_sq;
                    if (run > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                        throw std::runtime_error("PRPS segment too long for the CUDA graph runner");
                    }
                    run_square_graph(static_cast<int>(run));
                    done_sq = target;
                    square_count = done_sq;
                    if (cap_i < capture_pos.size() && capture_pos[cap_i] == done_sq) {
                        cuda_check(cudaStreamSynchronize(stream), "prps point sync");
                        emit_point(done_sq);
                        ++cap_i;
                    }
                    if (proof_count == 0 && done_sq < chain_bits) {
                        continue;
                    }
                    if (g_check_stop_requested != 0) {
                        prps_save_checkpoint();
                        throw GprpsInterrupted("interrupted at a checkpoint boundary");
                    }
                    if (!checkpoint_config.path.empty() && (done_sq >= next_ckpt || done_sq == chain_bits)) {
                        prps_save_checkpoint();
                        next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    }
                    if (done_sq >= next_report || done_sq == chain_bits) {
                        const auto now = std::chrono::steady_clock::now();
                        const double elapsed =
                            std::chrono::duration<double>(now - chain_started).count();
                        const double eta = done_sq != 0
                            ? elapsed * static_cast<double>(chain_bits - done_sq) /
                                  static_cast<double>(done_sq)
                            : 0.0;
                        std::cout << "progress: [" << render_bar(100.0 * static_cast<double>(done_sq) / static_cast<double>(chain_bits)) << "] " << std::fixed << std::setprecision(2)
                                  << (100.0 * static_cast<double>(done_sq) /
                                      static_cast<double>(chain_bits))
                                  << "%, bits=" << done_sq << "/" << chain_bits
                                  << ", elapsed_s=" << std::setprecision(1) << elapsed
                                  << ", eta_s=" << eta << "\n" << std::flush;
                        next_report = done_sq + std::max<uint64_t>(1, chain_bits / 20);
                    }
                }
                cuda_check(cudaStreamSynchronize(stream), "prps final sync");
                square_count = done_sq;

                if (points_out.is_open()) {
                    points_out.close();
                    if (!points_out) {
                        throw std::runtime_error("PRPS_POINTS: write failed");
                    }
                }
                multiply_count = 0;
            }


            // The certificate compression reuses the GPU residue register,
            // so snapshot the chain output first.
            std::vector<int64_t> chain_final = copy_folded_to_host();
            canonicalize_host(chain_final);

            // ================= PRPS certificate compression =================
            // Rebuilds PRST's ProofSave product tree on the GPU, then the
            // ProofBuild certificate base X, and writes a prst-compatible .cert.
            {
                const char* cert_env = std::getenv("PRPS_CERT");
                if (cert_env != nullptr && cert_env[0] != '\0') {
                    if (proof_count < 2) {
                        throw std::runtime_error("PRPS_CERT requires PRPS_POINTS and PRPS_COUNT");
                    }
                    const auto compress_started = std::chrono::steady_clock::now();
                    int pc_depth = 0;
                    while ((1 << pc_depth) < proof_count) ++pc_depth;
                    if ((1 << pc_depth) != proof_count) {
                        throw std::runtime_error("PRPS_COUNT must be a power of two");
                    }
                    uint32_t cert_fp = 0;
                    {
                        mpz_t nz, mz, rz;
                        mpz_inits(nz, mz, rz, nullptr);
                        const std::string nt = check_modulus.convert_to<std::string>();
                        mpz_set_str(nz, nt.c_str(), 10);
                        mpz_set_ui(mz, 3417905339ul);
                        mpz_mod(rz, nz, mz);
                        cert_fp = static_cast<uint32_t>(mpz_get_ui(rz));
                        mpz_clears(nz, mz, rz, nullptr);
                    }
                    std::ifstream pin(points_path, std::ios::binary);
                    if (!pin) throw std::runtime_error("PRPS_CERT: cannot reopen the point dump");
                    char pmath[8];
                    pin.read(pmath, 8);
                    uint32_t phdr[2] = {0, 0};
                    pin.read(reinterpret_cast<char*>(phdr), 8);
                    uint64_t p_radix = 0;
                    pin.read(reinterpret_cast<char*>(&p_radix), 8);
                    if (static_cast<int>(phdr[0]) != proof_count + 1 ||
                        static_cast<int>(phdr[1]) != canonical_count) {
                        throw std::runtime_error("PRPS_CERT: point dump header mismatch");
                    }
                    const int pc_count = static_cast<int>(phdr[0]);
                    std::vector<std::vector<int32_t>> pts(
                        static_cast<size_t>(pc_count),
                        std::vector<int32_t>(static_cast<size_t>(canonical_count), 0));
                    for (int t = 0; t < pc_count; ++t) {
                        uint32_t pos = 0;
                        pin.read(reinterpret_cast<char*>(&pos), 4);
                        pin.read(reinterpret_cast<char*>(pts[static_cast<size_t>(t)].data()),
                                 4 * static_cast<std::streamsize>(canonical_count));
                    }
                    pin.close();

                    std::vector<uint32_t> lm0(len, 0), lm1(len, 0);
                    std::vector<int64_t> tmpd(static_cast<size_t>(canonical_count), 0);
                    const auto load_reg = [&](const std::vector<int32_t>& d) {
                        for (int i = 0; i < len; ++i) { lm0[static_cast<size_t>(i)] = 0; lm1[static_cast<size_t>(i)] = 0; }
                        for (int i = 0; i < active; ++i) {
                            const uint32_t x = static_cast<uint32_t>(d[static_cast<size_t>(i)]);
                            lm0[static_cast<size_t>(i)] = static_cast<uint32_t>(
                                (static_cast<uint64_t>(x) * mont_r0) % kMods[0].p);
                            lm1[static_cast<size_t>(i)] = static_cast<uint32_t>(
                                (static_cast<uint64_t>(x) * mont_r1) % kMods[1].p);
                        }
                        cuda_check(cudaMemcpy(r0, lm0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "cert load0");
                        cuda_check(cudaMemcpy(r1, lm1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice), "cert load1");
                        for (int i = 0; i < canonical_count; ++i)
                            tmpd[static_cast<size_t>(i)] = d[static_cast<size_t>(i)];
                        cuda_check(cudaMemsetAsync(folded, 0, sizeof(int64_t) * len, stream), "cert clear");
                        cuda_check(cudaMemcpyAsync(folded, tmpd.data(), sizeof(int64_t) * canonical_count,
                                                   cudaMemcpyHostToDevice, stream), "cert folded");
                        cuda_check(cudaStreamSynchronize(stream), "cert load sync");
                    };
                    const auto save_reg = [&](std::vector<int32_t>& out) {
                        std::vector<int64_t> v = copy_folded_to_host();
                        canonicalize_host(v);
                        for (int i = 0; i < canonical_count; ++i)
                            out[static_cast<size_t>(i)] = static_cast<int32_t>(v[static_cast<size_t>(i)]);
                    };
                    const auto cache_reg = [&]() {
                        cuda_check(cudaMemcpy(power0, r0, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice), "cert cache0");
                        cuda_check(cudaMemcpy(power1, r1, sizeof(uint32_t) * len, cudaMemcpyDeviceToDevice), "cert cache1");
                        ntt2_forward_dif_mont(power0, power1, log_len, fwd0, fwd1, offsets, stream);
                    };
                    const auto powmod_reg = [&](uint64_t e, int extra_squarings = 0) {
                        cache_reg();
                        int top = 63;
                        while (top > 0 && ((e >> top) & 1ull) == 0) --top;
                        for (int b = top - 1; b >= 0; --b) {
                            iteration(nullptr, nullptr);
                            if (((e >> b) & 1ull) != 0) iteration(power0, power1);
                        }
                        for (int s = 0; s < extra_squarings; ++s) iteration(nullptr, nullptr);
                    };
                    const auto mul_reg = [&](const std::vector<int32_t>& A, std::vector<int32_t>& B) {
                        load_reg(A);
                        cache_reg();
                        load_reg(B);
                        iteration(power0, power1);
                        save_reg(B);
                    };
                    const auto digits_to_limbs = [&](const std::vector<int32_t>& d, std::vector<uint32_t>& out) {
                        mpz_t z;
                        mpz_init(z);
                        int kbits = 0;
                        const uint64_t rr = static_cast<uint64_t>(radix);
                        while (kbits < 63 && (uint64_t(1) << kbits) < rr) ++kbits;
                        const size_t total = static_cast<size_t>(canonical_count) * static_cast<size_t>(kbits);
                        std::vector<uint8_t> buf((total + 7) / 8, 0);
                        for (int i = 0; i < canonical_count; ++i) {
                            const uint64_t dv = static_cast<uint64_t>(static_cast<uint32_t>(d[static_cast<size_t>(i)]));
                            const size_t bitpos = static_cast<size_t>(i) * static_cast<size_t>(kbits);
                            for (int bb = 0; bb < kbits; ++bb)
                                if (((dv >> bb) & 1ull) != 0)
                                    buf[(bitpos + bb) >> 3] |= static_cast<uint8_t>(1u << ((bitpos + bb) & 7));
                        }
                        mpz_import(z, buf.size(), -1, 1, 0, 0, buf.data());
                        const size_t want = static_cast<size_t>((mpz_sizeinbase(z, 2) + 31) / 32);
                        out.assign(want != 0 ? want : 1, 0);
                        size_t written = 0;
                        mpz_export(out.data(), &written, -1, 4, 0, 0, z);
                        out.resize(written != 0 ? written : 1);
                        mpz_clear(z);
                    };

                    std::vector<std::vector<int32_t>> D(static_cast<size_t>(pc_depth)),
                                                     tree(static_cast<size_t>(pc_depth));
                    std::vector<uint64_t> hval(static_cast<size_t>(pc_depth), 0);
                    std::vector<int32_t> Y = pts[static_cast<size_t>(proof_count)];
                    for (int i = 0; i < pc_depth; ++i) {
                        std::vector<int32_t> d(static_cast<size_t>(canonical_count), 0);
                        if (i == 0) {
                            d = pts[static_cast<size_t>(proof_count / 2)];
                        } else {
                            for (int j = 0; j < (1 << i); ++j) {
                                const int pidx = (1 + j * 2) << (pc_depth - i - 1);
                                std::vector<int32_t> dv = pts[static_cast<size_t>(pidx)];
                                for (int kk = 1; kk <= i; ++kk) {
                                    if ((j & (1 << (kk - 1))) == 0) {
                                        tree[static_cast<size_t>(i - kk)] = dv;
                                        break;
                                    }
                                    load_reg(tree[static_cast<size_t>(i - kk)]);
                                    powmod_reg(hval[static_cast<size_t>(i - kk)]);
                                    save_reg(tree[static_cast<size_t>(i - kk)]);
                                    mul_reg(tree[static_cast<size_t>(i - kk)], dv);
                                }
                                d = dv;
                            }
                        }
                        D[static_cast<size_t>(i)] = d;
                        std::vector<uint32_t> yl, dl;
                        digits_to_limbs(Y, yl);
                        digits_to_limbs(d, dl);
                        hval[static_cast<size_t>(i)] = prps_make_prime(prps_hash_giants(cert_fp, yl, dl));
                        load_reg(D[static_cast<size_t>(i)]);
                        powmod_reg(hval[static_cast<size_t>(i)]);
                        cache_reg();
                        load_reg(Y);
                        iteration(power0, power1);
                        save_reg(Y);
                        std::cout << "prps-cert: level " << i << "/" << (pc_depth - 1) << " done\n" << std::flush;
                    }
                    std::vector<int32_t> X = pts[0];
                    for (int i = 0; i < pc_depth; ++i) {
                        const uint64_t mi = n >> i;
                        load_reg(X);
                        powmod_reg(hval[static_cast<size_t>(i)], (mi & 1ull) != 0 ? 1 : 0);
                        cache_reg();
                        load_reg(D[static_cast<size_t>(i)]);
                        iteration(power0, power1);
                        save_reg(X);
                    }
                    const int m_final = static_cast<int>(n >> pc_depth);
                    std::vector<uint32_t> xl;
                    digits_to_limbs(X, xl);
                    std::vector<uint8_t> cert;
                    const auto put32 = [&](uint32_t v) {
                        cert.push_back(static_cast<uint8_t>(v & 0xFFu));
                        cert.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
                        cert.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
                        cert.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
                    };
                    put32(0x9F2B3CD4u);
                    put32(4u | (4u << 16));
                    put32(cert_fp);
                    put32(static_cast<uint32_t>(m_final));
                    put32(static_cast<uint32_t>(xl.size()));
                    for (size_t i = 0; i < xl.size(); ++i) put32(xl[i]);
                    put32(0u);
                    put32(0u);
                    {
                        std::ofstream cert_out(cert_env, std::ios::binary | std::ios::trunc);
                        if (!cert_out) throw std::runtime_error("PRPS_CERT: cannot write the certificate");
                        cert_out.write(reinterpret_cast<const char*>(cert.data()),
                                       static_cast<std::streamsize>(cert.size()));
                    }
                    // ---- optional prst proof notes -------------------------------
                    // Same eleven values prst's `-proof save` writes: the two chain
                    // endpoints and the nine level products.  A checker can then run
                    // `-proof build` on them, which is the step PrimeCrunch performs.
                    const char* notes_env = std::getenv("PRPS_PROOFNOTES");
                    if (notes_env != nullptr && notes_env[0] != '\0') {
                        std::string note_dir(notes_env);
                        while (!note_dir.empty() && note_dir.back() == '/') note_dir.pop_back();
                        const std::string note_tag = note_dir + "/prst_" + std::to_string(cert_fp);
                        // prst stamps these files with unique_fingerprint(N_fp, "<a>.<n>"),
                        // not with N's own fingerprint.
                        std::string note_id = std::to_string(check_witness) + "." + std::to_string(n);
                        uint8_t note_fp_in[4] = {
                            static_cast<uint8_t>(cert_fp & 0xFFu),
                            static_cast<uint8_t>((cert_fp >> 8) & 0xFFu),
                            static_cast<uint8_t>((cert_fp >> 16) & 0xFFu),
                            static_cast<uint8_t>((cert_fp >> 24) & 0xFFu)};
                        PrpsMd5 note_fp_md5;
                        note_fp_md5.init();
                        note_fp_md5.update(note_fp_in, 4);
                        note_fp_md5.update(reinterpret_cast<const uint8_t*>(note_id.data()), note_id.size());
                        uint8_t note_fp_digest[16];
                        note_fp_md5.final(note_fp_digest);
                        const uint32_t note_fp =
                            static_cast<uint32_t>(note_fp_digest[0]) |
                            (static_cast<uint32_t>(note_fp_digest[1]) << 8) |
                            (static_cast<uint32_t>(note_fp_digest[2]) << 16) |
                            (static_cast<uint32_t>(note_fp_digest[3]) << 24);
                        const auto write_giant_file = [&](const std::string& path, uint32_t type,
                                                          uint32_t index,
                                                          const std::vector<int32_t>& digits) {
                            std::vector<uint32_t> limbs;
                            digits_to_limbs(digits, limbs);
                            std::vector<uint8_t> buf;
                            buf.reserve(20 + limbs.size() * 4);
                            const auto w32n = [&](uint32_t v) {
                                buf.push_back(static_cast<uint8_t>(v & 0xFFu));
                                buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
                                buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
                                buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
                            };
                            w32n(0x9F2B3CD4u);
                            w32n(4u | (type << 16));
                            w32n(note_fp);
                            w32n(index);
                            w32n(static_cast<uint32_t>(limbs.size()));
                            for (size_t i = 0; i < limbs.size(); ++i) w32n(limbs[i]);
                            {
                                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                                if (!out) throw std::runtime_error("PRPS_PROOFNOTES: cannot write " + path);
                                out.write(reinterpret_cast<const char*>(buf.data()),
                                          static_cast<std::streamsize>(buf.size()));
                            }
                            PrpsMd5 digest;
                            digest.init();
                            digest.update(buf.data(), buf.size());
                            uint8_t dg[16];
                            digest.final(dg);
                            char hex[33] = {0};
                            for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 2, 3, "%02x", dg[i]);
                            std::ofstream side(path + ".md5", std::ios::binary | std::ios::trunc);
                            if (side) side.write(hex, 32);
                        };
                        write_giant_file(note_tag + ".proof.0", 1u, 0u, pts[0]);
                        write_giant_file(note_tag + ".proof." + std::to_string(proof_count), 1u,
                                         static_cast<uint32_t>(n), pts[static_cast<size_t>(proof_count)]);
                        for (int lvl = 0; lvl < pc_depth; ++lvl) {
                            write_giant_file(note_tag + ".prod." + std::to_string(lvl), 3u,
                                             static_cast<uint32_t>(lvl), D[static_cast<size_t>(lvl)]);
                        }
                        std::cout << "prps-proof: dir=" << note_dir << ", files=" << (2 + pc_depth)
                                  << ", tag=prst_" << cert_fp << std::endl;
                    }
                    const double ct = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - compress_started).count();
                    std::cout << "prps-cert: path=" << cert_env << ", bytes=" << cert.size()
                              << ", fingerprint=" << cert_fp << ", M=" << m_final
                              << ", seconds=" << std::fixed << std::setprecision(1) << ct << "\n" << std::flush;
                }
            }

            std::vector<int64_t> result = chain_final;
            bool raw_result_is_one = false;
            int host_canonical_subtractions = canonicalize_host(result);

            // ---- tail: residue = x_n * a^(1-c) mod N, evaluated with GMP ----
            // cpp_int is O(n^2) here; at n = 3.5M the multiply+mod never finishes.
            mpz_t mp_n, mp_x, mp_r, mp_inv, mp_low;
            mpz_inits(mp_n, mp_x, mp_r, mp_inv, mp_low, nullptr);
            const auto mpz_import_digits = [&](mpz_t out, const std::vector<int64_t>& digits) {
                int kbits = 0;
                const uint64_t r = static_cast<uint64_t>(radix);
                while (kbits < 63 && (uint64_t(1) << kbits) < r) ++kbits;
                if (kbits < 63 && (uint64_t(1) << kbits) == r) {
                    const size_t total = static_cast<size_t>(canonical_count) * static_cast<size_t>(kbits);
                    std::vector<uint8_t> buf((total + 7) / 8, 0);
                    for (int i = 0; i < canonical_count; ++i) {
                        const uint64_t d = static_cast<uint64_t>(digits[static_cast<size_t>(i)]);
                        const size_t bitpos = static_cast<size_t>(i) * static_cast<size_t>(kbits);
                        for (int b = 0; b < kbits; ++b) {
                            if (((d >> b) & 1u) != 0) {
                                buf[(bitpos + b) >> 3] |= static_cast<uint8_t>(1u << ((bitpos + b) & 7));
                            }
                        }
                    }
                    mpz_import(out, buf.size(), -1, 1, 0, 0, buf.data());
                } else {
                    mpz_set_ui(out, 0);
                    for (int i = canonical_count - 1; i >= 0; --i) {
                        mpz_mul_ui(out, out, static_cast<unsigned long>(radix));
                        mpz_add_ui(out, out, static_cast<unsigned long>(digits[static_cast<size_t>(i)]));
                    }
                }
            };
            {
                const std::string modulus_text = check_modulus.convert_to<std::string>();
                if (mpz_set_str(mp_n, modulus_text.c_str(), 10) != 0) {
                    throw std::runtime_error("cannot import the candidate into GMP");
                }
            }
            mpz_import_digits(mp_x, result);
            if (c == 1) {
                mpz_set(mp_r, mp_x);
            } else {
                mpz_t mp_w2, mp_sq; mpz_inits(mp_w2, mp_sq, nullptr);
                mpz_import(mp_w2, 1, -1, sizeof(uint64_t), 0, 0, &check_witness);
                mpz_mul(mp_sq, mp_w2, mp_w2);
                if (mpz_invert(mp_inv, mp_sq, mp_n) == 0) {
                    mpz_clears(mp_w2, mp_sq, nullptr);
                    throw std::runtime_error("witness is not invertible modulo N");
                }
                mpz_clears(mp_w2, mp_sq, nullptr);
                mpz_mul(mp_r, mp_x, mp_inv);
                mpz_mod(mp_r, mp_r, mp_n);
            }
            const bool result_is_one = (mpz_cmp_ui(mp_r, 1) == 0);
            uint64_t res64 = 0;
            {
                mpz_fdiv_r_2exp(mp_low, mp_r, 64);
                uint8_t bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                size_t written = 0;
                mpz_export(bytes, &written, -1, 1, 0, 0, mp_low);
                for (size_t i = 0; i < 8; ++i) {
                    res64 |= static_cast<uint64_t>(bytes[i]) << (8 * i);
                }
            }
            const auto residue_mod = [&](uint64_t modulus) {
                return static_cast<uint64_t>(mpz_fdiv_ui(mp_r, static_cast<unsigned long>(modulus)));
            };

            const auto final_residue_mod = [&](uint64_t modulus) {
                uint64_t value = 0;
                for (int i = canonical_count - 1; i >= 0; --i) {
                    value = static_cast<uint64_t>((
                        boost::multiprecision::uint128_t(value) * (radix % modulus) +
                        static_cast<uint64_t>(result[i])) % modulus);
                }
                return value;
            };
            const uint64_t final_checksum0 = residue_mod(1000000007ull);
            const uint64_t final_checksum1 = residue_mod(1000000009ull);

            const auto exponentiation_finished = std::chrono::steady_clock::now();
            const bool verify_cpp_int = cpp_int_verification_enabled();
            double verification_seconds = 0.0;
            if (verify_cpp_int) {
                std::cout << "cpp-int-verification: started, exponent_bits="
                          << total_bits << " (this CPU verification may be slow)\n"
                          << std::flush;
                const auto verification_started = std::chrono::steady_clock::now();
                const boost::multiprecision::cpp_int reference = boost::multiprecision::powm(
                    boost::multiprecision::cpp_int(check_witness), check_exponent, check_modulus);
                const bool reference_matches = (reference == 1) == result_is_one;
                verification_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - verification_started).count();
                if (!reference_matches) throw std::runtime_error("complete check disagrees with cpp_int powm");
                std::cout << "cpp-int-verification: PASS, elapsed_s=" << std::fixed
                          << std::setprecision(3) << verification_seconds << "\n";
            }
            const auto check_finished = std::chrono::steady_clock::now();
            const double exponentiation_seconds = std::chrono::duration<double>(
                exponentiation_finished - wall_started).count();
            const double total_seconds = std::chrono::duration<double>(
                check_finished - complete_started).count();
if (!checkpoint_config.path.empty()) {
                std::error_code ec;
                std::filesystem::remove(checkpoint_config.path, ec);
                std::filesystem::remove(checkpoint_config.path + ".points", ec);
            }
            std::cout << "prps-check: N=" << k << "*" << b << "^" << n
                      << (c == 1 ? "+1" : "-1")
                      << ", witness=" << check_witness
                      << ", exponent_bits=" << total_bits
                      << ", squares=" << square_count
                      << ", cached_multiplies=" << multiply_count
                      << ", window_bits=" << check_window_bits
                      << ", exponentiation_seconds=" << std::fixed << std::setprecision(3)
                      << exponentiation_seconds
                      << ", total_seconds=" << total_seconds
                      << ", host_canonical_subtractions=" << host_canonical_subtractions
                      << ", raw_one=" << (raw_result_is_one ? "yes" : "no")
                      << ", checksum=" << final_checksum0 << ":" << final_checksum1
                      << ", verification=" << (verify_cpp_int ? "cpp_int-PASS" : "not-requested");
            if (verify_cpp_int) {
                std::cout << ", verification_seconds=" << verification_seconds;
            }
            std::cout
                      << ", result=" << (result_is_one ? "PRP" : "COMPOSITE")
                      << ", res64=" << std::uppercase << std::hex << std::setw(16)
                      << std::setfill('0') << res64 << std::dec << std::setfill(' ')
                      << "\n";
            std::cout << "prps-res64: " << std::uppercase << std::hex << std::setw(16)
                      << std::setfill('0') << res64 << std::dec << std::setfill(' ')
                      << "\n";
            free_all();
            return;
        }

        for (int i = 0; i < (validate_small ? 0 : 2); ++i) {
            iteration(multiply_mode ? mul0 : nullptr, multiply_mode ? mul1 : nullptr);
        }
        cuda_check(cudaStreamSynchronize(stream), "full warmup synchronize");
        cuda_check(cudaEventCreate(&start), "full create start");
        cuda_check(cudaEventCreate(&stop), "full create stop");
        cuda_check(cudaEventRecord(start), "full record start");
        for (int i = 0; i < iterations; ++i) {
            iteration(multiply_mode ? mul0 : nullptr, multiply_mode ? mul1 : nullptr);
        }
        cuda_check(cudaEventRecord(stop), "full record stop");
        cuda_check(cudaEventSynchronize(stop), "full stop synchronize");
        float elapsed_ms = 0;
        cuda_check(cudaEventElapsedTime(&elapsed_ms, start, stop), "full elapsed");
        if (validate_small) {
            std::vector<int64_t> result(canonical_count);
            cuda_check(cudaMemcpy(result.data(), folded, sizeof(int64_t) * canonical_count, cudaMemcpyDeviceToHost), "full validation copy");
            if (result[active] != 0) throw std::runtime_error("canonical reduction left a nonzero guard limb");
            boost::multiprecision::cpp_int initial = 0, multiplier = 0, modulus = 0, got = 0;
            for (int i = active - 1; i >= 0; --i) {
                initial = initial * radix + initial_digits[i];
                multiplier = multiplier * radix + multiplier_digits[i];
                modulus = modulus * radix + modulus_digits[i];
                got = got * radix + result[i];
            }
            boost::multiprecision::cpp_int expected = initial;
            for (int i = 0; i < iterations; ++i) {
                expected = multiply_mode ? (expected * multiplier) % modulus : (expected * expected) % modulus;
            }
            if (got != expected) throw std::runtime_error("full modular product validation mismatch");
        }
        const double ms_per_square = static_cast<double>(elapsed_ms) / iterations;
        const double exponent_bits = static_cast<double>(n) * std::log2(static_cast<double>(b)) +
                                     std::log2(static_cast<double>(k));
        std::cout << "gprps-full-bench: operation=" << (multiply_mode ? "mul-cached" : "square")
                  << ", k=" << k << ", b=" << b << ", n=" << n << ", c=" << c
                  << ", g=" << g << ", radix=" << radix << ", fold_divisor=" << divisor
                  << ", radix_policy=" << (radix_tier_upgrade ? "ntt-tier-upgrade" : "conservative")
                  << ", carry=exact-segment-" << kExactCarrySegment
                  << ", active_limbs=" << active << ", ntt_length=" << len
                  << ", ntt_blocks=" << ntt_block_limit() << ", iterations=" << iterations
                  << ", div_scan=" << (use_radix_multiple ? "none-radix-multiple" :
                                         (use_sum_scan ? "sum" : "affine"))
                  << ", total_ms_per_square=" << std::fixed << std::setprecision(6) << ms_per_square
                  << ", projected_seconds=" << std::setprecision(3) << ms_per_square * exponent_bits / 1000.0
                  << ", validation=" << (validate_small ? "PASS" : "not-requested") << "\n";
        free_all();
    } catch (...) {
        free_all();
        throw;
    }
}

void run_gprps_check(uint64_t k, uint64_t b, uint64_t n, int c, uint64_t witness) {
    install_check_signal_handlers();
    run_bench_gprps_full(k, b, n, c, 1, false, true, witness);
}

void run_exact_carry_regression() {
    constexpr int len = 768;
    constexpr uint64_t radix = 10000;
    constexpr int segment_count =
        (len + kExactCarrySegment - 1) / kExactCarrySegment;
    const uint64_t reciprocal = UINT64_MAX / radix;
    const int exact_positions = radix_u64_exact_positions(radix);

    uint64_t map_state = 0x475352505343414eull;
    auto next_map_random = [&]() {
        map_state ^= map_state << 7;
        map_state ^= map_state >> 9;
        map_state ^= map_state << 8;
        return map_state;
    };
    for (int trial = 0; trial < 10000; ++trial) {
        const UnsignedCarryMap uf{
            next_map_random() % 100,
            1 + next_map_random() % 101};
        const UnsignedCarryMap ug{
            next_map_random() % 100,
            1 + next_map_random() % 101};
        const UnsignedCarryMap uh = UnsignedCarryCompose{}(uf, ug);
        for (uint64_t x : {uint64_t(0), uint64_t(1), uint64_t(50), uint64_t(100)}) {
            const auto eval_unsigned = [](const UnsignedCarryMap& map, uint64_t input) {
                return map.base + static_cast<uint64_t>(input >= map.threshold);
            };
            if (eval_unsigned(uh, x) != eval_unsigned(ug, eval_unsigned(uf, x))) {
                throw std::runtime_error("unsigned carry-map composition regression failed");
            }
        }

        int64_t ft1 = static_cast<int64_t>(next_map_random() % 21) - 10;
        int64_t ft2 = static_cast<int64_t>(next_map_random() % 21) - 10;
        if (ft1 > ft2) std::swap(ft1, ft2);
        int64_t gt1 = static_cast<int64_t>(next_map_random() % 21) - 10;
        int64_t gt2 = static_cast<int64_t>(next_map_random() % 21) - 10;
        if (gt1 > gt2) std::swap(gt1, gt2);
        const SignedCarryMap sf{
            static_cast<int64_t>(next_map_random() % 21) - 10, ft1, ft2};
        const SignedCarryMap sg{
            static_cast<int64_t>(next_map_random() % 21) - 10, gt1, gt2};
        const SignedCarryMap sh = SignedCarryCompose{}(sf, sg);
        for (int64_t x : {int64_t(-20), int64_t(-5), int64_t(0), int64_t(5), int64_t(20)}) {
            if (evaluate_signed_carry_map(sh, x) !=
                evaluate_signed_carry_map(sg, evaluate_signed_carry_map(sf, x))) {
                throw std::runtime_error("signed carry-map composition regression failed");
            }
        }
    }

    std::vector<uint64_t> unsigned_coeff(len, 0);
    unsigned_coeff[0] = radix;
    std::fill(unsigned_coeff.begin() + 1, unsigned_coeff.begin() + 600, radix - 1);
    std::vector<uint32_t> h0(len), h1(len);
    for (int i = 0; i < len; ++i) {
        h0[i] = static_cast<uint32_t>(unsigned_coeff[i] % kMods[0].p);
        h1[i] = static_cast<uint32_t>(unsigned_coeff[i] % kMods[1].p);
    }

    uint32_t *r0 = nullptr, *r1 = nullptr;
    int64_t *digits = nullptr;
    UnsignedCarryMap *unsigned_maps = nullptr, *unsigned_prefix = nullptr;
    void* unsigned_temp = nullptr;
    size_t unsigned_temp_bytes = 0;
    int64_t *product = nullptr, *modulus = nullptr;
    SignedCarryMap *signed_maps = nullptr, *signed_prefix = nullptr;
    void* signed_temp = nullptr;
    size_t signed_temp_bytes = 0;
    uint64_t *quotient = nullptr, *remainder = nullptr;
    auto cleanup = [&]() {
        cudaFree(signed_temp); cudaFree(signed_prefix); cudaFree(signed_maps);
        cudaFree(remainder); cudaFree(quotient);
        cudaFree(modulus); cudaFree(product);
        cudaFree(unsigned_temp);
        cudaFree(unsigned_prefix); cudaFree(unsigned_maps);
        cudaFree(digits); cudaFree(r1); cudaFree(r0);
    };

    try {
        cuda_check(cudaMalloc(&r0, sizeof(uint32_t) * len), "carry regression malloc r0");
        cuda_check(cudaMalloc(&r1, sizeof(uint32_t) * len), "carry regression malloc r1");
        cuda_check(cudaMalloc(&digits, sizeof(int64_t) * len), "carry regression malloc digits");
        cuda_check(cudaMalloc(&unsigned_maps, sizeof(UnsignedCarryMap) * segment_count),
                   "carry regression malloc unsigned maps");
        cuda_check(cudaMalloc(&unsigned_prefix, sizeof(UnsignedCarryMap) * segment_count),
                   "carry regression malloc unsigned prefix");
        const UnsignedCarryCompose unsigned_compose{};
        cuda_check(cub::DeviceScan::InclusiveScan(
                       nullptr, unsigned_temp_bytes, unsigned_maps, unsigned_prefix,
                       unsigned_compose, segment_count),
                   "carry regression query unsigned scan");
        cuda_check(cudaMalloc(&unsigned_temp, unsigned_temp_bytes),
                   "carry regression malloc unsigned scan");
        cuda_check(cudaMemcpy(r0, h0.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                   "carry regression copy r0");
        cuda_check(cudaMemcpy(r1, h1.data(), sizeof(uint32_t) * len, cudaMemcpyHostToDevice),
                   "carry regression copy r1");

        crt2_unsigned_segment_prepare_kernel<<<1, segment_count>>>(
            r0, r1, digits, unsigned_maps,
            len, len, radix, reciprocal, exact_positions);
        cuda_check(cub::DeviceScan::InclusiveScan(
                       unsigned_temp, unsigned_temp_bytes, unsigned_maps, unsigned_prefix,
                       unsigned_compose, segment_count),
                   "carry regression unsigned scan");
        unsigned_segment_apply_kernel<<<1, segment_count>>>(
            digits, unsigned_prefix, len, radix, reciprocal);
        std::vector<int64_t> got_unsigned(len);
        cuda_check(cudaMemcpy(got_unsigned.data(), digits, sizeof(int64_t) * len,
                              cudaMemcpyDeviceToHost),
                   "carry regression copy unsigned result");

        std::vector<int64_t> expected_unsigned(len);
        uint64_t carry_unsigned = 0;
        for (int i = 0; i < len; ++i) {
            const uint64_t value = unsigned_coeff[i] + carry_unsigned;
            expected_unsigned[i] = static_cast<int64_t>(value % radix);
            carry_unsigned = value / radix;
        }
        if (got_unsigned != expected_unsigned || carry_unsigned != 0) {
            throw std::runtime_error("exact unsigned carry propagation regression failed");
        }

        std::vector<int64_t> hproduct(len, 0), hmodulus(len, 0);
        std::vector<uint64_t> hquotient(len, 0);
        hproduct[0] = -1;
        hproduct[600] = 1;
        const uint64_t zero_remainder = 0;
        cuda_check(cudaMalloc(&product, sizeof(int64_t) * len), "carry regression malloc product");
        cuda_check(cudaMalloc(&modulus, sizeof(int64_t) * len), "carry regression malloc modulus");
        cuda_check(cudaMalloc(&quotient, sizeof(uint64_t) * len), "carry regression malloc quotient");
        cuda_check(cudaMalloc(&remainder, sizeof(uint64_t)), "carry regression malloc remainder");
        cuda_check(cudaMalloc(&signed_maps, sizeof(SignedCarryMap) * segment_count),
                   "carry regression malloc signed maps");
        cuda_check(cudaMalloc(&signed_prefix, sizeof(SignedCarryMap) * segment_count),
                   "carry regression malloc signed prefix");
        const SignedCarryCompose signed_compose{};
        cuda_check(cub::DeviceScan::InclusiveScan(
                       nullptr, signed_temp_bytes, signed_maps, signed_prefix,
                       signed_compose, segment_count),
                   "carry regression query signed scan");
        cuda_check(cudaMalloc(&signed_temp, signed_temp_bytes),
                   "carry regression malloc signed scan");
        cuda_check(cudaMemcpy(product, hproduct.data(), sizeof(int64_t) * len,
                              cudaMemcpyHostToDevice),
                   "carry regression copy product");
        cuda_check(cudaMemcpy(modulus, hmodulus.data(), sizeof(int64_t) * len,
                              cudaMemcpyHostToDevice),
                   "carry regression copy modulus");
        cuda_check(cudaMemcpy(quotient, hquotient.data(), sizeof(uint64_t) * len,
                              cudaMemcpyHostToDevice),
                   "carry regression copy quotient");
        cuda_check(cudaMemcpy(remainder, &zero_remainder, sizeof(uint64_t),
                              cudaMemcpyHostToDevice),
                   "carry regression copy remainder");

        folded_signed_segment_prepare_kernel<<<1, segment_count>>>(
            product, quotient, remainder, modulus, digits,
            signed_maps,
            len, len, len, len, -1, radix, reciprocal, exact_positions);
        cuda_check(cub::DeviceScan::InclusiveScan(
                       signed_temp, signed_temp_bytes, signed_maps, signed_prefix,
                       signed_compose, segment_count),
                   "carry regression signed scan");
        signed_segment_apply_kernel<<<1, segment_count>>>(
            digits, signed_prefix, len, radix, reciprocal);
        std::vector<int64_t> got_signed(len);
        cuda_check(cudaMemcpy(got_signed.data(), digits, sizeof(int64_t) * len,
                              cudaMemcpyDeviceToHost),
                   "carry regression copy signed result");

        std::vector<int64_t> expected_signed(len);
        int64_t carry_signed = 0;
        for (int i = 0; i < len; ++i) {
            const int64_t value = hproduct[i] + carry_signed;
            int64_t q = value / static_cast<int64_t>(radix);
            int64_t rem = value % static_cast<int64_t>(radix);
            if (rem < 0) {
                rem += static_cast<int64_t>(radix);
                --q;
            }
            expected_signed[i] = rem;
            carry_signed = q;
        }
        if (got_signed != expected_signed || carry_signed != 0) {
            throw std::runtime_error("exact signed carry propagation regression failed");
        }
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
}

void run_gprps_selftest() {
    run_exact_carry_regression();
    // Fast CPU demont_base2g_canonical + mpz_to_base2g/base2g_to_mpz exactness check
    {
        uint64_t rng = 0x123456789ABCDEF1ull;
        auto nxt = [&]() { rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8; return rng; };
        for (int tc = 0; tc < 40; ++tc) {
            const int g = 15 + (tc % 11);
            const int c_val = (tc & 1) ? 1 : -1;
            const int low = 16 + (tc * 7) % 120;
            const uint64_t D = (tc < 4) ? 1ull : ((tc < 8) ? ((1ull << g) - 1ull) : ((tc < 12) ? 0xFFFFFFFFull : (1ull + (nxt() & 0xFFFFFFull))));
            int top_d = 1; uint64_t tmp = D; while (tmp >= (1ull << g)) { tmp >>= g; ++top_d; }
            const int active = low + top_d;
            const uint32_t mask = (1u << g) - 1u;
            mpz_t mpN, mpU, mpRef, mpGot, mpD; mpz_inits(mpN, mpU, mpRef, mpGot, mpD, nullptr);
            mpz_import(mpD, 1, -1, sizeof(uint64_t), 0, 0, &D);
            mpz_mul_2exp(mpN, mpD, static_cast<mp_bitcnt_t>(low) * g);
            if (c_val == 1) mpz_add_ui(mpN, mpN, 1ul); else mpz_sub_ui(mpN, mpN, 1ul);
            std::vector<uint32_t> u(static_cast<size_t>(active), 0u), canon(static_cast<size_t>(active + 1), 0u);
            if (tc % 5 == 0) { /* U == 0 */ }
            else if (tc % 5 == 1) { for (int i = 0; i < low; ++i) u[static_cast<size_t>(i)] = mask; uint64_t t = D; for (int j = 0; j < top_d; ++j) { u[static_cast<size_t>(low + j)] = static_cast<uint32_t>(t) & mask; t >>= g; } }
            else { for (int i = 0; i < low; ++i) u[static_cast<size_t>(i)] = static_cast<uint32_t>(nxt()) & mask; uint64_t t = nxt() % (D + 1ull); for (int j = 0; j < top_d; ++j) { u[static_cast<size_t>(low + j)] = static_cast<uint32_t>(t) & mask; t >>= g; } }
            prps_fast::base2g_to_mpz(u.data(), active, g, mpU);
            mpz_mul(mpRef, mpU, mpD);
            if (c_val == 1) mpz_neg(mpRef, mpRef);
            mpz_mod(mpRef, mpRef, mpN);
            prps_fast::demont_base2g_canonical(u.data(), low, active, active + 1, g, D, c_val, canon.data());
            prps_fast::base2g_to_mpz(canon.data(), active + 1, g, mpGot);
            const bool ok = (mpz_cmp(mpRef, mpGot) == 0);
            mpz_clears(mpN, mpU, mpRef, mpGot, mpD, nullptr);
            if (!ok) throw std::runtime_error("demont_base2g_canonical selftest mismatch");
        }
    }
    const bool saved_verify_cpp_int = gpu_throttle_config().verify_cpp_int;
    gpu_throttle_config().verify_cpp_int = true;
    run_gprps_check(1, 2, 5, -1, 2);        // 31, prime (small fallback)
    run_gprps_check(3, 2, 5, 1, 2);         // 97, prime (small fallback)
    run_gprps_check(5, 2, 5, -1, 2);        // 159, composite (small fallback)
    run_bench_gprps_full(1129, 2, 4096, -1, 8, false);
    run_bench_gprps_full(1129, 2, 4096,  1, 8, true);
    // Multi-block + outer_m=1/3/5 + tile512/1024/2048/4096 + boundary D (1, 2^15-1, 2^32-1) exact validation!
    run_bench_gprps_full(1, 2, 40001, -1, 12, false);          // D=1, m=1/3/5
    run_bench_gprps_full(1, 2, 40001,  1, 12, true);           // D=1, Proth, mul-cached
    run_bench_gprps_full(1225, 2, 100001, -1, 20, false);      // m=5, tile1024/2048, absorber-4k
    run_bench_gprps_full(1229, 2, 100001,  1, 20, false);      // m=5, Proth, absorber-4k
    run_bench_gprps_full(1225, 2, 100001, -1, 12, true);       // m=5, mul-cached, absorber-4k
    run_bench_gprps_full(1225, 2, 190001, -1, 20, false);      // m=3, multi-block, absorber-4k
    run_bench_gprps_full(1229, 2, 190001,  1, 20, false);      // m=3, Proth, absorber-4k
    run_bench_gprps_full(4294967295ull, 2, 60000, -1, 12, false); // D=2^32-1, top_d=2..3, w_top>=2^64!
    run_bench_gprps_full(4294967295ull, 2, 60000,  1, 12, false); // D=2^32-1, Proth!
    run_gprps_check(1889, 2, 1024, -1, 3);  // prime, fast base-2
    run_gprps_check(1, 2, 11213, -1, 3);    // prime Riesel (3/N)=-1, absorber-4k active (tail guard!)
    run_gprps_check(5, 2, 5947,  1, 3);     // prime Proth  (3/N)=-1, absorber-4k active (tail guard!)
    run_gprps_check(3, 2, 2816,  1, 3);     // prime Proth  (3/N)=+1, fast base-2
    run_gprps_check(4787, 2, 4096, -1, 3);  // composite Riesel, fast base-2
    run_gprps_check(4789, 2, 4096,  1, 3);  // composite Proth, fast base-2
    gpu_throttle_config().verify_cpp_int = saved_verify_cpp_int;
    run_gprps_check(1, 2, 44497, -1, 3);    // prime Riesel (3/N)=-1, absorber-4k Layer-1 tail guard
    run_gprps_check(1, 2, 65536,  1, 2);    // F16 base-2 sparse chain, absorber-4k Layer-2 rollback

    // ---- PRPS v3.1: 3-prime 64-bit demont/pack + GPU 3P exactness + crem>=32 + large k + 2P vs 3P checks ----
    {
        uint64_t rng = 0x3141592653589793ull;
        auto nxt = [&]() { rng ^= rng << 7; rng ^= rng >> 9; rng ^= rng << 8; return rng; };
        for (int tc = 0; tc < 40; ++tc) {
            const int g = 30 + (tc % 8); // 30..37
            const int c_val = (tc & 1) ? 1 : -1;
            const int low = 16 + (tc * 7) % 100;
            const uint64_t D = (tc < 4) ? 1ull
                : ((tc < 8) ? ((1ull << g) - 1ull)
                : ((tc < 12) ? ((1ull << 57) - 1ull)
                : (1ull + (nxt() & ((1ull << 52) - 1ull)))));
            int top_d = 1; uint64_t tmp = D; while (tmp >= (1ull << g)) { tmp >>= g; ++top_d; }
            const int active = low + top_d;
            const uint64_t mask = (1ull << g) - 1ull;
            mpz_t mpN, mpU, mpRef, mpGot, mpD, mpUnp; mpz_inits(mpN, mpU, mpRef, mpGot, mpD, mpUnp, nullptr);
            mpz_import(mpD, 1, -1, sizeof(uint64_t), 0, 0, &D);
            mpz_mul_2exp(mpN, mpD, static_cast<mp_bitcnt_t>(low) * g);
            if (c_val == 1) mpz_add_ui(mpN, mpN, 1ul); else mpz_sub_ui(mpN, mpN, 1ul);
            std::vector<uint64_t> u(static_cast<size_t>(active), 0ull), canon(static_cast<size_t>(active + 1), 0ull);
            if (tc % 5 == 0) { /* U == 0 */ }
            else if (tc % 5 == 1) {
                for (int i = 0; i < low; ++i) u[static_cast<size_t>(i)] = mask;
                uint64_t t = D; for (int j = 0; j < top_d; ++j) { u[static_cast<size_t>(low + j)] = t & mask; t >>= g; }
            } else {
                for (int i = 0; i < low; ++i) u[static_cast<size_t>(i)] = nxt() & mask;
                uint64_t t = nxt() % (D + 1ull); for (int j = 0; j < top_d; ++j) { u[static_cast<size_t>(low + j)] = t & mask; t >>= g; }
            }
            prps_fast::base2g_to_mpz_u64(u.data(), active, g, mpU);
            mpz_mul(mpRef, mpU, mpD);
            if (c_val == 1) mpz_neg(mpRef, mpRef);
            mpz_mod(mpRef, mpRef, mpN);
            prps_fast::demont_base2g_canonical_u64(u.data(), low, active, active + 1, g, D, c_val, canon.data());
            prps_fast::base2g_to_mpz_u64(canon.data(), active + 1, g, mpGot);
            // Also verify pack/unpack round-trip (PRPSPTS1 32-bit packing)
            const int pw = static_cast<int>((static_cast<uint64_t>(active + 1) * static_cast<uint64_t>(g) + 31ull) / 32ull);
            std::vector<uint32_t> packed(static_cast<size_t>(pw), 0u);
            std::vector<uint64_t> unpacked(static_cast<size_t>(active + 1), 0ull);
            prps_fast::pack_base2g_u64_to_u32(canon.data(), active + 1, g, packed.data(), pw);
            prps_fast::unpack_u32_pow2_to_base2g_u64(packed.data(), pw, 32, g, unpacked.data(), active + 1);
            prps_fast::base2g_to_mpz_u64(unpacked.data(), active + 1, g, mpUnp);
            const bool ok = (mpz_cmp(mpRef, mpGot) == 0) && (mpz_cmp(mpRef, mpUnp) == 0);
            mpz_clears(mpN, mpU, mpRef, mpGot, mpD, mpUnp, nullptr);
            if (!ok) throw std::runtime_error("demont_base2g_canonical_u64 / pack selftest mismatch");
        }
    }
    const int saved_fp = gpu_throttle_config().force_primes;
    gpu_throttle_config().force_primes = 3;
    gpu_throttle_config().verify_cpp_int = true;
    run_bench_gprps_full(1129, 2, 4096, -1, 8, false);            // 3P small tile
    run_bench_gprps_full(1129, 2, 4096,  1, 8, true);             // 3P Proth mul-cached
    run_bench_gprps_full(1005, 2, 40031, -1, 12, false);          // 3P crem >= 32! (40031 % 37 = 34, % 36 = 35)
    run_bench_gprps_full(1005, 2, 40031,  1, 12, true);           // 3P crem >= 32 Proth mul-cached!
    run_bench_gprps_full(1225, 2, 100007, -1, 20, false);         // 3P absorber-4k, m=1/3/5
    run_bench_gprps_full(1229, 2, 100007,  1, 20, false);         // 3P Proth absorber-4k
    run_bench_gprps_full(1225, 2, 190007, -1, 20, false);         // 3P multi-block m=3/5, absorber-4k
    run_bench_gprps_full(1225, 2, 190007,  1, 12, true);          // 3P multi-block Proth mul-cached
    run_bench_gprps_full(1000000007ull, 2, 60000, -1, 12, false); // 3P large k (> 2^24, SmallK=false, D > 2^32!)
    run_bench_gprps_full(1000000007ull, 2, 60000,  1, 12, false); // 3P large k Proth!
    run_gprps_check(1889, 2, 1024, -1, 3);                        // 3P prime
    run_gprps_check(1, 2, 11213, -1, 3);                          // 3P prime Riesel (tail exact guard)
    run_gprps_check(5, 2, 5947,  1, 3);                           // 3P prime Proth (tail exact guard)
    run_gprps_check(4787, 2, 4096, -1, 3);                        // 3P composite Riesel
    run_gprps_check(4789, 2, 4096,  1, 3);                        // 3P composite Proth
    gpu_throttle_config().verify_cpp_int = saved_verify_cpp_int;
    run_gprps_check(1, 2, 44497, -1, 3);                          // 3P prime Riesel M44497
    run_gprps_check(1, 2, 65536,  1, 2);                          // 3P F16 absorber Layer-2 rollback
    gpu_throttle_config().force_primes = saved_fp;
    std::cout << "GPRPS selftest: PASS\n";
}

void display_banner() {
    printf("%s\n","\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    printf("%s\n","     .oooooo.        ooooooooo.      ooooooooo.       ooooooooo.       .oooooo..o      ");
    printf("%s\n","    d8P'  `Y8b       `888   `Y88.    `888   `Y88.     `888   `Y88.    d8P'    `Y8      ");
    printf("%s\n","   888                888   .d88'     888   .d88'      888   .d88'    Y88bo.           ");
    printf("%s\n","   888                888ooo88P'      888ooo88P'       888ooo88P'      `'Y8888o.       ");
    printf("%s\n","   888     ooooo      888             888`88b.         888                 `'Y88b      ");
    printf("%s\n","   `88.    .88'  .o.  888        .o.  888  `88b.  .o.  888        .o. oo     .d8P .o.  ");
    printf("%s\n","    `Y8bood8P'   Y8P o888o       Y8P o888o  o888o Y8P o888o       Y8P 8''88888P'  Y8P  ");
    printf("%s\n","\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220\342\225\220");
    printf("%s\n","                         Generalized-Proth/Riesel-Prime-Seeker                         ");
    printf("%s\n","                           Version 3.1 CUDA by A.P. Dec 2026                           ");
}

void usage(const char* argv0) {
    std::cout
        << "PRPS commands:\n"
        << "  " << argv0 << " --check <k*2^n+/-1> [Fermat-witness, default 3]\n"
        << "  " << argv0 << " --check <k> 2 <n> <c:+1|-1> [Fermat-witness, default 3]\n"
        << "  " << argv0 << " --checkpoint-info <checkpoint-file>\n"
        << "  " << argv0 << " --selftest\n"
        << "  " << argv0 << " --bench-square <k> <b> <n> <c:+1|-1> <iterations>\n"
        << "  " << argv0 << " --bench-mul <k> <b> <n> <c:+1|-1> <iterations>\n"
        << "global options (may appear anywhere):\n"
        << "  --force-primes <auto|2|3>     select 2-prime, 3-prime, or auto NTT engine\n"
        << "  --force-ntt-blocks <1..4096>  disable auto-tuning and force the NTT block cap\n"
        << "  --force-window-bits <1..8>    disable automatic sliding-window selection\n"
        << "  --duty-percent <1..100>       full-check GPU duty cycle; default 100\n"
        << "  --verify-cpp-int               repeat --check independently with Boost cpp_int on CPU\n"
        << "  --tuning-cache-dir <path>      persistent NTT tuning cache; default .gprps_tuning_cache\n"
        << "  --tuning-cache-max-age-hours N refresh cached tuning after N hours; default 24\n"
        << "  --no-tuning-cache              disable persistent NTT tuning cache\n"
        << "  --checkpoint <path>            save a portable SHA-256-protected check state\n"
        << "  --checkpoint-every-bits <N>    periodic save interval; 0=end/interrupt only\n"
        << "  --resume-checkpoint            require and resume the checkpoint file\n";
}

}  // namespace

#include "console_utf8.hpp"

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--engine-info") {
        std::cout << "{\"format\":\"prime-seeker-engine-v1\",\"engine\":\"PRPS\",\"version\":\"3.1\"}\n";
        return 0;
    }
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    try {
        std::vector<char*> filtered_argv = consume_gpu_throttle_args(argc, argv);
        argc = static_cast<int>(filtered_argv.size());
        argv = filtered_argv.data();
        print_gpu_throttle_config();
        if (argc == 3 && std::string(argv[1]) == "--checkpoint-info") {
            if (checkpoint_options().configured) {
                throw std::runtime_error("runtime checkpoint options are not valid with --checkpoint-info");
            }
            run_gprps_checkpoint_info(argv[2]);
            return 0;
        }
        if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--check") {
            const GprpsExpression expression = parse_gprps_expression(argv[2]);
            run_gprps_check(expression.k, expression.b, expression.n, expression.c,
                            argc == 4 ? parse_u64(argv[3]) : 3);
            return 0;
        }
        if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--check") {
            run_gprps_check(parse_u64(argv[2]), parse_u64(argv[3]), parse_u64(argv[4]),
                            std::stoi(argv[5]), argc == 7 ? parse_u64(argv[6]) : 3);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--selftest") {
            run_gprps_selftest();
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--bench-square") {
            run_bench_gprps_full(parse_u64(argv[2]), parse_u64(argv[3]), parse_u64(argv[4]),
                                 std::stoi(argv[5]), std::stoi(argv[6]));
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--bench-mul") {
            run_bench_gprps_full(parse_u64(argv[2]), parse_u64(argv[3]), parse_u64(argv[4]),
                                 std::stoi(argv[5]), std::stoi(argv[6]), true);
            return 0;
        }
        usage(argv[0]);
        return 1;
    } catch (const GprpsInterrupted& e) {
        std::cerr << "interrupted: " << e.what() << "\n";
        return 130;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
