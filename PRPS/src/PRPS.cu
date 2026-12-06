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
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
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
};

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
        checkpoint.log_len == 0 || checkpoint.log_len > 21 ||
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


// ---------------------------------------------------------------- PRPS cert
struct PrpsMd5 {
    uint32_t h[4]; uint64_t len; uint8_t b[64]; size_t n;
    void init() {
        h[0]=0x67452301u; h[1]=0xefcdab89u; h[2]=0x98badcfeu; h[3]=0x10325476u;
        len=0; n=0;
    }
    static uint32_t rot(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
    void block(const uint8_t* p) {
        uint32_t m[16];
        for (int i = 0; i < 16; ++i)
            m[i] = (uint32_t)p[4*i] | ((uint32_t)p[4*i+1] << 8) |
                   ((uint32_t)p[4*i+2] << 16) | ((uint32_t)p[4*i+3] << 24);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        static const int R[64] = {
            7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
            5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
            4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
            6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21};
        for (int i = 0; i < 64; ++i) {
            uint32_t f; int g;
            if (i < 16) { f = (b & c) | (~b & d); g = i; }
            else if (i < 32) { f = (d & b) | (~d & c); g = (5*i + 1) & 15; }
            else if (i < 48) { f = b ^ c ^ d; g = (3*i + 5) & 15; }
            else { f = c ^ (b | ~d); g = (7*i) & 15; }
            const uint32_t k = static_cast<uint32_t>(
                static_cast<uint64_t>(std::fabs(std::sin(static_cast<double>(i + 1))) * 4294967296.0));
            const uint32_t tmp = d;
            d = c; c = b;
            b = b + rot(a + f + k + m[g], R[i]);
            a = tmp;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    }
    void update(const uint8_t* p, size_t l) {
        len += l;
        while (l != 0) {
            size_t take = 64 - n;
            if (take > l) take = l;
            std::memcpy(b + n, p, take);
            n += take; p += take; l -= take;
            if (n == 64) { block(b); n = 0; }
        }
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

// hash_giants(fingerprint, Y, D) -> low 64 bits of MD5 over LE limb images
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

// ==================== PRPS FAST BASE-2 ENGINE (HYBRID NTT + MONTGOMERY-FOLD) ====================
namespace prps_fast {

inline void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
    }
}

inline uint32_t pow_mod_host(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a % p;
    while (e) {
        if (e & 1) r = (r * x) % p;
        x = (x * x) % p;
        e >>= 1;
    }
    return static_cast<uint32_t>(r);
}

inline uint32_t shoup_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
}

inline uint32_t to_mont_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) % p);
}

// Two < 2^30 NTT primes divisible by 15 * 2^22 = 62,914,560.
// P0 < P1 and inv(P0) mod P1 == 15 (shoup = 68).
static constexpr uint32_t kP0 = 880803841u;   // 14 * 15 * 2^22 + 1, g = 26
static constexpr uint32_t kP1 = 943718401u;   // 15 * 15 * 2^22 + 1, g = 7
static constexpr uint32_t kG0 = 26u;
static constexpr uint32_t kG1 = 7u;
static constexpr uint64_t kP0P1 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1);

template<int Plane> struct PrimeTraits;

template<> struct PrimeTraits<0> {
    static constexpr uint32_t P = 880803841u;
    static constexpr uint32_t NPRIME = 880803839u;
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
    static constexpr uint32_t C5_M1 = 220200960u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 763127070u,   C5_M2_S = 3721152946u;
    static constexpr uint32_t C5_A = 690446628u,    C5_A_S = 3366749267u;
    static constexpr uint32_t C5_B = 417189810u,    C5_B_S = 2034296975u;
};

template<> struct PrimeTraits<1> {
    static constexpr uint32_t P = 943718401u;
    static constexpr uint32_t NPRIME = 943718399u;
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
    static constexpr uint32_t C5_M1 = 235929600u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 518128660u,   C5_M2_S = 2358061099u;
    static constexpr uint32_t C5_A = 20655776u,     C5_A_S = 94006731u;
    static constexpr uint32_t C5_B = 243047197u,    C5_B_S = 1106134797u;
};

template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul(uint32_t a, uint32_t w, uint32_t ws) {
    const uint32_t q = __umulhi(a, ws);
    return a * w - q * P;
}

template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul2(uint32_t a, uint2 tw) {
    return shoup_mul<P>(a, tw.x, tw.y);
}

template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b;
    const uint32_t hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME;
    const uint32_t mp_hi = __umulhi(m, P);
    uint32_t u = hi + mp_hi + static_cast<uint32_t>(lo != 0u);
    if (u >= P) u -= P;
    return u;
}

template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul_lazy(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b;
    const uint32_t hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME;
    const uint32_t mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
}

template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    if (s >= 2u * P) s -= 2u * P;
    return s;
}

template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
    uint32_t d = a + 2u * P - b;
    if (d >= 2u * P) d -= 2u * P;
    return d;
}

template<uint32_t P>
__device__ __forceinline__ uint32_t sub4p(uint32_t a, uint32_t b) {
    return a + 2u * P - b;
}

template<typename Tr>
__device__ __forceinline__ void dft8_dif_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_mul<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_mul<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_mul<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);

    uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_mul<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_mul<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);

    x[0] = add2p<P>(u0, u1); x[1] = sub2p<P>(u0, u1);
    x[2] = add2p<P>(u2, u3); x[3] = sub2p<P>(u2, u3);
    x[4] = add2p<P>(u4, u5); x[5] = sub2p<P>(u4, u5);
    x[6] = add2p<P>(u6, u7); x[7] = sub2p<P>(u6, u7);
}

template<typename Tr>
__device__ __forceinline__ void dft8_dit_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_mul<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);

    uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_mul<P>(sub4p<P>(u4, u6), Tr::W4I,   Tr::W4I_S);
    uint32_t t5 = shoup_mul<P>(add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    uint32_t t7 = shoup_mul<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);

    x[0] = add2p<P>(t0, t4); x[4] = sub2p<P>(t0, t4);
    x[1] = add2p<P>(t1, t5); x[5] = sub2p<P>(t1, t5);
    x[2] = add2p<P>(t2, t6); x[6] = sub2p<P>(t2, t6);
    x[3] = add2p<P>(t3, t7); x[7] = sub2p<P>(t3, t7);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dif_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_mul<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_mul<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_mul<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_mul<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_mul<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_mul<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_mul<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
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
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dit_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_const<Tr>(x);
    dft8_dit_const<Tr>(x + 8);
    uint32_t b8  = x[8];
    uint32_t b9  = shoup_mul<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    uint32_t b10 = shoup_mul<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    uint32_t b11 = shoup_mul<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    uint32_t b12 = shoup_mul<P>(x[12], Tr::W4I,    Tr::W4I_S);
    uint32_t b13 = shoup_mul<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    uint32_t b14 = shoup_mul<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    uint32_t b15 = shoup_mul<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3];
    uint32_t a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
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
__device__ __forceinline__ void dft4_dif_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}

template<typename Tr>
__device__ __forceinline__ void dft4_dit_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_twiddles_1root(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1);
    const uint32_t w4 = mont_mul<P, NP>(w2, w2);
    x[8]  = mont_mul_lazy<P, NP>(x[8],  w1);
    x[4]  = mont_mul_lazy<P, NP>(x[4],  w2);
    x[12] = mont_mul_lazy<P, NP>(x[12], w3);
    x[2]  = mont_mul_lazy<P, NP>(x[2],  w4);

    uint32_t w5 = mont_mul<P, NP>(w4, w1);
    uint32_t w6 = mont_mul<P, NP>(w4, w2);
    uint32_t w7 = mont_mul<P, NP>(w4, w3);
    const uint32_t w8 = mont_mul<P, NP>(w4, w4);
    x[10] = mont_mul_lazy<P, NP>(x[10], w5);
    x[6]  = mont_mul_lazy<P, NP>(x[6],  w6);
    x[14] = mont_mul_lazy<P, NP>(x[14], w7);
    x[1]  = mont_mul_lazy<P, NP>(x[1],  w8);

    w5 = mont_mul<P, NP>(w8, w1);
    w6 = mont_mul<P, NP>(w8, w2);
    w7 = mont_mul<P, NP>(w8, w3);
    const uint32_t w12 = mont_mul<P, NP>(w8, w4);
    x[9]  = mont_mul_lazy<P, NP>(x[9],  w5);
    x[5]  = mont_mul_lazy<P, NP>(x[5],  w6);
    x[13] = mont_mul_lazy<P, NP>(x[13], w7);
    x[3]  = mont_mul_lazy<P, NP>(x[3],  w12);

    w5 = mont_mul<P, NP>(w12, w1);
    w6 = mont_mul<P, NP>(w12, w2);
    w7 = mont_mul<P, NP>(w12, w3);
    x[11] = mont_mul_lazy<P, NP>(x[11], w5);
    x[7]  = mont_mul_lazy<P, NP>(x[7],  w6);
    x[15] = mont_mul_lazy<P, NP>(x[15], w7);
}

template<typename Tr>
__device__ __forceinline__ void apply_r8_twiddles_1root(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1);
    const uint32_t w4 = mont_mul<P, NP>(w2, w2);
    x[4] = mont_mul_lazy<P, NP>(x[4], w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w2);
    x[6] = mont_mul_lazy<P, NP>(x[6], w3);
    x[1] = mont_mul_lazy<P, NP>(x[1], w4);
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_mul<P, NP>(w4, w1));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_mul<P, NP>(w4, w2));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_mul<P, NP>(w4, w3));
}

template<typename Tr>
__device__ __forceinline__ void apply_r4_twiddles_1root(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w1);
    x[1] = mont_mul_lazy<P, NP>(x[1], w2);
    x[3] = mont_mul_lazy<P, NP>(x[3], w3);
}

// ==================== OUTER RADIX-3, RADIX-6, RADIX-5 (1-ROOT MONT TWIDDLES) ====================
template<typename Tr>
__device__ __forceinline__ void dft3_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t hs = shoup_mul<P>(s, Tr::INV2, Tr::INV2_S);
    const uint32_t m1 = sub2p<P>(x0, hs);
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x1, x2), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2);
    y2 = sub2p<P>(m1, m2);
}

template<typename Tr>
__device__ __forceinline__ void dft3_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t hs = shoup_mul<P>(s, Tr::INV2, Tr::INV2_S);
    const uint32_t m1 = sub2p<P>(x0, hs);
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x2, x1), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2);
    y2 = sub2p<P>(m1, m2);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix3_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w1_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2;
    if constexpr (FromU32) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = 0u;
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2];
    }
    uint32_t y0, y1, y2;
    dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
    const uint32_t w1 = __ldg(&w1_tab[j]);
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    r[j]          = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(y1, w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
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
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w1_tab, int n2) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w1_tab[j]);
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t u0 = r[j];
    const uint32_t u1 = mont_mul_lazy<P, NP>(r[j + n2],     w1);
    const uint32_t u2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    uint32_t y0, y1, y2;
    dft3_inv_apply<Tr>(u0, u1, u2, y0, y1, y2);
    r[j] = y0; r[j + n2] = y1; r[j + 2 * n2] = y2;
}

__global__ void ntt_radix3_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix3_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix3_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix6_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int U, int active) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    uint32_t x0, x1, x2, x3, x4, x5;
    if constexpr (FromU32) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + U < active) ? u32_in[j + U] : 0u;
        x2 = (j + 2 * U < active) ? u32_in[j + 2 * U] : 0u;
        x3 = 0u; x4 = 0u; x5 = 0u;
    } else {
        x0 = r[j];         x1 = r[j + U];
        x2 = r[j + 2 * U]; x3 = r[j + 3 * U];
        x4 = r[j + 4 * U]; x5 = r[j + 5 * U];
    }
    uint32_t a0, a1, a2, b0, b1, b2;
    dft3_fwd_apply<Tr>(x0, x2, x4, a0, a1, a2);
    dft3_fwd_apply<Tr>(x1, x3, x5, b0, b1, b2);
    const uint32_t wa1 = __ldg(&w_tab[j]);
    const uint32_t wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2stage = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]);
    const uint32_t wb2 = mont_mul<P, NP>(wb1, wb1);
    a1 = mont_mul_lazy<P, NP>(a1, wa1);
    a2 = mont_mul_lazy<P, NP>(a2, wa2);
    b1 = mont_mul_lazy<P, NP>(b1, wb1);
    b2 = mont_mul_lazy<P, NP>(b2, wb2);
    r[j]         = add2p<P>(a0, b0);
    r[j + U]     = mont_mul_lazy<P, NP>(sub2p<P>(a0, b0), w2stage);
    r[j + 2 * U] = add2p<P>(a1, b1);
    r[j + 3 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a1, b1), w2stage);
    r[j + 4 * U] = add2p<P>(a2, b2);
    r[j + 5 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a2, b2), w2stage);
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
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int U) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    const uint32_t wa1 = __ldg(&w_tab[j]);
    const uint32_t wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2stage = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]);
    const uint32_t wb2 = mont_mul<P, NP>(wb1, wb1);

    const uint32_t u0 = r[j],         v0 = mont_mul_lazy<P, NP>(r[j + U],     w2stage);
    const uint32_t u1 = r[j + 2 * U], v1 = mont_mul_lazy<P, NP>(r[j + 3 * U], w2stage);
    const uint32_t u2 = r[j + 4 * U], v2 = mont_mul_lazy<P, NP>(r[j + 5 * U], w2stage);
    uint32_t a0 = add2p<P>(u0, v0), b0 = sub2p<P>(u0, v0);
    uint32_t a1 = mont_mul_lazy<P, NP>(add2p<P>(u1, v1), wa1);
    uint32_t b1 = mont_mul_lazy<P, NP>(sub2p<P>(u1, v1), wb1);
    uint32_t a2 = mont_mul_lazy<P, NP>(add2p<P>(u2, v2), wa2);
    uint32_t b2 = mont_mul_lazy<P, NP>(sub2p<P>(u2, v2), wb2);
    uint32_t x0, x1, x2, x3, x4, x5;
    dft3_inv_apply<Tr>(a0, a1, a2, x0, x2, x4);
    dft3_inv_apply<Tr>(b0, b1, b2, x1, x3, x5);
    r[j]         = x0; r[j + U]     = x1;
    r[j + 2 * U] = x2; r[j + 3 * U] = x3;
    r[j + 4 * U] = x4; r[j + 5 * U] = x5;
}

__global__ void ntt_radix6_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U) {
    if (blockIdx.y == 0) radix6_dit_plane<PrimeTraits<0>>(r0, w0, U);
    else                 radix6_dit_plane<PrimeTraits<1>>(r1, w1, U);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix5_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2, x3, x4;
    if constexpr (FromU32) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = (j + 2 * n2 < active) ? u32_in[j + 2 * n2] : 0u;
        x3 = 0u; x4 = 0u;
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2];
        x3 = r[j + 3 * n2]; x4 = r[j + 4 * n2];
    }
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S),
                                 shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S),
                                 shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    const uint32_t w1 = __ldg(&w_tab[j]);
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1);
    const uint32_t w4 = mont_mul<P, NP>(w2, w2);
    r[j]          = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(add2p<P>(p1, s1), w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(add2p<P>(p2, s2), w2);
    r[j + 3 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p2, s2), w3);
    r[j + 4 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p1, s1), w4);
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
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]);
    const uint32_t w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1);
    const uint32_t w4 = mont_mul<P, NP>(w2, w2);
    const uint32_t x0 = r[j];
    const uint32_t x1 = mont_mul_lazy<P, NP>(r[j + n2],     w1);
    const uint32_t x2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    const uint32_t x3 = mont_mul_lazy<P, NP>(r[j + 3 * n2], w3);
    const uint32_t x4 = mont_mul_lazy<P, NP>(r[j + 4 * n2], w4);
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S),
                                 shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S),
                                 shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    r[j]          = y0;
    r[j + n2]     = add2p<P>(p1, s1);
    r[j + 2 * n2] = add2p<P>(p2, s2);
    r[j + 3 * n2] = sub2p<P>(p2, s2);
    r[j + 4 * n2] = sub2p<P>(p1, s1);
}

__global__ void ntt_radix5_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix5_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix5_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

// ==================== GLOBAL POWER-OF-2 RADIX-16/8/4/2 (1-ROOT MONT TWIDDLES) ====================
template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix16_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int p = pos + t * unit;
            x[t] = (p < active) ? u32_in[p] : 0u;
        }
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
__global__ __launch_bounds__(256, 4) void ntt_radix16_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix16_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix16_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix16_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 4) void ntt_radix16_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix16_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix16_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix8_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int p = pos + t * unit;
            x[t] = (p < active) ? u32_in[p] : 0u;
        }
        x[4] = 0u; x[5] = 0u; x[6] = 0u; x[7] = 0u;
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
__global__ __launch_bounds__(256, 6) void ntt_radix8_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix8_dif_plane<PrimeTraits<0>, FromU32>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix8_dif_plane<PrimeTraits<1>, FromU32>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix8_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft8_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 6) void ntt_radix8_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix8_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix8_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix4_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4];
    if constexpr (FromU32) {
        x[0] = (pos < active) ? u32_in[pos] : 0u;
        x[1] = (pos + unit < active) ? u32_in[pos + unit] : 0u;
        x[2] = 0u; x[3] = 0u;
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
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4];
    x[0] = a[pos]; x[1] = a[pos + unit]; x[2] = a[pos + 2 * unit]; x[3] = a[pos + 3 * unit];
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft4_dit_const<Tr>(x);
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}

__global__ void ntt_radix4_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix4_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix4_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, bool FromU32>
__device__ __forceinline__ void radix2_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t w = __ldg(&w_tab[j]);
    if constexpr (FromU32) {
        const uint32_t u = (pos < active) ? u32_in[pos] : 0u;
        a[pos] = u;
        a[pos + unit] = mont_mul_lazy<P, NP>(u, w);
    } else {
        const uint32_t u = a[pos], v = a[pos + unit];
        a[pos] = add2p<P>(u, v);
        a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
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
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log;
    const int block = idx >> unit_log;
    const int j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t u = a[pos];
    const uint32_t v = mont_mul_lazy<P, NP>(a[pos + unit], __ldg(&w_tab[j]));
    a[pos] = add2p<P>(u, v);
    a[pos + unit] = sub2p<P>(u, v);
}

__global__ void ntt_radix2_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix2_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix2_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

// ==================== FUSED SHARED-MEMORY TILE KERNELS (SHOUP TWIDDLES FOR PEAK ALU!) ====================

// ==================== 3-PASS FUSED MIXED-RADIX TOP-GROUP NTT (C = 32, ZERO-PAD, 1-ROOT MONT) ====================
template<typename Tr>
__device__ __forceinline__ void dft2_const(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
}

template<typename Tr>
__device__ __forceinline__ void dft5_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

template<typename Tr>
__device__ __forceinline__ void dft5_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

__device__ __forceinline__ int bitrev4_fast(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}

// Multiply x[0..15] at slots rho = 16*tt + i by w1^ntt_freq(rho, 2^G) using 1 uint32 load w1 = col_w1[col]!
template<typename Tr, int G>
__device__ __forceinline__ void apply_top_col_tw_1root(uint32_t x[16], uint32_t w1, int tt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    constexpr int N_SUB = 16 / RL;
    if constexpr (G == 4) {
        apply_r16_twiddles_1root<Tr>(x, w1);
        return;
    }
    const uint32_t w2  = mont_mul<P, NP>(w1, w1);
    const uint32_t w4  = mont_mul<P, NP>(w2, w2);
    const uint32_t w8  = mont_mul<P, NP>(w4, w4);
    const uint32_t w16 = mont_mul<P, NP>(w8, w8);
    // R_mont = 2^32 mod P = (-P) % P? No: 2^32 mod P = (uint32_t)((1ull<<32)%P)
    constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    const int f0 = bitrev4_fast(tt * N_SUB);
    uint32_t b0 = R_MONT;
    if (f0 & 1) b0 = mont_mul<P, NP>(b0, w1);
    if (f0 & 2) b0 = mont_mul<P, NP>(b0, w2);
    if (f0 & 4) b0 = mont_mul<P, NP>(b0, w4);
    if (f0 & 8) b0 = mont_mul<P, NP>(b0, w8);

    if constexpr (G == 8) {
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t s1 = mont_mul<P, NP>(b0, u1), s2 = mont_mul<P, NP>(b0, u2), s3 = mont_mul<P, NP>(b0, u3);
        x[0]  = mont_mul_lazy<P, NP>(x[0],  b0); x[8]  = mont_mul_lazy<P, NP>(x[8],  s1);
        x[4]  = mont_mul_lazy<P, NP>(x[4],  s2); x[12] = mont_mul_lazy<P, NP>(x[12], s3);
        x[2]  = mont_mul_lazy<P, NP>(x[2],  mont_mul<P, NP>(b0, u4));
        x[10] = mont_mul_lazy<P, NP>(x[10], mont_mul<P, NP>(s1, u4));
        x[6]  = mont_mul_lazy<P, NP>(x[6],  mont_mul<P, NP>(s2, u4));
        x[14] = mont_mul_lazy<P, NP>(x[14], mont_mul<P, NP>(s3, u4));
        const uint32_t u8 = mont_mul<P, NP>(u4, u4);
        x[1]  = mont_mul_lazy<P, NP>(x[1],  mont_mul<P, NP>(b0, u8));
        x[9]  = mont_mul_lazy<P, NP>(x[9],  mont_mul<P, NP>(s1, u8));
        x[5]  = mont_mul_lazy<P, NP>(x[5],  mont_mul<P, NP>(s2, u8));
        x[13] = mont_mul_lazy<P, NP>(x[13], mont_mul<P, NP>(s3, u8));
        const uint32_t u12 = mont_mul<P, NP>(u8, u4);
        x[3]  = mont_mul_lazy<P, NP>(x[3],  mont_mul<P, NP>(b0, u12));
        x[11] = mont_mul_lazy<P, NP>(x[11], mont_mul<P, NP>(s1, u12));
        x[7]  = mont_mul_lazy<P, NP>(x[7],  mont_mul<P, NP>(s2, u12));
        x[15] = mont_mul_lazy<P, NP>(x[15], mont_mul<P, NP>(s3, u12));
    } else if constexpr (G == 7) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t bs[2] = {b0, b1};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t s = bs[k];
            const uint32_t s1 = mont_mul<P, NP>(s, u1), s2 = mont_mul<P, NP>(s, u2), s3 = mont_mul<P, NP>(s, u3);
            x[8*k+0] = mont_mul_lazy<P, NP>(x[8*k+0], s);  x[8*k+4] = mont_mul_lazy<P, NP>(x[8*k+4], s1);
            x[8*k+2] = mont_mul_lazy<P, NP>(x[8*k+2], s2); x[8*k+6] = mont_mul_lazy<P, NP>(x[8*k+6], s3);
            x[8*k+1] = mont_mul_lazy<P, NP>(x[8*k+1], mont_mul<P, NP>(s,  u4));
            x[8*k+5] = mont_mul_lazy<P, NP>(x[8*k+5], mont_mul<P, NP>(s1, u4));
            x[8*k+3] = mont_mul_lazy<P, NP>(x[8*k+3], mont_mul<P, NP>(s2, u4));
            x[8*k+7] = mont_mul_lazy<P, NP>(x[8*k+7], mont_mul<P, NP>(s3, u4));
        }
    } else if constexpr (G == 6) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bk = bs[k];
            x[4*k+0] = mont_mul_lazy<P, NP>(x[4*k+0], bk);
            x[4*k+2] = mont_mul_lazy<P, NP>(x[4*k+2], mont_mul<P, NP>(bk, u1));
            x[4*k+1] = mont_mul_lazy<P, NP>(x[4*k+1], mont_mul<P, NP>(bk, u2));
            x[4*k+3] = mont_mul_lazy<P, NP>(x[4*k+3], mont_mul<P, NP>(bk, u3));
        }
    } else if constexpr (G == 5) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t b4 = mont_mul<P, NP>(b0, w2);
        const uint32_t b5 = mont_mul<P, NP>(b1, w2);
        const uint32_t b6 = mont_mul<P, NP>(b2, w2);
        const uint32_t b7 = mont_mul<P, NP>(b3, w2);
        const uint32_t bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t bk = bs[k];
            x[2*k+0] = mont_mul_lazy<P, NP>(x[2*k+0], bk);
            x[2*k+1] = mont_mul_lazy<P, NP>(x[2*k+1], mont_mul<P, NP>(bk, w16));
        }
    }
}

template<typename Tr, int G, int R, int InputMode>
__device__ __forceinline__ void top_fused_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;

    if constexpr (R > 1) {
        const int c = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_row[row]));
            if constexpr (R == 3) {
                uint32_t x0, x1, x2;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = 0u; // active <= len/2 = 1.5*pm < 2*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                }
                uint32_t y0, y1, y2;
                dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t x0, x1, x2, x3, x4;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = (j + 2 * pm < active) ? u32_in[j + 2 * pm] : 0u;
                    x3 = 0u; x4 = 0u; // active <= len/2 = 2.5*pm < 3*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                    x3 = u32_in[j + 3 * pm]; x4 = u32_in[j + 4 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                    x3 = r[j + 3 * pm]; x4 = r[j + 4 * pm];
                }
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[i * 32 + c];
            dft16_dif_const<Tr>(x);
        } else if constexpr (InputMode == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = (i << tile_log) + col;
                x[i] = (idx < active) ? u32_in[idx] : 0u;
            }
            dft16_dif_const_halfzero<Tr>(x);
        } else if constexpr (InputMode == 2) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = u32_in[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = r[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
        return;
    }

    // G in {5, 6, 7, 8}: Stage 0 (radix-16 down column) -> smem -> Stage 1 (radix-RL in registers)
    if constexpr (R > 1) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = sm_sl[(tt + k * RL) * 32 + c];
        dft16_dif_const<Tr>(x);
    } else if constexpr (InputMode == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = ((tt + k * RL) << tile_log) + col;
            x[k] = (idx < active) ? u32_in[idx] : 0u;
        }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = u32_in[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = r[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    }
    if constexpr (R > 1) __syncthreads(); // ensure all reads of sm_sl finished before overwrite
    sm_sl[tt * 32 + c] = x[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        sm_sl[(tt + k * RL) * 32 + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
    }
    __syncthreads();

    const int rbase = tt << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = sm_sl[(rbase + i) * 32 + c];
    if constexpr (RL == 16) {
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
    apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1[col]), tt);
    #pragma unroll
    for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    int tile_log, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[(i << tile_log) + col] = x[i];
            return;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm_sl[i * 32 + c] = x[i];
        }
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1i[col]), tt);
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
        for (int i = 0; i < 16; ++i) sm_sl[(rbase + i) * 32 + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[tt * 32 + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            x[k] = shoup_mul2<P>(sm_sl[(tt + k * RL) * 32 + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        }
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) r[((tt + k * RL) << tile_log) + col] = x[k];
            return;
        } else {
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm_sl[(tt + k * RL) * 32 + c] = x[k];
        }
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col2;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_rowi[row]));
            if constexpr (R == 3) {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(x0, x1, x2, y0, y1, y2);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2;
            } else {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                const uint32_t x3 = mont_mul_lazy<P, NP>(smt[3 * SHW + row * 32 + cc], w3);
                const uint32_t x4 = mont_mul_lazy<P, NP>(smt[4 * SHW + row * 32 + cc], w4);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2; r[j + 3 * pm] = y3; r[j + 4 * pm] = y4;
            }
        }
    }
}

template<int G, int R, int InputMode>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1,
    int tile_log, int active) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dif_plane<PrimeTraits<0>, G, R, InputMode>(u32_in, r0, rc0, rr0, tq0, cw0, tile_log, active, smt);
    else                 top_fused_dif_plane<PrimeTraits<1>, G, R, InputMode>(u32_in, r1, rc1, rr1, tq1, cw1, tile_log, active, smt);
}

template<int G, int R>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    int tile_log) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dit_plane<PrimeTraits<0>, G, R>(r0, rci0, rri0, tqi0, cwi0, tile_log, smt);
    else                 top_fused_dit_plane<PrimeTraits<1>, G, R>(r1, rci1, rri1, tqi1, cwi1, tile_log, smt);
}

__device__ __forceinline__ int smem_pad(int i) { return i + (i >> 5); }

// Generic small-tile fused kernel for TileLog in {7, 8, 9, 10} (TILE = 128, 256, 512, 1024)
template<typename Tr, int TileLog, bool Square, bool DifOnly, bool FromU32>
__device__ __forceinline__ void small_tile_plane(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd, // standard pyramid offsets (half-1)+j
    const uint2* __restrict__ tw_inv,
    uint2 scale_inv, int active,
    uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NPRIME = Tr::NPRIME;
    constexpr int TILE = 1 << TileLog;
    constexpr int HALF = TILE >> 1;
    const int tid = threadIdx.x;
    const int base = blockIdx.x << TileLog;
    if constexpr (FromU32) {
        const int i0 = base + tid;
        const int i1 = base + tid + HALF;
        s[smem_pad(tid)]        = (i0 < active) ? u32_in[i0] : 0u;
        s[smem_pad(tid + HALF)] = (i1 < active) ? u32_in[i1] : 0u;
    } else {
        s[smem_pad(tid)]        = r[base + tid];
        s[smem_pad(tid + HALF)] = r[base + tid + HALF];
    }
    __syncthreads();

    #pragma unroll
    for (int st = TileLog; st >= 1; --st) {
        const int half = 1 << (st - 1);
        const int grp = tid >> (st - 1);
        const int j = tid & (half - 1);
        const int pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)];
        const uint32_t v = s[smem_pad(pos + half)];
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
        const uint32_t v0 = s[smem_pad(tid)];
        const uint32_t v1 = s[smem_pad(tid + HALF)];
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(v0, shoup_mul2<P>(v0, scale_inv));
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(v1, shoup_mul2<P>(v1, scale_inv));
    } else {
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(s[smem_pad(tid)],        mul[base + tid]);
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(s[smem_pad(tid + HALF)], mul[base + tid + HALF]);
    }
    __syncthreads();

    #pragma unroll
    for (int st = 1; st <= TileLog; ++st) {
        const int half = 1 << (st - 1);
        const int grp = tid >> (st - 1);
        const int j = tid & (half - 1);
        const int pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)];
        const uint32_t v = shoup_mul2<P>(s[smem_pad(pos + half)], __ldg(&tw_inv[(half - 1) + j]));
        s[smem_pad(pos)]        = add2p<P>(u, v);
        s[smem_pad(pos + half)] = sub2p<P>(u, v);
        __syncthreads();
    }

    r[base + tid]        = s[smem_pad(tid)];
    r[base + tid + HALF] = s[smem_pad(tid + HALF)];
}

template<int TileLog, bool Square, bool DifOnly, bool FromU32>
__global__ void ntt_small_tile_kernel(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd0, const uint2* __restrict__ tw_fwd1,
    const uint2* __restrict__ tw_inv0, const uint2* __restrict__ tw_inv1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5)];
    if (blockIdx.y == 0) {
        small_tile_plane<PrimeTraits<0>, TileLog, Square, DifOnly, FromU32>(
            u32_in, r0, mul0, tw_fwd0, tw_inv0, scale_inv0, active, s);
    } else {
        small_tile_plane<PrimeTraits<1>, TileLog, Square, DifOnly, FromU32>(
            u32_in, r1, mul1, tw_fwd1, tw_inv1, scale_inv1, active, s);
    }
}

// Fused TILE=2048 (11 = 4+4+3) with Shoup twiddles and __launch_bounds__(128, 8) -> 64 regs!
template<typename Tr, bool Square, bool DifOnly, bool FromU32>
__device__ __forceinline__ void tile2048_plane(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_11,
    const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7,
    const uint2* __restrict__ tw_inv_11,
    uint2 scale_inv, int active,
    uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x;
    const int base = blockIdx.x << 11;
    uint32_t x[16];

    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int idx = base + tid + (t << 7);
            x[t] = (idx < active) ? u32_in[idx] : 0u;
        }
        dft16_dif_const_halfzero<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 7)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_11[(t - 1) * 128 + tid]));
    }
    __syncthreads();

    const int g7 = tid >> 3;
    const int j7 = tid & 7;
    const int pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos7 + (t << 3))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        s[smem_pad(pos7 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 8 + j7]));
    }
    __syncthreads();

    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);

    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + cpos + t] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }

    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + cpos + t]);
    }

    dft8_dit_const<Tr>(x);
    dft8_dit_const<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 3))], __ldg(&tw_inv_7[(t - 1) * 8 + j7]));
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_11[(t - 1) * 128 + tid]));
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
}

template<bool Square, bool DifOnly, bool FromU32>
__global__ __launch_bounds__(128, 8) void ntt_tile2048_kernel(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0) {
        tile2048_plane<PrimeTraits<0>, Square, DifOnly, FromU32>(
            u32_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    } else {
        tile2048_plane<PrimeTraits<1>, Square, DifOnly, FromU32>(
            u32_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
    }
}

// Fused TILE=4096 (12 = 4+4+4) with Shoup twiddles and __launch_bounds__(256, 4) -> 64 regs!
template<typename Tr, bool Square, bool DifOnly, bool FromU32>
__device__ __forceinline__ void tile4096_plane(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_12,
    const uint2* __restrict__ tw_fwd_8,
    const uint2* __restrict__ tw_inv_8,
    const uint2* __restrict__ tw_inv_12,
    uint2 scale_inv, int active,
    uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P;
    constexpr uint32_t NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x;
    const int base = blockIdx.x << 12;
    uint32_t x[16];

    if constexpr (FromU32) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int idx = base + tid + (t << 8);
            x[t] = (idx < active) ? u32_in[idx] : 0u;
        }
        dft16_dif_const_halfzero<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 8)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        s[smem_pad(tid + (t << 8))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_12[(t - 1) * 256 + tid]));
    }
    __syncthreads();

    const int g8 = tid >> 4;
    const int j8 = tid & 15;
    const int pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos8 + (t << 4))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        s[smem_pad(pos8 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_8[(t - 1) * 16 + j8]));
    }
    __syncthreads();

    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft16_dif_const<Tr>(x);

    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + cpos + t] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }

    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + cpos + t]);
    }

    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        x[t] = shoup_mul2<P>(s[smem_pad(pos8 + (t << 4))], __ldg(&tw_inv_8[(t - 1) * 16 + j8]));
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 8))], __ldg(&tw_inv_12[(t - 1) * 256 + tid]));
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
}

template<bool Square, bool DifOnly, bool FromU32>
__global__ __launch_bounds__(256, 4) void ntt_tile4096_kernel(
    const uint32_t* __restrict__ u32_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0) {
        tile4096_plane<PrimeTraits<0>, Square, DifOnly, FromU32>(
            u32_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    } else {
        tile4096_plane<PrimeTraits<1>, Square, DifOnly, FromU32>(
            u32_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
    }
}

// ==================== 2-KERNEL MONTGOMERY-FOLD CARRY + WRAP (SLIDING WINDOW + WARP SCAN) ====================
struct FastCarryMap { int64_t low, t1, t2; };

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.low + static_cast<int64_t>(x >= m.t1) + static_cast<int64_t>(x >= m.t2);
}

__host__ __device__ __forceinline__ FastCarryMap compose_fcm(
    const FastCarryMap& left, const FastCarryMap& right) {
    const int64_t y0 = eval_fcm(right, left.low);
    const int64_t y1 = eval_fcm(right, left.low + 1);
    const int64_t y2 = eval_fcm(right, left.low + 2);
    FastCarryMap out{y0, INT64_MAX, INT64_MAX};
    int count = 0;
    for (int64_t i = 0; i < y1 - y0 && count < 2; ++i) {
        if (count++ == 0) out.t1 = left.t1;
        else out.t2 = left.t1;
    }
    for (int64_t i = 0; i < y2 - y1 && count < 2; ++i) {
        if (count++ == 0) out.t1 = left.t2;
        else out.t2 = left.t2;
    }
    return out;
}

__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int delta) {
    FastCarryMap r;
    r.low = __shfl_up_sync(0xFFFFFFFFu, v.low, delta);
    r.t1  = __shfl_up_sync(0xFFFFFFFFu, v.t1,  delta);
    r.t2  = __shfl_up_sync(0xFFFFFFFFu, v.t2,  delta);
    return r;
}

__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
}

__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
    if (a >= kP0) a -= kP0;
    if (b >= kP1) b -= kP1;
    const uint32_t diff = (b >= a) ? (b - a) : (b + kP1 - a);
    const uint32_t q = __umulhi(diff, 68u);
    uint32_t t = diff * 15u - q * kP1;
    if (t >= kP1) t -= kP1;
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t);
}

struct U128 { uint64_t lo, hi; };

__device__ __forceinline__ U128 u128_add_u64(U128 a, uint64_t b) {
    uint64_t lo = a.lo + b;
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

__device__ __forceinline__ void u128_divmod_u64_barrett(
    U128 a, uint64_t d, uint64_t d_recip, uint64_t& q_out, uint64_t& r_out) {
    if (a.hi == 0) {
        if (d == 1) { q_out = a.lo; r_out = 0; return; }
        uint64_t q = __umul64hi(a.lo, d_recip);
        uint64_t r = a.lo - q * d;
        if (r >= d) { r -= d; ++q; }
        q_out = q;
        r_out = r;
        return;
    }
    uint64_t rem = a.hi;
    if (rem >= d) {
        uint64_t qh = __umul64hi(rem, d_recip);
        rem -= qh * d;
        if (rem >= d) rem -= d;
    }
    uint64_t q = 0;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t carry = rem >> 63;
        rem = (rem << 1) | ((a.lo >> bit) & 1ull);
        if (carry || rem >= d) {
            rem -= d;
            q |= (1ull << bit);
        }
    }
    q_out = q;
    r_out = rem;
}

static constexpr int kFoldBlockThreads = 128;
static constexpr int kFoldBlockLimbs = 1024;

__host__ __device__ __forceinline__ void fold_block_bounds(
    int b, int num_blocks, int low, int& b_start, int& b_end) {
    const int rem = low - (num_blocks - 1) * kFoldBlockLimbs;
    if (num_blocks >= 2 && rem < 32) {
        const int second_last_start = (num_blocks - 2) * kFoldBlockLimbs;
        const int mid = second_last_start + (low - second_last_start) / 2;
        if (b < num_blocks - 2) {
            b_start = b * kFoldBlockLimbs;
            b_end = b_start + kFoldBlockLimbs;
        } else if (b == num_blocks - 2) {
            b_start = second_last_start;
            b_end = mid;
        } else {
            b_start = mid;
            b_end = low;
        }
    } else {
        b_start = b * kFoldBlockLimbs;
        b_end = (b + 1 == num_blocks) ? low : (b_start + kFoldBlockLimbs);
    }
}

__global__ __launch_bounds__(128, 6) void crt_mont_fold_block_carry_kernel(
    const uint32_t* __restrict__ r0,
    const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ digits_u32,
    FastCarryMap* __restrict__ block_maps,
    U128* __restrict__ w_top_out,
    int low, int active, int coeff_count, int num_blocks,
    int g, uint64_t D, int c) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1;
    const int g3 = g2 + g;

    int b_start = 0, b_end = 0;
    fold_block_bounds(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;

    int active_threads = b_len >> 3;
    if (active_threads == 0) active_threads = 1;
    if ((b_len & 7) >= 4 && active_threads < kFoldBlockThreads) ++active_threads;
    const int t_start = tid << 3;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 8);
    const bool is_full8 = (tid < active_threads) && (t_end - t_start == 8);

    __shared__ uint64_t shc[kFoldBlockLimbs + 4];
    __shared__ uint32_t sh_tail[16];
    __shared__ FastCarryMap warp_agg[4];

    // Pass 1: Low half CRT + sliding-window 4-chunk relaxation (5x fewer smem loads!)
    const int total_load = b_len + 4;
    for (int k = tid; k < total_load; k += kFoldBlockThreads) {
        const int gi = b_start - 4 + k;
        shc[k] = (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint32_t v_lo[8];
    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4];
        uint64_t c3 = shc[base0 - 3];
        uint64_t c2 = shc[base0 - 2];
        uint64_t c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            v_lo[m] = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
        }
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        for (int m = 0; m < t_end - t_start; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            sh_tail[m] = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
        }
    }
    __syncthreads();

    // Pass 2: High half CRT + sliding-window relaxation + Montgomery fold + local carry
    for (int k = tid; k < total_load; k += kFoldBlockThreads) {
        const int gi = low + b_start - 4 + k;
        shc[k] = (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint32_t d_local[8];
    FastCarryMap mp{0, INT64_MAX, INT64_MAX};
    const int64_t sD = (c == -1) ? static_cast<int64_t>(D) : -static_cast<int64_t>(D);
    const int exact_pos = (g >= 20) ? 2 : 3;

    if (is_full8) {
        const int base0 = 4 + t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        int64_t seg_carry = 0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            const uint32_t v_hi = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(v_lo[m]);
            if (c == 1 && m == 0 && b_start == 0 && tid == 0) w += 3;
            const int64_t val = w + seg_carry;
            d_local[m] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
            seg_carry = val >> g;
        }
        bool high_max = (d_local[3] == mask) & (d_local[4] == mask) & (d_local[5] == mask) & (d_local[6] == mask) & (d_local[7] == mask);
        bool high_zero = (d_local[3] == 0u) & (d_local[4] == 0u) & (d_local[5] == 0u) & (d_local[6] == 0u) & (d_local[7] == 0u);
        uint64_t low_val = static_cast<uint64_t>(d_local[0]) | (static_cast<uint64_t>(d_local[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) {
            low_val |= (static_cast<uint64_t>(d_local[2]) << g2);
            r_pow <<= g;
        } else {
            high_max &= (d_local[2] == mask);
            high_zero &= (d_local[2] == 0u);
        }
        mp = FastCarryMap{seg_carry, INT64_MAX, INT64_MAX};
        int tc = 0;
        if (high_zero) { mp.low = seg_carry - 1; mp.t1 = -static_cast<int64_t>(low_val); tc = 1; }
        if (high_max)  { const int64_t pt = static_cast<int64_t>(r_pow - low_val); if (tc++ == 0) mp.t1 = pt; else mp.t2 = pt; }
    } else if (tid < active_threads) {
        const int base0 = 4 + t_start;
        const int seg_len = t_end - t_start;
        uint64_t c4 = shc[base0 - 4], c3 = shc[base0 - 3], c2 = shc[base0 - 2], c1 = shc[base0 - 1];
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        int64_t seg_carry = 0;
        for (int m = 0; m < seg_len; ++m) {
            const uint64_t c0 = shc[base0 + m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            const uint32_t v_hi = static_cast<uint32_t>((s0 & mask) + (s_prev >> g));
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            int64_t w = static_cast<int64_t>(v_hi) + sD * static_cast<int64_t>(sh_tail[m]);
            if (c == 1 && b_start + t_start + m == 0) w += 3;
            const int64_t val = w + seg_carry;
            sh_tail[m] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
            seg_carry = val >> g;
        }
        bool high_max = true, high_zero = true;
        for (int m = exact_pos; m < seg_len; ++m) {
            if (sh_tail[m] != mask) high_max = false;
            if (sh_tail[m] != 0u)   high_zero = false;
        }
        uint64_t low_val = 0, r_pow = 1;
        for (int m = 0; m < exact_pos; ++m) {
            low_val += static_cast<uint64_t>(sh_tail[m]) * r_pow;
            r_pow <<= g;
        }
        mp = FastCarryMap{seg_carry, INT64_MAX, INT64_MAX};
        int tc = 0;
        if (high_zero) { mp.low = seg_carry - 1; mp.t1 = -static_cast<int64_t>(low_val); tc = 1; }
        if (high_max)  { const int64_t pt = static_cast<int64_t>(r_pow - low_val); if (tc++ == 0) mp.t1 = pt; else mp.t2 = pt; }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane_in_warp = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane_in_warp) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0, INT64_MAX, INT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            FastCarryMap prev = shfl_up_fcm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_fcm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_threads)
        ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int64_t cin = 0;
    if (tid > 0 && tid < active_threads) {
        FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
        cin = eval_fcm(excl, 0);
    }

    if (is_full8) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (cin != 0) {
                const int64_t val = static_cast<int64_t>(d_local[m]) + cin;
                d_local[m] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                cin = val >> g;
            }
            digits_u32[b_start + t_start + m] = d_local[m];
        }
    } else if (tid < active_threads) {
        const int seg_len = t_end - t_start;
        for (int m = 0; m < seg_len; ++m) {
            uint32_t d = sh_tail[m];
            if (cin != 0) {
                const int64_t val = static_cast<int64_t>(d) + cin;
                d = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                cin = val >> g;
            }
            digits_u32[b_start + t_start + m] = d;
        }
    }
    if (tid == active_threads - 1) block_maps[b] = total_incl;

    if (b == num_blocks - 1 && tid == 0) {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        U128 w_top{0, 0};
        for (int j = tail_len - 1; j >= 0; --j) {
            const int idx = 2 * low + j;
            uint64_t c0 = (idx >= 0 && idx < coeff_count) ? crt2_shoup_fast(r0[idx], r1[idx]) : 0ull;
            uint64_t c1 = (idx - 1 >= 0 && idx - 1 < coeff_count) ? crt2_shoup_fast(r0[idx - 1], r1[idx - 1]) : 0ull;
            uint64_t c2 = (idx - 2 >= 0 && idx - 2 < coeff_count) ? crt2_shoup_fast(r0[idx - 2], r1[idx - 2]) : 0ull;
            uint64_t c3 = (idx - 3 >= 0 && idx - 3 < coeff_count) ? crt2_shoup_fast(r0[idx - 3], r1[idx - 3]) : 0ull;
            uint64_t c4 = (idx - 4 >= 0 && idx - 4 < coeff_count) ? crt2_shoup_fast(r0[idx - 4], r1[idx - 4]) : 0ull;
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            const uint64_t s1 = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
            const uint64_t vj = (s0 & mask) + (s1 >> g);
            w_top = u128_shl(w_top, g);
            w_top = u128_add_u64(w_top, vj);
        }
        if (c == 1) w_top = u128_add_u64(w_top, 3ull * D);
        *w_top_out = w_top;
    }
}

__global__ void resolve_and_patch_carries_kernel(
    uint32_t* __restrict__ digits_u32,
    FastCarryMap* __restrict__ block_maps,
    const U128* __restrict__ w_top_in,
    int low, int active, int num_blocks,
    int g, uint64_t D, uint64_t D_recip, int c) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap_delta;

    if (num_blocks <= 1024) {
        const int num_warps = (num_blocks + 31) >> 5;
        FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0, INT64_MAX, INT64_MAX};
        FastCarryMap wscan = warp_scan_fcm(v, lane);
        const int last_lane = min(31, num_blocks - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();

        if (warp == 0) {
            FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0, INT64_MAX, INT64_MAX};
            wa = warp_scan_fcm(wa, lane);
            if (lane < num_warps) warp_agg[lane] = wa;
            if (lane == num_warps - 1) {
                const int64_t carry_end = eval_fcm(wa, 0);
                const U128 c_out = u128_add_i64(*w_top_in, carry_end);
                uint64_t q_top = 0, r_top = 0;
                int64_t wrap_delta = 0;
                if (c == -1) {
                    u128_divmod_u64_barrett(c_out, D, D_recip, q_top, r_top);
                    wrap_delta = static_cast<int64_t>(q_top);
                } else {
                    const U128 c_minus_1 = u128_add_i64(c_out, -1);
                    u128_divmod_u64_barrett(c_minus_1, D, D_recip, q_top, r_top);
                    r_top += 1;
                    wrap_delta = -static_cast<int64_t>(q_top);
                }
                sh_wrap_delta = wrap_delta;
                const int64_t extra_wrap = eval_fcm(wa, wrap_delta) - carry_end;
                uint64_t r_final = static_cast<uint64_t>(static_cast<int64_t>(r_top) + extra_wrap);
                for (int j = 0; j < active - low; ++j) {
                    digits_u32[low + j] = static_cast<uint32_t>(r_final & mask);
                    r_final >>= g;
                }
            }
        }
        __syncthreads();

        FastCarryMap total_incl = (warp > 0 && tid < num_blocks)
            ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
        FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
        if (tid < num_blocks) {
            const int64_t wrap_delta = sh_wrap_delta;
            int64_t cin = wrap_delta;
            if (tid > 0) {
                FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
                cin = eval_fcm(excl, wrap_delta);
            }
            if (cin != 0) {
                int b_start = 0, b_end = 0;
                fold_block_bounds(tid, num_blocks, low, b_start, b_end);
                for (int i = b_start; i < b_end && cin != 0; ++i) {
                    const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
                    digits_u32[i] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                    cin = val >> g;
                }
            }
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < num_blocks; ++i) {
                block_maps[i] = compose_fcm(block_maps[i - 1], block_maps[i]);
            }
            const int64_t carry_end = eval_fcm(block_maps[num_blocks - 1], 0);
            const U128 c_out = u128_add_i64(*w_top_in, carry_end);
            uint64_t q_top = 0, r_top = 0;
            int64_t wrap_delta = 0;
            if (c == -1) {
                u128_divmod_u64_barrett(c_out, D, D_recip, q_top, r_top);
                wrap_delta = static_cast<int64_t>(q_top);
            } else {
                const U128 c_minus_1 = u128_add_i64(c_out, -1);
                u128_divmod_u64_barrett(c_minus_1, D, D_recip, q_top, r_top);
                r_top += 1;
                wrap_delta = -static_cast<int64_t>(q_top);
            }
            sh_wrap_delta = wrap_delta;
            const int64_t extra_wrap = eval_fcm(block_maps[num_blocks - 1], wrap_delta) - carry_end;
            uint64_t r_final = static_cast<uint64_t>(static_cast<int64_t>(r_top) + extra_wrap);
            for (int j = 0; j < active - low; ++j) {
                digits_u32[low + j] = static_cast<uint32_t>(r_final & mask);
                r_final >>= g;
            }
        }
        __syncthreads();
        const int64_t wrap_delta = sh_wrap_delta;
        for (int b = tid; b < num_blocks; b += blockDim.x) {
            int64_t cin = (b == 0) ? wrap_delta : eval_fcm(block_maps[b - 1], wrap_delta);
            if (cin == 0) continue;
            int b_start = 0, b_end = 0;
            fold_block_bounds(b, num_blocks, low, b_start, b_end);
            for (int i = b_start; i < b_end && cin != 0; ++i) {
                const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
                digits_u32[i] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                cin = val >> g;
            }
        }
    }
}

// ==================== HOST ENGINE ====================
struct StagePlan {
    int radix;
    int unit_log;
    int groups;
    uint32_t* w_fwd0 = nullptr;
    uint32_t* w_fwd1 = nullptr;
    uint32_t* w_inv0 = nullptr;
    uint32_t* w_inv1 = nullptr;
};

static int bitrev_small(int v, int bits) {
    int r = 0;
    for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; }
    return r;
}

static std::vector<uint32_t> make_1root_mont(int len, int count, uint32_t p, uint32_t prim_g, bool inverse) {
    uint32_t wlen = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inverse) wlen = pow_mod_host(wlen, p - 2ull, p);
    std::vector<uint32_t> tab(count);
    uint64_t cur = 1;
    for (int j = 0; j < count; ++j) {
        tab[j] = to_mont_host(static_cast<uint32_t>(cur), p);
        cur = (cur * wlen) % p;
    }
    return tab;
}

static std::vector<uint2> make_shoup_radix_twiddles(int radix, int unit, uint32_t p, uint32_t prim_g, bool inverse) {
    const int len = radix * unit;
    uint32_t wlen = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inverse) wlen = pow_mod_host(wlen, p - 2ull, p);
    const int rbits = (radix == 16) ? 4 : (radix == 8) ? 3 : (radix == 4) ? 2 : 1;
    std::vector<uint2> tab(static_cast<size_t>(radix - 1) * unit);
    std::vector<uint32_t> wj(unit);
    uint64_t cur = 1;
    for (int j = 0; j < unit; ++j) {
        wj[j] = static_cast<uint32_t>(cur);
        cur = (cur * wlen) % p;
    }
    for (int t = 1; t < radix; ++t) {
        const int exp = bitrev_small(t, rbits);
        for (int j = 0; j < unit; ++j) {
            const uint32_t w = pow_mod_host(wj[j], exp, p);
            tab[static_cast<size_t>(t - 1) * unit + j] = make_uint2(w, shoup_host(w, p));
        }
    }
    return tab;
}

static std::vector<uint2> make_small_pyramid_twiddles(int tile_log, uint32_t p, uint32_t prim_g, bool inverse) {
    const int total = (1 << tile_log) - 1;
    std::vector<uint2> tab(total);
    for (int st = 1; st <= tile_log; ++st) {
        const int len = 1 << st;
        const int half = len >> 1;
        uint32_t wlen = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
        if (inverse) wlen = pow_mod_host(wlen, p - 2ull, p);
        uint64_t cur = 1;
        const int off = half - 1;
        for (int j = 0; j < half; ++j) {
            const uint32_t w = static_cast<uint32_t>(cur);
            tab[off + j] = make_uint2(w, shoup_host(w, p));
            cur = (cur * wlen) % p;
        }
    }
    return tab;
}

struct PlanConfig {
    int g = 0;
    int low = 0;
    int top_d = 0;
    int active = 0;
    int outer_m = 1;
    int pow2_log = 0;
    int len = 0;
    int tile_log = 11;
    bool outer_radix6 = false;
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
            int m = ms[mi];
            if (force_m != 0 && m != force_m) continue;
            // Choose smallest pow2_log >= 7 (or >= req_tile_log if 2*cact >= (1 << req_tile_log))
            int min_s = 7;
            if (req_tile_log >= 11 && 2 * cact >= (1ull << 11)) {
                min_s = req_tile_log;
            }
            int s = min_s;
            while (static_cast<uint64_t>(m) * (1ull << s) < 2 * cact) ++s;
            if (s > 22) continue;
            int tl = (s >= req_tile_log && req_tile_log >= 11) ? req_tile_log : std::min(s, 11);
            if (req_tile_log <= 0 && s >= 19 && m == 1) tl = 12;
            if (tl > 12) tl = 12;
            int L = m * (1 << s);
            if (L < best_L || (L == best_L && m < best.outer_m) ||
                (L == best_L && m == best.outer_m && cg > best.g)) {
                best_L = L;
                best.g = cg;
                best.low = static_cast<int>(clow);
                best.top_d = ctop;
                best.active = static_cast<int>(cact);
                best.outer_m = m;
                best.pow2_log = s;
                best.len = L;
                best.tile_log = tl;
                best.outer_radix6 = (m == 3) && (s > tl) && (((s - tl) % 4) == 1);
                best.D = cD;
            }
        }
    }
    if (best_L == INT32_MAX) return false;
    out = best;
    return true;
}

static void mpz_to_base2g(const mpz_t val, int g, int count, uint32_t* out) {
    std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint32_t));
    if (mpz_sgn(val) == 0) return;
    const size_t nbytes = (mpz_sizeinbase(val, 2) + 7) / 8;
    std::vector<uint8_t> bytes(nbytes, 0);
    size_t written = 0;
    mpz_export(bytes.data(), &written, -1, 1, 0, 0, val);
    const uint32_t mask = (1u << g) - 1u;
    uint64_t acc = 0;
    int acc_bits = 0;
    int out_idx = 0;
    for (size_t i = 0; i < written; ++i) {
        acc |= static_cast<uint64_t>(bytes[i]) << acc_bits;
        acc_bits += 8;
        while (acc_bits >= g && out_idx < count) {
            out[out_idx++] = static_cast<uint32_t>(acc & mask);
            acc >>= g;
            acc_bits -= g;
        }
    }
    if (acc_bits > 0 && out_idx < count) {
        out[out_idx++] = static_cast<uint32_t>(acc & mask);
    }
}

static void base2g_to_mpz(const uint32_t* digits, int count, int g, mpz_t out) {
    const size_t total_bits = static_cast<size_t>(count) * static_cast<size_t>(g);
    std::vector<uint8_t> bytes((total_bits + 7) / 8, 0);
    uint64_t acc = 0;
    int acc_bits = 0;
    size_t out_pos = 0;
    for (int i = 0; i < count; ++i) {
        acc |= static_cast<uint64_t>(digits[i]) << acc_bits;
        acc_bits += g;
        while (acc_bits >= 8) {
            bytes[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) bytes[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
    mpz_import(out, out_pos, -1, 1, 0, 0, bytes.data());
}

struct FastBase2Engine {
    PlanConfig cfg{};
    uint64_t k = 0, n = 0, D = 0, D_recip = 0;
    int c = -1;
    int num_blocks = 0;
    int log_len_ceil = 0;

    uint2 scale_inv0{}, scale_inv1{};
    uint32_t *r0 = nullptr, *r1 = nullptr, *digits_u32 = nullptr;
    FastCarryMap* block_maps = nullptr;
    U128* w_top_d = nullptr;

    // 1-root Mont twiddles for outer stages (tiny L2 footprint!)
    int top_fuse_G = 0;
    uint32_t *outer_fwd0 = nullptr, *outer_fwd1 = nullptr;
    uint32_t *outer_inv0 = nullptr, *outer_inv1 = nullptr;
    uint32_t *rad_col_f0 = nullptr, *rad_col_f1 = nullptr, *rad_col_i0 = nullptr, *rad_col_i1 = nullptr;
    uint32_t *rad_row_f0 = nullptr, *rad_row_f1 = nullptr, *rad_row_i0 = nullptr, *rad_row_i1 = nullptr;
    uint2    *top_tw_f0  = nullptr, *top_tw_f1  = nullptr, *top_tw_i0  = nullptr, *top_tw_i1  = nullptr;
    uint32_t *col_w1_f0  = nullptr, *col_w1_f1  = nullptr, *col_w1_i0  = nullptr, *col_w1_i1  = nullptr;
    std::vector<StagePlan> stages;

    // Shoup uint2 twiddles for fused shared-memory tile (peak ALU!)
    uint2 *tile_fwd_hi0 = nullptr, *tile_fwd_hi1 = nullptr;
    uint2 *tile_fwd_lo0 = nullptr, *tile_fwd_lo1 = nullptr;
    uint2 *tile_inv_lo0 = nullptr, *tile_inv_lo1 = nullptr;
    uint2 *tile_inv_hi0 = nullptr, *tile_inv_hi1 = nullptr;
    uint2 *small_fwd0 = nullptr, *small_fwd1 = nullptr;
    uint2 *small_inv0 = nullptr, *small_inv1 = nullptr;

    std::vector<void*> allocs;

    template<typename T>
    T* dmalloc(size_t count) {
        T* p = nullptr;
        ck(cudaMalloc(&p, count * sizeof(T)), "fast dmalloc");
        allocs.push_back(p);
        return p;
    }

    uint32_t* upload_w(const std::vector<uint32_t>& v) {
        uint32_t* p = dmalloc<uint32_t>(v.size());
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "fast upload_w");
        return p;
    }

    uint2* upload_tw2(const std::vector<uint2>& v) {
        uint2* p = dmalloc<uint2>(v.size());
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(uint2), cudaMemcpyHostToDevice), "fast upload_tw2");
        return p;
    }

    void release() noexcept {
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        stages.clear();
        r0 = r1 = digits_u32 = nullptr;
        block_maps = nullptr;
        w_top_d = nullptr;
    }

    ~FastBase2Engine() { release(); }

    void init(uint64_t k_, uint64_t n_, int c_, const PlanConfig& plan) {
        release();
        k = k_; n = n_; c = c_; cfg = plan;
        D = cfg.D;
        D_recip = (D == 1) ? 0 : (UINT64_MAX / D);
        num_blocks = (cfg.low + kFoldBlockLimbs - 1) / kFoldBlockLimbs;
        if (num_blocks < 1) num_blocks = 1;
        log_len_ceil = 1;
        while ((1 << log_len_ceil) < cfg.len) ++log_len_ceil;

        const uint32_t inv0 = pow_mod_host(static_cast<uint32_t>(cfg.len), kP0 - 2u, kP0);
        const uint32_t inv1 = pow_mod_host(static_cast<uint32_t>(cfg.len), kP1 - 2u, kP1);
        const uint32_t sc0 = to_mont_host(inv0, kP0);
        const uint32_t sc1 = to_mont_host(inv1, kP1);
        scale_inv0 = make_uint2(sc0, shoup_host(sc0, kP0));
        scale_inv1 = make_uint2(sc1, shoup_host(sc1, kP1));

        r0 = dmalloc<uint32_t>(cfg.len);
        r1 = dmalloc<uint32_t>(cfg.len);
        digits_u32 = dmalloc<uint32_t>(cfg.active);
        block_maps = dmalloc<FastCarryMap>(num_blocks);
        w_top_d = dmalloc<U128>(1);

        top_fuse_G = 0;
        const bool allow_topfuse = !(std::getenv("FAST_NO_TOPFUSE") && std::atoi(std::getenv("FAST_NO_TOPFUSE")) != 0);
        const int max_fG = (cfg.outer_m == 1) ? 8 : (cfg.outer_m == 3) ? 7 : 6;
        const int Gu = cfg.pow2_log - cfg.tile_log;
        if (allow_topfuse && (cfg.tile_log == 11 || cfg.tile_log == 12) && Gu >= 4 && Gu <= max_fG) {
            top_fuse_G = Gu;
            const int Q = 1 << Gu, RL = Q >> 4, S = 1 << cfg.tile_log, Pm = Q * S;
            if (cfg.outer_m > 1) {
                rad_col_f0 = upload_w(make_1root_mont(cfg.len, S, kP0, kG0, false));
                rad_col_f1 = upload_w(make_1root_mont(cfg.len, S, kP1, kG1, false));
                rad_col_i0 = upload_w(make_1root_mont(cfg.len, S, kP0, kG0, true));
                rad_col_i1 = upload_w(make_1root_mont(cfg.len, S, kP1, kG1, true));
                rad_row_f0 = upload_w(make_1root_mont(cfg.len / S, Q, kP0, kG0, false));
                rad_row_f1 = upload_w(make_1root_mont(cfg.len / S, Q, kP1, kG1, false));
                rad_row_i0 = upload_w(make_1root_mont(cfg.len / S, Q, kP0, kG0, true));
                rad_row_i1 = upload_w(make_1root_mont(cfg.len / S, Q, kP1, kG1, true));
            }
            if (RL > 1) {
                top_tw_f0 = upload_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false));
                top_tw_f1 = upload_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false));
                top_tw_i0 = upload_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true));
                top_tw_i1 = upload_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true));
            }
            col_w1_f0 = upload_w(make_1root_mont(Pm, S, kP0, kG0, false));
            col_w1_f1 = upload_w(make_1root_mont(Pm, S, kP1, kG1, false));
            col_w1_i0 = upload_w(make_1root_mont(Pm, S, kP0, kG0, true));
            col_w1_i1 = upload_w(make_1root_mont(Pm, S, kP1, kG1, true));
        }
        int st = top_fuse_G ? cfg.tile_log : cfg.pow2_log;
        if (!top_fuse_G && cfg.outer_m > 1) {
            const int n2 = 1 << cfg.pow2_log;
            outer_fwd0 = upload_w(make_1root_mont(cfg.len, n2, kP0, kG0, false));
            outer_fwd1 = upload_w(make_1root_mont(cfg.len, n2, kP1, kG1, false));
            outer_inv0 = upload_w(make_1root_mont(cfg.len, n2, kP0, kG0, true));
            outer_inv1 = upload_w(make_1root_mont(cfg.len, n2, kP1, kG1, true));
            if (cfg.outer_radix6) st -= 1;
        }

        const bool prefer16 = ((st - cfg.tile_log) % 3) != 0;
        if (prefer16) {
            while (st - 4 >= cfg.tile_log) {
                StagePlan sp{16, st - 4, cfg.len / 16};
                const int slen = 1 << st;
                const int unit = 1 << sp.unit_log;
                sp.w_fwd0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, false));
                sp.w_fwd1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, false));
                sp.w_inv0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, true));
                sp.w_inv1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, true));
                stages.push_back(sp);
                st -= 4;
            }
        }
        while (st - 3 >= cfg.tile_log) {
            StagePlan sp{8, st - 3, cfg.len / 8};
            const int slen = 1 << st;
            const int unit = 1 << sp.unit_log;
            sp.w_fwd0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, false));
            sp.w_fwd1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, false));
            sp.w_inv0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, true));
            sp.w_inv1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, true));
            stages.push_back(sp);
            st -= 3;
        }
        while (st - 2 >= cfg.tile_log) {
            StagePlan sp{4, st - 2, cfg.len / 4};
            const int slen = 1 << st;
            const int unit = 1 << sp.unit_log;
            sp.w_fwd0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, false));
            sp.w_fwd1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, false));
            sp.w_inv0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, true));
            sp.w_inv1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, true));
            stages.push_back(sp);
            st -= 2;
        }
        while (st - 1 >= cfg.tile_log) {
            StagePlan sp{2, st - 1, cfg.len / 2};
            const int slen = 1 << st;
            const int unit = 1 << sp.unit_log;
            sp.w_fwd0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, false));
            sp.w_fwd1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, false));
            sp.w_inv0 = upload_w(make_1root_mont(slen, unit, kP0, kG0, true));
            sp.w_inv1 = upload_w(make_1root_mont(slen, unit, kP1, kG1, true));
            stages.push_back(sp);
            st -= 1;
        }

        if (cfg.tile_log == 11 || cfg.tile_log == 12) {
            const int u_hi = 1 << (cfg.tile_log - 4);
            const int u_lo = 1 << (cfg.tile_log - 8);
            tile_fwd_hi0 = upload_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false));
            tile_fwd_hi1 = upload_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false));
            tile_fwd_lo0 = upload_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false));
            tile_fwd_lo1 = upload_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false));
            tile_inv_lo0 = upload_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true));
            tile_inv_lo1 = upload_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true));
            tile_inv_hi0 = upload_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true));
            tile_inv_hi1 = upload_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true));
        } else {
            small_fwd0 = upload_tw2(make_small_pyramid_twiddles(cfg.tile_log, kP0, kG0, false));
            small_fwd1 = upload_tw2(make_small_pyramid_twiddles(cfg.tile_log, kP1, kG1, false));
            small_inv0 = upload_tw2(make_small_pyramid_twiddles(cfg.tile_log, kP0, kG0, true));
            small_inv1 = upload_tw2(make_small_pyramid_twiddles(cfg.tile_log, kP1, kG1, true));
        }
    }

    template<bool Square, bool DifOnly>
    void launch_tile(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                     const uint32_t* mul0, const uint32_t* mul1,
                     bool from_u32, cudaStream_t stream) const {
        const int total_tiles = cfg.len >> cfg.tile_log;
        const dim3 gr(total_tiles, 2);
        auto launch_small = [&](auto tag) {
            constexpr int TL = decltype(tag)::value;
            const int th = 1 << (TL - 1);
            if (from_u32) {
                ntt_small_tile_kernel<TL, Square, DifOnly, true><<<gr, th, 0, stream>>>(
                    u32_src, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1,
                    small_inv0, small_inv1, scale_inv0, scale_inv1, cfg.active);
            } else {
                ntt_small_tile_kernel<TL, Square, DifOnly, false><<<gr, th, 0, stream>>>(
                    nullptr, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1,
                    small_inv0, small_inv1, scale_inv0, scale_inv1, cfg.active);
            }
        };
        if (cfg.tile_log == 11) {
            if (from_u32) {
                ntt_tile2048_kernel<Square, DifOnly, true><<<gr, 128, 0, stream>>>(
                    u32_src, dst0, dst1, mul0, mul1,
                    tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                    tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1,
                    scale_inv0, scale_inv1, cfg.active);
            } else {
                ntt_tile2048_kernel<Square, DifOnly, false><<<gr, 128, 0, stream>>>(
                    nullptr, dst0, dst1, mul0, mul1,
                    tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                    tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1,
                    scale_inv0, scale_inv1, cfg.active);
            }
        } else if (cfg.tile_log == 12) {
            if (from_u32) {
                ntt_tile4096_kernel<Square, DifOnly, true><<<gr, 256, 0, stream>>>(
                    u32_src, dst0, dst1, mul0, mul1,
                    tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                    tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1,
                    scale_inv0, scale_inv1, cfg.active);
            } else {
                ntt_tile4096_kernel<Square, DifOnly, false><<<gr, 256, 0, stream>>>(
                    nullptr, dst0, dst1, mul0, mul1,
                    tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                    tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1,
                    scale_inv0, scale_inv1, cfg.active);
            }
        } else if (cfg.tile_log == 10) {
            launch_small(std::integral_constant<int, 10>{});
        } else if (cfg.tile_log == 9) {
            launch_small(std::integral_constant<int, 9>{});
        } else if (cfg.tile_log == 8) {
            launch_small(std::integral_constant<int, 8>{});
        } else {
            launch_small(std::integral_constant<int, 7>{});
        }
    }

    template<int G, int R>
    void go_top_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dif_kernel<G, R, 1><<<gr, th, 0, stream>>>(
            u32_src, dst0, dst1, rad_col_f0, rad_col_f1, rad_row_f0, rad_row_f1,
            top_tw_f0, top_tw_f1, col_w1_f0, col_w1_f1, cfg.tile_log, cfg.active);
    }
    template<int G, int R>
    void go_top_dit(cudaStream_t stream) const {
        const dim3 gr((1 << cfg.tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dit_kernel<G, R><<<gr, th, 0, stream>>>(
            r0, r1, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, cfg.tile_log);
    }
    void launch_outer_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          bool& from_u32, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            from_u32 = false;
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dif<4, 1>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dif<5, 1>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dif<6, 1>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 7) go_top_dif<7, 1>(u32_src, dst0, dst1, stream);
                else                      go_top_dif<8, 1>(u32_src, dst0, dst1, stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dif<4, 3>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dif<5, 3>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dif<6, 3>(u32_src, dst0, dst1, stream);
                else                      go_top_dif<7, 3>(u32_src, dst0, dst1, stream);
            } else {
                if (top_fuse_G == 4)      go_top_dif<4, 5>(u32_src, dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dif<5, 5>(u32_src, dst0, dst1, stream);
                else                      go_top_dif<6, 5>(u32_src, dst0, dst1, stream);
            }
            return;
        }
        const int threads = 256;
        auto full_gx = [threads](int work) { return std::max(1, (work + threads - 1) / threads); };
        from_u32 = true;
        if (cfg.outer_radix6) {
            const int U = 1 << (cfg.pow2_log - 1);
            ntt_radix6_dif_kernel<true><<<dim3(full_gx(U), 2), threads, 0, stream>>>(
                u32_src, dst0, dst1, outer_fwd0, outer_fwd1, U, cfg.active);
            from_u32 = false;
        } else if (cfg.outer_m == 3) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix3_dif_kernel<true><<<dim3(full_gx(n2), 2), threads, 0, stream>>>(
                u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, cfg.active);
            from_u32 = false;
        } else if (cfg.outer_m == 5) {
            const int n2 = 1 << cfg.pow2_log;
            ntt_radix5_dif_kernel<true><<<dim3(full_gx(n2), 2), threads, 0, stream>>>(
                u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, cfg.active);
            from_u32 = false;
        }
        for (const auto& sp : stages) {
            const dim3 gr(full_gx(sp.groups), 2);
            if (from_u32) {
                if (sp.radix == 16) ntt_radix16_dif_kernel<true><<<gr, threads, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<true><<<gr, threads, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<true><<<gr, threads, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_kernel<true><<<gr, threads, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                from_u32 = false;
            } else {
                if (sp.radix == 16) ntt_radix16_dif_kernel<false><<<gr, threads, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<false><<<gr, threads, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<false><<<gr, threads, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
                else ntt_radix2_dif_kernel<false><<<gr, threads, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, cfg.active);
            }
        }
    }

    void launch_outer_dit_and_fold(cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            if (cfg.outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dit<4, 1>(stream);
                else if (top_fuse_G == 5) go_top_dit<5, 1>(stream);
                else if (top_fuse_G == 6) go_top_dit<6, 1>(stream);
                else if (top_fuse_G == 7) go_top_dit<7, 1>(stream);
                else                      go_top_dit<8, 1>(stream);
            } else if (cfg.outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dit<4, 3>(stream);
                else if (top_fuse_G == 5) go_top_dit<5, 3>(stream);
                else if (top_fuse_G == 6) go_top_dit<6, 3>(stream);
                else                      go_top_dit<7, 3>(stream);
            } else {
                if (top_fuse_G == 4)      go_top_dit<4, 5>(stream);
                else if (top_fuse_G == 5) go_top_dit<5, 5>(stream);
                else                      go_top_dit<6, 5>(stream);
            }
        } else {
            const int threads = 256;
            auto full_gx = [threads](int work) { return std::max(1, (work + threads - 1) / threads); };
            for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
                const auto& sp = stages[i];
                const dim3 gr(full_gx(sp.groups), 2);
                if (sp.radix == 16) ntt_radix16_dit_kernel<<<gr, threads, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
                else if (sp.radix == 8) ntt_radix8_dit_kernel<<<gr, threads, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
                else if (sp.radix == 4) ntt_radix4_dit_kernel<<<gr, threads, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
                else ntt_radix2_dit_kernel<<<gr, threads, 0, stream>>>(r0, r1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            }
            if (cfg.outer_radix6) {
                const int U = 1 << (cfg.pow2_log - 1);
                ntt_radix6_dit_kernel<<<dim3(full_gx(U), 2), threads, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, U);
            } else if (cfg.outer_m == 3) {
                const int n2 = 1 << cfg.pow2_log;
                ntt_radix3_dit_kernel<<<dim3(full_gx(n2), 2), threads, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, n2);
            } else if (cfg.outer_m == 5) {
                const int n2 = 1 << cfg.pow2_log;
                ntt_radix5_dit_kernel<<<dim3(full_gx(n2), 2), threads, 0, stream>>>(r0, r1, outer_inv0, outer_inv1, n2);
            }
        }
        crt_mont_fold_block_carry_kernel<<<num_blocks, kFoldBlockThreads, 0, stream>>>(
            r0, r1, digits_u32, block_maps, w_top_d,
            cfg.low, cfg.active, 2 * cfg.active - 1, num_blocks, cfg.g, D, c);
        const int rthreads = std::min(1024, ((num_blocks + 31) / 32) * 32);
        resolve_and_patch_carries_kernel<<<1, std::max(32, rthreads), 0, stream>>>(
            digits_u32, block_maps, w_top_d,
            cfg.low, cfg.active, num_blocks, cfg.g, D, D_recip, c);
    }

    void cache_multiplier(const uint32_t* d_digits_src, uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        bool from_u32 = true;
        launch_outer_dif(d_digits_src, dst0, dst1, from_u32, stream);
        launch_tile<false, true>(d_digits_src, dst0, dst1, nullptr, nullptr, from_u32, stream);
    }

    void launch_square(cudaStream_t stream) const {
        bool from_u32 = true;
        launch_outer_dif(digits_u32, r0, r1, from_u32, stream);
        launch_tile<true, false>(digits_u32, r0, r1, nullptr, nullptr, from_u32, stream);
        launch_outer_dit_and_fold(stream);
    }

    void launch_mul(const uint32_t* cached0, const uint32_t* cached1, cudaStream_t stream) const {
        bool from_u32 = true;
        launch_outer_dif(digits_u32, r0, r1, from_u32, stream);
        launch_tile<false, false>(digits_u32, r0, r1, cached0, cached1, from_u32, stream);
        launch_outer_dit_and_fold(stream);
    }

    void upload_ordinary_mpz(const mpz_t x, const mpz_t N, cudaStream_t stream) const {
        mpz_t xt;
        mpz_init(xt);
        mpz_mul_2exp(xt, x, static_cast<mp_bitcnt_t>(cfg.low) * cfg.g);
        mpz_mod(xt, xt, N);
        std::vector<uint32_t> h(cfg.active, 0);
        mpz_to_base2g(xt, cfg.g, cfg.active, h.data());
        ck(cudaMemcpyAsync(digits_u32, h.data(), static_cast<size_t>(cfg.active) * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, stream), "fast upload_ordinary");
        ck(cudaStreamSynchronize(stream), "fast upload_ordinary sync");
        mpz_clear(xt);
    }

    void upload_ordinary_mpz_to(const mpz_t x, const mpz_t N, uint32_t* dst, cudaStream_t stream) const {
        mpz_t xt;
        mpz_init(xt);
        mpz_mul_2exp(xt, x, static_cast<mp_bitcnt_t>(cfg.low) * cfg.g);
        mpz_mod(xt, xt, N);
        std::vector<uint32_t> h(cfg.active, 0);
        mpz_to_base2g(xt, cfg.g, cfg.active, h.data());
        ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(cfg.active) * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, stream), "fast upload_ordinary_to");
        ck(cudaStreamSynchronize(stream), "fast upload_ordinary_to sync");
        mpz_clear(xt);
    }

    void download_ordinary_mpz_from(const uint32_t* src, mpz_t out, const mpz_t N, cudaStream_t stream) const {
        std::vector<uint32_t> h(cfg.active, 0);
        ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(cfg.active) * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, stream), "fast download_ordinary");
        ck(cudaStreamSynchronize(stream), "fast download_ordinary sync");
        base2g_to_mpz(h.data(), cfg.active, cfg.g, out);
        mpz_mul_ui(out, out, static_cast<unsigned long>(D));
        if (c == 1) mpz_neg(out, out);
        mpz_mod(out, out, N);
    }

    void download_ordinary_mpz(mpz_t out, const mpz_t N, cudaStream_t stream) const {
        download_ordinary_mpz_from(digits_u32, out, N, stream);
    }
};

}  // namespace prps_fast


// Driver for PRPS fast base-2 engine: supports --check, --bench-square, --bench-mul,
// --checkpoint/--resume-checkpoint, PRPS_POINTS, PRPS_CERT, PRPS_PROOFNOTES,
// PRPS_POWMOD_BENCH, --verify-cpp-int, --duty-percent, and cross-GPU autotuning.
bool run_prps_fast_base2(uint64_t k, uint64_t b, uint64_t n, int c, int iterations,
                         bool multiply_mode, bool check_mode, uint64_t check_witness) {
    if (b != 2 || n < 128 || std::getenv("PRPS_FORCE_LEGACY") != nullptr) return false;
    prps_fast::PlanConfig probe_plan{};
    if (!prps_fast::select_plan(k, n, 11, 0, 0, probe_plan)) return false;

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

    // Construct N = k * 2^n + c and check_total_bits directly in GMP (O(1) ms even at n=10M!)
    mpz_t mp_n, mp_exp, mp_x0;
    mpz_inits(mp_n, mp_exp, mp_x0, nullptr);
    auto mp_guard = [&]() { mpz_clears(mp_n, mp_exp, mp_x0, nullptr); };
    try {
        mpz_ui_pow_ui(mp_n, 2ul, static_cast<unsigned long>(n));
        mpz_mul_ui(mp_n, mp_n, static_cast<unsigned long>(k));
        if (c == 1) mpz_add_ui(mp_n, mp_n, 1ul);
        else mpz_sub_ui(mp_n, mp_n, 1ul);

        if (check_mode && mpz_cmp_ui(mp_n, static_cast<unsigned long>(check_witness)) <= 0) {
            throw std::runtime_error("Fermat witness must be smaller than the candidate");
        }
        mpz_sub_ui(mp_exp, mp_n, 1ul);
        const uint64_t check_total_bits = static_cast<uint64_t>(mpz_sizeinbase(mp_exp, 2));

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
            // Import checkpoint residue into GMP (supports cross-radix resume!)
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
            if (loaded_checkpoint.processed_bits == 0 && mpz_cmp_ui(mp_x0, 1ul) != 0) {
                throw std::runtime_error("zero-progress checkpoint residue is not one");
            }
            // If checkpoint's g is supported by fast engine, lock g so .points format stays identical!
            prps_fast::PlanConfig ck_plan{};
            if (loaded_checkpoint.group_size >= 15 && loaded_checkpoint.group_size <= 25 &&
                loaded_checkpoint.radix == (1ull << loaded_checkpoint.group_size) &&
                prps_fast::select_plan(k, n, 11, 0, static_cast<int>(loaded_checkpoint.group_size), ck_plan)) {
                locked_g = static_cast<int>(loaded_checkpoint.group_size);
            }
        }

        // Select optimal (tile_log, force_m) plan via lightweight cross-GPU autotune & cache!
        prps_fast::PlanConfig selected_plan{};
        const bool use_cuda_graphs = std::getenv("GPRPS_DISABLE_CUDA_GRAPHS") == nullptr;
        int forced_tl = 0, forced_m = 0;
        if (const char* env_tl = std::getenv("PRPS_FAST_TILE_LOG")) forced_tl = std::atoi(env_tl);
        if (const char* env_m = std::getenv("PRPS_FAST_OUTER_M")) forced_m = std::atoi(env_m);

        // Build distinct candidate plans for this (k, n)
        std::vector<std::pair<int, prps_fast::PlanConfig>> cand_plans;
        auto add_plan = [&](int tl, int fm) {
            prps_fast::PlanConfig p{};
            if (!prps_fast::select_plan(k, n, tl, fm, locked_g, p)) return;
            for (const auto& existing : cand_plans) {
                if (existing.second.len == p.len &&
                    existing.second.tile_log == p.tile_log &&
                    existing.second.outer_m == p.outer_m &&
                    existing.second.outer_radix6 == p.outer_radix6 &&
                    existing.second.g == p.g) {
                    return;
                }
            }
            const int code = p.tile_log * 16 + (fm == 1 ? 1 : 0);
            cand_plans.push_back({code, p});
        };
        if (forced_tl != 0 || forced_m != 0) {
            add_plan(forced_tl ? forced_tl : 11, forced_m);
        } else {
            add_plan(11, 0);
            add_plan(12, 0);
            add_plan(11, 1);
            add_plan(12, 1);
        }
        if (cand_plans.empty()) {
            mp_guard();
            return false;
        }
        selected_plan = cand_plans[0].second;

        if (check_mode) {
            int device = 0;
            cudaDeviceProp prop{};
            cuda_check(cudaGetDevice(&device), "fast get device");
            cuda_check(cudaGetDeviceProperties(&prop, device), "fast get device properties");

            if (ntt_blocks_are_forced()) {
                // Respect --force-ntt-blocks flag and pick default best small/large tile
                // Prefer tile=4096 when radix6 triggers (e.g. 3*2^17), else tile=2048
                for (const auto& cp : cand_plans) {
                    if (cp.second.outer_radix6 && cp.second.tile_log == 12) {
                        selected_plan = cp.second;
                        break;
                    }
                }
                std::cout << "ntt-autotune: disabled by --force-ntt-blocks, selected="
                          << ntt_block_limit() << "\n";
            } else if (check_total_bits >= 100000 && cand_plans.size() > 1) {
                int driver_ver = 0, runtime_ver = 0;
                cuda_check(cudaDriverGetVersion(&driver_ver), "fast driver ver");
                cuda_check(cudaRuntimeGetVersion(&runtime_ver), "fast runtime ver");
                std::ostringstream uuid_ss;
                uuid_ss << std::hex << std::setfill('0');
                for (unsigned char v : prop.uuid.bytes) uuid_ss << std::setw(2) << static_cast<unsigned>(v);
                std::ostringstream key_ss;
                key_ss << "schema=2-fast|build=" << GPRPS_BUILD_ID
                       << "|uuid=" << uuid_ss.str()
                       << "|cc=" << prop.major << "." << prop.minor
                       << "|sm=" << prop.multiProcessorCount
                       << "|driver=" << driver_ver << "|runtime=" << runtime_ver
                       << "|k=" << k << "|n=" << n << "|c=" << c
                       << "|locked_g=" << locked_g
                       << "|graphs=" << (use_cuda_graphs ? 1 : 0);
                const std::string tkey = key_ss.str();
                const CachedTuning ct = load_cached_tuning(tkey);
                bool hit = false;
                if (ct.blocks != 0) {
                    for (const auto& cp : cand_plans) {
                        if (cp.first == ct.blocks) {
                            selected_plan = cp.second;
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    std::cout << "ntt-autotune: cache-hit, sm_count=" << prop.multiProcessorCount
                              << ", ntt_length=" << selected_plan.len
                              << ", tile=" << (1 << selected_plan.tile_log)
                              << ", selected=" << ct.blocks
                              << ", age_h=" << std::fixed << std::setprecision(3) << ct.age_hours << "\n";
                } else {
                    const auto t0 = std::chrono::steady_clock::now();
                    double best_us = 1e30;
                    int best_code = cand_plans[0].first;
                    std::ostringstream summary;
                    mpz_t seed_mp; mpz_init_set_ui(seed_mp, static_cast<unsigned long>(check_witness));
                    mpz_powm_ui(seed_mp, seed_mp, static_cast<unsigned long>(k), mp_n);
                    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                    cuda_check(cudaEventCreate(&ev0), "tune ev0");
                    cuda_check(cudaEventCreate(&ev1), "tune ev1");
                    for (size_t ci = 0; ci < cand_plans.size(); ++ci) {
                        const auto& cand = cand_plans[ci];
                        prps_fast::FastBase2Engine teng;
                        teng.init(k, n, c, cand.second);
                        teng.upload_ordinary_mpz(seed_mp, mp_n, stream);
                        cudaGraph_t tg = nullptr;
                        cudaGraphExec_t te = nullptr;
                        constexpr int kSteps = 64;
                        if (use_cuda_graphs) {
                            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "tune cap");
                            for (int s = 0; s < kSteps; ++s) teng.launch_square(stream);
                            cuda_check(cudaStreamEndCapture(stream, &tg), "tune endcap");
                            cuda_check(cudaGraphInstantiate(&te, tg, nullptr, nullptr, 0), "tune inst");
                        }
                        // Warmup
                        if (te) cuda_check(cudaGraphLaunch(te, stream), "tune warm");
                        else for (int s = 0; s < kSteps; ++s) teng.launch_square(stream);
                        cuda_check(cudaStreamSynchronize(stream), "tune warm sync");
                        std::vector<double> samples;
                        for (int r = 0; r < 3; ++r) {
                            cuda_check(cudaEventRecord(ev0, stream), "tune rec0");
                            if (te) cuda_check(cudaGraphLaunch(te, stream), "tune run");
                            else for (int s = 0; s < kSteps; ++s) teng.launch_square(stream);
                            cuda_check(cudaEventRecord(ev1, stream), "tune rec1");
                            cuda_check(cudaEventSynchronize(ev1), "tune sync");
                            float ms = 0.0f;
                            cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "tune elap");
                            samples.push_back(static_cast<double>(ms) * 1000.0 / kSteps);
                        }
                        if (te) cudaGraphExecDestroy(te);
                        if (tg) cudaGraphDestroy(tg);
                        std::sort(samples.begin(), samples.end());
                        const double med_us = samples[1];
                        if (ci != 0) summary << ";";
                        summary << cand.second.len << "t" << (1 << cand.second.tile_log)
                                << ":" << std::fixed << std::setprecision(1) << med_us << "us";
                        if (med_us < best_us) {
                            best_us = med_us;
                            best_code = cand.first;
                            selected_plan = cand.second;
                        }
                    }
                    cudaEventDestroy(ev1);
                    cudaEventDestroy(ev0);
                    mpz_clear(seed_mp);
                    const double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const bool saved = save_cached_tuning(tkey, best_code);
                    std::cout << "ntt-autotune: sm_count=" << prop.multiProcessorCount
                              << ", ntt_length=" << selected_plan.len
                              << ", tile=" << (1 << selected_plan.tile_log)
                              << ", candidates=" << summary.str()
                              << ", selected=" << best_code
                              << ", calibration_s=" << std::fixed << std::setprecision(3) << cal_s
                              << ", cache=" << (saved ? "stored" : "skipped") << "\n";
                }
            } else {
                std::cout << "ntt-autotune: skipped for exponent shorter than 100000 bits, selected="
                          << selected_plan.len << "\n";
            }
        } else {
            // Bench mode: prefer tile=4096 when radix6 triggers, else tile=2048
            for (const auto& cp : cand_plans) {
                if (cp.second.outer_radix6 && cp.second.tile_log == 12) {
                    selected_plan = cp.second;
                    break;
                }
            }
        }

        prps_fast::FastBase2Engine eng;
        eng.init(k, n, c, selected_plan);
        const int g = eng.cfg.g;
        const uint64_t radix = 1ull << g;
        const uint64_t divisor = eng.D;
        const int active = eng.cfg.active;
        const int canonical_count = active + 1;
        const int len = eng.cfg.len;

        // ==================== BENCH MODE (--bench-square / --bench-mul) ====================
        if (!check_mode) {
            uint64_t state = 0x46554c4c5f475352ull ^ k ^ b ^ n ^ static_cast<uint64_t>(c + 1);
            std::vector<uint32_t> init_d(active, 0), mul_d(active, 0);
            for (int i = 0; i < eng.cfg.low; ++i) {
                state ^= state << 7; state ^= state >> 9; state ^= state << 8;
                init_d[i] = static_cast<uint32_t>(state & (radix - 1));
            }
            uint64_t mstate = state ^ 0x9e3779b97f4a7c15ull;
            for (int i = 0; i < eng.cfg.low; ++i) {
                mstate ^= mstate << 7; mstate ^= mstate >> 9; mstate ^= mstate << 8;
                mul_d[i] = static_cast<uint32_t>(mstate & (radix - 1));
            }
            mpz_t mp_init, mp_mul, mp_got;
            mpz_inits(mp_init, mp_mul, mp_got, nullptr);
            prps_fast::base2g_to_mpz(init_d.data(), active, g, mp_init);
            prps_fast::base2g_to_mpz(mul_d.data(), active, g, mp_mul);
            eng.upload_ordinary_mpz(mp_init, mp_n, stream);

            uint32_t *d_mul_dig = nullptr, *d_mul0 = nullptr, *d_mul1 = nullptr;
            if (multiply_mode) {
                d_mul_dig = eng.dmalloc<uint32_t>(active);
                d_mul0 = eng.dmalloc<uint32_t>(len);
                d_mul1 = eng.dmalloc<uint32_t>(len);
                eng.upload_ordinary_mpz_to(mp_mul, mp_n, d_mul_dig, stream);
                eng.cache_multiplier(d_mul_dig, d_mul0, d_mul1, stream);
            }

            const bool validate_small = (n <= 200000 && iterations <= 1000);
            cudaGraph_t bg = nullptr;
            cudaGraphExec_t be = nullptr;
            const int chunk_sz = (use_cuda_graphs && iterations >= 16) ? std::min(iterations, 64) : 0;
            if (chunk_sz > 0) {
                cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "bench cap");
                for (int i = 0; i < chunk_sz; ++i) {
                    if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, stream);
                    else eng.launch_square(stream);
                }
                cuda_check(cudaStreamEndCapture(stream, &bg), "bench endcap");
                cuda_check(cudaGraphInstantiate(&be, bg, nullptr, nullptr, 0), "bench inst");
            }
            if (!validate_small) {
                if (be) cuda_check(cudaGraphLaunch(be, stream), "bench warm");
                else for (int i = 0; i < 2; ++i) {
                    if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, stream);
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
            }
            while (rem_it-- > 0) {
                if (multiply_mode) eng.launch_mul(d_mul0, d_mul1, stream);
                else eng.launch_square(stream);
            }
            cuda_check(cudaEventRecord(ev1, stream), "bench rec1");
            cuda_check(cudaEventSynchronize(ev1), "bench sync");
            float elapsed_ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&elapsed_ms, ev0, ev1), "bench elap");
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev0);
            if (be) cudaGraphExecDestroy(be);
            if (bg) cudaGraphDestroy(bg);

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
                      << ", k=" << k << ", b=" << b << ", n=" << n << ", c=" << c
                      << ", g=" << g << ", radix=" << radix << ", fold_divisor=" << divisor
                      << ", radix_policy=fast-base2-mont-fold"
                      << ", carry=block-warp-scan"
                      << ", active_limbs=" << active << ", ntt_length=" << len
                      << ", outer_m=" << eng.cfg.outer_m << (eng.cfg.outer_radix6 ? "r6" : "")
                      << ", tile=" << (1 << eng.cfg.tile_log)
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
            // x0 = a^k mod N computed directly in GMP
            mpz_set_ui(mp_x0, static_cast<unsigned long>(check_witness));
            mpz_powm_ui(mp_x0, mp_x0, static_cast<unsigned long>(k), mp_n);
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

        // Power-of-2 CUDA Graph bank: 1, 2, 4, 8, 16, 32, 64, 128, 256 (only 9 graphs!)
        constexpr int kMaxGraphLog = 8; // 2^8 = 256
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
            std::cout << "cuda-graphs: enabled, engine=fast-base2-mont-fold"
                      << ", ntt_length=" << len << ", outer_m=" << eng.cfg.outer_m
                      << (eng.cfg.outer_radix6 ? "r6" : "")
                      << ", tile=" << (1 << eng.cfg.tile_log) << ", g=" << g
                      << ", pow2_graphs=" << (max_graph_log_built + 1)
                      << ", max_square_run=" << (1 << std::max(0, max_graph_log_built)) << "\n";
        } else {
            std::cout << "cuda-graphs: disabled by GPRPS_DISABLE_CUDA_GRAPHS\n";
        }

        const auto run_squares = [&](uint64_t count) {
            const int duty = gpu_duty_percent();
            while (count > 0) {
                const auto batch_t0 = (duty < 100) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint64_t cap = (duty < 100) ? std::min<uint64_t>(count, 64) : count;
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
                } else {
                    while (rem-- > 0) eng.launch_square(stream);
                }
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
                uint32_t* d_csrc = eng.dmalloc<uint32_t>(active);
                uint32_t* d_m0 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_m1 = eng.dmalloc<uint32_t>(len);
                cudaGraph_t gm1 = nullptr, gca = nullptr;
                cudaGraphExec_t em1 = nullptr, eca = nullptr;
                cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "pm cap m1");
                eng.launch_mul(d_m0, d_m1, stream);
                cuda_check(cudaStreamEndCapture(stream, &gm1), "pm end m1");
                cuda_check(cudaGraphInstantiate(&em1, gm1, nullptr, nullptr, 0), "pm inst m1");
                cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "pm cap ca");
                eng.cache_multiplier(d_csrc, d_m0, d_m1, stream);
                cuda_check(cudaStreamEndCapture(stream, &gca), "pm end ca");
                cuda_check(cudaGraphInstantiate(&eca, gca, nullptr, nullptr, 0), "pm inst ca");

                std::vector<uint32_t> base_d(active, 0);
                uint64_t st = 0x9e3779b97f4a7c15ull;
                for (int i = 0; i < eng.cfg.low; ++i) {
                    st ^= st << 7; st ^= st >> 9; st ^= st << 8;
                    base_d[i] = static_cast<uint32_t>(st & (radix - 1));
                }
                mpz_t mp_base, mp_out; mpz_inits(mp_base, mp_out, nullptr);
                prps_fast::base2g_to_mpz(base_d.data(), active, g, mp_base);
                mpz_mod(mp_base, mp_base, mp_n);
                auto run_pm = [&](uint64_t e) {
                    cuda_check(cudaMemcpyAsync(d_csrc, eng.digits_u32, static_cast<size_t>(active) * 4,
                                               cudaMemcpyDeviceToDevice, stream), "pm cache copy");
                    if (eca) cuda_check(cudaGraphLaunch(eca, stream), "pm cache");
                    else eng.cache_multiplier(d_csrc, d_m0, d_m1, stream);
                    int top = 63;
                    while (top > 0 && ((e >> top) & 1ull) == 0) --top;
                    for (int bb = top - 1; bb >= 0; --bb) {
                        if (pow2_execs[0]) cuda_check(cudaGraphLaunch(pow2_execs[0], stream), "pm sq");
                        else eng.launch_square(stream);
                        if (((e >> bb) & 1ull) != 0) {
                            if (em1) cuda_check(cudaGraphLaunch(em1, stream), "pm mul");
                            else eng.launch_mul(d_m0, d_m1, stream);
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
                cuda_check(cudaStreamSynchronize(stream), "pm final sync");
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count();
                std::cout << "powmod-bench: count=" << bench_count << ", total_s=" << std::fixed
                          << std::setprecision(3) << dt << ", ms_per_powmod=" << (1000.0 * dt / bench_count) << "\n";
                std::cout << "powmod-bench: projected_3586_s=" << std::setprecision(1)
                          << (dt * 3586.0 / bench_count) << "\n" << std::flush;
                cudaGraphExecDestroy(em1); cudaGraphDestroy(gm1);
                cudaGraphExecDestroy(eca); cudaGraphDestroy(gca);
                mpz_clears(mp_base, mp_out, nullptr);
                destroy_pow2_graphs();
                mp_guard();
                return true;
            }
        }

        try {
            const auto wall_started = std::chrono::steady_clock::now();
            const uint64_t chain_bits = n;
            const char* points_env = std::getenv("PRPS_POINTS");
            const std::string points_path = points_env ? points_env : "";
            int proof_count = 0;
            std::vector<uint64_t> capture_pos;
            std::ofstream points_out;
            size_t cap_i = 0;
            uint64_t done_sq = has_loaded_checkpoint ? loaded_checkpoint.processed_bits : 0;
            if (done_sq > chain_bits) throw std::runtime_error("checkpoint is beyond this exponent");
            uint64_t resumed_points_bytes = 0;
            bool resuming_points = false;

            if (has_loaded_checkpoint && !points_path.empty()) {
                std::ifstream cin((checkpoint_config.path + ".points").c_str());
                if (cin) {
                    std::string rpath;
                    uint64_t saved_count = 0, saved_bytes = 0;
                    std::getline(cin, rpath);
                    cin >> saved_count >> saved_bytes;
                    if (cin && rpath == points_path) {
                        // Verify pts.bin header matches current canonical_count and radix
                        std::ifstream pchk(points_path, std::ios::binary);
                        char pm[8] = {};
                        uint32_t ph[2] = {};
                        uint64_t pr = 0;
                        if (pchk.read(pm, 8) && pchk.read(reinterpret_cast<char*>(ph), 8) &&
                            pchk.read(reinterpret_cast<char*>(&pr), 8) &&
                            std::memcmp(pm, "PRPSPTS1", 8) == 0 &&
                            static_cast<int>(ph[1]) == canonical_count && pr == radix) {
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
                    const uint32_t header[2] = {
                        static_cast<uint32_t>(proof_count + 1),
                        static_cast<uint32_t>(canonical_count)};
                    points_out.write(reinterpret_cast<const char*>(header), sizeof(header));
                    points_out.write(reinterpret_cast<const char*>(&radix), sizeof(radix));
                }
            }

            mpz_t mp_tmp; mpz_init(mp_tmp);
            std::vector<uint32_t> canon_buf(static_cast<size_t>(canonical_count), 0);

            const auto emit_point = [&](uint64_t position) {
                if (proof_count == 0) return;
                eng.download_ordinary_mpz(mp_tmp, mp_n, stream);
                prps_fast::mpz_to_base2g(mp_tmp, g, canonical_count, canon_buf.data());
                const uint32_t index = static_cast<uint32_t>(position);
                points_out.write(reinterpret_cast<const char*>(&index), sizeof(index));
                points_out.write(reinterpret_cast<const char*>(canon_buf.data()),
                                 static_cast<std::streamsize>(canonical_count) * 4);
            };

            const auto prps_save_checkpoint = [&]() {
                if (checkpoint_config.path.empty()) return;
                eng.download_ordinary_mpz(mp_tmp, mp_n, stream);
                GprpsCheckpoint cp;
                cp.k = k; cp.b = b; cp.n = n; cp.witness = check_witness; cp.c = c;
                cp.group_size = static_cast<uint32_t>(g);
                cp.log_len = static_cast<uint32_t>(eng.log_len_ceil);
                cp.window_bits = 1u;
                cp.radix = radix;
                cp.divisor = divisor;
                cp.total_bits = check_total_bits;
                cp.processed_bits = done_sq;
                cp.multiply_count = 0;
                cp.digits.assign(static_cast<size_t>(active), 0);
                prps_fast::mpz_to_base2g(mp_tmp, g, active, cp.digits.data());
                write_gprps_checkpoint(checkpoint_config.path, cp);
                if (points_out.is_open()) {
                    points_out.flush();
                    const uint64_t written = static_cast<uint64_t>(points_out.tellp());
                    std::ofstream comp((checkpoint_config.path + ".points").c_str(), std::ios::trunc);
                    comp << points_path << "\n" << static_cast<uint64_t>(cap_i) << "\n" << written << "\n";
                }
            };

            if (g_check_stop_requested != 0) {
                prps_save_checkpoint();
                mpz_clear(mp_tmp);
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
                emit_point(0);
                cap_i = 1;
            }

            const auto chain_started = std::chrono::steady_clock::now();
            const uint64_t report_step = std::max<uint64_t>(1, chain_bits / 20);
            uint64_t next_report = done_sq + report_step;
            const uint64_t ckpt_step = checkpoint_config.every_bits;
            uint64_t next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);

            while (done_sq < chain_bits) {
                uint64_t target = chain_bits;
                if (cap_i < capture_pos.size() && capture_pos[cap_i] > done_sq) {
                    target = std::min(target, capture_pos[cap_i]);
                }
                if (!checkpoint_config.path.empty() && next_ckpt > done_sq) {
                    target = std::min(target, next_ckpt);
                }
                if (next_report > done_sq) {
                    target = std::min(target, next_report);
                }
                const uint64_t run = target - done_sq;
                run_squares(run);
                done_sq = target;

                if (cap_i < capture_pos.size() && capture_pos[cap_i] == done_sq) {
                    emit_point(done_sq);
                    ++cap_i;
                }
                if (g_check_stop_requested != 0) {
                    prps_save_checkpoint();
                    mpz_clear(mp_tmp);
                    destroy_pow2_graphs();
                    throw GprpsInterrupted("interrupted at a checkpoint boundary");
                }
                if (!checkpoint_config.path.empty() && (done_sq >= next_ckpt || done_sq == chain_bits)) {
                    prps_save_checkpoint();
                    next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                }
                if (done_sq >= next_report || done_sq == chain_bits) {
                    cuda_check(cudaStreamSynchronize(stream), "prps progress sync");
                    const auto now = std::chrono::steady_clock::now();
                    const double elapsed = std::chrono::duration<double>(now - chain_started).count();
                    const double eta = done_sq != 0
                        ? elapsed * static_cast<double>(chain_bits - done_sq) / static_cast<double>(done_sq)
                        : 0.0;
                    std::cout << "progress: [" << render_bar(100.0 * static_cast<double>(done_sq) / static_cast<double>(chain_bits)) << "] "
                              << std::fixed << std::setprecision(2)
                              << (100.0 * static_cast<double>(done_sq) / static_cast<double>(chain_bits))
                              << "%, bits=" << done_sq << "/" << chain_bits
                              << ", elapsed_s=" << std::setprecision(1) << elapsed
                              << ", eta_s=" << eta << "\n" << std::flush;
                    next_report = done_sq + report_step;
                }
            }
            cuda_check(cudaStreamSynchronize(stream), "prps final sync");
            if (points_out.is_open()) {
                points_out.close();
                if (!points_out) throw std::runtime_error("PRPS_POINTS: write failed");
            }

            // Snapshot final chain output x_n before cert compression reuses GPU buffers!
            mpz_t mp_xn; mpz_init(mp_xn);
            eng.download_ordinary_mpz(mp_xn, mp_n, stream);

            // ================= GPU-RESIDENT MONTGOMERY CERTIFICATE COMPRESSION =================
            const char* cert_env = std::getenv("PRPS_CERT");
            if (cert_env != nullptr && cert_env[0] != '\0') {
                if (proof_count < 2) {
                    mpz_clears(mp_tmp, mp_xn, nullptr);
                    destroy_pow2_graphs();
                    throw std::runtime_error("PRPS_CERT requires PRPS_POINTS and PRPS_COUNT");
                }
                const auto compress_started = std::chrono::steady_clock::now();
                int pc_depth = 0;
                while ((1 << pc_depth) < proof_count) ++pc_depth;
                if ((1 << pc_depth) != proof_count) {
                    throw std::runtime_error("PRPS_COUNT must be a power of two");
                }
                const uint32_t cert_fp = static_cast<uint32_t>(mpz_fdiv_ui(mp_n, 3417905339ul));

                std::ifstream pin(points_path, std::ios::binary);
                if (!pin) throw std::runtime_error("PRPS_CERT: cannot reopen the point dump");
                char pmath[8]; pin.read(pmath, 8);
                uint32_t phdr[2] = {0, 0}; pin.read(reinterpret_cast<char*>(phdr), 8);
                uint64_t p_radix = 0; pin.read(reinterpret_cast<char*>(&p_radix), 8);
                if (static_cast<int>(phdr[0]) != proof_count + 1 ||
                    static_cast<int>(phdr[1]) != canonical_count || p_radix != radix) {
                    throw std::runtime_error("PRPS_CERT: point dump header mismatch");
                }
                const int pc_count = static_cast<int>(phdr[0]);
                std::vector<std::vector<uint32_t>> pts(
                    static_cast<size_t>(pc_count),
                    std::vector<uint32_t>(static_cast<size_t>(active), 0));
                std::vector<uint32_t> row_tmp(static_cast<size_t>(canonical_count), 0);
                for (int t = 0; t < pc_count; ++t) {
                    uint32_t pos = 0;
                    pin.read(reinterpret_cast<char*>(&pos), 4);
                    pin.read(reinterpret_cast<char*>(row_tmp.data()),
                             4 * static_cast<std::streamsize>(canonical_count));
                    std::memcpy(pts[static_cast<size_t>(t)].data(), row_tmp.data(),
                                static_cast<size_t>(active) * 4);
                }
                pin.close();

                // Allocate GPU buffers for GPU-resident Montgomery product tree!
                uint32_t* d_csrc = eng.dmalloc<uint32_t>(active);
                uint32_t* d_mul0 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_mul1 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_m2_0 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_m2_1 = eng.dmalloc<uint32_t>(len);
                uint32_t* d_dv   = eng.dmalloc<uint32_t>(active);
                uint32_t* d_Y    = eng.dmalloc<uint32_t>(active);
                uint32_t* d_X    = eng.dmalloc<uint32_t>(active);
                std::vector<uint32_t*> d_tree(static_cast<size_t>(pc_depth), nullptr);
                std::vector<uint32_t*> d_D(static_cast<size_t>(pc_depth), nullptr);
                for (int i = 0; i < pc_depth; ++i) {
                    d_tree[static_cast<size_t>(i)] = eng.dmalloc<uint32_t>(active);
                    d_D[static_cast<size_t>(i)]    = eng.dmalloc<uint32_t>(active);
                }

                // Precompute M^2 mod N in DIF domain -> converts ordinary pts[t] to Montgomery in 1 GPU mul!
                {
                    mpz_t mp_m1, mp_m2;
                    mpz_inits(mp_m1, mp_m2, nullptr);
                    mpz_set_ui(mp_m1, 1ul);
                    mpz_mul_2exp(mp_m1, mp_m1, static_cast<mp_bitcnt_t>(eng.cfg.low) * g);
                    mpz_mod(mp_m1, mp_m1, mp_n);
                    mpz_mul(mp_m2, mp_m1, mp_m1);
                    mpz_mod(mp_m2, mp_m2, mp_n);
                    std::vector<uint32_t> hm2(active, 0);
                    prps_fast::mpz_to_base2g(mp_m2, g, active, hm2.data());
                    cuda_check(cudaMemcpyAsync(d_csrc, hm2.data(), static_cast<size_t>(active) * 4,
                                               cudaMemcpyHostToDevice, stream), "cert upload m2");
                    eng.cache_multiplier(d_csrc, d_m2_0, d_m2_1, stream);
                    cuda_check(cudaStreamSynchronize(stream), "cert m2 sync");
                    mpz_clears(mp_m1, mp_m2, nullptr);
                }

                // Capture tiny 1-step CUDA graphs for cert compression
                cudaGraph_t g_sq1 = nullptr, g_mul1 = nullptr, g_ca = nullptr, g_tomont = nullptr;
                cudaGraphExec_t e_sq1 = nullptr, e_mul1 = nullptr, e_ca = nullptr, e_tomont = nullptr;
                if (use_cuda_graphs) {
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cert cap sq1");
                    eng.launch_square(stream);
                    cuda_check(cudaStreamEndCapture(stream, &g_sq1), "cert end sq1");
                    cuda_check(cudaGraphInstantiate(&e_sq1, g_sq1, nullptr, nullptr, 0), "cert inst sq1");

                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cert cap mul1");
                    eng.launch_mul(d_mul0, d_mul1, stream);
                    cuda_check(cudaStreamEndCapture(stream, &g_mul1), "cert end mul1");
                    cuda_check(cudaGraphInstantiate(&e_mul1, g_mul1, nullptr, nullptr, 0), "cert inst mul1");

                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cert cap ca");
                    eng.cache_multiplier(d_csrc, d_mul0, d_mul1, stream);
                    cuda_check(cudaStreamEndCapture(stream, &g_ca), "cert end ca");
                    cuda_check(cudaGraphInstantiate(&e_ca, g_ca, nullptr, nullptr, 0), "cert inst ca");

                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cert cap tomont");
                    eng.launch_mul(d_m2_0, d_m2_1, stream);
                    cuda_check(cudaStreamEndCapture(stream, &g_tomont), "cert end tomont");
                    cuda_check(cudaGraphInstantiate(&e_tomont, g_tomont, nullptr, nullptr, 0), "cert inst tomont");
                }

                auto do_sq1 = [&]() {
                    if (e_sq1) cuda_check(cudaGraphLaunch(e_sq1, stream), "cert sq1");
                    else eng.launch_square(stream);
                };
                auto do_mul1 = [&]() {
                    if (e_mul1) cuda_check(cudaGraphLaunch(e_mul1, stream), "cert mul1");
                    else eng.launch_mul(d_mul0, d_mul1, stream);
                };
                auto do_cache = [&](const uint32_t* d_src) {
                    cuda_check(cudaMemcpyAsync(d_csrc, d_src, static_cast<size_t>(active) * 4,
                                               cudaMemcpyDeviceToDevice, stream), "cert cache cp");
                    if (e_ca) cuda_check(cudaGraphLaunch(e_ca, stream), "cert ca");
                    else eng.cache_multiplier(d_csrc, d_mul0, d_mul1, stream);
                };
                auto upload_pt_to_mont = [&](const std::vector<uint32_t>& pt, uint32_t* d_dst) {
                    cuda_check(cudaMemcpyAsync(eng.digits_u32, pt.data(), static_cast<size_t>(active) * 4,
                                               cudaMemcpyHostToDevice, stream), "cert upload pt");
                    if (e_tomont) cuda_check(cudaGraphLaunch(e_tomont, stream), "cert tomont");
                    else eng.launch_mul(d_m2_0, d_m2_1, stream);
                    if (d_dst != eng.digits_u32) {
                        cuda_check(cudaMemcpyAsync(d_dst, eng.digits_u32, static_cast<size_t>(active) * 4,
                                                   cudaMemcpyDeviceToDevice, stream), "cert dst cp");
                    }
                };
                auto powmod_inplace = [&](uint32_t* d_reg, uint64_t e, int extra_sq = 0) {
                    if (d_reg != eng.digits_u32) {
                        cuda_check(cudaMemcpyAsync(eng.digits_u32, d_reg, static_cast<size_t>(active) * 4,
                                                   cudaMemcpyDeviceToDevice, stream), "cert pm load");
                    }
                    do_cache(eng.digits_u32);
                    int top = 63;
                    while (top > 0 && ((e >> top) & 1ull) == 0) --top;
                    for (int bb = top - 1; bb >= 0; --bb) {
                        do_sq1();
                        if (((e >> bb) & 1ull) != 0) do_mul1();
                    }
                    for (int s = 0; s < extra_sq; ++s) do_sq1();
                    if (d_reg != eng.digits_u32) {
                        cuda_check(cudaMemcpyAsync(d_reg, eng.digits_u32, static_cast<size_t>(active) * 4,
                                                   cudaMemcpyDeviceToDevice, stream), "cert pm save");
                    }
                };
                auto mul_into = [&](const uint32_t* d_A, uint32_t* d_B) {
                    do_cache(d_A);
                    if (d_B != eng.digits_u32) {
                        cuda_check(cudaMemcpyAsync(eng.digits_u32, d_B, static_cast<size_t>(active) * 4,
                                                   cudaMemcpyDeviceToDevice, stream), "cert mul load");
                    }
                    do_mul1();
                    if (d_B != eng.digits_u32) {
                        cuda_check(cudaMemcpyAsync(d_B, eng.digits_u32, static_cast<size_t>(active) * 4,
                                                   cudaMemcpyDeviceToDevice, stream), "cert mul save");
                    }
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
                upload_pt_to_mont(pts[static_cast<size_t>(proof_count)], d_Y);

                mpz_t mp_y_cur, mp_d_cur;
                mpz_inits(mp_y_cur, mp_d_cur, nullptr);
                for (int i = 0; i < pc_depth; ++i) {
                    if (i == 0) {
                        upload_pt_to_mont(pts[static_cast<size_t>(proof_count / 2)], d_dv);
                    } else {
                        for (int j = 0; j < (1 << i); ++j) {
                            const int pidx = (1 + j * 2) << (pc_depth - i - 1);
                            upload_pt_to_mont(pts[static_cast<size_t>(pidx)], d_dv);
                            for (int kk = 1; kk <= i; ++kk) {
                                if ((j & (1 << (kk - 1))) == 0) {
                                    cuda_check(cudaMemcpyAsync(d_tree[static_cast<size_t>(i - kk)], d_dv,
                                                               static_cast<size_t>(active) * 4,
                                                               cudaMemcpyDeviceToDevice, stream), "cert tree push");
                                    break;
                                }
                                powmod_inplace(d_tree[static_cast<size_t>(i - kk)], hval[static_cast<size_t>(i - kk)]);
                                mul_into(d_tree[static_cast<size_t>(i - kk)], d_dv);
                            }
                        }
                    }
                    cuda_check(cudaMemcpyAsync(d_D[static_cast<size_t>(i)], d_dv,
                                               static_cast<size_t>(active) * 4,
                                               cudaMemcpyDeviceToDevice, stream), "cert save D");
                    eng.download_ordinary_mpz_from(d_Y, mp_y_cur, mp_n, stream);
                    eng.download_ordinary_mpz_from(d_dv, mp_d_cur, mp_n, stream);
                    std::vector<uint32_t> yl;
                    mpz_to_u32_limbs(mp_y_cur, yl);
                    mpz_to_u32_limbs(mp_d_cur, D_limbs[static_cast<size_t>(i)]);
                    hval[static_cast<size_t>(i)] = prps_make_prime(
                        prps_hash_giants(cert_fp, yl, D_limbs[static_cast<size_t>(i)]));
                    // Y = Y * D[i]^hval[i] (compute D[i]^hval[i] in d_dv, then multiply into d_Y!)
                    powmod_inplace(d_dv, hval[static_cast<size_t>(i)]);
                    mul_into(d_dv, d_Y);
                    std::cout << "prps-cert: level " << i << "/" << (pc_depth - 1) << " done\n" << std::flush;
                }
                mpz_clears(mp_y_cur, mp_d_cur, nullptr);

                // Compute X = pts[0] folded across all pc_depth levels on GPU!
                upload_pt_to_mont(pts[0], d_X);
                for (int i = 0; i < pc_depth; ++i) {
                    const uint64_t mi = n >> i;
                    powmod_inplace(d_X, hval[static_cast<size_t>(i)], (mi & 1ull) != 0 ? 1 : 0);
                    mul_into(d_D[static_cast<size_t>(i)], d_X);
                }
                mpz_t mp_X; mpz_init(mp_X);
                eng.download_ordinary_mpz_from(d_X, mp_X, mp_n, stream);
                std::vector<uint32_t> xl;
                mpz_to_u32_limbs(mp_X, xl);
                mpz_clear(mp_X);

                if (e_sq1) cudaGraphExecDestroy(e_sq1);
                if (g_sq1) cudaGraphDestroy(g_sq1);
                if (e_mul1) cudaGraphExecDestroy(e_mul1);
                if (g_mul1) cudaGraphDestroy(g_mul1);
                if (e_ca) cudaGraphExecDestroy(e_ca);
                if (g_ca) cudaGraphDestroy(g_ca);
                if (e_tomont) cudaGraphExecDestroy(e_tomont);
                if (g_tomont) cudaGraphDestroy(g_tomont);

                const int m_final = static_cast<int>(n >> pc_depth);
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

                // Optional PRPS_PROOFNOTES (22 files byte-identical to prst -proof save)
                const char* notes_env = std::getenv("PRPS_PROOFNOTES");
                if (notes_env != nullptr && notes_env[0] != '\0') {
                    std::string note_dir(notes_env);
                    while (!note_dir.empty() && note_dir.back() == '/') note_dir.pop_back();
                    const std::string note_tag = note_dir + "/prst_" + std::to_string(cert_fp);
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
                    const auto write_giant_limbs = [&](const std::string& path, uint32_t type,
                                                       uint32_t index, const std::vector<uint32_t>& limbs) {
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
                    std::vector<uint32_t> p0_limbs, pn_limbs;
                    prps_fast::base2g_to_mpz(pts[0].data(), active, g, mp_tmp);
                    mpz_to_u32_limbs(mp_tmp, p0_limbs);
                    prps_fast::base2g_to_mpz(pts[static_cast<size_t>(proof_count)].data(), active, g, mp_tmp);
                    mpz_to_u32_limbs(mp_tmp, pn_limbs);
                    write_giant_limbs(note_tag + ".proof.0", 1u, 0u, p0_limbs);
                    write_giant_limbs(note_tag + ".proof." + std::to_string(proof_count), 1u,
                                      static_cast<uint32_t>(n), pn_limbs);
                    for (int lvl = 0; lvl < pc_depth; ++lvl) {
                        write_giant_limbs(note_tag + ".prod." + std::to_string(lvl), 3u,
                                          static_cast<uint32_t>(lvl), D_limbs[static_cast<size_t>(lvl)]);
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

            // ---- Final Fermat residue = x_n * a^(c-1) mod N ----
            mpz_t mp_r, mp_inv, mp_low;
            mpz_inits(mp_r, mp_inv, mp_low, nullptr);
            if (c == 1) {
                mpz_set(mp_r, mp_xn);
            } else {
                const uint64_t sq = check_witness * check_witness;
                const unsigned long n_mod = mpz_fdiv_ui(mp_n, static_cast<unsigned long>(sq));
                unsigned long t = 0;
                for (; t < static_cast<unsigned long>(sq); ++t) {
                    if ((n_mod * t + 1) % static_cast<unsigned long>(sq) == 0) break;
                }
                if (t >= static_cast<unsigned long>(sq)) {
                    mpz_clears(mp_r, mp_inv, mp_low, mp_tmp, mp_xn, nullptr);
                    destroy_pow2_graphs();
                    throw std::runtime_error("witness is not invertible modulo N");
                }
                mpz_mul_ui(mp_inv, mp_n, t);
                mpz_add_ui(mp_inv, mp_inv, 1ul);
                mpz_divexact_ui(mp_inv, mp_inv, static_cast<unsigned long>(sq));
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
                const bool reference_matches = (reference == 1) == result_is_one;
                verification_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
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
                const uint64_t sq = check_witness * check_witness;
                const unsigned long n_mod = mpz_fdiv_ui(mp_n, static_cast<unsigned long>(sq));
                unsigned long t = 0;
                for (; t < static_cast<unsigned long>(sq); ++t) {
                    if ((n_mod * t + 1) % static_cast<unsigned long>(sq) == 0) break;
                }
                if (t >= static_cast<unsigned long>(sq)) {
                    throw std::runtime_error("witness is not invertible modulo N");
                }
                mpz_mul_ui(mp_inv, mp_n, t);
                mpz_add_ui(mp_inv, mp_inv, 1);
                mpz_divexact_ui(mp_inv, mp_inv, static_cast<unsigned long>(sq));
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
    run_bench_gprps_full(4, 10, 2560, 1, 5, false);
    run_bench_gprps_full(4, 10, 2560, -1, 5, true);
    // --selftest is itself an explicit request for validation. Keep the
    // independent CPU oracle for these tiny regression cases only.
    const bool saved_verify_cpp_int = gpu_throttle_config().verify_cpp_int;
    gpu_throttle_config().verify_cpp_int = true;
    run_gprps_check(1, 2, 5, -1, 2);    // 31, prime (small fallback path)
    run_gprps_check(3, 2, 5, 1, 2);     // 97, prime (small fallback path)
    run_gprps_check(5, 2, 5, -1, 2);    // 159, composite (small fallback path)
    run_bench_gprps_full(1129, 2, 4096, -1, 5, false);
    run_bench_gprps_full(1129, 2, 4096, 1, 5, true);
    run_gprps_check(1889, 2, 1024, -1, 3);  // prime, fast base-2 path
    run_gprps_check(4787, 2, 4096, -1, 3);  // composite Riesel, fast base-2 path
    run_gprps_check(4789, 2, 4096, 1, 3);   // composite Proth, fast base-2 path
    gpu_throttle_config().verify_cpp_int = saved_verify_cpp_int;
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
    printf("%s\n","                           Version 2.7 CUDA by A.P. Dec 2026                           ");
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
        std::cout << "{\"format\":\"prime-seeker-engine-v1\",\"engine\":\"PRPS\",\"version\":\"2.7\"}\n";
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
                            argc == 4 ? parse_u64(argv[3]) : 2);
            return 0;
        }
        if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--check") {
            run_gprps_check(parse_u64(argv[2]), parse_u64(argv[3]), parse_u64(argv[4]),
                            std::stoi(argv[5]), argc == 7 ? parse_u64(argv[6]) : 2);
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
