// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS v1.2.1 — Prime Arithmetic Progression Search (1.0-Conv Sparse Trinomial GPU Fermat PRP & Built-in Prover)
// Supports Proth 50%, BLS N-1 Theorem 5 (33.3%), LLR / Morrison N+1 50%, BLS N+1 Theorem 19 (33.3%), and K-P (30.5%).
#include "console_utf8.hpp"
#include "paps_engine.cuh"
#include "paps_prover.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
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

constexpr const char* kPapsVersion = "1.2.1";
constexpr const char* kPapsDate = "2026-12";
constexpr char kCkptMagic[8] = {'P','A','P','S','0','0','0','1'};
constexpr uint32_t kCkptVersion = 1u;

volatile std::sig_atomic_t g_stop_requested = 0;

void paps_signal_handler(int) {
    g_stop_requested = 1;
}

#ifdef _WIN32
BOOL WINAPI paps_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop_requested = 1;
        return TRUE;
    }
    return FALSE;
}
#endif

void install_signal_handlers() {
    g_stop_requested = 0;
    std::signal(SIGINT, paps_signal_handler);
#ifdef _WIN32
    std::signal(SIGBREAK, paps_signal_handler);
    SetConsoleCtrlHandler(paps_console_ctrl_handler, TRUE);
#else
    std::signal(SIGTERM, paps_signal_handler);
#endif
}

std::string hex_u64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

uint64_t low64_cpp_int(const paps::cpp_int& x) {
    return static_cast<uint64_t>(x & paps::cpp_int(UINT64_MAX));
}

// ==================== ATOMIC SHA-256 CHECKPOINT (PAPS0001) ====================
struct PapsCheckpoint {
    uint64_t k1 = 0, k2 = 0;
    uint32_t n1 = 0, n2 = 0;
    int32_t s2 = 1, c = 1;
    uint32_t witness_a = 3;
    uint32_t stage = 1;
    uint32_t step_done = 0;
    uint32_t total_sq1 = 0;
    uint32_t total_sq2 = 0;
    int32_t g = 0;
    int32_t active = 0;
    int32_t b_limbs = 0;
    int32_t t_steps = 0;
    uint32_t has_z2 = 0;
    std::vector<int32_t> cur_digits;
    std::vector<int32_t> z2_digits;
};

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

bool save_paps_checkpoint(const std::string& path, const PapsCheckpoint& ck, std::string* err = nullptr) {
    std::vector<uint8_t> buf;
    const size_t payload_elems = ck.cur_digits.size() + (ck.has_z2 ? ck.z2_digits.size() : 0u);
    buf.reserve(128u + payload_elems * 4u + 32u);
    buf.insert(buf.end(), kCkptMagic, kCkptMagic + 8);
    append_u32_le(buf, kCkptVersion);
    append_u64_le(buf, ck.k1);
    append_u32_le(buf, ck.n1);
    append_u64_le(buf, ck.k2);
    append_u32_le(buf, ck.n2);
    append_u32_le(buf, static_cast<uint32_t>(ck.s2));
    append_u32_le(buf, static_cast<uint32_t>(ck.c));
    append_u32_le(buf, ck.witness_a);
    append_u32_le(buf, ck.stage);
    append_u32_le(buf, ck.step_done);
    append_u32_le(buf, ck.total_sq1);
    append_u32_le(buf, ck.total_sq2);
    append_u32_le(buf, static_cast<uint32_t>(ck.g));
    append_u32_le(buf, static_cast<uint32_t>(ck.active));
    append_u32_le(buf, static_cast<uint32_t>(ck.b_limbs));
    append_u32_le(buf, static_cast<uint32_t>(ck.t_steps));
    append_u32_le(buf, ck.has_z2);
    for (int32_t d : ck.cur_digits) append_u32_le(buf, static_cast<uint32_t>(d));
    if (ck.has_z2) {
        for (int32_t d : ck.z2_digits) append_u32_le(buf, static_cast<uint32_t>(d));
    }
    CheckpointSha256 sha;
    sha.update(buf.data(), buf.size());
    const auto digest = sha.final();
    buf.insert(buf.end(), digest.begin(), digest.end());
    return paps_io::write_file_atomic(path, buf.data(), buf.size(), err);
}

bool load_paps_checkpoint(const std::string& path, PapsCheckpoint& ck, std::string* err = nullptr) {
    std::vector<uint8_t> buf;
    if (!paps_io::read_file_bytes(path, buf)) { if (err) *err = "checkpoint file not found"; return false; }
    constexpr size_t kHdrSize = 8 + 4 + 8 + 4 + 8 + 4 + 4 * 12; // 84 bytes
    if (buf.size() < kHdrSize + 32u) { if (err) *err = "checkpoint truncated"; return false; }
    if (std::memcmp(buf.data(), kCkptMagic, 8) != 0) { if (err) *err = "bad checkpoint magic"; return false; }
    CheckpointSha256 sha;
    sha.update(buf.data(), buf.size() - 32u);
    const auto digest = sha.final();
    if (std::memcmp(digest.data(), buf.data() + buf.size() - 32u, 32u) != 0) {
        if (err) *err = "checkpoint SHA-256 mismatch";
        return false;
    }
    const uint8_t* p = buf.data() + 8;
    const uint32_t ver = read_u32_le(p); p += 4;
    if (ver != kCkptVersion) { if (err) *err = "unsupported checkpoint version"; return false; }
    ck.k1 = read_u64_le(p); p += 8;
    ck.n1 = read_u32_le(p); p += 4;
    ck.k2 = read_u64_le(p); p += 8;
    ck.n2 = read_u32_le(p); p += 4;
    ck.s2 = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.c  = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.witness_a = read_u32_le(p); p += 4;
    ck.stage     = read_u32_le(p); p += 4;
    ck.step_done = read_u32_le(p); p += 4;
    ck.total_sq1 = read_u32_le(p); p += 4;
    ck.total_sq2 = read_u32_le(p); p += 4;
    ck.g         = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.active    = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.b_limbs   = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.t_steps   = static_cast<int32_t>(read_u32_le(p)); p += 4;
    ck.has_z2    = read_u32_le(p); p += 4;
    if (ck.active <= 0 || ck.active > (1 << 22) || (ck.stage != 1u && ck.stage != 2u) || ck.has_z2 > 1u || ck.witness_a < 2u) {
        if (err) *err = "invalid checkpoint header fields";
        return false;
    }
    const size_t expect_elems = static_cast<size_t>(ck.active) * (ck.has_z2 ? 2u : 1u);
    if (buf.size() != kHdrSize + expect_elems * 4u + 32u) {
        if (err) *err = "checkpoint payload size mismatch";
        return false;
    }
    ck.cur_digits.resize(static_cast<size_t>(ck.active));
    for (int i = 0; i < ck.active; ++i) { ck.cur_digits[static_cast<size_t>(i)] = static_cast<int32_t>(read_u32_le(p)); p += 4; }
    if (ck.has_z2) {
        ck.z2_digits.resize(static_cast<size_t>(ck.active));
        for (int i = 0; i < ck.active; ++i) { ck.z2_digits[static_cast<size_t>(i)] = static_cast<int32_t>(read_u32_le(p)); p += 4; }
    } else {
        ck.z2_digits.clear();
    }
    return true;
}

void append_prp_log_fsync(const std::string& path_str, const std::string& line) {
    if (path_str.empty()) return;
    const std::filesystem::path p = paps_io::utf8_path(path_str);
    std::error_code ec;
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
#ifdef _WIN32
    HANDLE h = CreateFileW(p.wstring().c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        const std::string full = line + "\n";
        DWORD nw = 0;
        WriteFile(h, full.data(), static_cast<DWORD>(full.size()), &nw, nullptr);
        FlushFileBuffers(h);
        CloseHandle(h);
    }
#else
    const int fd = ::open(path_str.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        const std::string full = line + "\n";
        size_t wr = 0;
        while (wr < full.size()) {
            const ssize_t n = ::write(fd, full.data() + wr, full.size() - wr);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            wr += static_cast<size_t>(n);
        }
        (void)::fsync(fd);
        ::close(fd);
    }
#endif
}

// ==================== CORE GPU PRIMALITY / PROOF RUNNER ====================
struct RunOptions {
    uint32_t witness_a = 3u;
    bool witness_explicit = false;
    bool auto_proth_witness = true;
    bool prove_auto = true;
    bool allow_autotune = true;
    bool quiet = false;
    std::string ckpt_path;
    bool resume_ckpt = false;
    uint32_t ckpt_every_bits = 0u;   // 0 = time-based (--checkpoint-sec) only
    uint32_t ckpt_sec = 60u;
    uint32_t progress_every_bits = 250000u;
    uint32_t stop_after_bits = 0u;
    bool skip_small_div = false; // for selftest to force GPU execution even on composites with small factors!
    int force_g = 0;
    int force_fold_blk = 0;
};

struct CheckResult {
    bool interrupted = false;
    bool is_prp = false;
    bool is_proved_prime = false;
    bool is_composite = false;
    bool euler_minus_one = false;
    uint32_t witness_used = 3u;
    uint32_t lucas_P_used = 0u;
    std::string verdict;
    std::string detail;
    std::string res64;
    paps::cpp_int z1_val = 0;
    paps::cpp_int z2_val = 0;
    paps::cpp_int fermat_val = 0;
    double elapsed_sec = 0.0;
    double us_per_sq = 0.0;
    int g = 0, active = 0, len = 0, t_steps = 0;
};

void gpu_pow_u64(paps_gpu::PapsGpuEngine& eng,
                 const int32_t* base_dev, uint64_t exp_u64,
                 int32_t* dst_dev, int32_t* tmp_dev, cudaStream_t stream) {
    const size_t bytes = static_cast<size_t>(eng.plan.active) * sizeof(int32_t);
    if (exp_u64 == 1ULL) {
        if (dst_dev != base_dev)
            fast_redc::ck(cudaMemcpyAsync(dst_dev, base_dev, bytes, cudaMemcpyDeviceToDevice, stream), "pow1 cp");
        return;
    }
    eng.launch_cache_operand(base_dev, stream);
    fast_redc::ck(cudaMemcpyAsync(tmp_dev, base_dev, bytes, cudaMemcpyDeviceToDevice, stream), "pow init");
    const uint32_t top = paps::bitlen_u64(exp_u64) - 1u;
    for (int bit = static_cast<int>(top) - 1; bit >= 0; --bit) {
        eng.launch_square(tmp_dev, tmp_dev, stream);
        if ((exp_u64 >> bit) & 1ULL) {
            eng.launch_mul_cached(tmp_dev, tmp_dev, stream);
        }
    }
    if (dst_dev != tmp_dev)
        fast_redc::ck(cudaMemcpyAsync(dst_dev, tmp_dev, bytes, cudaMemcpyDeviceToDevice, stream), "pow out");
}

// Run 1.0-Conv GPU Lucas V-ladder (Q = 1, P >= 3) to compute V_{(N+1)/4} mod N for c = -1!
// Optimizations (Auditors #1 & #5):
//   - Compute mont(1) ONCE and derive mont(2), mont(P), mont(P^2-2) via O(L) scalar mul (0 repeated Newton!)
//   - Cache NTT of squared operand once per ladder bit -> reuses across mul + square (-20% NTT work!)
//   - Batched CUDA Graph (kLBatch=16) for pure doublings + checks g_stop_requested!
bool run_gpu_lucas_v_quarter_zero(
    paps_gpu::PapsGpuEngine& eng, const paps::cpp_int& N,
    uint32_t P, cudaStream_t stream, bool& interrupted) {
    interrupted = false;
    const paps::Trinomial& tr = eng.plan.tr;
    const uint32_t v2 = tr.v2_factor();
    if (v2 < 2u) return false;
    const paps::cpp_int R2 = tr.build_R();
    const size_t stride = static_cast<size_t>((eng.plan.active + 3) & ~3); // 16-byte aligned for int4 LDG/STG!
    const size_t bytes = stride * sizeof(int32_t);

    int32_t* d_buf = nullptr;
    fast_redc::ck(cudaMalloc(&d_buf, 5u * bytes), "lucas d_buf");
    int32_t* d_v0   = d_buf + 0 * stride;
    int32_t* d_v1   = d_buf + 1 * stride;
    int32_t* d_tmp  = d_buf + 2 * stride;
    int32_t* d_two  = d_buf + 3 * stride;
    int32_t* d_P    = d_buf + 4 * stride;

    try {
        // Compute mont(1) ONCE, derive mont(2), mont(P), mont(P^2 - 2) in O(L)!
        paps::cpp_int mont1 = paps_gpu::encode_small_to_mont_centered(1ULL, eng.plan, N);
        if (mont1 < 0) mont1 += N;
        auto scale_mont = [&](uint64_t k) -> paps::cpp_int {
            paps::cpp_int v = (mont1 * k) % N;
            if ((v << 1) > N) v -= N;
            return v;
        };
        std::vector<int32_t> h_two, h_P, h_v2;
        paps_gpu::cpp_int_to_balanced_limbs(scale_mont(2ULL), eng.plan.active, eng.plan.g, h_two);
        paps_gpu::cpp_int_to_balanced_limbs(scale_mont(P), eng.plan.active, eng.plan.g, h_P);
        const uint64_t p2m2 = static_cast<uint64_t>(P) * static_cast<uint64_t>(P) - 2ULL;
        paps_gpu::cpp_int_to_balanced_limbs(scale_mont(p2m2), eng.plan.active, eng.plan.g, h_v2);

        eng.upload_digits(h_two, d_two, stream);
        eng.upload_digits(h_P, d_P, stream);
        eng.upload_digits(h_P, d_v0, stream);
        eng.upload_digits(h_v2, d_v1, stream);

        // Step 1: Montgomery Q=1 ladder on bits of R2 (cache squared operand once per bit -> 4 half-NTTs instead of 5!)
        const unsigned top_bit = (R2 > 0) ? boost::multiprecision::msb(R2) : 0u;
        for (int bit = static_cast<int>(top_bit) - 1; bit >= 0; --bit) {
            if (g_stop_requested) { interrupted = true; cudaFree(d_buf); return false; }
            const bool b = boost::multiprecision::bit_test(R2, static_cast<unsigned>(bit));
            if (!b) {
                // Need V0*V1 - P and V0^2 - 2 -> cache NTT(V0) once!
                eng.launch_cache_operand(d_v0, stream);
                eng.launch_mul_cached(d_v1, d_tmp, stream, d_P);
                eng.launch_reduce_bound_inplace(d_tmp, stream);
                eng.launch_mul_cached(d_v0, d_v0, stream, d_two); // V0 * cached(V0) = V0^2 (saves 1 FWD NTT!)
                eng.launch_reduce_bound_inplace(d_v0, stream);
                fast_redc::ck(cudaMemcpyAsync(d_v1, d_tmp, bytes, cudaMemcpyDeviceToDevice, stream), "luc cp0");
            } else {
                // Need V0*V1 - P and V1^2 - 2 -> cache NTT(V1) once!
                eng.launch_cache_operand(d_v1, stream);
                eng.launch_mul_cached(d_v0, d_tmp, stream, d_P);
                eng.launch_reduce_bound_inplace(d_tmp, stream);
                eng.launch_mul_cached(d_v1, d_v1, stream, d_two);
                eng.launch_reduce_bound_inplace(d_v1, stream);
                fast_redc::ck(cudaMemcpyAsync(d_v0, d_tmp, bytes, cudaMemcpyDeviceToDevice, stream), "luc cp1");
            }
        }

        // Step 2: (v2 - 2) pure doublings V <- V^2 - 2 (mod N) using batched CUDA Graph!
        uint32_t rem_sq = v2 - 2u;
        constexpr uint32_t kLBatch = 16u;
        if (rem_sq >= kLBatch) {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "luc cap");
            for (uint32_t k = 0; k < kLBatch; ++k) {
                eng.launch_square(d_v0, d_v0, stream, d_two);
                eng.launch_reduce_bound_inplace(d_v0, stream);
            }
            fast_redc::ck(cudaStreamEndCapture(stream, &gr), "luc end");
            fast_redc::ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "luc inst");
            fast_redc::ck(cudaGraphUpload(ex, stream), "luc up");
            while (rem_sq >= kLBatch) {
                if (g_stop_requested) {
                    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr); cudaFree(d_buf);
                    interrupted = true; return false;
                }
                fast_redc::ck(cudaGraphLaunch(ex, stream), "luc launch");
                rem_sq -= kLBatch;
            }
            cudaGraphExecDestroy(ex);
            cudaGraphDestroy(gr);
        }
        while (rem_sq > 0u) {
            eng.launch_square(d_v0, d_v0, stream, d_two);
            eng.launch_reduce_bound_inplace(d_v0, stream);
            --rem_sq;
        }
        const paps::cpp_int V_final = eng.decode_mont_to_canonical(d_v0, N, stream);
        cudaFree(d_buf);
        return (V_final == 0);
    } catch (...) {
        cudaFree(d_buf);
        throw;
    }
}

CheckResult check_trinomial_gpu(const paps::Trinomial& tr_in, const RunOptions& opt, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    paps::Trinomial tr = tr_in;
    tr.canonicalize();
    CheckResult res{};

    // 1. Small prime divisibility guard (O(1))
    if (!opt.skip_small_div) {
        const uint64_t small_fac = paps::check_small_divisors(tr, 1000u);
        if (small_fac > 1ULL) {
            res.is_composite = true;
            res.verdict = "COMPOSITE(small-factor=" + std::to_string(small_fac) + ")";
            res.res64 = "0000000000000000";
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // 2. Select Fermat / Proth witness a (strictly >= 2, gcd(a, N) == 1!)
    uint32_t witness_a = opt.witness_a;
    if (witness_a < 2u) throw std::runtime_error("Fermat witness must be >= 2");
    int witness_jacobi = 0;
    const uint32_t n_bits = tr.exact_bits();
    if (tr.c == +1 && !opt.witness_explicit && opt.auto_proth_witness && opt.prove_auto) {
        uint64_t fac = 0;
        const uint32_t auto_a = paps::find_proth_witness(tr, &fac);
        if (fac > 1ULL && (n_bits > 32u || tr.to_cpp_int() > fac)) {
            res.is_composite = true;
            res.verdict = "COMPOSITE(jacobi-factor=" + std::to_string(fac) + ")";
            res.res64 = "0000000000000000";
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        if (auto_a >= 2u) {
            witness_a = auto_a;
            witness_jacobi = -1;
        }
    }
    if (witness_jacobi == 0) {
        uint64_t fac = 0;
        witness_jacobi = tr.jacobi_small(witness_a, &fac);
        if (fac > 1ULL && (n_bits > 32u || tr.to_cpp_int() > fac)) {
            res.is_composite = true;
            res.verdict = "COMPOSITE(witness-factor=" + std::to_string(fac) + ")";
            res.res64 = "0000000000000000";
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }
    res.witness_used = witness_a;

    // 3. Plan & initialize 1.0-Conv sparse trinomial GPU engine
    paps_gpu::PapsPlan plan;
    if (!paps_gpu::select_paps_plan(tr, plan, opt.force_g)) {
        throw std::runtime_error("Cannot build 1.0-Conv PAPS plan for: " + tr.to_string());
    }
    paps_gpu::PapsGpuEngine eng;
    eng.init(plan, opt.allow_autotune, true, opt.quiet, stream, opt.force_fold_blk);
    res.g = eng.plan.g; res.active = eng.plan.active; res.len = eng.plan.len; res.t_steps = eng.plan.t_steps;

    const paps::cpp_int N = tr.to_cpp_int();
    const uint32_t total_sq1 = (tr.c == +1)
        ? ((tr.k2 > 0ULL) ? (tr.n2 - 1u) : (tr.n1 - 1u))
        : ((tr.k2 > 0ULL) ? tr.n2 : tr.n1);
    const uint32_t total_sq2 = (tr.k2 > 0ULL) ? (tr.n1 - tr.n2) : 0u;
    const uint32_t total_all_sq = total_sq1 + total_sq2;

    const size_t aux_stride = static_cast<size_t>((eng.plan.active + 3) & ~3); // 16-byte aligned for int4 LDG/STG!
    const size_t dig_bytes = static_cast<size_t>(eng.plan.active) * sizeof(int32_t);
    int32_t* d_aux = nullptr;
    fast_redc::ck(cudaMalloc(&d_aux, 3u * aux_stride * sizeof(int32_t)), "paps aux");
    int32_t* d_z2  = d_aux + 0 * aux_stride;
    int32_t* d_tmp = d_aux + 1 * aux_stride;
    int32_t* d_y   = d_aux + 2 * aux_stride;

    cudaGraph_t gr_sq = nullptr;
    cudaGraphExec_t ex_sq = nullptr;
    cudaEvent_t ev_pace[2] = {nullptr, nullptr};

    auto cleanup_local = [&]() noexcept {
        if (ex_sq) cudaGraphExecDestroy(ex_sq);
        if (gr_sq) cudaGraphDestroy(gr_sq);
        if (ev_pace[0]) cudaEventDestroy(ev_pace[0]);
        if (ev_pace[1]) cudaEventDestroy(ev_pace[1]);
        if (d_aux) cudaFree(d_aux);
    };

    try {
        fast_redc::ck(cudaEventCreateWithFlags(&ev_pace[0], cudaEventDisableTiming), "ev0");
        fast_redc::ck(cudaEventCreateWithFlags(&ev_pace[1], cudaEventDisableTiming), "ev1");

        // 4. Resume from checkpoint OR initialize digits_i32 = mont(witness_a)
        uint32_t stage = 1u;
        uint32_t step_done = 0u;
        bool has_z2 = false;
        if (opt.resume_ckpt && !opt.ckpt_path.empty() && std::filesystem::exists(paps_io::utf8_path(opt.ckpt_path))) {
            PapsCheckpoint ck{};
            std::string cerr_msg;
            if (!load_paps_checkpoint(opt.ckpt_path, ck, &cerr_msg)) {
                throw std::runtime_error("Failed to load checkpoint " + opt.ckpt_path + ": " + cerr_msg);
            }
            if (ck.k1 != tr.k1 || ck.n1 != tr.n1 || ck.k2 != tr.k2 || ck.n2 != tr.n2 ||
                ck.s2 != tr.s2 || ck.c != tr.c || ck.g != eng.plan.g || ck.active != eng.plan.active ||
                ck.b_limbs != eng.plan.b_limbs || ck.t_steps != eng.plan.t_steps ||
                ck.total_sq1 != total_sq1 || ck.total_sq2 != total_sq2 ||
                ck.step_done > (ck.stage == 1u ? total_sq1 : total_sq2)) {
                throw std::runtime_error("Checkpoint parameters do not match target candidate/plan");
            }
            witness_a = ck.witness_a;
            res.witness_used = witness_a;
            // P0 FIX #5: Recompute witness_jacobi & verify gcd(witness_a, N) == 1 on resume!
            uint64_t fac = 0;
            witness_jacobi = tr.jacobi_small(witness_a, &fac);
            if (fac > 1ULL && (n_bits > 32u || N > fac)) {
                cleanup_local();
                res.is_composite = true;
                res.verdict = "COMPOSITE(resume-witness-factor=" + std::to_string(fac) + ")";
                res.res64 = "0000000000000000";
                res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }
            stage = ck.stage;
            step_done = ck.step_done;
            has_z2 = (ck.has_z2 != 0u);
            eng.upload_digits(ck.cur_digits, eng.digits_i32, stream);
            if (has_z2) eng.upload_digits(ck.z2_digits, d_z2, stream);
            fast_redc::ck(cudaStreamSynchronize(stream), "ckpt up sync");
            if (!opt.quiet) {
                std::cout << "Resumed checkpoint: stage=" << stage << ", step=" << step_done
                          << " (" << tr.to_string() << ", a=" << witness_a << ")\n";
            }
        } else {
            std::vector<int32_t> h_a;
            paps_gpu::cpp_int_to_balanced_limbs(paps_gpu::encode_small_to_mont_centered(witness_a, eng.plan, N), eng.plan.active, eng.plan.g, h_a);
            eng.upload_digits(h_a, eng.digits_i32, stream);
            fast_redc::ck(cudaStreamSynchronize(stream), "init up sync");
        }

        // Capture batched squaring graph (Auditor #4: scale kGBatch to 16/32/64 + cudaGraphUpload!)
        const uint32_t kGBatch = (eng.plan.len >= 524288) ? 16u : ((eng.plan.len >= 131072) ? 32u : 64u);
        fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "sq cap");
        for (uint32_t k = 0; k < kGBatch; ++k) {
            eng.launch_square(eng.digits_i32, eng.digits_i32, stream);
        }
        fast_redc::ck(cudaStreamEndCapture(stream, &gr_sq), "sq end");
        fast_redc::ck(cudaGraphInstantiate(&ex_sq, gr_sq, nullptr, nullptr, 0), "sq inst");
        fast_redc::ck(cudaGraphUpload(ex_sq, stream), "sq up");

        auto save_now = [&](uint32_t cur_stage, uint32_t cur_step, bool cur_has_z2) {
            if (opt.ckpt_path.empty()) return;
            PapsCheckpoint ck{};
            ck.k1 = tr.k1; ck.n1 = tr.n1; ck.k2 = tr.k2; ck.n2 = tr.n2;
            ck.s2 = tr.s2; ck.c = tr.c;
            ck.witness_a = witness_a;
            ck.stage = cur_stage;
            ck.step_done = cur_step;
            ck.total_sq1 = total_sq1;
            ck.total_sq2 = total_sq2;
            ck.g = eng.plan.g; ck.active = eng.plan.active;
            ck.b_limbs = eng.plan.b_limbs; ck.t_steps = eng.plan.t_steps;
            ck.has_z2 = cur_has_z2 ? 1u : 0u;
            eng.download_digits(eng.digits_i32, ck.cur_digits, stream);
            if (cur_has_z2) eng.download_digits(d_z2, ck.z2_digits, stream);
            std::string serr;
            if (!save_paps_checkpoint(opt.ckpt_path, ck, &serr)) {
                throw std::runtime_error("Failed to write checkpoint: " + serr);
            }
        };

        uint32_t global_sq_this_run = 0u;
        const auto sq_t0 = std::chrono::steady_clock::now();
        auto last_ckpt_tp = sq_t0;

        auto run_sq_loop = [&](uint32_t cur_stage, uint32_t target_sq, bool cur_has_z2) -> bool {
            uint64_t next_ckpt_b = (opt.ckpt_every_bits > 0u) ? (static_cast<uint64_t>(step_done) + opt.ckpt_every_bits) : UINT64_MAX;
            uint64_t next_prog_b = (opt.progress_every_bits > 0u) ? (static_cast<uint64_t>(step_done) + opt.progress_every_bits) : UINT64_MAX;
            int pace_slot = 0;
            bool ev_armed[2] = {false, false};
            const uint32_t kPaceChunk = (eng.sm_count >= 100) ? 1024u : 512u;
            uint32_t since_pace = 0u;

            while (step_done < target_sq) {
                if (g_stop_requested || (opt.stop_after_bits > 0u && global_sq_this_run >= opt.stop_after_bits)) {
                    fast_redc::ck(cudaStreamSynchronize(stream), "stop sync");
                    save_now(cur_stage, step_done, cur_has_z2);
                    return false;
                }
                const uint32_t rem = target_sq - step_done;
                const uint32_t until_stop = (opt.stop_after_bits > 0u) ? (opt.stop_after_bits - global_sq_this_run) : UINT32_MAX;
                const uint32_t max_take = std::min(rem, until_stop);
                if (max_take >= kGBatch) {
                    fast_redc::ck(cudaGraphLaunch(ex_sq, stream), "sq graph");
                    step_done += kGBatch;
                    global_sq_this_run += kGBatch;
                    since_pace += kGBatch;
                } else {
                    eng.launch_square(eng.digits_i32, eng.digits_i32, stream);
                    step_done += 1u;
                    global_sq_this_run += 1u;
                    since_pace += 1u;
                }
                if (since_pace >= kPaceChunk) {
                    since_pace = 0u;
                    fast_redc::ck(cudaEventRecord(ev_pace[pace_slot], stream), "pace rec");
                    ev_armed[pace_slot] = true;
                    pace_slot ^= 1;
                    if (ev_armed[pace_slot]) {
                        fast_redc::ck(cudaEventSynchronize(ev_pace[pace_slot]), "pace sync");
                    }
                    if (!opt.ckpt_path.empty() && opt.ckpt_sec > 0u) {
                        const auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double>(now - last_ckpt_tp).count() >= static_cast<double>(opt.ckpt_sec)) {
                            fast_redc::ck(cudaStreamSynchronize(stream), "ckpt sync");
                            save_now(cur_stage, step_done, cur_has_z2);
                            last_ckpt_tp = std::chrono::steady_clock::now();
                        }
                    }
                }
                if (!opt.ckpt_path.empty() && static_cast<uint64_t>(step_done) >= next_ckpt_b) {
                    fast_redc::ck(cudaStreamSynchronize(stream), "ckpt sync");
                    save_now(cur_stage, step_done, cur_has_z2);
                    next_ckpt_b = static_cast<uint64_t>(step_done) + opt.ckpt_every_bits;
                    last_ckpt_tp = std::chrono::steady_clock::now();
                }
                if (!opt.quiet && static_cast<uint64_t>(step_done) >= next_prog_b) {
                    fast_redc::ck(cudaStreamSynchronize(stream), "prog sync");
                    const uint32_t done_all = (cur_stage == 1u ? step_done : (total_sq1 + step_done));
                    const double pct = 100.0 * static_cast<double>(done_all) / std::max(1u, total_all_sq);
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - sq_t0).count();
                    const double us = (global_sq_this_run > 0u) ? (dt * 1e6 / global_sq_this_run) : 0.0;
                    std::cout << "  [PAPS] " << std::fixed << std::setprecision(1) << pct << "% ("
                              << done_all << "/" << total_all_sq << " sq, "
                              << std::setprecision(2) << us << " us/sq)\n" << std::flush;
                    next_prog_b = static_cast<uint64_t>(step_done) + opt.progress_every_bits;
                }
            }
            return true;
        };

        if (stage == 1u) {
            if (!run_sq_loop(1u, total_sq1, false)) {
                res.interrupted = true;
                res.verdict = "INTERRUPTED(checkpoint-saved)";
                cleanup_local();
                return res;
            }
            fast_redc::ck(cudaMemcpyAsync(d_y, eng.digits_i32, dig_bytes, cudaMemcpyDeviceToDevice, stream), "cp y");
            if (tr.k2 > 0ULL) {
                gpu_pow_u64(eng, d_y, tr.k2, d_z2, d_tmp, stream);
                has_z2 = true;
            }
            gpu_pow_u64(eng, d_y, tr.k1, eng.digits_i32, d_tmp, stream);
            stage = 2u;
            step_done = 0u;
        }

        if (stage == 2u && total_sq2 > 0u) {
            if (!run_sq_loop(2u, total_sq2, has_z2)) {
                res.interrupted = true;
                res.verdict = "INTERRUPTED(checkpoint-saved)";
                cleanup_local();
                return res;
            }
        }

        fast_redc::ck(cudaStreamSynchronize(stream), "final sq sync");
        const double sq_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - sq_t0).count();
        if (global_sq_this_run > 0u) res.us_per_sq = (sq_sec * 1e6) / static_cast<double>(global_sq_this_run);

        // 5. Evaluate Fermat PRP & Euler-Proth criterion
        bool fermat_prp = false;
        bool euler_m1 = false;
        bool euler_fail = false;

        if (tr.c == +1) {
            if (tr.s2 == +1) {
                if (tr.k2 > 0ULL) {
                    eng.launch_mul(eng.digits_i32, d_z2, d_tmp, stream);
                    res.z1_val = eng.decode_mont_to_canonical(d_tmp, N, stream);
                } else {
                    res.z1_val = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
                }
                const paps::cpp_int& H = res.z1_val;
                euler_m1 = (H == N - 1);
                const bool euler_p1 = (H == 1);
                if (euler_m1) {
                    fermat_prp = true;
                    res.fermat_val = 1;
                } else if (euler_p1) {
                    res.fermat_val = 1;
                    if (witness_jacobi == -1) { fermat_prp = false; euler_fail = true; }
                    else fermat_prp = true;
                } else {
                    if (tr.k2 > 0ULL) eng.launch_square(d_tmp, d_tmp, stream);
                    else eng.launch_square(eng.digits_i32, d_tmp, stream);
                    res.fermat_val = eng.decode_mont_to_canonical(d_tmp, N, stream);
                    fermat_prp = (res.fermat_val == 1);
                }
                res.res64 = hex_u64(low64_cpp_int(res.fermat_val));
            } else {
                res.z1_val = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
                res.z2_val = eng.decode_mont_to_canonical(d_z2, N, stream);
                euler_m1 = ((res.z1_val + res.z2_val) == N);
                const bool euler_p1 = (res.z1_val == res.z2_val);
                if (euler_m1) {
                    fermat_prp = true;
                    res.res64 = hex_u64(1ULL);
                } else if (euler_p1) {
                    if (witness_jacobi == -1) { fermat_prp = false; euler_fail = true; }
                    else fermat_prp = true;
                    res.res64 = hex_u64(1ULL);
                } else {
                    eng.launch_square(eng.digits_i32, d_tmp, stream);
                    const paps::cpp_int z1sq = eng.decode_mont_to_canonical(d_tmp, N, stream);
                    eng.launch_square(d_z2, d_tmp, stream);
                    const paps::cpp_int z2sq = eng.decode_mont_to_canonical(d_tmp, N, stream);
                    fermat_prp = (z1sq == z2sq);
                    CheckpointSha256 sha;
                    checkpoint_sha_u64(sha, low64_cpp_int(z1sq));
                    checkpoint_sha_u64(sha, low64_cpp_int(z2sq));
                    const auto dg = sha.final();
                    uint64_t h64 = 0;
                    for (int i = 0; i < 8; ++i) h64 = (h64 << 8) | dg[static_cast<size_t>(i)];
                    res.res64 = fermat_prp ? hex_u64(1ULL) : hex_u64(h64);
                }
            }
        } else {
            const uint64_t a2 = static_cast<uint64_t>(witness_a) * static_cast<uint64_t>(witness_a);
            if (tr.s2 == +1) {
                if (tr.k2 > 0ULL) {
                    eng.launch_mul(eng.digits_i32, d_z2, d_tmp, stream);
                    res.z1_val = eng.decode_mont_to_canonical(d_tmp, N, stream);
                } else {
                    res.z1_val = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
                }
                const paps::cpp_int target = paps::cpp_int(a2) % N;
                fermat_prp = (res.z1_val == target);
                res.res64 = hex_u64(low64_cpp_int(res.z1_val));
            } else {
                res.z1_val = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
                res.z2_val = eng.decode_mont_to_canonical(d_z2, N, stream);
                const paps::cpp_int rhs = (res.z2_val * a2) % N;
                fermat_prp = (res.z1_val == rhs);
                CheckpointSha256 sha;
                checkpoint_sha_u64(sha, low64_cpp_int(res.z1_val));
                checkpoint_sha_u64(sha, low64_cpp_int(rhs));
                const auto dg = sha.final();
                uint64_t h64 = 0;
                for (int i = 0; i < 8; ++i) h64 = (h64 << 8) | dg[static_cast<size_t>(i)];
                res.res64 = fermat_prp ? hex_u64(a2) : hex_u64(h64);
            }
        }

        res.is_prp = fermat_prp;
        res.euler_minus_one = euler_m1;

        // 6. Built-in Deterministic Proofs on PRP hit!
        if (!fermat_prp) {
            res.is_composite = true;
            res.verdict = euler_fail ? "COMPOSITE(Euler-failed)" : "COMPOSITE";
        } else if (!opt.prove_auto) {
            res.verdict = "PRP";
        } else if (tr.c == +1) {
            if (euler_m1) {
                const auto pv = paps::verify_proth_or_bls_n_minus_1(tr, witness_a, true);
                res.is_proved_prime = pv.proved;
                res.is_composite = pv.composite_found;
                if (pv.composite_found) res.is_prp = false; // P0 FIX #6!
                res.verdict = pv.label;
                res.detail = pv.detail;
            } else {
                uint64_t fac = 0;
                const uint32_t ap = paps::find_proth_witness(tr, &fac);
                if (fac > 1ULL && (n_bits > 32u || N > fac)) {
                    res.is_prp = false; res.is_composite = true;
                    res.verdict = "COMPOSITE(proth-witness-factor=" + std::to_string(fac) + ")";
                } else if (ap >= 2u) {
                    cleanup_local();
                    RunOptions opt2 = opt;
                    opt2.witness_a = ap;
                    opt2.witness_explicit = true;
                    opt2.ckpt_path.clear();
                    opt2.resume_ckpt = false;
                    return check_trinomial_gpu(tr, opt2, stream);
                } else {
                    res.verdict = "PRP";
                }
            }
        } else {
            // c == -1 (Riesel): run 1.0-Conv GPU Lucas V_{(N+1)/4} for LLR, BLS-N+1, AND NeedsKP (exports verified P for kppm.gp!)
            const auto reg = paps::classify_regime(tr);
            if (reg == paps::ProofRegime::Llr50 || reg == paps::ProofRegime::BlsNPlus1 || reg == paps::ProofRegime::NeedsKP) {
                uint64_t fac = 0;
                const uint32_t P = paps::find_llr_lucas_P(tr, &fac);
                if (fac > 1ULL && (n_bits > 32u || N > fac)) {
                    res.is_prp = false; res.is_composite = true;
                    res.verdict = "COMPOSITE(lucas-P-factor=" + std::to_string(fac) + ")";
                } else if (P >= 3u) {
                    res.lucas_P_used = P;
                    bool luc_int = false;
                    const bool v0 = run_gpu_lucas_v_quarter_zero(eng, N, P, stream, luc_int);
                    if (luc_int) {
                        res.interrupted = true;
                        res.verdict = "INTERRUPTED(during-lucas-proof)";
                        cleanup_local();
                        return res;
                    }
                    const auto pv = paps::verify_llr_or_bls_n_plus_1(tr, P, v0);
                    res.is_proved_prime = pv.proved;
                    res.is_composite = pv.composite_found;
                    if (pv.composite_found) res.is_prp = false;
                    res.verdict = pv.label;
                    res.detail = pv.detail;
                } else {
                    res.verdict = "PRP";
                    res.detail = "no Lucas P found up to 10000";
                }
            } else {
                res.verdict = "PRP";
            }
        }

        if (!opt.ckpt_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(paps_io::utf8_path(opt.ckpt_path), ec);
        }

        cleanup_local();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    } catch (...) {
        cleanup_local();
        throw;
    }
}

// ==================== COMPREHENSIVE SELFTEST ====================
bool run_selftest(cudaStream_t stream) {
    std::cout << "=== PAPS v" << kPapsVersion << " Comprehensive Self-Test ===\n";
    auto cpu_pow_mod = [](uint64_t a, const paps::cpp_int& exp, const paps::cpp_int& mod) -> paps::cpp_int {
        paps::cpp_int r = 1, b = a % mod;
        if (exp == 0) return r;
        const unsigned top = boost::multiprecision::msb(exp);
        for (int bit = static_cast<int>(top); bit >= 0; --bit) {
            r = (r * r) % mod;
            if (boost::multiprecision::bit_test(exp, static_cast<unsigned>(bit))) r = (r * b) % mod;
        }
        return r;
    };

    int passed = 0, total = 0;

    // Part 0: Verify fixed Newton reciprocal fast_div_mod_cpu against adversarial Auditor #6 counterexamples!
    {
        ++total;
        paps::Trinomial tr_adv;
        paps::Trinomial::parse("1*2^32867+4294967295*2^32804+1", tr_adv);
        const paps::cpp_int N_adv = tr_adv.to_cpp_int();
        const paps::cpp_int X_adv = paps::cpp_int(3) << 65630; // prec ~ 32768!
        const paps::cpp_int r_fast = paps_gpu::fast_div_mod_cpu(X_adv, N_adv, &tr_adv);
        const paps::cpp_int r_ref  = X_adv % N_adv;
        if (r_fast != r_ref) {
            std::cerr << "[FAIL] fast_div_mod_cpu adversarial Newton test mismatch!\n"; return false;
        }
        ++passed;
        std::cout << "  [PASS] fast_div_mod_cpu adversarial prec=32768 Newton contraction exact\n";
    }

    // Part 1: Bit-exact Fermat PRP & Residue verification across all 4 sign combos & t in {2, 3, 4}
    struct RefCase { const char* name; const char* expr; int expect_t; };
    const RefCase ref_cases[] = {
        {"(+,+) n2/n1=0.99 t=2", "17*2^600+13*2^594+1",   2},
        {"(-,+) n2/n1=0.99 t=2", "17*2^600-13*2^594+1",   2},
        {"(+,-) n2/n1=0.99 t=2", "17*2^600+13*2^594-1",   2},
        {"(-,-) n2/n1=0.99 t=2", "17*2^600-13*2^594-1",   2},
        {"(+,+) n2/n1=0.55 t=2", "23*2^600+37*2^330+1",   2},
        {"(-,+) n2/n1=0.55 t=2", "23*2^600-37*2^330+1",   2},
        {"(+,-) n2/n1=0.55 t=2", "23*2^600+37*2^330-1",   2},
        {"(-,-) n2/n1=0.55 t=2", "23*2^600-37*2^330-1",   2},
        {"(+,+) n2/n1=0.34 t=3", "29*2^600+41*2^206+1",   3},
        {"(-,+) n2/n1=0.34 t=3", "29*2^600-41*2^206+1",   3},
        {"(+,-) n2/n1=0.34 t=3", "29*2^600+41*2^206-1",   3},
        {"(-,-) n2/n1=0.34 t=3", "29*2^600-41*2^206-1",   3},
        {"(+,+) n2/n1=0.307 t=4","31*2^600+43*2^184+1",   4},
        {"(-,+) n2/n1=0.307 t=4","31*2^600-43*2^184+1",   4},
        {"(+,-) n2/n1=0.307 t=4","31*2^600+43*2^184-1",   4},
        {"(-,-) n2/n1=0.307 t=4","31*2^600-43*2^184-1",   4},
        {"large-u64-k (+,+)",    "18446744073709551557*2^600+18446744073709551533*2^350+1", 2},
        {"large-u64-k (-,-)",    "18446744073709551557*2^600-18446744073709551533*2^220-1", 3},
    };
    for (const auto& tc : ref_cases) {
        ++total;
        paps::Trinomial tr;
        if (!paps::Trinomial::parse(tc.expr, tr)) { std::cerr << "[FAIL] parse " << tc.expr << "\n"; return false; }
        RunOptions ro{};
        ro.witness_a = 5u; ro.witness_explicit = true; ro.auto_proth_witness = false;
        ro.prove_auto = false; ro.allow_autotune = false; ro.quiet = true; ro.skip_small_div = true;
        const auto r = check_trinomial_gpu(tr, ro, stream);
        const paps::cpp_int N = tr.to_cpp_int();
        bool exact_ok = false;
        if (r.verdict.rfind("COMPOSITE(witness-factor", 0) == 0) {
            exact_ok = (N % 5 == 0);
        } else if (tr.c == +1) {
            const paps::cpp_int ref_H = cpu_pow_mod(5ULL, (N - 1) >> 1, N);
            if (tr.s2 == +1) exact_ok = (r.z1_val == ref_H) && (r.fermat_val == (ref_H * ref_H) % N);
            else exact_ok = (r.z1_val == (ref_H * r.z2_val) % N);
        } else {
            const paps::cpp_int ref_P = cpu_pow_mod(5ULL, N + 1, N);
            if (tr.s2 == +1) exact_ok = (r.z1_val == ref_P);
            else exact_ok = (r.z1_val == (ref_P * r.z2_val) % N);
        }
        if (!exact_ok) {
            std::cerr << "[FAIL] bit-exact mismatch on " << tc.name << " (" << tc.expr << ") t=" << r.t_steps << "\n";
            return false;
        }
        ++passed;
        std::cout << "  [PASS] " << std::left << std::setw(24) << tc.name
                  << " t=" << r.t_steps << " g=" << r.g << " L=" << r.len << " res64=" << r.res64 << "\n";
    }

    // Part 2: All 4 Built-in Deterministic Proof Paths + K-P Classifier + Auditor #6 SparseRS s==0 Edge Cases!
    struct PrimeCase { const char* name; const char* expr; const char* expect_verdict; };
    const PrimeCase prime_cases[] = {
        {"Proth 50% (+,+) 600b",      "5*2^600+155*2^350+1",      "PROVED_PRIME(Proth)"},
        {"Proth 50% (-,+) 600b",      "3*2^600-23*2^350+1",       "PROVED_PRIME(Proth)"},
        {"BLS-N-1 33.3% (+,+) 600b",  "3*2^600+87*2^220+1",       "PROVED_PRIME(BLS-N-1)"},
        {"BLS-N-1 33.3% (-,+) 600b",  "5*2^600-43*2^220+1",       "PROVED_PRIME(BLS-N-1)"},
        {"BLS-N-1 s=0 edge (-,+)",    "2^129-11*2^64+1",          "PROVED_PRIME(BLS-N-1)"},
        {"BLS-N+1 s=0 edge (-,-)",    "2^129-47*2^64-1",          "PROVED_PRIME(BLS-N+1)"},
        {"BLS-N-1 s=0 edge2 (-,+)",   "9223372036854775809*2^64-67*2^63+1", "PROVED_PRIME(BLS-N-1)"},
        {"LLR 50% (+,-) 600b",        "9*2^600+77*2^350-1",       "PROVED_PRIME(LLR)"},
        {"LLR 50% (-,-) 600b",        "9*2^600-193*2^350-1",      "PROVED_PRIME(LLR)"},
        {"BLS-N+1 33.3% (+,-) 600b",  "5*2^600+97*2^220-1",       "PROVED_PRIME(BLS-N+1)"},
        {"BLS-N+1 33.3% (-,-) 600b",  "3*2^600-21*2^220-1",       "PROVED_PRIME(BLS-N+1)"},
        {"K-P 31.5% (+,+) 600b",      "3*2^600+91*2^190+1",       "PRP(needs-KP-proof)"},
        {"K-P 31.5% (-,-) 600b",      "15*2^600-75*2^190-1",      "PRP(needs-KP-proof)"},
        {"Med Proth 50% (+,+) 4096b", "5*2^4096+67*2^2200+1",     "PROVED_PRIME(Proth)"},
        {"Med BLS-N-1 (-,+) 4096b",   "13*2^4096-159*2^1450+1",   "PROVED_PRIME(BLS-N-1)"},
        {"Med LLR 50% (-,-) 4096b",   "5*2^4096-173*2^2200-1",    "PROVED_PRIME(LLR)"},
        {"Med BLS-N+1 (+,-) 4096b",   "89*2^4096+19*2^1450-1",    "PROVED_PRIME(BLS-N+1)"},
    };
    for (const auto& pc : prime_cases) {
        ++total;
        paps::Trinomial tr;
        if (!paps::Trinomial::parse(pc.expr, tr)) { std::cerr << "[FAIL] parse " << pc.expr << "\n"; return false; }
        RunOptions ro{};
        ro.prove_auto = true; ro.auto_proth_witness = true; ro.allow_autotune = false; ro.quiet = true;
        const auto r = check_trinomial_gpu(tr, ro, stream);
        if (r.verdict != pc.expect_verdict) {
            std::cerr << "[FAIL] " << pc.name << " (" << pc.expr << "): expected "
                      << pc.expect_verdict << ", got " << r.verdict << " (" << r.detail << ")\n";
            return false;
        }
        ++passed;
        std::cout << "  [PASS] " << std::left << std::setw(26) << pc.name
                  << " -> " << std::setw(22) << r.verdict << " (" << r.detail << ")\n";
    }

    // Part 3: Mid-candidate Checkpoint Save + Resume Bit-Exactness (including mismatched CLI witness resume!)
    {
        ++total;
        paps::Trinomial tr;
        paps::Trinomial::parse("13*2^4096-159*2^1450+1", tr);
        const std::string ck_file = "paps_selftest_ckpt.bin";
        { std::error_code ec; std::filesystem::remove(paps_io::utf8_path(ck_file), ec); }

        RunOptions ro_ref{};
        ro_ref.prove_auto = true; ro_ref.allow_autotune = false; ro_ref.quiet = true;
        const auto ref = check_trinomial_gpu(tr, ro_ref, stream);

        RunOptions ro_p1 = ro_ref;
        ro_p1.witness_a = 2u; ro_p1.witness_explicit = true; // (2/N) = +1 -> tests P0 #5 witness_jacobi recompute!
        ro_p1.ckpt_path = ck_file; ro_p1.resume_ckpt = true; ro_p1.stop_after_bits = 700u;
        const auto p1 = check_trinomial_gpu(tr, ro_p1, stream);
        if (!p1.interrupted) { std::cerr << "[FAIL] ckpt p1 did not interrupt\n"; return false; }

        RunOptions ro_p2 = ro_ref; // resume with auto witness (different CLI witness!)
        ro_p2.ckpt_path = ck_file; ro_p2.resume_ckpt = true; ro_p2.stop_after_bits = 1500u;
        const auto p2 = check_trinomial_gpu(tr, ro_p2, stream);
        if (!p2.interrupted) { std::cerr << "[FAIL] ckpt p2 did not interrupt\n"; return false; }

        RunOptions ro_p3 = ro_ref;
        ro_p3.ckpt_path = ck_file; ro_p3.resume_ckpt = true; ro_p3.stop_after_bits = 0u;
        const auto p3 = check_trinomial_gpu(tr, ro_p3, stream);
        if (p3.interrupted || p3.verdict != ref.verdict) {
            std::cerr << "[FAIL] ckpt resume mismatch! got=" << p3.verdict << "\n"; return false;
        }
        ++passed;
        std::cout << "  [PASS] Checkpoint 3-segment save/resume (Stage1+Stage2+witness recompute) -> " << p3.verdict << "\n";
    }

    // Part 4: Multi-block (nb >= 4, fold_blk=128) t >= 3 Decoupled Lookback Regression Suite
    // Catches cross-step DLB tag-bank aliasing (v1.2 bug where t >= 3 collided s=2 with s=0, s=3 with s=1)!
    {
        ++total;
        paps::Trinomial tr_mb3;
        if (!paps::Trinomial::parse("5*2^16384+2749*2^5800-1", tr_mb3)) {
            std::cerr << "[FAIL] parse multi-block t=3 prime\n"; return false;
        }
        RunOptions ro{};
        ro.prove_auto = true; ro.auto_proth_witness = true;
        ro.allow_autotune = false; ro.quiet = true; ro.force_fold_blk = 128;
        const auto r1 = check_trinomial_gpu(tr_mb3, ro, stream);
        const auto r2 = check_trinomial_gpu(tr_mb3, ro, stream);
        const int nb_final = (r1.active + 127) / 128;
        if (r1.t_steps != 3 || nb_final < 4 ||
            r1.verdict != "PROVED_PRIME(BLS-N+1)" || r2.verdict != "PROVED_PRIME(BLS-N+1)" ||
            r1.res64 != r2.res64) {
            std::cerr << "[FAIL] Multi-block t=3 prime regression: t=" << r1.t_steps
                      << " nb=" << nb_final << " r1=" << r1.verdict << "(" << r1.res64
                      << ") r2=" << r2.verdict << "(" << r2.res64 << ")\n";
            return false;
        }
        ++passed;
        std::cout << "  [PASS] Multi-block t=3 (nb=" << nb_final << ", fb=128) 5*2^16384+2749*2^5800-1 -> "
                  << r1.verdict << " x2 res64=" << r1.res64 << "\n";
    }
    {
        struct MbSquaringCase { const char* name; const char* expr; int expect_t; };
        const MbSquaringCase mb_cases[] = {
            {"Multi-block t=4 (+,+) 16384b", "31*2^16384+43*2^5050+1", 4},
            {"Multi-block t=4 (-,-) 16384b", "31*2^16384-43*2^5050-1", 4},
            {"Multi-block t=5 (+,+) 16384b", "31*2^16384+43*2^3900+1", 5},
        };
        constexpr int kSqSteps = 256;
        for (const auto& tc : mb_cases) {
            ++total;
            paps::Trinomial tr;
            if (!paps::Trinomial::parse(tc.expr, tr)) {
                std::cerr << "[FAIL] parse " << tc.expr << "\n"; return false;
            }
            paps_gpu::PapsPlan plan;
            if (!paps_gpu::select_paps_plan(tr, plan)) {
                std::cerr << "[FAIL] select_paps_plan " << tc.expr << "\n"; return false;
            }
            const int nb_final = (plan.active + 127) / 128;
            if (plan.t_steps != tc.expect_t || nb_final < 4) {
                std::cerr << "[FAIL] " << tc.name << ": expected t=" << tc.expect_t
                          << ", nb>=4; got t=" << plan.t_steps << ", nb=" << nb_final << "\n";
                return false;
            }
            paps_gpu::PapsGpuEngine eng;
            eng.init(plan, false, false, true, stream, 128);
            if (eng.fold_blk_limbs != 128) {
                std::cerr << "[FAIL] " << tc.name << ": fold_blk_limbs=" << eng.fold_blk_limbs << " != 128\n";
                return false;
            }
            const paps::cpp_int N = tr.to_cpp_int();
            std::vector<int32_t> h_init;
            paps_gpu::cpp_int_to_balanced_limbs(
                paps_gpu::encode_small_to_mont_centered(5ULL, eng.plan, N),
                eng.plan.active, eng.plan.g, h_init);
            // Reference CPU: 5^(2^kSqSteps) mod N
            paps::cpp_int ref = 5 % N;
            for (int k = 0; k < kSqSteps; ++k) ref = (ref * ref) % N;

            // Run twice on GPU (exercising multi-block DLB across kSqSteps iterations & determinism)
            for (int rep = 0; rep < 2; ++rep) {
                eng.upload_digits(h_init, eng.digits_i32, stream);
                for (int k = 0; k < kSqSteps; ++k) {
                    eng.launch_square(eng.digits_i32, eng.digits_i32, stream);
                }
                const paps::cpp_int got = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
                if (got != ref) {
                    std::cerr << "[FAIL] " << tc.name << " rep=" << rep
                              << " GPU vs CPU bit-exact mismatch! got64=" << hex_u64(low64_cpp_int(got))
                              << " ref64=" << hex_u64(low64_cpp_int(ref)) << "\n";
                    return false;
                }
            }
            ++passed;
            std::cout << "  [PASS] " << std::left << std::setw(30) << tc.name
                      << " t=" << plan.t_steps << " nb=" << nb_final
                      << " 256sq x2 == CPU exact chk64=" << hex_u64(low64_cpp_int(ref)) << "\n";
        }
    }

    std::cout << "=== PAPS Self-Test COMPLETE: " << passed << "/" << total << " PASSED ===\n";
    return (passed == total);
}

void print_help() {
    std::cout
        << "PAPS v" << kPapsVersion << " (" << kPapsDate << ") - 1.0-Conv Sparse Trinomial GPU Fermat PRP & Prover\n"
        << "Usage:\n"
        << "  PAPS --check \"<k1*2^n1+/-k2*2^n2+/-1>\" [options]\n"
        << "  PAPS -i <survivors.txt> [--out-prp primes.log] [options]\n"
        << "  PAPS --bench-square \"<expr>\" <iterations> [--force-g G]\n"
        << "  PAPS --selftest | --version | --help\n\n"
        << "Options:\n"
        << "  --witness W                Fermat base witness >= 2 (default: 3; auto-Jacobi for Proth)\n"
        << "  --auto-proth-witness       Auto-pick smallest prime a with Jacobi(a/N)=-1 for c=+1 (default: on)\n"
        << "  --no-auto-proth-witness    Disable automatic Proth witness selection\n"
        << "  --prove auto|off           Built-in Proth / BLS-N-1 / LLR / BLS-N+1 prover (default: auto)\n"
        << "  --checkpoint PATH          SHA-256 atomic checkpoint path (PAPS0001)\n"
        << "  --resume-checkpoint        Resume from existing checkpoint if present (supports batch fast-forward)\n"
        << "  --checkpoint-sec SEC       Periodic checkpoint interval in seconds (default: 60; 0=off)\n"
        << "  --checkpoint-every-bits N  Optional periodic checkpoint interval in squarings (default: 0)\n"
        << "  --progress-every-bits N    Progress report interval in squarings (default: 250000)\n"
        << "  --out-prp PATH             Immediate fsync log file for PRP / PROVED_PRIME hits\n"
        << "  --device ID                CUDA device index (default: 0)\n"
        << "  --no-autotune              Disable startup layout microbenchmark\n"
        << "  --force-g G                Force limb bit-width G (14..22)\n"
        << "  --quiet                    Minimal console output\n";
}

} // namespace

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    install_signal_handlers();

    std::string check_expr, input_path, out_prp_path, bench_expr;
    int bench_iters = 0, device_id = 0;
    bool do_selftest = false, do_version = false, do_help = false;
    RunOptions opt{};

    auto req = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string(flag) + " requires a value");
        return argv[++i];
    };
    auto req_u32 = [&](int& i, const char* flag) -> uint32_t {
        uint32_t v = 0;
        if (!paps_io::parse_u32_strict(req(i, flag), v)) throw std::runtime_error(std::string("Invalid integer for ") + flag);
        return v;
    };
    auto req_i32 = [&](int& i, const char* flag) -> int {
        int v = 0;
        if (!paps_io::parse_i32_strict(req(i, flag), v)) throw std::runtime_error(std::string("Invalid integer for ") + flag);
        return v;
    };

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") do_help = true;
            else if (a == "--version" || a == "-v") do_version = true;
            else if (a == "--selftest" || a == "--self-test") do_selftest = true;
            else if (a == "--check") check_expr = req(i, "--check");
            else if (a == "-i" || a == "--input") input_path = req(i, "--input");
            else if (a == "--out-prp") out_prp_path = req(i, "--out-prp");
            else if (a == "--witness") {
                opt.witness_a = req_u32(i, "--witness");
                if (opt.witness_a < 2u) throw std::runtime_error("--witness must be >= 2");
                opt.witness_explicit = true;
            }
            else if (a == "--auto-proth-witness") opt.auto_proth_witness = true;
            else if (a == "--no-auto-proth-witness") opt.auto_proth_witness = false;
            else if (a == "--prove") {
                const std::string m = req(i, "--prove");
                if (m == "auto" || m == "on") opt.prove_auto = true;
                else if (m == "off") opt.prove_auto = false;
                else throw std::runtime_error("--prove must be auto or off");
            }
            else if (a == "--checkpoint") opt.ckpt_path = req(i, "--checkpoint");
            else if (a == "--resume-checkpoint") opt.resume_ckpt = true;
            else if (a == "--checkpoint-sec") opt.ckpt_sec = req_u32(i, "--checkpoint-sec");
            else if (a == "--checkpoint-every-bits") opt.ckpt_every_bits = req_u32(i, "--checkpoint-every-bits");
            else if (a == "--progress-every-bits") opt.progress_every_bits = req_u32(i, "--progress-every-bits");
            else if (a == "--device") device_id = req_i32(i, "--device");
            else if (a == "--no-autotune") opt.allow_autotune = false;
            else if (a == "--force-g") {
                opt.force_g = req_i32(i, "--force-g");
                if (opt.force_g < 14 || opt.force_g > 22) throw std::runtime_error("--force-g must be in [14, 22]");
            }
            else if (a == "--quiet") opt.quiet = true;
            else if (a == "--bench-square") {
                bench_expr = req(i, "--bench-square");
                bench_iters = req_i32(i, "--bench-square iters");
            }
            else throw std::runtime_error("Unknown option: " + a);
        }

        if (do_version) {
            std::cout << "PAPS " << kPapsVersion << " (" << kPapsDate << ") CUDA 1.0-Conv Sparse Trinomial PRP & Prover\n";
            return 0;
        }
        if (do_help || (check_expr.empty() && input_path.empty() && bench_expr.empty() && !do_selftest)) {
            print_help();
            return 0;
        }

        fast_redc::ck(cudaSetDevice(device_id), "cudaSetDevice");
        cudaDeviceProp prop{};
        fast_redc::ck(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
        cudaStream_t stream = nullptr;
        fast_redc::ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

        if (!opt.quiet) {
            std::cout << "PAPS v" << kPapsVersion << " | GPU: " << prop.name
                      << " (cc " << prop.major << "." << prop.minor << ", " << prop.multiProcessorCount << " SMs)\n";
        }

        if (do_selftest) {
            const bool ok = run_selftest(stream);
            cudaStreamDestroy(stream);
            return ok ? 0 : 1;
        }

        if (!bench_expr.empty()) {
            paps::Trinomial tr;
            std::string perr;
            if (!paps::Trinomial::parse(bench_expr, tr, &perr))
                throw std::runtime_error("Parse error: " + perr);
            paps_gpu::PapsPlan plan;
            if (!paps_gpu::select_paps_plan(tr, plan, opt.force_g))
                throw std::runtime_error("Cannot select PAPS plan");
            paps_gpu::PapsGpuEngine eng;
            eng.init(plan, opt.allow_autotune, true, opt.quiet, stream);
            const paps::cpp_int N = tr.to_cpp_int();
            std::vector<int32_t> h_a;
            paps_gpu::cpp_int_to_balanced_limbs(paps_gpu::encode_small_to_mont_centered(3ULL, eng.plan, N), eng.plan.active, eng.plan.g, h_a);
            eng.upload_digits(h_a, eng.digits_i32, stream);
            fast_redc::ck(cudaStreamSynchronize(stream), "bench init");

            const int kGB = std::min(bench_iters, (eng.plan.len >= 524288) ? 16 : 32);
            cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "b cap");
            for (int k = 0; k < kGB; ++k) eng.launch_square(eng.digits_i32, eng.digits_i32, stream);
            fast_redc::ck(cudaStreamEndCapture(stream, &gr), "b end");
            fast_redc::ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "b inst");
            fast_redc::ck(cudaGraphUpload(ex, stream), "b up");

            // >= 200 ms P0 thermal/clock warmup before timed run!
            const auto wt0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count() < 200.0) {
                for (int w = 0; w < 8; ++w) fast_redc::ck(cudaGraphLaunch(ex, stream), "b warm");
                fast_redc::ck(cudaStreamSynchronize(stream), "b wsync");
            }

            eng.upload_digits(h_a, eng.digits_i32, stream);
            fast_redc::ck(cudaStreamSynchronize(stream), "b reinit");

            cudaEvent_t e0, e1;
            fast_redc::ck(cudaEventCreate(&e0), "e0");
            fast_redc::ck(cudaEventCreate(&e1), "e1");
            const int n_graphs = std::max(1, bench_iters / std::max(1, kGB));
            const int actual_iters = n_graphs * kGB;
            fast_redc::ck(cudaEventRecord(e0, stream), "e0 rec");
            for (int g = 0; g < n_graphs; ++g) fast_redc::ck(cudaGraphLaunch(ex, stream), "b run");
            fast_redc::ck(cudaEventRecord(e1, stream), "e1 rec");
            fast_redc::ck(cudaEventSynchronize(e1), "e1 sync");
            float ms = 0.0f;
            fast_redc::ck(cudaEventElapsedTime(&ms, e0, e1), "b elap");
            const double us_per_sq = (static_cast<double>(ms) * 1000.0) / static_cast<double>(actual_iters);
            const paps::cpp_int fin = eng.decode_mont_to_canonical(eng.digits_i32, N, stream);
            std::cout << "BENCH_SQUARE expr=" << tr.to_string()
                      << " bits=" << tr.exact_bits() << " digits=" << tr.approx_digits()
                      << " g=" << eng.plan.g << " active=" << eng.plan.active << " L=" << eng.plan.len
                      << " (om=" << eng.plan.outer_m << ",s=" << eng.plan.pow2_log << ")"
                      << " t=" << eng.plan.t_steps << " b=" << eng.plan.b_limbs
                      << " layout=t" << eng.ntt.tile_log << "/b" << eng.fold_blk_limbs << "/o" << (eng.ntt.tile_occ3 ? 3 : 2)
                      << " dlb=" << PAPS_OPT_DLB_RESOLVE
                      << " iters=" << actual_iters
                      << " total_ms=" << std::fixed << std::setprecision(3) << ms
                      << " us_per_sq=" << std::setprecision(3) << us_per_sq
                      << " chk64=" << hex_u64(low64_cpp_int(fin)) << "\n";
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
            cudaStreamDestroy(stream);
            return 0;
        }

        if (!check_expr.empty()) {
            paps::Trinomial tr;
            std::string perr;
            if (!paps::Trinomial::parse(check_expr, tr, &perr))
                throw std::runtime_error("Parse error: " + perr);
            const auto r = check_trinomial_gpu(tr, opt, stream);
            cudaStreamDestroy(stream);
            if (r.interrupted) {
                std::cout << "INTERRUPTED " << tr.to_string() << " checkpoint saved.\n";
                return 130;
            }
            std::ostringstream line;
            line << tr.to_string() << " | digits=" << tr.approx_digits() << " bits=" << tr.exact_bits()
                 << " | " << r.verdict << " | a=" << r.witness_used
                 << " res64=" << r.res64
                 << " | t=" << r.t_steps << " g=" << r.g << " L=" << r.len
                 << " | " << std::fixed << std::setprecision(3) << r.elapsed_sec << "s ("
                 << std::setprecision(2) << r.us_per_sq << " us/sq)";
            if (!r.detail.empty()) line << " | " << r.detail;
            if (!tr.meta.empty()) line << " | " << tr.meta;
            std::cout << line.str() << "\n";
            if ((r.is_prp || r.is_proved_prime) && !out_prp_path.empty()) {
                append_prp_log_fsync(out_prp_path, line.str());
            }
            return 0;
        }

        // Batch queue mode (-i / --input) with P1 checkpoint fast-forward resume!
        std::ifstream in(paps_io::utf8_path(input_path));
        if (!in) throw std::runtime_error("Cannot open input file: " + input_path);
        bool waiting_for_ckpt_target = false;
        PapsCheckpoint batch_ck{};
        if (opt.resume_ckpt && !opt.ckpt_path.empty() && std::filesystem::exists(paps_io::utf8_path(opt.ckpt_path))) {
            std::string cerr_msg;
            if (load_paps_checkpoint(opt.ckpt_path, batch_ck, &cerr_msg)) {
                waiting_for_ckpt_target = true;
            } else {
                throw std::runtime_error("Corrupt batch checkpoint " + opt.ckpt_path + ": " + cerr_msg);
            }
        }

        std::string raw;
        uint64_t tested = 0, skipped = 0, prps = 0, proved = 0;
        while (std::getline(in, raw)) {
            if (g_stop_requested) { cudaStreamDestroy(stream); return 130; }
            paps::Trinomial tr;
            std::string perr;
            if (!paps::Trinomial::parse(raw, tr, &perr)) {
                if (perr != "empty or comment line" && !opt.quiet)
                    std::cerr << "[WARN] skipping unparseable line: " << perr << "\n";
                continue;
            }
            if (waiting_for_ckpt_target) {
                if (tr.k1 == batch_ck.k1 && tr.n1 == batch_ck.n1 && tr.k2 == batch_ck.k2 &&
                    tr.n2 == batch_ck.n2 && tr.s2 == batch_ck.s2 && tr.c == batch_ck.c) {
                    waiting_for_ckpt_target = false;
                    if (!opt.quiet && skipped > 0)
                        std::cout << "Fast-forwarded " << skipped << " completed candidates to checkpoint target.\n";
                } else {
                    ++skipped;
                    continue;
                }
            }
            ++tested;
            const auto r = check_trinomial_gpu(tr, opt, stream);
            opt.resume_ckpt = false; // only resume once!
            if (r.interrupted) { cudaStreamDestroy(stream); return 130; }
            std::ostringstream line;
            line << "[" << tested << "] " << tr.to_string()
                 << " | digits=" << tr.approx_digits()
                 << " | " << r.verdict << " | a=" << r.witness_used
                 << " res64=" << r.res64
                 << " | " << std::fixed << std::setprecision(3) << r.elapsed_sec << "s ("
                 << std::setprecision(2) << r.us_per_sq << " us/sq)";
            if (!r.detail.empty()) line << " | " << r.detail;
            if (!tr.meta.empty()) line << " | " << tr.meta;
            std::cout << line.str() << "\n" << std::flush;
            if (r.is_prp || r.is_proved_prime) {
                ++prps;
                if (r.is_proved_prime) ++proved;
                if (!out_prp_path.empty()) append_prp_log_fsync(out_prp_path, line.str());
            }
        }
        std::cout << "BATCH COMPLETE: tested=" << tested << " skipped=" << skipped
                  << " prp=" << prps << " proved=" << proved << "\n";
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "PAPS ERROR: " << ex.what() << "\n";
        return 1;
    }
}
