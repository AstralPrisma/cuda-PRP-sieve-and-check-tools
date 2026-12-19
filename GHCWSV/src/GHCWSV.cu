// SPDX-License-Identifier: GPL-2.0-or-later
// GHCWSV v1.7 CUDA, Copyright (C) 2026 AstralPrisma (A.P.).
// Infrastructure derived from GNCWSV / GPRSV and GPL mtsieve (Mark Rodenkirch).
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "Shell32.lib")
#include <intrin.h>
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
#else
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#endif
#include "sha256.hpp"
#include "ghcw_model.hpp"
#include "console_utf8.hpp"
#include "work_batching.hpp"

// Round 1/2 micro-optimization feature toggles (for bundling + Leave-One-Out ablation)
#ifndef GHCWSV_OPT_COMPACT
#define GHCWSV_OPT_COMPACT 1
#endif
#ifndef GHCWSV_OPT_PARTIAL
#define GHCWSV_OPT_PARTIAL 1
#endif
#ifndef GHCWSV_OPT_B2_SHIFT
#define GHCWSV_OPT_B2_SHIFT 1
#endif
#ifndef GHCWSV_OPT_B2_ILP2
#define GHCWSV_OPT_B2_ILP2 1
#endif
#ifndef GHCWSV_OPT_SMEM_GAPS
#define GHCWSV_OPT_SMEM_GAPS 16
#endif
#ifndef GHCWSV_OPT_MULTITILE
#define GHCWSV_OPT_MULTITILE 1
#endif
#ifndef GHCWSV_OPT_DUAL_STREAM
#define GHCWSV_OPT_DUAL_STREAM 1
#endif

namespace ghcw_sieve {
constexpr const char* APP_VERSION = "1.8";
constexpr const char* BUILD_ID = "20261219-compact-partial-shiftb2-ilp2";
constexpr uint64_t PMAX_MAX = (UINT64_C(1) << 62) - 1ULL;
constexpr size_t MAX_CANDIDATES = 10000000;
constexpr size_t MAX_SNAPSHOT_BYTES = 320 * 1024 * 1024;
constexpr uint32_t PLUS = 1u, MINUS = 2u;
constexpr uint32_t MAX_GPU_HITS = 262144u;
constexpr uint32_t MAX_GPU_HITS_GROW_CAP = 4194304u;
constexpr uint32_t TILE_SIZE = 1024u;
constexpr uint32_t V1_TILE = 512u;
constexpr uint32_t PART_TILE = 256u;
constexpr uint32_t SMEM_GAPS = static_cast<uint32_t>(GHCWSV_OPT_SMEM_GAPS);

static std::atomic<std::sig_atomic_t> g_interrupted{0};
static void handle_interrupt(int) { g_interrupted.store(1, std::memory_order_relaxed); }
#ifdef _WIN32
static BOOL WINAPI console_handler(DWORD kind) {
    if (kind == CTRL_C_EVENT || kind == CTRL_BREAK_EVENT || kind == CTRL_CLOSE_EVENT) {
        g_interrupted.store(1, std::memory_order_relaxed);
        return TRUE;
    }
    return FALSE;
}
#endif
[[noreturn]] static void fail(const std::string& s) { throw std::runtime_error(s); }
static void cuda_check(cudaError_t e, const char* text) {
    if (e != cudaSuccess) fail(std::string(text) + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(expr) cuda_check((expr), #expr)
enum class PrimeMode { Auto, PrimeSieve, Segmented, MillerRabin };
#include "prime_pipeline.hpp"
#include "mont64.cuh"

// ------------------------- Exact Division-Free Helpers & Extended Euclid -------------------------

__host__ __device__ uint64_t inverse_exponent(uint64_t b, uint64_t modulus) {
    uint64_t r = modulus, nr = b % modulus;
    int64_t t = 0, nt = 1;
    while (nr) {
        uint64_t q = r / nr, rr = r - q * nr;
        int64_t tt = t - static_cast<int64_t>(q) * nt;
        r = nr; nr = rr; t = nt; nt = tt;
    }
    if (r != 1ULL) return 0ULL;
    if (t < 0) t += static_cast<int64_t>(modulus);
    return static_cast<uint64_t>(t);
}

__host__ __device__ uint64_t power_capped(uint64_t a, uint64_t e, uint64_t cap) {
    uint64_t r = 1ULL;
    while (e) {
        if (e & 1ULL) {
            if (a > cap || r > cap / a) return cap + 1ULL;
            r *= a;
        }
        e >>= 1;
        if (e) {
            if (a > cap || a > cap / a) a = cap + 1ULL;
            else a *= a;
        }
    }
    return r;
}

__host__ bool term_equals_prime_host(uint32_t b, uint32_t n, int c, uint64_t p) {
    uint64_t want = (c == 1) ? (p - 1ULL) : (p + 1ULL);
    uint64_t x = power_capped(b, n, want), y = power_capped(n, b, want);
    return x <= want && y <= want && x <= want / y && x * y == want;
}

// Zero-division device self-prime check (0 CALL, 0 MUFU, exact for all b, n >= 2 and p < 2^62).
__device__ __forceinline__ bool d_term_equals_prime_nodiv(uint32_t b, uint32_t n, int c, uint64_t p) {
    if (b >= 62u || n >= 62u) return false;
    const uint64_t want = (c == 1) ? (p - 1ULL) : (p + 1ULL);
    uint64_t x = 1ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        if (__umul64hi(x, static_cast<uint64_t>(b)) != 0ULL) return false;
        x *= static_cast<uint64_t>(b);
        if (x > want) return false;
    }
    uint64_t y = 1ULL;
    for (uint32_t i = 0u; i < b; ++i) {
        if (__umul64hi(y, static_cast<uint64_t>(n)) != 0ULL) return false;
        y *= static_cast<uint64_t>(n);
        if (y > want) return false;
    }
    if (__umul64hi(x, y) != 0ULL) return false;
    return (x * y) == want;
}

__device__ __forceinline__ uint64_t d_gcd64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

// ------------------------- Compact GPU Hit Buffer & Prepared Prime Structs -------------------------

struct GhcwHit {
    uint32_t gi;
    uint32_t sign_bit;
    uint64_t p;
};

struct alignas(16) PrepV1 {
    uint64_t p;
    uint64_t ninv;
    uint64_t rmod;
    uint64_t step_m;
};

struct alignas(16) PrepPart {
    uint64_t p;
    uint64_t ninv;
    uint64_t rmod;
    uint64_t step_m;
    uint64_t r_inv_vm1;
    uint32_t v;
    uint32_t pad;
};

struct alignas(16) PrepB2 {
    uint64_t p;
    uint32_t r31;
    uint32_t S;
};

__device__ __noinline__ void record_ghcw_hit_buf(
    uint32_t b, uint32_t n_val, uint64_t p, uint32_t gi,
    uint32_t sign_mask, bool hit_plus, bool hit_minus,
    const uint32_t* __restrict__ alive,
    GhcwHit* __restrict__ hits, uint32_t* __restrict__ hit_count) {
    const uint32_t cur_mask = __ldg(alive + gi) & sign_mask;
    const uint32_t hit_cap = __ldg(hit_count + 1);
    if ((cur_mask & PLUS) && hit_plus && !d_term_equals_prime_nodiv(b, n_val, 1, p)) {
        const uint32_t pos = atomicAdd(hit_count, 1u);
        if (pos < hit_cap) hits[pos] = {gi, PLUS, p};
    }
    if ((cur_mask & MINUS) && hit_minus && !d_term_equals_prime_nodiv(b, n_val, -1, p)) {
        const uint32_t pos = atomicAdd(hit_count, 1u);
        if (pos < hit_cap) hits[pos] = {gi, MINUS, p};
    }
}

__device__ __forceinline__ uint32_t warp_alloc(bool pred, uint32_t* counter) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t leader = __ffs(mask) - 1u;
    uint32_t base = 0u;
    if (mask && lane == leader) {
        base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    return base + rank;
}

// ------------------------- Dedicated b=2 Mod-8 Classify + 3-IMAD Shift-Barrett -------------------------

__global__ __launch_bounds__(128, 4) void prepare_b2_primes_kernel(
    const uint64_t* __restrict__ primes, uint32_t count,
    uint32_t sign_mask, bool has_even, bool has_odd, bool even_has_minus,
    PrepB2* __restrict__ q_even, uint32_t* __restrict__ n_even,
    PrepB2* __restrict__ q_odd, uint32_t* __restrict__ n_odd) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    bool ok = (pi < count);
    uint64_t p = ok ? __ldg(primes + pi) : 0ULL;
    if (p <= 2ULL) ok = false;

    bool go_even = false;
    bool go_odd = false;
    uint32_t r31 = 0u, S = 0u;
    if (ok) {
        const uint32_t m8 = static_cast<uint32_t>(p & 7ULL);
        if (has_even && ((sign_mask & PLUS) || even_has_minus)) {
            go_even = even_has_minus || (m8 == 1u) || (m8 == 5u);
        }
        if (has_odd) {
            if ((sign_mask & PLUS) && (m8 == 1u || m8 == 3u)) go_odd = true;
            if ((sign_mask & MINUS) && (m8 == 1u || m8 == 7u)) go_odd = true;
        }
        if (go_even || go_odd) {
            int s;
            const uint64_t x2 = newton64_x2(p, s);
            r31 = newton_r31_exact(p, x2, s);
            S = 64u - static_cast<uint32_t>(s);
        }
    }
    const uint32_t pe = warp_alloc(go_even, n_even);
    if (go_even) q_even[pe] = {p, r31, S};
    const uint32_t po = warp_alloc(go_odd, n_odd);
    if (go_odd) q_odd[po] = {p, r31, S};
}

template <bool HighP, bool CheckPlus, bool CheckMinus>
__global__ __launch_bounds__(128, 6) void sieve_b2_shift_kernel(
    const PrepB2* __restrict__ prep, const uint32_t* __restrict__ d_np,
    const uint32_t* __restrict__ sub_ns, const uint32_t* __restrict__ sub_gi, uint32_t nc,
    uint32_t sign_mask,
    const uint32_t* __restrict__ alive, GhcwHit* __restrict__ hits, uint32_t* __restrict__ hit_count) {
    const uint32_t np = *d_np;
#if GHCWSV_OPT_B2_ILP2
    if constexpr (HighP) {
        const uint32_t blk_base = blockIdx.x * 256u;
        if (blk_base >= np) return;
        const uint32_t pi0 = blk_base + threadIdx.x;
        const uint32_t pi1 = pi0 + 128u;
        const uint32_t num_slices = gridDim.y;
        const uint32_t slice_id = blockIdx.y;
        const uint32_t total_tiles = (nc + TILE_SIZE - 1u) / TILE_SIZE;
        const uint32_t tiles_per_slice = (total_tiles + num_slices - 1u) / num_slices;
        const uint32_t t_lo = slice_id * tiles_per_slice;
        const uint32_t t_hi = (t_lo + tiles_per_slice < total_tiles) ? (t_lo + tiles_per_slice) : total_tiles;
        if (t_lo >= total_tiles) return;
        const uint32_t slice_hi = (t_hi * TILE_SIZE < nc) ? (t_hi * TILE_SIZE) : nc;

        __shared__ uint32_t sh_ns[TILE_SIZE];

        const bool act0 = (pi0 < np);
        const bool act1 = (pi1 < np);
        uint64_t p0 = 0ULL, val0 = 0ULL, p1 = 0ULL, val1 = 0ULL;
        uint32_t r31_0 = 0u, S0 = 0u, maxg0 = 31u;
        uint32_t r31_1 = 0u, S1 = 0u, maxg1 = 31u;
        const uint32_t n_start = __ldg(sub_ns + (slice_hi - 1u));
        uint32_t prev_n = n_start;

        if (act0) {
            const PrepB2 pp0 = prep[pi0];
            p0 = pp0.p; r31_0 = pp0.r31; S0 = pp0.S;
            maxg0 = (S0 > 32u) ? 31u : (S0 - 1u);
            const uint64_t ni = d_mont64_ninv(p0);
            int s; const uint64_t x2 = newton64_x2(p0, s);
            const uint64_t rmod = newton64_to_mont(1ULL, p0, x2, s);
            const uint64_t inv2_m = newton64_to_mont((p0 + 1ULL) >> 1, p0, x2, s);
            val0 = mm64_red(gh_pow_mont<false>(inv2_m, static_cast<uint64_t>(n_start), rmod, p0, ni), p0, ni);
        }
        if (act1) {
            const PrepB2 pp1 = prep[pi1];
            p1 = pp1.p; r31_1 = pp1.r31; S1 = pp1.S;
            maxg1 = (S1 > 32u) ? 31u : (S1 - 1u);
            const uint64_t ni = d_mont64_ninv(p1);
            int s; const uint64_t x2 = newton64_x2(p1, s);
            const uint64_t rmod = newton64_to_mont(1ULL, p1, x2, s);
            const uint64_t inv2_m = newton64_to_mont((p1 + 1ULL) >> 1, p1, x2, s);
            val1 = mm64_red(gh_pow_mont<false>(inv2_m, static_cast<uint64_t>(n_start), rmod, p1, ni), p1, ni);
        }

        auto step_b2 = [](uint64_t v, uint32_t g, uint32_t S, uint32_t maxg, uint32_t r31, uint64_t p) -> uint64_t {
            if (g <= maxg) return shift_barrett_step(v, g, S, r31, p);
            while (g > maxg) { v = shift_barrett_step(v, maxg, S, r31, p); g -= maxg; }
            return shift_barrett_step(v, g, S, r31, p);
        };

        for (uint32_t tile_idx = t_hi; tile_idx-- > t_lo;) {
            const uint32_t base_idx = tile_idx * TILE_SIZE;
            const uint32_t tile_n = (nc - base_idx < TILE_SIZE) ? (nc - base_idx) : TILE_SIZE;
            for (uint32_t k = threadIdx.x; k < tile_n; k += 128u) {
                sh_ns[k] = __ldg(sub_ns + base_idx + k);
            }
            __syncthreads();

            if (act0 && act1) {
                int k = static_cast<int>(tile_n) - 1;
                if (tile_idx + 1u == t_hi) {
                    const uint32_t n32 = sh_ns[k];
                    const uint64_t target = static_cast<uint64_t>(n32) * static_cast<uint64_t>(n32);
                    const bool hp0 = CheckPlus && ((p0 - val0) == target);
                    const bool hm0 = CheckMinus && (val0 == target);
                    const bool hp1 = CheckPlus && ((p1 - val1) == target);
                    const bool hm1 = CheckMinus && (val1 == target);
                    if (hp0 | hm0 | hp1 | hm1) {
                        const uint32_t gi = __ldg(sub_gi + base_idx + static_cast<uint32_t>(k));
                        if (hp0 | hm0) record_ghcw_hit_buf(2u, n32, p0, gi, sign_mask, hp0, hm0, alive, hits, hit_count);
                        if (hp1 | hm1) record_ghcw_hit_buf(2u, n32, p1, gi, sign_mask, hp1, hm1, alive, hits, hit_count);
                    }
                    --k;
                }
                for (; k >= 0; --k) {
                    const uint32_t n32 = sh_ns[k];
                    const uint32_t g = prev_n - n32;
                    prev_n = n32;
                    val0 = step_b2(val0, g, S0, maxg0, r31_0, p0);
                    val1 = step_b2(val1, g, S1, maxg1, r31_1, p1);
                    const uint64_t target = static_cast<uint64_t>(n32) * static_cast<uint64_t>(n32);
                    const bool hp0 = CheckPlus && ((p0 - val0) == target);
                    const bool hm0 = CheckMinus && (val0 == target);
                    const bool hp1 = CheckPlus && ((p1 - val1) == target);
                    const bool hm1 = CheckMinus && (val1 == target);
                    if (hp0 | hm0 | hp1 | hm1) {
                        const uint32_t gi = __ldg(sub_gi + base_idx + static_cast<uint32_t>(k));
                        if (hp0 | hm0) record_ghcw_hit_buf(2u, n32, p0, gi, sign_mask, hp0, hm0, alive, hits, hit_count);
                        if (hp1 | hm1) record_ghcw_hit_buf(2u, n32, p1, gi, sign_mask, hp1, hm1, alive, hits, hit_count);
                    }
                }
            } else if (act0) {
                int k = static_cast<int>(tile_n) - 1;
                if (tile_idx + 1u == t_hi) {
                    const uint32_t n32 = sh_ns[k];
                    const uint64_t target = static_cast<uint64_t>(n32) * static_cast<uint64_t>(n32);
                    const bool hp0 = CheckPlus && ((p0 - val0) == target);
                    const bool hm0 = CheckMinus && (val0 == target);
                    if (hp0 | hm0) {
                        const uint32_t gi = __ldg(sub_gi + base_idx + static_cast<uint32_t>(k));
                        record_ghcw_hit_buf(2u, n32, p0, gi, sign_mask, hp0, hm0, alive, hits, hit_count);
                    }
                    --k;
                }
                for (; k >= 0; --k) {
                    const uint32_t n32 = sh_ns[k];
                    const uint32_t g = prev_n - n32;
                    prev_n = n32;
                    val0 = step_b2(val0, g, S0, maxg0, r31_0, p0);
                    const uint64_t target = static_cast<uint64_t>(n32) * static_cast<uint64_t>(n32);
                    const bool hp0 = CheckPlus && ((p0 - val0) == target);
                    const bool hm0 = CheckMinus && (val0 == target);
                    if (hp0 | hm0) {
                        const uint32_t gi = __ldg(sub_gi + base_idx + static_cast<uint32_t>(k));
                        record_ghcw_hit_buf(2u, n32, p0, gi, sign_mask, hp0, hm0, alive, hits, hit_count);
                    }
                }
            }
            __syncthreads();
        }
    } else
#endif
    {
    if (blockIdx.x * blockDim.x >= np) return;
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_slices = gridDim.y;
    const uint32_t slice_id = blockIdx.y;
    const uint32_t total_tiles = (nc + TILE_SIZE - 1u) / TILE_SIZE;
    const uint32_t tiles_per_slice = (total_tiles + num_slices - 1u) / num_slices;
    const uint32_t t_lo = slice_id * tiles_per_slice;
    const uint32_t t_hi = (t_lo + tiles_per_slice < total_tiles) ? (t_lo + tiles_per_slice) : total_tiles;
    if (t_lo >= total_tiles) return;
    const uint32_t slice_hi = (t_hi * TILE_SIZE < nc) ? (t_hi * TILE_SIZE) : nc;

    __shared__ uint32_t sh_ns[TILE_SIZE];

    const bool active = (pi < np);
    uint64_t p = 0ULL;
    uint32_t r31 = 0u, S = 0u, maxg = 31u;
    uint64_t val = 0ULL;
    uint64_t n2 = 0ULL;
    uint32_t prev_n = 0u;

    if (active) {
        const PrepB2 pp = prep[pi];
        p = pp.p; r31 = pp.r31; S = pp.S;
        maxg = (S > 32u) ? 31u : (S - 1u);
        const uint32_t n_start = __ldg(sub_ns + (slice_hi - 1u));
        const uint64_t ni64 = d_mont64_ninv(p);
        int s;
        const uint64_t x2 = newton64_x2(p, s);
        const uint64_t rmod = newton64_to_mont(1ULL, p, x2, s);
        const uint64_t inv2_m = newton64_to_mont((p + 1ULL) >> 1, p, x2, s);
        val = mm64_red(gh_pow_mont<false>(inv2_m, static_cast<uint64_t>(n_start), rmod, p, ni64), p, ni64);
        if constexpr (!HighP) {
            const uint64_t n_mod = (static_cast<uint64_t>(n_start) < p)
                ? static_cast<uint64_t>(n_start) : (static_cast<uint64_t>(n_start) % p);
            const uint64_t nm = newton64_to_mont(n_mod, p, x2, s);
            n2 = mm64_mul(nm, n_mod, p, ni64);
        }
        prev_n = n_start;
    }

    for (uint32_t tile_idx = t_hi; tile_idx-- > t_lo;) {
        const uint32_t base_idx = tile_idx * TILE_SIZE;
        const uint32_t tile_n = (nc - base_idx < TILE_SIZE) ? (nc - base_idx) : TILE_SIZE;
        for (uint32_t k = threadIdx.x; k < tile_n; k += blockDim.x) {
            sh_ns[k] = __ldg(sub_ns + base_idx + k);
        }
        __syncthreads();

        if (active) {
            for (int k = static_cast<int>(tile_n) - 1; k >= 0; --k) {
                const uint32_t n32 = sh_ns[k];
                if (n32 != prev_n) {
                    uint32_t g = prev_n - n32;
                    if (g <= maxg) {
                        val = shift_barrett_step(val, g, S, r31, p);
                    } else {
                        uint32_t rg = g;
                        while (rg > maxg) { val = shift_barrett_step(val, maxg, S, r31, p); rg -= maxg; }
                        val = shift_barrett_step(val, rg, S, r31, p);
                    }
                    if constexpr (!HighP) {
                        if (prev_n < (1u << 31)) {
                            uint64_t delta = static_cast<uint64_t>(g) * (2ULL * static_cast<uint64_t>(prev_n) - static_cast<uint64_t>(g));
                            if (delta >= p) delta %= p;
                            n2 = (n2 >= delta) ? (n2 - delta) : (n2 + p - delta);
                        } else {
                            const uint64_t n_mod = (static_cast<uint64_t>(n32) < p) ? static_cast<uint64_t>(n32) : (static_cast<uint64_t>(n32) % p);
                            const uint64_t ni64 = d_mont64_ninv(p);
                            int s; const uint64_t x2 = newton64_x2(p, s);
                            n2 = mm64_mul(newton64_to_mont(n_mod, p, x2, s), n_mod, p, ni64);
                        }
                    }
                    prev_n = n32;
                }
                const uint64_t target = HighP ? (static_cast<uint64_t>(n32) * static_cast<uint64_t>(n32)) : n2;
                const bool hit_plus = CheckPlus && ((p - val) == target);
                const bool hit_minus = CheckMinus && (val == target);
                if (hit_plus || hit_minus) {
                    const uint32_t gi = __ldg(sub_gi + base_idx + static_cast<uint32_t>(k));
                    record_ghcw_hit_buf(2u, n32, p, gi, sign_mask, hit_plus, hit_minus, alive, hits, hit_count);
                }
            }
        }
        __syncthreads();
    }
    }
}

// ------------------------- Unified General b >= 3 Classify + Compact Prepare -------------------------

template <bool Fast44, bool UsePartial, bool CompactOn>
__global__ __launch_bounds__(128, 4) void prepare_general_kernel(
    const uint64_t* __restrict__ primes, uint32_t count,
    uint32_t b, uint32_t b_odd, uint32_t b_pow2,
    bool allow_transform, bool coprime_odd_b,
    PrepV1* __restrict__ q_v1, uint32_t* __restrict__ n_v1,
    PrepPart* __restrict__ q_part, uint32_t* __restrict__ n_part) {

    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    bool ok = (pi < count);
    uint64_t p = ok ? __ldg(primes + pi) : 0ULL;
    if (p <= 2ULL) ok = false;
    uint64_t b_mod = 0ULL;
    if (ok) {
        b_mod = (static_cast<uint64_t>(b) < p) ? static_cast<uint64_t>(b) : (static_cast<uint64_t>(b) % p);
        if (b_mod == 0ULL) ok = false;
    }

    bool go_v1 = false;
    bool go_part = false;
    uint64_t ni64 = 0ULL, rmod = 0ULL, step_m = 0ULL, r_inv_vm1 = 0ULL;
    uint32_t v_val = b;

    if (ok) {
        ni64 = d_mont64_ninv(p);
        int s;
        const uint64_t x2 = newton64_x2(p, s);
        rmod = newton64_to_mont(1ULL, p, x2, s);
        const uint64_t bm = newton64_to_mont(b_mod, p, x2, s);
        const uint64_t G = (b_odd > 1u) ? d_gcd64(static_cast<uint64_t>(b_odd), p - 1ULL) : 1ULL;

        if (allow_transform && b_pow2 == 0u && G == 1ULL) {
            const uint64_t e = inverse_exponent(static_cast<uint64_t>(b), p - 1ULL);
            if (e != 0ULL) {
                step_m = gh_pow_mont<Fast44>(bm, (p - 1ULL) - e, rmod, p, ni64);
                go_v1 = true;
            }
        } else {
            bool skipped = false;
            if (coprime_odd_b && G > 1ULL) {
                if (gh_pow_mont<Fast44>(bm, (p - 1ULL) / G, rmod, p, ni64) != rmod) {
                    skipped = true;
                }
            }
            if (!skipped) {
                if constexpr (UsePartial) {
                    uint64_t u_val = 1ULL;
                    uint64_t mod_exp = p - 1ULL;
                    if (coprime_odd_b) {
                        v_val = (1u << b_pow2) * static_cast<uint32_t>(G);
                        u_val = static_cast<uint64_t>(b_odd) / G;
                        mod_exp = (p - 1ULL) / G;
                    } else {
                        uint64_t u_tmp = static_cast<uint64_t>(b_odd);
                        for (;;) {
                            const uint64_t g2 = d_gcd64(u_tmp, p - 1ULL);
                            if (g2 == 1ULL) break;
                            u_tmp /= g2;
                        }
                        u_val = u_tmp;
                        v_val = static_cast<uint32_t>(static_cast<uint64_t>(b) / u_val);
                        mod_exp = p - 1ULL;
                    }
                    const uint64_t d_inv = (u_val == 1ULL) ? 1ULL : inverse_exponent(u_val, mod_exp);
                    step_m = gh_pow_mont<Fast44>(bm, mod_exp - d_inv, rmod, p, ni64);
                } else {
                    v_val = b;
                    step_m = gh_pow_mont<Fast44>(bm, p - 2ULL, rmod, p, ni64);
                }
                r_inv_vm1 = gh_pow_mont<Fast44>(1ULL, static_cast<uint64_t>(v_val), rmod, p, ni64);
                go_part = true;
            } else if constexpr (!CompactOn) {
                // LOO ablation only: emit dead lane to measure compaction gain
                p = 0ULL;
                go_part = true;
            }
        }
    }

    if constexpr (CompactOn) {
        const uint32_t idx_v1 = warp_alloc(go_v1, n_v1);
        if (go_v1) q_v1[idx_v1] = {p, ni64, rmod, step_m};
        const uint32_t idx_pt = warp_alloc(go_part, n_part);
        if (go_part) q_part[idx_pt] = {p, ni64, rmod, step_m, r_inv_vm1, v_val, 0u};
    } else {
        const uint32_t idx_v1 = warp_alloc(go_v1, n_v1);
        if (go_v1) q_v1[idx_v1] = {p, ni64, rmod, step_m};
        const uint32_t idx_pt = warp_alloc(go_part, n_part);
        if (go_part) q_part[idx_pt] = {p, ni64, rmod, step_m, r_inv_vm1, v_val, 0u};
    }
}

// ------------------------- Multi-Tile SMEM-Gap Sieve Kernels (v=1 & Partial v>1) -------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define GHCW_V1_MIN_BLKS 4
#define GHCW_PART_MIN_BLKS 6
#else
#define GHCW_V1_MIN_BLKS 6
#define GHCW_PART_MIN_BLKS 8
#endif

template <bool Fast44, bool FastP, bool EvenGaps>
__global__ __launch_bounds__(128, GHCW_V1_MIN_BLKS) void sieve_v1_smem_kernel(
    const PrepV1* __restrict__ prep, const uint32_t* __restrict__ d_np,
    const uint32_t* __restrict__ ns, uint32_t nc, uint32_t b, uint32_t sign_mask,
    const uint32_t* __restrict__ alive, GhcwHit* __restrict__ hits, uint32_t* __restrict__ hit_count) {
    const uint32_t np = *d_np;
    if (blockIdx.x * 128u >= np) return;
    const uint32_t pi = blockIdx.x * 128u + threadIdx.x;
    const uint32_t num_slices = gridDim.y;
    const uint32_t slice_id = blockIdx.y;
    const uint32_t total_tiles = (nc + V1_TILE - 1u) / V1_TILE;
    const uint32_t tiles_per_slice = (total_tiles + num_slices - 1u) / num_slices;
    const uint32_t t_lo = slice_id * tiles_per_slice;
    const uint32_t t_hi = (t_lo + tiles_per_slice < total_tiles) ? (t_lo + tiles_per_slice) : total_tiles;
    if (t_lo >= total_tiles) return;

    __shared__ uint32_t sh_ns[V1_TILE];
    __shared__ uint64_t sh_u[SMEM_GAPS * 128u];

    const uint32_t tid = threadIdx.x;
    const bool active = (pi < np);
    uint64_t p = 0ULL, ni64 = 0ULL, value = 0ULL;
    uint32_t prev_n = 0u;

    if (active) {
        const PrepV1 pp = prep[pi];
        p = pp.p;
        ni64 = pp.ninv;
        const uint64_t s1 = pp.step_m;
        const uint64_t u1 = EvenGaps ? gh_mm<Fast44>(s1, s1, p, ni64) : s1;
        sh_u[tid] = u1;
        uint64_t cur = u1;
#pragma unroll 1
        for (uint32_t g = 2u; g <= SMEM_GAPS; ++g) {
            cur = gh_mm<Fast44>(cur, u1, p, ni64);
            sh_u[(g - 1u) * 128u + tid] = cur;
        }
        const uint32_t n_start = __ldg(ns + t_lo * V1_TILE);
        value = gh_mm<Fast44>(gh_pow_mont<Fast44>(s1, static_cast<uint64_t>(n_start), pp.rmod, p, ni64), 1ULL, p, ni64);
        prev_n = n_start;
    }

    for (uint32_t tile_idx = t_lo; tile_idx < t_hi; ++tile_idx) {
        const uint32_t base_idx = tile_idx * V1_TILE;
        const uint32_t tile_n = (nc - base_idx < V1_TILE) ? (nc - base_idx) : V1_TILE;
        for (uint32_t k = tid; k < tile_n; k += 128u) {
            sh_ns[k] = __ldg(ns + base_idx + k);
        }
        __syncthreads();

        if (active) {
            const uint64_t u_max = sh_u[(SMEM_GAPS - 1u) * 128u + tid];
            uint32_t k = 0u;
            if (tile_idx == t_lo) {
                const uint32_t n32 = sh_ns[0];
                const uint64_t target = FastP ? static_cast<uint64_t>(n32)
                    : ((static_cast<uint64_t>(n32) < p) ? static_cast<uint64_t>(n32) : (static_cast<uint64_t>(n32) % p));
                const bool hit_plus = ((p - value) == target);
                const bool hit_minus = (value == target);
                if (((sign_mask & PLUS) && hit_plus) || ((sign_mask & MINUS) && hit_minus)) {
                    record_ghcw_hit_buf(b, n32, p, base_idx, sign_mask, hit_plus, hit_minus, alive, hits, hit_count);
                }
                k = 1u;
            }
            for (; k < tile_n; ++k) {
                const uint32_t n32 = sh_ns[k];
                uint32_t g = n32 - prev_n;
                prev_n = n32;
                if constexpr (EvenGaps) g >>= 1;
                while (g > SMEM_GAPS) {
                    value = gh_mm<Fast44>(value, u_max, p, ni64);
                    g -= SMEM_GAPS;
                }
                value = gh_mm<Fast44>(value, sh_u[(g - 1u) * 128u + tid], p, ni64);
                const uint64_t target = FastP ? static_cast<uint64_t>(n32)
                    : ((static_cast<uint64_t>(n32) < p) ? static_cast<uint64_t>(n32) : (static_cast<uint64_t>(n32) % p));
                const bool hit_plus = ((p - value) == target);
                const bool hit_minus = (value == target);
                if (((sign_mask & PLUS) && hit_plus) || ((sign_mask & MINUS) && hit_minus)) {
                    record_ghcw_hit_buf(b, n32, p, base_idx + k, sign_mask, hit_plus, hit_minus, alive, hits, hit_count);
                }
            }
        }
        __syncthreads();
    }
}

template <bool Fast44, bool FastP, bool EvenGaps>
__global__ __launch_bounds__(64, GHCW_PART_MIN_BLKS) void sieve_partial_smem_kernel(
    const PrepPart* __restrict__ prep, const uint32_t* __restrict__ d_np,
    const uint32_t* __restrict__ ns, uint32_t nc, uint32_t b, uint32_t sign_mask,
    const uint32_t* __restrict__ alive, GhcwHit* __restrict__ hits, uint32_t* __restrict__ hit_count) {
    const uint32_t np = *d_np;
    if (blockIdx.x * 64u >= np) return;
    const uint32_t pi = blockIdx.x * 64u + threadIdx.x;
    const uint32_t num_slices = gridDim.y;
    const uint32_t slice_id = blockIdx.y;
    const uint32_t total_tiles = (nc + PART_TILE - 1u) / PART_TILE;
    const uint32_t tiles_per_slice = (total_tiles + num_slices - 1u) / num_slices;
    const uint32_t t_lo = slice_id * tiles_per_slice;
    const uint32_t t_hi = (t_lo + tiles_per_slice < total_tiles) ? (t_lo + tiles_per_slice) : total_tiles;
    if (t_lo >= total_tiles) return;

    __shared__ uint32_t sh_ns[PART_TILE];
    __shared__ uint64_t sh_u[SMEM_GAPS * 64u];

    const uint32_t tid = threadIdx.x;
    bool active = (pi < np);
    uint64_t p = 0ULL, ni64 = 0ULL, value = 0ULL;
    uint32_t v = 1u, prev_n = 0u;
    int top_bit = 0;

    if (active) {
        const PrepPart pp = prep[pi];
        p = pp.p;
        if (p == 0ULL) {
            active = false;
        } else {
            ni64 = pp.ninv;
            v = pp.v;
            top_bit = 31 - __clz(v);
            const uint64_t s1 = pp.step_m;
            const uint64_t u1 = EvenGaps ? gh_mm<Fast44>(s1, s1, p, ni64) : s1;
            sh_u[tid] = u1;
            uint64_t cur = u1;
#pragma unroll 1
            for (uint32_t g = 2u; g <= SMEM_GAPS; ++g) {
                cur = gh_mm<Fast44>(cur, u1, p, ni64);
                sh_u[(g - 1u) * 64u + tid] = cur;
            }
            const uint32_t n_start = __ldg(ns + t_lo * PART_TILE);
            const uint64_t vm = gh_pow_mont<Fast44>(s1, static_cast<uint64_t>(n_start), pp.rmod, p, ni64);
            value = gh_mm<Fast44>(vm, pp.r_inv_vm1, p, ni64);
            prev_n = n_start;
        }
    }

    for (uint32_t tile_idx = t_lo; tile_idx < t_hi; ++tile_idx) {
        const uint32_t base_idx = tile_idx * PART_TILE;
        const uint32_t tile_n = (nc - base_idx < PART_TILE) ? (nc - base_idx) : PART_TILE;
        for (uint32_t k = tid; k < tile_n; k += 64u) {
            sh_ns[k] = __ldg(ns + base_idx + k);
        }
        __syncthreads();

        if (active) {
            const uint64_t u_max = sh_u[(SMEM_GAPS - 1u) * 64u + tid];
            uint32_t k = 0u;
            if (tile_idx == t_lo) {
                const uint32_t n32 = sh_ns[0];
                const uint64_t n_mod = FastP ? static_cast<uint64_t>(n32)
                    : ((static_cast<uint64_t>(n32) < p) ? static_cast<uint64_t>(n32) : (static_cast<uint64_t>(n32) % p));
                uint64_t acc = n_mod;
                for (int bit = top_bit - 1; bit >= 0; --bit) {
                    acc = gh_mm<Fast44>(acc, acc, p, ni64);
                    if ((v >> bit) & 1u) acc = gh_mm<Fast44>(acc, n_mod, p, ni64);
                }
                const bool hit_plus = ((p - value) == acc);
                const bool hit_minus = (value == acc);
                if (((sign_mask & PLUS) && hit_plus) || ((sign_mask & MINUS) && hit_minus)) {
                    record_ghcw_hit_buf(b, n32, p, base_idx, sign_mask, hit_plus, hit_minus, alive, hits, hit_count);
                }
                k = 1u;
            }
            for (; k < tile_n; ++k) {
                const uint32_t n32 = sh_ns[k];
                uint32_t g = n32 - prev_n;
                prev_n = n32;
                if constexpr (EvenGaps) g >>= 1;
                while (g > SMEM_GAPS) {
                    value = gh_mm<Fast44>(value, u_max, p, ni64);
                    g -= SMEM_GAPS;
                }
                value = gh_mm<Fast44>(value, sh_u[(g - 1u) * 64u + tid], p, ni64);
                const uint64_t n_mod = FastP ? static_cast<uint64_t>(n32)
                    : ((static_cast<uint64_t>(n32) < p) ? static_cast<uint64_t>(n32) : (static_cast<uint64_t>(n32) % p));
                uint64_t acc = n_mod;
                for (int bit = top_bit - 1; bit >= 0; --bit) {
                    acc = gh_mm<Fast44>(acc, acc, p, ni64);
                    if ((v >> bit) & 1u) acc = gh_mm<Fast44>(acc, n_mod, p, ni64);
                }
                const bool hit_plus = ((p - value) == acc);
                const bool hit_minus = (value == acc);
                if (((sign_mask & PLUS) && hit_plus) || ((sign_mask & MINUS) && hit_minus)) {
                    record_ghcw_hit_buf(b, n32, p, base_idx + k, sign_mask, hit_plus, hit_minus, alive, hits, hit_count);
                }
            }
        }
        __syncthreads();
    }
}

// ------------------------- Fast Serialization, Deserialization & Atomic I/O -------------------------

static void append_u64_dec(std::string& dst, uint64_t v) {
    char buf[24];
    int n = 0;
    do { buf[n++] = static_cast<char>('0' + (v % 10ULL)); v /= 10ULL; } while (v != 0ULL);
    while (n > 0) dst.push_back(buf[--n]);
}

static std::string sha(const std::string& bytes) {
    CheckpointSha256 h;
    h.update(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    auto digest = h.final();
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 0xFu];
    }
    return out;
}

static std::filesystem::path utf8_to_path(const std::string& s) {
#if defined(_WIN32)
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 1) return std::filesystem::path(s);
    std::wstring w(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), len);
    return std::filesystem::path(w);
#else
    return std::filesystem::path(s);
#endif
}

static void atomic_text(const std::filesystem::path& path, const std::string& text) {
    auto tmp = path;
#ifdef _WIN32
    tmp += ".tmp." + std::to_string(GetCurrentProcessId());
    FILE* f = _wfopen(tmp.c_str(), L"wb");
#else
    tmp += ".tmp." + std::to_string(getpid());
    FILE* f = std::fopen(tmp.c_str(), "wb");
#endif
    if (!f) fail("cannot create output temporary file");
    bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size() && std::fflush(f) == 0;
#ifdef _WIN32
    if (ok) ok = _commit(_fileno(f)) == 0;
#else
    if (ok) ok = fsync(fileno(f)) == 0;
#endif
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        fail("output flush failed; previous file kept");
    }
#ifdef _WIN32
    bool moved = false;
    for (int att = 0; att < 20; ++att) {
        if (MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            moved = true;
            break;
        }
        DWORD err = GetLastError();
        if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION) break;
        Sleep(25u * static_cast<DWORD>(att + 1));
    }
    if (!moved) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        fail("output replace failed");
    }
#else
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        fail("output replace failed");
    }
    auto parent = path.parent_path();
    if (parent.empty()) parent = ".";
    int fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        const int rc = fsync(fd);
        const int err = errno;
        close(fd);
        if (rc != 0 && err != EINVAL && err != EROFS && err != EOPNOTSUPP) {
            fail("output directory fsync failed");
        }
    }
#endif
}

struct Queue {
    uint32_t b = 0;
    int c = 1;
    uint64_t p = 1;
    std::vector<uint32_t> ns, masks;
    uint32_t sign_mask() const { return c == 0 ? (PLUS | MINUS) : (c == 1 ? PLUS : MINUS); }
    std::pair<size_t, size_t> sign_counts() const {
        size_t plus = 0, minus = 0;
        for (auto mask : masks) {
            plus += (mask & PLUS) != 0u;
            minus += (mask & MINUS) != 0u;
        }
        return {plus, minus};
    }
    size_t terms() const { auto sc = sign_counts(); return sc.first + sc.second; }
};

static std::string serialize(const Queue& q) {
    if (q.ns.size() != q.masks.size()) fail("internal sign-mask length mismatch");
    const size_t n_terms = q.terms();
    const uint32_t sm = q.sign_mask();
    std::string body;
    body.reserve(n_terms * (q.c == 0 ? 14u : 10u) + 192u);
    body += "ABC ";
    append_u64_dec(body, q.b);
    body += "^$a*$a^";
    append_u64_dec(body, q.b);
    if (q.c == 0) body += "$b // GHCWSV v2";
    else body += (q.c == 1 ? "+1 // GHCWSV v1" : "-1 // GHCWSV v1");
    body += " sieved_to=";
    append_u64_dec(body, q.p);
    body += " count=";
    append_u64_dec(body, n_terms);
    body.push_back('\n');
    for (size_t i = 0; i < q.ns.size(); ++i) {
        if (!q.masks[i] || (q.masks[i] & ~sm) || (i && q.ns[i] <= q.ns[i - 1]))
            fail("internal invalid candidate/sign ordering");
        if (q.c == 0) {
            if (q.masks[i] & MINUS) { append_u64_dec(body, q.ns[i]); body += " -1\n"; }
            if (q.masks[i] & PLUS)  { append_u64_dec(body, q.ns[i]); body += " +1\n"; }
        } else {
            append_u64_dec(body, q.ns[i]);
            body.push_back('\n');
        }
    }
    const std::string digest = sha(body);
    body += "#SHA256 ";
    body += digest;
    body.push_back('\n');
    return body;
}

static bool parse_u64_sv(std::string_view sv, uint64_t& out) {
    if (sv.empty() || sv.size() > 20) return false;
    uint64_t v = 0;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        uint32_t d = static_cast<uint32_t>(ch - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    out = v;
    return true;
}

static Queue deserialize(std::string content) {
    if (content.size() > MAX_SNAPSHOT_BYTES) fail("input exceeds 320MiB limit");
    if (std::memchr(content.data(), '\r', content.size()) != nullptr) {
        content.erase(std::remove(content.begin(), content.end(), '\r'), content.end());
    }
    auto end = content.rfind("#SHA256 ");
    if (end == std::string::npos || content.size() != end + 8 + 64 + 1 || content.back() != '\n')
        fail("missing/truncated GHCWSV checksum footer");
    const std::string body_str = content.substr(0, end);
    if (sha(body_str) != content.substr(end + 8, 64)) fail("GHCWSV SHA256 mismatch");

    std::string_view body(body_str);
    auto nl = body.find('\n');
    if (nl == std::string_view::npos) fail("unsupported GHCWSV header");
    std::string_view hdr = body.substr(0, nl);
    body.remove_prefix(nl + 1);

    // Parse header: ABC <B>^$a*$a^<B>(+1|-1|$b) // GHCWSV v([12]) sieved_to=<P> count=<C>
    if (hdr.rfind("ABC ", 0) != 0) fail("unsupported GHCWSV header");
    hdr.remove_prefix(4);
    auto caret = hdr.find("^$a*$a^");
    if (caret == std::string_view::npos) fail("unsupported GHCWSV header");
    uint64_t base1 = 0, base2 = 0;
    if (!parse_u64_sv(hdr.substr(0, caret), base1)) fail("unsupported GHCWSV header");
    hdr.remove_prefix(caret + 7);
    auto sp = hdr.find(" // GHCWSV v");
    if (sp == std::string_view::npos) fail("unsupported GHCWSV header");
    std::string_view b2_sign = hdr.substr(0, sp);
    if (b2_sign.size() < 3) fail("unsupported GHCWSV header");
    std::string_view sign_tok = b2_sign.substr(b2_sign.size() - 2);
    if (sign_tok != "+1" && sign_tok != "-1" && sign_tok != "$b") fail("unsupported GHCWSV header");
    if (!parse_u64_sv(b2_sign.substr(0, b2_sign.size() - 2), base2)) fail("unsupported GHCWSV header");
    if (base1 != base2) fail("header base mismatch");
    bool both = (sign_tok == "$b");
    hdr.remove_prefix(sp + 12);
    if (hdr.size() < 12) fail("unsupported GHCWSV header");
    char ver_ch = hdr[0];
    if ((both && ver_ch != '2') || (!both && ver_ch != '1')) fail("header sign/version mismatch");
    hdr.remove_prefix(1);
    if (hdr.rfind(" sieved_to=", 0) != 0) fail("unsupported GHCWSV header");
    hdr.remove_prefix(11);
    auto cnt_pos = hdr.find(" count=");
    if (cnt_pos == std::string_view::npos) fail("unsupported GHCWSV header");
    uint64_t saved_p = 0, count = 0;
    if (!parse_u64_sv(hdr.substr(0, cnt_pos), saved_p)) fail("invalid saved sieve boundary");
    if (!parse_u64_sv(hdr.substr(cnt_pos + 7), count)) fail("invalid saved count");

    Queue q;
    ghcw_model::validate({base1, 2, 1});
    q.b = static_cast<uint32_t>(base1);
    q.c = both ? 0 : (sign_tok == "+1" ? 1 : -1);
    q.p = saved_p;
    if (q.p < 1 || q.p > PMAX_MAX) fail("invalid saved sieve boundary");
    if (count > MAX_CANDIDATES * (both ? 2u : 1u)) fail("too many candidates");

    const size_t reserve_n = static_cast<size_t>(std::min<uint64_t>(count, MAX_CANDIDATES));
    q.ns.reserve(reserve_n);
    q.masks.reserve(reserve_n);

    uint64_t rows = 0, previous_n = 0;
    int previous_sign = 0;
    while (!body.empty()) {
        auto pos = body.find('\n');
        std::string_view line = (pos == std::string_view::npos) ? body : body.substr(0, pos);
        if (pos == std::string_view::npos) body = {};
        else body.remove_prefix(pos + 1);
        uint64_t n = 0;
        int sign = q.c;
        if (both) {
            if (line.size() < 4) fail("both-sign rows require n and +1/-1");
            std::string_view tail = line.substr(line.size() - 3);
            if (tail == " +1") sign = 1;
            else if (tail == " -1") sign = -1;
            else fail("both-sign rows require n and +1/-1");
            if (!parse_u64_sv(line.substr(0, line.size() - 3), n)) fail("both-sign rows require n and +1/-1");
        } else {
            if (!parse_u64_sv(line, n)) fail("expected an unsigned decimal integer");
        }
        ghcw_model::validate({q.b, n, sign});
        if (n < previous_n || (n == previous_n && sign <= previous_sign))
            fail("candidates must be strictly ordered by n, then sign (-1 before +1)");
        uint32_t mask = (sign == 1) ? PLUS : MINUS;
        if (!q.ns.empty() && n == q.ns.back()) q.masks.back() |= mask;
        else { q.ns.push_back(static_cast<uint32_t>(n)); q.masks.push_back(mask); }
        previous_n = n;
        previous_sign = sign;
        if (++rows > count || q.ns.size() > MAX_CANDIDATES) fail("extra/oversized candidate data");
    }
    if (rows != count) fail("truncated candidate list");
    return q;
}

static uint64_t number(const std::string& text) {
    if (text.empty()) fail("invalid integer: " + text);
    auto epos = text.find_first_of("eE");
    uint64_t x = 0;
    if (epos == std::string::npos) {
        if (!parse_u64_sv(text, x)) fail("invalid integer: " + text);
        return x;
    }
    uint64_t e = 0;
    if (!parse_u64_sv(std::string_view(text).substr(0, epos), x) ||
        !parse_u64_sv(std::string_view(text).substr(epos + 1), e))
        fail("invalid integer: " + text);
    if (e > 18) fail("exponent too large");
    for (uint64_t j = 0; j < e; ++j) {
        if (x > UINT64_MAX / 10ULL) fail("integer overflow");
        x *= 10ULL;
    }
    return x;
}

// ------------------------- Options, Selftest & Dual-Stream Engine -------------------------

struct Options {
    bool host_cache = true;
    std::string input, output, factors, algorithm = "auto", work_batching = "adaptive";
    uint64_t base = 0, lo = 0, hi = 0, pmax = 0;
    int sign = 0, device = 0, blocks = 0, threads = 128, prime_threads = 0;
    uint64_t batch = 65536, progress = 1, checkpoint = 60;
    bool cpu = false, verify = false, sign_given = false, batch_given = false;
    PrimeMode prime_mode = PrimeMode::Auto;
};

static void help() {
    std::cout << "GHCWSV " << APP_VERSION << " CUDA - Generalized Hyper-Cullen / Woodall Siever\n"
              << "Generate: GHCWSV -b B -n NMIN -N NMAX --sign +1|-1|both -P PMAX -o FILE\n"
              << "Resume:   GHCWSV -i FILE -P PMAX -o FILE\n"
              << "Ranges inclusive; candidates are b^n*n^b+/-1; b,n in [2, 2^32-1].\n"
              << "--algorithm auto|direct|transform --prime-generator auto|primesieve|segmented|mr\n"
              << "--prime-threads 0..64 (0=auto) --batch-primes N --device N --blocks N --threads N\n"
              << "--work-batching adaptive|fixed (adaptive; compact after 20% fewer n values)\n"
              << "--host-cache on|off (default on) --progress-seconds N (1) --checkpoint-seconds N (60)\n"
              << "-O FACTORS (optional) --verify --cpu-reference (small tests, no CUDA calls)\n"
              << "--selftest [--device N] runs full GPU kernel & high-bit (p > 3e16..2^62-1) verification.\n"
              << "--version / --engine-info prints version or build configuration.\n";
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (++i >= argc) fail("missing value for " + a); return std::string(argv[i]); };
        if (a == "-b" || a == "--base") o.base = number(next());
        else if (a == "-n" || a == "--nmin") o.lo = number(next());
        else if (a == "-N" || a == "--nmax") o.hi = number(next());
        else if (a == "--sign") {
            auto s = next();
            if (s != "+1" && s != "-1" && s != "1" && s != "both" && s != "+/-1")
                fail("sign must be +1, -1 or both");
            o.sign = (s == "both" || s == "+/-1") ? 0 : (s == "-1" ? -1 : 1);
            o.sign_given = true;
        }
        else if (a == "-P" || a == "--pmax") o.pmax = number(next());
        else if (a == "-i") o.input = next();
        else if (a == "-o") o.output = next();
        else if (a == "-O") o.factors = next();
        else if (a == "--algorithm") o.algorithm = next();
        else if (a == "--work-batching") o.work_batching = next();
        else if (a == "--host-cache") {
            auto value = next();
            if (value != "on" && value != "off") fail("host-cache must be on or off");
            o.host_cache = (value == "on");
        }
        else if (a == "--cpu-reference") o.cpu = true;
        else if (a == "--verify") o.verify = true;
        else if (a == "--prime-generator") {
            auto s = next();
            if (s == "auto") o.prime_mode = PrimeMode::Auto;
            else if (s == "primesieve") o.prime_mode = PrimeMode::PrimeSieve;
            else if (s == "segmented") o.prime_mode = PrimeMode::Segmented;
            else if (s == "mr") o.prime_mode = PrimeMode::MillerRabin;
            else fail("unknown prime generator");
        }
        else if (a == "--prime-threads") {
            auto n = number(next());
            if (n > 64) fail("prime-threads must be 0..64");
            o.prime_threads = static_cast<int>(n);
        }
        else if (a == "--device") {
            auto n = number(next());
            if (n > 63) fail("device out of range");
            o.device = static_cast<int>(n);
        }
        else if (a == "--blocks") {
            auto n = number(next());
            if (n < 1 || n > 65535) fail("blocks out of range");
            o.blocks = static_cast<int>(n);
        }
        else if (a == "--threads") {
            auto n = number(next());
            if (n < 32 || n > 512 || (n % 32)) fail("threads must be a multiple of 32 in 32..512");
            o.threads = static_cast<int>(n);
        }
        else if (a == "--batch-primes") {
            o.batch = number(next());
            o.batch_given = true;
            if (o.batch < 1 || o.batch > 1048576) fail("batch-primes out of range");
        }
        else if (a == "--progress-seconds") o.progress = number(next());
        else if (a == "--checkpoint-seconds") o.checkpoint = number(next());
        else fail("unknown option: " + a);
    }
    if (o.output.empty() || o.pmax < 2 || o.pmax > PMAX_MAX || !o.progress || !o.checkpoint)
        fail("output, pmax and positive report/checkpoint intervals required");
    if (o.algorithm != "auto" && o.algorithm != "direct" && o.algorithm != "transform")
        fail("algorithm must be auto, direct or transform");
    if (o.work_batching != "adaptive" && o.work_batching != "fixed")
        fail("work-batching must be adaptive or fixed");
    return o;
}

static Queue load(const Options& o) {
    Queue q;
    if (!o.input.empty()) {
        auto path = utf8_to_path(o.input);
        const auto sz = std::filesystem::file_size(path);
        if (sz > MAX_SNAPSHOT_BYTES) fail("input too large");
        std::ifstream f(path, std::ios::binary);
        if (!f) fail("cannot open input file");
        std::string text(static_cast<size_t>(sz), '\0');
        if (sz > 0) f.read(text.data(), static_cast<std::streamsize>(sz));
        if (f.bad() || static_cast<size_t>(f.gcount()) != static_cast<size_t>(sz)) fail("read error");
        q = deserialize(std::move(text));
        if ((o.base && o.base != q.b) || (o.sign_given && o.sign != q.c) || o.lo || o.hi)
            fail("resume header mismatch; n-range overrides not allowed");
    } else {
        if (!o.sign_given) fail("new ranges require --sign +1, -1 or both");
        ghcw_model::validate({o.base, o.lo, 1});
        ghcw_model::validate({o.base, o.hi, 1});
        if (o.hi < o.lo || o.hi - o.lo + 1 > MAX_CANDIDATES) fail("invalid/oversized n range (limit 10M slots)");
        if (std::filesystem::exists(utf8_to_path(o.output)))
            fail("output already exists; resume with -i or choose another file");
        q.b = static_cast<uint32_t>(o.base);
        q.c = o.sign;
        const size_t span = static_cast<size_t>(o.hi - o.lo + 1);
        q.ns.reserve(span);
        q.masks.reserve(span);
        const uint32_t req_mask = q.sign_mask();
        for (uint64_t n = o.lo; n <= o.hi; ++n) {
            const uint32_t mask = ghcw_model::survivor_mask_fast(q.b, n, req_mask);
            if (mask) {
                q.ns.push_back(static_cast<uint32_t>(n));
                q.masks.push_back(mask);
            }
        }
    }
    if (o.pmax < q.p) fail("pmax is below saved sieve boundary");
    return q;
}

template <class T>
struct Device {
    T* p = nullptr;
    size_t cap = 0;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (p) cudaFree(p); }
    void alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; cap = 0; }
        if (n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); cap = n; }
    }
    void ensure(size_t n) {
        if (n > cap) alloc(n);
    }
};

template <class T>
struct Pinned {
    T* p = nullptr;
    size_t cap = 0;
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() { if (p) cudaFreeHost(p); }
    void alloc(size_t n) {
        if (p) { cudaFreeHost(p); p = nullptr; cap = 0; }
        if (n) { CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(T), cudaHostAllocPortable)); cap = n; }
    }
    void ensure(size_t n) {
        if (n > cap) alloc(n);
    }
};

struct StreamSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    Device<uint64_t> d_primes;
    Device<PrepV1> d_prep_v1;
    Device<PrepPart> d_prep_part;
    Device<PrepB2> d_prep_even;
    Device<PrepB2> d_prep_odd;
    Device<uint32_t> d_counts; // [0]=v1/even, [1]=part/odd, [2]=hit_count, [3]=hit_cap
    Device<GhcwHit> d_hits;
    Pinned<uint32_t> h_init_counts;
    Pinned<uint32_t> h_hit_count;
    Pinned<GhcwHit> h_hits;
    Pinned<uint64_t> h_stage; // fallback if source batch not pinned
    uint32_t hit_cap = MAX_GPU_HITS;
    std::shared_ptr<void> prime_owner;
    const uint64_t* batch_ptr = nullptr;
    size_t batch_count = 0;
    uint64_t last_prime = 0;
    bool batch_pinned = false;
    std::chrono::steady_clock::time_point submit_tp;
    bool in_flight = false;

    void init(size_t max_primes) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        d_primes.alloc(max_primes);
        d_counts.alloc(4);
        hit_cap = MAX_GPU_HITS;
        d_hits.alloc(hit_cap);
        h_init_counts.alloc(4);
        h_hit_count.alloc(1);
        h_hits.alloc(hit_cap);
    }
    void ensure_hits(uint32_t need) {
        if (need > hit_cap) {
            d_hits.ensure(need);
            h_hits.ensure(need);
            hit_cap = need;
        }
    }
    void destroy() {
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); stream = nullptr; }
        if (done) { cudaEventDestroy(done); done = nullptr; }
    }
    ~StreamSlot() { destroy(); }
};

static void configure_smem_carveout() {
    auto cfg = [](auto fn) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
    };
    cfg(sieve_v1_smem_kernel<true,  true,  true>);
    cfg(sieve_v1_smem_kernel<true,  true,  false>);
    cfg(sieve_v1_smem_kernel<true,  false, true>);
    cfg(sieve_v1_smem_kernel<true,  false, false>);
    cfg(sieve_v1_smem_kernel<false, true,  true>);
    cfg(sieve_v1_smem_kernel<false, true,  false>);
    cfg(sieve_v1_smem_kernel<false, false, true>);
    cfg(sieve_v1_smem_kernel<false, false, false>);
    cfg(sieve_partial_smem_kernel<true,  true,  true>);
    cfg(sieve_partial_smem_kernel<true,  true,  false>);
    cfg(sieve_partial_smem_kernel<true,  false, true>);
    cfg(sieve_partial_smem_kernel<true,  false, false>);
    cfg(sieve_partial_smem_kernel<false, true,  true>);
    cfg(sieve_partial_smem_kernel<false, true,  false>);
    cfg(sieve_partial_smem_kernel<false, false, true>);
    cfg(sieve_partial_smem_kernel<false, false, false>);
}

static void launch_sieve_batch(
    StreamSlot& slot,
    const uint64_t* primes_src, size_t prime_count, std::shared_ptr<void> owner, bool is_pinned,
    const Queue& q, bool allow_transform, bool coprime_odd_b, bool even_gaps,
    uint32_t b_odd, uint32_t b_pow2, int sm_count,
    const uint32_t* d_ns, const uint32_t* d_alive, uint32_t nc,
    const uint32_t* d_even_ns, const uint32_t* d_even_gi, uint32_t n_even, bool even_has_minus,
    const uint32_t* d_odd_ns, const uint32_t* d_odd_gi, uint32_t n_odd) {

    const uint64_t p_first = primes_src[0];
    const uint64_t p_last = primes_src[prime_count - 1];
    const uint32_t np = static_cast<uint32_t>(prime_count);

    const uint64_t* h_ptr = primes_src;
    if (!is_pinned) {
        if (slot.h_stage.cap < prime_count) slot.h_stage.alloc(prime_count);
        std::memcpy(slot.h_stage.p, primes_src, prime_count * sizeof(uint64_t));
        h_ptr = slot.h_stage.p;
    }
    slot.d_primes.ensure(prime_count);
    CUDA_CHECK(cudaMemcpyAsync(slot.d_primes.p, h_ptr, prime_count * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, slot.stream));
    slot.h_init_counts.p[0] = 0u;
    slot.h_init_counts.p[1] = 0u;
    slot.h_init_counts.p[2] = 0u;
    slot.h_init_counts.p[3] = slot.hit_cap;
    CUDA_CHECK(cudaMemcpyAsync(slot.d_counts.p, slot.h_init_counts.p, 4 * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, slot.stream));

    const uint32_t smask = q.sign_mask();
    const uint32_t target_blocks = static_cast<uint32_t>(sm_count) * 24u;

#if GHCWSV_OPT_B2_SHIFT
    if (q.b == 2u) {
        slot.d_prep_even.ensure(prime_count);
        slot.d_prep_odd.ensure(prime_count);
        const uint32_t pblks = (np + 127u) / 128u;
        prepare_b2_primes_kernel<<<pblks, 128, 0, slot.stream>>>(
            slot.d_primes.p, np, smask, n_even > 0u, n_odd > 0u, even_has_minus,
            slot.d_prep_even.p, slot.d_counts.p, slot.d_prep_odd.p, slot.d_counts.p + 1);
        CUDA_CHECK(cudaGetLastError());

        const uint64_t max_n = q.ns.back();
        const bool high_p = (max_n <= (1ULL << 31)) && (max_n * max_n < p_first);
        const uint32_t b2_step = (GHCWSV_OPT_B2_ILP2 && high_p) ? 256u : 128u;
        if (n_even > 0u && ((smask & PLUS) || even_has_minus)) {
            const uint32_t full_pb = std::max(1u, (np + b2_step - 1u) / b2_step);
            const uint32_t est_e_pb = std::max(1u, even_has_minus ? full_pb : ((full_pb + 1u) / 2u));
            const uint32_t e_tiles = (n_even + TILE_SIZE - 1u) / TILE_SIZE;
            const uint32_t e_slices = GHCWSV_OPT_MULTITILE
                ? std::max(1u, std::min(e_tiles, (target_blocks + est_e_pb - 1u) / est_e_pb))
                : e_tiles;
            const dim3 grid(full_pb, e_slices);
            if (even_has_minus) {
                if (high_p) sieve_b2_shift_kernel<true, true, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_even.p, slot.d_counts.p, d_even_ns, d_even_gi, n_even, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                else sieve_b2_shift_kernel<false, true, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_even.p, slot.d_counts.p, d_even_ns, d_even_gi, n_even, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            } else {
                if (high_p) sieve_b2_shift_kernel<true, true, false><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_even.p, slot.d_counts.p, d_even_ns, d_even_gi, n_even, PLUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                else sieve_b2_shift_kernel<false, true, false><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_even.p, slot.d_counts.p, d_even_ns, d_even_gi, n_even, PLUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        if (n_odd > 0u) {
            const uint32_t full_pb = std::max(1u, (np + b2_step - 1u) / b2_step);
            const uint32_t est_o_pb = std::max(1u, (smask == (PLUS | MINUS)) ? ((full_pb * 3u + 3u) / 4u) : ((full_pb + 1u) / 2u));
            const uint32_t o_tiles = (n_odd + TILE_SIZE - 1u) / TILE_SIZE;
            const uint32_t o_slices = GHCWSV_OPT_MULTITILE
                ? std::max(1u, std::min(o_tiles, (target_blocks + est_o_pb - 1u) / est_o_pb))
                : o_tiles;
            const dim3 grid(full_pb, o_slices);
            if (smask == PLUS) {
                if (high_p) sieve_b2_shift_kernel<true, true, false><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, PLUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                else sieve_b2_shift_kernel<false, true, false><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, PLUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            } else if (smask == MINUS) {
                if (high_p) sieve_b2_shift_kernel<true, false, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, MINUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                else sieve_b2_shift_kernel<false, false, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, MINUS, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            } else {
                if (high_p) sieve_b2_shift_kernel<true, true, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                else sieve_b2_shift_kernel<false, true, true><<<grid, 128, 0, slot.stream>>>(
                    slot.d_prep_odd.p, slot.d_counts.p + 1, d_odd_ns, d_odd_gi, n_odd, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else
#endif
    {
        slot.d_prep_v1.ensure(prime_count);
        slot.d_prep_part.ensure(prime_count);
        const bool fast44 = (p_last < (UINT64_C(1) << 44));
        const bool fast_p = (p_first > static_cast<uint64_t>(q.ns.back()));
        const bool use_partial = (GHCWSV_OPT_PARTIAL != 0) && allow_transform;
        const uint32_t prep_blks = (np + 127u) / 128u;
        constexpr bool COMP = (GHCWSV_OPT_COMPACT != 0);

        if (fast44) {
            if (use_partial) prepare_general_kernel<true, true, COMP><<<prep_blks, 128, 0, slot.stream>>>(
                slot.d_primes.p, np, q.b, b_odd, b_pow2, allow_transform, coprime_odd_b,
                slot.d_prep_v1.p, slot.d_counts.p, slot.d_prep_part.p, slot.d_counts.p + 1);
            else prepare_general_kernel<true, false, COMP><<<prep_blks, 128, 0, slot.stream>>>(
                slot.d_primes.p, np, q.b, b_odd, b_pow2, allow_transform, coprime_odd_b,
                slot.d_prep_v1.p, slot.d_counts.p, slot.d_prep_part.p, slot.d_counts.p + 1);
        } else {
            if (use_partial) prepare_general_kernel<false, true, COMP><<<prep_blks, 128, 0, slot.stream>>>(
                slot.d_primes.p, np, q.b, b_odd, b_pow2, allow_transform, coprime_odd_b,
                slot.d_prep_v1.p, slot.d_counts.p, slot.d_prep_part.p, slot.d_counts.p + 1);
            else prepare_general_kernel<false, false, COMP><<<prep_blks, 128, 0, slot.stream>>>(
                slot.d_primes.p, np, q.b, b_odd, b_pow2, allow_transform, coprime_odd_b,
                slot.d_prep_v1.p, slot.d_counts.p, slot.d_prep_part.p, slot.d_counts.p + 1);
        }
        CUDA_CHECK(cudaGetLastError());

        const uint32_t v1_tiles = (nc + V1_TILE - 1u) / V1_TILE;
        const uint32_t pt_tiles = (nc + PART_TILE - 1u) / PART_TILE;
        const uint32_t full_pb128 = std::max(1u, (np + 127u) / 128u);
        const uint32_t full_pb64  = std::max(1u, (np + 63u) / 64u);

        auto dispatch_v1_and_part = [&](auto f44_tag, auto fp_tag, auto eg_tag) {
            constexpr bool F44 = decltype(f44_tag)::value;
            constexpr bool FP = decltype(fp_tag)::value;
            constexpr bool EG = decltype(eg_tag)::value;
            if (allow_transform && b_pow2 == 0u) {
                const uint32_t v1_slices = GHCWSV_OPT_MULTITILE
                    ? std::max(1u, std::min(v1_tiles, (target_blocks + full_pb128 - 1u) / full_pb128))
                    : v1_tiles;
                const dim3 grid_v1(full_pb128, v1_slices);
                sieve_v1_smem_kernel<F44, FP, EG><<<grid_v1, 128, 0, slot.stream>>>(
                    slot.d_prep_v1.p, slot.d_counts.p, d_ns, nc, q.b, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
                CUDA_CHECK(cudaGetLastError());
            }
            // Queue 1 (partial / direct, 64 threads/block, PART_TILE=256):
            // After compaction for odd b with coprime_odd_b, only ~2..4% of primes survive -> fine slicing saturates all 128 SMs!
            const uint32_t est_part_pb = (allow_transform && b_pow2 == 0u && COMP)
                ? std::max(1u, (full_pb64 + 24u) / 25u) : full_pb64;
            const uint32_t target_pt_blks = static_cast<uint32_t>(sm_count) * 12u;
            const uint32_t pt_slices = GHCWSV_OPT_MULTITILE
                ? std::max(1u, std::min(pt_tiles, (target_pt_blks + est_part_pb - 1u) / est_part_pb))
                : pt_tiles;
            const dim3 grid_pt(full_pb64, pt_slices);
            sieve_partial_smem_kernel<F44, FP, EG><<<grid_pt, 64, 0, slot.stream>>>(
                slot.d_prep_part.p, slot.d_counts.p + 1, d_ns, nc, q.b, smask, d_alive, slot.d_hits.p, slot.d_counts.p + 2);
            CUDA_CHECK(cudaGetLastError());
        };
        auto disp_eg = [&](auto f44_tag, auto fp_tag) {
            if (even_gaps) dispatch_v1_and_part(f44_tag, fp_tag, std::true_type{});
            else           dispatch_v1_and_part(f44_tag, fp_tag, std::false_type{});
        };
        auto disp_fp = [&](auto f44_tag) {
            if (fast_p) disp_eg(f44_tag, std::true_type{});
            else        disp_eg(f44_tag, std::false_type{});
        };
        if (fast44) disp_fp(std::true_type{});
        else        disp_fp(std::false_type{});
    }

    CUDA_CHECK(cudaMemcpyAsync(slot.h_hit_count.p, slot.d_counts.p + 2, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, slot.stream));
    CUDA_CHECK(cudaEventRecord(slot.done, slot.stream));

    slot.prime_owner = std::move(owner);
    slot.batch_ptr = primes_src;
    slot.batch_count = prime_count;
    slot.last_prime = p_last;
    slot.batch_pinned = is_pinned;
    slot.submit_tp = std::chrono::steady_clock::now();
    slot.in_flight = true;
}

static int selftest(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    configure_smem_carveout();

    size_t checks = 0;
    auto find_p = [](uint64_t start, int64_t dir) {
        uint64_t x = start | 1ULL;
        while (!is_prime_mr(x)) x = static_cast<uint64_t>(static_cast<int64_t>(x) + 2 * dir);
        return x;
    };

    // Build high-bit primes including exact factors of b^n * n^b +/- 1 with p > 3e16 and p up to 2^62-57!
    std::vector<uint64_t> high_ps = {
        find_p((UINT64_C(1) << 44) - 100ULL, +1),
        find_p((UINT64_C(1) << 44) + 1ULL, +1),
        find_p(UINT64_C(100000000000001), +1),
        find_p(UINT64_C(31000000000000001), +1),
        find_p((UINT64_C(1) << 61) - 1ULL, -1),
        find_p(PMAX_MAX, -1),
    };
    // Dynamically find exact > 3e16 prime factors of 2^n * n^2 +/- 1 and 3^n * n^3 +/- 1 and 7^n * n^7 +/- 1!
    for (uint32_t b_try : {2u, 3u, 7u}) {
        for (uint32_t n_try = 2; n_try <= 55; ++n_try) {
            uint64_t bn = power_capped(b_try, n_try, PMAX_MAX + 1ULL);
            uint64_t nb = power_capped(n_try, b_try, PMAX_MAX + 1ULL);
            if (bn > PMAX_MAX || nb > PMAX_MAX || bn > PMAX_MAX / nb) continue;
            uint64_t prod = bn * nb;
            for (int sg : {-1, +1}) {
                uint64_t val = (sg > 0) ? (prod + 1ULL) : (prod - 1ULL);
                uint64_t rem = val;
                for (uint64_t d = 2; d <= 10000; ++d) {
                    while (rem % d == 0ULL) rem /= d;
                }
                if (rem > UINT64_C(30000000000000000) && rem <= PMAX_MAX && is_prime_mr(rem)) {
                    high_ps.push_back(rem);
                }
            }
        }
    }
    std::sort(high_ps.begin(), high_ps.end());
    high_ps.erase(std::unique(high_ps.begin(), high_ps.end()), high_ps.end());

    std::vector<uint64_t> small_ps;
    for (uint64_t q = 3; q <= 20000; q += 2) if (is_prime_mr(q)) small_ps.push_back(q);

    auto test_production_path = [&](uint32_t b, uint32_t nmin, uint32_t nmax, int sign,
                                    const std::vector<uint64_t>& primes) {
        Queue cpu_q, gpu_q;
        cpu_q.b = gpu_q.b = b;
        cpu_q.c = gpu_q.c = sign;
        const uint32_t sm = cpu_q.sign_mask();
        for (uint32_t n = nmin; n <= nmax; ++n) {
            const uint32_t mask = ghcw_model::survivor_mask_fast(b, n, sm);
            if (mask) {
                cpu_q.ns.push_back(n); cpu_q.masks.push_back(mask);
                gpu_q.ns.push_back(n); gpu_q.masks.push_back(mask);
            }
        }
        if (cpu_q.ns.empty()) return;

        // CPU reference
        for (uint64_t p : primes) {
            for (size_t i = 0; i < cpu_q.ns.size(); ++i) {
                if (!cpu_q.masks[i]) continue;
                const uint64_t prod = mul_mod_host(pow_mod_host(b, cpu_q.ns[i], p), pow_mod_host(cpu_q.ns[i], b, p), p);
                if ((cpu_q.masks[i] & PLUS) && ((prod + 1ULL) % p == 0ULL) && !term_equals_prime_host(b, cpu_q.ns[i], 1, p))
                    cpu_q.masks[i] &= ~PLUS;
                if ((cpu_q.masks[i] & MINUS) && ((prod + p - 1ULL) % p == 0ULL) && !term_equals_prime_host(b, cpu_q.ns[i], -1, p))
                    cpu_q.masks[i] &= ~MINUS;
            }
        }

        // GPU production path
        uint32_t b_odd = b, b_pow2 = 0u;
        while ((b_odd & 1u) == 0u) { b_odd >>= 1; ++b_pow2; }
        bool coprime_odd_b = (b_odd > 1u), even_gaps = (gpu_q.ns.size() >= 2);
        std::vector<uint32_t> even_ns, even_gi, odd_ns, odd_gi;
        bool even_has_minus = false;
        for (size_t i = 0; i < gpu_q.ns.size(); ++i) {
            if (coprime_odd_b && std::gcd(gpu_q.ns[i], b_odd) > 1u) coprime_odd_b = false;
            if (even_gaps && i > 0 && ((gpu_q.ns[i] - gpu_q.ns[i - 1]) & 1u)) even_gaps = false;
            if ((gpu_q.ns[i] & 1u) == 0u) {
                even_ns.push_back(gpu_q.ns[i]); even_gi.push_back(static_cast<uint32_t>(i));
                if (gpu_q.masks[i] & MINUS) even_has_minus = true;
            } else {
                odd_ns.push_back(gpu_q.ns[i]); odd_gi.push_back(static_cast<uint32_t>(i));
            }
        }
        Device<uint32_t> dn, da, d_ens, d_egi, d_ons, d_ogi;
        dn.alloc(gpu_q.ns.size()); da.alloc(gpu_q.masks.size());
        CUDA_CHECK(cudaMemcpy(dn.p, gpu_q.ns.data(), gpu_q.ns.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(da.p, gpu_q.masks.data(), gpu_q.masks.size() * 4, cudaMemcpyHostToDevice));
        if (!even_ns.empty()) {
            d_ens.alloc(even_ns.size()); d_egi.alloc(even_gi.size());
            CUDA_CHECK(cudaMemcpy(d_ens.p, even_ns.data(), even_ns.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_egi.p, even_gi.data(), even_gi.size() * 4, cudaMemcpyHostToDevice));
        }
        if (!odd_ns.empty()) {
            d_ons.alloc(odd_ns.size()); d_ogi.alloc(odd_gi.size());
            CUDA_CHECK(cudaMemcpy(d_ons.p, odd_ns.data(), odd_ns.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ogi.p, odd_gi.data(), odd_gi.size() * 4, cudaMemcpyHostToDevice));
        }

        StreamSlot slot;
        slot.init(primes.size());
        launch_sieve_batch(slot, primes.data(), primes.size(), nullptr, false,
                           gpu_q, true, coprime_odd_b, even_gaps, b_odd, b_pow2, prop.multiProcessorCount,
                           dn.p, da.p, static_cast<uint32_t>(gpu_q.ns.size()),
                           d_ens.p, d_egi.p, static_cast<uint32_t>(even_ns.size()), even_has_minus,
                           d_ons.p, d_ogi.p, static_cast<uint32_t>(odd_ns.size()));
        CUDA_CHECK(cudaEventSynchronize(slot.done));
        const uint32_t nh = *slot.h_hit_count.p;
        if (nh > slot.hit_cap) fail("selftest hit overflow");
        if (nh > 0u) {
            CUDA_CHECK(cudaMemcpy(slot.h_hits.p, slot.d_hits.p, nh * sizeof(GhcwHit), cudaMemcpyDeviceToHost));
            for (uint32_t hi = 0u; hi < nh; ++hi) {
                const GhcwHit h = slot.h_hits.p[hi];
                const int sgn = (h.sign_bit == PLUS) ? 1 : -1;
                const uint64_t prod = mul_mod_host(pow_mod_host(b, gpu_q.ns[h.gi], h.p), pow_mod_host(gpu_q.ns[h.gi], b, h.p), h.p);
                if ((prod + (sgn == 1 ? 1ULL : (h.p - 1ULL))) % h.p != 0ULL || term_equals_prime_host(b, gpu_q.ns[h.gi], sgn, h.p))
                    fail("selftest invalid GPU hit b=" + std::to_string(b) + " n=" + std::to_string(gpu_q.ns[h.gi]) + " p=" + std::to_string(h.p));
                gpu_q.masks[h.gi] &= ~h.sign_bit;
            }
        }
        if (cpu_q.masks != gpu_q.masks) {
            fail("selftest GPU vs CPU mismatch b=" + std::to_string(b) + " sign=" + std::to_string(sign));
        }
        ++checks;
    };

    // Exercise ALL production paths: b=2 (+1/-1/both, low-P & high-P), b=3, 4, 6, 7, 10, 77, 325!
    for (int sg : {0, 1, -1}) {
        test_production_path(2u,   2u, 1500u, sg, small_ps);
        test_production_path(7u,   2u, 1500u, sg, small_ps);
        test_production_path(77u,  2u, 1500u, sg, small_ps);
    }
    for (uint32_t b_extra : {3u, 4u, 6u, 10u, 325u}) {
        test_production_path(b_extra, 2u, 600u, 0, small_ps);
    }
    // Exact 64-bit high-bit-width regression (p > 3e16..2^62-57, including real > 3e16 factors!)
    for (uint32_t b_hi : {2u, 3u, 7u, 77u, 325u}) {
        test_production_path(b_hi, 2u, 200u, 0, high_ps);
    }
    // Also verify high_ps boundary above n^2 for b=2 (HighP=true) AND below n^2 for b=2 (HighP=false)!
    test_production_path(2u, 2u, 200u, 1, high_ps);
    test_production_path(2u, 2u, 200u, -1, high_ps);

    std::cout << "GHCWSV_SELFTEST_PASS checks=" << checks
              << " high_bit_primes=" << high_ps.size()
              << " (b=2 Shift-Barrett+Mod8, b=3/4/6/7/10/77/325 partial+R^-(v-1)+compact, p up to 2^62-1)\n";
    return 0;
}

static int run(int argc, char** argv) {
    if (argc == 1) { help(); return 0; }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--version") { std::cout << "GHCWSV " << APP_VERSION << "\n"; return 0; }
        if (a == "--engine-info") {
            std::cout << "program=GHCWSV version=" << APP_VERSION
                      << " build=" << BUILD_ID
                      << " compact=" << GHCWSV_OPT_COMPACT
                      << " partial=" << GHCWSV_OPT_PARTIAL
                      << " b2_shift=" << GHCWSV_OPT_B2_SHIFT
                      << " b2_ilp2=" << GHCWSV_OPT_B2_ILP2
                      << " smem_gaps=" << GHCWSV_OPT_SMEM_GAPS
                      << " multitile=" << GHCWSV_OPT_MULTITILE
                      << " dual_stream=" << GHCWSV_OPT_DUAL_STREAM
                      << " pmax_cap=2^62-1\n";
            return 0;
        }
        if (a == "--help" || a == "-h") { help(); return 0; }
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") {
            int dev = 0;
            for (int j = 1; j + 1 < argc; ++j) {
                if (std::string(argv[j]) == "--device") dev = static_cast<int>(number(argv[j + 1]));
            }
            return selftest(dev);
        }
    }

    auto o = parse(argc, argv);
    auto q = load(o);
    auto output = utf8_to_path(o.output);
    if (!o.factors.empty()) {
        auto f = std::filesystem::absolute(utf8_to_path(o.factors)).lexically_normal();
        for (const auto& name : {o.input, o.output}) {
            if (!name.empty()) {
                auto p = std::filesystem::absolute(utf8_to_path(name)).lexically_normal();
                if (f == p || (std::filesystem::exists(f) && std::filesystem::exists(p) && std::filesystem::equivalent(f, p)))
                    fail("factor output must differ from candidate input/output");
            }
        }
    }

    const uint64_t start_p = q.p;
    const size_t initial = q.terms();
    std::ofstream factors;
    if (!o.factors.empty()) {
        factors.open(utf8_to_path(o.factors), std::ios::app);
        if (!factors) fail("cannot open factors output");
    }

    auto save = [&]() {
        atomic_text(output, serialize(q));
        auto counts = q.sign_counts();
        std::cout << "checkpoint: sieved_to=" << q.p << ", survivors=" << counts.first + counts.second
                  << ", plus=" << counts.first << ", minus=" << counts.second << ", file=" << o.output << "\n";
    };

    bool same_in_out = false;
    if (!o.input.empty()) {
        auto in_p = utf8_to_path(o.input);
        std::error_code ec;
        if (std::filesystem::exists(in_p, ec) && std::filesystem::exists(output, ec) &&
            std::filesystem::equivalent(in_p, output, ec))
            same_in_out = true;
    }
    if (!same_in_out) save();
    if (q.ns.empty() || q.p == o.pmax) return 0;

    std::cout << "GHCWSV " << APP_VERSION << ": b=" << q.b
              << ", sign=" << (q.c == 0 ? "both" : (q.c == 1 ? "+1" : "-1"))
              << ", candidates=" << initial << ", n_values=" << q.ns.size()
              << ", p in (" << q.p << "," << o.pmax << "]\n";

    const auto started = std::chrono::steady_clock::now();
    auto last_progress = started, last_save = started;
    uint64_t prime_count = 0, gpu_batches = 0;
    double gpu_seconds = 0.0, wait_seconds = 0.0, accept_seconds = 0.0;
    struct RateSample { double seconds; uint64_t primes, p; };
    std::deque<RateSample> rate_samples{{0.0, 0, start_p}};

    auto compact_queue = [&]() {
        size_t wr = 0;
        for (size_t i = 0; i < q.ns.size(); ++i) {
            if (q.masks[i]) {
                q.ns[wr] = q.ns[i];
                q.masks[wr] = q.masks[i];
                ++wr;
            }
        }
        q.ns.resize(wr);
        q.masks.resize(wr);
    };

    auto report = [&](bool force) {
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - started).count();
        if (force || std::chrono::duration<double>(now - last_progress).count() >= o.progress) {
            while (rate_samples.size() > 1 && elapsed - rate_samples[1].seconds >= 30.0) rate_samples.pop_front();
            const auto recent = rate_samples.front();
            const double span = elapsed - recent.seconds;
            const double recent_rate = span > 0.0 ? double(prime_count - recent.primes) / span : 0.0;
            const double p_rate = span > 0.0 ? double(q.p - recent.p) / span : 0.0;
            rate_samples.push_back({elapsed, prime_count, q.p});
            auto counts = q.sign_counts();
            size_t survivors = counts.first + counts.second;
            std::cout << "progress: p=" << q.p << ", survivors=" << survivors
                      << ", plus=" << counts.first << ", minus=" << counts.second
                      << ", removed=" << initial - survivors
                      << ", primes_per_s=" << (elapsed ? prime_count / elapsed : 0.0)
                      << ", recent_primes_per_s=" << recent_rate
                      << ", p_per_s=" << p_rate << ", rate_window_s=" << span
                      << ", elapsed_s=" << elapsed << ", eta_s=";
            if (q.ns.empty() || q.p == o.pmax) std::cout << 0;
            else if (p_rate > 0.0) std::cout << double(o.pmax - q.p) / p_rate;
            else std::cout << "n/a";
            std::cout << "\n";
            last_progress = now;
        }
    };

    if (o.cpu) {
        if (o.pmax - q.p > 1000000 || (o.pmax - q.p) * q.ns.size() > 5000000)
            fail("CPU reference restricted to small validation ranges");
        for (uint64_t p = q.p + 1; p <= o.pmax && !g_interrupted; ++p) {
            if (!is_prime_mr(p)) continue;
            for (size_t i = 0; i < q.ns.size(); ++i) {
                auto product = mul_mod_host(pow_mod_host(q.b, q.ns[i], p), pow_mod_host(q.ns[i], q.b, p), p);
                for (unsigned slot = 0; slot < 2; ++slot) {
                    uint32_t bit = 1u << slot;
                    int c = (slot == 0) ? 1 : -1;
                    if ((q.masks[i] & bit) && (product + (c == 1 ? 1ULL : p - 1ULL)) % p == 0ULL &&
                        !term_equals_prime_host(q.b, q.ns[i], c, p)) {
                        q.masks[i] &= ~bit;
                        if (factors.is_open()) factors << p << " | " << ghcw_model::Expression{q.b, q.ns[i], c}.text() << "\n";
                    }
                }
            }
            compact_queue();
            if (factors.is_open()) { factors.flush(); if (!factors) fail("factor output write failed"); }
            q.p = p;
            ++prime_count;
            report(false);
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last_save).count() >= o.checkpoint) {
                save(); last_save = std::chrono::steady_clock::now();
            }
        }
    } else {
        CUDA_CHECK(cudaSetDevice(o.device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, o.device));
        configure_smem_carveout();

        const uint64_t batch_cap = o.batch_given ? o.batch
            : std::min<uint64_t>(262144ULL, std::max<uint64_t>(65536ULL, static_cast<uint64_t>(prop.multiProcessorCount) * 1024ULL));
        const size_t term_budget = std::max<size_t>(ghcw_work::Batching::term_budget,
                                                    static_cast<size_t>(prop.multiProcessorCount) * 16000000ULL);
        ghcw_work::Batching sizing(batch_cap, q.ns.size(), o.work_batching == "adaptive", term_budget);
        const uint64_t producer_batch = sizing.producer_batch();
        const int num_slots = GHCWSV_OPT_DUAL_STREAM ? 2 : 1;

        std::cout << "CUDA device: " << prop.name << " (" << prop.multiProcessorCount << " SMs)"
                  << ", algorithm=" << o.algorithm << ", streams=" << num_slots
                  << ", work-batching: primes=" << sizing.selected()
                  << ", producer_primes=" << producer_batch << "\n";

        PrimeStream stream(q.p, o.pmax, producer_batch, o.prime_mode, 100000000, 8,
                           static_cast<uint32_t>(o.prime_threads), 4, 8,
                           static_cast<uint32_t>(num_slots), false, o.device);
        PrimeBatchPipeline pipeline(stream, 8);
        std::cout << "Prime generator: " << stream.description() << "\n";

        uint32_t b_odd = q.b, b_pow2 = 0u;
        while (b_odd > 0u && (b_odd & 1u) == 0u) { b_odd >>= 1; ++b_pow2; }
        const bool allow_transform = (o.algorithm != "direct");

        Device<uint32_t> dn, da, d_ens, d_egi, d_ons, d_ogi;
        std::vector<uint32_t> even_ns, even_gi, odd_ns, odd_gi;
        bool coprime_odd_b = false, even_gaps = false, even_has_minus = false;
        size_t uploaded_ns = 0, live_ns = q.ns.size();
        bool device_dirty = true;

        auto upload_candidates = [&]() {
            compact_queue();
            live_ns = q.ns.size();
            uploaded_ns = live_ns;
            if (live_ns == 0) return;
            dn.ensure(live_ns);
            da.ensure(live_ns);
            CUDA_CHECK(cudaMemcpy(dn.p, q.ns.data(), live_ns * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(da.p, q.masks.data(), live_ns * 4, cudaMemcpyHostToDevice));
            coprime_odd_b = (b_odd > 1u);
            even_gaps = (live_ns >= 2);
            even_ns.clear(); even_gi.clear(); odd_ns.clear(); odd_gi.clear();
            even_has_minus = false;
            for (size_t i = 0; i < live_ns; ++i) {
                if (coprime_odd_b && std::gcd(q.ns[i], b_odd) > 1u) coprime_odd_b = false;
                if (even_gaps && i > 0 && ((q.ns[i] - q.ns[i - 1]) & 1u) != 0u) even_gaps = false;
                if (q.b == 2u) {
                    if ((q.ns[i] & 1u) == 0u) {
                        even_ns.push_back(q.ns[i]);
                        even_gi.push_back(static_cast<uint32_t>(i));
                        if (q.masks[i] & MINUS) even_has_minus = true;
                    } else {
                        odd_ns.push_back(q.ns[i]);
                        odd_gi.push_back(static_cast<uint32_t>(i));
                    }
                }
            }
            if (q.b == 2u) {
                if (!even_ns.empty()) {
                    d_ens.ensure(even_ns.size()); d_egi.ensure(even_gi.size());
                    CUDA_CHECK(cudaMemcpy(d_ens.p, even_ns.data(), even_ns.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_egi.p, even_gi.data(), even_gi.size() * 4, cudaMemcpyHostToDevice));
                }
                if (!odd_ns.empty()) {
                    d_ons.ensure(odd_ns.size()); d_ogi.ensure(odd_gi.size());
                    CUDA_CHECK(cudaMemcpy(d_ons.p, odd_ns.data(), odd_ns.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ogi.p, odd_gi.data(), odd_gi.size() * 4, cudaMemcpyHostToDevice));
                }
            }
            device_dirty = false;
        };

        std::vector<std::unique_ptr<StreamSlot>> slots;
        for (int s = 0; s < num_slots; ++s) {
            auto sl = std::make_unique<StreamSlot>();
            sl->init(static_cast<size_t>(producer_batch));
            slots.push_back(std::move(sl));
        }
        std::deque<int> inflight;
        int next_slot = 0;

        auto gpu_wall_start = std::chrono::steady_clock::now();
        bool gpu_active_span = false;

        auto retire_oldest = [&]() {
            if (inflight.empty()) return;
            const int si = inflight.front();
            inflight.pop_front();
            StreamSlot& sl = *slots[si];
            CUDA_CHECK(cudaEventSynchronize(sl.done));
            const auto now = std::chrono::steady_clock::now();
            if (inflight.empty() && gpu_active_span) {
                gpu_seconds += std::chrono::duration<double>(now - gpu_wall_start).count();
                gpu_active_span = false;
            }

            const auto acc0 = std::chrono::steady_clock::now();
            auto apply_gpu_hits = [&](StreamSlot& s_slot, uint32_t count_h) {
                if (count_h == 0u) return;
                CUDA_CHECK(cudaMemcpyAsync(s_slot.h_hits.p, s_slot.d_hits.p, count_h * sizeof(GhcwHit),
                                           cudaMemcpyDeviceToHost, s_slot.stream));
                CUDA_CHECK(cudaStreamSynchronize(s_slot.stream));
                // Sort hits by (gi, sign_bit, p) so smallest prime wins deterministically!
                std::sort(s_slot.h_hits.p, s_slot.h_hits.p + count_h, [](const GhcwHit& a, const GhcwHit& b) {
                    if (a.gi != b.gi) return a.gi < b.gi;
                    if (a.sign_bit != b.sign_bit) return a.sign_bit < b.sign_bit;
                    return a.p < b.p;
                });
                for (uint32_t hi = 0u; hi < count_h; ++hi) {
                    const GhcwHit h = s_slot.h_hits.p[hi];
                    if (h.gi >= q.ns.size()) fail("GPU hit index out of range");
                    if (!(q.masks[h.gi] & h.sign_bit)) continue; // already eliminated by smaller prime
                    const int sgn = (h.sign_bit == PLUS) ? 1 : -1;
                    if (h.p < 2 || !is_prime_mr(h.p) ||
                        (mul_mod_host(pow_mod_host(q.b, q.ns[h.gi], h.p), pow_mod_host(q.ns[h.gi], q.b, h.p), h.p) +
                         (sgn == 1 ? 1ULL : (h.p - 1ULL))) % h.p != 0ULL ||
                        term_equals_prime_host(q.b, q.ns[h.gi], sgn, h.p)) {
                        fail("factor verification failed; refusing to save this batch");
                    }
                    q.masks[h.gi] &= ~h.sign_bit;
                    if (q.masks[h.gi] == 0u && live_ns > 0) --live_ns;
                    if (factors.is_open()) factors << h.p << " | " << ghcw_model::Expression{q.b, q.ns[h.gi], sgn}.text() << "\n";
                }
                if (factors.is_open()) { factors.flush(); if (!factors) fail("factor output write failed"); }
            };

            const auto saved_owner = sl.prime_owner;
            const uint64_t* saved_ptr = sl.batch_ptr;
            const size_t saved_cnt = sl.batch_count;
            const uint64_t saved_last = sl.last_prime;
            const bool saved_pinned = sl.batch_pinned;

            const uint32_t nh = *sl.h_hit_count.p;
            if (nh > sl.hit_cap) {
                // High-hit burst at tiny p on fresh large-N sieves: replay on GPU (grow buffer or sub-batch) — never O(batch*N) CPU!
                if (nh <= MAX_GPU_HITS_GROW_CAP) {
                    sl.ensure_hits(nh);
                    launch_sieve_batch(
                        sl, saved_ptr, saved_cnt, saved_owner, saved_pinned,
                        q, allow_transform, coprime_odd_b, even_gaps, b_odd, b_pow2, prop.multiProcessorCount,
                        dn.p, da.p, static_cast<uint32_t>(uploaded_ns),
                        d_ens.p, d_egi.p, static_cast<uint32_t>(even_ns.size()), even_has_minus,
                        d_ons.p, d_ogi.p, static_cast<uint32_t>(odd_ns.size()));
                    CUDA_CHECK(cudaEventSynchronize(sl.done));
                    const uint32_t nh2 = *sl.h_hit_count.p;
                    if (nh2 > sl.hit_cap) fail("GPU hit replay overflow");
                    apply_gpu_hits(sl, nh2);
                } else {
                    const size_t sub = std::max<size_t>(
                        1, static_cast<size_t>((static_cast<uint64_t>(saved_cnt) * 1048576ULL) / nh));
                    for (size_t off = 0; off < saved_cnt; off += sub) {
                        const size_t cnt = std::min(sub, saved_cnt - off);
                        launch_sieve_batch(
                            sl, saved_ptr + off, cnt, saved_owner, saved_pinned,
                            q, allow_transform, coprime_odd_b, even_gaps, b_odd, b_pow2, prop.multiProcessorCount,
                            dn.p, da.p, static_cast<uint32_t>(uploaded_ns),
                            d_ens.p, d_egi.p, static_cast<uint32_t>(even_ns.size()), even_has_minus,
                            d_ons.p, d_ogi.p, static_cast<uint32_t>(odd_ns.size()));
                        CUDA_CHECK(cudaEventSynchronize(sl.done));
                        uint32_t nh_sub = *sl.h_hit_count.p;
                        if (nh_sub > sl.hit_cap) {
                            sl.ensure_hits(nh_sub);
                            launch_sieve_batch(
                                sl, saved_ptr + off, cnt, saved_owner, saved_pinned,
                                q, allow_transform, coprime_odd_b, even_gaps, b_odd, b_pow2, prop.multiProcessorCount,
                                dn.p, da.p, static_cast<uint32_t>(uploaded_ns),
                                d_ens.p, d_egi.p, static_cast<uint32_t>(even_ns.size()), even_has_minus,
                                d_ons.p, d_ogi.p, static_cast<uint32_t>(odd_ns.size()));
                            CUDA_CHECK(cudaEventSynchronize(sl.done));
                            nh_sub = *sl.h_hit_count.p;
                            if (nh_sub > sl.hit_cap) fail("GPU sub-batch hit replay overflow");
                        }
                        apply_gpu_hits(sl, nh_sub);
                    }
                }
            } else if (nh > 0u) {
                apply_gpu_hits(sl, nh);
            }
            accept_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - acc0).count();

            q.p = saved_last;
            prime_count += saved_cnt;
            ++gpu_batches;
            sl.in_flight = false;
            sl.prime_owner.reset();
            sl.batch_ptr = nullptr;
            sl.batch_count = 0;
            sl.batch_pinned = false;

            report(false);
        };

        auto drain_all = [&]() {
            while (!inflight.empty()) retire_oldest();
        };

        upload_candidates();
        PrimeBatch produced;
        while (!g_interrupted && live_ns > 0 && pipeline.next(produced, wait_seconds)) {
            size_t cursor = 0;
            while (cursor < produced.count && !g_interrupted && live_ns > 0) {
                if (sizing.refresh(live_ns) || (!o.host_cache && live_ns < uploaded_ns)) {
                    drain_all();
                    upload_candidates();
                    if (live_ns == 0) break;
                    std::cout << "workset-rebuild: p=" << q.p << ", n_values=" << live_ns
                              << ", gpu_primes=" << sizing.selected()
                              << ", producer_primes=" << producer_batch << "\n";
                }
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last_save).count() >= o.checkpoint) {
                    drain_all();
                    if (live_ns < uploaded_ns) upload_candidates();
                    save();
                    last_save = std::chrono::steady_clock::now();
                    if (live_ns == 0) break;
                }
                if (device_dirty) {
                    drain_all();
                    upload_candidates();
                    if (live_ns == 0) break;
                }

                if (static_cast<int>(inflight.size()) >= num_slots) retire_oldest();
                if (live_ns == 0) break;

                const size_t chunk = ghcw_work::next_chunk(produced.count, cursor, sizing.selected());
                const int si = next_slot;
                next_slot = (next_slot + 1) % num_slots;
                if (!gpu_active_span) {
                    gpu_wall_start = std::chrono::steady_clock::now();
                    gpu_active_span = true;
                }
                launch_sieve_batch(
                    *slots[si], produced.data + cursor, chunk, produced.owner, produced.pinned,
                    q, allow_transform, coprime_odd_b, even_gaps, b_odd, b_pow2, prop.multiProcessorCount,
                    dn.p, da.p, static_cast<uint32_t>(uploaded_ns),
                    d_ens.p, d_egi.p, static_cast<uint32_t>(even_ns.size()), even_has_minus,
                    d_ons.p, d_ogi.p, static_cast<uint32_t>(odd_ns.size()));
                inflight.push_back(si);
                cursor += chunk;
            }
        }
        drain_all();
        compact_queue();
        stream.stop();
    }

    if (!g_interrupted) q.p = o.pmax;
    save();
    report(true);
    auto counts = q.sign_counts();
    std::cout << "done: primes=" << prime_count << ", survivors=" << counts.first + counts.second
              << ", plus=" << counts.first << ", minus=" << counts.second
              << ", producer_wait_s=" << wait_seconds
              << ", gpu_batch_wall_s=" << gpu_seconds
              << ", host_accept_s=" << accept_seconds
              << ", gpu_batches=" << gpu_batches
              << ", result=" << (g_interrupted ? "INTERRUPTED" : "COMPLETE") << "\n";
    return g_interrupted ? 130 : 0;
}
} // namespace ghcw_sieve

void display_banner() {
    printf("%s\n","══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","        .oooooo.        ooooo   ooooo       .oooooo.     oooooo   oooooo     oooo    .oooooo..o   oooooo     oooo        ");
    printf("%s\n","       d8P'  `Y8b       `888'   `888'      d8P'  `Y8b     `888.    `888.     .8'    d8P'    `Y8    `888.     .8'         ");
    printf("%s\n","      888                888     888      888              `888.   .8888.   .8'     Y88bo.          `888.   .8'          ");
    printf("%s\n","      888                888ooooo888      888               `888  .8'`888. .8'       `'Y8888o.       `888. .8'           ");
    printf("%s\n","      888     ooooo      888     888      888                `888.8'  `888.8'            `'Y88b       `888.8'            ");
    printf("%s\n","      `88.    .88'  .o.  888     888  .o. `88b    ooo  .o.    `888'    `888'    .o. oo     .d8P .o.    `888'    .o.      ");
    printf("%s\n","       `Y8bood8P'   Y8P o888o   o888o Y8P  `Y8bood8P'  Y8P     `8'      `8'     Y8P 8''88888P'  Y8P     `8'     Y8P      ");
    printf("%s\n","══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","                                        Generalized Hyper Cullen / Woodall Siever                                        ");
    printf("                                            Version %s CUDA by A.P. Dec 2026                                            \n",
           ghcw_sieve::APP_VERSION);
    fflush(stdout);
}

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf);
    bool quiet_meta = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--version" || a == "--engine-info") { quiet_meta = true; break; }
    }
    if (!quiet_meta) display_banner();
    std::signal(SIGINT, ghcw_sieve::handle_interrupt);
    std::signal(SIGTERM, ghcw_sieve::handle_interrupt);
#ifdef _WIN32
    SetConsoleCtrlHandler(ghcw_sieve::console_handler, TRUE);
#endif
    try {
#ifdef _WIN32
        int count = 0;
        LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
        if (!wide) throw std::runtime_error("cannot read Unicode arguments");
        std::vector<std::string> utf8;
        try {
            for (int i = 0; i < count; ++i) {
                int length = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
                if (length < 1) throw std::runtime_error("invalid Unicode argument");
                std::string arg(static_cast<size_t>(length), '\0');
                if (!WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, arg.data(), length, nullptr, nullptr))
                    throw std::runtime_error("Unicode conversion failed");
                arg.resize(static_cast<size_t>(length) - 1);
                utf8.push_back(std::move(arg));
            }
        } catch (...) { LocalFree(wide); throw; }
        LocalFree(wide);
        std::vector<char*> args;
        for (auto& arg : utf8) args.push_back(arg.data());
        return ghcw_sieve::run(count, args.data());
#else
        return ghcw_sieve::run(argc, argv);
#endif
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
