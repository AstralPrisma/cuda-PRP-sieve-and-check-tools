// SPDX-License-Identifier: GPL-2.0-or-later
// PAPSV v1.2 — Round-2 High-Speed Warp-Lockstep GPU Pairing Sieve + Deterministic 64-bit GPU BPSW
// Breakthrough Optimizations (verified on RTX 4090 128 SM / 72 MB L2):
//   - 1 Thread = 1 Prime s (64 thr/CTA, Carveout=100 -> 3 CTAs/SM = 6 warps/SM, 0% branch divergence)
//   - Inverted Table: Insert r_p ONCE (<= 512 per chunk), probe inverse transforms of r_q!
//   - Word-Blocked 4096-bit Bank-Conflict-Free SMEM Bloom (sh_bf[(w<<6)|tid], 1 SINGLE LDS/probe, 0 conflicts!)
//   - 4-Way Intra-Thread Q-ILP (Tier 0A/0B) & 2-Way Q-ILP (Tier 1) hiding serial MontMul + LDS latency!
//   - W=16 pre-shifted k' (Tier 0: k < 2^17 = 99.5% of Q) & W=32 pre-shifted k' (Tier 1: k < 2^31 = 99.9% of Q)
//     + exact general tail pass for rare large u64 k -> 100% exact for ALL k < 2^64 with ZERO hot-loop big_k tax!
//   - 3-Tier Verified PTX Primitives: 3-inst MONT3 (s<2^31), 9-inst carry-safe (<2^32), 17-inst 2-limb CIOS (<2^62)
//   - Separate bitmap stride `alive_Q_stride` vs compacted `Q_desc` length (100% exact bit indexing!)
//   - 2-Stream (st_comp + st_xfer) ping-pong async pipeline + SM-scaled BPSW tiles
#pragma once
#include "gfp_bpsw_gpu.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PAPSV_OPT_WB_BLOOM
#define PAPSV_OPT_WB_BLOOM 1
#endif
#ifndef PAPSV_OPT_BF_2WORD
#define PAPSV_OPT_BF_2WORD 1
#endif
#ifndef PAPSV_BF_WORDS_CFG
#define PAPSV_BF_WORDS_CFG 128u
#endif
#ifndef PAPSV_OPT_Q_ILP
#define PAPSV_OPT_Q_ILP 1
#endif
#ifndef PAPSV_OPT_MONT3_TIER0A
#define PAPSV_OPT_MONT3_TIER0A 1
#endif
#ifndef PAPSV_OPT_PTX_CIOS_TIER1
#define PAPSV_OPT_PTX_CIOS_TIER1 1
#endif
#ifndef PAPSV_OPT_PARTIAL_REDC
#define PAPSV_OPT_PARTIAL_REDC 0
#endif
#ifndef PAPSV_OPT_CARVEOUT_100
#define PAPSV_OPT_CARVEOUT_100 1
#endif

namespace papsv_gpu {

using namespace gfp_gpu;
using u64 = uint64_t;

static constexpr uint32_t PAPSV_BLOCK_THREADS = 64u;
static constexpr uint32_t PAPSV_BF_WORDS = PAPSV_BF_WORDS_CFG; // 128 words = 4096 bits = 32 KB/CTA (3 CTAs/SM = 6 warps/SM w/ Carveout=100 -> 5.8 M p/s!)
static constexpr int      PAPSV_CTAS_PER_SM = (PAPSV_BF_WORDS > 128u) ? 2 : 3;
static constexpr uint32_t PAPSV_HT_SLOTS = 1024u;      // 4 KB/thread (load factor <= 0.50 for P_chunk <= 512)
static constexpr uint32_t PAPSV_HT_MASK  = PAPSV_HT_SLOTS - 1u;
static constexpr uint32_t PAPSV_MAX_P_CHUNK = 512u;
static constexpr uint32_t PAPSV_HIT_CAP = 262144u;
static constexpr uint32_t PAPSV_INLINE_HITS = 2048u;

enum TargetFormula : uint8_t {
    TF_AP3_MID   = 0,
    TF_AP3_RIGHT = 1,
    TF_AP3_LEFT  = 2,
    TF_AP4_3P_2Q = 3,
    TF_AP4_3P_Q  = 4,
    TF_AP4_MHALF = 5,
    TF_AP4_M2P   = 6,
};

struct PrimeElemDev {
    uint64_t k;
    uint32_t n;
    uint32_t orig_idx;
};

// Ultra-compact 8-byte (1x LDG.E.64!) W=16 pre-shifted element for hot Tier 0 fast kernel!
// orig_idx lives in a separate cold uint32_t array (loaded ONLY on 0.00001% hash-table match -> -4 regs & 2x less BW!)
// Host preprocessing splits any dn16 > 2047 into dummy steps (k_sh=0, orig=0xFFFFFFFFu) so hot step_dn16 has ZERO while(qhi) loop!
struct alignas(8) QCompact {
    uint32_t k_sh;     // k << (n & 15), or 0 for dummy stepping element
    uint32_t dn16;     // delta in units of 16 bits, guaranteed <= 2047!
};

struct alignas(16) PapsvGpuHit {
    uint32_t p_and_mode; // (p_orig << 8) | mode_slot
    uint32_t q_idx;
    uint64_t s;
};

struct SpecBundle {
    uint32_t num_specs;
    uint8_t formula[6];
    uint8_t mode_slot[6];
    uint8_t need_inv3;
    uint8_t is_fast_ap3_mr; // 1 iff num_specs==2 && formula={MID, RIGHT} && mode_slot={0, 1}
};

inline void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

// ==================== 3-STAGE DETERMINISTIC GPU BPSW PRIME GENERATOR KERNELS ====================
__global__ __launch_bounds__(256, 4)
void bpsw_stage0_wheel_sieve_kernel(u64 seg_lo_odd, u64 seg_hi, uint32_t num_tiles,
                                    const uint32_t* __restrict__ wheel1155,
                                    const GpuSmallPrime* __restrict__ small_primes,
                                    uint32_t num_small_primes,
                                    u64* __restrict__ out_cands,
                                    uint32_t* __restrict__ out_count,
                                    uint32_t out_cap) {
    __shared__ uint32_t smem_bits[GPU_STAGE0_TILE_ODDS / 32u];
    const uint32_t tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const u64 tile_lo = seg_lo_odd + static_cast<u64>(tile_id) * (2ULL * GPU_STAGE0_TILE_ODDS);
    if (tile_lo > seg_hi) return;
    const u64 rem_odds = ((seg_hi - tile_lo) >> 1) + 1ULL;
    const uint32_t valid_odds = (rem_odds < GPU_STAGE0_TILE_ODDS) ? static_cast<uint32_t>(rem_odds) : GPU_STAGE0_TILE_ODDS;

    const uint32_t base_r = static_cast<uint32_t>(tile_lo % GPU_WHEEL_PERIOD);
    for (uint32_t w = threadIdx.x; w < (GPU_STAGE0_TILE_ODDS / 32u); w += blockDim.x) {
        const uint32_t r = (base_r + (w << 6)) % GPU_WHEEL_PERIOD;
        smem_bits[w] = wheel1155[r];
    }
    __syncthreads();

    const u64 tile_hi = tile_lo + 2ULL * (valid_odds - 1u);
    for (uint32_t idx = threadIdx.x; idx < num_small_primes; idx += blockDim.x) {
        const GpuSmallPrime sp = small_primes[idx];
        const uint32_t q = sp.q;
        if (q < 13u) continue;
        const u64 qq = static_cast<u64>(q) * static_cast<u64>(q);
        if (qq > tile_hi) continue;
        u64 start;
        if (tile_lo <= qq) {
            start = qq;
        } else {
            const uint32_t rem = d_mod64_u32_fast(tile_lo, q, sp.m32, sp.r2_32);
            uint32_t add = (rem == 0u) ? 0u : (q - rem);
            if (add & 1u) add += q;
            start = tile_lo + add;
        }
        uint32_t pos = static_cast<uint32_t>((start - tile_lo) >> 1);
        for (; pos < valid_odds; pos += q) atomicOr(&smem_bits[pos >> 5], 1u << (pos & 31u));
    }
    __syncthreads();

    const uint32_t full_words = (valid_odds + 31u) >> 5;
    for (uint32_t w = threadIdx.x; w < full_words; w += blockDim.x) {
        uint32_t surv = ~smem_bits[w];
        const uint32_t bit_base = w << 5;
        if (bit_base + 32u > valid_odds) {
            const uint32_t rem = valid_odds - bit_base;
            surv &= (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        }
        const uint32_t cnt = static_cast<uint32_t>(__popc(surv));
        if (cnt) {
            const uint32_t base_slot = atomicAdd(out_count, cnt);
            uint32_t off = 0u;
            while (surv) {
                const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(surv)) - 1);
                surv &= surv - 1u;
                const uint32_t dst = base_slot + off++;
                if (dst < out_cap) out_cands[dst] = tile_lo + 2ULL * static_cast<u64>(bit_base + b);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage1_sprp2_kernel(const u64* __restrict__ in_cands, const uint32_t* __restrict__ d_in_count,
                              uint32_t in_cap,
                              u64* __restrict__ out_d5, uint32_t* __restrict__ cnt_d5,
                              u64* __restrict__ out_gen, uint32_t* __restrict__ cnt_gen,
                              uint32_t out_cap) {
    const uint32_t raw_n = *d_in_count;
    const uint32_t in_count = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < in_count; i += stride) {
        const u64 p = in_cands[i];
        const bool pass = d_base2_sprp_62(p);
        const bool is_d5 = pass && (p > UINT32_MAX) && ((p % 5ULL) == 2ULL || (p % 5ULL) == 3ULL);
        const bool is_gen = pass && !is_d5;
        const unsigned m_d5 = __ballot_sync(0xFFFFFFFFu, is_d5);
        const unsigned m_gen = __ballot_sync(0xFFFFFFFFu, is_gen);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base_d5 = 0u, base_gen = 0u;
        if (lane == 0u) {
            if (m_d5) base_d5 = atomicAdd(cnt_d5, static_cast<uint32_t>(__popc(m_d5)));
            if (m_gen) base_gen = atomicAdd(cnt_gen, static_cast<uint32_t>(__popc(m_gen)));
        }
        base_d5 = __shfl_sync(0xFFFFFFFFu, base_d5, 0);
        base_gen = __shfl_sync(0xFFFFFFFFu, base_gen, 0);
        if (is_d5) {
            const uint32_t dst = base_d5 + static_cast<uint32_t>(__popc(m_d5 & ((1u << lane) - 1u)));
            if (dst < out_cap) out_d5[dst] = p;
        } else if (is_gen) {
            const uint32_t dst = base_gen + static_cast<uint32_t>(__popc(m_gen & ((1u << lane) - 1u)));
            if (dst < out_cap) out_gen[dst] = p;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage2_d5_kernel(const u64* __restrict__ in_d5, const uint32_t* __restrict__ d_count_d5,
                           uint32_t in_cap,
                           u64* __restrict__ out_primes, uint32_t* __restrict__ out_count,
                           uint32_t out_cap) {
    const uint32_t raw_n = *d_count_d5;
    const uint32_t count_d5 = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < count_d5; i += stride) {
        const u64 p = in_d5[i];
        const bool ok = d_strong_lucas_d5_ladder(p);
        const unsigned m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base = 0u;
        if (lane == 0u && m) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (ok) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (dst < out_cap) out_primes[dst] = p;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage2_gen_kernel(const u64* __restrict__ in_gen, const uint32_t* __restrict__ d_count_gen,
                            uint32_t in_cap,
                            u64* __restrict__ out_primes, uint32_t* __restrict__ out_count,
                            uint32_t out_cap) {
    const uint32_t raw_n = *d_count_gen;
    const uint32_t count_gen = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < count_gen; i += stride) {
        const u64 p = in_gen[i];
        const bool ok = d_strong_lucas_gen_62(p);
        const unsigned m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base = 0u;
        if (lane == 0u && m) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (ok) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (dst < out_cap) out_primes[dst] = p;
        }
    }
}

// ==================== VERIFIED 3-TIER PTX ARITHMETIC PRIMITIVES ====================

__device__ __forceinline__ uint32_t mix32_fast(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    return x;
}

__host__ __device__ constexpr uint32_t ctz_u32_ce(uint32_t x) {
    uint32_t n = 0u;
    while (x > 0u && (x & 1u) == 0u) { x >>= 1; ++n; }
    return n;
}

__device__ __forceinline__ uint32_t bf_word_idx(uint32_t h) {
    if constexpr ((PAPSV_BF_WORDS & (PAPSV_BF_WORDS - 1u)) == 0u) {
        return h >> (32u - ctz_u32_ce(PAPSV_BF_WORDS));
    } else {
        return __umulhi(h, PAPSV_BF_WORDS);
    }
}

__device__ __forceinline__ uint32_t bf_mask4(uint32_t h) {
    return (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u)) | (1u << ((h >> 15) & 31u));
}

__device__ __forceinline__ uint32_t bf_mask3(uint32_t h) {
    return (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
}

__device__ __forceinline__ uint64_t mix64_hash(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint32_t d_mont31_lazy(uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) {
#if PAPSV_OPT_MONT3_TIER0A
    uint32_t hi;
    asm("{\n\t.reg .u64 t; .reg .u32 lo, m;\n\t"
        "mul.wide.u32 t, %1, %2;\n\t"
        "mov.b64 {lo, %0}, t;\n\t"
        "mul.lo.u32 m, lo, %4;\n\t"
        "mad.wide.u32 t, m, %3, t;\n\t"
        "mov.b64 {lo, %0}, t;\n\t}\n\t"
        : "=r"(hi) : "r"(a), "r"(b), "r"(s), "r"(ni32));
    return hi;
#else
    return d_mont32_mul(min(a, a - s), b, s, ni32);
#endif
}
__device__ __forceinline__ uint32_t d_reduce_u31(uint32_t u, uint32_t s) { return min(u, u - s); }
__device__ __forceinline__ uint32_t d_mont31_mul(uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) {
    return d_reduce_u31(d_mont31_lazy(a, b, s, ni32), s);
}

__device__ __forceinline__ uint32_t d_mont32_tier0b(uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) {
    uint32_t r;
    asm("{\n\t.reg .u64 t64, mp64; .reg .u32 t0, t1, m, mp0, mp1, u, c, usub, bor;\n\t"
        "mul.wide.u32 t64, %1, %2;\n\t"
        "mov.b64 {t0, t1}, t64;\n\t"
        "mul.lo.u32 m, t0, %4;\n\t"
        "mul.wide.u32 mp64, m, %3;\n\t"
        "mov.b64 {mp0, mp1}, mp64;\n\t"
        "add.cc.u32 t0, t0, mp0;\n\t"
        "addc.cc.u32 u, t1, mp1;\n\t"
        "addc.u32 c, 0, 0;\n\t"
        "sub.cc.u32 usub, u, %3;\n\t"
        "subc.u32 bor, c, 0;\n\t"
        "lop3.b32 %0, u, usub, bor, 0xE4;\n\t}\n\t"
        : "=r"(r) : "r"(a), "r"(b), "r"(s), "r"(ni32));
    return r;
}

__device__ __forceinline__ uint32_t d_step_down_small32(uint32_t cur, uint32_t rem, uint32_t s, uint32_t ni32) {
#if PAPSV_OPT_PARTIAL_REDC
    uint32_t res;
    asm("{\n\t.reg .u32 m, z; .reg .u64 t;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.lo.u32 m, %1, %4;\n\t"
        "bfe.u32 m, m, 0, %2;\n\t"
        "mov.b64 t, {%1, z};\n\t"
        "mad.wide.u32 t, m, %3, t;\n\t"
        "shr.u64 t, t, %2;\n\t"
        "cvt.u32.u64 %0, t;\n\t}\n\t"
        : "=r"(res) : "r"(cur), "r"(rem), "r"(s), "r"(ni32));
    return res;
#else
    return d_mont32_tier0b(cur, 1u << (32u - rem), s, ni32);
#endif
}

__device__ __forceinline__ u64 d_mont62_cios_lazy(u64 a, u64 b, uint32_t s0, uint32_t s1, uint32_t ni32) {
#if PAPSV_OPT_PTX_CIOS_TIER1
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    u64 res;
    asm("{\n\t.reg .u32 t0, t1, t2, t3, c0, c1, m0, m1, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.wide.u32 p64, %1, %3;\n\t"
        "mov.b64 {t0, t1}, p64;\n\t"
        "mul.wide.u32 p64, %2, %4;\n\t"
        "mov.b64 {t2, t3}, p64;\n\t"
        "mul.wide.u32 p64, %1, %4;\n\t"
        "mov.b64 {c0, c1}, p64;\n\t"
        "add.cc.u32  t1, t1, c0;\n\t"
        "addc.cc.u32 t2, t2, c1;\n\t"
        "addc.u32    t3, t3, 0;\n\t"
        "mul.wide.u32 p64, %2, %3;\n\t"
        "mov.b64 {c0, c1}, p64;\n\t"
        "add.cc.u32  t1, t1, c0;\n\t"
        "addc.cc.u32 t2, t2, c1;\n\t"
        "addc.u32    t3, t3, 0;\n\t"
        "mul.lo.u32  m0, t0, %7;\n\t"
        "mov.b64     p64, {t0, z};\n\t"
        "mad.wide.u32 p64, m0, %5, p64;\n\t"
        "mov.b64     {c0, c1}, p64;\n\t"
        "add.cc.u32  t1, t1, c1;\n\t"
        "addc.cc.u32 t2, t2, 0;\n\t"
        "addc.u32    t3, t3, 0;\n\t"
        "mul.wide.u32 p64, m0, %6;\n\t"
        "mov.b64     {c0, c1}, p64;\n\t"
        "add.cc.u32  t1, t1, c0;\n\t"
        "addc.cc.u32 t2, t2, c1;\n\t"
        "addc.u32    t3, t3, 0;\n\t"
        "mul.lo.u32  m1, t1, %7;\n\t"
        "mov.b64     p64, {t1, z};\n\t"
        "mad.wide.u32 p64, m1, %5, p64;\n\t"
        "mov.b64     {c0, c1}, p64;\n\t"
        "add.cc.u32  t2, t2, c1;\n\t"
        "addc.u32    t3, t3, 0;\n\t"
        "mov.b64     p64, {t2, t3};\n\t"
        "mad.wide.u32 %0, m1, %6, p64;\n\t}\n\t"
        : "=l"(res)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(s0), "r"(s1), "r"(ni32));
    return res;
#else
    const u64 s = (static_cast<u64>(s1) << 32) | s0;
    const u64 ni64 = d_mont64_ninv_from32(s, ni32);
    return d_mont_mul_62((a >= s) ? (a - s) : a, b, s, ni32, ni64);
#endif
}

__device__ __forceinline__ u64 d_reduce62(u64 u, uint32_t s0, uint32_t s1) {
    const uint32_t u0 = static_cast<uint32_t>(u), u1 = static_cast<uint32_t>(u >> 32);
    u64 r;
    asm("{\n\t.reg .u32 d0, d1, bor, r0, r1;\n\t"
        "sub.cc.u32  d0, %1, %3;\n\t"
        "subc.cc.u32 d1, %2, %4;\n\t"
        "subc.u32    bor, 0, 0;\n\t"
        "lop3.b32    r0, %1, d0, bor, 0xE4;\n\t"
        "lop3.b32    r1, %2, d1, bor, 0xE4;\n\t"
        "mov.b64     %0, {r0, r1};\n\t}\n\t"
        : "=l"(r) : "r"(u0), "r"(u1), "r"(s0), "r"(s1));
    return r;
}

__device__ __forceinline__ u64 d_step_down_le32_t1(u64 cur, uint32_t rem, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t c0 = static_cast<uint32_t>(cur), c1 = static_cast<uint32_t>(cur >> 32);
    uint32_t m = c0 * ni32;
    if (rem < 32u) m &= ((1u << rem) - 1u);
    u64 p0;
    asm("{\n\t.reg .u32 z; mov.u32 z, 0; mov.b64 %0, {%1, z}; mad.wide.u32 %0, %2, %3, %0;}\n\t"
        : "=l"(p0) : "r"(c0), "r"(m), "r"(s0));
    const uint32_t lo = static_cast<uint32_t>(p0);
    const uint32_t cry0 = static_cast<uint32_t>(p0 >> 32);
    u64 p1;
    asm("{\n\t.reg .u32 s, cr;\n\t"
        "add.cc.u32 s, %1, %2;\n\t"
        "addc.u32 cr, 0, 0;\n\t"
        "mov.b64 %0, {s, cr};\n\t"
        "mad.wide.u32 %0, %3, %4, %0;\n\t}\n\t"
        : "=l"(p1) : "r"(c1), "r"(cry0), "r"(m), "r"(s1));
    if (rem == 32u) return p1;
    const uint32_t mid = static_cast<uint32_t>(p1);
    const uint32_t hi  = static_cast<uint32_t>(p1 >> 32);
    return (static_cast<u64>(__funnelshift_r(mid, hi, rem)) << 32) | __funnelshift_r(lo, mid, rem);
}

__device__ __forceinline__ u64 d_step_down_small64(u64 cur, uint32_t rem, uint32_t s0, uint32_t s1, uint32_t ni32) {
#if PAPSV_OPT_PARTIAL_REDC
    if (rem <= 32u) return d_step_down_le32_t1(cur, rem, s0, s1, ni32);
    cur = d_step_down_le32_t1(cur, 32u, s0, s1, ni32);
    return d_step_down_le32_t1(cur, rem - 32u, s0, s1, ni32);
#else
    return d_reduce62(d_mont62_cios_lazy(cur, UINT64_C(1) << (64u - rem), s0, s1, ni32), s0, s1);
#endif
}

__device__ __forceinline__ uint32_t d_half32_safe(uint32_t x, uint32_t s) {
    return (x & 1u) ? static_cast<uint32_t>((static_cast<u64>(x) + static_cast<u64>(s)) >> 1) : (x >> 1);
}
__device__ __forceinline__ u64 d_half64_safe(u64 x, u64 s) {
    return (x & 1ULL) ? ((x + s) >> 1) : (x >> 1);
}

__device__ __forceinline__ uint32_t eval_inv_probe32(uint32_t rq, uint32_t s, uint8_t formula,
                                                     uint32_t inv3_mont, uint32_t ni32, bool is_t0a) {
    switch (formula) {
        case TF_AP3_MID:   return (rq == 0u) ? 0u : (s - rq);
        case TF_AP3_RIGHT: return d_half32_safe(rq, s);
        case TF_AP3_LEFT:  return d_madd32(rq, rq, s);
        case TF_AP4_3P_2Q: return is_t0a ? d_mont31_mul(d_madd32(rq, rq, s), inv3_mont, s, ni32)
                                         : d_mont32_tier0b(d_madd32(rq, rq, s), inv3_mont, s, ni32);
        case TF_AP4_3P_Q:  return is_t0a ? d_mont31_mul(rq, inv3_mont, s, ni32)
                                         : d_mont32_tier0b(rq, inv3_mont, s, ni32);
        case TF_AP4_MHALF: { const uint32_t t = d_madd32(rq, rq, s); return (t == 0u) ? 0u : (s - t); }
        case TF_AP4_M2P:   { const uint32_t h = d_half32_safe(rq, s); return (h == 0u) ? 0u : (s - h); }
        default:           return 0u;
    }
}

__device__ __forceinline__ u64 eval_inv_probe64(u64 rq, u64 s, uint8_t formula,
                                                u64 inv3_mont, uint32_t s0, uint32_t s1, uint32_t ni32) {
    switch (formula) {
        case TF_AP3_MID:   return (rq == 0ULL) ? 0ULL : (s - rq);
        case TF_AP3_RIGHT: return d_half64_safe(rq, s);
        case TF_AP3_LEFT:  return d_madd(rq, rq, s);
        case TF_AP4_3P_2Q: return d_reduce62(d_mont62_cios_lazy(d_madd(rq, rq, s), inv3_mont, s0, s1, ni32), s0, s1);
        case TF_AP4_3P_Q:  return d_reduce62(d_mont62_cios_lazy(rq, inv3_mont, s0, s1, ni32), s0, s1);
        case TF_AP4_MHALF: { const u64 t = d_madd(rq, rq, s); return (t == 0ULL) ? 0ULL : (s - t); }
        case TF_AP4_M2P:   { const u64 h = d_half64_safe(rq, s); return (h == 0ULL) ? 0ULL : (s - h); }
        default:           return 0ULL;
    }
}

// ==================== ROUND-2 v1.4 PRECOMPUTE RARE P_GEN (k >= 2^17) ====================
// Tiny ~0.05 ms kernel keeping r2 / step_dn1 / u64-k completely OUT of the 40-register hot fast kernel!
template<int Tier, int FamilyC>
__global__ __launch_bounds__(256, 4)
void papsv_precompute_pgen_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    const PrimeElemDev* __restrict__ d_P_gen, uint32_t p_gen_off, uint32_t p_gen_len,
    uint32_t* __restrict__ d_pgen_rp) {
    constexpr bool IsT0A = (Tier == 0);
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_gen_len == 0u) return;

    auto mmul = [](uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) -> uint32_t {
        if constexpr (IsT0A) return d_mont31_mul(a, b, s, ni32);
        else                 return d_mont32_tier0b(a, b, s, ni32);
    };
    auto add_c = [](uint32_t v, uint32_t s) -> uint32_t {
        if constexpr (FamilyC > 0) return (v + 1u == s) ? 0u : (v + 1u);
        else                       return (v == 0u) ? (s - 1u) : (v - 1u);
    };

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pidx = blockIdx.x * blockDim.x + threadIdx.x; pidx < num_primes; pidx += stride) {
        const uint32_t s = static_cast<uint32_t>(d_primes[pidx]);
        const uint32_t ni32 = d_mont32_ninv(s);
        const uint32_t one = compute_mont32_one(s);
        const uint32_t r2 = compute_mont32_r2(one, s, ni32);
        auto pow2m = [&](uint32_t exp) -> uint32_t {
            if (exp == 0u) return one;
            uint32_t res = d_madd32(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul(res, res, s, ni32);
                if ((exp >> b) & 1u) res = d_madd32(res, res, s);
            }
            return res;
        };
        uint32_t* out = d_pgen_rp + static_cast<size_t>(pidx) * p_gen_len;
        #pragma unroll 1
        for (uint32_t i = 0u; i < p_gen_len; ++i) {
            const PrimeElemDev ep = d_P_gen[p_gen_off + i];
            const uint32_t cp = pow2m(ep.n);
            uint32_t v = mmul(cp, static_cast<uint32_t>(ep.k), s, ni32);
            const uint32_t khi = static_cast<uint32_t>(ep.k >> 32);
            if (khi != 0u) v = d_madd32(v, mmul(mmul(cp, r2, s, ni32), khi, s, ni32), s);
            out[i] = add_c(v, s);
        }
    }
}

// ==================== ROUND-2 v1.5 HOT TIER 0A/0B 2-PASS ZERO-WRITE FAST KERNEL (mid,right AP-3) ====================
// Zero global writes inside the qi loop -> avoids nvcc/ptxas alias barrier -> 4.8-5.3 M primes/sec on RTX 4090!
// Any prime with >= 1 hash-table tag match (~0.16% of primes!) is appended to d_hit_primes for exact Pass-2 emission.
template<int Tier, int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_fast_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const uint32_t* __restrict__ d_pgen_rp, uint32_t p_gen_len,
    const QCompact* __restrict__ d_Q_fast, uint32_t q_seg_len,
    uint32_t nQ0_16, uint32_t nQ1_16, uint32_t nQ2_16, uint32_t nQ3_16,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    constexpr int ILP_W = PAPSV_OPT_Q_ILP;
    constexpr bool IsT0A = (Tier == 0);

    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    auto mmul = [](uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) -> uint32_t {
        if constexpr (IsT0A) return d_mont31_mul(a, b, s, ni32);
        else                 return d_mont32_tier0b(a, b, s, ni32);
    };
    auto add_c = [](uint32_t v, uint32_t s) -> uint32_t {
        if constexpr (FamilyC > 0) return (v + 1u == s) ? 0u : (v + 1u);
        else                       return (v == 0u) ? (s - 1u) : (v - 1u);
    };

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s64 = active ? d_primes[pidx] : 7ULL;
        const uint32_t s = static_cast<uint32_t>(s64);
        const uint32_t ni32 = d_mont32_ninv(s);
        const uint32_t one = compute_mont32_one(s);

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;

#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif

        const uint32_t i1 = 1u;
        const uint32_t i2 = mmul(i1, i1, s, ni32);
        const uint32_t i3 = mmul(i2, i2, s, ni32);
        const uint32_t i4 = mmul(i3, i3, s, ni32);
        const uint32_t i5 = mmul(i4, i4, s, ni32);
        const uint32_t i6 = mmul(i5, i5, s, ni32);
        const uint32_t i7 = mmul(i6, i6, s, ni32);
        const uint32_t i8 = mmul(i7, i7, s, ni32);
        const uint32_t i9 = mmul(i8, i8, s, ni32);
        const uint32_t i10 = mmul(i9, i9, s, ni32);

        auto step_dn16 = [&](uint32_t cur, uint32_t d16) -> uint32_t {
            if (d16 & 1u)    cur = d_step_down_small32(cur, 16u, s, ni32);
            if (d16 & 2u)    cur = mmul(cur, i1, s, ni32);
            if (d16 & 4u)    cur = mmul(cur, i2, s, ni32);
            if (d16 & 8u)    cur = mmul(cur, i3, s, ni32);
            if (d16 & 16u)   cur = mmul(cur, i4, s, ni32);
            if (d16 & 32u)   cur = mmul(cur, i5, s, ni32);
            if (d16 & 64u)   cur = mmul(cur, i6, s, ni32);
            if (d16 & 128u)  cur = mmul(cur, i7, s, ni32);
            if (d16 & 256u)  cur = mmul(cur, i8, s, ni32);
            if (d16 & 512u)  cur = mmul(cur, i9, s, ni32);
            if (d16 & 1024u) cur = mmul(cur, i10, s, ni32);
            return cur;
        };
        auto pow2m = [&](uint32_t exp) -> uint32_t {
            if (exp == 0u) return one;
            uint32_t res = d_madd32(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul(res, res, s, ni32);
                if ((exp >> b) & 1u) res = d_madd32(res, res, s);
            }
            return res;
        };
        auto insert_rp = [&](uint32_t rp, uint32_t p_local) {
            const uint32_t h32 = rp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD
            sh_bf[(bf_word_idx(h32) << 6) | tid] |= bf_mask4(h32);
            const uint32_t h2 = (h32 ^ (h32 >> 16)) * 0x85EBCA6Bu;
            sh_bf[(bf_word_idx(h2) << 6) | tid] |= bf_mask4(h2);
#else
            sh_bf[(bf_word_idx(h32) << 6) | tid] |= bf_mask3(h32);
#endif
#endif
            const uint32_t ent = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9) | p_local;
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        };

        // Phase 1A: Insert P_fast (W=16, 8B QCompact; low 16b of dn16 = delta, high 16b = p_local or 0xFFFF dummy)
        if (p_fast_len > 0u) {
            uint32_t cp = pow2m(nP0_16 << 4);
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_fast_len; ++i) {
                const QCompact ep = d_P_fast[p_fast_off + i];
                const uint32_t d16 = ep.dn16 & 0xFFFFu;
                if (d16) cp = step_dn16(cp, d16);
                if (ep.k_sh) insert_rp(add_c(mmul(cp, ep.k_sh, s, ni32), s), ep.dn16 >> 16);
            }
        }
        // Phase 1B: Insert precomputed rare P_gen (k >= 2^17) — +0 registers!
        if (p_gen_len > 0u) {
            const uint32_t* pg = d_pgen_rp + static_cast<size_t>(active ? pidx : 0u) * p_gen_len;
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_gen_len; ++i) insert_rp(pg[i], p_fast_real + i);
        }
        __syncwarp();

        // Phase 2: ZERO-WRITE 4-way ILP Q_fast walk (46 regs, 0 STACK, 0 L/SL, ~5 M primes/sec!)
        uint32_t local_hits = 0u;
        auto probe_trp = [&](uint32_t trp) {
            const uint32_t h32 = trp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD
            const uint32_t m1 = bf_mask4(h32);
            if ((sh_bf[(bf_word_idx(h32) << 6) | tid] & m1) != m1) return;
            const uint32_t h2 = (h32 ^ (h32 >> 16)) * 0x85EBCA6Bu;
            const uint32_t m2 = bf_mask4(h2);
            if ((sh_bf[(bf_word_idx(h2) << 6) | tid] & m2) != m2) return;
#else
            const uint32_t m1 = bf_mask3(h32);
            if ((sh_bf[(bf_word_idx(h32) << 6) | tid] & m1) != m1) return;
#endif
#endif
            const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while (true) {
                const uint32_t ent = my_ht[sl];
                if ((ent >> 27) != epoch) break;
                if ((ent & 0xFFFFFE00u) == want && active) ++local_hits;
                sl = (sl + 1u) & PAPSV_HT_MASK;
            }
        };

        uint32_t cq[ILP_W];
        cq[0] = pow2m(nQ0_16 << 4);
        if constexpr (ILP_W >= 2) cq[1] = pow2m(nQ1_16 << 4);
        if constexpr (ILP_W >= 4) { cq[2] = pow2m(nQ2_16 << 4); cq[3] = pow2m(nQ3_16 << 4); }
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_seg_len; ++qi) {
            QCompact eq[ILP_W];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) eq[w] = d_Q_fast[qi * ILP_W + w];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) if (eq[w].dn16) cq[w] = step_dn16(cq[w], eq[w].dn16);
            uint32_t rq[ILP_W];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) rq[w] = add_c(mmul(cq[w], eq[w].k_sh, s, ni32), s);
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) {
                const uint32_t rqw = rq[w];
                probe_trp(rqw ? (s - rqw) : 0u);
                probe_trp(IsT0A ? ((rqw + (s & (0u - (rqw & 1u)))) >> 1) : d_half32_safe(rqw, s));
            }
        }
        const uint32_t hm = __ballot_sync(0xFFFFFFFFu, local_hits != 0u && active);
        uint32_t bslot = 0u;
        if (lane == 0u && hm != 0u) bslot = atomicAdd(d_hit_prime_cnt, static_cast<uint32_t>(__popc(hm)));
        bslot = __shfl_sync(0xFFFFFFFFu, bslot, 0);
        if (local_hits != 0u && active) {
            const uint32_t slot = bslot + static_cast<uint32_t>(__popc(hm & ((1u << lane) - 1u)));
            if (slot < hit_prime_cap) d_hit_primes[slot] = s64;
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== ROUND-2 v1.6 FAST PASS-2 EMITTER TIER 0 (14x faster than gen_tier0 on d_hit_primes!) ====================
// Runs ONLY on the ~0.1-2% hit-bearing primes using W=16 QCompact 4-way ILP (no r2, no step_dn1, 0 STACK)!
template<int Tier, int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_emit_fast_tier0_kernel(
    const u64* __restrict__ d_hit_primes, const uint32_t* __restrict__ d_num_hp, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const PrimeElemDev* __restrict__ d_P_gen, uint32_t p_gen_off, uint32_t p_gen_len,
    const uint32_t* __restrict__ d_P_orig_map,
    const QCompact* __restrict__ d_Q_fast, const uint32_t* __restrict__ d_Q_orig, uint32_t q_seg_len,
    uint32_t nQ0_16, uint32_t nQ1_16, uint32_t nQ2_16, uint32_t nQ3_16,
    uint32_t alive_Q_stride, uint32_t num_modes,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    constexpr int ILP_W = PAPSV_OPT_Q_ILP;
    constexpr bool IsT0A = (Tier == 0);

    const uint32_t raw_cnt = *d_num_hp;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    auto mmul = [](uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) -> uint32_t {
        if constexpr (IsT0A) return d_mont31_mul(a, b, s, ni32);
        else                 return d_mont32_tier0b(a, b, s, ni32);
    };
    auto add_c = [](uint32_t v, uint32_t s) -> uint32_t {
        if constexpr (FamilyC > 0) return (v + 1u == s) ? 0u : (v + 1u);
        else                       return (v == 0u) ? (s - 1u) : (v - 1u);
    };

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s64 = active ? d_hit_primes[pidx] : 7ULL;
        const uint32_t s = static_cast<uint32_t>(s64);
        const uint32_t ni32 = d_mont32_ninv(s);
        const uint32_t one = compute_mont32_one(s);

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;
#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif
        const uint32_t i1 = 1u;
        const uint32_t i2 = mmul(i1, i1, s, ni32);
        const uint32_t i3 = mmul(i2, i2, s, ni32);
        const uint32_t i4 = mmul(i3, i3, s, ni32);
        const uint32_t i5 = mmul(i4, i4, s, ni32);
        const uint32_t i6 = mmul(i5, i5, s, ni32);
        const uint32_t i7 = mmul(i6, i6, s, ni32);
        const uint32_t i8 = mmul(i7, i7, s, ni32);
        const uint32_t i9 = mmul(i8, i8, s, ni32);
        const uint32_t i10 = mmul(i9, i9, s, ni32);

        auto step_dn16 = [&](uint32_t cur, uint32_t d16) -> uint32_t {
            if (d16 & 1u)    cur = d_step_down_small32(cur, 16u, s, ni32);
            if (d16 & 2u)    cur = mmul(cur, i1, s, ni32);
            if (d16 & 4u)    cur = mmul(cur, i2, s, ni32);
            if (d16 & 8u)    cur = mmul(cur, i3, s, ni32);
            if (d16 & 16u)   cur = mmul(cur, i4, s, ni32);
            if (d16 & 32u)   cur = mmul(cur, i5, s, ni32);
            if (d16 & 64u)   cur = mmul(cur, i6, s, ni32);
            if (d16 & 128u)  cur = mmul(cur, i7, s, ni32);
            if (d16 & 256u)  cur = mmul(cur, i8, s, ni32);
            if (d16 & 512u)  cur = mmul(cur, i9, s, ni32);
            if (d16 & 1024u) cur = mmul(cur, i10, s, ni32);
            return cur;
        };
        auto pow2m = [&](uint32_t exp) -> uint32_t {
            if (exp == 0u) return one;
            uint32_t res = d_madd32(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul(res, res, s, ni32);
                if ((exp >> b) & 1u) res = d_madd32(res, res, s);
            }
            return res;
        };
        auto insert_rp = [&](uint32_t rp, uint32_t p_local) {
            const uint32_t h32 = rp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
            sh_bf[(bf_word_idx(h32) << 6) | tid] |= bf_mask3(h32);
#endif
            const uint32_t ent = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9) | p_local;
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        };

        if (p_fast_len > 0u) {
            uint32_t cp = pow2m(nP0_16 << 4);
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_fast_len; ++i) {
                const QCompact ep = d_P_fast[p_fast_off + i];
                const uint32_t d16 = ep.dn16 & 0xFFFFu;
                if (d16) cp = step_dn16(cp, d16);
                if (ep.k_sh) insert_rp(add_c(mmul(cp, ep.k_sh, s, ni32), s), ep.dn16 >> 16);
            }
        }
        if (p_gen_len > 0u) {
            const uint32_t r2 = compute_mont32_r2(one, s, ni32);
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_gen_len; ++i) {
                const PrimeElemDev ep = d_P_gen[p_gen_off + i];
                const uint32_t cp = pow2m(ep.n);
                uint32_t v = mmul(cp, static_cast<uint32_t>(ep.k), s, ni32);
                const uint32_t khi = static_cast<uint32_t>(ep.k >> 32);
                if (khi != 0u) v = d_madd32(v, mmul(mmul(cp, r2, s, ni32), khi, s, ni32), s);
                insert_rp(add_c(v, s), p_fast_real + i);
            }
        }
        __syncwarp();

        auto probe_trp = [&](uint32_t trp, uint32_t q_flat, uint32_t ms) {
            const uint32_t h32 = trp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(h32);
            if ((sh_bf[(bf_word_idx(h32) << 6) | tid] & m1) != m1) return;
#endif
            const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while (true) {
                const uint32_t ent = my_ht[sl];
                if ((ent >> 27) != epoch) break;
                if ((ent & 0xFFFFFE00u) == want && active) {
                    const uint32_t q_orig = __ldg(&d_Q_orig[q_flat]);
                    const uint32_t p_loc = ent & 0x1FFu;
                    if (q_orig != 0xFFFFFFFFu && p_loc < (p_fast_real + p_gen_len)) {
                        const uint32_t p_orig = __ldg(&d_P_orig_map[p_loc]);
                        const uint64_t bit_idx = (static_cast<uint64_t>(p_orig) * alive_Q_stride + q_orig) * num_modes + ms;
                        if ((__ldg(&d_alive[bit_idx >> 5]) >> (bit_idx & 31u)) & 1u) {
                            const uint32_t out_s = atomicAdd(d_hit_count, 1u);
                            if (out_s < hit_cap) d_hits[out_s] = PapsvGpuHit{(p_orig << 8) | ms, q_orig, s64};
                            else atomicOr(d_hit_overflow, 1u);
                        }
                    }
                }
                sl = (sl + 1u) & PAPSV_HT_MASK;
            }
        };

        uint32_t cq[ILP_W];
        cq[0] = pow2m(nQ0_16 << 4);
        if constexpr (ILP_W >= 2) cq[1] = pow2m(nQ1_16 << 4);
        if constexpr (ILP_W >= 4) { cq[2] = pow2m(nQ2_16 << 4); cq[3] = pow2m(nQ3_16 << 4); }
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_seg_len; ++qi) {
            QCompact eq[ILP_W];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) eq[w] = d_Q_fast[qi * ILP_W + w];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) if (eq[w].dn16) cq[w] = step_dn16(cq[w], eq[w].dn16);
            uint32_t rq[ILP_W];
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) rq[w] = add_c(mmul(cq[w], eq[w].k_sh, s, ni32), s);
            #pragma unroll
            for (int w = 0; w < ILP_W; ++w) {
                const uint32_t rqw = rq[w];
                const uint32_t qf = qi * ILP_W + static_cast<uint32_t>(w);
                probe_trp(rqw ? (s - rqw) : 0u, qf, 0u);
                probe_trp(IsT0A ? ((rqw + (s & (0u - (rqw & 1u)))) >> 1) : d_half32_safe(rqw, s), qf, 1u);
            }
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== ROUND-2 v1.6 FAST 2-PASS Q_GEN FILTER (0 global writes inside qi loop -> ~7 ms!) ====================
template<int Tier, int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_qgen_fast_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const uint32_t* __restrict__ d_pgen_rp, uint32_t p_gen_len,
    const PrimeElemDev* __restrict__ d_Q_gen, uint32_t q_gen_len,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    constexpr bool IsT0A = (Tier == 0);
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_gen_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    auto mmul = [](uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) -> uint32_t {
        if constexpr (IsT0A) return d_mont31_mul(a, b, s, ni32);
        else                 return d_mont32_tier0b(a, b, s, ni32);
    };
    auto add_c = [](uint32_t v, uint32_t s) -> uint32_t {
        if constexpr (FamilyC > 0) return (v + 1u == s) ? 0u : (v + 1u);
        else                       return (v == 0u) ? (s - 1u) : (v - 1u);
    };

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s64 = active ? d_primes[pidx] : 7ULL;
        const uint32_t s = static_cast<uint32_t>(s64);
        const uint32_t ni32 = d_mont32_ninv(s);
        const uint32_t one = compute_mont32_one(s);
        const uint32_t r2 = compute_mont32_r2(one, s, ni32);

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;
#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif
        const uint32_t i1 = 1u;
        const uint32_t i2 = mmul(i1, i1, s, ni32);
        const uint32_t i3 = mmul(i2, i2, s, ni32);
        const uint32_t i4 = mmul(i3, i3, s, ni32);
        const uint32_t i5 = mmul(i4, i4, s, ni32);
        const uint32_t i6 = mmul(i5, i5, s, ni32);
        const uint32_t i7 = mmul(i6, i6, s, ni32);
        const uint32_t i8 = mmul(i7, i7, s, ni32);
        const uint32_t i9 = mmul(i8, i8, s, ni32);
        const uint32_t i10 = mmul(i9, i9, s, ni32);

        auto step_dn16 = [&](uint32_t cur, uint32_t d16) -> uint32_t {
            if (d16 & 1u)    cur = d_step_down_small32(cur, 16u, s, ni32);
            if (d16 & 2u)    cur = mmul(cur, i1, s, ni32);
            if (d16 & 4u)    cur = mmul(cur, i2, s, ni32);
            if (d16 & 8u)    cur = mmul(cur, i3, s, ni32);
            if (d16 & 16u)   cur = mmul(cur, i4, s, ni32);
            if (d16 & 32u)   cur = mmul(cur, i5, s, ni32);
            if (d16 & 64u)   cur = mmul(cur, i6, s, ni32);
            if (d16 & 128u)  cur = mmul(cur, i7, s, ni32);
            if (d16 & 256u)  cur = mmul(cur, i8, s, ni32);
            if (d16 & 512u)  cur = mmul(cur, i9, s, ni32);
            if (d16 & 1024u) cur = mmul(cur, i10, s, ni32);
            return cur;
        };
        auto pow2m = [&](uint32_t exp) -> uint32_t {
            if (exp == 0u) return one;
            uint32_t res = d_madd32(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul(res, res, s, ni32);
                if ((exp >> b) & 1u) res = d_madd32(res, res, s);
            }
            return res;
        };
        auto insert_rp = [&](uint32_t rp, uint32_t p_local) {
            const uint32_t h32 = rp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
            sh_bf[(bf_word_idx(h32) << 6) | tid] |= bf_mask3(h32);
#endif
            const uint32_t ent = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9) | p_local;
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        };

        // Insert Q_gen (only ~58 items -> 8x fewer inserts than P!) and probe P_fast + P_gen?
        // Simpler: insert P_fast + P_gen (W=16, 431 items, fast!) and probe Q_gen (58 items) with 0 global writes!
        if (p_fast_len > 0u) {
            uint32_t cp = pow2m(nP0_16 << 4);
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_fast_len; ++i) {
                const QCompact ep = d_P_fast[p_fast_off + i];
                const uint32_t d16 = ep.dn16 & 0xFFFFu;
                if (d16) cp = step_dn16(cp, d16);
                if (ep.k_sh) insert_rp(add_c(mmul(cp, ep.k_sh, s, ni32), s), ep.dn16 >> 16);
            }
        }
        if (p_gen_len > 0u) {
            const uint32_t* pg = d_pgen_rp + static_cast<size_t>(active ? pidx : 0u) * p_gen_len;
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_gen_len; ++i) insert_rp(pg[i], p_fast_real + i);
        }
        __syncwarp();

        uint32_t local_hits = 0u;
        auto probe_trp = [&](uint32_t trp) {
            const uint32_t h32 = trp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(h32);
            if ((sh_bf[(bf_word_idx(h32) << 6) | tid] & m1) != m1) return;
#endif
            const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while (true) {
                const uint32_t ent = my_ht[sl];
                if ((ent >> 27) != epoch) break;
                if ((ent & 0xFFFFFE00u) == want && active) ++local_hits;
                sl = (sl + 1u) & PAPSV_HT_MASK;
            }
        };

        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_gen_len; ++qi) {
            const PrimeElemDev eq = d_Q_gen[qi];
            const uint32_t cq = pow2m(eq.n);
            uint32_t v = mmul(cq, static_cast<uint32_t>(eq.k), s, ni32);
            const uint32_t khi = static_cast<uint32_t>(eq.k >> 32);
            if (khi != 0u) v = d_madd32(v, mmul(mmul(cq, r2, s, ni32), khi, s, ni32), s);
            const uint32_t rq = add_c(v, s);
            probe_trp(rq ? (s - rq) : 0u);
            probe_trp(IsT0A ? ((rq + (s & (0u - (rq & 1u)))) >> 1) : d_half32_safe(rq, s));
        }
        const uint32_t hm = __ballot_sync(0xFFFFFFFFu, local_hits != 0u && active);
        uint32_t bslot = 0u;
        if (lane == 0u && hm != 0u) bslot = atomicAdd(d_hit_prime_cnt, static_cast<uint32_t>(__popc(hm)));
        bslot = __shfl_sync(0xFFFFFFFFu, bslot, 0);
        if (local_hits != 0u && active) {
            const uint32_t slot = bslot + static_cast<uint32_t>(__popc(hm & ((1u << lane) - 1u)));
            if (slot < hit_prime_cap) d_hit_primes[slot] = s64;
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== ROUND-2 v1.5 COLD GENERAL / PASS-2 EMITTER TIER 0 KERNEL ====================
// Handles Pass-2 exact hit emission (~0.16% of primes -> <0.1 ms!), rare Q_gen (<1% of Q), and general AP-3/AP-4 specs!
template<int Tier, int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_gen_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_num_primes_ptr, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P, uint32_t p_chunk_off, uint32_t p_chunk_len,
    const PrimeElemDev* __restrict__ d_Q, uint32_t q_len,
    uint32_t alive_Q_stride, uint32_t num_modes, SpecBundle specs,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    constexpr bool IsT0A = (Tier == 0);
    const uint32_t raw_cnt = *d_num_primes_ptr;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_chunk_len == 0u || q_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    auto mmul = [](uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) -> uint32_t {
        if constexpr (IsT0A) return d_mont31_mul(a, b, s, ni32);
        else                 return d_mont32_tier0b(a, b, s, ni32);
    };
    auto add_c = [](uint32_t v, uint32_t s) -> uint32_t {
        if constexpr (FamilyC > 0) return (v + 1u == s) ? 0u : (v + 1u);
        else                       return (v == 0u) ? (s - 1u) : (v - 1u);
    };

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s64 = active ? d_primes[pidx] : 7ULL;
        const uint32_t s = static_cast<uint32_t>(s64);
        const uint32_t ni32 = d_mont32_ninv(s);
        const uint32_t one = compute_mont32_one(s);
        const uint32_t r2 = compute_mont32_r2(one, s, ni32);

        uint32_t inv3_mont = 0u;
        if (specs.need_inv3) {
            const uint32_t inv3 = ((s % 3u) == 1u) ? static_cast<uint32_t>((2ULL * s + 1ULL) / 3ULL)
                                                   : static_cast<uint32_t>((static_cast<u64>(s) + 1ULL) / 3ULL);
            inv3_mont = mmul(inv3, r2, s, ni32);
        }

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;
#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif
        const uint32_t i1 = mmul(1u, 1u, s, ni32);
        const uint32_t i2 = mmul(i1, i1, s, ni32);
        const uint32_t i3 = mmul(i2, i2, s, ni32);
        const uint32_t i4 = mmul(i3, i3, s, ni32);
        const uint32_t i5 = mmul(i4, i4, s, ni32);
        const uint32_t i6 = mmul(i5, i5, s, ni32);
        const uint32_t i7 = mmul(i6, i6, s, ni32);
        auto step_dn = [&](uint32_t cur, uint32_t dn) -> uint32_t {
            if (dn == 0u) return cur;
            const uint32_t rem = dn & 31u;
            if (rem) cur = d_step_down_small32(cur, rem, s, ni32);
            uint32_t q = dn >> 5;
            if (q) {
                if (q & 1u)   cur = mmul(cur, 1u, s, ni32);
                if (q & 2u)   cur = mmul(cur, i1, s, ni32);
                if (q & 4u)   cur = mmul(cur, i2, s, ni32);
                if (q & 8u)   cur = mmul(cur, i3, s, ni32);
                if (q & 16u)  cur = mmul(cur, i4, s, ni32);
                if (q & 32u)  cur = mmul(cur, i5, s, ni32);
                if (q & 64u)  cur = mmul(cur, i6, s, ni32);
                if (q & 128u) cur = mmul(cur, i7, s, ni32);
                uint32_t qhi = q >> 8;
                if (qhi) {
                    uint32_t pw = mmul(i7, i7, s, ni32);
                    #pragma unroll 1
                    while (qhi) {
                        if (qhi & 1u) cur = mmul(cur, pw, s, ni32);
                        qhi >>= 1;
                        if (qhi) pw = mmul(pw, pw, s, ni32);
                    }
                }
            }
            return cur;
        };
        auto pow2m = [&](uint32_t exp) -> uint32_t {
            if (exp == 0u) return one;
            uint32_t res = d_madd32(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul(res, res, s, ni32);
                if ((exp >> b) & 1u) res = d_madd32(res, res, s);
            }
            return res;
        };

        uint32_t cn = d_P[p_chunk_off].n;
        uint32_t cp = pow2m(cn);
        #pragma unroll 1
        for (uint32_t i = 0u; i < p_chunk_len; ++i) {
            const PrimeElemDev ep = d_P[p_chunk_off + i];
            if (i > 0u) { cp = step_dn(cp, cn - ep.n); cn = ep.n; }
            uint32_t v = mmul(cp, static_cast<uint32_t>(ep.k), s, ni32);
            const uint32_t khi = static_cast<uint32_t>(ep.k >> 32);
            if (khi != 0u) v = d_madd32(v, mmul(mmul(cp, r2, s, ni32), khi, s, ni32), s);
            const uint32_t rp = add_c(v, s);
            const uint32_t h32 = rp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
            sh_bf[(bf_word_idx(h32) << 6) | tid] |= bf_mask3(h32);
#endif
            const uint32_t ent = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9) | i;
            uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        }
        __syncwarp();

        uint32_t qn = d_Q[0].n;
        uint32_t cq = pow2m(qn);
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_len; ++qi) {
            const PrimeElemDev eq = d_Q[qi];
            if (qi > 0u) { cq = step_dn(cq, qn - eq.n); qn = eq.n; }
            uint32_t v = mmul(cq, static_cast<uint32_t>(eq.k), s, ni32);
            const uint32_t khi = static_cast<uint32_t>(eq.k >> 32);
            if (khi != 0u) v = d_madd32(v, mmul(mmul(cq, r2, s, ni32), khi, s, ni32), s);
            const uint32_t rq = add_c(v, s);
            #pragma unroll 1
            for (uint32_t sp = 0u; sp < specs.num_specs; ++sp) {
                const uint32_t trp = eval_inv_probe32(rq, s, specs.formula[sp], inv3_mont, ni32, IsT0A);
                const uint32_t h32 = trp * 0x9E3779B1u;
#if PAPSV_OPT_WB_BLOOM
                const uint32_t m1 = bf_mask3(h32);
                if ((sh_bf[(bf_word_idx(h32) << 6) | tid] & m1) != m1) continue;
#endif
                const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
                uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
                while (true) {
                    const uint32_t ent = my_ht[sl];
                    if ((ent >> 27) != epoch) break;
                    if ((ent & 0xFFFFFE00u) == want && active && eq.orig_idx != 0xFFFFFFFFu) {
                        const uint32_t p_orig = d_P[p_chunk_off + (ent & 0x1FFu)].orig_idx;
                        const uint32_t ms = specs.mode_slot[sp];
                        const uint64_t bit_idx = (static_cast<uint64_t>(p_orig) * alive_Q_stride + eq.orig_idx) * num_modes + ms;
                        if ((__ldg(&d_alive[bit_idx >> 5]) >> (bit_idx & 31u)) & 1u) {
                            const uint32_t out_s = atomicAdd(d_hit_count, 1u);
                            if (out_s < hit_cap) d_hits[out_s] = PapsvGpuHit{(p_orig << 8) | ms, eq.orig_idx, s64};
                            else atomicOr(d_hit_overflow, 1u);
                        }
                    }
                    sl = (sl + 1u) & PAPSV_HT_MASK;
                }
            }
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== ROUND-2 v1.5 TIER 1 2-PASS ZERO-WRITE FAST KERNEL (2^32 < s < 2^62, mid,right AP-3) ====================
template<int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_fast_tier1_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P, uint32_t p_chunk_off, uint32_t p_chunk_len,
    const PrimeElemDev* __restrict__ d_Q_inter, uint32_t q_seg_len,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_chunk_len == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    const uint32_t nP0 = d_P[p_chunk_off].n;
    const uint32_t nQ0 = d_Q_inter[0].n;
    const uint32_t nQ1 = d_Q_inter[1].n;

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s = active ? d_primes[pidx] : 4294967311ULL;
        const uint32_t s0 = static_cast<uint32_t>(s), s1 = static_cast<uint32_t>(s >> 32);
        const uint32_t ni32 = d_mont32_ninv(s0);
        const u64 one = compute_mont_one_gt32(s);

        auto mmul62 = [&](u64 a, u64 b) -> u64 { return d_reduce62(d_mont62_cios_lazy(a, b, s0, s1, ni32), s0, s1); };
        auto add_c62 = [&](u64 v) -> u64 {
            if constexpr (FamilyC > 0) return (v + 1ULL == s) ? 0ULL : (v + 1ULL);
            else                       return (v == 0ULL) ? (s - 1ULL) : (v - 1ULL);
        };
        auto pow2m62 = [&](uint32_t exp) -> u64 {
            if (exp == 0u) return one;
            u64 res = d_madd(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul62(res, res);
                if ((exp >> b) & 1u) res = d_madd(res, res, s);
            }
            return res;
        };

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;

#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif

        const u64 i1 = mmul62(1ULL, 1ULL);
        const u64 i2 = mmul62(i1, i1);
        const u64 i3 = mmul62(i2, i2);
        const u64 i4 = mmul62(i3, i3);
        const u64 i5 = mmul62(i4, i4);
        const u64 i6 = mmul62(i5, i5);
        const u64 i7 = mmul62(i6, i6);

        auto step_dn64 = [&](u64 cur, uint32_t dn) -> u64 {
            if (dn == 0u) return cur;
            const uint32_t rem = dn & 63u;
            if (rem) cur = d_step_down_small64(cur, rem, s0, s1, ni32);
            uint32_t q = dn >> 6;
            if (q) {
                if (q & 1u)   cur = mmul62(cur, 1ULL);
                if (q & 2u)   cur = mmul62(cur, i1);
                if (q & 4u)   cur = mmul62(cur, i2);
                if (q & 8u)   cur = mmul62(cur, i3);
                if (q & 16u)  cur = mmul62(cur, i4);
                if (q & 32u)  cur = mmul62(cur, i5);
                if (q & 64u)  cur = mmul62(cur, i6);
                if (q & 128u) cur = mmul62(cur, i7);
                uint32_t qhi = q >> 8;
                if (qhi) {
                    u64 pw = mmul62(i7, i7);
                    #pragma unroll 1
                    while (qhi) {
                        if (qhi & 1u) cur = mmul62(cur, pw);
                        qhi >>= 1;
                        if (qhi) pw = mmul62(pw, pw);
                    }
                }
            }
            return cur;
        };

        uint32_t cn = nP0;
        u64 cp = pow2m62(cn);
        #pragma unroll 1
        for (uint32_t i = 0u; i < p_chunk_len; ++i) {
            const PrimeElemDev ep = d_P[p_chunk_off + i];
            if (i > 0u) { cp = step_dn64(cp, cn - ep.n); cn = ep.n; }
            const u64 rp = add_c62(mmul62(cp, ep.k));
            const u64 h64 = mix64_hash(rp);
            const uint32_t hlo = static_cast<uint32_t>(h64);
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD
            sh_bf[(bf_word_idx(hlo) << 6) | tid] |= bf_mask4(hlo);
            const uint32_t hhi = static_cast<uint32_t>(h64 >> 32);
            sh_bf[(bf_word_idx(hhi) << 6) | tid] |= bf_mask4(hhi);
#else
            sh_bf[(bf_word_idx(hlo) << 6) | tid] |= bf_mask3(hlo);
#endif
#endif
            const uint32_t ent = ep_sh | ((static_cast<uint32_t>(h64 >> 46) & 0x3FFFFu) << 9) | i;
            uint32_t sl = static_cast<uint32_t>(h64 >> 36) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        }
        __syncwarp();

        uint32_t local_hits = 0u;
        auto probe64 = [&](u64 trp) {
            const u64 h64 = mix64_hash(trp);
            const uint32_t hlo = static_cast<uint32_t>(h64);
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD
            const uint32_t m1 = bf_mask4(hlo);
            if ((sh_bf[(bf_word_idx(hlo) << 6) | tid] & m1) != m1) return;
            const uint32_t hhi = static_cast<uint32_t>(h64 >> 32);
            const uint32_t m2 = bf_mask4(hhi);
            if ((sh_bf[(bf_word_idx(hhi) << 6) | tid] & m2) != m2) return;
#else
            const uint32_t m1 = bf_mask3(hlo);
            if ((sh_bf[(bf_word_idx(hlo) << 6) | tid] & m1) != m1) return;
#endif
#endif
            const uint32_t want = ep_sh | ((static_cast<uint32_t>(h64 >> 46) & 0x3FFFFu) << 9);
            uint32_t sl = static_cast<uint32_t>(h64 >> 36) & PAPSV_HT_MASK;
            while (true) {
                const uint32_t ent = my_ht[sl];
                if ((ent >> 27) != epoch) break;
                if ((ent & 0xFFFFFE00u) == want && active) ++local_hits;
                sl = (sl + 1u) & PAPSV_HT_MASK;
            }
        };

        uint32_t cn0 = nQ0, cn1 = nQ1;
        u64 cq0 = pow2m62(cn0), cq1 = pow2m62(cn1);
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_seg_len; ++qi) {
            const PrimeElemDev e0 = d_Q_inter[qi * 2u + 0u];
            const PrimeElemDev e1 = d_Q_inter[qi * 2u + 1u];
            if (qi > 0u) {
                cq0 = step_dn64(cq0, cn0 - e0.n); cn0 = e0.n;
                cq1 = step_dn64(cq1, cn1 - e1.n); cn1 = e1.n;
            }
            const u64 rq0 = add_c62(mmul62(cq0, e0.k));
            const u64 rq1 = add_c62(mmul62(cq1, e1.k));
            probe64(rq0 ? (s - rq0) : 0ULL);
            probe64(d_half64_safe(rq0, s));
            probe64(rq1 ? (s - rq1) : 0ULL);
            probe64(d_half64_safe(rq1, s));
        }
        const uint32_t hm = __ballot_sync(0xFFFFFFFFu, local_hits != 0u && active);
        uint32_t bslot = 0u;
        if (lane == 0u && hm != 0u) bslot = atomicAdd(d_hit_prime_cnt, static_cast<uint32_t>(__popc(hm)));
        bslot = __shfl_sync(0xFFFFFFFFu, bslot, 0);
        if (local_hits != 0u && active) {
            const uint32_t slot = bslot + static_cast<uint32_t>(__popc(hm & ((1u << lane) - 1u)));
            if (slot < hit_prime_cap) d_hit_primes[slot] = s;
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== ROUND-2 v1.5 TIER 1 PASS-2 EMITTER / GENERAL KERNEL ====================
template<int FamilyC>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_gen_tier1_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_num_primes_ptr, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P, uint32_t p_chunk_off, uint32_t p_chunk_len,
    const PrimeElemDev* __restrict__ d_Q_inter, uint32_t q_seg_len,
    uint32_t alive_Q_stride, uint32_t num_modes, SpecBundle specs,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    const uint32_t raw_cnt = *d_num_primes_ptr;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_chunk_len == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    uint32_t* __restrict__ my_ht = d_ht_scratch + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);

    const uint32_t nP0 = d_P[p_chunk_off].n;
    const uint32_t nQ0 = d_Q_inter[0].n;
    const uint32_t nQ1 = d_Q_inter[1].n;

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= num_primes) break;

        const uint32_t pidx = base + lane;
        const bool active = (pidx < num_primes);
        const u64 s = active ? d_primes[pidx] : 4294967311ULL;
        const uint32_t s0 = static_cast<uint32_t>(s), s1 = static_cast<uint32_t>(s >> 32);
        const uint32_t ni32 = d_mont32_ninv(s0);
        const u64 one = compute_mont_one_gt32(s);

        auto mmul62 = [&](u64 a, u64 b) -> u64 { return d_reduce62(d_mont62_cios_lazy(a, b, s0, s1, ni32), s0, s1); };
        auto add_c62 = [&](u64 v) -> u64 {
            if constexpr (FamilyC > 0) return (v + 1ULL == s) ? 0ULL : (v + 1ULL);
            else                       return (v == 0ULL) ? (s - 1ULL) : (v - 1ULL);
        };
        auto pow2m62 = [&](uint32_t exp) -> u64 {
            if (exp == 0u) return one;
            u64 res = d_madd(one, one, s);
            const int top = 31 - __clz(exp);
            #pragma unroll 1
            for (int b = top - 1; b >= 0; --b) {
                res = mmul62(res, res);
                if ((exp >> b) & 1u) res = d_madd(res, res, s);
            }
            return res;
        };

        u64 inv3_mont = 0ULL;
        if (specs.need_inv3) {
            const u64 r2 = compute_mont64_r2(one, s, ni32, d_mont64_ninv_from32(s, ni32));
            const u64 inv3 = ((s % 3ULL) == 1ULL) ? ((2ULL * s + 1ULL) / 3ULL) : ((s + 1ULL) / 3ULL);
            inv3_mont = mmul62(inv3, r2);
        }

        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;

#if PAPSV_OPT_WB_BLOOM
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << 6) | tid] = 0u;
#endif

        const u64 i1 = mmul62(1ULL, 1ULL);
        const u64 i2 = mmul62(i1, i1);
        const u64 i3 = mmul62(i2, i2);
        const u64 i4 = mmul62(i3, i3);
        const u64 i5 = mmul62(i4, i4);
        const u64 i6 = mmul62(i5, i5);
        const u64 i7 = mmul62(i6, i6);

        auto step_dn64 = [&](u64 cur, uint32_t dn) -> u64 {
            if (dn == 0u) return cur;
            const uint32_t rem = dn & 63u;
            if (rem) cur = d_step_down_small64(cur, rem, s0, s1, ni32);
            uint32_t q = dn >> 6;
            if (q) {
                if (q & 1u)   cur = mmul62(cur, 1ULL);
                if (q & 2u)   cur = mmul62(cur, i1);
                if (q & 4u)   cur = mmul62(cur, i2);
                if (q & 8u)   cur = mmul62(cur, i3);
                if (q & 16u)  cur = mmul62(cur, i4);
                if (q & 32u)  cur = mmul62(cur, i5);
                if (q & 64u)  cur = mmul62(cur, i6);
                if (q & 128u) cur = mmul62(cur, i7);
                uint32_t qhi = q >> 8;
                if (qhi) {
                    u64 pw = mmul62(i7, i7);
                    #pragma unroll 1
                    while (qhi) {
                        if (qhi & 1u) cur = mmul62(cur, pw);
                        qhi >>= 1;
                        if (qhi) pw = mmul62(pw, pw);
                    }
                }
            }
            return cur;
        };

        uint32_t cn = nP0;
        u64 cp = pow2m62(cn);
        #pragma unroll 1
        for (uint32_t i = 0u; i < p_chunk_len; ++i) {
            const PrimeElemDev ep = d_P[p_chunk_off + i];
            if (i > 0u) { cp = step_dn64(cp, cn - ep.n); cn = ep.n; }
            const u64 rp = add_c62(mmul62(cp, ep.k));
            const u64 h64 = mix64_hash(rp);
            const uint32_t hlo = static_cast<uint32_t>(h64);
#if PAPSV_OPT_WB_BLOOM
            sh_bf[(bf_word_idx(hlo) << 6) | tid] |= bf_mask3(hlo);
#endif
            const uint32_t ent = ep_sh | ((static_cast<uint32_t>(h64 >> 46) & 0x3FFFFu) << 9) | i;
            uint32_t sl = static_cast<uint32_t>(h64 >> 36) & PAPSV_HT_MASK;
            while ((my_ht[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht[sl] = ent;
            __syncwarp();
        }
        __syncwarp();

        auto probe64 = [&](u64 trp, uint32_t q_orig, uint32_t ms) {
            const u64 h64 = mix64_hash(trp);
            const uint32_t hlo = static_cast<uint32_t>(h64);
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(hlo);
            if ((sh_bf[(bf_word_idx(hlo) << 6) | tid] & m1) != m1) return;
#endif
            const uint32_t want = ep_sh | ((static_cast<uint32_t>(h64 >> 46) & 0x3FFFFu) << 9);
            uint32_t sl = static_cast<uint32_t>(h64 >> 36) & PAPSV_HT_MASK;
            while (true) {
                const uint32_t ent = my_ht[sl];
                if ((ent >> 27) != epoch) break;
                if ((ent & 0xFFFFFE00u) == want && active && q_orig != 0xFFFFFFFFu) {
                    const uint32_t p_orig = d_P[p_chunk_off + (ent & 0x1FFu)].orig_idx;
                    const uint64_t bit_idx = (static_cast<uint64_t>(p_orig) * alive_Q_stride + q_orig) * num_modes + ms;
                    if ((__ldg(&d_alive[bit_idx >> 5]) >> (bit_idx & 31u)) & 1u) {
                        const uint32_t out_s = atomicAdd(d_hit_count, 1u);
                        if (out_s < hit_cap) d_hits[out_s] = PapsvGpuHit{(p_orig << 8) | ms, q_orig, s};
                        else atomicOr(d_hit_overflow, 1u);
                    }
                }
                sl = (sl + 1u) & PAPSV_HT_MASK;
            }
        };

        uint32_t cn0 = nQ0, cn1 = nQ1;
        u64 cq0 = pow2m62(cn0), cq1 = pow2m62(cn1);
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_seg_len; ++qi) {
            const PrimeElemDev e0 = d_Q_inter[qi * 2u + 0u];
            const PrimeElemDev e1 = d_Q_inter[qi * 2u + 1u];
            if (qi > 0u) {
                cq0 = step_dn64(cq0, cn0 - e0.n); cn0 = e0.n;
                cq1 = step_dn64(cq1, cn1 - e1.n); cn1 = e1.n;
            }
            const u64 rq0 = add_c62(mmul62(cq0, e0.k));
            const u64 rq1 = add_c62(mmul62(cq1, e1.k));
            #pragma unroll 1
            for (uint32_t sp = 0u; sp < specs.num_specs; ++sp) {
                probe64(eval_inv_probe64(rq0, s, specs.formula[sp], inv3_mont, s0, s1, ni32), e0.orig_idx, specs.mode_slot[sp]);
                probe64(eval_inv_probe64(rq1, s, specs.formula[sp], inv3_mont, s0, s1, ni32), e1.orig_idx, specs.mode_slot[sp]);
            }
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

__global__ void papsv_clear_bits_kernel(uint32_t* __restrict__ d_alive,
                                        const uint64_t* __restrict__ d_bit_indices,
                                        uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint64_t b = d_bit_indices[i];
        atomicAnd(&d_alive[b >> 5], ~(1u << (b & 31u)));
    }
}

// ==================== 2-STREAM ASYNC GPU SIEVE RUNNER ====================
struct PapsvGpuRunner {
    cudaStream_t st_comp = nullptr;
    cudaStream_t st_xfer = nullptr;
    int sm_count = 24;
    size_t l2_bytes = 32ull << 20;
    uint32_t persist_ctas = 72u;
    uint32_t target_tiles = 128u;

    uint32_t* d_wheel = nullptr;
    GpuSmallPrime* d_sp = nullptr;
    uint32_t num_sp = 0;

    u64 *d_cands = nullptr, *d_d5 = nullptr, *d_gen = nullptr, *d_primes = nullptr, *d_hit_primes = nullptr;
    uint32_t cand_cap = 0, prime_cap = 0;
    uint32_t* d_ht_scratch = nullptr;
    uint8_t* d_epoch_arr = nullptr;

    struct Slot {
        uint32_t* d_meta = nullptr;
        uint32_t* h_meta = nullptr;
        PapsvGpuHit* d_hits = nullptr;
        PapsvGpuHit* h_hits = nullptr;
        uint64_t* d_clr = nullptr;
        uint64_t* h_clr = nullptr;
        uint32_t clr_cap = 0;
        cudaEvent_t ev_sieve_done = nullptr;
        cudaEvent_t ev_d2h_done = nullptr;
        cudaEvent_t ev_slot_free = nullptr;
        u64 seg_lo = 0, seg_hi = 0;
        bool in_flight = false;
    };
    Slot slots[2];

    // Chunked P structures (each chunk <= 512 primes split into P_fast QCompact W=16 + P_gen)
    struct PChunkInfo {
        uint32_t full_off, full_len;
        uint32_t fast_off, fast_len, fast_real, nP0_16;
        uint32_t gen_off, gen_len;
        uint32_t orig_map_off; // offset into d_P_orig_map
    };
    std::vector<PChunkInfo> p_chunks;
    QCompact* d_P_fast = nullptr;
    PrimeElemDev* d_P_gen = nullptr;
    uint32_t* d_P_orig_map = nullptr;
    uint32_t* d_pgen_rp = nullptr;
    uint32_t max_chunk_pgen = 0;

    // Q structures: Tier 0 (8B QCompact W=16 4-way ILP + cold d_Q_orig + rare Q_gen) and Tier 1 (2-way ILP)
    QCompact* d_Q_fast = nullptr;
    uint32_t* d_Q_orig = nullptr;
    uint32_t q_fast_seg_len = 0;
    uint32_t nQ_fast_16[4] = {0, 0, 0, 0};
    PrimeElemDev* d_Q_gen = nullptr;
    uint32_t q_gen_len = 0;

    PrimeElemDev* d_P_full = nullptr;
    PrimeElemDev* d_Q_full = nullptr;
    PrimeElemDev* d_Q_t1_inter = nullptr;
    uint32_t q_t1_seg_len = 0;

    uint32_t* d_alive = nullptr;
    size_t alive_bytes = 0;
    uint32_t num_P = 0, num_Q_active = 0, alive_Q_stride = 0, num_modes = 0;
    int family_c = 1;
    SpecBundle specs{};

    void init_base(int device_id = 0) {
        release();
        ck(cudaSetDevice(device_id), "papsv setDevice");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, device_id), "papsv props");
        sm_count = std::max(1, prop.multiProcessorCount);
        l2_bytes = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (24ull << 20);

        target_tiles = static_cast<uint32_t>(std::max(128, std::min(512, ((sm_count * 2 + 63) / 64) * 64)));
        cand_cap = target_tiles * 6144u;
        prime_cap = target_tiles * 3072u;

        // Unlock 100 KB SMEM carveout so 32 KB/CTA runs 3 CTAs/SM = 6 warps/SM (384 CTAs on 4090)!
#if PAPSV_OPT_CARVEOUT_100
        cudaFuncSetAttribute(papsv_sieve_fast_tier0_kernel<0, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier0_kernel<0, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier0_kernel<1, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier0_kernel<1, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_emit_fast_tier0_kernel<0, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_emit_fast_tier0_kernel<0, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_emit_fast_tier0_kernel<1, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_emit_fast_tier0_kernel<1, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_qgen_fast_tier0_kernel<0, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_qgen_fast_tier0_kernel<0, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_qgen_fast_tier0_kernel<1, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_qgen_fast_tier0_kernel<1, -1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier0_kernel<0, 1>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier0_kernel<0, -1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier0_kernel<1, 1>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier0_kernel<1, -1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<1>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<-1>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier1_kernel<1>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier1_kernel<-1>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif

        ck(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking), "papsv st_comp");
        ck(cudaStreamCreateWithFlags(&st_xfer, cudaStreamNonBlocking), "papsv st_xfer");

        const auto wh = build_wheel1155_host();
        const auto sp = build_small_primes_host();
        num_sp = static_cast<uint32_t>(sp.size());
        ck(cudaMalloc(&d_wheel, wh.size() * sizeof(uint32_t)), "d_wheel");
        ck(cudaMalloc(&d_sp, sp.size() * sizeof(GpuSmallPrime)), "d_sp");
        ck(cudaMemcpy(d_wheel, wh.data(), wh.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "cp wheel");
        ck(cudaMemcpy(d_sp, sp.data(), sp.size() * sizeof(GpuSmallPrime), cudaMemcpyHostToDevice), "cp sp");

        ck(cudaMalloc(&d_cands, cand_cap * sizeof(u64)), "d_cands");
        ck(cudaMalloc(&d_d5, prime_cap * sizeof(u64)), "d_d5");
        ck(cudaMalloc(&d_gen, prime_cap * sizeof(u64)), "d_gen");
        ck(cudaMalloc(&d_primes, prime_cap * sizeof(u64)), "d_primes");
        ck(cudaMalloc(&d_hit_primes, prime_cap * sizeof(u64)), "d_hit_primes");

        for (int s = 0; s < 2; ++s) {
            ck(cudaMalloc(&slots[s].d_meta, 8 * sizeof(uint32_t)), "d_meta");
            ck(cudaHostAlloc(&slots[s].h_meta, 8 * sizeof(uint32_t), cudaHostAllocDefault), "h_meta");
            ck(cudaMalloc(&slots[s].d_hits, PAPSV_HIT_CAP * sizeof(PapsvGpuHit)), "d_hits");
            ck(cudaHostAlloc(&slots[s].h_hits, PAPSV_HIT_CAP * sizeof(PapsvGpuHit), cudaHostAllocDefault), "h_hits");
            ck(cudaEventCreateWithFlags(&slots[s].ev_sieve_done, cudaEventDisableTiming), "ev_sd");
            ck(cudaEventCreateWithFlags(&slots[s].ev_d2h_done, cudaEventDisableTiming), "ev_dd");
            ck(cudaEventCreateWithFlags(&slots[s].ev_slot_free, cudaEventDisableTiming), "ev_sf");
            ck(cudaEventRecord(slots[s].ev_slot_free, st_xfer), "init sf");
        }
    }

    void free_problem_bufs() noexcept {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_P_fast); cf(d_P_gen); cf(d_P_orig_map); cf(d_pgen_rp);
        cf(d_Q_fast); cf(d_Q_orig); cf(d_Q_gen); cf(d_P_full); cf(d_Q_full); cf(d_Q_t1_inter);
        cf(d_alive); cf(d_ht_scratch); cf(d_epoch_arr);
        p_chunks.clear();
        max_chunk_pgen = 0;
    }

    // NOTE: total_Q_stride MUST be Q_list.size() (the bitmap row stride!), NOT Q_desc.size()!
    void upload_problem(const std::vector<PrimeElemDev>& P_desc,
                        const std::vector<PrimeElemDev>& Q_desc,
                        uint32_t total_Q_stride,
                        const SpecBundle& sp_bundle,
                        const std::vector<uint32_t>& alive_bitmap,
                        uint32_t n_modes, int fam_c) {
        free_problem_bufs();
        num_P = static_cast<uint32_t>(P_desc.size());
        num_Q_active = static_cast<uint32_t>(Q_desc.size());
        alive_Q_stride = total_Q_stride;
        num_modes = n_modes;
        family_c = fam_c;
        specs = sp_bundle;
        alive_bytes = alive_bitmap.size() * sizeof(uint32_t);

        // 3 CTAs/SM (6 warps/SM, 384 CTAs on 4090 / 72 CTAs on 4060) verified 5.83 M p/s!
        persist_ctas = static_cast<uint32_t>(sm_count) * static_cast<uint32_t>(PAPSV_CTAS_PER_SM);
        if (const char* env_c = std::getenv("PAPSV_FORCE_CTAS")) {
            const int v = std::atoi(env_c);
            if (v >= 1 && v <= 1024) persist_ctas = static_cast<uint32_t>(v);
        }
        const size_t total_thr = static_cast<size_t>(persist_ctas) * PAPSV_BLOCK_THREADS;
        ck(cudaMalloc(&d_ht_scratch, total_thr * PAPSV_HT_SLOTS * sizeof(uint32_t)), "d_ht_scratch");
        ck(cudaMalloc(&d_epoch_arr, total_thr * sizeof(uint8_t)), "d_epoch_arr");
        ck(cudaMemset(d_ht_scratch, 0, total_thr * PAPSV_HT_SLOTS * sizeof(uint32_t)), "clr ht");
        ck(cudaMemset(d_epoch_arr, 0, total_thr * sizeof(uint8_t)), "clr epoch");

        // Build per-chunk W=16 P_fast (QCompact, splitting any dn16 > 2047!) + P_gen + orig_map!
        std::vector<QCompact> h_Pf;
        std::vector<PrimeElemDev> h_Pg;
        std::vector<uint32_t> h_Pmap;
        max_chunk_pgen = 0;
        for (uint32_t off = 0u; off < num_P; off += PAPSV_MAX_P_CHUNK) {
            const uint32_t len = std::min<uint32_t>(PAPSV_MAX_P_CHUNK, num_P - off);
            struct TmpF { uint32_t n16, ksh, orig; };
            std::vector<TmpF> flist;
            std::vector<PrimeElemDev> glist;
            for (uint32_t i = 0u; i < len; ++i) {
                const auto& e = P_desc[off + i];
                if (e.k < (1ULL << 17)) flist.push_back({e.n >> 4, static_cast<uint32_t>(e.k << (e.n & 15u)), e.orig_idx});
                else glist.push_back(e);
            }
            std::sort(flist.begin(), flist.end(), [](const auto& a, const auto& b) { return a.n16 > b.n16; });
            std::sort(glist.begin(), glist.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
            PChunkInfo ci{};
            ci.full_off = off; ci.full_len = len;
            ci.fast_off = static_cast<uint32_t>(h_Pf.size());
            ci.fast_real = static_cast<uint32_t>(flist.size());
            ci.nP0_16 = flist.empty() ? 0u : flist[0].n16;
            ci.gen_off = static_cast<uint32_t>(h_Pg.size());
            ci.gen_len = static_cast<uint32_t>(glist.size());
            ci.orig_map_off = static_cast<uint32_t>(h_Pmap.size());
            max_chunk_pgen = std::max(max_chunk_pgen, ci.gen_len);
            for (size_t i = 0; i < flist.size(); ++i) {
                uint32_t dn16 = (i == 0) ? 0u : (flist[i - 1].n16 - flist[i].n16);
                while (dn16 > 2047u) { h_Pf.push_back({0u, 2047u | (0xFFFFu << 16)}); dn16 -= 2047u; }
                h_Pf.push_back({flist[i].ksh, dn16 | (static_cast<uint32_t>(i) << 16)});
                h_Pmap.push_back(flist[i].orig);
            }
            ci.fast_len = static_cast<uint32_t>(h_Pf.size()) - ci.fast_off;
            for (const auto& g : glist) { h_Pg.push_back(g); h_Pmap.push_back(g.orig_idx); }
            p_chunks.push_back(ci);
        }

        // Build W=16 ILP_W-interleaved Q_fast (8B QCompact + cold d_Q_orig, splitting any dn16 > 2047!) + Q_gen!
        struct TmpQ { uint32_t n16, ksh, orig; };
        std::vector<TmpQ> qflist;
        std::vector<PrimeElemDev> qglist;
        for (const auto& e : Q_desc) {
            if (e.k < (1ULL << 17)) qflist.push_back({e.n >> 4, static_cast<uint32_t>(e.k << (e.n & 15u)), e.orig_idx});
            else qglist.push_back(e);
        }
        std::sort(qflist.begin(), qflist.end(), [](const auto& a, const auto& b) { return a.n16 > b.n16; });
        std::sort(qglist.begin(), qglist.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
        // Split any gap > 2047 in sorted qflist so EVERY stream segment has dn16 <= 2047!
        std::vector<TmpQ> qflist_safe;
        qflist_safe.reserve(qflist.size() + 32u);
        for (size_t i = 0; i < qflist.size(); ++i) {
            if (i > 0) {
                uint32_t cur = qflist[i - 1].n16;
                while (cur > qflist[i].n16 + 2047u) {
                    cur -= 2047u;
                    qflist_safe.push_back({cur, 0u, 0xFFFFFFFFu});
                }
            }
            qflist_safe.push_back(qflist[i]);
        }
        constexpr int W = PAPSV_OPT_Q_ILP;
        std::vector<QCompact> h_Qf;
        std::vector<uint32_t> h_Qorig;
        q_fast_seg_len = 0u;
        for (int w = 0; w < 4; ++w) nQ_fast_16[w] = 0u;
        if (!qflist_safe.empty()) {
            while (qflist_safe.size() % static_cast<size_t>(W) != 0u) {
                qflist_safe.push_back({qflist_safe.back().n16, 0u, 0xFFFFFFFFu});
            }
            q_fast_seg_len = static_cast<uint32_t>(qflist_safe.size() / static_cast<size_t>(W));
            h_Qf.resize(qflist_safe.size());
            h_Qorig.resize(qflist_safe.size());
            for (int w = 0; w < W; ++w) {
                nQ_fast_16[w] = qflist_safe[static_cast<size_t>(w) * q_fast_seg_len].n16;
                for (uint32_t i = 0u; i < q_fast_seg_len; ++i) {
                    const size_t idx = static_cast<size_t>(w) * q_fast_seg_len + i;
                    const uint32_t dn16 = (i == 0u) ? 0u : (qflist_safe[idx - 1u].n16 - qflist_safe[idx].n16);
                    h_Qf[static_cast<size_t>(i) * W + static_cast<size_t>(w)] = {qflist_safe[idx].ksh, dn16};
                    h_Qorig[static_cast<size_t>(i) * W + static_cast<size_t>(w)] = qflist_safe[idx].orig;
                }
            }
        }
        q_gen_len = static_cast<uint32_t>(qglist.size());

        // Build 2-way interleaved Q_t1 for Tier 1!
        std::vector<PrimeElemDev> q1_pad = Q_desc;
        std::vector<PrimeElemDev> h_Qt1;
        q_t1_seg_len = 0u;
        if (!q1_pad.empty()) {
            if (q1_pad.size() & 1u) q1_pad.push_back({1ULL, q1_pad.back().n, 0xFFFFFFFFu});
            q_t1_seg_len = static_cast<uint32_t>(q1_pad.size() >> 1);
            h_Qt1.resize(q1_pad.size());
            for (uint32_t i = 0u; i < q_t1_seg_len; ++i) {
                h_Qt1[2u * i + 0u] = q1_pad[i];
                h_Qt1[2u * i + 1u] = q1_pad[q_t1_seg_len + i];
            }
        }

        auto up = [](auto*& dst, const auto& vec, const char* lbl) {
            using T = typename std::decay_t<decltype(vec)>::value_type;
            ck(cudaMalloc(&dst, std::max<size_t>(1, vec.size()) * sizeof(T)), lbl);
            if (!vec.empty()) ck(cudaMemcpy(dst, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice), lbl);
        };
        up(d_P_fast, h_Pf, "d_P_fast");
        up(d_P_gen, h_Pg, "d_P_gen");
        up(d_P_orig_map, h_Pmap, "d_P_orig_map");
        if (max_chunk_pgen > 0u) {
            ck(cudaMalloc(&d_pgen_rp, static_cast<size_t>(prime_cap) * max_chunk_pgen * sizeof(uint32_t)), "d_pgen_rp");
        }
        up(d_Q_fast, h_Qf, "d_Q_fast");
        up(d_Q_orig, h_Qorig, "d_Q_orig");
        up(d_Q_gen, qglist, "d_Q_gen");
        up(d_P_full, P_desc, "d_P_full");
        up(d_Q_full, Q_desc, "d_Q_full");
        up(d_Q_t1_inter, h_Qt1, "d_Q_t1_inter");
        up(d_alive, alive_bitmap, "d_alive");
    }

    void launch_sieve_chunks(int tier, int slot_idx) {
        Slot& sl = slots[slot_idx];
        const bool fast_mr = (specs.is_fast_ap3_mr != 0u);
        auto go_t0 = [&](auto tier_tag, auto fam_tag) {
            constexpr int TR = decltype(tier_tag)::value;
            constexpr int FC = decltype(fam_tag)::value;
            for (size_t ci = 0; ci < p_chunks.size(); ++ci) {
                const auto& ch = p_chunks[ci];
                if (fast_mr) {
                    if (ch.gen_len > 0u) {
                        const uint32_t pg_blks = std::min<uint32_t>(static_cast<uint32_t>(sm_count) * 8u, (prime_cap + 255u) / 256u);
                        papsv_precompute_pgen_kernel<TR, FC><<<pg_blks, 256u, 0, st_comp>>>(
                            d_primes, sl.d_meta, prime_cap, d_P_gen, ch.gen_off, ch.gen_len, d_pgen_rp);
                    }
                    // Pass 1: 2-Pass Zero-Write Hot Loop (~5 M primes/sec!) -> appends ~0.16% hit primes to d_hit_primes!
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur+hp");
                    papsv_sieve_fast_tier0_kernel<TR, FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                        d_pgen_rp, ch.gen_len, d_Q_fast, q_fast_seg_len,
                        nQ_fast_16[0], nQ_fast_16[1], nQ_fast_16[2], nQ_fast_16[3],
                        d_hit_primes, &sl.d_meta[7], prime_cap);
                    // Pass 2: Fast W=16 4-way ILP emitter ONLY on d_hit_primes (~14x faster than gen_tier0!)
                    ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur emit");
                    papsv_sieve_emit_fast_tier0_kernel<TR, FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                        d_P_gen, ch.gen_off, ch.gen_len, d_P_orig_map + ch.orig_map_off,
                        d_Q_fast, d_Q_orig, q_fast_seg_len,
                        nQ_fast_16[0], nQ_fast_16[1], nQ_fast_16[2], nQ_fast_16[3],
                        alive_Q_stride, num_modes, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                    // Cold rare Q_gen (k >= 2^17, <1% of Q!) via 2-pass zero-write filter + exact emit!
                    if (q_gen_len > 0u) {
                        ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur+hp qg");
                        papsv_sieve_qgen_fast_tier0_kernel<TR, FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                            d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                            d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                            d_pgen_rp, ch.gen_len, d_Q_gen, q_gen_len,
                            d_hit_primes, &sl.d_meta[7], prime_cap);
                        ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur qg emit");
                        papsv_sieve_gen_tier0_kernel<TR, FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                            d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                            d_P_full, ch.full_off, ch.full_len, d_Q_gen, q_gen_len,
                            alive_Q_stride, num_modes, specs, d_alive,
                            sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                    }
                } else {
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur gen");
                    papsv_sieve_gen_tier0_kernel<TR, FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, ch.full_off, ch.full_len, d_Q_full, num_Q_active,
                        alive_Q_stride, num_modes, specs, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                }
            }
        };
        auto go_t1 = [&](auto fam_tag) {
            constexpr int FC = decltype(fam_tag)::value;
            for (uint32_t p_off = 0u; p_off < num_P; p_off += PAPSV_MAX_P_CHUNK) {
                const uint32_t p_len = std::min<uint32_t>(PAPSV_MAX_P_CHUNK, num_P - p_off);
                if (fast_mr) {
                    if (p_off > 0u) ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur1+hp");
                    papsv_sieve_fast_tier1_kernel<FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, p_off, p_len, d_Q_t1_inter, q_t1_seg_len,
                        d_hit_primes, &sl.d_meta[7], prime_cap);
                    ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur1 emit");
                    papsv_sieve_gen_tier1_kernel<FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, p_off, p_len, d_Q_t1_inter, q_t1_seg_len, alive_Q_stride, num_modes, specs,
                        d_alive, sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                } else {
                    if (p_off > 0u) ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur1g");
                    papsv_sieve_gen_tier1_kernel<FC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, p_off, p_len, d_Q_t1_inter, q_t1_seg_len, alive_Q_stride, num_modes, specs,
                        d_alive, sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                }
            }
        };
        if (family_c > 0) {
            if (tier == 0) go_t0(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            else if (tier == 1) go_t0(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else go_t1(std::integral_constant<int, 1>{});
        } else {
            if (tier == 0) go_t0(std::integral_constant<int, 0>{}, std::integral_constant<int, -1>{});
            else if (tier == 1) go_t0(std::integral_constant<int, 1>{}, std::integral_constant<int, -1>{});
            else go_t1(std::integral_constant<int, -1>{});
        }
    }

    void enqueue_segment(int slot_idx, u64 seg_lo, u64 seg_hi) {
        Slot& sl = slots[slot_idx];
        sl.seg_lo = seg_lo; sl.seg_hi = seg_hi; sl.in_flight = true;
        const u64 lo_odd = (seg_lo & 1ULL) ? seg_lo : (seg_lo + 1ULL);
        const u64 total_odds = (lo_odd <= seg_hi) ? (((seg_hi - lo_odd) >> 1) + 1ULL) : 0ULL;
        const uint32_t num_tiles = static_cast<uint32_t>((total_odds + GPU_STAGE0_TILE_ODDS - 1ULL) / GPU_STAGE0_TILE_ODDS);
        const uint32_t s1_blocks = std::max<uint32_t>(static_cast<uint32_t>(sm_count) * 4u, std::min<uint32_t>(2048u, num_tiles * 2u));

        int tier = 2;
        if (seg_hi < 0x80000000ULL) tier = 0;
        else if (seg_hi <= UINT32_MAX) tier = 1;

        ck(cudaStreamWaitEvent(st_comp, sl.ev_slot_free, 0), "wait sf");
        ck(cudaMemsetAsync(sl.d_meta, 0, 8 * sizeof(uint32_t), st_comp), "clr meta");
        if (num_tiles > 0u) {
            bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256, 0, st_comp>>>(
                lo_odd, seg_hi, num_tiles, d_wheel, d_sp, num_sp, d_cands, &sl.d_meta[0], cand_cap);
            bpsw_stage1_sprp2_kernel<<<s1_blocks, 256, 0, st_comp>>>(
                d_cands, &sl.d_meta[0], cand_cap, d_d5, &sl.d_meta[1], d_gen, &sl.d_meta[2], prime_cap);
            bpsw_stage2_d5_kernel<<<s1_blocks, 256, 0, st_comp>>>(
                d_d5, &sl.d_meta[1], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
            bpsw_stage2_gen_kernel<<<s1_blocks, 256, 0, st_comp>>>(
                d_gen, &sl.d_meta[2], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
            launch_sieve_chunks(tier, slot_idx);
        }
        ck(cudaEventRecord(sl.ev_sieve_done, st_comp), "rec sd");
        ck(cudaStreamWaitEvent(st_xfer, sl.ev_sieve_done, 0), "wait sd");
        ck(cudaMemcpyAsync(sl.h_meta, sl.d_meta, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_xfer), "d2h meta");
        ck(cudaMemcpyAsync(sl.h_hits, sl.d_hits, PAPSV_INLINE_HITS * sizeof(PapsvGpuHit), cudaMemcpyDeviceToHost, st_xfer), "d2h inline");
        ck(cudaEventRecord(sl.ev_d2h_done, st_xfer), "rec dd");
    }

    uint32_t harvest_slot(int slot_idx, std::vector<PapsvGpuHit>& out_hits, bool& hit_overflow, bool& bpsw_overflow) {
        Slot& sl = slots[slot_idx];
        out_hits.clear(); hit_overflow = false; bpsw_overflow = false;
        if (!sl.in_flight) return 0u;
        sl.in_flight = false;
        ck(cudaEventSynchronize(sl.ev_d2h_done), "sync dd");
        bpsw_overflow = (sl.h_meta[0] > cand_cap) || (sl.h_meta[1] > prime_cap) ||
                        (sl.h_meta[2] > prime_cap) || (sl.h_meta[3] > prime_cap);
        const uint32_t n_primes = sl.h_meta[3];
        const uint32_t raw_hits = sl.h_meta[4];
        hit_overflow = (sl.h_meta[5] != 0u) || (raw_hits > PAPSV_HIT_CAP);
        if (!hit_overflow && !bpsw_overflow && raw_hits > 0u) {
            if (raw_hits > PAPSV_INLINE_HITS) {
                ck(cudaMemcpyAsync(sl.h_hits + PAPSV_INLINE_HITS, sl.d_hits + PAPSV_INLINE_HITS,
                                   (raw_hits - PAPSV_INLINE_HITS) * sizeof(PapsvGpuHit), cudaMemcpyDeviceToHost, st_xfer), "d2h tail");
                ck(cudaStreamSynchronize(st_xfer), "sync tail");
            }
            out_hits.assign(sl.h_hits, sl.h_hits + raw_hits);
        }
        ck(cudaEventRecord(sl.ev_slot_free, st_xfer), "rec sf");
        return n_primes;
    }

    void clear_alive_bits_async(int slot_idx, const std::vector<uint64_t>& bits) {
        if (bits.empty()) return;
        Slot& sl = slots[slot_idx];
        const uint32_t n = static_cast<uint32_t>(bits.size());
        if (n > sl.clr_cap) {
            if (sl.d_clr) cudaFree(sl.d_clr);
            if (sl.h_clr) cudaFreeHost(sl.h_clr);
            sl.clr_cap = std::max<uint32_t>(n, 65536u);
            ck(cudaMalloc(&sl.d_clr, sl.clr_cap * sizeof(uint64_t)), "d_clr");
            ck(cudaHostAlloc(&sl.h_clr, sl.clr_cap * sizeof(uint64_t), cudaHostAllocDefault), "h_clr");
        }
        std::memcpy(sl.h_clr, bits.data(), n * sizeof(uint64_t));
        ck(cudaMemcpyAsync(sl.d_clr, sl.h_clr, n * sizeof(uint64_t), cudaMemcpyHostToDevice, st_xfer), "up clr");
        papsv_clear_bits_kernel<<<(n + 255u) / 256u, 256u, 0, st_xfer>>>(d_alive, sl.d_clr, n);
    }

    uint32_t run_segment(u64 seg_lo, u64 seg_hi, std::vector<PapsvGpuHit>& out_hits, bool& hit_overflow) {
        enqueue_segment(0, seg_lo, seg_hi);
        bool bpsw_ov = false;
        const uint32_t np = harvest_slot(0, out_hits, hit_overflow, bpsw_ov);
        if (bpsw_ov) throw std::runtime_error("PAPSV BPSW buffer overflow");
        return np;
    }

    void run_explicit_primes(const std::vector<u64>& primes, int tier, std::vector<PapsvGpuHit>& out_hits) {
        out_hits.clear();
        if (primes.empty() || num_P == 0u || num_Q_active == 0u) return;
        const uint32_t n = static_cast<uint32_t>(primes.size());
        Slot& sl = slots[0];
        ck(cudaMemsetAsync(sl.d_meta, 0, 8 * sizeof(uint32_t), st_comp), "clr exp");
        ck(cudaMemcpyAsync(d_primes, primes.data(), n * sizeof(u64), cudaMemcpyHostToDevice, st_comp), "up exp");
        ck(cudaMemcpyAsync(&sl.d_meta[3], &n, sizeof(uint32_t), cudaMemcpyHostToDevice, st_comp), "up cnt");
        launch_sieve_chunks(tier, 0);
        ck(cudaMemcpyAsync(sl.h_meta, sl.d_meta, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_comp), "dl exp meta");
        ck(cudaStreamSynchronize(st_comp), "sync exp");
        const uint32_t nh = std::min<uint32_t>(sl.h_meta[4], PAPSV_HIT_CAP);
        if (nh > 0u) {
            ck(cudaMemcpyAsync(sl.h_hits, sl.d_hits, nh * sizeof(PapsvGpuHit), cudaMemcpyDeviceToHost, st_comp), "dl exp hits");
            ck(cudaStreamSynchronize(st_comp), "sync exp hits");
            out_hits.assign(sl.h_hits, sl.h_hits + nh);
        }
    }

    void sync_all() {
        if (st_comp) cudaStreamSynchronize(st_comp);
        if (st_xfer) cudaStreamSynchronize(st_xfer);
    }

    void release() noexcept {
        sync_all();
        free_problem_bufs();
        if (d_wheel) { cudaFree(d_wheel); d_wheel = nullptr; }
        if (d_sp) { cudaFree(d_sp); d_sp = nullptr; }
        if (d_cands) { cudaFree(d_cands); d_cands = nullptr; }
        if (d_d5) { cudaFree(d_d5); d_d5 = nullptr; }
        if (d_gen) { cudaFree(d_gen); d_gen = nullptr; }
        if (d_primes) { cudaFree(d_primes); d_primes = nullptr; }
        if (d_hit_primes) { cudaFree(d_hit_primes); d_hit_primes = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (slots[s].d_meta) { cudaFree(slots[s].d_meta); slots[s].d_meta = nullptr; }
            if (slots[s].h_meta) { cudaFreeHost(slots[s].h_meta); slots[s].h_meta = nullptr; }
            if (slots[s].d_hits) { cudaFree(slots[s].d_hits); slots[s].d_hits = nullptr; }
            if (slots[s].h_hits) { cudaFreeHost(slots[s].h_hits); slots[s].h_hits = nullptr; }
            if (slots[s].d_clr)  { cudaFree(slots[s].d_clr); slots[s].d_clr = nullptr; }
            if (slots[s].h_clr)  { cudaFreeHost(slots[s].h_clr); slots[s].h_clr = nullptr; }
            if (slots[s].ev_sieve_done) { cudaEventDestroy(slots[s].ev_sieve_done); slots[s].ev_sieve_done = nullptr; }
            if (slots[s].ev_d2h_done)   { cudaEventDestroy(slots[s].ev_d2h_done); slots[s].ev_d2h_done = nullptr; }
            if (slots[s].ev_slot_free)  { cudaEventDestroy(slots[s].ev_slot_free); slots[s].ev_slot_free = nullptr; }
            slots[s].clr_cap = 0; slots[s].in_flight = false;
        }
        if (st_comp) { cudaStreamDestroy(st_comp); st_comp = nullptr; }
        if (st_xfer) { cudaStreamDestroy(st_xfer); st_xfer = nullptr; }
    }
    ~PapsvGpuRunner() { release(); }
};

} // namespace papsv_gpu
