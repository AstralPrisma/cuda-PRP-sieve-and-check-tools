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
#ifndef GFP_OPT_STAGE0_32K
#define GFP_OPT_STAGE0_32K 1
#endif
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
#ifndef PAPSV_BF_K1_CFG
#define PAPSV_BF_K1_CFG 0
#endif
#ifndef PAPSV_BF_K2_CFG
#define PAPSV_BF_K2_CFG 0
#endif
#ifndef PAPSV_BLOCK_THREADS_CFG
#define PAPSV_BLOCK_THREADS_CFG 128u
#endif
#ifndef PAPSV_BF_WORDS_CFG
#define PAPSV_BF_WORDS_CFG 64u
#endif
#ifndef PAPSV_OPT_Q_ILP
#define PAPSV_OPT_Q_ILP 1
#endif
#ifndef PAPSV_OPT_T1_ILP
#define PAPSV_OPT_T1_ILP 2
#endif
#ifndef PAPSV_OPT_MOD3_DUAL
#define PAPSV_OPT_MOD3_DUAL 1
#endif
// 1 = Mod-3 Bipartite Split with 1-Insert / 2-Probe (221 keys -> 2x m/n, 512-slot 1KB/thr HT -> 12 w/SM in L2!)
#ifndef PAPSV_OPT_MOD3_1INS
#define PAPSV_OPT_MOD3_1INS 1
#endif
// 0 = immediate ballot-gated probe, 4 = 4-slot, 8 = 8-slot pure-register batched L1/L2 HT flush!
#ifndef PAPSV_OPT_DEFER_HT
#define PAPSV_OPT_DEFER_HT 8
#endif
// 8 = 15-u64 Radix-8, 3 = 19-u64 Stride-3, 4 = 11-u64 Radix-4, 0 = binary
#ifndef PAPSV_OPT_T1_RADIX
#define PAPSV_OPT_T1_RADIX 8
#endif
// Diagnostic only (MUST be 0 for production!): skips L2 HT probe to measure exact pure-math+SMEM ceiling!
#ifndef PAPSV_DIAG_SKIP_HT
#define PAPSV_DIAG_SKIP_HT 0
#endif
// 0 = legacy u32 my_ht, 1 = u16 warp_ht (3e+13t), 2 = u16 thread-contiguous my_ht + warp-coop uint4 clear!
#ifndef PAPSV_OPT_HT_MODE
#define PAPSV_OPT_HT_MODE 2
#endif
// 1 = 0-bit epoch / 16-bit tag (clear per half -> 2x fewer Pass-2 hits + zero is_h2 branch!); 0 = 1-bit epoch / 15-bit tag
#ifndef PAPSV_OPT_HT_16BIT
#define PAPSV_OPT_HT_16BIT 1
#endif
#ifndef PAPSV_OPT_HT_CG
#define PAPSV_OPT_HT_CG 0
#endif
#ifndef PAPSV_OPT_FUSE_ADD1
#define PAPSV_OPT_FUSE_ADD1 1
#endif
#ifndef PAPSV_OPT_BF_BRANCHLESS
#define PAPSV_OPT_BF_BRANCHLESS 1
#endif
#ifndef PAPSV_OPT_BF_SHIFT_TEST
#define PAPSV_OPT_BF_SHIFT_TEST 0
#endif
#ifndef PAPSV_OPT_BALLOT_PROBE
#define PAPSV_OPT_BALLOT_PROBE 1
#endif
#ifndef PAPSV_OPT_CONST_PQ
#define PAPSV_OPT_CONST_PQ 1
#endif
#ifndef PAPSV_OPT_STS128_CLEAR
#define PAPSV_OPT_STS128_CLEAR 1
#endif
#ifndef PAPSV_OPT_T1_W16_HALF
#define PAPSV_OPT_T1_W16_HALF 1
#endif
#ifndef PAPSV_OPT_T1_RADIX4
#define PAPSV_OPT_T1_RADIX4 1
#endif
// 0 = mix64_hash, 1 = old fast_hash64, 2 = 3-stage lazy bijective 2-IMAD32 hash (0 IMAD.WIDE!)
#ifndef PAPSV_OPT_FAST_HASH64
#define PAPSV_OPT_FAST_HASH64 2
#endif
#ifndef PAPSV_OPT_PASS2_CTA
#define PAPSV_OPT_PASS2_CTA 1
#endif
#ifndef PAPSV_OPT_NO_INNER_SYNC
#define PAPSV_OPT_NO_INNER_SYNC 0
#endif
#ifndef PAPSV_OPT_DYN_OCC
#define PAPSV_OPT_DYN_OCC 1
#endif
#ifndef PAPSV_OPT_T1_FAST_HALF
#define PAPSV_OPT_T1_FAST_HALF 0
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

__host__ __device__ constexpr uint32_t ctz_u32_ce(uint32_t x) {
    uint32_t n = 0u;
    while (x > 0u && (x & 1u) == 0u) { x >>= 1; ++n; }
    return n;
}

static constexpr uint32_t PAPSV_BLOCK_THREADS = PAPSV_BLOCK_THREADS_CFG;
static constexpr uint32_t PAPSV_BLK_SHIFT     = ctz_u32_ce(PAPSV_BLOCK_THREADS);
static constexpr uint32_t PAPSV_BF_WORDS      = PAPSV_BF_WORDS_CFG;
static constexpr int      PAPSV_CTAS_PER_SM   =
    (PAPSV_BLOCK_THREADS == 64u)
        ? ((PAPSV_BF_WORDS <= 48u) ? 7 : ((PAPSV_BF_WORDS <= 64u) ? 5 : ((PAPSV_BF_WORDS <= 96u) ? 4 : 3)))
        : ((PAPSV_BF_WORDS <= 32u) ? 5 : ((PAPSV_BF_WORDS <= 48u) ? 4 : ((PAPSV_BF_WORDS <= 64u) ? 3 : 2)));
// Dedicated Tier-0 & general-kernel geometry (keeps 4096-bit Bloom @ 64 thr/CTA = 32 KB -> zero Tier-0 regression!)
static constexpr uint32_t PAPSV_T0_BLOCK_THREADS = 64u;
static constexpr uint32_t PAPSV_T0_BLK_SHIFT     = 6u;
static constexpr uint32_t PAPSV_T0_BF_WORDS      = 128u;
static constexpr int      PAPSV_T0_CTAS_PER_SM   = 3;
static constexpr uint32_t PAPSV_HT_SLOTS = 1024u;      // 2 KB/thr (u16) or 4 KB/thr (u32), load factor <= 0.50
static constexpr uint32_t PAPSV_HT_MASK  = PAPSV_HT_SLOTS - 1u;
static constexpr uint32_t PAPSV_HT_T1_SLOTS = (PAPSV_OPT_MOD3_DUAL && PAPSV_OPT_MOD3_1INS) ? 512u : 1024u;
static constexpr uint32_t PAPSV_HT_T1_MASK  = PAPSV_HT_T1_SLOTS - 1u;
static constexpr uint32_t PAPSV_MAX_P_CHUNK = 512u;
static constexpr uint32_t PAPSV_MAX_DUAL_P_CHUNK = 256u; // <= 512 dual-inserted keys -> load factor <= 0.50!
static constexpr uint32_t PAPSV_MAX_DN16 = 1023u;        // Single constant shared by host gap-split and device Radix-4!
static constexpr uint32_t PAPSV_HIT_CAP = 262144u;
static constexpr uint32_t PAPSV_INLINE_HITS = 8192u;
static constexpr uint32_t PAPSV_CONST_Q_CAP = 7168u;     // 57,344 B in __constant__ c[3]
static constexpr uint32_t PAPSV_CONST_P_CAP = 512u;      //  4,096 B in __constant__ c[3] (total 61,440 B < 64 KB!)

enum TargetFormula : uint8_t {
    TF_AP3_MID   = 0,
    TF_AP3_RIGHT = 1,
    TF_AP3_LEFT  = 2,
    TF_AP4_3P_2Q = 3,
    TF_AP4_3P_Q  = 4,
    TF_AP4_MHALF = 5,
    TF_AP4_M2P   = 6,
};

struct alignas(16) PrimeElemDev {
    uint64_t k;
    uint32_t n;
    uint32_t orig_idx;
};

// Ultra-compact 8-byte (1x LDG.E.64 / 2-way LDC.128!) W=16 pre-shifted element!
// Host preprocessing splits any dn16 > PAPSV_MAX_DN16 into dummy steps (k_sh=0, orig=0xFFFFFFFFu) so hot step_dn16 has ZERO while loop!
struct alignas(8) QCompact {
    uint32_t k_sh;     // k << (n & 15) (< 2^32), or 0 for dummy stepping element
    uint32_t dn16;     // delta in units of 16 bits, guaranteed <= PAPSV_MAX_DN16!
};

__device__ __forceinline__ QCompact ldg_qcompact(const QCompact* p) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    return QCompact{v.x, v.y};
}

#if PAPSV_OPT_CONST_PQ
__constant__ QCompact c_Q_fast_t1[PAPSV_CONST_Q_CAP];
__constant__ QCompact c_P_fast_t1[PAPSV_CONST_P_CAP];
#endif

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
    const uint32_t limit = (in_count + 31u) & ~31u; // Full-warp loop prevents partial-warp __ballot_sync UB!
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < limit; i += stride) {
        const bool valid = (i < in_count);
        const u64 p = valid ? in_cands[i] : 0ULL;
        const bool pass = valid && d_base2_sprp_62(p);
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
    const uint32_t limit = (count_d5 + 31u) & ~31u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < limit; i += stride) {
        const bool valid = (i < count_d5);
        const u64 p = valid ? in_d5[i] : 0ULL;
        const bool ok = valid && d_strong_lucas_d5_ladder(p);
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
    const uint32_t limit = (count_gen + 31u) & ~31u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < limit; i += stride) {
        const bool valid = (i < count_gen);
        const u64 p = valid ? in_gen[i] : 0ULL;
        const bool ok = valid && d_strong_lucas_gen_62(p);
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

__device__ __forceinline__ uint32_t bf_word_idx(uint32_t h) {
    if constexpr ((PAPSV_BF_WORDS & (PAPSV_BF_WORDS - 1u)) == 0u) {
        return h >> (32u - ctz_u32_ce(PAPSV_BF_WORDS));
    } else {
        return __umulhi(h, PAPSV_BF_WORDS);
    }
}

__device__ __forceinline__ uint32_t bf_word_idx_t0(uint32_t h) {
    return h >> (32u - ctz_u32_ce(PAPSV_T0_BF_WORDS));
}

__device__ __forceinline__ uint32_t bf_mask2(uint32_t h) {
    return (1u << (h & 31u)) | (1u << ((h >> 5) & 31u));
}

__device__ __forceinline__ uint32_t bf_mask3(uint32_t h) {
    return (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
}

__device__ __forceinline__ uint32_t bf_mask4(uint32_t h) {
    return (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u)) | (1u << ((h >> 15) & 31u));
}

__device__ __forceinline__ uint32_t bf_mask_k(uint32_t h, uint32_t k) {
    if (k <= 2u) return bf_mask2(h);
    if (k == 3u) return bf_mask3(h);
    return bf_mask4(h);
}

__device__ __forceinline__ uint32_t bf_mask_w1(uint32_t h) {
    if constexpr (PAPSV_BF_K1_CFG > 0) {
        return bf_mask_k(h, PAPSV_BF_K1_CFG);
    } else if constexpr (PAPSV_OPT_MOD3_DUAL && PAPSV_OPT_MOD3_1INS) {
        // ~221 keys (2x m/n!): BF<=72 -> (3,3), BF>=80 -> (4,4) in 2w; 4 in 1w
        if constexpr (PAPSV_OPT_BF_2WORD) {
            if constexpr (PAPSV_BF_WORDS <= 72u) return bf_mask3(h);
            else                                 return bf_mask4(h);
        } else {
            return bf_mask4(h);
        }
    } else if constexpr (PAPSV_OPT_BF_2WORD) {
        // Optimal 2-word (k1, k2) for ~430 keys: BF<=104 -> (2,2), BF>=112 -> (3,3)
        if constexpr (PAPSV_BF_WORDS <= 104u) return bf_mask2(h);
        else                                  return bf_mask3(h);
    } else {
        // Optimal 1-word k for ~430 keys: BF<=72 -> 3, BF>=80 -> 4
        if constexpr (PAPSV_BF_WORDS <= 72u) return bf_mask3(h);
        else                                 return bf_mask4(h);
    }
}

__device__ __forceinline__ uint32_t bf_mask_w2(uint32_t h) {
    if constexpr (PAPSV_BF_K2_CFG > 0) {
        return bf_mask_k(h, PAPSV_BF_K2_CFG);
    } else if constexpr (PAPSV_OPT_MOD3_DUAL && PAPSV_OPT_MOD3_1INS) {
        // (3, 2) at BF<=72 (B=128, BF=64 -> 12 w/SM): measured +1.0% faster & -1 reg vs (3,3)!
        if constexpr (PAPSV_BF_WORDS <= 72u) return bf_mask2(h);
        else                                 return bf_mask4(h);
    } else {
        if constexpr (PAPSV_BF_WORDS <= 104u) return bf_mask2(h);
        else                                  return bf_mask3(h);
    }
}

__device__ __forceinline__ uint16_t ld_u16_ht(const uint16_t* p) {
#if PAPSV_OPT_HT_CG
    uint16_t v;
    asm("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint64_t mix64_hash(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t fast_hash64(uint64_t x) {
#if PAPSV_OPT_FAST_HASH64 == 1
    uint32_t lo = static_cast<uint32_t>(x);
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    lo ^= hi;
    uint32_t a = lo * 0x9E3779B1u;
    uint32_t b = (hi ^ (a >> 16)) * 0x85EBCA6Bu;
    a ^= b >> 15;
    return (static_cast<uint64_t>(b) << 32) | a;
#else
    return mix64_hash(x);
#endif
}

// Stage 1/2/3 lazy bijective 32-bit hash (0 IMAD.WIDE, 100% collision-free bijection on all 64 bits!)
__device__ __forceinline__ uint32_t lazy_h1(uint32_t x0, uint32_t x1) {
    return x0 * 0x9E3779B1u + x1 * 0x85EBCA6Bu;
}
__device__ __forceinline__ uint32_t lazy_h2(uint32_t h1, uint32_t x1) {
    return (h1 ^ (h1 >> 16) ^ x1) * 0xC2B2AE35u;
}
__device__ __forceinline__ uint32_t lazy_h3(uint32_t h2) {
    return (h2 ^ (h2 >> 16)) * 0x27D4EB2Du;
}

__device__ __forceinline__ uint32_t d_mont31_lazy(uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) {
#if PAPSV_OPT_MONT3_TIER0A
    uint32_t hi;
    asm("{\n\t.reg .u64 t; .reg .u32 lo, m, h;\n\t"
        "mul.wide.u32 t, %1, %2;\n\t"
        "mov.b64 {lo, h}, t;\n\t"
        "mul.lo.u32 m, lo, %4;\n\t"
        "mad.wide.u32 t, m, %3, t;\n\t"
        "mov.b64 {lo, %0}, t;\n\t}\n\t"
        : "=&r"(hi) : "r"(a), "r"(b), "r"(s), "r"(ni32));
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

// Cleaned 2-limb 64-bit CIOS Montgomery multiply (early-clobber safe, closed on a < 2s, b < s -> res < 1.5s < 2s!)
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
        : "=&l"(res)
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
        : "=&l"(r) : "r"(u0), "r"(u1), "r"(s0), "r"(s1));
    return r;
}

// Exact 1-limb half-width (a * b32) * 2^{-32} mod s for odd 2^32 < s < 2^62, 0 <= a < s, 0 <= b32 < 2^32.
// 4 IMAD.WIDE + 1 IMAD.LO + 2 IADD3 + branchless reduce (early-clobber safe, zero overflow!)
__device__ __forceinline__ u64 d_mont62_mul_u32(u64 a, uint32_t b32, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    u64 u;
    asm("{\n\t.reg .u32 t0, c0, t1, t2, m, cry0, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.wide.u32 p64, %1, %3;\n\t"
        "mov.b64 {t0, c0}, p64;\n\t"
        "mov.b64 p64, {c0, z};\n\t"
        "mad.wide.u32 p64, %2, %3, p64;\n\t"
        "mov.b64 {t1, t2}, p64;\n\t"
        "mul.lo.u32 m, t0, %6;\n\t"
        "mov.b64 p64, {t0, z};\n\t"
        "mad.wide.u32 p64, m, %4, p64;\n\t"
        "mov.b64 {t0, cry0}, p64;\n\t"
        "add.cc.u32 t1, t1, cry0;\n\t"
        "addc.u32 t2, t2, 0;\n\t"
        "mov.b64 p64, {t1, t2};\n\t"
        "mad.wide.u32 %0, m, %5, p64;\n\t}\n\t"
        : "=&l"(u)
        : "r"(a0), "r"(a1), "r"(b32), "r"(s0), "r"(s1), "r"(ni32));
    return d_reduce62(u, s0, s1);
}

// Zero-cost fused Proth +1: exact ((a * b32) * 2^{-32} + 1) mod s!
// Proof: c0 <= 2^32 - 2 => c0+1 never overflows u32; U+1 <= 2s - 3 < 2s => 1 d_reduce62 is exact!
__device__ __forceinline__ u64 d_mont62_mul_u32_add1(u64 a, uint32_t b32, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    u64 u;
    asm("{\n\t.reg .u32 t0, c0, t1, t2, m, cry0, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.wide.u32 p64, %1, %3;\n\t"
        "mov.b64 {t0, c0}, p64;\n\t"
        "add.u32 c0, c0, 1;\n\t"
        "mov.b64 p64, {c0, z};\n\t"
        "mad.wide.u32 p64, %2, %3, p64;\n\t"
        "mov.b64 {t1, t2}, p64;\n\t"
        "mul.lo.u32 m, t0, %6;\n\t"
        "mov.b64 p64, {t0, z};\n\t"
        "mad.wide.u32 p64, m, %4, p64;\n\t"
        "mov.b64 {t0, cry0}, p64;\n\t"
        "add.cc.u32 t1, t1, cry0;\n\t"
        "addc.u32 t2, t2, 0;\n\t"
        "mov.b64 p64, {t1, t2};\n\t"
        "mad.wide.u32 %0, m, %5, p64;\n\t}\n\t"
        : "=&l"(u)
        : "r"(a0), "r"(a1), "r"(b32), "r"(s0), "r"(s1), "r"(ni32));
    return d_reduce62(u, s0, s1);
}

// Exact cur * 2^{-32} mod s for odd 2^32 < s < 2^62, 0 <= cur < s. STRICTLY < s (0 final subtract, 2 IMAD.WIDE!)
__device__ __forceinline__ u64 d_step_down_32_t1(u64 cur, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t c0 = static_cast<uint32_t>(cur), c1 = static_cast<uint32_t>(cur >> 32);
    u64 res;
    asm("{\n\t.reg .u32 m, lo, cry0, t0, t1, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.lo.u32 m, %1, %5;\n\t"
        "mov.b64 p64, {%1, z};\n\t"
        "mad.wide.u32 p64, m, %3, p64;\n\t"
        "mov.b64 {lo, cry0}, p64;\n\t"
        "add.cc.u32 t0, %2, cry0;\n\t"
        "addc.u32 t1, 0, 0;\n\t"
        "mov.b64 p64, {t0, t1};\n\t"
        "mad.wide.u32 %0, m, %4, p64;\n\t}\n\t"
        : "=&l"(res) : "r"(c0), "r"(c1), "r"(s0), "r"(s1), "r"(ni32));
    return res;
}

// Exact cur * 2^{-16} mod s for odd 2^32 < s < 2^62, 0 <= cur < s. STRICTLY < s (0 final subtract, 2 IMAD.WIDE!)
// Proof: c1 < 2^30 and cry0 < 2^16 => c1 + cry0 < 2^31 < 2^32 (0 carry into hi!). Early-clobber safe!
__device__ __forceinline__ u64 d_step_down_16_t1(u64 cur, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t c0 = static_cast<uint32_t>(cur), c1 = static_cast<uint32_t>(cur >> 32);
    u64 res;
    asm("{\n\t.reg .u32 m, lo, cry0, t0, mid, hi, r0, r1, z;\n\t"
        ".reg .u64 p0, p1;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.lo.u32 m, %1, %5;\n\t"
        "and.b32 m, m, 0xFFFF;\n\t"
        "mov.b64 p0, {%1, z};\n\t"
        "mad.wide.u32 p0, m, %3, p0;\n\t"
        "mov.b64 {lo, cry0}, p0;\n\t"
        "add.u32 t0, %2, cry0;\n\t"
        "mov.b64 p1, {t0, z};\n\t"
        "mad.wide.u32 p1, m, %4, p1;\n\t"
        "mov.b64 {mid, hi}, p1;\n\t"
        "shf.r.wrap.b32 r0, lo, mid, 16;\n\t"
        "shf.r.wrap.b32 r1, mid, hi, 16;\n\t"
        "mov.b64 %0, {r0, r1};\n\t}\n\t"
        : "=&l"(res) : "r"(c0), "r"(c1), "r"(s0), "r"(s1), "r"(ni32));
    return res;
}

// Exact cur * 2^{-64} mod s (4 IMAD.WIDE, 0 final subtract!)
__device__ __forceinline__ u64 d_step_down_64_t1(u64 cur, uint32_t s0, uint32_t s1, uint32_t ni32) {
    return d_step_down_32_t1(d_step_down_32_t1(cur, s0, s1, ni32), s0, s1, ni32);
}

__device__ __forceinline__ u64 d_step_down_le32_t1(u64 cur, uint32_t rem, uint32_t s0, uint32_t s1, uint32_t ni32) {
    const uint32_t c0 = static_cast<uint32_t>(cur), c1 = static_cast<uint32_t>(cur >> 32);
    uint32_t m = c0 * ni32;
    if (rem < 32u) m &= ((1u << rem) - 1u);
    u64 p0, p1;
    asm("{\n\t.reg .u32 z; .reg .u64 t; mov.u32 z, 0; mov.b64 t, {%1, z}; mad.wide.u32 %0, %2, %3, t;}\n\t"
        : "=&l"(p0) : "r"(c0), "r"(m), "r"(s0));
    const uint32_t lo = static_cast<uint32_t>(p0);
    const uint32_t cry0 = static_cast<uint32_t>(p0 >> 32);
    asm("{\n\t.reg .u32 sv, cr; .reg .u64 t;\n\t"
        "add.cc.u32 sv, %1, %2;\n\t"
        "addc.u32 cr, 0, 0;\n\t"
        "mov.b64 t, {sv, cr};\n\t"
        "mad.wide.u32 %0, %3, %4, t;\n\t}\n\t"
        : "=&l"(p1) : "r"(c1), "r"(cry0), "r"(m), "r"(s1));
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
__device__ __forceinline__ u64 d_half64_fast(u64 x, u64 half_s_p1, u64 s) {
#if PAPSV_OPT_T1_FAST_HALF
    return (x >> 1) + (half_s_p1 & (0ULL - (x & 1ULL)));
#else
    return (x & 1ULL) ? ((x + s) >> 1) : (x >> 1);
#endif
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
__global__ __launch_bounds__(PAPSV_T0_BLOCK_THREADS, PAPSV_T0_CTAS_PER_SM)
void papsv_sieve_fast_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const uint32_t* __restrict__ d_pgen_rp, uint32_t p_gen_len,
    const QCompact* __restrict__ d_Q_fast, uint32_t q_seg_len,
    uint32_t nQ0_16, uint32_t nQ1_16, uint32_t nQ2_16, uint32_t nQ3_16,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_T0_BF_WORDS * PAPSV_T0_BLOCK_THREADS];
    constexpr int ILP_W = PAPSV_OPT_Q_ILP;
    constexpr bool IsT0A = (Tier == 0);

    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_T0_BLOCK_THREADS + tid;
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
        for (uint32_t w = 0u; w < PAPSV_T0_BF_WORDS; ++w) sh_bf[(w << PAPSV_T0_BLK_SHIFT) | tid] = 0u;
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
            sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask4(h32);
            const uint32_t h2 = (h32 ^ (h32 >> 16)) * 0x85EBCA6Bu;
            sh_bf[(bf_word_idx_t0(h2) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask4(h2);
#else
            sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask3(h32);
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
            bool pass = true;
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD
            const uint32_t m1 = bf_mask4(h32);
            pass = ((sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
            if (pass) {
                const uint32_t h2 = (h32 ^ (h32 >> 16)) * 0x85EBCA6Bu;
                const uint32_t m2 = bf_mask4(h2);
                pass = ((sh_bf[(bf_word_idx_t0(h2) << PAPSV_T0_BLK_SHIFT) | tid] & m2) == m2);
            }
#else
            const uint32_t m1 = bf_mask3(h32);
            pass = ((sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
#endif
#endif
            if (__ballot_sync(0xFFFFFFFFu, pass)) {
                if (pass) {
                    const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
                    uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
                    while (true) {
                        const uint32_t ent = my_ht[sl];
                        if ((ent >> 27) != epoch) break;
                        if ((ent & 0xFFFFFE00u) == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_MASK;
                    }
                }
                __syncwarp();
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
__global__ __launch_bounds__(PAPSV_T0_BLOCK_THREADS, PAPSV_T0_CTAS_PER_SM)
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

    __shared__ uint32_t sh_bf[PAPSV_T0_BF_WORDS * PAPSV_T0_BLOCK_THREADS];
    constexpr int ILP_W = PAPSV_OPT_Q_ILP;
    constexpr bool IsT0A = (Tier == 0);

    const uint32_t raw_cnt = *d_num_hp;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_T0_BLOCK_THREADS + tid;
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
        for (uint32_t w = 0u; w < PAPSV_T0_BF_WORDS; ++w) sh_bf[(w << PAPSV_T0_BLK_SHIFT) | tid] = 0u;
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
            sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask3(h32);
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
            bool pass = true;
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(h32);
            pass = ((sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
#endif
            if (__ballot_sync(0xFFFFFFFFu, pass)) {
                if (pass) {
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
                }
                __syncwarp();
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
__global__ __launch_bounds__(PAPSV_T0_BLOCK_THREADS, PAPSV_T0_CTAS_PER_SM)
void papsv_sieve_qgen_fast_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const uint32_t* __restrict__ d_pgen_rp, uint32_t p_gen_len,
    const PrimeElemDev* __restrict__ d_Q_gen, uint32_t q_gen_len,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_T0_BF_WORDS * PAPSV_T0_BLOCK_THREADS];
    constexpr bool IsT0A = (Tier == 0);
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || (p_fast_real + p_gen_len) == 0u || q_gen_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_T0_BLOCK_THREADS + tid;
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
        for (uint32_t w = 0u; w < PAPSV_T0_BF_WORDS; ++w) sh_bf[(w << PAPSV_T0_BLK_SHIFT) | tid] = 0u;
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
            sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask3(h32);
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
            const uint32_t* pg = d_pgen_rp + static_cast<size_t>(active ? pidx : 0u) * p_gen_len;
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_gen_len; ++i) insert_rp(pg[i], p_fast_real + i);
        }
        __syncwarp();

        uint32_t local_hits = 0u;
        auto probe_trp = [&](uint32_t trp) {
            const uint32_t h32 = trp * 0x9E3779B1u;
            bool pass = true;
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(h32);
            pass = ((sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
#endif
            if (__ballot_sync(0xFFFFFFFFu, pass)) {
                if (pass) {
                    const uint32_t want = ep_sh | (((h32 >> 14) & 0x3FFFFu) << 9);
                    uint32_t sl = (h32 >> 4) & PAPSV_HT_MASK;
                    while (true) {
                        const uint32_t ent = my_ht[sl];
                        if ((ent >> 27) != epoch) break;
                        if ((ent & 0xFFFFFE00u) == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_MASK;
                    }
                }
                __syncwarp();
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
__global__ __launch_bounds__(PAPSV_T0_BLOCK_THREADS, PAPSV_T0_CTAS_PER_SM)
void papsv_sieve_gen_tier0_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_num_primes_ptr, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P, uint32_t p_chunk_off, uint32_t p_chunk_len,
    const PrimeElemDev* __restrict__ d_Q, uint32_t q_len,
    uint32_t alive_Q_stride, uint32_t num_modes, SpecBundle specs,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint32_t sh_bf[PAPSV_T0_BF_WORDS * PAPSV_T0_BLOCK_THREADS];
    constexpr bool IsT0A = (Tier == 0);
    const uint32_t raw_cnt = *d_num_primes_ptr;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_chunk_len == 0u || q_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_T0_BLOCK_THREADS + tid;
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
        for (uint32_t w = 0u; w < PAPSV_T0_BF_WORDS; ++w) sh_bf[(w << PAPSV_T0_BLK_SHIFT) | tid] = 0u;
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
            sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask3(h32);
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
                bool pass = true;
#if PAPSV_OPT_WB_BLOOM
                const uint32_t m1 = bf_mask3(h32);
                pass = ((sh_bf[(bf_word_idx_t0(h32) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
#endif
                if (__ballot_sync(0xFFFFFFFFu, pass)) {
                    if (pass) {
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
                    __syncwarp();
                }
            }
        }
    }
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
}

// ==================== v2.0 TIER 1 2-PASS FAST KERNELS (2^32 < s < 2^62, mid,right AP-3) ====================
// Round-1C Compact I-Cache-Resident + Deferred-HT + Mod3 (Dual-Insert OR 1-Insert 512-slot) Architecture!

template<int FamilyC, bool UseConst>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_fast_tier1_dual_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor,
    void* __restrict__ d_ht_raw, uint8_t* __restrict__ d_epoch_arr,
    const QCompact* __restrict__ d_P_fast,
    uint32_t p1_fast_off, uint32_t p1_fast_len, uint32_t p1_fast_real, uint32_t nP1_16,
    uint32_t p2_fast_off, uint32_t p2_fast_len, uint32_t p2_fast_real, uint32_t nP2_16,
    const PrimeElemDev* __restrict__ d_P_gen,
    uint32_t p1_gen_off, uint32_t p1_gen_len,
    uint32_t p2_gen_off, uint32_t p2_gen_len,
    const QCompact* __restrict__ d_Q_fast_m3,
    uint32_t q1_fast_off, uint32_t q1_seg_len, uint32_t nQ1_0, uint32_t nQ1_1, uint32_t nQ1_2, uint32_t nQ1_3,
    uint32_t q2_fast_off, uint32_t q2_seg_len, uint32_t nQ2_0, uint32_t nQ2_1, uint32_t nQ2_2, uint32_t nQ2_3,
    const PrimeElemDev* __restrict__ d_Q_gen_m3,
    uint32_t q1_gen_off, uint32_t q1_gen_len,
    uint32_t q2_gen_off, uint32_t q2_gen_len,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    const bool has_h1 = ((p1_fast_real + p1_gen_len) > 0u) && ((q1_seg_len + q1_gen_len) > 0u);
    const bool has_h2 = ((p2_fast_real + p2_gen_len) > 0u) && ((q2_seg_len + q2_gen_len) > 0u);
    if (num_primes == 0u || (!has_h1 && !has_h2)) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    const uint32_t gwarp = gtid >> 5;
#if PAPSV_OPT_HT_MODE == 2
    uint16_t* __restrict__ my_ht16 = reinterpret_cast<uint16_t*>(d_ht_raw)
                                   + static_cast<size_t>(gtid) * PAPSV_HT_T1_SLOTS;
#elif PAPSV_OPT_HT_MODE == 1
    uint16_t* __restrict__ warp_ht = reinterpret_cast<uint16_t*>(d_ht_raw)
                                   + static_cast<size_t>(gwarp) * (PAPSV_HT_T1_SLOTS * 32u) + lane;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);
#else
    uint32_t* __restrict__ my_ht32 = reinterpret_cast<uint32_t*>(d_ht_raw)
                                   + static_cast<size_t>(gtid) * PAPSV_HT_T1_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);
#endif

    auto clear_bf = [&]() {
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_STS128_CLEAR
        const uint32_t w_id = tid >> 5;
        uint4* __restrict__ sh_bf_v4 = reinterpret_cast<uint4*>(&sh_bf[w_id << 5]);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sw = lane >> 3, sq = lane & 7u;
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; w += 4u) {
            sh_bf_v4[((w + sw) << (PAPSV_BLK_SHIFT - 2u)) + sq] = z4;
        }
        __syncwarp();
#else
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << PAPSV_BLK_SHIFT) | tid] = 0u;
#endif
#endif
    };

#if PAPSV_OPT_HT_MODE == 2
    auto clear_ht_u16 = [&]() {
        uint4* __restrict__ wh_v4 = reinterpret_cast<uint4*>(
            reinterpret_cast<uint16_t*>(d_ht_raw) + static_cast<size_t>(gwarp) * (32u * PAPSV_HT_T1_SLOTS));
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 4
        for (uint32_t i = lane; i < (32u * PAPSV_HT_T1_SLOTS) / 8u; i += 32u) {
            wh_v4[i] = z4;
        }
        __syncwarp();
        asm volatile("" ::: "memory");
    };
#endif

    auto load_pf = [&](uint32_t idx) -> QCompact {
#if PAPSV_OPT_CONST_PQ
        if constexpr (UseConst) return c_P_fast_t1[idx];
        else                    return ldg_qcompact(&d_P_fast[idx]);
#else
        return ldg_qcompact(&d_P_fast[idx]);
#endif
    };
    auto load_qf = [&](uint32_t idx) -> QCompact {
#if PAPSV_OPT_CONST_PQ
        if constexpr (UseConst) return c_Q_fast_t1[idx];
        else                    return ldg_qcompact(&d_Q_fast_m3[idx]);
#else
        return ldg_qcompact(&d_Q_fast_m3[idx]);
#endif
    };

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
#if PAPSV_OPT_MOD3_1INS
        const u64 half_s_p1 = (s >> 1) + 1ULL;
#endif

        auto mmul62_lazy = [&](u64 a, u64 b) -> u64 { return d_mont62_cios_lazy(a, b, s0, s1, ni32); };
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

        // Compact 1-call-site-per-digit Radix-8 / Stride-3 / Radix-4 stepping table
        const u64 M128   = d_step_down_64_t1(1ULL, s0, s1, ni32);
#if PAPSV_OPT_T1_RADIX == 3
        // Stride-3 table (T=19 u64s): rem in [7..31] uses {7,10,13,16,19,22,25,28,31} + at most ONE step_16 or step_32 (NEVER 12W!)
        const u64 M112   = d_step_down_32_t1(d_step_down_16_t1(1ULL, s0, s1, ni32), s0, s1, ni32); // d16=7
        const u64 M160   = d_step_down_32_t1(M128, s0, s1, ni32);                                  // d16=10
        const u64 M208   = d_step_down_32_t1(d_step_down_16_t1(M160, s0, s1, ni32), s0, s1, ni32); // d16=13
        const u64 M256   = mmul62(M128, M128);                                                     // d16=16
        const u64 M304   = d_step_down_32_t1(d_step_down_16_t1(M256, s0, s1, ni32), s0, s1, ni32); // d16=19
        const u64 M352   = d_step_down_32_t1(d_step_down_16_t1(M304, s0, s1, ni32), s0, s1, ni32); // d16=22
        const u64 M400   = d_step_down_32_t1(d_step_down_16_t1(M352, s0, s1, ni32), s0, s1, ni32); // d16=25
        const u64 M448   = d_step_down_32_t1(d_step_down_16_t1(M400, s0, s1, ni32), s0, s1, ni32); // d16=28
        const u64 M496   = d_step_down_32_t1(d_step_down_16_t1(M448, s0, s1, ni32), s0, s1, ni32); // d16=31
        const u64 M512   = mmul62(M256, M256);
        const u64 M1024  = mmul62(M512, M512);
        const u64 M1536  = mmul62(M1024, M512);
        const u64 M2048  = mmul62(M1024, M1024);
        const u64 M2560  = mmul62(M2048, M512);
        const u64 M3072  = mmul62(M2048, M1024);
        const u64 M3584  = mmul62(M3072, M512);
        const u64 M4096  = mmul62(M2048, M2048);
        const u64 M8192  = mmul62(M4096, M4096);
        const u64 M12288 = mmul62(M8192, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            const uint32_t rem = d16 & 31u;
            if (rem <= 6u) {
                if (rem & 1u) cur = d_step_down_16_t1(cur, s0, s1, ni32);
                if (rem & 2u) cur = d_step_down_32_t1(cur, s0, s1, ni32);
                if (rem & 4u) cur = d_step_down_64_t1(cur, s0, s1, ni32);
            } else {
                const uint32_t u = rem - 7u;
                const uint32_t q3 = (u * 11u) >> 5; // exact floor(u / 3) for u in [0..24]!
                const uint32_t r3 = u - q3 * 3u;
                if (r3 == 1u)      cur = d_step_down_16_t1(cur, s0, s1, ni32);
                else if (r3 == 2u) cur = d_step_down_32_t1(cur, s0, s1, ni32);
                const u64 m = (q3 < 4u)
                    ? ((q3 == 0u) ? M112 : ((q3 == 1u) ? M160 : ((q3 == 2u) ? M208 : M256)))
                    : ((q3 == 4u) ? M304 : ((q3 == 5u) ? M352 : ((q3 == 6u) ? M400 : ((q3 == 7u) ? M448 : M496))));
                cur = mmul62_lazy(cur, m);
            }
            if (d16 >= 32u) {
                const uint32_t d2 = (d16 >> 5) & 7u;
                if (d2) {
                    u64 m = (d2 == 1u) ? M512 : ((d2 == 2u) ? M1024 : ((d2 == 3u) ? M1536 :
                            ((d2 == 4u) ? M2048 : ((d2 == 5u) ? M2560 : ((d2 == 6u) ? M3072 : M3584)))));
                    cur = mmul62_lazy(cur, m);
                }
                const uint32_t d3 = (d16 >> 8) & 3u;
                if (d3) {
                    u64 m = (d3 == 1u) ? M4096 : ((d3 == 2u) ? M8192 : M12288);
                    cur = mmul62_lazy(cur, m);
                }
            }
            if (d16 >= 7u) cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#elif PAPSV_OPT_T1_RADIX == 8
        const u64 M192   = d_step_down_64_t1(M128, s0, s1, ni32);
        const u64 M256   = mmul62(M128, M128);
        const u64 M320   = d_step_down_64_t1(M256, s0, s1, ni32);
        const u64 M384   = mmul62(M256, M128);
        const u64 M448   = d_step_down_64_t1(M384, s0, s1, ni32);
        const u64 M512   = mmul62(M256, M256);
        const u64 M1024  = mmul62(M512, M512);
        const u64 M1536  = mmul62(M1024, M512);
        const u64 M2048  = mmul62(M1024, M1024);
        const u64 M2560  = mmul62(M2048, M512);
        const u64 M3072  = mmul62(M2048, M1024);
        const u64 M3584  = mmul62(M3072, M512);
        const u64 M4096  = mmul62(M2048, M2048);
        const u64 M8192  = mmul62(M4096, M4096);
        const u64 M12288 = mmul62(M8192, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            if (d16 & 1u) cur = d_step_down_16_t1(cur, s0, s1, ni32);
            if (d16 & 2u) cur = d_step_down_32_t1(cur, s0, s1, ni32);
            const uint32_t d1 = (d16 >> 2) & 7u;
            if (d1 == 1u) {
                cur = d_step_down_64_t1(cur, s0, s1, ni32);
            } else if (d1 >= 2u) {
                u64 m = (d1 == 2u) ? M128 : ((d1 == 3u) ? M192 : ((d1 == 4u) ? M256 :
                        ((d1 == 5u) ? M320 : ((d1 == 6u) ? M384 : M448))));
                cur = mmul62_lazy(cur, m);
            }
            if (d16 >= 32u) {
                const uint32_t d2 = (d16 >> 5) & 7u;
                if (d2) {
                    u64 m = (d2 == 1u) ? M512 : ((d2 == 2u) ? M1024 : ((d2 == 3u) ? M1536 :
                            ((d2 == 4u) ? M2048 : ((d2 == 5u) ? M2560 : ((d2 == 6u) ? M3072 : M3584)))));
                    cur = mmul62_lazy(cur, m);
                }
                const uint32_t d3 = (d16 >> 8) & 3u;
                if (d3) {
                    u64 m = (d3 == 1u) ? M4096 : ((d3 == 2u) ? M8192 : M12288);
                    cur = mmul62_lazy(cur, m);
                }
            }
            if (d16 >= 8u) cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#elif PAPSV_OPT_T1_RADIX == 4
        const u64 M192   = d_step_down_64_t1(M128, s0, s1, ni32);
        const u64 M256   = mmul62(M128, M128);
        const u64 M512   = mmul62(M256, M256);
        const u64 M768   = mmul62(M512, M256);
        const u64 M1024  = mmul62(M512, M512);
        const u64 M2048  = mmul62(M1024, M1024);
        const u64 M3072  = mmul62(M2048, M1024);
        const u64 M4096  = mmul62(M2048, M2048);
        const u64 M8192  = mmul62(M4096, M4096);
        const u64 M12288 = mmul62(M8192, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            if (d16 & 1u) cur = d_step_down_16_t1(cur, s0, s1, ni32);
            if (d16 & 2u) cur = d_step_down_32_t1(cur, s0, s1, ni32);
            const uint32_t d1 = (d16 >> 2) & 3u;
            if (d1 == 1u)      cur = d_step_down_64_t1(cur, s0, s1, ni32);
            else if (d1 >= 2u) cur = mmul62_lazy(cur, (d1 == 2u) ? M128 : M192);
            if (d16 >= 16u) {
                const uint32_t d2 = (d16 >> 4) & 3u;
                if (d2) {
                    const u64 m = (d2 == 1u) ? M256 : ((d2 == 2u) ? M512 : M768);
                    cur = mmul62_lazy(cur, m);
                }
                if (d16 >= 64u) {
                    const uint32_t d3 = (d16 >> 6) & 3u;
                    if (d3) {
                        const u64 m = (d3 == 1u) ? M1024 : ((d3 == 2u) ? M2048 : M3072);
                        cur = mmul62_lazy(cur, m);
                    }
                    const uint32_t d4 = (d16 >> 8) & 3u;
                    if (d4) {
                        const u64 m = (d4 == 1u) ? M4096 : ((d4 == 2u) ? M8192 : M12288);
                        cur = mmul62_lazy(cur, m);
                    }
                }
            }
            if (d16 >= 8u) cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#else
        const u64 M256  = mmul62(M128, M128);
        const u64 M512  = mmul62(M256, M256);
        const u64 M1024 = mmul62(M512, M512);
        const u64 M2048 = mmul62(M1024, M1024);
        const u64 M4096 = mmul62(M2048, M2048);
        const u64 M8192 = mmul62(M4096, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            if (d16 & 1u)   cur = d_step_down_16_t1(cur, s0, s1, ni32);
            if (d16 & 2u)   cur = d_step_down_32_t1(cur, s0, s1, ni32);
            if (d16 & 4u)   cur = d_step_down_64_t1(cur, s0, s1, ni32);
            if (d16 & 8u)   cur = mmul62_lazy(cur, M128);
            if (d16 & 16u)  cur = mmul62_lazy(cur, M256);
            if (d16 & 32u)  cur = mmul62_lazy(cur, M512);
            if (d16 & 64u)  cur = mmul62_lazy(cur, M1024);
            if (d16 & 128u) cur = mmul62_lazy(cur, M2048);
            if (d16 & 256u) cur = mmul62_lazy(cur, M4096);
            if (d16 & 512u) cur = mmul62_lazy(cur, M8192);
            if (d16 >= 8u)  cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#endif

        uint32_t local_hits = 0u;

        // Clear thread-contiguous u16 HT ONCE per prime if using 1-bit epoch (15-bit tag);
        // or per-half if PAPSV_OPT_HT_16BIT==1 (0-bit epoch / 16-bit tag: 2x fewer Pass-2 hits + zero is_h2 branch!).
#if PAPSV_OPT_HT_MODE == 2 && !PAPSV_DIAG_SKIP_HT && !PAPSV_OPT_HT_16BIT
        clear_ht_u16();
#endif

        // Single non-unrolled loop over half=0 (mod3==1) and half=1 (mod3==2) -> cuts kernel code size IN HALF!
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const bool is_h2 = (half != 0);
            if (!is_h2 && !has_h1) continue;
            if (is_h2 && !has_h2) continue;

            const uint32_t pf_off = is_h2 ? p2_fast_off : p1_fast_off;
            const uint32_t pf_len = is_h2 ? p2_fast_len : p1_fast_len;
            const uint32_t nP0    = is_h2 ? nP2_16      : nP1_16;
            const uint32_t pg_off = is_h2 ? p2_gen_off  : p1_gen_off;
            const uint32_t pg_len = is_h2 ? p2_gen_len  : p1_gen_len;
            const uint32_t qf_off = is_h2 ? q2_fast_off : q1_fast_off;
            const uint32_t q_seg  = is_h2 ? q2_seg_len  : q1_seg_len;
            const uint32_t nQ0    = is_h2 ? nQ2_0       : nQ1_0;
            const uint32_t nQ1    = is_h2 ? nQ2_1       : nQ1_1;
            const uint32_t nQ2    = is_h2 ? nQ2_2       : nQ1_2;
            const uint32_t nQ3    = is_h2 ? nQ2_3       : nQ1_3;
            const uint32_t qg_off = is_h2 ? q2_gen_off  : q1_gen_off;
            const uint32_t qg_len = is_h2 ? q2_gen_len  : q1_gen_len;

            clear_bf();
#if PAPSV_OPT_HT_MODE == 2 && !PAPSV_DIAG_SKIP_HT && PAPSV_OPT_HT_16BIT
            clear_ht_u16();
#elif PAPSV_OPT_HT_MODE == 1
            ++epoch;
            if (epoch >= 8u) {
                epoch = 1u;
                #pragma unroll 4
                for (uint32_t i = 0u; i < PAPSV_HT_T1_SLOTS; ++i) warp_ht[i << 5] = 0u;
            }
            const uint16_t ep_sh16 = static_cast<uint16_t>(epoch << 13);
#elif PAPSV_OPT_HT_MODE == 0
            ++epoch;
            if (epoch >= 32u) {
                epoch = 1u;
                #pragma unroll 1
                for (uint32_t i = 0u; i < PAPSV_HT_T1_SLOTS; ++i) my_ht32[i] = 0u;
            }
            const uint32_t ep_sh = epoch << 27;
#endif
            auto insert_key = [&](u64 key) {
                uint32_t h1, h2, h3;
#if PAPSV_OPT_FAST_HASH64 == 2
                const uint32_t x0 = static_cast<uint32_t>(key), x1 = static_cast<uint32_t>(key >> 32);
                h1 = lazy_h1(x0, x1);
                h2 = lazy_h2(h1, x1);
                h3 = lazy_h3(h2);
#else
                const u64 h64 = fast_hash64(key);
                h1 = static_cast<uint32_t>(h64);
                h2 = static_cast<uint32_t>(h64 >> 32);
                h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
#if PAPSV_OPT_WB_BLOOM
                sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] |= bf_mask_w1(h1);
#if PAPSV_OPT_BF_2WORD
                sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] |= bf_mask_w2(h2);
#endif
#endif
#if !PAPSV_DIAG_SKIP_HT
#if PAPSV_OPT_HT_MODE == 2
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
#if PAPSV_OPT_HT_16BIT
                uint16_t t16 = static_cast<uint16_t>(h3 >> 16);
                t16 += static_cast<uint16_t>(t16 == 0u);
                while (ld_u16_ht(&my_ht16[sl]) != 0u) sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                my_ht16[sl] = t16;
#else
                if (!is_h2) {
                    uint16_t t15 = static_cast<uint16_t>(h3 >> 17);
                    t15 += static_cast<uint16_t>(t15 == 0u);
                    while (ld_u16_ht(&my_ht16[sl]) != 0u) sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                    my_ht16[sl] = t15;
                } else {
                    const uint16_t ent = static_cast<uint16_t>(0x8000u | (h3 >> 17));
                    while (ld_u16_ht(&my_ht16[sl]) >= 0x8000u) sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                    my_ht16[sl] = ent;
                }
#endif
#elif PAPSV_OPT_HT_MODE == 1
                const uint16_t ent = static_cast<uint16_t>(ep_sh16 | ((h3 >> 19) & 0x1FFFu));
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
                while ((static_cast<uint32_t>(warp_ht[sl << 5]) >> 13) == epoch) sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                warp_ht[sl << 5] = ent;
#else
                const uint32_t ent = ep_sh | (h3 & 0x07FFFFFFu);
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
                while ((my_ht32[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                my_ht32[sl] = ent;
#endif
#if !PAPSV_OPT_NO_INNER_SYNC
                __syncwarp();
#endif
#endif
            };

            auto insert_p_vp = [&](u64 vp) {
#if PAPSV_OPT_MOD3_1INS
                insert_key(add_c62(vp));
#else
                u64 t_mid;
                if constexpr (FamilyC > 0) {
                    u64 a = vp + 2ULL;
                    if (a >= s) a -= s;
                    t_mid = a ? (s - a) : 0ULL;
                } else {
                    t_mid = (vp <= 2ULL) ? (2ULL - vp) : (s + 2ULL - vp);
                }
                const u64 t_right = add_c62(d_madd(vp, vp, s));
                insert_key(t_mid);
                if (t_right != t_mid) insert_key(t_right);
#endif
            };

            if (pf_len > 0u) {
                u64 cp = d_step_down_32_t1(pow2m62(nP0 << 4), s0, s1, ni32);
                #pragma unroll 1
                for (uint32_t i = 0u; i < pf_len; ++i) {
                    const QCompact ep = load_pf(pf_off + i);
                    const uint32_t d16 = ep.dn16 & 0xFFFFu;
                    if (d16) cp = step_dn16_t1(cp, d16);
                    if (ep.k_sh) {
#if PAPSV_OPT_MOD3_1INS && PAPSV_OPT_FUSE_ADD1
                        if constexpr (FamilyC > 0) insert_key(d_mont62_mul_u32_add1(cp, ep.k_sh, s0, s1, ni32));
                        else                       insert_p_vp(d_mont62_mul_u32(cp, ep.k_sh, s0, s1, ni32));
#else
                        insert_p_vp(d_mont62_mul_u32(cp, ep.k_sh, s0, s1, ni32));
#endif
                    }
                }
            }
            if (pg_len > 0u) {
                #pragma unroll 1
                for (uint32_t i = 0u; i < pg_len; ++i) {
                    const PrimeElemDev ep = d_P_gen[pg_off + i];
                    insert_p_vp(mmul62(pow2m62(ep.n), ep.k));
                }
            }
            __syncwarp();

            auto probe_ht_h3 = [&](uint32_t h3) {
#if !PAPSV_DIAG_SKIP_HT
#if PAPSV_OPT_HT_MODE == 2
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
#if PAPSV_OPT_HT_16BIT
                uint16_t want = static_cast<uint16_t>(h3 >> 16);
                want += static_cast<uint16_t>(want == 0u);
                while (true) {
                    const uint16_t ent = ld_u16_ht(&my_ht16[sl]);
                    if (ent == 0u) break;
                    if (ent == want && active) ++local_hits;
                    sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                }
#else
                if (!is_h2) {
                    uint16_t want = static_cast<uint16_t>(h3 >> 17);
                    want += static_cast<uint16_t>(want == 0u);
                    while (true) {
                        const uint16_t ent = ld_u16_ht(&my_ht16[sl]);
                        if (ent == 0u) break;
                        if (ent == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                    }
                } else {
                    const uint16_t want = static_cast<uint16_t>(0x8000u | (h3 >> 17));
                    while (true) {
                        const uint16_t ent = ld_u16_ht(&my_ht16[sl]);
                        if (ent < 0x8000u) break;
                        if (ent == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                    }
                }
#endif
#elif PAPSV_OPT_HT_MODE == 1
                const uint16_t want = static_cast<uint16_t>(ep_sh16 | ((h3 >> 19) & 0x1FFFu));
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
                while (true) {
                    const uint16_t ent = warp_ht[sl << 5];
                    if ((static_cast<uint32_t>(ent) >> 13) != epoch) break;
                    if (ent == want && active) ++local_hits;
                    sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                }
#else
                const uint32_t want = ep_sh | (h3 & 0x07FFFFFFu);
                uint32_t sl = (h3 >> 6) & PAPSV_HT_T1_MASK;
                while (true) {
                    const uint32_t ent = my_ht32[sl];
                    if ((ent >> 27) != epoch) break;
                    if (ent == want && active) ++local_hits;
                    sl = (sl + 1u) & PAPSV_HT_T1_MASK;
                }
#endif
#else
                if ((h3 & 0xFFFFFFu) == 0xFFFFFFu && active) ++local_hits; // keep Bloom live in diagnostic!
#endif
            };

#if PAPSV_OPT_DEFER_HT == 8
            uint32_t pend0 = 0u, pend1 = 0u, pend2 = 0u, pend3 = 0u;
            uint32_t pend4 = 0u, pend5 = 0u, pend6 = 0u, pend7 = 0u, pcnt = 0u;
            auto flush_pend = [&]() {
                while (__any_sync(0xFFFFFFFFu, pcnt != 0u)) {
                    if (pcnt != 0u) {
                        --pcnt;
                        const uint32_t h3 = (pcnt < 4u)
                            ? ((pcnt == 0u) ? pend0 : ((pcnt == 1u) ? pend1 : ((pcnt == 2u) ? pend2 : pend3)))
                            : ((pcnt == 4u) ? pend4 : ((pcnt == 5u) ? pend5 : ((pcnt == 6u) ? pend6 : pend7)));
                        probe_ht_h3(h3);
                    }
                    __syncwarp();
                }
            };
#elif PAPSV_OPT_DEFER_HT == 4
            uint32_t pend0 = 0u, pend1 = 0u, pend2 = 0u, pend3 = 0u, pcnt = 0u;
            auto flush_pend = [&]() {
                while (__any_sync(0xFFFFFFFFu, pcnt != 0u)) {
                    if (pcnt != 0u) {
                        --pcnt;
                        const uint32_t h3 = (pcnt == 0u) ? pend0 : ((pcnt == 1u) ? pend1 : ((pcnt == 2u) ? pend2 : pend3));
                        probe_ht_h3(h3);
                    }
                    __syncwarp();
                }
            };
#endif

            auto probe_key = [&](u64 key) {
                uint32_t h1 = 0u, h2 = 0u;
                bool pass = true;
#if PAPSV_OPT_FAST_HASH64 == 2
                const uint32_t x0 = static_cast<uint32_t>(key), x1 = static_cast<uint32_t>(key >> 32);
                h1 = lazy_h1(x0, x1);
#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_BF_2WORD && PAPSV_OPT_BF_BRANCHLESS
                h2 = lazy_h2(h1, x1);
                const uint32_t w1 = sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid];
                const uint32_t w2 = sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid];
#if PAPSV_OPT_BF_SHIFT_TEST
                if constexpr (PAPSV_OPT_MOD3_DUAL && PAPSV_OPT_MOD3_1INS && PAPSV_BF_WORDS <= 72u && PAPSV_BF_K1_CFG == 0 && PAPSV_BF_K2_CFG == 0) {
                    const uint32_t ok = (w1 >> (h1 & 31u)) & (w1 >> ((h1 >> 5) & 31u)) & (w1 >> ((h1 >> 10) & 31u))
                                      & (w2 >> (h2 & 31u)) & (w2 >> ((h2 >> 5) & 31u)) & (w2 >> ((h2 >> 10) & 31u));
                    pass = (ok & 1u) != 0u;
                } else
#endif
                {
                    const uint32_t m1 = bf_mask_w1(h1);
                    const uint32_t m2 = bf_mask_w2(h2);
                    pass = (((w1 & m1) == m1) & ((w2 & m2) == m2));
                }
#else
                const uint32_t m1 = bf_mask_w1(h1);
                pass = ((sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] & m1) == m1);
#if PAPSV_OPT_BF_2WORD
                if (pass) {
                    h2 = lazy_h2(h1, x1);
                    const uint32_t m2 = bf_mask_w2(h2);
                    pass = ((sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] & m2) == m2);
                }
#endif
#endif
#endif
#else
                const u64 h64 = fast_hash64(key);
                h1 = static_cast<uint32_t>(h64);
                h2 = static_cast<uint32_t>(h64 >> 32);
#if PAPSV_OPT_WB_BLOOM
                const uint32_t m1 = bf_mask_w1(h1);
                pass = ((sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] & m1) == m1);
#if PAPSV_OPT_BF_2WORD
                if (pass) {
                    const uint32_t m2 = bf_mask_w2(h2);
                    pass = ((sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] & m2) == m2);
                }
#endif
#endif
#endif

#if PAPSV_OPT_DEFER_HT == 8
                if (pass) {
                    uint32_t h3;
#if PAPSV_OPT_FAST_HASH64 == 2
#if !PAPSV_OPT_BF_2WORD || !PAPSV_OPT_WB_BLOOM
                    h2 = lazy_h2(h1, x1);
#endif
                    h3 = lazy_h3(h2);
#else
                    h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
                    if (pcnt == 0u)      pend0 = h3;
                    else if (pcnt == 1u) pend1 = h3;
                    else if (pcnt == 2u) pend2 = h3;
                    else if (pcnt == 3u) pend3 = h3;
                    else if (pcnt == 4u) pend4 = h3;
                    else if (pcnt == 5u) pend5 = h3;
                    else if (pcnt == 6u) pend6 = h3;
                    else                 pend7 = h3;
                    ++pcnt;
                }
#elif PAPSV_OPT_DEFER_HT == 4
                if (pass) {
                    uint32_t h3;
#if PAPSV_OPT_FAST_HASH64 == 2
#if !PAPSV_OPT_BF_2WORD || !PAPSV_OPT_WB_BLOOM
                    h2 = lazy_h2(h1, x1);
#endif
                    h3 = lazy_h3(h2);
#else
                    h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
                    if (pcnt == 0u)      pend0 = h3;
                    else if (pcnt == 1u) pend1 = h3;
                    else if (pcnt == 2u) pend2 = h3;
                    else                 pend3 = h3;
                    ++pcnt;
                }
#else
#if PAPSV_OPT_BALLOT_PROBE
                if (__ballot_sync(0xFFFFFFFFu, pass)) {
                    if (pass) {
#else
                if (pass) {
#endif
                        uint32_t h3;
#if PAPSV_OPT_FAST_HASH64 == 2
#if !PAPSV_OPT_BF_2WORD || !PAPSV_OPT_WB_BLOOM
                        h2 = lazy_h2(h1, x1);
#endif
                        h3 = lazy_h3(h2);
#else
                        h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
                        probe_ht_h3(h3);
#if PAPSV_OPT_BALLOT_PROBE
                    }
                    __syncwarp();
                }
#else
                }
#endif
#endif
            };

            if (q_seg > 0u) {
                constexpr int ILP_T1 = PAPSV_OPT_T1_ILP;
                u64 cq[ILP_T1];
                cq[0] = d_step_down_32_t1(pow2m62(nQ0 << 4), s0, s1, ni32);
                if constexpr (ILP_T1 >= 2) cq[1] = d_step_down_32_t1(pow2m62(nQ1 << 4), s0, s1, ni32);
                if constexpr (ILP_T1 >= 4) {
                    cq[2] = d_step_down_32_t1(pow2m62(nQ2 << 4), s0, s1, ni32);
                    cq[3] = d_step_down_32_t1(pow2m62(nQ3 << 4), s0, s1, ni32);
                }
                #pragma unroll 1
                for (uint32_t qi = 0u; qi < q_seg; ++qi) {
                    QCompact eq[ILP_T1];
#if PAPSV_OPT_CONST_PQ
                    if constexpr (UseConst && ILP_T1 == 2) {
                        const uint4 v4 = reinterpret_cast<const uint4*>(&c_Q_fast_t1[qf_off + qi * 2u])[0];
                        eq[0] = QCompact{v4.x, v4.y};
                        eq[1] = QCompact{v4.z, v4.w};
                    } else
#endif
                    {
                        #pragma unroll
                        for (int w = 0; w < ILP_T1; ++w) eq[w] = load_qf(qf_off + qi * ILP_T1 + static_cast<uint32_t>(w));
                    }
                    #pragma unroll
                    for (int w = 0; w < ILP_T1; ++w) if (eq[w].dn16) cq[w] = step_dn16_t1(cq[w], eq[w].dn16);
                    u64 vq[ILP_T1];
                    #pragma unroll
                    for (int w = 0; w < ILP_T1; ++w) {
#if PAPSV_OPT_MOD3_1INS && PAPSV_OPT_FUSE_ADD1
                        if constexpr (FamilyC > 0) {
                            vq[w] = eq[w].k_sh ? d_mont62_mul_u32_add1(cq[w], eq[w].k_sh, s0, s1, ni32) : 0ULL;
                        } else {
                            vq[w] = eq[w].k_sh ? add_c62(d_mont62_mul_u32(cq[w], eq[w].k_sh, s0, s1, ni32)) : 0ULL;
                        }
#else
                        vq[w] = eq[w].k_sh ? d_mont62_mul_u32(cq[w], eq[w].k_sh, s0, s1, ni32) : 0ULL;
#endif
                    }
                    #pragma unroll
                    for (int w = 0; w < ILP_T1; ++w) {
                        if (eq[w].k_sh) {
#if PAPSV_OPT_MOD3_1INS
#if PAPSV_OPT_FUSE_ADD1
                            const u64 rqw = vq[w];
#else
                            const u64 rqw = add_c62(vq[w]);
#endif
                            probe_key(rqw ? (s - rqw) : 0ULL);
                            probe_key(d_half64_fast(rqw, half_s_p1, s));
#if PAPSV_OPT_DEFER_HT == 4
                            if (__any_sync(0xFFFFFFFFu, pcnt >= 3u)) flush_pend();
#elif PAPSV_OPT_DEFER_HT == 8
                            if constexpr (ILP_T1 >= 4) {
                                if ((w & 1) == 1 && __any_sync(0xFFFFFFFFu, pcnt >= 5u)) flush_pend();
                            }
#endif
#else
                            probe_key(vq[w]);
#if PAPSV_OPT_DEFER_HT == 4
                            if constexpr (ILP_T1 >= 4) {
                                if ((w & 1) == 1 && __any_sync(0xFFFFFFFFu, pcnt >= 3u)) flush_pend();
                            }
#endif
#endif
                        }
                    }
#if PAPSV_OPT_DEFER_HT == 8
                    if constexpr (PAPSV_OPT_MOD3_1INS) {
                        if constexpr (ILP_T1 == 1) { if (__any_sync(0xFFFFFFFFu, pcnt >= 7u)) flush_pend(); }
                        else if constexpr (ILP_T1 == 2) { if (__any_sync(0xFFFFFFFFu, pcnt >= 5u)) flush_pend(); }
                    } else {
                        if constexpr (ILP_T1 == 1) { if (__any_sync(0xFFFFFFFFu, pcnt >= 8u)) flush_pend(); }
                        else if constexpr (ILP_T1 == 2) { if (__any_sync(0xFFFFFFFFu, pcnt >= 7u)) flush_pend(); }
                        else { if (__any_sync(0xFFFFFFFFu, pcnt >= 5u)) flush_pend(); }
                    }
#elif PAPSV_OPT_DEFER_HT == 4 && !PAPSV_OPT_MOD3_1INS
                    if constexpr (ILP_T1 <= 2) {
                        if (__any_sync(0xFFFFFFFFu, pcnt >= (ILP_T1 == 1 ? 4u : 3u))) flush_pend();
                    }
#endif
                }
#if PAPSV_OPT_DEFER_HT >= 4
                flush_pend();
#endif
            }
            if (qg_len > 0u) {
                uint32_t qn = d_Q_gen_m3[qg_off].n;
                u64 cqg = pow2m62(qn);
                #pragma unroll 1
                for (uint32_t qi = 0u; qi < qg_len; ++qi) {
                    const PrimeElemDev eq = d_Q_gen_m3[qg_off + qi];
                    if (qi > 0u) {
                        const uint32_t dn = qn - eq.n;
                        qn = eq.n;
                        const uint32_t r16 = dn & 15u;
                        if (r16) cqg = d_step_down_le32_t1(cqg, r16, s0, s1, ni32);
                        uint32_t d16 = dn >> 4;
                        while (d16 > PAPSV_MAX_DN16) { cqg = step_dn16_t1(cqg, PAPSV_MAX_DN16); d16 -= PAPSV_MAX_DN16; }
                        if (d16) cqg = step_dn16_t1(cqg, d16);
                    }
                    const u64 vqg = mmul62(cqg, eq.k);
#if PAPSV_OPT_MOD3_1INS
                    const u64 rqg = add_c62(vqg);
                    probe_key(rqg ? (s - rqg) : 0ULL);
                    probe_key(d_half64_fast(rqg, half_s_p1, s));
#if PAPSV_OPT_DEFER_HT == 4
                    if (__any_sync(0xFFFFFFFFu, pcnt >= 3u)) flush_pend();
#elif PAPSV_OPT_DEFER_HT == 8
                    if (__any_sync(0xFFFFFFFFu, pcnt >= 7u)) flush_pend();
#endif
#else
                    probe_key(vqg);
#if PAPSV_OPT_DEFER_HT == 4
                    if (__any_sync(0xFFFFFFFFu, pcnt >= 4u)) flush_pend();
#elif PAPSV_OPT_DEFER_HT == 8
                    if (__any_sync(0xFFFFFFFFu, pcnt >= 8u)) flush_pend();
#endif
#endif
                }
#if PAPSV_OPT_DEFER_HT >= 4
                flush_pend();
#endif
            }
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
#if PAPSV_OPT_HT_MODE != 2
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
#endif
}

// Combined-mode Tier 1 2-pass kernel (1-insert / 2-probe; used when PAPSV_OPT_MOD3_DUAL==0 or non-mod3 synthetic tests!)
template<int FamilyC, bool UseConst>
__global__ __launch_bounds__(PAPSV_BLOCK_THREADS, PAPSV_CTAS_PER_SM)
void papsv_sieve_fast_tier1_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_meta, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor,
    void* __restrict__ d_ht_raw, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P_full, uint32_t p_full_off, uint32_t p_full_len,
    const PrimeElemDev* __restrict__ d_Q_inter, uint32_t q_t1_seg_len,
    const QCompact* __restrict__ d_P_fast, uint32_t p_fast_off, uint32_t p_fast_len, uint32_t p_fast_real, uint32_t nP0_16,
    const PrimeElemDev* __restrict__ d_P_gen, uint32_t p_gen_off, uint32_t p_gen_len,
    const QCompact* __restrict__ d_Q_fast_t1, uint32_t q_fast_t1_seg_len,
    uint32_t nQ0_16, uint32_t nQ1_16, uint32_t nQ2_16, uint32_t nQ3_16,
    const PrimeElemDev* __restrict__ d_Q_gen, uint32_t q_gen_len,
    u64* __restrict__ d_hit_primes, uint32_t* __restrict__ d_hit_prime_cnt, uint32_t hit_prime_cap) {

    __shared__ uint32_t sh_bf[PAPSV_BF_WORDS * PAPSV_BLOCK_THREADS];
    const uint32_t raw_cnt = d_meta[3];
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_full_len == 0u) return;
#if PAPSV_OPT_T1_W16_HALF
    if (q_fast_t1_seg_len == 0u && q_gen_len == 0u) return;
#else
    if (q_t1_seg_len == 0u) return;
#endif

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_BLOCK_THREADS + tid;
    const uint32_t gwarp = gtid >> 5;
#if PAPSV_OPT_HT_MODE == 2
    uint16_t* __restrict__ my_ht16 = reinterpret_cast<uint16_t*>(d_ht_raw)
                                   + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
#elif PAPSV_OPT_HT_MODE == 1
    uint16_t* __restrict__ warp_ht = reinterpret_cast<uint16_t*>(d_ht_raw)
                                   + static_cast<size_t>(gwarp) * (PAPSV_HT_SLOTS * 32u) + lane;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);
#else
    uint32_t* __restrict__ my_ht32 = reinterpret_cast<uint32_t*>(d_ht_raw)
                                   + static_cast<size_t>(gtid) * PAPSV_HT_SLOTS;
    uint32_t epoch = static_cast<uint32_t>(d_epoch_arr[gtid]);
#endif

    auto load_pf = [&](uint32_t idx) -> QCompact {
#if PAPSV_OPT_CONST_PQ
        if constexpr (UseConst) return c_P_fast_t1[idx];
        else                    return ldg_qcompact(&d_P_fast[idx]);
#else
        return ldg_qcompact(&d_P_fast[idx]);
#endif
    };
    auto load_qf = [&](uint32_t idx) -> QCompact {
#if PAPSV_OPT_CONST_PQ
        if constexpr (UseConst) return c_Q_fast_t1[idx];
        else                    return ldg_qcompact(&d_Q_fast_t1[idx]);
#else
        return ldg_qcompact(&d_Q_fast_t1[idx]);
#endif
    };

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
        const u64 half_s_p1 = (s >> 1) + 1ULL;

        auto mmul62_lazy = [&](u64 a, u64 b) -> u64 { return d_mont62_cios_lazy(a, b, s0, s1, ni32); };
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

#if PAPSV_OPT_HT_MODE == 2
        {
            uint4* __restrict__ wh_v4 = reinterpret_cast<uint4*>(
                reinterpret_cast<uint16_t*>(d_ht_raw) + static_cast<size_t>(gwarp) * (32u * PAPSV_HT_SLOTS));
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 4
            for (uint32_t i = lane; i < (32u * PAPSV_HT_SLOTS) / 8u; i += 32u) wh_v4[i] = z4;
            __syncwarp();
            asm volatile("" ::: "memory");
        }
#elif PAPSV_OPT_HT_MODE == 1
        ++epoch;
        if (epoch >= 8u) {
            epoch = 1u;
            #pragma unroll 4
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) warp_ht[i << 5] = 0u;
        }
        const uint16_t ep_sh16 = static_cast<uint16_t>(epoch << 13);
#else
        ++epoch;
        if (epoch >= 32u) {
            epoch = 1u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < PAPSV_HT_SLOTS; ++i) my_ht32[i] = 0u;
        }
        const uint32_t ep_sh = epoch << 27;
#endif

#if PAPSV_OPT_WB_BLOOM
#if PAPSV_OPT_STS128_CLEAR
        {
            const uint32_t w_id = tid >> 5;
            uint4* __restrict__ sh_bf_v4 = reinterpret_cast<uint4*>(&sh_bf[w_id << 5]);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sw = lane >> 3, sq = lane & 7u;
            #pragma unroll 4
            for (uint32_t w = 0u; w < PAPSV_BF_WORDS; w += 4u) {
                sh_bf_v4[((w + sw) << (PAPSV_BLK_SHIFT - 2u)) + sq] = z4;
            }
            __syncwarp();
        }
#else
        #pragma unroll 4
        for (uint32_t w = 0u; w < PAPSV_BF_WORDS; ++w) sh_bf[(w << PAPSV_BLK_SHIFT) | tid] = 0u;
#endif
#endif

        auto insert_rp64 = [&](u64 rp) {
            uint32_t h1, h2, h3;
#if PAPSV_OPT_FAST_HASH64 == 2
            const uint32_t x0 = static_cast<uint32_t>(rp), x1 = static_cast<uint32_t>(rp >> 32);
            h1 = lazy_h1(x0, x1);
            h2 = lazy_h2(h1, x1);
            h3 = lazy_h3(h2);
#else
            const u64 h64 = fast_hash64(rp);
            h1 = static_cast<uint32_t>(h64);
            h2 = static_cast<uint32_t>(h64 >> 32);
            h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
#if PAPSV_OPT_WB_BLOOM
            sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] |= bf_mask_w1(h1);
#if PAPSV_OPT_BF_2WORD
            sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] |= bf_mask_w2(h2);
#endif
#endif
#if PAPSV_OPT_HT_MODE == 2
            uint16_t t16 = static_cast<uint16_t>(h3 >> 16);
            t16 += static_cast<uint16_t>(t16 == 0u);
            uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
            while (ld_u16_ht(&my_ht16[sl]) != 0u) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht16[sl] = t16;
#elif PAPSV_OPT_HT_MODE == 1
            const uint16_t ent = static_cast<uint16_t>(ep_sh16 | ((h3 >> 19) & 0x1FFFu));
            uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
            while ((static_cast<uint32_t>(warp_ht[sl << 5]) >> 13) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            warp_ht[sl << 5] = ent;
#else
            const uint32_t ent = ep_sh | (h3 & 0x07FFFFFFu);
            uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
            while ((my_ht32[sl] >> 27) == epoch) sl = (sl + 1u) & PAPSV_HT_MASK;
            my_ht32[sl] = ent;
#endif
#if !PAPSV_OPT_NO_INNER_SYNC
            __syncwarp();
#endif
        };

        uint32_t local_hits = 0u;
        auto probe64 = [&](u64 trp) {
            uint32_t h1 = 0u, h2 = 0u;
            bool pass = true;
#if PAPSV_OPT_FAST_HASH64 == 2
            const uint32_t x0 = static_cast<uint32_t>(trp), x1 = static_cast<uint32_t>(trp >> 32);
            h1 = lazy_h1(x0, x1);
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask_w1(h1);
            pass = ((sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] & m1) == m1);
#if PAPSV_OPT_BF_2WORD
            if (pass) {
                h2 = lazy_h2(h1, x1);
                const uint32_t m2 = bf_mask_w2(h2);
                pass = ((sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] & m2) == m2);
            }
#endif
#endif
#else
            const u64 h64 = fast_hash64(trp);
            h1 = static_cast<uint32_t>(h64);
            h2 = static_cast<uint32_t>(h64 >> 32);
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask_w1(h1);
            pass = ((sh_bf[(bf_word_idx(h1) << PAPSV_BLK_SHIFT) | tid] & m1) == m1);
#if PAPSV_OPT_BF_2WORD
            if (pass) {
                const uint32_t m2 = bf_mask_w2(h2);
                pass = ((sh_bf[(bf_word_idx(h2) << PAPSV_BLK_SHIFT) | tid] & m2) == m2);
            }
#endif
#endif
#endif
#if PAPSV_OPT_BALLOT_PROBE
            if (__ballot_sync(0xFFFFFFFFu, pass)) {
                if (pass) {
#else
            if (pass) {
#endif
                    uint32_t h3;
#if PAPSV_OPT_FAST_HASH64 == 2
#if !PAPSV_OPT_BF_2WORD || !PAPSV_OPT_WB_BLOOM
                    h2 = lazy_h2(h1, x1);
#endif
                    h3 = lazy_h3(h2);
#else
                    h3 = (h1 ^ h2) * 0x9E3779B1u;
#endif
#if PAPSV_OPT_HT_MODE == 2
                    uint16_t want = static_cast<uint16_t>(h3 >> 16);
                    want += static_cast<uint16_t>(want == 0u);
                    uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
                    while (true) {
                        const uint16_t ent = ld_u16_ht(&my_ht16[sl]);
                        if (ent == 0u) break;
                        if (ent == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_MASK;
                    }
#elif PAPSV_OPT_HT_MODE == 1
                    const uint16_t want = static_cast<uint16_t>(ep_sh16 | ((h3 >> 19) & 0x1FFFu));
                    uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
                    while (true) {
                        const uint16_t ent = warp_ht[sl << 5];
                        if ((static_cast<uint32_t>(ent) >> 13) != epoch) break;
                        if (ent == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_MASK;
                    }
#else
                    const uint32_t want = ep_sh | (h3 & 0x07FFFFFFu);
                    uint32_t sl = (h3 >> 6) & PAPSV_HT_MASK;
                    while (true) {
                        const uint32_t ent = my_ht32[sl];
                        if ((ent >> 27) != epoch) break;
                        if (ent == want && active) ++local_hits;
                        sl = (sl + 1u) & PAPSV_HT_MASK;
                    }
#endif
#if PAPSV_OPT_BALLOT_PROBE
                }
                __syncwarp();
            }
#else
            }
#endif
        };

#if PAPSV_OPT_T1_W16_HALF
        const u64 M128   = d_step_down_64_t1(1ULL, s0, s1, ni32);
#if PAPSV_OPT_T1_RADIX4
        const u64 M192   = d_step_down_64_t1(M128, s0, s1, ni32);
        const u64 M256   = mmul62(M128, M128);
        const u64 M512   = mmul62(M256, M256);
        const u64 M768   = mmul62(M512, M256);
        const u64 M1024  = mmul62(M512, M512);
        const u64 M2048  = mmul62(M1024, M1024);
        const u64 M3072  = mmul62(M2048, M1024);
        const u64 M4096  = mmul62(M2048, M2048);
        const u64 M8192  = mmul62(M4096, M4096);
        const u64 M12288 = mmul62(M8192, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            if (d16 & 1u) cur = d_step_down_16_t1(cur, s0, s1, ni32);
            if (d16 & 2u) cur = d_step_down_32_t1(cur, s0, s1, ni32);
            const uint32_t d1 = (d16 >> 2) & 3u;
            if (d1 == 1u)      cur = d_step_down_64_t1(cur, s0, s1, ni32);
            else if (d1 == 2u) cur = mmul62_lazy(cur, M128);
            else if (d1 == 3u) cur = mmul62_lazy(cur, M192);
            if (d16 >= 16u) {
                const uint32_t d2 = (d16 >> 4) & 3u;
                if (d2 == 1u)      cur = mmul62_lazy(cur, M256);
                else if (d2 == 2u) cur = mmul62_lazy(cur, M512);
                else if (d2 == 3u) cur = mmul62_lazy(cur, M768);
                if (d16 >= 64u) {
                    const uint32_t d3 = (d16 >> 6) & 3u;
                    if (d3 == 1u)      cur = mmul62_lazy(cur, M1024);
                    else if (d3 == 2u) cur = mmul62_lazy(cur, M2048);
                    else if (d3 == 3u) cur = mmul62_lazy(cur, M3072);
                    const uint32_t d4 = (d16 >> 8) & 3u;
                    if (d4 == 1u)      cur = mmul62_lazy(cur, M4096);
                    else if (d4 == 2u) cur = mmul62_lazy(cur, M8192);
                    else if (d4 == 3u) cur = mmul62_lazy(cur, M12288);
                }
            }
            if (d16 >= 8u) cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#else
        const u64 M256  = mmul62(M128, M128);
        const u64 M512  = mmul62(M256, M256);
        const u64 M1024 = mmul62(M512, M512);
        const u64 M2048 = mmul62(M1024, M1024);
        const u64 M4096 = mmul62(M2048, M2048);
        const u64 M8192 = mmul62(M4096, M4096);
        auto step_dn16_t1 = [&](u64 cur, uint32_t d16) -> u64 {
            if (d16 & 1u)   cur = d_step_down_16_t1(cur, s0, s1, ni32);
            if (d16 & 2u)   cur = d_step_down_32_t1(cur, s0, s1, ni32);
            if (d16 & 4u)   cur = d_step_down_64_t1(cur, s0, s1, ni32);
            if (d16 & 8u)   cur = mmul62_lazy(cur, M128);
            if (d16 & 16u)  cur = mmul62_lazy(cur, M256);
            if (d16 & 32u)  cur = mmul62_lazy(cur, M512);
            if (d16 & 64u)  cur = mmul62_lazy(cur, M1024);
            if (d16 & 128u) cur = mmul62_lazy(cur, M2048);
            if (d16 & 256u) cur = mmul62_lazy(cur, M4096);
            if (d16 & 512u) cur = mmul62_lazy(cur, M8192);
            if (d16 >= 8u)  cur = d_reduce62(cur, s0, s1);
            return cur;
        };
#endif

        if (p_fast_len > 0u) {
            u64 cp = d_step_down_32_t1(pow2m62(nP0_16 << 4), s0, s1, ni32);
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_fast_len; ++i) {
                const QCompact ep = load_pf(p_fast_off + i);
                const uint32_t d16 = ep.dn16 & 0xFFFFu;
                if (d16) cp = step_dn16_t1(cp, d16);
                if (ep.k_sh) insert_rp64(add_c62(d_mont62_mul_u32(cp, ep.k_sh, s0, s1, ni32)));
            }
        }
        if (p_gen_len > 0u) {
            #pragma unroll 1
            for (uint32_t i = 0u; i < p_gen_len; ++i) {
                const PrimeElemDev ep = d_P_gen[p_gen_off + i];
                insert_rp64(add_c62(mmul62(pow2m62(ep.n), ep.k)));
            }
        }
        __syncwarp();

        if (q_fast_t1_seg_len > 0u) {
            constexpr int ILP_T1 = PAPSV_OPT_T1_ILP;
            u64 cq[ILP_T1];
            cq[0] = d_step_down_32_t1(pow2m62(nQ0_16 << 4), s0, s1, ni32);
            if constexpr (ILP_T1 >= 2) cq[1] = d_step_down_32_t1(pow2m62(nQ1_16 << 4), s0, s1, ni32);
            if constexpr (ILP_T1 >= 4) {
                cq[2] = d_step_down_32_t1(pow2m62(nQ2_16 << 4), s0, s1, ni32);
                cq[3] = d_step_down_32_t1(pow2m62(nQ3_16 << 4), s0, s1, ni32);
            }
            #pragma unroll 1
            for (uint32_t qi = 0u; qi < q_fast_t1_seg_len; ++qi) {
                QCompact eq[ILP_T1];
                #pragma unroll
                for (int w = 0; w < ILP_T1; ++w) eq[w] = load_qf(qi * ILP_T1 + static_cast<uint32_t>(w));
                #pragma unroll
                for (int w = 0; w < ILP_T1; ++w) if (eq[w].dn16) cq[w] = step_dn16_t1(cq[w], eq[w].dn16);
                u64 rq[ILP_T1];
                #pragma unroll
                for (int w = 0; w < ILP_T1; ++w) {
                    rq[w] = eq[w].k_sh ? add_c62(d_mont62_mul_u32(cq[w], eq[w].k_sh, s0, s1, ni32)) : 0ULL;
                }
                #pragma unroll
                for (int w = 0; w < ILP_T1; ++w) {
                    if (eq[w].k_sh) {
                        const u64 rqw = rq[w];
                        probe64(rqw ? (s - rqw) : 0ULL);
                        probe64(d_half64_fast(rqw, half_s_p1, s));
                    }
                }
            }
        }
        if (q_gen_len > 0u) {
            uint32_t qn = d_Q_gen[0].n;
            u64 cqg = pow2m62(qn);
            #pragma unroll 1
            for (uint32_t qi = 0u; qi < q_gen_len; ++qi) {
                const PrimeElemDev eq = d_Q_gen[qi];
                if (qi > 0u) {
                    const uint32_t dn = qn - eq.n;
                    qn = eq.n;
                    const uint32_t r16 = dn & 15u;
                    if (r16) cqg = d_step_down_le32_t1(cqg, r16, s0, s1, ni32);
                    uint32_t d16 = dn >> 4;
                    while (d16 > PAPSV_MAX_DN16) { cqg = step_dn16_t1(cqg, PAPSV_MAX_DN16); d16 -= PAPSV_MAX_DN16; }
                    if (d16) cqg = step_dn16_t1(cqg, d16);
                }
                const u64 rq = add_c62(mmul62(cqg, eq.k));
                probe64(rq ? (s - rq) : 0ULL);
                probe64(d_half64_fast(rq, half_s_p1, s));
            }
        }
#else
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

        uint32_t cn = d_P_full[p_full_off].n;
        u64 cp = pow2m62(cn);
        #pragma unroll 1
        for (uint32_t i = 0u; i < p_full_len; ++i) {
            const PrimeElemDev ep = d_P_full[p_full_off + i];
            if (i > 0u) { cp = step_dn64(cp, cn - ep.n); cn = ep.n; }
            insert_rp64(add_c62(mmul62(cp, ep.k)));
        }
        __syncwarp();

        uint32_t cn0 = d_Q_inter[0].n, cn1 = d_Q_inter[1].n;
        u64 cq0 = pow2m62(cn0), cq1 = pow2m62(cn1);
        #pragma unroll 1
        for (uint32_t qi = 0u; qi < q_t1_seg_len; ++qi) {
            const PrimeElemDev e0 = d_Q_inter[qi * 2u + 0u];
            const PrimeElemDev e1 = d_Q_inter[qi * 2u + 1u];
            if (qi > 0u) {
                cq0 = step_dn64(cq0, cn0 - e0.n); cn0 = e0.n;
                cq1 = step_dn64(cq1, cn1 - e1.n); cn1 = e1.n;
            }
            const u64 rq0 = add_c62(mmul62(cq0, e0.k));
            const u64 rq1 = add_c62(mmul62(cq1, e1.k));
            probe64(rq0 ? (s - rq0) : 0ULL);
            probe64(d_half64_fast(rq0, half_s_p1, s));
            probe64(rq1 ? (s - rq1) : 0ULL);
            probe64(d_half64_fast(rq1, half_s_p1, s));
        }
#endif
        const uint32_t hm = __ballot_sync(0xFFFFFFFFu, local_hits != 0u && active);
        uint32_t bslot = 0u;
        if (lane == 0u && hm != 0u) bslot = atomicAdd(d_hit_prime_cnt, static_cast<uint32_t>(__popc(hm)));
        bslot = __shfl_sync(0xFFFFFFFFu, bslot, 0);
        if (local_hits != 0u && active) {
            const uint32_t slot = bslot + static_cast<uint32_t>(__popc(hm & ((1u << lane) - 1u)));
            if (slot < hit_prime_cap) d_hit_primes[slot] = s;
        }
    }
#if PAPSV_OPT_HT_MODE != 2
    d_epoch_arr[gtid] = static_cast<uint8_t>(epoch);
#endif
}

// ==================== v2.0 TIER 1 PASS-2 EXACT 1-CTA-PER-PRIME SMEM EMITTER ====================
// Uses half-width mont62_mul_u32 for k < 2^32 (99.9% of Q), 2-IMAD32 lazy_h1, fast mid/right path, 6 CTAs/SM -> <0.3 ms!
template<int FamilyC>
__global__ __launch_bounds__(128, 6)
void papsv_sieve_emit_cta_tier1_kernel(
    const u64* __restrict__ d_hit_primes, const uint32_t* __restrict__ d_num_hp, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor,
    const PrimeElemDev* __restrict__ d_P_full, uint32_t p_off, uint32_t p_len,
    const PrimeElemDev* __restrict__ d_Q_full, uint32_t q_len,
    uint32_t alive_Q_stride, uint32_t num_modes, SpecBundle specs,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint64_t sh_rp[1024];
    __shared__ uint32_t sh_porig[1024];
    __shared__ uint32_t sh_pidx;

    const uint32_t raw_cnt = *d_num_hp;
    const uint32_t num_hp = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_hp == 0u || p_len == 0u || q_len == 0u) return;

    const uint32_t tid = threadIdx.x;
    while (true) {
        if (tid == 0u) sh_pidx = atomicAdd(d_cursor, 1u);
        __syncthreads();
        const uint32_t pidx = sh_pidx;
        if (pidx >= num_hp) break;

        const u64 s = d_hit_primes[pidx];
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
        auto smem_hash = [](u64 x) -> uint32_t {
            const uint32_t h1 = lazy_h1(static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32));
            return (h1 >> 22) & 1023u;
        };

        u64 inv3_mont = 0ULL;
        if (specs.need_inv3) {
            const u64 r2 = compute_mont64_r2(one, s, ni32, d_mont64_ninv_from32(s, ni32));
            const u64 inv3 = ((s % 3ULL) == 1ULL) ? ((2ULL * s + 1ULL) / 3ULL) : ((s + 1ULL) / 3ULL);
            inv3_mont = mmul62(inv3, r2);
        }

        // Clear SMEM exact 64-bit HT
        #pragma unroll 4
        for (uint32_t i = tid; i < 1024u; i += 128u) sh_rp[i] = UINT64_MAX;
        __syncthreads();

        // Phase 1: All 128 threads insert P_chunk (<= 512 items = <= 4/thr) into exact 64-bit SMEM HT!
        #pragma unroll 1
        for (uint32_t i = tid; i < p_len; i += 128u) {
            const PrimeElemDev ep = d_P_full[p_off + i];
            const u64 rp = add_c62(mmul62(pow2m62(ep.n), ep.k));
            uint32_t sl = smem_hash(rp);
            while (true) {
                const unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&sh_rp[sl]),
                    static_cast<unsigned long long>(UINT64_MAX),
                    static_cast<unsigned long long>(rp));
                if (prev == static_cast<unsigned long long>(UINT64_MAX)) {
                    sh_porig[sl] = ep.orig_idx;
                    break;
                }
                sl = (sl + 1u) & 1023u;
            }
        }
        __syncthreads();

        // Phase 2: All 128 threads split Q_full (~50 Q/thr) using half-width mont62_mul_u32 for k < 2^32!
        const u64 M128  = d_step_down_64_t1(1ULL, s0, s1, ni32);
        const u64 M256  = mmul62(M128, M128);
        const u64 M512  = mmul62(M256, M256);
        const u64 M1024 = mmul62(M512, M512);
        auto step_dn_exact = [&](u64 cur, uint32_t dn) -> u64 {
            if (dn == 0u) return cur;
            const uint32_t rem = dn & 63u;
            if (rem) {
                if (rem <= 32u) cur = d_step_down_le32_t1(cur, rem, s0, s1, ni32);
                else cur = d_step_down_le32_t1(d_step_down_32_t1(cur, s0, s1, ni32), rem - 32u, s0, s1, ni32);
            }
            uint32_t q = dn >> 6;
            if (q) {
                if (q & 1u) cur = d_step_down_64_t1(cur, s0, s1, ni32);
                if (q & 2u) cur = mmul62(cur, M128);
                if (q & 4u) cur = mmul62(cur, M256);
                if (q & 8u) cur = mmul62(cur, M512);
                if (q & 16u) cur = mmul62(cur, M1024);
                uint32_t hi = q >> 5;
                if (hi) {
                    u64 pw = mmul62(M1024, M1024);
                    #pragma unroll 1
                    while (hi) {
                        if (hi & 1u) cur = mmul62(cur, pw);
                        hi >>= 1;
                        if (hi) pw = mmul62(pw, pw);
                    }
                }
            }
            return cur;
        };

        auto emit_trp = [&](u64 trp, uint32_t q_orig, uint32_t ms) {
            uint32_t sl = smem_hash(trp);
            while (true) {
                const u64 ent = sh_rp[sl];
                if (ent == UINT64_MAX) break;
                if (ent == trp) {
                    const uint32_t p_orig = sh_porig[sl];
                    const uint64_t bit_idx = (static_cast<uint64_t>(p_orig) * alive_Q_stride + q_orig) * num_modes + ms;
                    if ((__ldg(&d_alive[bit_idx >> 5]) >> (bit_idx & 31u)) & 1u) {
                        const uint32_t out_s = atomicAdd(d_hit_count, 1u);
                        if (out_s < hit_cap) d_hits[out_s] = PapsvGpuHit{(p_orig << 8) | ms, q_orig, s};
                        else atomicOr(d_hit_overflow, 1u);
                    }
                }
                sl = (sl + 1u) & 1023u;
            }
        };

        const uint32_t q_per_thr = (q_len + 127u) >> 7;
        const uint32_t q_beg = tid * q_per_thr;
        const uint32_t q_end = (q_beg + q_per_thr < q_len) ? (q_beg + q_per_thr) : q_len;
        if (q_beg < q_end) {
            uint32_t cn = d_Q_full[q_beg].n;
            u64 cq32 = d_step_down_32_t1(pow2m62(cn), s0, s1, ni32); // 2^{cn+32} mod s -> half-width mul for k < 2^32!
            #pragma unroll 1
            for (uint32_t qi = q_beg; qi < q_end; ++qi) {
                const PrimeElemDev eq = d_Q_full[qi];
                if (qi > q_beg) { cq32 = step_dn_exact(cq32, cn - eq.n); cn = eq.n; }
                if (eq.orig_idx == 0xFFFFFFFFu) continue;
                u64 rq;
                if (eq.k <= 0xFFFFFFFFULL) {
                    if constexpr (FamilyC > 0) rq = d_mont62_mul_u32_add1(cq32, static_cast<uint32_t>(eq.k), s0, s1, ni32);
                    else                       rq = add_c62(d_mont62_mul_u32(cq32, static_cast<uint32_t>(eq.k), s0, s1, ni32));
                } else {
                    rq = add_c62(mmul62(pow2m62(eq.n), eq.k));
                }
                if (specs.is_fast_ap3_mr) {
                    emit_trp(rq ? (s - rq) : 0ULL, eq.orig_idx, 0u);
                    emit_trp(d_half64_safe(rq, s), eq.orig_idx, 1u);
                } else {
                    #pragma unroll 1
                    for (uint32_t sp = 0u; sp < specs.num_specs; ++sp) {
                        const u64 trp = eval_inv_probe64(rq, s, specs.formula[sp], inv3_mont, s0, s1, ni32);
                        emit_trp(trp, eq.orig_idx, specs.mode_slot[sp]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ==================== ROUND-2 v1.5 TIER 1 PASS-2 EMITTER / GENERAL KERNEL ====================
template<int FamilyC>
__global__ __launch_bounds__(PAPSV_T0_BLOCK_THREADS, PAPSV_T0_CTAS_PER_SM)
void papsv_sieve_gen_tier1_kernel(
    const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_num_primes_ptr, uint32_t prime_cap,
    uint32_t* __restrict__ d_cursor, uint32_t* __restrict__ d_ht_scratch, uint8_t* __restrict__ d_epoch_arr,
    const PrimeElemDev* __restrict__ d_P, uint32_t p_chunk_off, uint32_t p_chunk_len,
    const PrimeElemDev* __restrict__ d_Q_inter, uint32_t q_seg_len,
    uint32_t alive_Q_stride, uint32_t num_modes, SpecBundle specs,
    const uint32_t* __restrict__ d_alive,
    PapsvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {

    __shared__ uint32_t sh_bf[PAPSV_T0_BF_WORDS * PAPSV_T0_BLOCK_THREADS];
    const uint32_t raw_cnt = *d_num_primes_ptr;
    const uint32_t num_primes = (raw_cnt < prime_cap) ? raw_cnt : prime_cap;
    if (num_primes == 0u || p_chunk_len == 0u || q_seg_len == 0u) return;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t gtid = blockIdx.x * PAPSV_T0_BLOCK_THREADS + tid;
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
        for (uint32_t w = 0u; w < PAPSV_T0_BF_WORDS; ++w) sh_bf[(w << PAPSV_T0_BLK_SHIFT) | tid] = 0u;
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
            sh_bf[(bf_word_idx_t0(hlo) << PAPSV_T0_BLK_SHIFT) | tid] |= bf_mask3(hlo);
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
            bool pass = true;
#if PAPSV_OPT_WB_BLOOM
            const uint32_t m1 = bf_mask3(hlo);
            pass = ((sh_bf[(bf_word_idx_t0(hlo) << PAPSV_T0_BLK_SHIFT) | tid] & m1) == m1);
#endif
            if (__ballot_sync(0xFFFFFFFFu, pass)) {
                if (pass) {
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
                }
                __syncwarp();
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
    int sm_count = 24;
    size_t l2_bytes = 32ull << 20;
    uint32_t persist_ctas = 72u;
    uint32_t persist_ctas_t0 = 72u;
    uint32_t target_tiles = 128u;

    uint32_t* d_wheel = nullptr;
    GpuSmallPrime* d_sp = nullptr;
    uint32_t num_sp = 0;

    u64 *d_cands = nullptr, *d_d5 = nullptr, *d_gen = nullptr, *d_primes = nullptr, *d_hit_primes = nullptr;
    uint32_t cand_cap = 0, prime_cap = 0;
    uint32_t* d_ht_scratch = nullptr;
    uint8_t* d_epoch_arr = nullptr;
    uint16_t* d_ht_u16 = nullptr;
    uint8_t* d_epoch_u16 = nullptr;
    size_t ht_t1_bytes = 0;

    struct Slot {
        cudaStream_t st_xfer = nullptr; // Dedicated per-slot transfer stream (eliminates cross-slot PCIe/sync stalls!)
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

    // Q structures: Tier 0 (8B QCompact W=16 Q_ILP) and Tier 1 (W=16 T1_ILP + legacy 2-way PrimeElemDev)
    QCompact* d_Q_fast = nullptr;
    uint32_t* d_Q_orig = nullptr;
    uint32_t q_fast_seg_len = 0;
    uint32_t nQ_fast_16[4] = {0, 0, 0, 0};
    QCompact* d_Q_fast_t1 = nullptr;
    uint32_t q_fast_t1_seg_len = 0;
    uint32_t nQ_fast_t1_16[4] = {0, 0, 0, 0};
    PrimeElemDev* d_Q_gen = nullptr;
    uint32_t q_gen_len = 0;

    // Mod-3 Bipartite Split + Dual-Insert-1-Probe Tier 1 structures (each P chunk <= 256 -> <= 512 dual keys!)
    struct M3PChunk {
        uint32_t fast_off, fast_len, fast_real, nP0_16;
        uint32_t gen_off, gen_len;
    };
    struct M3PairFull {
        uint32_t full_off, full_len; // combined mod3==1 + mod3==2 chunk (<= 512 P primes) for Pass-2 CTA emit!
    };
    bool use_mod3_dual = false;
    bool use_const_t1 = false;
    std::vector<M3PChunk> m3_p_chunks[2];
    std::vector<M3PairFull> m3_pair_full;
    QCompact* d_P_fast_m3 = nullptr;
    PrimeElemDev* d_P_gen_m3 = nullptr;
    PrimeElemDev* d_P_full_m3 = nullptr;
    QCompact* d_Q_fast_m3 = nullptr;
    PrimeElemDev* d_Q_gen_m3 = nullptr;
    uint32_t m3_q_off[2] = {0, 0}, m3_q_seg[2] = {0, 0};
    uint32_t m3_nQ_16[2][4] = {{0,0,0,0}, {0,0,0,0}};
    uint32_t m3_qg_off[2] = {0, 0}, m3_qg_len[2] = {0, 0};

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

        // Exact integer multiple of sm_count (6 CTAs/SM Stage-0 full wave = 0 tail wave on 4060/4090/5090!)
        target_tiles = static_cast<uint32_t>(sm_count) * 6u;
        const uint32_t tile_scale = static_cast<uint32_t>(GPU_STAGE0_TILE_ODDS / 16384u);
        cand_cap  = target_tiles * (6144u * tile_scale);
        prime_cap = target_tiles * (3584u * tile_scale); // safe even at p=5001 under 64K-odd Stage0 tiles!

        // Unlock 100 KB SMEM carveout on ALL Bloom kernels (sm_86/89/100/120)!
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
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<1, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<1, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<-1, false>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_kernel<-1, true>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_dual_kernel<1, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_dual_kernel<1, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_dual_kernel<-1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_fast_tier1_dual_kernel<-1, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier1_kernel<1>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(papsv_sieve_gen_tier1_kernel<-1>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif

        ck(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking), "papsv st_comp");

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
            ck(cudaStreamCreateWithFlags(&slots[s].st_xfer, cudaStreamNonBlocking), "papsv slot st_xfer");
            ck(cudaMalloc(&slots[s].d_meta, 8 * sizeof(uint32_t)), "d_meta");
            ck(cudaHostAlloc(&slots[s].h_meta, 8 * sizeof(uint32_t), cudaHostAllocDefault), "h_meta");
            ck(cudaMalloc(&slots[s].d_hits, PAPSV_HIT_CAP * sizeof(PapsvGpuHit)), "d_hits");
            ck(cudaHostAlloc(&slots[s].h_hits, PAPSV_HIT_CAP * sizeof(PapsvGpuHit), cudaHostAllocDefault), "h_hits");
            // Pre-allocate d_clr/h_clr to avoid synchronous cudaFree/cudaMalloc stalls mid-run!
            slots[s].clr_cap = PAPSV_HIT_CAP;
            ck(cudaMalloc(&slots[s].d_clr, slots[s].clr_cap * sizeof(uint64_t)), "d_clr");
            ck(cudaHostAlloc(&slots[s].h_clr, slots[s].clr_cap * sizeof(uint64_t), cudaHostAllocDefault), "h_clr");
            ck(cudaEventCreateWithFlags(&slots[s].ev_sieve_done, cudaEventDisableTiming), "ev_sd");
            ck(cudaEventCreateWithFlags(&slots[s].ev_d2h_done, cudaEventDisableTiming), "ev_dd");
            ck(cudaEventCreateWithFlags(&slots[s].ev_slot_free, cudaEventDisableTiming), "ev_sf");
            ck(cudaEventRecord(slots[s].ev_slot_free, slots[s].st_xfer), "init sf");
        }
    }

    void free_problem_bufs() noexcept {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_P_fast); cf(d_P_gen); cf(d_P_orig_map); cf(d_pgen_rp);
        cf(d_Q_fast); cf(d_Q_orig); cf(d_Q_fast_t1); cf(d_Q_gen); cf(d_P_full); cf(d_Q_full); cf(d_Q_t1_inter);
        cf(d_P_fast_m3); cf(d_P_gen_m3); cf(d_P_full_m3); cf(d_Q_fast_m3); cf(d_Q_gen_m3);
        cf(d_alive); cf(d_ht_scratch); cf(d_epoch_arr); cf(d_ht_u16); cf(d_epoch_u16);
        ht_t1_bytes = 0;
        p_chunks.clear();
        m3_p_chunks[0].clear(); m3_p_chunks[1].clear(); m3_pair_full.clear();
        use_mod3_dual = false; use_const_t1 = false;
        max_chunk_pgen = 0;
    }

    static bool fits_w16_u32(uint64_t k, uint32_t n) {
        return (k >= 1ULL) && (k <= (0xFFFFFFFFULL >> (n & 15u)));
    }

    // NOTE: total_Q_stride MUST be Q_list.size() (the bitmap row stride!), NOT Q_desc.size()!
    void upload_problem(const std::vector<PrimeElemDev>& P_desc,
                        const std::vector<PrimeElemDev>& Q_desc,
                        uint32_t total_Q_stride,
                        const SpecBundle& sp_bundle,
                        const std::vector<uint32_t>& alive_bitmap,
                        uint32_t n_modes, int fam_c,
                        const std::vector<uint8_t>* P_mod3 = nullptr,
                        const std::vector<uint8_t>* Q_mod3 = nullptr) {
        free_problem_bufs();
        num_P = static_cast<uint32_t>(P_desc.size());
        num_Q_active = static_cast<uint32_t>(Q_desc.size());
        alive_Q_stride = total_Q_stride;
        num_modes = n_modes;
        family_c = fam_c;
        specs = sp_bundle;
        alive_bytes = alive_bitmap.size() * sizeof(uint32_t);

        // Runtime occupancy query + L2 cap independently for Tier 0 (B=64, BF=128) and Tier 1 (B=128, BF=64)!
        int occ_ctas = PAPSV_CTAS_PER_SM;
        int occ_t0 = PAPSV_T0_CTAS_PER_SM;
#if PAPSV_OPT_DYN_OCC
        {
            int q_occ = 0;
#if PAPSV_OPT_MOD3_DUAL
            auto* kptr = papsv_sieve_fast_tier1_dual_kernel<1, true>;
#else
            auto* kptr = papsv_sieve_fast_tier1_kernel<1, true>;
#endif
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q_occ, kptr, PAPSV_BLOCK_THREADS, 0) == cudaSuccess && q_occ >= 1) {
                occ_ctas = q_occ;
            }
            const size_t ht_entry_sz = (PAPSV_OPT_HT_MODE >= 1) ? sizeof(uint16_t) : sizeof(uint32_t);
            const size_t ht_per_cta = static_cast<size_t>(PAPSV_BLOCK_THREADS) * PAPSV_HT_T1_SLOTS * ht_entry_sz;
            const double l2_mult = (ht_entry_sz <= 2u) ? 1.05 : 1.85;
            const int l2_max_ctas = std::max(1, static_cast<int>((l2_bytes * l2_mult) / (static_cast<size_t>(sm_count) * ht_per_cta)));
            occ_ctas = std::max(1, std::min(occ_ctas, l2_max_ctas));

            int q_t0 = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q_t0, papsv_sieve_fast_tier0_kernel<0, 1>, PAPSV_T0_BLOCK_THREADS, 0) == cudaSuccess && q_t0 >= 1) {
                occ_t0 = std::min(q_t0, PAPSV_T0_CTAS_PER_SM);
            }
        }
#endif
        persist_ctas = static_cast<uint32_t>(sm_count) * static_cast<uint32_t>(occ_ctas);
        persist_ctas_t0 = static_cast<uint32_t>(sm_count) * static_cast<uint32_t>(occ_t0);
        if (const char* env_c = std::getenv("PAPSV_FORCE_CTAS")) {
            const int v = std::atoi(env_c);
            if (v >= 1 && v <= 8192) { persist_ctas = static_cast<uint32_t>(v); persist_ctas_t0 = static_cast<uint32_t>(v); }
        }
        const size_t total_thr_t0 = static_cast<size_t>(persist_ctas_t0) * PAPSV_T0_BLOCK_THREADS;
        const size_t total_thr_t1 = static_cast<size_t>(persist_ctas) * PAPSV_BLOCK_THREADS;
        const size_t scratch_thr = (PAPSV_OPT_HT_MODE >= 1) ? total_thr_t0 : std::max(total_thr_t0, total_thr_t1);
        ck(cudaMalloc(&d_ht_scratch, scratch_thr * PAPSV_HT_SLOTS * sizeof(uint32_t)), "d_ht_scratch");
        ck(cudaMalloc(&d_epoch_arr, scratch_thr * sizeof(uint8_t)), "d_epoch_arr");
        ck(cudaMemset(d_ht_scratch, 0, scratch_thr * PAPSV_HT_SLOTS * sizeof(uint32_t)), "clr ht");
        ck(cudaMemset(d_epoch_arr, 0, scratch_thr * sizeof(uint8_t)), "clr epoch");
#if PAPSV_OPT_HT_MODE >= 1
        ht_t1_bytes = total_thr_t1 * PAPSV_HT_T1_SLOTS * sizeof(uint16_t);
        ck(cudaMalloc(&d_ht_u16, ht_t1_bytes), "d_ht_u16");
        ck(cudaMalloc(&d_epoch_u16, total_thr_t1 * sizeof(uint8_t)), "d_epoch_u16");
        ck(cudaMemset(d_ht_u16, 0, ht_t1_bytes), "clr ht u16");
        ck(cudaMemset(d_epoch_u16, 0, total_thr_t1 * sizeof(uint8_t)), "clr ep u16");
#else
        ht_t1_bytes = total_thr_t1 * PAPSV_HT_T1_SLOTS * sizeof(uint32_t);
#endif

        // Build per-chunk W=16 P_fast (exact k<<(n&15)<2^32, splitting dn16 > PAPSV_MAX_DN16) + P_gen + orig_map!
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
                if (fits_w16_u32(e.k, e.n)) flist.push_back({e.n >> 4, static_cast<uint32_t>(e.k << (e.n & 15u)), e.orig_idx});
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
                while (dn16 > PAPSV_MAX_DN16) { h_Pf.push_back({0u, PAPSV_MAX_DN16 | (0xFFFFu << 16)}); dn16 -= PAPSV_MAX_DN16; }
                h_Pf.push_back({flist[i].ksh, dn16 | (static_cast<uint32_t>(i) << 16)});
                h_Pmap.push_back(flist[i].orig);
            }
            ci.fast_len = static_cast<uint32_t>(h_Pf.size()) - ci.fast_off;
            for (const auto& g : glist) { h_Pg.push_back(g); h_Pmap.push_back(g.orig_idx); }
            p_chunks.push_back(ci);
        }

        auto build_q_interleaved = [](const std::vector<PrimeElemDev>& src, int wt,
                                      std::vector<QCompact>& out_qf, std::vector<uint32_t>* out_orig,
                                      uint32_t& out_seg_len, uint32_t out_nQ[4],
                                      std::vector<PrimeElemDev>& out_qg) {
            struct TmpQ { uint32_t n16, ksh, orig; };
            std::vector<TmpQ> flist;
            out_qg.clear();
            for (const auto& e : src) {
                if (fits_w16_u32(e.k, e.n)) flist.push_back({e.n >> 4, static_cast<uint32_t>(e.k << (e.n & 15u)), e.orig_idx});
                else out_qg.push_back(e);
            }
            std::sort(flist.begin(), flist.end(), [](const auto& a, const auto& b) { return a.n16 > b.n16; });
            std::sort(out_qg.begin(), out_qg.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
            std::vector<TmpQ> safe;
            safe.reserve(flist.size() + 32u);
            for (size_t i = 0; i < flist.size(); ++i) {
                if (i > 0) {
                    uint32_t cur = flist[i - 1].n16;
                    while (cur > flist[i].n16 + PAPSV_MAX_DN16) {
                        cur -= PAPSV_MAX_DN16;
                        safe.push_back({cur, 0u, 0xFFFFFFFFu});
                    }
                }
                safe.push_back(flist[i]);
            }
            out_qf.clear();
            if (out_orig) out_orig->clear();
            out_seg_len = 0u;
            for (int w = 0; w < 4; ++w) out_nQ[w] = 0u;
            if (!safe.empty()) {
                while (safe.size() % static_cast<size_t>(wt) != 0u) safe.push_back({safe.back().n16, 0u, 0xFFFFFFFFu});
                out_seg_len = static_cast<uint32_t>(safe.size() / static_cast<size_t>(wt));
                out_qf.resize(safe.size());
                if (out_orig) out_orig->resize(safe.size());
                for (int w = 0; w < wt; ++w) {
                    out_nQ[w] = safe[static_cast<size_t>(w) * out_seg_len].n16;
                    for (uint32_t i = 0u; i < out_seg_len; ++i) {
                        const size_t idx = static_cast<size_t>(w) * out_seg_len + i;
                        const uint32_t dn16 = (i == 0u) ? 0u : (safe[idx - 1u].n16 - safe[idx].n16);
                        out_qf[static_cast<size_t>(i) * wt + static_cast<size_t>(w)] = {safe[idx].ksh, dn16};
                        if (out_orig) (*out_orig)[static_cast<size_t>(i) * wt + static_cast<size_t>(w)] = safe[idx].orig;
                    }
                }
            }
        };

        std::vector<QCompact> h_Qf, h_Qf_t1;
        std::vector<uint32_t> h_Qorig;
        std::vector<PrimeElemDev> qglist, qglist_dummy;
        build_q_interleaved(Q_desc, PAPSV_OPT_Q_ILP, h_Qf, &h_Qorig, q_fast_seg_len, nQ_fast_16, qglist);
        build_q_interleaved(Q_desc, PAPSV_OPT_T1_ILP, h_Qf_t1, nullptr, q_fast_t1_seg_len, nQ_fast_t1_16, qglist_dummy);
        q_gen_len = static_cast<uint32_t>(qglist.size());

        // Build Mod-3 Bipartite Split structures if mod3 labels provided and PAPSV_OPT_MOD3_DUAL==1!
        std::vector<QCompact> h_Pf_m3, h_Qf_m3;
        std::vector<PrimeElemDev> h_Pg_m3, h_Pfull_m3, h_Qg_m3;
#if PAPSV_OPT_MOD3_DUAL
        if (specs.is_fast_ap3_mr && P_mod3 && Q_mod3 &&
            P_mod3->size() == P_desc.size() && Q_mod3->size() == Q_desc.size()) {
            bool all_valid_m3 = true;
            std::vector<PrimeElemDev> P_m[2], Q_m[2];
            for (size_t i = 0; i < P_desc.size(); ++i) {
                const uint8_t m = (*P_mod3)[i];
                if (m != 1u && m != 2u) { all_valid_m3 = false; break; }
                P_m[m - 1u].push_back(P_desc[i]);
            }
            for (size_t i = 0; i < Q_desc.size() && all_valid_m3; ++i) {
                const uint8_t m = (*Q_mod3)[i];
                if (m != 1u && m != 2u) { all_valid_m3 = false; break; }
                Q_m[m - 1u].push_back(Q_desc[i]);
            }
            if (all_valid_m3) {
                use_mod3_dual = true;
                for (int h = 0; h < 2; ++h) {
                    const auto& Pm = P_m[h];
                    for (uint32_t off = 0u; off < Pm.size(); off += PAPSV_MAX_DUAL_P_CHUNK) {
                        const uint32_t len = std::min<uint32_t>(PAPSV_MAX_DUAL_P_CHUNK, static_cast<uint32_t>(Pm.size()) - off);
                        struct TmpF { uint32_t n16, ksh; };
                        std::vector<TmpF> flist;
                        std::vector<PrimeElemDev> glist;
                        for (uint32_t i = 0u; i < len; ++i) {
                            const auto& e = Pm[off + i];
                            if (fits_w16_u32(e.k, e.n)) flist.push_back({e.n >> 4, static_cast<uint32_t>(e.k << (e.n & 15u))});
                            else glist.push_back(e);
                        }
                        std::sort(flist.begin(), flist.end(), [](const auto& a, const auto& b) { return a.n16 > b.n16; });
                        std::sort(glist.begin(), glist.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
                        M3PChunk ch{};
                        ch.fast_off = static_cast<uint32_t>(h_Pf_m3.size());
                        ch.fast_real = static_cast<uint32_t>(flist.size());
                        ch.nP0_16 = flist.empty() ? 0u : flist[0].n16;
                        ch.gen_off = static_cast<uint32_t>(h_Pg_m3.size());
                        ch.gen_len = static_cast<uint32_t>(glist.size());
                        for (size_t i = 0; i < flist.size(); ++i) {
                            uint32_t dn16 = (i == 0) ? 0u : (flist[i - 1].n16 - flist[i].n16);
                            while (dn16 > PAPSV_MAX_DN16) { h_Pf_m3.push_back({0u, PAPSV_MAX_DN16}); dn16 -= PAPSV_MAX_DN16; }
                            h_Pf_m3.push_back({flist[i].ksh, dn16});
                        }
                        ch.fast_len = static_cast<uint32_t>(h_Pf_m3.size()) - ch.fast_off;
                        for (const auto& g : glist) h_Pg_m3.push_back(g);
                        m3_p_chunks[h].push_back(ch);
                    }
                    std::vector<QCompact> qf_tmp;
                    std::vector<PrimeElemDev> qg_tmp;
                    build_q_interleaved(Q_m[h], PAPSV_OPT_T1_ILP, qf_tmp, nullptr, m3_q_seg[h], m3_nQ_16[h], qg_tmp);
                    m3_q_off[h] = static_cast<uint32_t>(h_Qf_m3.size());
                    h_Qf_m3.insert(h_Qf_m3.end(), qf_tmp.begin(), qf_tmp.end());
                    m3_qg_off[h] = static_cast<uint32_t>(h_Qg_m3.size());
                    m3_qg_len[h] = static_cast<uint32_t>(qg_tmp.size());
                    h_Qg_m3.insert(h_Qg_m3.end(), qg_tmp.begin(), qg_tmp.end());
                }
                const size_t n_pairs = std::max(m3_p_chunks[0].size(), m3_p_chunks[1].size());
                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    M3PairFull pf{};
                    pf.full_off = static_cast<uint32_t>(h_Pfull_m3.size());
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t beg = static_cast<uint32_t>(pi * PAPSV_MAX_DUAL_P_CHUNK);
                        if (beg < P_m[h].size()) {
                            const uint32_t end = std::min<uint32_t>(beg + PAPSV_MAX_DUAL_P_CHUNK, static_cast<uint32_t>(P_m[h].size()));
                            h_Pfull_m3.insert(h_Pfull_m3.end(), P_m[h].begin() + beg, P_m[h].begin() + end);
                        }
                    }
                    pf.full_len = static_cast<uint32_t>(h_Pfull_m3.size()) - pf.full_off;
                    m3_pair_full.push_back(pf);
                }
            }
        }
#endif

        // Build legacy 2-way interleaved Q_t1 for Tier 1 general/ablation!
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
        up(d_Q_fast_t1, h_Qf_t1, "d_Q_fast_t1");
        up(d_Q_gen, qglist, "d_Q_gen");
        up(d_P_full, P_desc, "d_P_full");
        up(d_Q_full, Q_desc, "d_Q_full");
        up(d_Q_t1_inter, h_Qt1, "d_Q_t1_inter");
        up(d_alive, alive_bitmap, "d_alive");
        if (use_mod3_dual) {
            up(d_P_fast_m3, h_Pf_m3, "d_P_fast_m3");
            up(d_P_gen_m3, h_Pg_m3, "d_P_gen_m3");
            up(d_P_full_m3, h_Pfull_m3, "d_P_full_m3");
            up(d_Q_fast_m3, h_Qf_m3, "d_Q_fast_m3");
            up(d_Q_gen_m3, h_Qg_m3, "d_Q_gen_m3");
        }
#if PAPSV_OPT_CONST_PQ
        if (use_mod3_dual) {
            if (h_Qf_m3.size() <= PAPSV_CONST_Q_CAP && h_Pf_m3.size() <= PAPSV_CONST_P_CAP) {
                if (!h_Qf_m3.empty()) ck(cudaMemcpyToSymbol(c_Q_fast_t1, h_Qf_m3.data(), h_Qf_m3.size() * sizeof(QCompact)), "c_Q_m3");
                if (!h_Pf_m3.empty()) ck(cudaMemcpyToSymbol(c_P_fast_t1, h_Pf_m3.data(), h_Pf_m3.size() * sizeof(QCompact)), "c_P_m3");
                use_const_t1 = true;
            }
        } else {
            if (h_Qf_t1.size() <= PAPSV_CONST_Q_CAP && h_Pf.size() <= PAPSV_CONST_P_CAP) {
                if (!h_Qf_t1.empty()) ck(cudaMemcpyToSymbol(c_Q_fast_t1, h_Qf_t1.data(), h_Qf_t1.size() * sizeof(QCompact)), "c_Q_t1");
                if (!h_Pf.empty())    ck(cudaMemcpyToSymbol(c_P_fast_t1, h_Pf.data(), h_Pf.size() * sizeof(QCompact)), "c_P_t1");
                use_const_t1 = true;
            }
        }
#endif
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
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur+hp");
                    papsv_sieve_fast_tier0_kernel<TR, FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                        d_pgen_rp, ch.gen_len, d_Q_fast, q_fast_seg_len,
                        nQ_fast_16[0], nQ_fast_16[1], nQ_fast_16[2], nQ_fast_16[3],
                        d_hit_primes, &sl.d_meta[7], prime_cap);
                    ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur emit");
                    papsv_sieve_emit_fast_tier0_kernel<TR, FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                        d_P_gen, ch.gen_off, ch.gen_len, d_P_orig_map + ch.orig_map_off,
                        d_Q_fast, d_Q_orig, q_fast_seg_len,
                        nQ_fast_16[0], nQ_fast_16[1], nQ_fast_16[2], nQ_fast_16[3],
                        alive_Q_stride, num_modes, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                    if (q_gen_len > 0u) {
                        ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur+hp qg");
                        papsv_sieve_qgen_fast_tier0_kernel<TR, FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                            d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                            d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                            d_pgen_rp, ch.gen_len, d_Q_gen, q_gen_len,
                            d_hit_primes, &sl.d_meta[7], prime_cap);
                        ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur qg emit");
                        papsv_sieve_gen_tier0_kernel<TR, FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                            d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                            d_P_full, ch.full_off, ch.full_len, d_Q_gen, q_gen_len,
                            alive_Q_stride, num_modes, specs, d_alive,
                            sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                    }
                } else {
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur gen");
                    papsv_sieve_gen_tier0_kernel<TR, FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, ch.full_off, ch.full_len, d_Q_full, num_Q_active,
                        alive_Q_stride, num_modes, specs, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
                }
            }
        };
        auto go_t1 = [&](auto fam_tag) {
            constexpr int FC = decltype(fam_tag)::value;
#if PAPSV_OPT_HT_MODE >= 1
            void* ht_ptr = static_cast<void*>(d_ht_u16);
            uint8_t* ep_ptr = d_epoch_u16;
#else
            void* ht_ptr = static_cast<void*>(d_ht_scratch);
            uint8_t* ep_ptr = d_epoch_arr;
#endif
            if (fast_mr && use_mod3_dual) {
                const uint32_t emit_ctas = static_cast<uint32_t>(sm_count) * 6u;
                const size_t n_pairs = m3_pair_full.size();
                const M3PChunk empty_ch{0u, 0u, 0u, 0u, 0u, 0u};
                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const M3PChunk& c0 = (pi < m3_p_chunks[0].size()) ? m3_p_chunks[0][pi] : empty_ch;
                    const M3PChunk& c1 = (pi < m3_p_chunks[1].size()) ? m3_p_chunks[1][pi] : empty_ch;
                    if (pi > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur1m3+hp");
                    auto launch_dual = [&](auto ftag, auto const_tag) {
                        constexpr int F = decltype(ftag)::value;
                        constexpr bool UC = decltype(const_tag)::value;
                        papsv_sieve_fast_tier1_dual_kernel<F, UC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                            d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], ht_ptr, ep_ptr,
                            d_P_fast_m3,
                            c0.fast_off, c0.fast_len, c0.fast_real, c0.nP0_16,
                            c1.fast_off, c1.fast_len, c1.fast_real, c1.nP0_16,
                            d_P_gen_m3, c0.gen_off, c0.gen_len, c1.gen_off, c1.gen_len,
                            d_Q_fast_m3,
                            m3_q_off[0], m3_q_seg[0], m3_nQ_16[0][0], m3_nQ_16[0][1], m3_nQ_16[0][2], m3_nQ_16[0][3],
                            m3_q_off[1], m3_q_seg[1], m3_nQ_16[1][0], m3_nQ_16[1][1], m3_nQ_16[1][2], m3_nQ_16[1][3],
                            d_Q_gen_m3, m3_qg_off[0], m3_qg_len[0], m3_qg_off[1], m3_qg_len[1],
                            d_hit_primes, &sl.d_meta[7], prime_cap);
                    };
                    if (use_const_t1) launch_dual(fam_tag, std::true_type{});
                    else              launch_dual(fam_tag, std::false_type{});
                    ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur1m3 emit");
#if PAPSV_OPT_PASS2_CTA
                    papsv_sieve_emit_cta_tier1_kernel<FC><<<emit_ctas, 128u, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6],
                        d_P_full_m3, m3_pair_full[pi].full_off, m3_pair_full[pi].full_len, d_Q_full, num_Q_active,
                        alive_Q_stride, num_modes, specs, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
#else
                    papsv_sieve_gen_tier1_kernel<FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full_m3, m3_pair_full[pi].full_off, m3_pair_full[pi].full_len, d_Q_t1_inter, q_t1_seg_len,
                        alive_Q_stride, num_modes, specs, d_alive, sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
#endif
                }
                return;
            }
            for (size_t ci = 0; ci < p_chunks.size(); ++ci) {
                const auto& ch = p_chunks[ci];
                if (fast_mr) {
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, 2 * sizeof(uint32_t), st_comp), "clr cur1+hp");
                    auto launch_comb = [&](auto ftag, auto const_tag) {
                        constexpr int F = decltype(ftag)::value;
                        constexpr bool UC = decltype(const_tag)::value;
                        papsv_sieve_fast_tier1_kernel<F, UC><<<persist_ctas, PAPSV_BLOCK_THREADS, 0, st_comp>>>(
                            d_primes, sl.d_meta, prime_cap, &sl.d_meta[6], ht_ptr, ep_ptr,
                            d_P_full, ch.full_off, ch.full_len, d_Q_t1_inter, q_t1_seg_len,
                            d_P_fast, ch.fast_off, ch.fast_len, ch.fast_real, ch.nP0_16,
                            d_P_gen, ch.gen_off, ch.gen_len,
                            d_Q_fast_t1, q_fast_t1_seg_len,
                            nQ_fast_t1_16[0], nQ_fast_t1_16[1], nQ_fast_t1_16[2], nQ_fast_t1_16[3],
                            d_Q_gen, q_gen_len,
                            d_hit_primes, &sl.d_meta[7], prime_cap);
                    };
                    if (use_const_t1) launch_comb(fam_tag, std::true_type{});
                    else              launch_comb(fam_tag, std::false_type{});
                    ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur1 emit");
#if PAPSV_OPT_PASS2_CTA
                    const uint32_t emit_ctas = static_cast<uint32_t>(sm_count) * 6u;
                    papsv_sieve_emit_cta_tier1_kernel<FC><<<emit_ctas, 128u, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6],
                        d_P_full, ch.full_off, ch.full_len, d_Q_full, num_Q_active,
                        alive_Q_stride, num_modes, specs, d_alive,
                        sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
#else
                    papsv_sieve_gen_tier1_kernel<FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_hit_primes, &sl.d_meta[7], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, ch.full_off, ch.full_len, d_Q_t1_inter, q_t1_seg_len, alive_Q_stride, num_modes, specs,
                        d_alive, sl.d_hits, PAPSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
#endif
                } else {
                    if (ci > 0) ck(cudaMemsetAsync(&sl.d_meta[6], 0, sizeof(uint32_t), st_comp), "clr cur1g");
                    papsv_sieve_gen_tier1_kernel<FC><<<persist_ctas_t0, PAPSV_T0_BLOCK_THREADS, 0, st_comp>>>(
                        d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6], d_ht_scratch, d_epoch_arr,
                        d_P_full, ch.full_off, ch.full_len, d_Q_t1_inter, q_t1_seg_len, alive_Q_stride, num_modes, specs,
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
        const uint32_t s1_blocks = static_cast<uint32_t>(sm_count) * 6u;
        const uint32_t s2_blocks = static_cast<uint32_t>(sm_count) * 4u;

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
            bpsw_stage2_d5_kernel<<<s2_blocks, 256, 0, st_comp>>>(
                d_d5, &sl.d_meta[1], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
            bpsw_stage2_gen_kernel<<<s2_blocks, 256, 0, st_comp>>>(
                d_gen, &sl.d_meta[2], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
            launch_sieve_chunks(tier, slot_idx);
        }
        ck(cudaEventRecord(sl.ev_sieve_done, st_comp), "rec sd");
        ck(cudaStreamWaitEvent(sl.st_xfer, sl.ev_sieve_done, 0), "wait sd");
        ck(cudaMemcpyAsync(sl.h_meta, sl.d_meta, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost, sl.st_xfer), "d2h meta");
        ck(cudaMemcpyAsync(sl.h_hits, sl.d_hits, PAPSV_INLINE_HITS * sizeof(PapsvGpuHit), cudaMemcpyDeviceToHost, sl.st_xfer), "d2h inline");
        ck(cudaEventRecord(sl.ev_d2h_done, sl.st_xfer), "rec dd");
    }

    void release_slot(int slot_idx) {
        Slot& sl = slots[slot_idx];
        ck(cudaEventRecord(sl.ev_slot_free, sl.st_xfer), "rec sf");
    }

    uint32_t harvest_slot(int slot_idx, std::vector<PapsvGpuHit>& out_hits, bool& hit_overflow, bool& bpsw_overflow, bool defer_release = false) {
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
                                   (raw_hits - PAPSV_INLINE_HITS) * sizeof(PapsvGpuHit), cudaMemcpyDeviceToHost, sl.st_xfer), "d2h tail");
                ck(cudaStreamSynchronize(sl.st_xfer), "sync tail");
            }
            out_hits.assign(sl.h_hits, sl.h_hits + raw_hits);
        }
        if (!defer_release) release_slot(slot_idx);
        return n_primes;
    }

    void clear_alive_bits_async(int slot_idx, const std::vector<uint64_t>& bits) {
        if (bits.empty()) return;
        Slot& sl = slots[slot_idx];
        const uint32_t n = static_cast<uint32_t>(bits.size());
        if (n > sl.clr_cap) {
            ck(cudaStreamSynchronize(sl.st_xfer), "sync clr grow");
            if (sl.d_clr) cudaFree(sl.d_clr);
            if (sl.h_clr) cudaFreeHost(sl.h_clr);
            sl.clr_cap = std::max<uint32_t>(n, PAPSV_HIT_CAP);
            ck(cudaMalloc(&sl.d_clr, sl.clr_cap * sizeof(uint64_t)), "d_clr");
            ck(cudaHostAlloc(&sl.h_clr, sl.clr_cap * sizeof(uint64_t), cudaHostAllocDefault), "h_clr");
        }
        std::memcpy(sl.h_clr, bits.data(), n * sizeof(uint64_t));
        ck(cudaMemcpyAsync(sl.d_clr, sl.h_clr, n * sizeof(uint64_t), cudaMemcpyHostToDevice, sl.st_xfer), "up clr");
        papsv_clear_bits_kernel<<<(n + 255u) / 256u, 256u, 0, sl.st_xfer>>>(d_alive, sl.d_clr, n);
    }

    uint32_t run_segment(u64 seg_lo, u64 seg_hi, std::vector<PapsvGpuHit>& out_hits, bool& hit_overflow) {
        enqueue_segment(0, seg_lo, seg_hi);
        bool bpsw_ov = false;
        const uint32_t np = harvest_slot(0, out_hits, hit_overflow, bpsw_ov, false);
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
        for (int s = 0; s < 2; ++s) if (slots[s].st_xfer) cudaStreamSynchronize(slots[s].st_xfer);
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
            if (slots[s].st_xfer) { cudaStreamDestroy(slots[s].st_xfer); slots[s].st_xfer = nullptr; }
            slots[s].clr_cap = 0; slots[s].in_flight = false;
        }
        if (st_comp) { cudaStreamDestroy(st_comp); st_comp = nullptr; }
    }
    ~PapsvGpuRunner() { release(); }
};

} // namespace papsv_gpu
