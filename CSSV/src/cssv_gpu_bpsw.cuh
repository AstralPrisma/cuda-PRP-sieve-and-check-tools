// SPDX-License-Identifier: GPL-2.0-or-later
// On-GPU 3-Stage Deterministic 64-bit BPSW Prime Generator Kernels for CSSV 2.0
// Exact for ALL odd primes 13 <= p < 2^62 (p in {2,3,5,7,11} handled explicitly before GPU BPSW).
#pragma once
#include "gfp_bpsw_gpu.cuh"
#include "cssv_common.hpp"

namespace cssv {
namespace gpu_bpsw {

using gfp_gpu::GpuSmallPrime;
using gfp_gpu::GPU_WHEEL_PERIOD;
using gfp_gpu::GPU_STAGE0_TILE_ODDS;
using gfp_gpu::GPU_STAGE0_SMALL_LIMIT;

// Highest odd integer n <= limit guaranteed prime solely by Stage 0 trial division (q <= SMALL_LIMIT):
// For SMALL_LIMIT=8191: next prime is 8209, 8209^2 - 1 = 67,387,680.
// For SMALL_LIMIT=32767: next prime is 32771, 32771^2 - 1 = 1,073,938,440.
#if GFP_OPT_STAGE0_32K
static constexpr u64 GPU_STAGE0_EXACT_PRIME_LIMIT = 1073938440ULL;
#else
static constexpr u64 GPU_STAGE0_EXACT_PRIME_LIMIT = 67387680ULL;
#endif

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
            const uint32_t rem = gfp_gpu::d_mod64_u32_fast(tile_lo, q, sp.m32, sp.r2_32);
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
    const uint32_t limit = (in_count + 31u) & ~31u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < limit; i += stride) {
        const bool valid = (i < in_count);
        const u64 p = valid ? in_cands[i] : 0ULL;
        const bool pass = valid && gfp_gpu::d_base2_sprp_62(p);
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
        const bool ok = valid && gfp_gpu::d_strong_lucas_d5_ladder(p);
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
        const bool ok = valid && gfp_gpu::d_strong_lucas_gen_62(p);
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

} // namespace gpu_bpsw
} // namespace cssv
