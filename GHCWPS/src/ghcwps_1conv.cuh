// SPDX-License-Identifier: GPL-2.0-or-later
// GHCWPS 1.0-Conv Multi-Limb D = n^b * b^r Balanced-Signed Montgomery-Fold Engine (v2.0)
// Algorithmically reduces sparse b << n GHCW candidates from 2.5-Conv (5 NTTs/bit) to 1.0-Conv (2 NTTs/bit),
// with b = 2^e power-of-2 shift normalization, isolated "GHCW1C01" checkpoints, and PRIMESEEKER_LAYOUT_CACHE.
#pragma once
#include "fast_montgomery_core.cuh"
#include "sha256.hpp"
#include "ghcw_model.hpp"
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ghcwps1c {
using boost::multiprecision::cpp_int;
using namespace fast_redc::fast_detail;

static constexpr int kMaxMultiW = 128;
static constexpr const char* kCheckpointMagic1C = "GHCW1C01";
inline std::atomic<bool> stop_requested{false};

struct FastDiv32 {
    uint32_t rad, v32, recip32;
    int s;
    uint64_t recip64;
};

inline FastDiv32 make_fast_div32(uint32_t rad) {
    int s = 0;
    uint32_t t = rad;
    while ((t & 0x80000000u) == 0u) { t <<= 1; ++s; }
    const uint32_t dn = rad << s;
    const uint32_t v32 = static_cast<uint32_t>((UINT64_MAX / dn) - (1ull << 32));
    const uint64_t recip64 = UINT64_MAX / static_cast<uint64_t>(rad);
    const uint32_t recip32 = static_cast<uint32_t>(recip64 >> 32);
    return FastDiv32{rad, v32, recip32, s, recip64};
}

__device__ __forceinline__ uint64_t divmod_u64_barrett_fast(
    uint64_t v, uint32_t rad32, uint64_t recip, uint32_t& rem) {
    uint64_t q = __umul64hi(v, recip);
    uint32_t r = static_cast<uint32_t>(v) - static_cast<uint32_t>(q) * rad32;
    if (r >= rad32) { r -= rad32; ++q; }
    rem = r;
    return q;
}
__device__ __forceinline__ int64_t divmod_i64_barrett_fast(
    int64_t v, uint32_t rad32, uint64_t recip, uint32_t& rem) {
    const bool neg = (v < 0);
    const uint64_t mag = neg ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    uint32_t rm = 0u;
    const uint64_t q = divmod_u64_barrett_fast(mag, rad32, recip, rm);
    const bool fix = neg && (rm != 0u);
    rem = fix ? (rad32 - rm) : rm;
    return (neg ? -static_cast<int64_t>(q) : static_cast<int64_t>(q)) - static_cast<int64_t>(fix);
}
__device__ __forceinline__ uint32_t divmod_u64_u32_gm(
    uint64_t x, const FastDiv32& fd, uint32_t& rem) {
    const uint64_t xs = x << fd.s;
    const uint32_t u1 = static_cast<uint32_t>(xs >> 32);
    const uint64_t t = static_cast<uint64_t>(u1) * static_cast<uint64_t>(fd.v32) + xs;
    uint32_t q = static_cast<uint32_t>(t >> 32);
    uint32_t r = static_cast<uint32_t>(x) - q * fd.rad;
    if (r >= fd.rad) { r -= fd.rad; ++q; }
    if (r >= fd.rad) { r -= fd.rad; ++q; }
    rem = r;
    return q;
}
__device__ __forceinline__ int64_t divmod_i64_u32_gm(
    int64_t v, const FastDiv32& fd, uint32_t& rem) {
    const bool neg = (v < 0);
    const uint64_t mag = neg ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    uint32_t rm = 0u;
    const uint32_t q = divmod_u64_u32_gm(mag, fd, rm);
    const bool fix = neg && (rm != 0u);
    rem = fix ? (fd.rad - rm) : rm;
    return (neg ? -static_cast<int64_t>(q) : static_cast<int64_t>(q)) - static_cast<int64_t>(fix);
}

// 1-pass 32-lane CLA warp-ballot carry propagator (c1_in in {0,1}, cin_chunk in {0,1,2})
__device__ __forceinline__ int32_t warp_ballot_add_exact(
    int lane, uint32_t d_in, int32_t c1_in, int32_t cin_chunk, int active_len, uint32_t rad32, uint32_t& d_out) {
    const bool act = (lane < active_len);
    const uint32_t d = act ? d_in : 0u;
    const int32_t cp_l = (act && c1_in != 0) ? 1 : 0;
    const int L = active_len - 1;
    const int32_t cp_prev = __shfl_up_sync(0xFFFFFFFFu, cp_l, 1);
    const uint32_t inc = (lane == 0) ? static_cast<uint32_t>(cin_chunk) : static_cast<uint32_t>(cp_prev);
    uint32_t v1 = d + inc;
    const bool gen_p = (v1 >= rad32);
    if (gen_p) v1 -= rad32;
    const uint32_t gp = __ballot_sync(0xFFFFFFFFu, gen_p);
    const uint32_t pmax = __ballot_sync(0xFFFFFFFFu, v1 == rad32 - 1u);
    const uint64_t sp = static_cast<uint64_t>(gp << 1) + static_cast<uint64_t>(pmax);
    const uint32_t cm_p = static_cast<uint32_t>(sp) ^ pmax;
    const int32_t cp_L = __shfl_sync(0xFFFFFFFFu, cp_l, L);
    const int32_t cout_p = (active_len == 32)
        ? (cp_L + static_cast<int32_t>((gp >> 31) & 1u) + static_cast<int32_t>((sp >> 32) & 1ull))
        : (cp_L + static_cast<int32_t>((cm_p >> (L + 1)) & 1u));
    uint32_t d2 = v1 + ((cm_p >> lane) & 1u);
    if (d2 >= rad32) d2 -= rad32;
    d_out = act ? d2 : 0u;
    return cout_p;
}

// 1-pass 32-lane CLA warp-ballot borrow propagator (b1_in in {0,1} = borrow -1, bin_pos in {0,1,2} = borrow -bin_pos)
__device__ __forceinline__ int32_t warp_ballot_sub_exact(
    int lane, uint32_t d_in, int32_t b1_in, int32_t bin_pos, int active_len, uint32_t rad32, uint32_t& d_out) {
    const bool act = (lane < active_len);
    const uint32_t d = act ? d_in : 0u;
    const int32_t bn_l = (act && b1_in != 0) ? 1 : 0;
    const int L = active_len - 1;
    const int32_t bn_prev = __shfl_up_sync(0xFFFFFFFFu, bn_l, 1);
    const int32_t dec = (lane == 0) ? bin_pos : bn_prev;
    int32_t v3 = static_cast<int32_t>(d) - dec;
    const bool gen_n = (v3 < 0);
    if (gen_n) v3 += static_cast<int32_t>(rad32);
    const uint32_t gn = __ballot_sync(0xFFFFFFFFu, gen_n);
    const uint32_t pmin = __ballot_sync(0xFFFFFFFFu, v3 == 0);
    const uint64_t sn = static_cast<uint64_t>(gn << 1) + static_cast<uint64_t>(pmin);
    const uint32_t cm_n = static_cast<uint32_t>(sn) ^ pmin;
    const int32_t bn_L = __shfl_sync(0xFFFFFFFFu, bn_l, L);
    const int32_t bout = (active_len == 32)
        ? (bn_L + static_cast<int32_t>((gn >> 31) & 1u) + static_cast<int32_t>((sn >> 32) & 1ull))
        : (bn_L + static_cast<int32_t>((cm_n >> (L + 1)) & 1u));
    int32_t d4 = v3 - static_cast<int32_t>((cm_n >> lane) & 1u);
    if (d4 < 0) d4 += static_cast<int32_t>(rad32);
    d_out = act ? static_cast<uint32_t>(d4) : 0u;
    return bout;
}

// Signed 2-pass 32-lane CLA warp-ballot propagator (only for signed carry/borrow sites!)
__device__ __forceinline__ int32_t warp_ballot_chunk_exact(
    int lane, uint32_t d_in, int32_t c1_in, int32_t cin_chunk, int active_len, uint32_t rad32, uint32_t& d_out) {
    uint32_t d2 = 0u;
    const int32_t cout_p = warp_ballot_add_exact(lane, d_in, (c1_in == 1) ? 1 : 0, (cin_chunk > 0) ? cin_chunk : 0, active_len, rad32, d2);
    const int32_t cout_n = warp_ballot_sub_exact(lane, d2, (c1_in == -1) ? 1 : 0, (cin_chunk < 0) ? -cin_chunk : 0, active_len, rad32, d_out);
    return cout_p - cout_n;
}
__device__ __forceinline__ uint32_t divmod_u32_barrett(
    uint32_t v, uint32_t rad32, uint32_t recip32, uint32_t& rem) {
    uint32_t q = __umulhi(v, recip32);
    uint32_t r = v - q * rad32;
    if (r >= rad32) { r -= rad32; ++q; }
    rem = r;
    return q;
}

__device__ __forceinline__ uint64_t crt2_shoup_1c(uint32_t a, uint32_t b) {
#if KBN_OPT_IMNMX
    a = min(a, a - kP0);
    b = min(b, b - kP1);
    uint32_t diff = b - a;
    diff = min(diff, diff + kP1);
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

__device__ __forceinline__ uint64_t crt2_biased_1c(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int idx, int coeff_count, uint64_t bias_u64, uint64_t neg_shift_u64) {
    if (idx < 0 || idx >= coeff_count) return bias_u64;
    const uint64_t u = crt2_shoup_1c(r0[idx], r1[idx]);
    return u + ((u > kHalfP0P1) ? neg_shift_u64 : bias_u64);
}

struct FastCarryMap { int64_t base, thresh; };

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.base + static_cast<int64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ FastCarryMap compose_fcm(const FastCarryMap& left, const FastCarryMap& right) {
    if (right.thresh <= left.base)     return FastCarryMap{right.base + 1, INT64_MAX};
    if (right.thresh >  left.base + 1) return FastCarryMap{right.base,     INT64_MAX};
    return FastCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int d) {
    return FastCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, d),
                        __shfl_up_sync(0xFFFFFFFFu, v.thresh, d)};
}
__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
}

__device__ __forceinline__ int swiz64_4(int k) { return k ^ ((k >> 4) & 3); }
__device__ __forceinline__ int swiz32_4(int k) { return k ^ ((k >> 5) & 3); }

template<int BlockLimbs>
__host__ __device__ __forceinline__ void fold_block_bounds(
    int b, int num_blocks, int low, int& b_start, int& b_end) {
    const int rem = low - (num_blocks - 1) * BlockLimbs;
    if (num_blocks >= 2 && rem < 16) {
        const int second_last = (num_blocks - 2) * BlockLimbs;
        const int mid = second_last + ((low - second_last) >> 1);
        if (b < num_blocks - 2) { b_start = b * BlockLimbs; b_end = b_start + BlockLimbs; }
        else if (b == num_blocks - 2) { b_start = second_last; b_end = mid; }
        else { b_start = mid; b_end = low; }
    } else {
        b_start = b * BlockLimbs;
        b_end = (b + 1 == num_blocks) ? low : (b_start + BlockLimbs);
    }
}

template<bool IsPow2Radix, bool ThreeDigit>
__device__ __forceinline__ void split_u64_1c(
    uint64_t u, int g, uint32_t mask, const FastDiv32& fd,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    if constexpr (IsPow2Radix) {
        a0 = static_cast<uint32_t>(u) & mask;
        a1 = static_cast<uint32_t>(u >> g) & mask;
        if constexpr (ThreeDigit) {
            a2 = static_cast<uint32_t>(u >> (g << 1));
            a3 = 0u;
        } else {
            a2 = static_cast<uint32_t>(u >> (g << 1)) & mask;
            a3 = (g < 20) ? static_cast<uint32_t>(u >> (g * 3)) : 0u;
        }
    } else {
        const uint64_t q1 = divmod_u64_barrett_fast(u, fd.rad, fd.recip64, a0);
        if constexpr (ThreeDigit) {
            a2 = divmod_u64_u32_gm(q1, fd, a1);
            a3 = 0u;
        } else {
            const uint64_t q2 = divmod_u64_barrett_fast(q1, fd.rad, fd.recip64, a1);
            a3 = divmod_u32_barrett(static_cast<uint32_t>(q2), fd.rad, fd.recip32, a2);
        }
    }
}

template<bool IsPow2Radix, bool ThreeDigit>
__device__ __forceinline__ uint32_t divmod_small_sum_1c(uint32_t s, int g, uint32_t mask, uint32_t rad32, uint32_t& rem) {
    if constexpr (IsPow2Radix) {
        rem = s & mask;
        return s >> g;
    } else {
        uint32_t q = 0u, r = s;
        if constexpr (!ThreeDigit) {
            const uint32_t two_r = rad32 << 1;
            if (r >= two_r) { r -= two_r; q += 2u; }
        }
        if (r >= rad32) { r -= rad32; q += 1u; }
        if constexpr (ThreeDigit) {
            if (r >= rad32) { r -= rad32; q += 1u; }
        }
        rem = r;
        return q;
    }
}

template<bool IsPow2Radix>
__device__ __forceinline__ void build_fcm_from_u4_1c(
    const uint32_t u[4], int64_t carry, uint32_t rad32, uint32_t mask, int g, int exact_pos, FastCarryMap& out) {
    bool high_min = (u[3] == 0u);
    bool high_max = (u[3] == mask);
    uint64_t low_val = 0, r_pow = 0;
    if constexpr (IsPow2Radix) {
        low_val = static_cast<uint64_t>(u[0]) | (static_cast<uint64_t>(u[1]) << g);
        r_pow = 1ull << (g << 1);
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(u[2]) << (g << 1)); r_pow <<= g; }
        else { high_min &= (u[2] == 0u); high_max &= (u[2] == mask); }
    } else {
        const uint64_t r64 = static_cast<uint64_t>(rad32);
        low_val = static_cast<uint64_t>(u[0]) + static_cast<uint64_t>(u[1]) * r64;
        r_pow = r64 * r64;
        if (exact_pos == 3) { low_val += static_cast<uint64_t>(u[2]) * r_pow; r_pow *= r64; }
        else { high_min &= (u[2] == 0u); high_max &= (u[2] == mask); }
    }
    if (high_min)      out = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
    else if (high_max) out = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
    else               out = FastCarryMap{carry,        INT64_MAX};
}

// Multi-limb D = sum_{j=0}^{W-1} D_limbs[j]*rad^j balanced-signed 1.0-Conv fold kernel!
// Round 2B: Zero-bank-conflict swiz32_4 sh_vlo + SMEM sh_D + 4-wide sliding window + unified Split-Direct (compact I-cache, CALL=0)!
template<bool IsPow2Radix, bool Scaled, bool ThreeDigit, int BlockLimbs>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 2 : ((BlockLimbs == 512) ? 4 : 6))
void crt_mont_fold_multiD_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ digits_i32, FastCarryMap* __restrict__ block_maps,
    int64_t* __restrict__ w_top_limbs_out,
    const uint32_t* __restrict__ D_limbs, int W, int tail_len,
    int low, int active, int coeff_count, int num_blocks,
    int g, FastDiv32 fd, int exact_pos, int c, uint32_t scale_w,
    uint64_t bias_u64, uint64_t neg_shift_u64, uint32_t Bp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    constexpr int MaxVlo = BlockLimbs + kMaxMultiW + 32;
    constexpr int Planes = ThreeDigit ? 3 : 4;
    constexpr int GenLen = IsPow2Radix ? 1 : MaxVlo;
    constexpr int P2Len  = IsPow2Radix ? MaxVlo : 1;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int32_t bpi = static_cast<int32_t>(Bp);

    __shared__ uint64_t sh_u64[P2Len];
    __shared__ uint32_t sh_a[Planes][GenLen];
    __shared__ uint8_t  sh_q[GenLen];
    __shared__ int32_t  sh_vlo[MaxVlo];
    __shared__ int32_t  sh_vhi[BlockLimbs];
    __shared__ uint32_t sh_D[kMaxMultiW];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];
    __shared__ uint32_t sh_u_tail[8];

    // Load D_limbs into SMEM ONCE (broadcast across all lanes, 0 global LDG in dot-product!)
    for (int j = tid; j < W; j += BlockThreads) sh_D[j] = __ldg(&D_limbs[j]);

    // Unified zero-bank-conflict range relaxer: computes v_signed[base_idx .. base_idx + cnt - 1] into dst_swiz[swiz32_4(0..cnt-1)]!
    // Automatically yields exact 0 for all idx < 0 (because crt2_biased_1c returns bias_u64 = Bp*rad^p).
    auto relax_range = [&](int base_idx, int cnt, int32_t* dst_swiz) {
        if constexpr (IsPow2Radix) {
            const int g2 = g << 1, g3 = g2 + g;
            const bool has_g3 = (!ThreeDigit) && (g < 20);
            const uint64_t m2 = ThreeDigit ? ~0ull : static_cast<uint64_t>(mask);
            const int need = cnt + 4;
            for (int p = tid; p < need; p += BlockThreads) {
                sh_u64[p] = crt2_biased_1c(r0, r1, base_idx - 4 + p, coeff_count, bias_u64, neg_shift_u64);
            }
            __syncthreads();
            for (int k = tid; k < cnt; k += BlockThreads) {
                const uint64_t c0 = sh_u64[k + 4], c1 = sh_u64[k + 3], c2 = sh_u64[k + 2], c3 = sh_u64[k + 1];
                const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & m2) + (has_g3 ? (c3 >> g3) : 0ull);
                const uint64_t s1 = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & m2) + (has_g3 ? (sh_u64[k] >> g3) : 0ull);
                dst_swiz[swiz32_4(k)] = static_cast<int32_t>((s0 & mask) + (s1 >> g)) - bpi;
            }
            __syncthreads();
        } else {
            const int need = cnt + 4;
            for (int p = tid; p < need; p += BlockThreads) {
                uint32_t a0, a1, a2, a3;
                split_u64_1c<false, ThreeDigit>(
                    crt2_biased_1c(r0, r1, base_idx - 4 + p, coeff_count, bias_u64, neg_shift_u64),
                    g, mask, fd, a0, a1, a2, a3);
                sh_a[0][p] = a0; sh_a[1][p] = a1; sh_a[2][p] = a2;
                if constexpr (!ThreeDigit) sh_a[3][p] = a3;
            }
            __syncthreads();
            for (int p = tid; p <= cnt; p += BlockThreads) {
                const uint32_t s0 = sh_a[0][p + 3] + sh_a[1][p + 2] + sh_a[2][p + 1]
                                  + (ThreeDigit ? 0u : sh_a[3][p]);
                uint32_t rv = 0u;
                sh_q[p] = static_cast<uint8_t>(divmod_small_sum_1c<false, ThreeDigit>(s0, g, mask, rad32, rv));
                if (p > 0) dst_swiz[swiz32_4(p - 1)] = static_cast<int32_t>(rv);
            }
            __syncthreads();
            for (int k = tid; k < cnt; k += BlockThreads) {
                dst_swiz[swiz32_4(k)] += static_cast<int32_t>(sh_q[k]) - bpi;
            }
            __syncthreads();
        }
    };

    if (blockIdx.x == 0) {
        const int w_ov = W - 1;
        const int64_t sw64 = static_cast<int64_t>(scale_w);
        const int n_chunks = (tail_len + BlockLimbs - 1) / BlockLimbs;
        // Single non-unrolled loop over pass=0 (w_ov) and pass=1..n_chunks (tail_len chunks) -> 1 copy of relax_range!
        #pragma unroll 1
        for (int pass = (w_ov > 0 ? 0 : 1); pass <= n_chunks; ++pass) {
            const bool is_ov = (pass == 0);
            const int off = is_ov ? 0 : (pass - 1) * BlockLimbs;
            const int clen = is_ov ? w_ov : min(BlockLimbs, tail_len - off);
            const int base = is_ov ? (low - w_ov) : (2 * low + off);
            relax_range(base, clen, is_ov ? sh_vlo : sh_vhi);
            if (!is_ov) {
                for (int k = tid; k < clen; k += BlockThreads) {
                    const int j = off + k;
                    const int64_t vj = static_cast<int64_t>(sh_vhi[swiz32_4(k)]);
                    int64_t pov = 0ll;
                    if (j < w_ov) {
                        for (int t = j + 1; t < W; ++t) {
                            pov += static_cast<int64_t>(sh_D[t]) * static_cast<int64_t>(sh_vlo[swiz32_4(w_ov + j - t)]);
                        }
                    }
                    const int64_t term = vj + ((c == 1) ? -pov : pov);
                    w_top_limbs_out[j] = Scaled ? (term * sw64) : term;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int b = blockIdx.x - 1;
    if (b >= num_blocks) return;
    int b_start = 0, b_end = 0;
    fold_block_bounds<BlockLimbs>(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);
    const int halo_w = W - 1;

    // Single non-unrolled 2-phase loop -> emits relax_range ONLY ONCE for v_lo (with halo!) and v_hi!
    #pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
        const int base = (phase == 0) ? (b_start - halo_w) : (low + b_start);
        const int cnt  = (phase == 0) ? (b_len + halo_w)   : b_len;
        relax_range(base, cnt, (phase == 0) ? sh_vlo : sh_vhi);
    }

    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        const int64_t sw64 = static_cast<int64_t>(scale_w);
        int64_t carry = 0ll;
        if (is_full4) {
            // 4-wide register sliding window over sh_vlo[swiz32_4(...)] + broadcast sh_D[j]:
            // 0 global LDG, 0 SMEM bank conflicts, 4x fewer LDS, 4x ILP!
            const int t0 = halo_w + t_start;
            int64_t p0 = 0ll, p1 = 0ll, p2 = 0ll, p3 = 0ll;
            int32_t v3 = sh_vlo[swiz32_4(t0 + 3)];
            int32_t v2 = sh_vlo[swiz32_4(t0 + 2)];
            int32_t v1 = sh_vlo[swiz32_4(t0 + 1)];
            #pragma unroll 4
            for (int j = 0; j < W; ++j) {
                const int32_t v0 = sh_vlo[swiz32_4(t0 - j)];
                const int64_t dj = static_cast<int64_t>(sh_D[j]);
                p0 += dj * static_cast<int64_t>(v0);
                p1 += dj * static_cast<int64_t>(v1);
                p2 += dj * static_cast<int64_t>(v2);
                p3 += dj * static_cast<int64_t>(v3);
                v3 = v2; v2 = v1; v1 = v0;
            }
            const int64_t plos[4] = {p0, p1, p2, p3};
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int32_t vh = sh_vhi[swiz32_4(t_start + m)];
                const int64_t term = static_cast<int64_t>(vh) + ((c == 1) ? -plos[m] : plos[m]);
                const int64_t vp = (Scaled ? (term * sw64) : term) + carry + static_cast<int64_t>(half_u);
                if constexpr (IsPow2Radix) { u_reg[m] = static_cast<uint32_t>(vp) & mask; carry = vp >> g; }
                else { uint32_t um = 0u; carry = divmod_i64_u32_gm(vp, fd, um); u_reg[m] = um; }
            }
            build_fcm_from_u4_1c<IsPow2Radix>(u_reg, carry, rad32, mask, g, exact_pos, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            for (int m = 0; m < seg_len; ++m) {
                int64_t plo = 0ll;
                const int base_v = halo_w + t_start + m;
                for (int j = 0; j < W; ++j) {
                    plo += static_cast<int64_t>(sh_D[j]) * static_cast<int64_t>(sh_vlo[swiz32_4(base_v - j)]);
                }
                const int64_t term = static_cast<int64_t>(sh_vhi[swiz32_4(t_start + m)]) + ((c == 1) ? -plo : plo);
                const int64_t vp = (Scaled ? (term * sw64) : term) + carry + static_cast<int64_t>(half_u);
                uint32_t um = 0u;
                if constexpr (IsPow2Radix) { um = static_cast<uint32_t>(vp) & mask; carry = vp >> g; }
                else { carry = divmod_i64_u32_gm(vp, fd, um); }
                sh_u_tail[m] = um;
                if (m < exact_pos) { low_val += static_cast<uint64_t>(um) * r_pow; r_pow *= rad32; }
                else { high_min &= (um == 0u); high_max &= (um == mask); }
            }
            if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
            else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
            else               mp = FastCarryMap{carry,        INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NumWarps > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }

    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int32_t* sh32 = sh_vhi;
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ll);
            else cin = eval_fcm(prev_in_warp, 0ll);
        }
        if (is_full4) {
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                uint32_t u = u_reg[m];
                if (cin != 0ll) {
                    const int64_t val = static_cast<int64_t>(u) + cin;
                    if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(val) & mask; cin = val >> g; }
                    else { cin = divmod_i64_barrett_fast(val, rad32, fd.recip64, u); }
                }
                sh32[swiz32_4(t_start + m)] = static_cast<int32_t>(u) - half_i;
            }
            int32_t v3 = static_cast<int32_t>(u_reg[3]) + static_cast<int32_t>(cin);
            if (v3 < 0) v3 += static_cast<int32_t>(rad32);
            else if (v3 >= static_cast<int32_t>(rad32)) v3 -= static_cast<int32_t>(rad32);
            sh32[swiz32_4(t_start + 3)] = v3 - half_i;
        } else {
            const int seg_len = t_end - t_start;
            for (int m = 0; m < seg_len; ++m) {
                uint32_t u = sh_u_tail[m];
                if (cin != 0ll) {
                    const int64_t val = static_cast<int64_t>(u) + cin;
                    if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(val) & mask; cin = val >> g; }
                    else { cin = divmod_i64_barrett_fast(val, rad32, fd.recip64, u); }
                }
                sh32[swiz32_4(t_start + m)] = static_cast<int32_t>(u) - half_i;
            }
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    for (int k = tid; k < b_len; k += BlockThreads) digits_i32[b_start + k] = sh32[swiz32_4(k)];
}

// Round 2B: Multi-Warp CTA-Parallel Barrett O(W^2) + SMEM sh_D/sh_Dh/sh_mu + 1-Pass CLA-Ballot (compact, ultra-fast for W=6..69)!
template<bool IsPow2Radix, int BlockLimbs>
__device__ __forceinline__ void multiD_finish_top_and_patch_blk0_cta(
    int tid, int warp, int lane, int32_t* __restrict__ digits_i32,
    const int64_t* __restrict__ w_top_limbs,
    const uint32_t* __restrict__ sh_D, const uint32_t* __restrict__ sh_Dh,
    const uint32_t* __restrict__ sh_mu,
    int W, int tail_len, int low, int active, int num_blocks,
    int g, const FastDiv32& fd, int c,
    int64_t c0_old, int64_t carry_end, FastCarryMap pref1_last,
    int64_t& sh_c0_new, int& sh_neg_flag,
    uint32_t* __restrict__ sh_A, uint32_t* __restrict__ sh_q,
    uint32_t* __restrict__ sh_r, uint64_t* __restrict__ sh_prod) {
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int A_len = 2 * W + 2;
    const int M_len = W + 3;
    const int R_len = W + 2;
    const int P_len = 2 * M_len;

    // 1-pass unsigned normalization (called only by warp 0 after CTA populates sh_prod[0..N-1])
    auto warp_norm_u64 = [&](int N, uint32_t* out_u, int out_start) -> uint32_t {
        for (int k = lane; k < N; k += 32) {
            const uint64_t v = sh_prod[k];
            uint32_t r0v = 0u, r1v = 0u, q1v = 0u;
            if constexpr (IsPow2Radix) {
                r0v = static_cast<uint32_t>(v) & mask;
                r1v = static_cast<uint32_t>(v >> g) & mask;
                q1v = static_cast<uint32_t>(v >> (g << 1));
            } else {
                const uint64_t q0 = divmod_u64_barrett_fast(v, rad32, fd.recip64, r0v);
                q1v = divmod_u64_u32_gm(q0, fd, r1v);
            }
            sh_prod[k] = static_cast<uint64_t>(r0v) | (static_cast<uint64_t>(r1v) << 25) | (static_cast<uint64_t>(q1v) << 50);
        }
        __syncwarp();
        int32_t cin = 0;
        for (int base = 0; base < N; base += 32) {
            const int al = min(32, N - base);
            const int k = base + lane;
            uint32_t d0 = 0u; int32_t c0 = 0;
            if (lane < al) {
                const uint32_t r0v = static_cast<uint32_t>(sh_prod[k] & 0x1FFFFFFull);
                const uint32_t r1p = (k >= 1) ? static_cast<uint32_t>((sh_prod[k - 1] >> 25) & 0x1FFFFFFull) : 0u;
                const uint32_t q1p = (k >= 2) ? static_cast<uint32_t>(sh_prod[k - 2] >> 50) : 0u;
                uint32_t s = r0v + r1p + q1p;
                if (s >= rad32) { s -= rad32; ++c0; }
                if (s >= rad32) { s -= rad32; ++c0; }
                d0 = s;
            }
            const int32_t c0_prev = __shfl_up_sync(0xFFFFFFFFu, c0, 1);
            const int32_t c0_L = __shfl_sync(0xFFFFFFFFu, c0, al - 1);
            uint32_t v = d0 + ((lane == 0) ? static_cast<uint32_t>(cin) : static_cast<uint32_t>(c0_prev));
            int32_t c1 = 0;
            if (v >= rad32) { v -= rad32; c1 = 1; }
            uint32_t d_fin = 0u;
            const int32_t cout_b = warp_ballot_add_exact(lane, v, c1, 0, al, rad32, d_fin);
            if (lane < al && k >= out_start) out_u[k - out_start] = d_fin;
            cin = c0_L + cout_b;
        }
        const uint32_t r1_last = (N >= 1) ? static_cast<uint32_t>((sh_prod[N - 1] >> 25) & 0x1FFFFFFull) : 0u;
        const uint32_t q1_last2 = (N >= 2) ? static_cast<uint32_t>(sh_prod[N - 2] >> 50) : 0u;
        return static_cast<uint32_t>(cin) + r1_last + q1_last2;
    };

    // Step 1 (CTA-parallel split for A_len, then warp-0 CLA normalize + optional 1-pass negate!)
    for (int j = tid; j < A_len; j += blockDim.x) {
        const int64_t v = (j < tail_len ? w_top_limbs[j] : 0ll)
                        + (j < W ? static_cast<int64_t>(sh_Dh[j]) : 0ll)
                        + ((j == 0) ? carry_end : 0ll);
        uint32_t r0v = 0u, r1v = 0u;
        int64_t q0 = 0ll, q1 = 0ll;
        if constexpr (IsPow2Radix) {
            r0v = static_cast<uint32_t>(v) & mask; q0 = v >> g;
            r1v = static_cast<uint32_t>(q0) & mask; q1 = q0 >> g;
        } else {
            q0 = divmod_i64_barrett_fast(v, rad32, fd.recip64, r0v);
            q1 = divmod_i64_u32_gm(q0, fd, r1v);
        }
        sh_A[j] = r0v;
        sh_prod[j] = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(q1))) << 32) | static_cast<uint64_t>(r1v);
    }
    __syncthreads();

    if (warp == 0) {
        int32_t s_cin = 0;
        for (int base = 0; base < A_len; base += 32) {
            const int al = min(32, A_len - base);
            const int j = base + lane;
            uint32_t d0 = 0u; int32_t c0 = 0;
            if (lane < al) {
                const int64_t r0v = static_cast<int64_t>(sh_A[j]);
                const int64_t r1p = (j >= 1) ? static_cast<int64_t>(sh_prod[j - 1] & 0xFFFFFFFFull) : 0ll;
                const int64_t q1p = (j >= 2) ? static_cast<int64_t>(static_cast<int32_t>(sh_prod[j - 2] >> 32)) : 0ll;
                int64_t s = r0v + r1p + q1p;
                if constexpr (IsPow2Radix) { d0 = static_cast<uint32_t>(s) & mask; c0 = static_cast<int32_t>(s >> g); }
                else { c0 = static_cast<int32_t>(divmod_i64_u32_gm(s, fd, d0)); }
            }
            const int32_t c0_prev = __shfl_up_sync(0xFFFFFFFFu, c0, 1);
            const int32_t c0_L = __shfl_sync(0xFFFFFFFFu, c0, al - 1);
            int64_t sv = static_cast<int64_t>(d0) + ((lane == 0) ? static_cast<int64_t>(s_cin) : static_cast<int64_t>(c0_prev));
            int32_t c1 = 0;
            if (sv < 0ll) { sv += static_cast<int64_t>(rad32); c1 = -1; }
            else if (sv >= static_cast<int64_t>(rad32)) { sv -= static_cast<int64_t>(rad32); c1 = 1; }
            uint32_t d_fin = 0u;
            const int32_t cout_b = warp_ballot_chunk_exact(lane, static_cast<uint32_t>(sv), c1, 0, al, rad32, d_fin);
            if (lane < al) sh_A[j] = d_fin;
            s_cin = c0_L + cout_b;
        }
        const int64_t r1_top = static_cast<int64_t>(sh_prod[A_len - 1] & 0xFFFFFFFFull);
        const int64_t q1_top2 = (A_len >= 2) ? static_cast<int64_t>(static_cast<int32_t>(sh_prod[A_len - 2] >> 32)) : 0ll;
        const bool neg = (static_cast<int64_t>(s_cin) + r1_top + q1_top2) < 0ll;
        if (lane == 0) sh_neg_flag = neg ? 1 : 0;
        if (neg) {
            int32_t b_cin = 0;
            for (int base = 0; base < A_len; base += 32) {
                const int al = min(32, A_len - base);
                const int j = base + lane;
                uint32_t d_neg = 0u; int32_t b1 = 0;
                if (lane < al) {
                    const uint32_t aj = sh_A[j];
                    d_neg = (aj == 0u) ? 0u : (rad32 - aj);
                    b1 = (aj == 0u) ? 0 : 1;
                }
                uint32_t d_fin = 0u;
                b_cin = warp_ballot_sub_exact(lane, d_neg, b1, b_cin, al, rad32, d_fin);
                if (lane < al) sh_A[j] = d_fin;
            }
        }
    }
    __syncthreads();

    // Step 2 (CTA-parallel across ALL warps!): P = A_hi * mu -> sh_prod[0..P_len-1]
    for (int k = tid; k < P_len; k += blockDim.x) {
        uint64_t s = 0ull;
        const int i0 = max(0, k - M_len + 1), i1 = min(M_len - 1, k);
        for (int i = i0; i <= i1; ++i)
            s += static_cast<uint64_t>(sh_A[(W - 1) + i]) * static_cast<uint64_t>(sh_mu[k - i]);
        sh_prod[k] = s;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t q_top_cy = warp_norm_u64(P_len, sh_q, M_len);
        if (lane == 0) sh_q[M_len] = q_top_cy;
    }
    __syncthreads();

    // Step 3 (CTA-parallel across ALL warps!): QD = q_hat * D -> sh_prod[0..R_len-1]
    for (int k = tid; k < R_len; k += blockDim.x) {
        uint64_t s = 0ull;
        const int jmax = min(W - 1, k);
        for (int j = 0; j <= jmax; ++j)
            s += static_cast<uint64_t>(sh_q[k - j]) * static_cast<uint64_t>(sh_D[j]);
        sh_prod[k] = s;
    }
    __syncthreads();

    if (warp == 0) {
        warp_norm_u64(R_len, sh_r, 0);
        __syncwarp();

        // 1-pass borrow r = A - QD
        {
            int32_t b_cin = 0;
            for (int base = 0; base < R_len; base += 32) {
                const int al = min(32, R_len - base);
                const int k = base + lane;
                uint32_t df = 0u; int32_t b1 = 0;
                if (lane < al) {
                    int32_t diff = static_cast<int32_t>(sh_A[k]) - static_cast<int32_t>(sh_r[k]);
                    if (diff < 0) { diff += static_cast<int32_t>(rad32); b1 = 1; }
                    df = static_cast<uint32_t>(diff);
                }
                uint32_t d_fin = 0u;
                b_cin = warp_ballot_sub_exact(lane, df, b1, b_cin, al, rad32, d_fin);
                if (lane < al) sh_r[k] = d_fin;
            }
            __syncwarp();
        }

        auto warp_cmp_r_ge_D = [&]() -> bool {
            for (int base = ((R_len - 1) & ~31); base >= 0; base -= 32) {
                const int k = base + lane;
                const uint32_t rk = (k < R_len) ? sh_r[k] : 0u;
                const uint32_t dk = (k < W) ? sh_D[k] : 0u;
                const uint32_t neq = __ballot_sync(0xFFFFFFFFu, rk != dk);
                if (neq != 0u) {
                    const int top_l = 31 - __clz(neq);
                    const uint32_t gt = __ballot_sync(0xFFFFFFFFu, rk > dk);
                    return ((gt >> top_l) & 1u) != 0u;
                }
            }
            return true;
        };
        auto warp_inc_q = [&]() {
            int32_t q_cin = 1;
            for (int base = 0; base <= M_len && q_cin != 0; base += 32) {
                const int al = min(32, M_len + 1 - base);
                const int k = base + lane;
                uint32_t d_fin = 0u;
                q_cin = warp_ballot_add_exact(lane, (lane < al) ? sh_q[k] : 0u, 0, q_cin, al, rad32, d_fin);
                if (lane < al) sh_q[k] = d_fin;
            }
            __syncwarp();
        };
        for (int corr = 0; corr < 2; ++corr) {
            if (!warp_cmp_r_ge_D()) break;
            int32_t b_cin = 0;
            for (int base = 0; base < R_len; base += 32) {
                const int al = min(32, R_len - base);
                const int k = base + lane;
                uint32_t df = 0u; int32_t b1 = 0;
                if (lane < al) {
                    const uint32_t dk = (k < W) ? sh_D[k] : 0u;
                    int32_t diff = static_cast<int32_t>(sh_r[k]) - static_cast<int32_t>(dk);
                    if (diff < 0) { diff += static_cast<int32_t>(rad32); b1 = 1; }
                    df = static_cast<uint32_t>(diff);
                }
                uint32_t d_fin = 0u;
                b_cin = warp_ballot_sub_exact(lane, df, b1, b_cin, al, rad32, d_fin);
                if (lane < al) sh_r[k] = d_fin;
            }
            __syncwarp();
            warp_inc_q();
        }

        const bool neg = (sh_neg_flag != 0);
        if (neg) {
            uint32_t any_nz = 0u;
            for (int k = lane; k < W; k += 32) any_nz |= sh_r[k];
            if (__any_sync(0xFFFFFFFFu, any_nz != 0u)) {
                int32_t b_cin = 0;
                for (int base = 0; base < W; base += 32) {
                    const int al = min(32, W - base);
                    const int k = base + lane;
                    uint32_t df = 0u; int32_t b1 = 0;
                    if (lane < al) {
                        int32_t diff = static_cast<int32_t>(sh_D[k]) - static_cast<int32_t>(sh_r[k]);
                        if (diff < 0) { diff += static_cast<int32_t>(rad32); b1 = 1; }
                        df = static_cast<uint32_t>(diff);
                    }
                    uint32_t d_fin = 0u;
                    b_cin = warp_ballot_sub_exact(lane, df, b1, b_cin, al, rad32, d_fin);
                    if (lane < al) sh_r[k] = d_fin;
                }
                __syncwarp();
                warp_inc_q();
            }
        }

        // Step 4: Patch Block 0 directly with multi-limb wrap_delta = -c * q_top!
        const bool wd_neg = (c == 1) ^ neg;
        int b0_start = 0, b0_end = 0;
        fold_block_bounds<BlockLimbs>(0, num_blocks, low, b0_start, b0_end);
        int32_t cin0 = 0;
        const int patch_lim = min(b0_end, M_len + 1);
        for (int base = 0; base < b0_end; base += 32) {
            if (base >= patch_lim && cin0 == 0) break;
            const int al = min(32, b0_end - base);
            const int i = base + lane;
            uint32_t d0 = 0u; int32_t c1 = 0;
            if (lane < al) {
                const int32_t u_old = digits_i32[i] + half_i;
                const int32_t qd = (i <= M_len) ? (wd_neg ? -static_cast<int32_t>(sh_q[i]) : static_cast<int32_t>(sh_q[i])) : 0;
                int32_t v = u_old + qd;
                if (v < 0) { v += static_cast<int32_t>(rad32); c1 = -1; }
                else if (v >= static_cast<int32_t>(rad32)) { v -= static_cast<int32_t>(rad32); c1 = 1; }
                d0 = static_cast<uint32_t>(v);
            }
            uint32_t d_fin = 0u;
            cin0 = warp_ballot_chunk_exact(lane, d0, c1, cin0, al, rad32, d_fin);
            if (lane < al) digits_i32[i] = static_cast<int32_t>(d_fin) - half_i;
        }
        const int64_t c0_new = c0_old + static_cast<int64_t>(cin0);
        if (lane == 0) sh_c0_new = c0_new;
        const int32_t extra_wrap = static_cast<int32_t>((num_blocks == 1) ? static_cast<int64_t>(cin0) : (eval_fcm(pref1_last, c0_new) - carry_end));

        const int top_d = active - low;
        int32_t r_cin = extra_wrap;
        for (int base = 0; base < top_d; base += 32) {
            const int al = min(32, top_d - base);
            const int j = base + lane;
            uint32_t d0 = 0u; int32_t c1 = 0;
            if (lane < al) {
                const int32_t ur = (j < W) ? static_cast<int32_t>(sh_r[j]) : 0;
                const int32_t dh = (j < W) ? static_cast<int32_t>(sh_Dh[j]) : 0;
                int32_t v = (ur - dh) + half_i;
                if (v < 0) { v += static_cast<int32_t>(rad32); c1 = -1; }
                else if (v >= static_cast<int32_t>(rad32)) { v -= static_cast<int32_t>(rad32); c1 = 1; }
                d0 = static_cast<uint32_t>(v);
            }
            uint32_t d_fin = 0u;
            r_cin = warp_ballot_chunk_exact(lane, d0, c1, r_cin, al, rad32, d_fin);
            if (lane < al) digits_i32[low + j] = static_cast<int32_t>(d_fin) - half_i;
        }
    }
}

// 1-CTA Multi-Limb D Resolve & Patch for num_blocks <= 1024 (<= 512t, __launch_bounds__(512, 2))
template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(512, 2) void resolve_and_patch_multiD_kernel(
    int32_t* __restrict__ digits_i32, const FastCarryMap* __restrict__ block_maps,
    const int64_t* __restrict__ w_top_limbs,
    const uint32_t* __restrict__ D_limbs, const uint32_t* __restrict__ D_half_limbs,
    const uint32_t* __restrict__ mu_limbs,
    int W, int tail_len, int low, int active, int num_blocks,
    int g, FastDiv32 fd, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int rem_blocks = max(0, num_blocks - 1);
    const bool two_per_t = (rem_blocks > 512);
    const int idx0 = two_per_t ? (tid << 1) : tid;
    const int active_t = two_per_t ? ((rem_blocks + 1) >> 1) : rem_blocks;
    const int num_warps = max(1, (active_t + 31) >> 5);

    __shared__ FastCarryMap warp_agg[16];
    __shared__ int64_t sh_c0_new;
    __shared__ int sh_neg_flag;
    __shared__ uint32_t sh_D[kMaxMultiW];
    __shared__ uint32_t sh_Dh[kMaxMultiW];
    __shared__ uint32_t sh_mu[kMaxMultiW + 4];
    __shared__ uint32_t sh_A[2 * kMaxMultiW + 4];
    __shared__ uint32_t sh_q[kMaxMultiW + 6];
    __shared__ uint32_t sh_r[kMaxMultiW + 4];
    __shared__ uint64_t sh_prod[2 * kMaxMultiW + 8];

    // Preload D, D_half, mu into SMEM concurrently before first __syncthreads()!
    for (int j = tid; j < W; j += blockDim.x) { sh_D[j] = __ldg(&D_limbs[j]); sh_Dh[j] = __ldg(&D_half_limbs[j]); }
    for (int j = tid; j < W + 3; j += blockDim.x) sh_mu[j] = __ldg(&mu_limbs[j]);

    FastCarryMap m0 = (idx0 < rem_blocks) ? block_maps[1 + idx0] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap v = m0;
    if (two_per_t && (idx0 + 1) < rem_blocks) v = compose_fcm(m0, block_maps[1 + idx0 + 1]);

    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = (active_t > 0) ? min(31, active_t - 1 - (warp << 5)) : 0;
    if (active_t > 0 && warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && active_t > 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && active_t > 0 && lane < num_warps) warp_agg[lane] = wa;
    __syncthreads();

    const FastCarryMap pref1_last = (active_t > 0) ? warp_agg[num_warps - 1] : FastCarryMap{0ll, INT64_MAX};
    const int64_t c0_old = eval_fcm(block_maps[0], 0ll);
    const int64_t carry_end = (num_blocks == 1) ? c0_old : eval_fcm(pref1_last, c0_old);
    multiD_finish_top_and_patch_blk0_cta<IsPow2Radix, BlockLimbs>(
        tid, warp, lane, digits_i32, w_top_limbs, sh_D, sh_Dh, sh_mu,
        W, tail_len, low, active, num_blocks, g, fd, c,
        c0_old, carry_end, pref1_last, sh_c0_new, sh_neg_flag, sh_A, sh_q, sh_r, sh_prod);
    __syncthreads();

    if (rem_blocks == 0) return;
    FastCarryMap total_incl = (warp > 0 && tid < active_t) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < active_t) {
        const int64_t c0_new = sh_c0_new;
        int64_t cin = c0_new;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, c0_new);
        auto patch_blk = [&](int blk, int64_t c_in) {
            if (c_in == 0ll) return;
            int bs = 0, be = 0;
            fold_block_bounds<BlockLimbs>(blk, num_blocks, low, bs, be);
            for (int i = bs; i < be && c_in != 0ll; ++i) {
                const int64_t vp = static_cast<int64_t>(digits_i32[i]) + c_in + static_cast<int64_t>(half_u);
                uint32_t u = 0u;
                if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(vp) & mask; c_in = vp >> g; }
                else { c_in = divmod_i64_barrett_fast(vp, rad32, fd.recip64, u); }
                digits_i32[i] = static_cast<int32_t>(u) - half_i;
            }
        };
        patch_blk(1 + idx0, cin);
        if (two_per_t && (idx0 + 1) < rem_blocks) {
            patch_blk(1 + idx0 + 1, eval_fcm(m0, cin));
        }
    }
}

// 2-Kernel Split for 1024 < num_blocks <= 4096
template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(512, 2) void resolve_multiD_cin_kernel(
    int32_t* __restrict__ digits_i32, const FastCarryMap* __restrict__ block_maps,
    int64_t* __restrict__ block_cin_out, const int64_t* __restrict__ w_top_limbs,
    const uint32_t* __restrict__ D_limbs, const uint32_t* __restrict__ D_half_limbs,
    const uint32_t* __restrict__ mu_limbs,
    int W, int tail_len, int low, int active, int num_blocks, int chunk, int active_chunks,
    int g, FastDiv32 fd, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rem_blocks = num_blocks - 1;
    const int start = tid * chunk;
    const int end = min(rem_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;

    __shared__ FastCarryMap warp_agg[16];
    __shared__ int64_t sh_c0_new;
    __shared__ int sh_neg_flag;
    __shared__ uint32_t sh_D[kMaxMultiW];
    __shared__ uint32_t sh_Dh[kMaxMultiW];
    __shared__ uint32_t sh_mu[kMaxMultiW + 4];
    __shared__ uint32_t sh_A[2 * kMaxMultiW + 4];
    __shared__ uint32_t sh_q[kMaxMultiW + 6];
    __shared__ uint32_t sh_r[kMaxMultiW + 4];
    __shared__ uint64_t sh_prod[2 * kMaxMultiW + 8];

    for (int j = tid; j < W; j += blockDim.x) { sh_D[j] = __ldg(&D_limbs[j]); sh_Dh[j] = __ldg(&D_half_limbs[j]); }
    for (int j = tid; j < W + 3; j += blockDim.x) sh_mu[j] = __ldg(&mu_limbs[j]);

    FastCarryMap v{0ll, INT64_MAX};
    if (start < end) {
        v = block_maps[1 + start];
        for (int i = start + 1; i < end; ++i) v = compose_fcm(v, block_maps[1 + i]);
    }
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_chunks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    __syncthreads();

    const FastCarryMap pref1_last = warp_agg[num_warps - 1];
    const int64_t c0_old = eval_fcm(block_maps[0], 0ll);
    const int64_t carry_end = eval_fcm(pref1_last, c0_old);
    multiD_finish_top_and_patch_blk0_cta<IsPow2Radix, BlockLimbs>(
        tid, warp, lane, digits_i32, w_top_limbs, sh_D, sh_Dh, sh_mu,
        W, tail_len, low, active, num_blocks, g, fd, c,
        c0_old, carry_end, pref1_last, sh_c0_new, sh_neg_flag, sh_A, sh_q, sh_r, sh_prod);
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (start < end) {
        const int64_t c0_new = sh_c0_new;
        int64_t cin = c0_new;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, c0_new);
        for (int i = start; i < end; ++i) {
            block_cin_out[1 + i] = cin;
            if (i + 1 < end) cin = eval_fcm(block_maps[1 + i], cin);
        }
    }
}

template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(64, 8) void patch_blocks_multiD_kernel(
    int32_t* __restrict__ digits_i32, const int64_t* __restrict__ block_cin,
    int low, int num_blocks, int g, FastDiv32 fd) {
    const int blk = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks) return;
    int64_t c_in = block_cin[blk];
    if (c_in == 0ll) return;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    int bs = 0, be = 0;
    fold_block_bounds<BlockLimbs>(blk, num_blocks, low, bs, be);
    for (int i = bs; i < be && c_in != 0ll; ++i) {
        const int64_t vp = static_cast<int64_t>(digits_i32[i]) + c_in + static_cast<int64_t>(half_u);
        uint32_t u = 0u;
        if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(vp) & mask; c_in = vp >> g; }
        else { c_in = divmod_i64_barrett_fast(vp, rad32, fd.recip64, u); }
        digits_i32[i] = static_cast<int32_t>(u) - half_i;
    }
}

__global__ void load_decode_identity_1c_kernel(
    const int32_t* __restrict__ digits_i32, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    int active, int coeff_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= coeff_count) return;
    if (i < active) {
        const int32_t dv = digits_i32[i];
        r0[i] = static_cast<uint32_t>(dv < 0 ? (dv + static_cast<int32_t>(kP0)) : dv);
        r1[i] = static_cast<uint32_t>(dv < 0 ? (dv + static_cast<int32_t>(kP1)) : dv);
    } else {
        r0[i] = 0u; r1[i] = 0u;
    }
}

// ==================== HOST PLANNING, MULTI-LIMB CANONICALIZATION & AUTOTUNER ====================
struct MultiDPlan {
    bool is_pow2_radix = false;
    bool three_digit = false;
    uint64_t b_small = 0, n_large = 0; // canonical: N = n_large^b_small * b_small^n_large + c
    uint64_t eff_b = 0, eff_n = 0;
    int g = 0, low = 0, W = 0, top_d = 0, active = 0, tail_len = 0;
    int outer_m = 1, pow2_log = 0, len = 0, exact_pos = 3;
    uint64_t radix = 0;
    uint64_t bias_u64 = 0, neg_shift_u64 = 0;
    uint32_t Bp = 0;
    cpp_int D_int = 0;
    std::vector<uint32_t> D_limbs;      // length W
    std::vector<uint32_t> D_half_limbs; // length W, floor(D/2) in base rad
    std::vector<uint32_t> mu_limbs;     // length W+3, floor(rad^(2W+2)/D)
};

inline std::vector<uint32_t> cpp_int_to_base_limbs(cpp_int x, uint64_t rad, int min_len = 0) {
    std::vector<uint32_t> out;
    while (x > 0) {
        out.push_back(static_cast<uint32_t>(x % rad));
        x /= rad;
    }
    if (out.empty()) out.push_back(0u);
    if (static_cast<int>(out.size()) < min_len) out.resize(static_cast<size_t>(min_len), 0u);
    return out;
}

inline cpp_int pow_cpp_u64(uint64_t base, uint64_t exp) {
    if (base > 0 && (base & (base - 1ull)) == 0) {
        unsigned sh = 0; uint64_t t = base; while ((t >>= 1) != 0) ++sh;
        return cpp_int(1) << (static_cast<size_t>(sh) * static_cast<size_t>(exp));
    }
    cpp_int r = 1, a = base;
    while (exp) {
        if (exp & 1ull) r = (r == 1) ? a : fast_redc::fast_mul_cpu(r, a);
        exp >>= 1;
        if (exp) a = fast_redc::fast_mul_cpu(a, a);
    }
    return r;
}

inline cpp_int base_limbs_to_cpp_int(const std::vector<uint32_t>& d, int count, uint64_t rad, bool is_pow2, int g) {
    if (is_pow2) {
        std::vector<uint32_t> sub(d.begin(), d.begin() + count);
        return fast_redc::fast_detail::limbs_to_z(sub, g);
    }
    std::vector<cpp_int> pows;
    pows.push_back(cpp_int(rad));
    auto get_pow2 = [&](int bit) -> const cpp_int& {
        while (static_cast<int>(pows.size()) <= bit)
            pows.push_back(fast_redc::fast_mul_cpu(pows.back(), pows.back()));
        return pows[static_cast<size_t>(bit)];
    };
    std::function<cpp_int(int, int)> rec = [&](int l, int r) -> cpp_int {
        const int span = r - l;
        if (span <= 16) {
            cpp_int v = 0;
            for (int i = r - 1; i >= l; --i) v = v * rad + d[i];
            return v;
        }
        int bit = 0;
        while ((1 << (bit + 1)) < span) ++bit;
        const int mid = l + (1 << bit);
        cpp_int lo = rec(l, mid), hi = rec(mid, r);
        return hi == 0 ? lo : (lo + fast_redc::fast_mul_cpu(hi, get_pow2(bit)));
    };
    return rec(0, count);
}

// Compute eligibility & optimal 1.0-Conv Multi-Limb D plan for N = b^n * n^b + c!
inline bool select_multid_plan(const ghcw_model::Expression& e, uint32_t witness, int force_g, MultiDPlan& out) {
    if (witness < 2u || witness > 255u) return false;
    uint64_t b_s = std::min(e.b, e.n), n_l = std::max(e.b, e.n);
    if (b_s < 2 || n_l < 128) return false;
    // Quick sparsity pre-filter: require K = n_l^b_s bits <= 22% of b_s^n_l bits and <= 2600 bits
    const long double bits_K = static_cast<long double>(b_s) * std::log2(static_cast<long double>(n_l));
    const long double bits_B = static_cast<long double>(n_l) * std::log2(static_cast<long double>(b_s));
    if (bits_K > 2600.0L || bits_B < 4.0L * bits_K || bits_B < 256.0L) return false;

    uint64_t eff_b = b_s, eff_n = n_l;
    bool is_p2 = false;
    if ((b_s & (b_s - 1ull)) == 0) {
        unsigned sh = 0; uint64_t t = b_s; while (t > 1) { t >>= 1; ++sh; }
        if (n_l <= UINT64_MAX / sh) { eff_b = 2; eff_n = n_l * sh; is_p2 = true; }
    }
    if (eff_b > 900000000ull) return false;

    const cpp_int K = pow_cpp_u64(n_l, b_s);
    // Reference 2.5-Conv transform length lower bound (compare L_1conv <= 2 * L_25conv)
    const uint64_t nbits_est = static_cast<uint64_t>(std::ceil(bits_B + bits_K)) + 2;
    uint64_t min_m25 = (nbits_est + 34 + 21) / 22;
    uint64_t L_25_ref = 64;
    while (L_25_ref < 2 * min_m25) L_25_ref <<= 1;

    using u128_t = boost::multiprecision::uint128_t;
    constexpr uint64_t kMaxActive = 3ull * (1ull << 19);
    int best_L = std::numeric_limits<int>::max();
    MultiDPlan best{};

    uint64_t rad = 1;
    for (int cg = 1; cg <= 32; ++cg) {
        if (rad > (1ull << 25) / eff_b) break;
        rad *= eff_b;
        if (force_g > 0 && cg != force_g) continue;
        if (force_g == 0 && rad < 16384ull && rad <= (1ull << 25) / eff_b) continue;
        if (rad >= (1ull << 25)) break;

        const uint64_t clow = eff_n / static_cast<uint64_t>(cg);
        if (clow < 16 || clow > kMaxActive) continue;
        const int crem = static_cast<int>(eff_n % static_cast<uint64_t>(cg));
        const cpp_int D_int = K * pow_cpp_u64(eff_b, static_cast<uint64_t>(crem));
        std::vector<uint32_t> D_limbs = cpp_int_to_base_limbs(D_int, rad);
        const int W = static_cast<int>(D_limbs.size());
        if (W < 1 || W > kMaxMultiW) continue;
        if (clow < static_cast<uint64_t>(std::max(16, 4 * W))) continue;

        const uint64_t half_r = rad >> 1;
        const uint64_t max_d = rad - 1ull - half_r;
        const cpp_int D_half = D_int >> 1;
        const cpp_int need_neg = D_half + 1;
        const cpp_int need_pos = ((D_int - 1) >> 1) + 1;
        int ctop = W;
        {
            cpp_int rpow_t = pow_cpp_u64(rad, static_cast<uint64_t>(ctop));
            cpp_int geom = (rpow_t - 1) / (rad - 1);
            while (cpp_int(half_r) * geom < need_neg || cpp_int(max_d) * geom < need_pos) {
                rpow_t *= rad;
                geom = (rpow_t - 1) / (rad - 1);
                ++ctop;
            }
        }
        const uint64_t cact = clow + static_cast<uint64_t>(ctop);
        if (cact > kMaxActive) continue;

        // Exact balanced 2-prime CRT bound
        const u128_t max_cj_128 = u128_t(cact) * u128_t(half_r) * u128_t(half_r);
        if (max_cj_128 > u128_t(kHalfP0P1)) continue;

        const u128_t rad_p2 = u128_t(rad) * u128_t(rad);
        const u128_t rad_p3 = rad_p2 * u128_t(rad);
        const u128_t rad_p4 = rad_p3 * u128_t(rad);
        u128_t bp128 = (max_cj_128 + rad_p2 - 1) / rad_p2;
        u128_t bias128 = 0;
        if (bp128 == 0) bp128 = 1;
        if (bp128 < u128_t(rad)) {
            bias128 = bp128 * rad_p2;
        } else {
            bp128 = (max_cj_128 + rad_p3 - 1) / rad_p3;
            if (bp128 >= u128_t(rad)) continue;
            bias128 = bp128 * rad_p3;
        }
        if (bias128 + max_cj_128 >= rad_p4 || bias128 + max_cj_128 >= (u128_t(1) << 61)) continue;
        const bool is_3d = KBN_OPT_THREE_DIGIT && (bias128 + max_cj_128 < rad_p3);
        const uint32_t Bp = static_cast<uint32_t>(bp128);
        if (Bp == 0u || Bp >= rad) continue;

        // Exact int64 & carry bounds for multi-limb D * witness
        uint64_t sum_D = 0;
        for (uint32_t dl : D_limbs) sum_D += dl;
        const int ep = (rad >= 131072ull) ? 2 : 3;
        if (ep == 3 && rad > 1600000ull) continue;
        const u128_t r_pow = (ep == 2) ? rad_p2 : rad_p3;
        const u128_t max_val = u128_t(witness) * (sum_D + 2ull) * (rad + 8ull);
        const u128_t max_carry = u128_t(witness) * (sum_D + 4ull) * 2ull + 32ull;
        if (max_val >= (u128_t(1) << 61) || max_carry >= r_pow || max_carry >= u128_t(0x7FFF0000ull)) continue;
        // Also verify Barrett sum (W+3) * rad^2 < 2^63 and w_top magnitude < rad^(2W+2)
        if (u128_t(W + 4) * rad_p2 >= (u128_t(1) << 63)) continue;
        const cpp_int rad_2w2 = pow_cpp_u64(rad, static_cast<uint64_t>(2 * W + 2));
        const cpp_int max_cout = cpp_int(witness) * (D_half + 4) * (D_half + 4) + cpp_int(witness) * (D_int + 4) + D_half + 64;
        if (max_cout >= rad_2w2) continue;

        const int ms[3] = {1, 3, 5};
        for (int mi = 0; mi < 3; ++mi) {
            int om = ms[mi];
            int s = (2 * cact >= 512) ? 9 : 7;
            while (static_cast<uint64_t>(om) * (1ull << s) < 2 * cact) ++s;
            if (s > 21 || (om == 3 && s > 20) || (om == 5 && s > 19)) continue;
            const int L = om * (1 << s);
            if (force_g == 0 && static_cast<uint64_t>(L) > 2 * L_25_ref) continue;
            if (L < best_L || (L == best_L && om < best.outer_m) ||
                (L == best_L && om == best.outer_m && cg > best.g)) {
                best_L = L;
                best.is_pow2_radix = is_p2; best.three_digit = is_3d;
                best.b_small = b_s; best.n_large = n_l; best.eff_b = eff_b; best.eff_n = eff_n;
                best.g = cg; best.low = static_cast<int>(clow); best.W = W;
                best.top_d = ctop; best.active = static_cast<int>(cact);
                best.tail_len = std::max(2 * ctop + 3, W);
                best.outer_m = om; best.pow2_log = s; best.len = L; best.exact_pos = ep;
                best.radix = rad; best.bias_u64 = static_cast<uint64_t>(bias128);
                best.neg_shift_u64 = best.bias_u64 - kP0P1; best.Bp = Bp;
                best.D_int = D_int; best.D_limbs = D_limbs;
                best.D_half_limbs = cpp_int_to_base_limbs(D_half, rad, W);
                best.mu_limbs = cpp_int_to_base_limbs(rad_2w2 / D_int, rad, W + 3);
            }
        }
    }
    if (best_L == std::numeric_limits<int>::max()) return false;
    out = std::move(best);
    return true;
}

// O(active) multi-limb canonicalization: balanced signed int32_t -> canonical unsigned [0, N) uint32_t!
inline int balanced_to_canonical_multiD(
    const std::vector<int32_t>& bal, std::vector<uint32_t>& out,
    const MultiDPlan& cfg, int c) {
    const int low = cfg.low, active = cfg.active, top_d = cfg.top_d, W = cfg.W;
    const int64_t rad64 = static_cast<int64_t>(cfg.radix);
    out.assign(static_cast<size_t>(active), 0u);
    int64_t carry = 0;
    for (int i = 0; i < low; ++i) {
        int64_t v = static_cast<int64_t>(bal[i]) + carry;
        int64_t q = v / rad64;
        int64_t r = v - q * rad64;
        if (r < 0) { r += rad64; --q; }
        out[i] = static_cast<uint32_t>(r);
        carry = q;
    }
    // Exact cpp_int top_v (only W <= 128 limbs -> tiny, < 1 us!)
    cpp_int top_v = 0;
    for (int i = active - 1; i >= low; --i) top_v = top_v * cfg.radix + bal[i];
    top_v += carry;
    const cpp_int n_top = (c == 1) ? cfg.D_int : (cfg.D_int - 1);

    auto add_n = [&]() {
        int64_t cy = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = static_cast<int64_t>(out[i]) + ni + cy;
            if (v >= rad64) { v -= rad64; cy = 1ll; }
            else cy = 0ll;
            out[i] = static_cast<uint32_t>(v);
        }
        top_v += n_top + cy;
    };
    auto cmp_n = [&]() -> int {
        if (top_v != n_top) return (top_v > n_top) ? 1 : -1;
        if (c == 1) {
            for (int i = low - 1; i >= 1; --i) if (out[i] != 0u) return 1;
            return (out[0] > 1u) ? 1 : (out[0] == 1u ? 0 : -1);
        } else {
            for (int i = low - 1; i >= 0; --i) if (out[i] != static_cast<uint32_t>(cfg.radix - 1ull)) return -1;
            return 0;
        }
    };
    auto sub_n = [&]() {
        int64_t brw = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = static_cast<int64_t>(out[i]) - ni - brw;
            if (v < 0) { v += rad64; brw = 1ll; }
            else brw = 0ll;
            out[i] = static_cast<uint32_t>(v);
        }
        top_v -= n_top + brw;
    };

    int adj = 0;
    while (top_v < 0) { add_n(); ++adj; }
    while (cmp_n() >= 0) { sub_n(); ++adj; }
    cpp_int rem = top_v;
    for (int i = 0; i < top_d; ++i) {
        out[low + i] = static_cast<uint32_t>(rem % cfg.radix);
        rem /= cfg.radix;
    }
    (void)W;
    return adj;
}

inline void unsigned_to_balanced_multiD(
    const std::vector<uint32_t>& u, std::vector<int32_t>& bal,
    const MultiDPlan& cfg, int c) {
    const int low = cfg.low, active = cfg.active, top_d = cfg.top_d;
    const int64_t rad64 = static_cast<int64_t>(cfg.radix);
    const int64_t half64 = static_cast<int64_t>(cfg.radix >> 1);
    const int64_t max_d = rad64 - 1ll - half64;
    bal.assign(static_cast<size_t>(active), 0);

    std::vector<int64_t> tmp(static_cast<size_t>(low));
    for (int i = 0; i < low; ++i) tmp[i] = static_cast<int64_t>(u[i]);
    cpp_int top_v = 0;
    for (int i = active - 1; i >= low; --i) top_v = top_v * cfg.radix + u[i];
    const cpp_int n_top = (c == 1) ? cfg.D_int : (cfg.D_int - 1);
    if (top_v > (cfg.D_int >> 1)) {
        int64_t brw = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = tmp[i] - ni - brw;
            if (v < 0) { v += rad64; brw = 1ll; }
            else brw = 0ll;
            tmp[i] = v;
        }
        top_v -= n_top + brw;
    }
    int64_t carry = 0;
    for (int i = 0; i < low; ++i) {
        int64_t v = tmp[i] + carry;
        carry = 0;
        if (v > max_d) { v -= rad64; carry = 1ll; }
        else if (v < -half64) { v += rad64; carry = -1ll; }
        bal[i] = static_cast<int32_t>(v);
    }
    top_v += carry;
    for (int i = 0; i < top_d; ++i) {
        cpp_int vp = top_v + half64;
        cpp_int q = vp / cfg.radix;
        cpp_int r = vp - q * cfg.radix;
        if (r < 0) { r += cfg.radix; --q; }
        bal[low + i] = static_cast<int32_t>(static_cast<int64_t>(r) - half64);
        top_v = q;
    }
}

// ==================== SHARED PRIMESEEKER ATOMIC LAYOUT CACHE (ghcwps_v2) ====================
struct GhcwpsLayoutChoice {
    int tile_log = 11;
    int fold_blk_limbs = 256;
    bool tile_occ3 = false;
    double us_per_bit = 0.0;
};

inline std::string detect_layout_mode() {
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

inline std::string resolve_layout_cache_path() {
    const char* env_path = std::getenv("PRIMESEEKER_LAYOUT_CACHE");
    if (!env_path || !*env_path) return std::string();
    std::string raw(env_path);
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
    if (raw.empty()) return std::string();
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::u8path(raw);
    const bool trailing_sep = (raw.back() == '/' || raw.back() == '\\');
    if (trailing_sep || std::filesystem::is_directory(p, ec)) {
        return (p / "ghcwps_layout_cache_v1.txt").u8string();
    }
    return raw;
}

inline std::string make_ghcwps_layout_key(const cudaDeviceProp& prop, const MultiDPlan& cfg, const std::string& mode) {
    std::string gpu;
    for (const char* p = prop.name; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isalnum(c) || c == '-' || c == '_') gpu.push_back(static_cast<char>(c));
        else if (gpu.empty() || gpu.back() != '_') gpu.push_back('_');
    }
    while (!gpu.empty() && gpu.back() == '_') gpu.pop_back();
    if (gpu.empty()) gpu = "GPU";
    std::ostringstream oss;
    oss << "ghcwps_v2|" << gpu << "|cc" << prop.major << prop.minor << "|sm" << prop.multiProcessorCount
        << "|eng1c|om" << cfg.outer_m << "|s" << cfg.pow2_log << "|p2" << (cfg.is_pow2_radix ? 1 : 0)
        << "|w" << (cfg.W <= 16 ? 1 : 2) << "|" << mode;
    return oss.str();
}

inline std::mutex& layout_mutex() { static std::mutex m; return m; }
inline std::unordered_map<std::string, GhcwpsLayoutChoice>& layout_mem() {
    static std::unordered_map<std::string, GhcwpsLayoutChoice> mp; return mp;
}

inline bool parse_layout_val(const std::string& val, GhcwpsLayoutChoice& out) {
    std::vector<std::string> parts; size_t pos = 0;
    while (pos <= val.size()) {
        size_t c = val.find(',', pos);
        if (c == std::string::npos) { parts.push_back(val.substr(pos)); break; }
        parts.push_back(val.substr(pos, c - pos)); pos = c + 1;
    }
    if (parts.size() < 3) return false;
    try {
        int tl = std::stoi(parts[0]), fb = std::stoi(parts[1]), o3 = std::stoi(parts[2]);
        double us = (parts.size() >= 4) ? std::stod(parts[3]) : 0.0;
        if (tl < 9 || tl > 12 || (fb != 128 && fb != 256 && fb != 512 && fb != 1024) || (o3 != 0 && o3 != 1)) return false;
        out = GhcwpsLayoutChoice{tl, fb, o3 == 1, us};
        return true;
    } catch (...) { return false; }
}

inline bool lookup_layout_cache(const std::string& key, GhcwpsLayoutChoice& out, std::string& tag) {
    {
        std::lock_guard<std::mutex> lk(layout_mutex());
        auto it = layout_mem().find(key);
        if (it != layout_mem().end()) { out = it->second; tag = "mem-hit"; return true; }
    }
    const std::string path = resolve_layout_cache_path();
    if (path.empty()) return false;
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) return false;
    std::string line; bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) {
            GhcwpsLayoutChoice p{};
            if (parse_layout_val(line.substr(eq + 1), p)) { out = p; found = true; }
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(layout_mutex());
        layout_mem()[key] = out; tag = "disk-hit";
    }
    return found;
}

inline bool save_layout_cache_atomic(const std::string& key, const GhcwpsLayoutChoice& choice) {
    {
        std::lock_guard<std::mutex> lk(layout_mutex());
        layout_mem()[key] = choice;
    }
    const std::string path_str = resolve_layout_cache_path();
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
                size_t eq = line.find('=');
                if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) continue;
                kept.push_back(std::move(line));
            }
        }
        std::ostringstream entry;
        entry << key << "=" << choice.tile_log << "," << choice.fold_blk_limbs << ","
              << (choice.tile_occ3 ? 1 : 0) << "," << std::fixed << std::setprecision(3) << choice.us_per_bit;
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
        for (int attempt = 0; attempt < 6; ++attempt) {
            if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { ok = true; break; }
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

// ==================== FastMultiDEngine & Isolated GHCW1C01 Driver ====================
struct FastMultiDEngine {
    MultiDPlan cfg;
    int c = -1;
    uint32_t witness = 2u;
    int fold_blk_limbs = 256;
    int num_blocks = 1;
    int sm_count = 24;
    FastDiv32 fd_rad{};
    NttPlan ntt;
    uint8_t* work_slab = nullptr;
    uint8_t* const_slab = nullptr;
    int32_t* digits_i32 = nullptr;
    uint32_t *r0 = nullptr, *r1 = nullptr;
    FastCarryMap* block_maps = nullptr;
    int64_t* block_cin = nullptr;
    int64_t* w_top_limbs = nullptr;
    uint32_t *d_D = nullptr, *d_D_half = nullptr, *d_mu = nullptr;

    static void launch_fold_on(
        const MultiDPlan& cfg, int c, int fold_blk, int nb, const FastDiv32& fd_rad,
        const uint32_t* r0, const uint32_t* r1, int32_t* dig, FastCarryMap* bmaps, int64_t* bcin, int64_t* wtop,
        const uint32_t* d_D, const uint32_t* d_Dh, const uint32_t* d_mu,
        bool scaled, uint32_t scale_w, cudaStream_t stream) {
        const int cc = 2 * cfg.active - 1;
        auto go = [&](auto pow2_tag, auto sc_tag, auto d3_tag, auto blk_tag) {
            constexpr bool P2 = decltype(pow2_tag)::value;
            constexpr bool SC = decltype(sc_tag)::value;
            constexpr bool D3 = decltype(d3_tag)::value;
            constexpr int BL = decltype(blk_tag)::value;
            crt_mont_fold_multiD_kernel<P2, SC, D3, BL><<<nb + 1, BL >> 2, 0, stream>>>(
                r0, r1, dig, bmaps, wtop, d_D, cfg.W, cfg.tail_len, cfg.low, cfg.active, cc, nb,
                cfg.g, fd_rad, cfg.exact_pos, c, scale_w, cfg.bias_u64, cfg.neg_shift_u64, cfg.Bp);
            if (nb <= 1024) {
                const int rem = std::max(0, nb - 1);
                const int active_t = (rem > 512) ? ((rem + 1) >> 1) : rem;
                const int need_t = std::max(std::max(1, active_t), 2 * (cfg.W + 3));
                const int rth = std::max(32, std::min(512, ((need_t + 31) / 32) * 32));
                resolve_and_patch_multiD_kernel<P2, BL><<<1, rth, 0, stream>>>(
                    dig, bmaps, wtop, d_D, d_Dh, d_mu, cfg.W, cfg.tail_len, cfg.low, cfg.active, nb, cfg.g, fd_rad, c);
            } else {
                const int rem = nb - 1;
                const int chunk = (rem + 511) / 512;
                const int active_chunks = (rem + chunk - 1) / chunk;
                resolve_multiD_cin_kernel<P2, BL><<<1, 512, 0, stream>>>(
                    dig, bmaps, bcin, wtop, d_D, d_Dh, d_mu, cfg.W, cfg.tail_len, cfg.low, cfg.active, nb, chunk, active_chunks, cfg.g, fd_rad, c);
                patch_blocks_multiD_kernel<P2, BL><<<(rem + 63) / 64, 64, 0, stream>>>(
                    dig, bcin, cfg.low, nb, cfg.g, fd_rad);
            }
        };
        auto disp_blk = [&](auto p2, auto sc, auto d3) {
            if (fold_blk == 128)      go(p2, sc, d3, std::integral_constant<int, 128>{});
            else if (fold_blk == 256) go(p2, sc, d3, std::integral_constant<int, 256>{});
            else if (fold_blk == 512) go(p2, sc, d3, std::integral_constant<int, 512>{});
            else                      go(p2, sc, d3, std::integral_constant<int, 1024>{});
        };
        auto disp_d3 = [&](auto p2, auto sc) {
            if (cfg.three_digit) disp_blk(p2, sc, std::true_type{});
            else                 disp_blk(p2, sc, std::false_type{});
        };
        if (cfg.is_pow2_radix) {
            if (scaled) disp_d3(std::true_type{}, std::true_type{});
            else        disp_d3(std::true_type{}, std::false_type{});
        } else {
            if (scaled) disp_d3(std::false_type{}, std::true_type{});
            else        disp_d3(std::false_type{}, std::false_type{});
        }
    }

    void init(const MultiDPlan& plan, int sign_c, uint32_t w32, bool use_graphs, cudaStream_t stream) {
        release();
        cfg = plan; c = sign_c; witness = w32;
        fd_rad = make_fast_div32(static_cast<uint32_t>(cfg.radix));
        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm_count = std::max(1, prop.multiProcessorCount);

        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        // Upload D_limbs, D_half_limbs, mu_limbs in 1 tiny slab
        const size_t sz_D  = align256(static_cast<size_t>(cfg.W) * 4);
        const size_t sz_mu = align256(static_cast<size_t>(cfg.W + 3) * 4);
        fast_redc::ck(cudaMalloc(&const_slab, 2 * sz_D + sz_mu), "1c const slab");
        d_D = reinterpret_cast<uint32_t*>(const_slab);
        d_D_half = reinterpret_cast<uint32_t*>(const_slab + sz_D);
        d_mu = reinterpret_cast<uint32_t*>(const_slab + 2 * sz_D);
        std::vector<uint8_t> h_const(2 * sz_D + sz_mu, 0);
        std::memcpy(h_const.data(), cfg.D_limbs.data(), static_cast<size_t>(cfg.W) * 4);
        std::memcpy(h_const.data() + sz_D, cfg.D_half_limbs.data(), static_cast<size_t>(cfg.W) * 4);
        std::memcpy(h_const.data() + 2 * sz_D, cfg.mu_limbs.data(), static_cast<size_t>(cfg.W + 3) * 4);
        fast_redc::ck(cudaMemcpyAsync(const_slab, h_const.data(), h_const.size(), cudaMemcpyHostToDevice, stream), "1c const up");

        // Allocate working slab (sized for min legal fold_blk)
        const int min_legal_blk = (cfg.W + 4 <= 128) ? 128 : 256;
        const int max_nb = std::max(1, (cfg.low + min_legal_blk - 1) / min_legal_blk);
        const size_t sz_dig = align256(static_cast<size_t>(cfg.active) * 4);
        const size_t sz_r   = align256(static_cast<size_t>(cfg.len) * 4);
        const size_t sz_bm  = align256(static_cast<size_t>(max_nb) * sizeof(FastCarryMap));
        const size_t sz_bc  = align256(static_cast<size_t>(max_nb) * sizeof(int64_t));
        const size_t sz_wt  = align256(static_cast<size_t>(cfg.tail_len + 4) * sizeof(int64_t));
        const size_t slab_bytes = sz_dig + 2 * sz_r + sz_bm + sz_bc + sz_wt;
        fast_redc::ck(cudaMalloc(&work_slab, slab_bytes), "1c work slab");
        uint8_t* ptr = work_slab;
        digits_i32  = reinterpret_cast<int32_t*>(ptr); ptr += sz_dig;
        r0          = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        r1          = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        block_maps  = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_bm;
        block_cin   = reinterpret_cast<int64_t*>(ptr); ptr += sz_bc;
        w_top_limbs = reinterpret_cast<int64_t*>(ptr);

        const std::string layout_mode = detect_layout_mode();
        const bool is_mps = (layout_mode == "mps");
        const bool no_auto = (std::getenv("GHCWPS_NO_AUTOTUNE") && std::atoi(std::getenv("GHCWPS_NO_AUTOTUNE")) != 0);
        int forced_tl = 0, forced_fb = 0, forced_o3 = -1;
        if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) { int v = std::atoi(ft); if (v >= 9 && v <= 12 && v <= cfg.pow2_log) forced_tl = v; }
        if (const char* ff = std::getenv("GHCWPS_FORCE_FOLD_BLK")) { int v = std::atoi(ff); if (v == 128 || v == 256 || v == 512 || v == 1024) forced_fb = v; }
        if (const char* fo = std::getenv("GHCWPS_FORCE_OCC3")) forced_o3 = (std::atoi(fo) != 0) ? 1 : 0;

        // Require Block 0 size b0_end >= W + 4 (so multi-limb wrap_delta fits strictly inside Block 0!)
        auto blk_ok_for_W = [&](int b) {
            const int nb = std::max(1, (cfg.low + b - 1) / b);
            if (nb > 4096) return false;
            int b0s = 0, b0e = 0;
            if (b == 128) fold_block_bounds<128>(0, nb, cfg.low, b0s, b0e);
            else if (b == 256) fold_block_bounds<256>(0, nb, cfg.low, b0s, b0e);
            else if (b == 512) fold_block_bounds<512>(0, nb, cfg.low, b0s, b0e);
            else fold_block_bounds<1024>(0, nb, cfg.low, b0s, b0e);
            return b0e >= cfg.W + 4;
        };

        std::vector<int> fb_cands;
        if (forced_fb != 0 && blk_ok_for_W(forced_fb)) {
            fb_cands.push_back(forced_fb);
        } else {
            for (int b : {128, 256, 512, 1024}) {
                if (!blk_ok_for_W(b)) continue;
                if (cfg.low <= 35000 && b > (is_mps ? 512 : 256)) continue;
                if (cfg.low > 35000 && cfg.low <= 100000 && b > 512) continue;
                if (cfg.low > 100000 && cfg.low <= 300000 && b < 256) continue;
                if (cfg.low > 300000 && b < (cfg.low <= 600000 ? 256 : 512)) continue;
                fb_cands.push_back(b);
            }
            if (fb_cands.empty()) {
                for (int b : {128, 256, 512, 1024}) if (blk_ok_for_W(b)) { fb_cands.push_back(b); break; }
            }
            if (fb_cands.empty()) fb_cands.push_back(1024);
        }

        std::vector<std::pair<int, bool>> ntt_cands;
        if (cfg.pow2_log >= 9) {
            std::vector<int> tl_raw;
            if (forced_tl != 0) tl_raw.push_back(forced_tl);
            else {
                bool any_3p = false;
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > cfg.pow2_log) continue;
                    const int Gu = cfg.pow2_log - tl;
                    if (Gu == 0 || top_fused_supported(cfg.outer_m, Gu, tl)) any_3p = true;
                }
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > cfg.pow2_log) continue;
                    const int Gu = cfg.pow2_log - tl;
                    if (any_3p && !(Gu == 0 || top_fused_supported(cfg.outer_m, Gu, tl))) continue;
                    const int t_ctas = (cfg.len >> tl) * 2;
                    if (t_ctas > sm_count * 16 && tl < 12) continue;
                    if (tl == 12 && !is_mps && t_ctas < sm_count / 2) continue;
                    if (tl == 9 && cfg.len > 98304) continue;
                    if (tl == 10 && cfg.len > 327680) continue;
                    tl_raw.push_back(tl);
                }
                if (tl_raw.empty()) tl_raw.push_back(std::min(cfg.pow2_log, 11));
            }
            for (int tl : tl_raw) {
                if (tl <= 10 || !KBN_OPT_TILE_LB) ntt_cands.push_back({tl, false});
                else if (forced_o3 != -1) ntt_cands.push_back({tl, forced_o3 == 1});
                else {
                    ntt_cands.push_back({tl, false});
                    if (((cfg.len >> tl) * 2) > sm_count * 2 || is_mps) ntt_cands.push_back({tl, true});
                }
            }
        }

        const bool fully_auto = (forced_tl == 0 && forced_fb == 0 && forced_o3 == -1);
        const std::string cache_key = make_ghcwps_layout_key(prop, cfg, layout_mode);
        GhcwpsLayoutChoice chosen{};
        chosen.tile_log = ntt_cands.empty() ? cfg.pow2_log : ntt_cands[0].first;
        chosen.tile_occ3 = ntt_cands.empty() ? false : ntt_cands[0].second;
        chosen.fold_blk_limbs = fb_cands[0];

        auto in_cands = [&](const GhcwpsLayoutChoice& lc) {
            bool ok_fb = std::find(fb_cands.begin(), fb_cands.end(), lc.fold_blk_limbs) != fb_cands.end();
            bool ok_ntt = ntt_cands.empty();
            for (const auto& nc : ntt_cands) if (nc.first == lc.tile_log && nc.second == lc.tile_occ3) ok_ntt = true;
            return ok_fb && ok_ntt;
        };

        std::string cache_tag = "single";
        bool need_tune = use_graphs && !no_auto && (cfg.pow2_log >= 9) && (fb_cands.size() > 1 || ntt_cands.size() > 1);
        if (need_tune && fully_auto && lookup_layout_cache(cache_key, chosen, cache_tag) && in_cands(chosen)) need_tune = false;

        if (need_tune) {
            const auto tune_t0 = std::chrono::steady_clock::now();
            int tune_streams = 1;
            if (is_mps) {
                tune_streams = (cfg.len <= 65536) ? 8 : ((cfg.len <= 196608) ? 6 : ((cfg.len <= 1048576) ? 4 : 2));
                if (const char* pct_env = std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")) {
                    int pct = std::atoi(pct_env); if (pct > 0 && pct < 50) tune_streams = std::min(tune_streams, 2);
                }
                if (const char* env_ks = std::getenv("GHCWPS_MPS_TUNE_STREAMS")) {
                    int v = std::atoi(env_ks); if (v >= 1 && v <= 8) tune_streams = v;
                }
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    while (tune_streams > 1 && static_cast<size_t>(tune_streams - 1) * slab_bytes > std::min<size_t>(free_b / 16u, 64ull << 20))
                        --tune_streams;
                }
            }
            struct TuneCtx {
                cudaStream_t st = nullptr; int32_t* dig = nullptr; uint32_t *r0 = nullptr, *r1 = nullptr;
                FastCarryMap* bm = nullptr; int64_t* bc = nullptr; int64_t* wt = nullptr; cudaEvent_t done_ev = nullptr;
            };
            std::vector<TuneCtx> ctxs(static_cast<size_t>(tune_streams));
            uint8_t* extra_slab = nullptr;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            auto cleanup_tune = [&]() noexcept {
                for (size_t s = 1; s < ctxs.size(); ++s) {
                    if (ctxs[s].done_ev) cudaEventDestroy(ctxs[s].done_ev);
                    if (ctxs[s].st) cudaStreamDestroy(ctxs[s].st);
                }
                if (extra_slab) cudaFree(extra_slab);
                if (ev0) cudaEventDestroy(ev0); if (ev1) cudaEventDestroy(ev1);
            };
            try {
                fast_redc::ck(cudaEventCreate(&ev0), "1c tev0"); fast_redc::ck(cudaEventCreate(&ev1), "1c tev1");
                ctxs[0].st = stream; ctxs[0].dig = digits_i32; ctxs[0].r0 = r0; ctxs[0].r1 = r1;
                ctxs[0].bm = block_maps; ctxs[0].bc = block_cin; ctxs[0].wt = w_top_limbs;
                if (tune_streams > 1) {
                    fast_redc::ck(cudaMalloc(&extra_slab, slab_bytes * static_cast<size_t>(tune_streams - 1)), "1c tslab");
                    for (int s = 1; s < tune_streams; ++s) {
                        fast_redc::ck(cudaStreamCreateWithFlags(&ctxs[s].st, cudaStreamNonBlocking), "1c tst");
                        fast_redc::ck(cudaEventCreateWithFlags(&ctxs[s].done_ev, cudaEventDisableTiming), "1c tev");
                        uint8_t* p = extra_slab + slab_bytes * static_cast<size_t>(s - 1);
                        ctxs[s].dig = reinterpret_cast<int32_t*>(p); p += sz_dig;
                        ctxs[s].r0 = reinterpret_cast<uint32_t*>(p); p += sz_r;
                        ctxs[s].r1 = reinterpret_cast<uint32_t*>(p); p += sz_r;
                        ctxs[s].bm = reinterpret_cast<FastCarryMap*>(p); p += sz_bm;
                        ctxs[s].bc = reinterpret_cast<int64_t*>(p); p += sz_bc;
                        ctxs[s].wt = reinterpret_cast<int64_t*>(p);
                    }
                }
                std::vector<int32_t> h1(static_cast<size_t>(cfg.active), 0); h1[cfg.low] = 1;
                for (int s = 0; s < tune_streams; ++s) {
                    fast_redc::ck(cudaMemcpyAsync(ctxs[s].dig, h1.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, ctxs[s].st), "1c tinit");
                    fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "1c tsync");
                }
                const int warm_g = (cfg.len <= 131072) ? 3 : 2;
                const int meas_g = is_mps ? ((cfg.len <= 98304) ? 10 : ((cfg.len <= 327680) ? 6 : 4))
                                          : ((cfg.len <= 98304) ? 20 : ((cfg.len <= 327680) ? 12 : 6));
                const int cc = 2 * cfg.active - 1;
                auto time_cand = [&](const NttPlan& np, int fb) -> double {
                    const int nb = std::max(1, (cfg.low + fb - 1) / fb);
                    std::vector<cudaGraph_t> grs(static_cast<size_t>(tune_streams), nullptr);
                    std::vector<cudaGraphExec_t> exs(static_cast<size_t>(tune_streams), nullptr);
                    for (int s = 0; s < tune_streams; ++s) {
                        fast_redc::ck(cudaStreamBeginCapture(ctxs[s].st, cudaStreamCaptureModeThreadLocal), "1c tcap");
                        for (int k = 0; k < 4; ++k) {
                            const bool sc = (k & 1) != 0;
                            np.convolve<true, 3>(reinterpret_cast<const uint32_t*>(ctxs[s].dig), ctxs[s].r0, ctxs[s].r1, nullptr, nullptr, cfg.active, ctxs[s].st, cc);
                            launch_fold_on(cfg, c, fb, nb, fd_rad, ctxs[s].r0, ctxs[s].r1, ctxs[s].dig, ctxs[s].bm, ctxs[s].bc, ctxs[s].wt, d_D, d_D_half, d_mu, sc, sc ? witness : 1u, ctxs[s].st);
                        }
                        fast_redc::ck(cudaStreamEndCapture(ctxs[s].st, &grs[s]), "1c tend");
                        fast_redc::ck(cudaGraphInstantiate(&exs[s], grs[s], nullptr, nullptr, 0), "1c tinst");
                    }
                    for (int w = 0; w < warm_g; ++w) for (int s = 0; s < tune_streams; ++s) fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "1c tw");
                    for (int s = 0; s < tune_streams; ++s) fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "1c tws");
                    fast_redc::ck(cudaEventRecord(ev0, ctxs[0].st), "1c te0");
                    for (int s = 1; s < tune_streams; ++s) fast_redc::ck(cudaStreamWaitEvent(ctxs[s].st, ev0, 0), "1c tj0");
                    for (int m = 0; m < meas_g; ++m) for (int s = 0; s < tune_streams; ++s) fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "1c tm");
                    for (int s = 1; s < tune_streams; ++s) {
                        fast_redc::ck(cudaEventRecord(ctxs[s].done_ev, ctxs[s].st), "1c td");
                        fast_redc::ck(cudaStreamWaitEvent(ctxs[0].st, ctxs[s].done_ev, 0), "1c tj1");
                    }
                    fast_redc::ck(cudaEventRecord(ev1, ctxs[0].st), "1c te1");
                    fast_redc::ck(cudaEventSynchronize(ev1), "1c ts1");
                    float ms = 0.0f; fast_redc::ck(cudaEventElapsedTime(&ms, ev0, ev1), "1c tel");
                    for (int s = 0; s < tune_streams; ++s) { cudaGraphExecDestroy(exs[s]); cudaGraphDestroy(grs[s]); }
                    return static_cast<double>(ms);
                };

                std::unordered_map<int, NttPlan> np_pool;
                for (const auto& nc : ntt_cands)
                    if (np_pool.find(nc.first) == np_pool.end())
                        np_pool[nc.first].init(cfg.outer_m, cfg.pow2_log, nc.first, is_mps, nc.second ? 1 : 0, stream);

                int best_fb = fb_cands[0];
                if (fb_cands.size() > 1) {
                    const int mid_tl = ntt_cands[ntt_cands.size() / 2].first;
                    NttPlan& np_ref = np_pool[mid_tl];
                    np_ref.tile_occ3 = is_mps && KBN_OPT_TILE_LB && (mid_tl >= 11);
                    std::vector<double> fsum(fb_cands.size(), 0.0);
                    for (size_t i = 0; i < fb_cands.size(); ++i) fsum[i] += time_cand(np_ref, fb_cands[i]);
                    for (size_t i = fb_cands.size(); i-- > 0;) fsum[i] += time_cand(np_ref, fb_cands[i]);
                    size_t bi = 0; for (size_t i = 1; i < fb_cands.size(); ++i) if (fsum[i] < fsum[bi]) bi = i;
                    best_fb = fb_cands[bi];
                }
                size_t best_ni = 0; double best_us = 0.0;
                const double total_bits_t = 2.0 * static_cast<double>(meas_g) * 4.0 * static_cast<double>(tune_streams);
                std::vector<double> nsum(ntt_cands.size(), 0.0);
                if (ntt_cands.size() > 1) {
                    for (size_t i = 0; i < ntt_cands.size(); ++i) { np_pool[ntt_cands[i].first].tile_occ3 = ntt_cands[i].second; nsum[i] += time_cand(np_pool[ntt_cands[i].first], best_fb); }
                    for (size_t i = ntt_cands.size(); i-- > 0;) { np_pool[ntt_cands[i].first].tile_occ3 = ntt_cands[i].second; nsum[i] += time_cand(np_pool[ntt_cands[i].first], best_fb); }
                    for (size_t i = 1; i < ntt_cands.size(); ++i) if (nsum[i] < nsum[best_ni]) best_ni = i;
                    best_us = (nsum[best_ni] * 1000.0) / total_bits_t;
                } else {
                    np_pool[ntt_cands[0].first].tile_occ3 = ntt_cands[0].second;
                    best_us = (time_cand(np_pool[ntt_cands[0].first], best_fb) * 1000.0) / (total_bits_t * 0.5);
                }
                chosen = GhcwpsLayoutChoice{ntt_cands[best_ni].first, best_fb, ntt_cands[best_ni].second, best_us};
                ntt = std::move(np_pool[chosen.tile_log]);
                ntt.tile_occ3 = chosen.tile_occ3;
                cleanup_tune();
                const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tune_t0).count();
                bool saved_disk = fully_auto ? save_layout_cache_atomic(cache_key, chosen) : false;
                cache_tag = fully_auto ? (saved_disk ? "miss->saved" : "miss->mem") : "forced-tuned";
                std::cout << "layout-autotune: mode=" << layout_mode
                          << (tune_streams > 1 ? ("(k" + std::to_string(tune_streams) + ")") : "")
                          << ", cache=" << cache_tag
                          << ", selected=t" << chosen.tile_log << "/b" << chosen.fold_blk_limbs << "/o" << (chosen.tile_occ3 ? 3 : 2)
                          << " (" << std::fixed << std::setprecision(2) << chosen.us_per_bit << " us/bit), tune_ms="
                          << std::setprecision(1) << tune_ms << "\n";
            } catch (...) { cleanup_tune(); throw; }
        } else {
            if (cache_tag == "disk-hit" || cache_tag == "mem-hit") {
                std::cout << "layout-autotune: mode=" << layout_mode << ", cache=" << cache_tag
                          << ", selected=t" << chosen.tile_log << "/b" << chosen.fold_blk_limbs
                          << "/o" << (chosen.tile_occ3 ? 3 : 2) << "\n";
            }
            ntt.init(cfg.outer_m, cfg.pow2_log, chosen.tile_log, is_mps, chosen.tile_occ3 ? 1 : 0, stream);
        }
        fold_blk_limbs = chosen.fold_blk_limbs;
        num_blocks = std::max(1, (cfg.low + fold_blk_limbs - 1) / fold_blk_limbs);
    }

    void release() noexcept {
        ntt.release();
        if (work_slab) { cudaFree(work_slab); work_slab = nullptr; }
        if (const_slab) { cudaFree(const_slab); const_slab = nullptr; }
    }
    ~FastMultiDEngine() { release(); }

    void launch_step(bool multiply, cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        ntt.convolve<true, 3>(reinterpret_cast<const uint32_t*>(digits_i32), r0, r1, nullptr, nullptr, cfg.active, stream, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, r0, r1, digits_i32, block_maps, block_cin, w_top_limbs,
                       d_D, d_D_half, d_mu, multiply, multiply ? witness : 1u, stream);
    }
    void upload_mont_one(cudaStream_t stream) const {
        std::vector<int32_t> h(static_cast<size_t>(cfg.active), 0); h[cfg.low] = 1;
        fast_redc::ck(cudaMemcpyAsync(digits_i32, h.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, stream), "1c up1");
    }
    void decode_to_host_balanced(std::vector<int32_t>& out, cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        load_decode_identity_1c_kernel<<<(cc + 255) / 256, 256, 0, stream>>>(digits_i32, r0, r1, cfg.active, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, r0, r1, digits_i32, block_maps, block_cin, w_top_limbs,
                       d_D, d_D_half, d_mu, false, 1u, stream);
        out.resize(static_cast<size_t>(cfg.active));
        fast_redc::ck(cudaMemcpyAsync(out.data(), digits_i32, static_cast<size_t>(cfg.active) * 4, cudaMemcpyDeviceToHost, stream), "1c dec dl");
        fast_redc::ck(cudaStreamSynchronize(stream), "1c dec sync");
    }
};

// Isolated GHCW1C01 checkpoint I/O (strictly disjoint from GHCWPS01 / GHCW18A1 / GHCW21A1!)
inline std::array<uint8_t, 32> sha256_bytes(const std::vector<uint8_t>& data) {
    CheckpointSha256 h; h.update(data.data(), data.size()); return h.final();
}
inline std::array<uint8_t, 32> modulus_hash_1c(const cpp_int& n) {
    std::vector<uint8_t> bytes; export_bits(n, std::back_inserter(bytes), 8, false); return sha256_bytes(bytes);
}
inline void append64_le(std::vector<uint8_t>& out, uint64_t x) {
    for (int j = 0; j < 8; ++j) out.push_back(static_cast<uint8_t>(x >> (j * 8)));
}
inline std::vector<uint8_t> build_checkpoint_1c(
    const ghcw_model::Expression& e, uint32_t witness, const cpp_int& n,
    const MultiDPlan& cfg, uint64_t bits, uint64_t done, const std::vector<uint32_t>& canon_u) {
    std::vector<uint8_t> out;
    out.reserve(168 + canon_u.size() * 4);
    out.insert(out.end(), kCheckpointMagic1C, kCheckpointMagic1C + 8);
    for (uint64_t x : {uint64_t(1), uint64_t(4), e.b, e.n, uint64_t(e.c + 1), uint64_t(witness),
                       uint64_t(cfg.g), cfg.radix, uint64_t(cfg.low), uint64_t(cfg.active), bits, done})
        append64_le(out, x);
    auto nh = modulus_hash_1c(n);
    out.insert(out.end(), nh.begin(), nh.end());
    for (uint32_t d : canon_u) for (int j = 0; j < 4; ++j) out.push_back(static_cast<uint8_t>(d >> (j * 8)));
    auto h = sha256_bytes(out);
    out.insert(out.end(), h.begin(), h.end());
    return out;
}
inline void atomic_write_1c(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
    auto temp = path;
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
    temp += ".tmp." + std::to_string(pid);
    FILE* f = _wfopen(temp.c_str(), L"wb");
#else
    const uint64_t pid = static_cast<uint64_t>(getpid());
    temp += ".tmp." + std::to_string(pid);
    FILE* f = std::fopen(temp.c_str(), "wb");
#endif
    if (!f) throw std::runtime_error("cannot create 1.0-Conv checkpoint temporary file");
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size() && std::fflush(f) == 0;
#ifdef _WIN32
    if (ok) ok = _commit(_fileno(f)) == 0;
#else
    if (ok) ok = fsync(fileno(f)) == 0;
#endif
    if (std::fclose(f) != 0) ok = false;
    if (!ok) { std::error_code ec; std::filesystem::remove(temp, ec); throw std::runtime_error("checkpoint write/flush failed"); }
#ifdef _WIN32
    bool moved = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { moved = true; break; }
        Sleep(static_cast<DWORD>(2 + ((pid + attempt) % 7)));
    }
    if (!moved) { std::error_code ec; std::filesystem::remove(temp, ec); throw std::runtime_error("checkpoint replace failed"); }
#else
    if (std::rename(temp.c_str(), path.c_str()) != 0) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint replace failed");
    }
    auto parent = path.parent_path(); if (parent.empty()) parent = ".";
    int fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY); if (fd >= 0) { fsync(fd); close(fd); }
#endif
}

struct LoadedCkpt1C {
    int g = 0;
    uint64_t done = 0;
    std::vector<uint32_t> digits;
};
inline LoadedCkpt1C read_checkpoint_1c(
    const std::filesystem::path& path, const ghcw_model::Expression& e, uint32_t witness,
    const cpp_int& n, uint64_t bits) {
    const uint64_t size = std::filesystem::file_size(path);
    if (size < 168 + 4) throw std::runtime_error("1.0-Conv checkpoint too small");
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("1.0-Conv checkpoint read failed");
    std::array<uint8_t, 32> saved{};
    std::copy(bytes.end() - 32, bytes.end(), saved.begin());
    bytes.resize(bytes.size() - 32);
    if (sha256_bytes(bytes) != saved) throw std::runtime_error("checkpoint SHA-256 mismatch");
    if (std::memcmp(bytes.data(), kCheckpointMagic1C, 8) != 0) throw std::runtime_error("checkpoint format mismatch");
    size_t pos = 8;
    auto take64 = [&]() { uint64_t x = 0; for (int j = 0; j < 8; ++j) x |= static_cast<uint64_t>(bytes[pos++]) << (8 * j); return x; };
    if (take64() != 1ull || take64() != 4ull || take64() != e.b || take64() != e.n ||
        take64() != static_cast<uint64_t>(e.c + 1) || take64() != static_cast<uint64_t>(witness))
        throw std::runtime_error("checkpoint expression/witness mismatch");
    const uint64_t ck_g = take64(), ck_rad = take64(), ck_low = take64(), ck_act = take64(), ck_bits = take64(), done = take64();
    if (ck_bits != bits || done > bits || size != 168ull + ck_act * 4ull)
        throw std::runtime_error("checkpoint metadata/length mismatch");
    auto nh = modulus_hash_1c(n);
    if (!std::equal(nh.begin(), nh.end(), bytes.begin() + static_cast<std::ptrdiff_t>(pos)))
        throw std::runtime_error("checkpoint modulus hash mismatch");
    pos += 32;
    LoadedCkpt1C out;
    out.g = static_cast<int>(ck_g); out.done = done;
    out.digits.resize(static_cast<size_t>(ck_act));
    for (auto& d : out.digits) {
        d = 0; for (int j = 0; j < 4; ++j) d |= static_cast<uint32_t>(bytes[pos++]) << (j * 8);
        if (d >= ck_rad) throw std::runtime_error("checkpoint digit out of range");
    }
    (void)ck_low;
    return out;
}

inline int run(int argc, char** argv, const cpp_int* precomputed_n,
               std::chrono::steady_clock::time_point started_in, bool force_from_ckpt = false) {
    std::string expression, checkpoint; uint32_t witness = 2;
    uint64_t max_bits = 0, every = 100000, progress = 100000;
    bool resume = false, verify = false, graphs = true, print_residue = false, interval_given = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { if (++i >= argc) throw std::runtime_error("missing value for " + arg); return argv[i]; };
        if (arg == "--check") expression = next();
        else if (arg == "--witness") { uint64_t v = ghcw_model::number(next()); if (v < 2 || v > 255) throw std::runtime_error("witness must be 2..255"); witness = static_cast<uint32_t>(v); }
        else if (arg == "--max-bits") max_bits = ghcw_model::number(next());
        else if (arg == "--checkpoint") checkpoint = next();
        else if (arg == "--checkpoint-every-bits") { every = ghcw_model::number(next()); interval_given = true; }
        else if (arg == "--progress-every-bits") { progress = ghcw_model::number(next()); if (!progress) throw std::runtime_error("progress interval must be positive"); }
        else if (arg == "--resume-checkpoint") resume = true;
        else if (arg == "--verify-cpp-int") verify = true;
        else if (arg == "--no-graphs") graphs = false;
        else if (arg == "--print-residue") print_residue = true;
        else if (arg == "--force-ntt-blocks") { ghcw_model::number(next()); }
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (resume && checkpoint.empty()) throw std::runtime_error("resume requires --checkpoint");
    if (interval_given && checkpoint.empty()) throw std::runtime_error("checkpoint interval requires --checkpoint");
    if (checkpoint.empty()) std::cout << "checkpoint: disabled; use --checkpoint FILE to enable save/resume\n";
    else std::cout << "checkpoint: enabled, periodic_bits=" << every << ", file=" << checkpoint << "\n";

    ghcw_model::Expression e = ghcw_model::parse(expression);
    std::cout << "GHCWPS 2.0: N=" << e.text() << ", witness=" << witness << "; constructing modulus\n";
    auto algebraic = ghcw_model::composite_reason(e);
    if (!algebraic.empty() && !resume) {
        std::cout << "ghcwps-check: N=" << e.text() << ", result=COMPOSITE, reason=" << algebraic << "\n"; return 0;
    }
    cpp_int n = precomputed_n ? *precomputed_n : ghcw_model::modulus(e, [] { return stop_requested.load(std::memory_order_relaxed); });
    cpp_int exponent = n - 1;
    uint64_t bits = boost::multiprecision::msb(exponent) + 1;
    unsigned nbits = boost::multiprecision::msb(n) + 1;
    const unsigned log_shift = nbits > 53 ? nbits - 53 : 0;
    const double top = static_cast<double>(n >> log_shift);
    const uint64_t decimal_estimate = static_cast<uint64_t>(std::floor(std::log10(top) + log_shift * std::log10(2.0))) + 1;
    std::cout << "modulus: bits=" << nbits << ", digits_estimate=" << decimal_estimate
              << ", construction_seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started_in).count() << "\n";
    if (verify && nbits > 8192) throw std::runtime_error("explicit cpp_int verification capped at 8192 bits");
    if (n == 2) { std::cout << "ghcwps-check: N=" << e.text() << ", result=PRP, reason=trivial-prime-2\n"; return 0; }
    if ((n & 1) == 0) { std::cout << "ghcwps-check: N=" << e.text() << ", result=COMPOSITE, factor=2\n"; return 0; }
    uint32_t gd = std::gcd(witness, static_cast<uint32_t>(n % witness));
    if (gd > 1) {
        if (n == gd) throw std::runtime_error("invalid witness: divisible by candidate");
        std::cout << "ghcwps-check: N=" << e.text() << ", result=COMPOSITE, factor=" << gd << "\n"; return 0;
    }
    if (print_residue && nbits > 8192) throw std::runtime_error("print-residue capped at 8192 bits");

    const auto path = std::filesystem::u8path(checkpoint);
    LoadedCkpt1C loaded{};
    int force_g = 0;
    if (resume) {
        loaded = read_checkpoint_1c(path, e, witness, n, bits);
        force_g = loaded.g;
    } else if (!checkpoint.empty() && std::filesystem::exists(path)) {
        throw std::runtime_error("checkpoint exists; use --resume-checkpoint or another path");
    }

    MultiDPlan plan;
    if (!select_multid_plan(e, witness, force_g, plan)) {
        throw std::runtime_error(force_from_ckpt ? "cannot rebuild 1.0-Conv plan for checkpoint" : "1.0-Conv plan unavailable");
    }

    cudaStream_t stream = nullptr;
    fast_redc::ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "1c stream");
    struct StGuard { cudaStream_t s; ~StGuard() { if (s) cudaStreamDestroy(s); } } sg{stream};

    FastMultiDEngine eng;
    eng.init(plan, e.c, witness, graphs, stream);
    std::cout << "montgomery: g=" << plan.g << ", radix=" << plan.radix << ", low=" << plan.low
              << ", D_limbs=" << plan.W << ", active=" << plan.active << ", ntt_length=" << plan.len
              << ", tile=" << (1 << eng.ntt.tile_log) << ", fold_blk=" << eng.fold_blk_limbs
              << ", pow2=" << (plan.is_pow2_radix ? "yes" : "no")
              << ", engine=1.0conv-balanced-multiD, graphs=" << (graphs ? "yes" : "no") << "\n";

    uint64_t done = 0;
    if (resume) {
        if (loaded.digits.size() != static_cast<size_t>(plan.active))
            throw std::runtime_error("1.0-Conv checkpoint active limb mismatch");
        std::vector<int32_t> bal;
        unsigned_to_balanced_multiD(loaded.digits, bal, plan, e.c);
        fast_redc::ck(cudaMemcpyAsync(eng.digits_i32, bal.data(), static_cast<size_t>(plan.active) * 4, cudaMemcpyHostToDevice, stream), "1c ck up");
        fast_redc::ck(cudaStreamSynchronize(stream), "1c ck upsync");
        done = loaded.done;
        std::cout << "checkpoint: resumed, processed_bits=" << done << "/" << bits << "\n";
    } else {
        eng.upload_mont_one(stream);
    }

    auto save = [&](const char* reason) {
        if (checkpoint.empty()) return;
        fast_redc::ck(cudaStreamSynchronize(stream), "1c sv sync");
        std::vector<int32_t> bal(static_cast<size_t>(plan.active));
        fast_redc::ck(cudaMemcpyAsync(bal.data(), eng.digits_i32, static_cast<size_t>(plan.active) * 4, cudaMemcpyDeviceToHost, stream), "1c sv dl");
        fast_redc::ck(cudaStreamSynchronize(stream), "1c sv sync2");
        std::vector<uint32_t> canon_u;
        balanced_to_canonical_multiD(bal, canon_u, plan, e.c);
        atomic_write_1c(path, build_checkpoint_1c(e, witness, n, plan, bits, done, canon_u));
        std::cout << "checkpoint: saved, processed_bits=" << done << ", reason=" << reason << "\n";
    };
    if (!resume) save("initial");

    cudaGraph_t g_sq = nullptr, g_sqw = nullptr, g_sq64 = nullptr, g_sqw64 = nullptr, g_pat4[16]{};
    cudaGraphExec_t e_sq = nullptr, e_sqw = nullptr, e_sq64 = nullptr, e_sqw64 = nullptr, e_pat4[16]{};
    cudaEvent_t pace_ev[2]{nullptr, nullptr};
    bool pace_armed[2]{false, false};
    int pace_slot = 0;
    auto destroy_g = [&]() {
        for (int s = 0; s < 2; ++s) if (pace_ev[s]) { cudaEventDestroy(pace_ev[s]); pace_ev[s] = nullptr; }
        for (int p = 0; p < 16; ++p) { if (e_pat4[p]) cudaGraphExecDestroy(e_pat4[p]); if (g_pat4[p]) cudaGraphDestroy(g_pat4[p]); }
        if (e_sqw64) cudaGraphExecDestroy(e_sqw64); if (g_sqw64) cudaGraphDestroy(g_sqw64);
        if (e_sq64)  cudaGraphExecDestroy(e_sq64);  if (g_sq64)  cudaGraphDestroy(g_sq64);
        if (e_sqw)   cudaGraphExecDestroy(e_sqw);   if (g_sqw)   cudaGraphDestroy(g_sqw);
        if (e_sq)    cudaGraphExecDestroy(e_sq);    if (g_sq)    cudaGraphDestroy(g_sq);
    };

    try {
        fast_redc::ck(cudaEventCreateWithFlags(&pace_ev[0], cudaEventDisableTiming), "1c pe0");
        fast_redc::ck(cudaEventCreateWithFlags(&pace_ev[1], cudaEventDisableTiming), "1c pe1");
        if (graphs) {
            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "1c c0");
            eng.launch_step(false, stream);
            fast_redc::ck(cudaStreamEndCapture(stream, &g_sq), "1c e0");
            fast_redc::ck(cudaGraphInstantiate(&e_sq, g_sq, nullptr, nullptr, 0), "1c i0");

            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "1c c1");
            eng.launch_step(true, stream);
            fast_redc::ck(cudaStreamEndCapture(stream, &g_sqw), "1c e1");
            fast_redc::ck(cudaGraphInstantiate(&e_sqw, g_sqw, nullptr, nullptr, 0), "1c i1");

            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "1c c64");
            for (int k = 0; k < 64; ++k) eng.launch_step(false, stream);
            fast_redc::ck(cudaStreamEndCapture(stream, &g_sq64), "1c e64");
            fast_redc::ck(cudaGraphInstantiate(&e_sq64, g_sq64, nullptr, nullptr, 0), "1c i64");

            fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "1c cw64");
            for (int k = 0; k < 64; ++k) eng.launch_step(true, stream);
            fast_redc::ck(cudaStreamEndCapture(stream, &g_sqw64), "1c ew64");
            fast_redc::ck(cudaGraphInstantiate(&e_sqw64, g_sqw64, nullptr, nullptr, 0), "1c iw64");

            for (int p = 0; p < 16; ++p) {
                fast_redc::ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "1c cp4");
                for (int bit = 3; bit >= 0; --bit) eng.launch_step(((p >> bit) & 1) != 0, stream);
                fast_redc::ck(cudaStreamEndCapture(stream, &g_pat4[p]), "1c ep4");
                fast_redc::ck(cudaGraphInstantiate(&e_pat4[p], g_pat4[p], nullptr, nullptr, 0), "1c ip4");
            }
        }
        auto pace = [&]() {
            fast_redc::ck(cudaEventRecord(pace_ev[pace_slot], stream), "1c prec");
            if (pace_armed[pace_slot ^ 1]) fast_redc::ck(cudaEventSynchronize(pace_ev[pace_slot ^ 1]), "1c psync");
            pace_armed[pace_slot] = true; pace_slot ^= 1;
        };

        const uint64_t start_done = done;
        const uint64_t limit = max_bits ? std::min(bits, done + std::min(max_bits, bits - done)) : bits;
        uint64_t last_saved = done, last_progress = done, last_pace = done;
        auto exp_started = std::chrono::steady_clock::now();

        while (done < limit && !stop_requested.load(std::memory_order_relaxed)) {
            uint64_t cap = limit;
            if (!checkpoint.empty() && every && last_saved + every < cap) cap = last_saved + every;
            if (last_progress + progress < cap) cap = last_progress + progress;

            if (graphs && done + 4 <= cap) {
                unsigned pat = 0;
                for (int j = 0; j < 4; ++j)
                    pat = (pat << 1) | (boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - (done + j))) ? 1u : 0u);
                if (pat == 0u && done + 64 <= cap) {
                    uint64_t run = 4;
                    while (done + run < cap && run < 8192 && !boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - (done + run)))) ++run;
                    uint64_t rem = run;
                    while (rem >= 64) { fast_redc::ck(cudaGraphLaunch(e_sq64, stream), "1c l64"); rem -= 64; }
                    while (rem >= 4)  { fast_redc::ck(cudaGraphLaunch(e_pat4[0], stream), "1c l0"); rem -= 4; }
                    while (rem-- > 0) fast_redc::ck(cudaGraphLaunch(e_sq, stream), "1c l1");
                    done += run;
                } else if (pat == 15u && done + 64 <= cap) {
                    uint64_t run = 4;
                    while (done + run < cap && run < 8192 && boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - (done + run)))) ++run;
                    uint64_t rem = run;
                    while (rem >= 64) { fast_redc::ck(cudaGraphLaunch(e_sqw64, stream), "1c lw64"); rem -= 64; }
                    while (rem >= 4)  { fast_redc::ck(cudaGraphLaunch(e_pat4[15], stream), "1c l15"); rem -= 4; }
                    while (rem-- > 0) fast_redc::ck(cudaGraphLaunch(e_sqw, stream), "1c lw1");
                    done += run;
                } else {
                    fast_redc::ck(cudaGraphLaunch(e_pat4[pat], stream), "1c lp4");
                    done += 4;
                }
            } else {
                const bool mul = boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - done));
                if (graphs) fast_redc::ck(cudaGraphLaunch(mul ? e_sqw : e_sq, stream), "1c ls");
                else eng.launch_step(mul, stream);
                ++done;
            }

            const bool report_due = (done - last_progress >= progress) || (done == limit);
            const bool ckpt_due = !checkpoint.empty() && every && (done - last_saved >= every);
            if (ckpt_due || report_due) {
                fast_redc::ck(cudaStreamSynchronize(stream), "1c sync");
                if (ckpt_due) { save("periodic"); last_saved = done; }
                if (report_due) {
                    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - exp_started).count();
                    double eta = done > start_done ? seconds * (bits - done) / (done - start_done) : 0.0;
                    std::cout << "progress: " << std::fixed << std::setprecision(2) << 100.0 * done / bits
                              << "%, bits=" << done << "/" << bits << ", elapsed_s=" << seconds << ", eta_s=" << eta << "\n";
                    last_progress = done;
                }
                last_pace = done;
            } else if (done - last_pace >= 8192) {
                pace();
                last_pace = done;
            }
        }
        fast_redc::ck(cudaStreamSynchronize(stream), "1c fin sync");
        const bool interrupted = stop_requested.load();
        save(interrupted ? "interrupt" : (done == bits ? "complete" : "partial"));
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - exp_started).count();

        std::vector<int32_t> bal_res;
        eng.decode_to_host_balanced(bal_res, stream);
        destroy_g();

        std::vector<uint32_t> res_u;
        balanced_to_canonical_multiD(bal_res, res_u, plan, e.c);

        uint32_t checksum0 = 0, checksum1 = 0;
        bool is_one = (res_u[0] == 1u);
        for (int i = 1; i < plan.active && is_one; ++i) if (res_u[i] != 0u) is_one = false;
        auto mod_d = [&](uint64_t m_val) -> uint32_t {
            uint64_t acc = 0;
            for (int i = plan.active - 1; i >= 0; --i)
                acc = static_cast<uint64_t>((boost::multiprecision::uint128_t(acc) * (plan.radix % m_val) + res_u[i]) % m_val);
            return static_cast<uint32_t>(acc);
        };
        checksum0 = mod_d(1000000007ull);
        checksum1 = mod_d(1000000009ull);

        cpp_int residue = 0;
        if (verify || print_residue) {
            residue = base_limbs_to_cpp_int(res_u, plan.active, plan.radix, plan.is_pow2_radix, plan.g);
            if (verify) {
                cpp_int prefix = exponent >> (bits - done);
                cpp_int expected = boost::multiprecision::powm(cpp_int(witness), prefix, n);
                if (residue != expected) throw std::runtime_error("independent cpp_int residue mismatch (1.0-Conv)");
            }
        }
        std::cout << "ghcwps-check: N=" << e.text() << ", witness=" << witness << ", processed_bits=" << done << "/" << bits
                  << ", exponentiation_seconds=" << std::setprecision(6) << elapsed
                  << ", total_seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started_in).count()
                  << ", checksum=" << checksum0 << ":" << checksum1
                  << ", verification=" << (verify ? "cpp_int-match" : "not-requested")
                  << ", result=" << (interrupted ? "INTERRUPTED" : done < bits ? "PARTIAL" : is_one ? "PRP" : "COMPOSITE") << "\n";
        if (print_residue) std::cout << "residue=" << residue << "\n";
        return interrupted ? 130 : 0;
    } catch (...) { destroy_g(); throw; }
}

} // namespace ghcwps1c
