// SPDX-License-Identifier: GPL-2.0-or-later
// Cross-Pass Fused Carry & NTT Kernels for GFPS v5.0 (Round 1B — Parallel-Plane SMEM Union Architecture):
//   - G = 4 (n=15 t11, n=16 t12): ModCount warps/CTA (128t for 4p), ALL planes execute DIT & DIF IN PARALLEL!
//       * 8 KB SMEM union (sm_u[16][M][32] <-> sm_v[16][32]), 0 bank conflicts, 4 rows/warp CRT/patch (#pragma unroll 1)
//       * Full 4-SMSP saturation on 128-SM RTX 4090 AND full resident Coop fit on 24-SM RTX 4060!
//   - G = 5 (n=17 t12): ModCount*2 warps/CTA (256t for 4p), 16 KB SMEM union, ALL 4 planes IN PARALLEL!
//   - G = 6 (n=18 t12): ModCount*4 warps/CTA (512t for 4p), 32 KB SMEM union, ALL 4 planes IN PARALLEL!
//   - G = 7, 8 (n=19, 20 t12): 256t/512t, in-register (u0,u1) reuse for int64 v + #pragma unroll 1 (0 spills, 100% L1I)!
#pragma once
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include "gfps_fast_ntt.cuh"

namespace gfps_fused {

namespace cg = cooperative_groups;
using namespace gfps_fast;

struct FastDivParams {
    uint64_t base;
    uint64_t dn;      // base << s in [2^63, 2^64)
    uint64_t v;       // floor((2^128 - 1) / dn) - 2^64
    uint32_t m32;     // floor((2^95 - 1) / dn) (< 2^32) for 4-IMAD exact <2^20 2nd division
    int s;            // clzll(base) in [1, 62]
    int64_t min_d;    // (base & 1) ? -(base>>1) : (1 - (base>>1))
    int64_t max_d;    // base >> 1
};

struct alignas(16) CarryHead32 {
    int64_t c0;       // carry entering next 32-digit chunk's lane 0
    int64_t c1;       // carry entering next 32-digit chunk's lane 1
};
static_assert(sizeof(CarryHead32) == 16, "CarryHead32 must be 16 bytes");

struct BlockCarryHead256 {
    int64_t c0;       // carry entering next 256-digit block's t=0
    int64_t c1;       // carry entering next 256-digit block's t=1
    int64_t head[8];  // this block's digits t=0..7 before neighbor boundary patch
};

struct FU128 { uint64_t lo, hi; };
struct FS128 { bool neg; FU128 mag; };

__device__ __forceinline__ FU128 cf_add_u128(FU128 a, FU128 b) {
    const uint64_t lo = a.lo + b.lo;
    return FU128{lo, a.hi + b.hi + static_cast<uint64_t>(lo < a.lo)};
}
__device__ __forceinline__ FU128 cf_sub_u128(FU128 a, FU128 b) {
    const uint64_t lo = a.lo - b.lo;
    return FU128{lo, a.hi - b.hi - static_cast<uint64_t>(a.lo < b.lo)};
}
__device__ __forceinline__ bool cf_gt_u128(FU128 a, FU128 b) {
    return (a.hi != b.hi) ? (a.hi > b.hi) : (a.lo > b.lo);
}
__device__ __forceinline__ FU128 cf_mul64_u32_u128(uint64_t a, uint32_t b) {
    const uint64_t b64 = static_cast<uint64_t>(b);
    return FU128{a * b64, __umul64hi(a, b64)};
}
__device__ __forceinline__ FU128 cf_mul_u128_u32(FU128 a, uint32_t b) {
    const uint64_t b64 = static_cast<uint64_t>(b);
    return FU128{a.lo * b64, __umul64hi(a.lo, b64) + a.hi * b64};
}
__device__ __forceinline__ FS128 cf_shl1_s128(FS128 a) {
    return FS128{a.neg, FU128{a.mag.lo << 1, (a.mag.hi << 1) | (a.mag.lo >> 63)}};
}

__device__ __forceinline__ uint32_t cf_shoup32(uint32_t a, uint32_t w, uint32_t ws, uint32_t p) {
    const uint32_t r = a * w - __umulhi(a, ws) * p;
    return (r >= p) ? (r - p) : r;
}

// Single-step exact normalization (|carry| <= 1 proven for all _base >= _m + 4):
// Eliminates NVCC SCEV 64-bit software division CALL + MUFU.RCP completely!
__device__ __forceinline__ int32_t cf_norm_step1(int64_t& v, int64_t sb, int64_t min_d, int64_t max_d) {
    if (v > max_d) { v -= sb; return 1; }
    if (v < min_d) { v += sb; return -1; }
    return 0;
}

__device__ __forceinline__ void cf_div2x1_gm(uint64_t u1, uint64_t u0, uint64_t dn, uint64_t v,
                                             uint64_t& q_out, uint64_t& r_out) {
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
    q_out = s1; r_out = r_lo;
}

template<bool QFits64>
__device__ __forceinline__ FS128 cf_centered_divrem1(FS128 c, const FastDivParams& dp, int64_t& digit) {
    const int s = dp.s;
    const uint64_t u2 = c.mag.hi >> (64 - s);
    const uint64_t u1 = (c.mag.hi << s) | (c.mag.lo >> (64 - s));
    const uint64_t u0 = c.mag.lo << s;
    uint64_t qhi = 0ull, r1 = 0ull, qlo = 0ull, r0 = 0ull;
    if constexpr (QFits64) {
        cf_div2x1_gm(u1, u0, dp.dn, dp.v, qlo, r0);
    } else {
        if (u2 == 0ull && u1 < dp.dn) {
            r1 = u1;
        } else {
            cf_div2x1_gm(u2, u1, dp.dn, dp.v, qhi, r1);
        }
        cf_div2x1_gm(r1, u0, dp.dn, dp.v, qlo, r0);
    }
    const uint64_t rem = r0 >> s;
    FU128 qmag{qlo, qhi};
    bool qneg = c.neg;
    if (!c.neg) {
        digit = static_cast<int64_t>(rem);
    } else if (rem == 0ull) {
        digit = 0ll;
    } else {
        qmag = cf_add_u128(qmag, FU128{1ull, 0ull});
        digit = static_cast<int64_t>(dp.base - rem);
    }
    if (static_cast<uint64_t>(digit) > static_cast<uint64_t>(dp.max_d)) {
        digit -= static_cast<int64_t>(dp.base);
        if (!qneg) {
            qmag = cf_add_u128(qmag, FU128{1ull, 0ull});
        } else if (qmag.lo == 0ull && qmag.hi == 0ull) {
            qneg = false;
            qmag = FU128{1ull, 0ull};
        } else {
            qmag = cf_sub_u128(qmag, FU128{1ull, 0ull});
            if (qmag.lo == 0ull && qmag.hi == 0ull) qneg = false;
        }
    }
    return FS128{qneg, qmag};
}

__device__ __forceinline__ int32_t cf_centered_divrem2_m32(FS128 q, const FastDivParams& dp, int64_t& q1) {
    const int s = dp.s;
    const uint64_t u1 = (q.mag.hi << s) | (q.mag.lo >> (64 - s));
    const uint64_t u0 = q.mag.lo << s;
    const uint64_t W = (u1 << 33) | (u0 >> 31);
    uint32_t q_est = static_cast<uint32_t>(__umul64hi(W, static_cast<uint64_t>(dp.m32)));
    uint64_t rem = q.mag.lo - static_cast<uint64_t>(q_est) * dp.base;
    if (rem >= dp.base) {
        rem -= dp.base;
        ++q_est;
    }
    int32_t q2;
    if (!q.neg) {
        q2 = static_cast<int32_t>(q_est);
        q1 = static_cast<int64_t>(rem);
    } else if (rem == 0ull) {
        q2 = -static_cast<int32_t>(q_est);
        q1 = 0ll;
    } else {
        q2 = -static_cast<int32_t>(q_est + 1u);
        q1 = static_cast<int64_t>(dp.base - rem);
    }
    if (static_cast<uint64_t>(q1) > static_cast<uint64_t>(dp.max_d)) {
        q1 -= static_cast<int64_t>(dp.base);
        ++q2;
    }
    return q2;
}

__device__ __forceinline__ int64_t cf_centered_divrem_i64(int64_t v, const FastDivParams& dp, int64_t& digit) {
    const bool neg = (v < 0);
    const uint64_t mag = neg ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    const int s = dp.s;
    const uint64_t u1 = mag >> (64 - s);
    const uint64_t u0 = mag << s;
    uint64_t qmag = 0ull, r0 = 0ull;
    cf_div2x1_gm(u1, u0, dp.dn, dp.v, qmag, r0);
    const uint64_t rem = r0 >> s;
    int64_t q;
    if (!neg) {
        q = static_cast<int64_t>(qmag);
        digit = static_cast<int64_t>(rem);
    } else if (rem == 0ull) {
        q = -static_cast<int64_t>(qmag);
        digit = 0ll;
    } else {
        q = -static_cast<int64_t>(qmag + 1ull);
        digit = static_cast<int64_t>(dp.base - rem);
    }
    if (static_cast<uint64_t>(digit) > static_cast<uint64_t>(dp.max_d)) {
        digit -= static_cast<int64_t>(dp.base);
        ++q;
    }
    return q;
}

template<int ModCount, bool Dup, bool QFits64>
__device__ __forceinline__ void cf_crt_split(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    const FastDivParams& dp, int64_t& d0, int64_t& q1, int32_t& q2) {
    constexpr uint32_t p0 = 998244353u, p1 = 1004535809u, p2 = 975175681u, p3 = 943718401u;
    constexpr uint64_t p01 = 1002772198720536577ull;
    if constexpr (ModCount == 2) {
        constexpr uint64_t half01 = 501386099360268288ull;
        const uint32_t d1 = (r1 >= r0) ? (r1 - r0) : (r1 + p1 - r0);
        const uint32_t t1 = cf_shoup32(d1, 669690699u, 2863312213u, p1);
        const uint64_t x = static_cast<uint64_t>(r0) + static_cast<uint64_t>(p0) * static_cast<uint64_t>(t1);
        int64_t c = (x > half01) ? -static_cast<int64_t>(p01 - x) : static_cast<int64_t>(x);
        if constexpr (Dup) c += c;
        const int64_t q = cf_centered_divrem_i64(c, dp, d0);
        q2 = static_cast<int32_t>(cf_centered_divrem_i64(q, dp, q1));
    } else if constexpr (ModCount == 3) {
        constexpr FU128 mod = FU128{2955834704114221057ull, 53010930ull};
        constexpr FU128 half = FU128{1477917352057110528ull, 26505465ull};
        const uint32_t d1 = (r1 >= r0) ? (r1 - r0) : (r1 + p1 - r0);
        const uint32_t t1 = cf_shoup32(d1, 669690699u, 2863312213u, p1);
        const uint32_t r0_p2 = (r0 >= p2) ? (r0 - p2) : r0;
        const uint32_t t1_p2 = (t1 >= p2) ? (t1 - p2) : t1;
        uint32_t x_p2 = r0_p2 + cf_shoup32(t1_p2, 23068672u, 101601376u, p2);
        if (x_p2 >= p2) x_p2 -= p2;
        const uint32_t d2 = (r2 >= x_p2) ? (r2 - x_p2) : (r2 + p2 - x_p2);
        const uint32_t t2 = cf_shoup32(d2, 728217010u, 3207286956u, p2);
        const uint64_t x01 = static_cast<uint64_t>(r0) + static_cast<uint64_t>(p0) * static_cast<uint64_t>(t1);
        const FU128 x = cf_add_u128(FU128{x01, 0ull}, cf_mul64_u32_u128(p01, t2));
        FS128 c = cf_gt_u128(x, half) ? FS128{true, cf_sub_u128(mod, x)} : FS128{false, x};
        if constexpr (Dup) c = cf_shl1_s128(c);
        const FS128 q = cf_centered_divrem1<QFits64>(c, dp, d0);
        q2 = cf_centered_divrem2_m32(q, dp, q1);
    } else {
        constexpr FU128 p012 = FU128{2955834704114221057ull, 53010930ull};
        constexpr FU128 mod = FU128{5766186425653395457ull, 50027390246340705ull};
        constexpr FU128 half = FU128{12106465249681473536ull, 25013695123170352ull};
        const uint32_t d1 = (r1 >= r0) ? (r1 - r0) : (r1 + p1 - r0);
        const uint32_t t1 = cf_shoup32(d1, 669690699u, 2863312213u, p1);
        const uint32_t r0_p2 = (r0 >= p2) ? (r0 - p2) : r0;
        const uint32_t t1_p2 = (t1 >= p2) ? (t1 - p2) : t1;
        uint32_t x_p2 = r0_p2 + cf_shoup32(t1_p2, 23068672u, 101601376u, p2);
        if (x_p2 >= p2) x_p2 -= p2;
        const uint32_t d2 = (r2 >= x_p2) ? (r2 - x_p2) : (r2 + p2 - x_p2);
        const uint32_t t2 = cf_shoup32(d2, 728217010u, 3207286956u, p2);
        const uint32_t r0_p3 = (r0 >= p3) ? (r0 - p3) : r0;
        const uint32_t t1_p3 = (t1 >= p3) ? (t1 - p3) : t1;
        const uint32_t t2_p3 = (t2 >= p3) ? (t2 - p3) : t2;
        uint32_t x_p3 = r0_p3 + cf_shoup32(t1_p3, 54525952u, 248153665u, p3);
        if (x_p3 >= p3) x_p3 -= p3;
        x_p3 += cf_shoup32(t2_p3, 642408922u, 2923674379u, p3);
        if (x_p3 >= p3) x_p3 -= p3;
        const uint32_t d3 = (r3 >= x_p3) ? (r3 - x_p3) : (r3 + p3 - x_p3);
        const uint32_t t3 = cf_shoup32(d3, 778497043u, 3543026538u, p3);
        const uint64_t x01 = static_cast<uint64_t>(r0) + static_cast<uint64_t>(p0) * static_cast<uint64_t>(t1);
        FU128 x = cf_add_u128(FU128{x01, 0ull}, cf_mul64_u32_u128(p01, t2));
        x = cf_add_u128(x, cf_mul_u128_u32(p012, t3));
        FS128 c = cf_gt_u128(x, half) ? FS128{true, cf_sub_u128(mod, x)} : FS128{false, x};
        if constexpr (Dup) c = cf_shl1_s128(c);
        const FS128 q = cf_centered_divrem1<QFits64>(c, dp, d0);
        q2 = cf_centered_divrem2_m32(q, dp, q1);
    }
}

template<int ModCount, int Plane, bool LazyOut>
__device__ __forceinline__ uint32_t cf_i64_to_mod(int64_t v) {
    constexpr uint32_t P = GfpsPrime<Plane>::P;
    if constexpr (ModCount == 2) {
        const int32_t vi = static_cast<int32_t>(v);
        return (vi < 0) ? static_cast<uint32_t>(vi + static_cast<int32_t>(P)) : static_cast<uint32_t>(vi);
    } else {
        constexpr uint64_t RECIP =
            (Plane == 0) ? 18479187002ull :
            (Plane == 1) ? 18363450967ull :
            (Plane == 2) ? 18916329060ull : 19546873361ull;
        const bool neg = (v < 0);
        const uint64_t mag = neg ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        const uint64_t q = __umul64hi(mag, RECIP);
        uint32_t ru = static_cast<uint32_t>(mag) - static_cast<uint32_t>(q) * P;
        if (ru >= P) ru -= P;
        if constexpr (LazyOut) {
            return neg ? (P - ru) : ru;
        } else {
            return (neg && ru != 0u) ? (P - ru) : ru;
        }
    }
}

// ==================== IN-WARP 32-DIGIT CARRY & PATCH ====================
__device__ __forceinline__ void cf_warp_carry32(
    int lane, int64_t d0, int64_t q1, int32_t q2, const FastDivParams& dp,
    int64_t& v_out, CarryHead32& head_lane31) {
    const int64_t sb = static_cast<int64_t>(dp.base);
    const int64_t q1_prev = __shfl_up_sync(0xFFFFFFFFu, q1, 1);
    const int32_t q2_prev = __shfl_up_sync(0xFFFFFFFFu, q2, 2);
    int64_t v = d0 + ((lane >= 1) ? q1_prev : 0ll) + ((lane >= 2) ? static_cast<int64_t>(q2_prev) : 0ll);
    const int32_t c_loc = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
    int64_t spill_out = (lane == 31) ? static_cast<int64_t>(c_loc) : 0ll;

    int32_t inc = __shfl_up_sync(0xFFFFFFFFu, c_loc, 1);
    int32_t c_next = 0;
    if (lane >= 1 && inc != 0) {
        v += static_cast<int64_t>(inc);
        c_next = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
    }
    if (__any_sync(0xFFFFFFFFu, c_next != 0)) {
        do {
            if (lane == 31) spill_out += static_cast<int64_t>(c_next);
            inc = __shfl_up_sync(0xFFFFFFFFu, c_next, 1);
            c_next = 0;
            if (lane >= 1 && inc != 0) {
                v += static_cast<int64_t>(inc);
                c_next = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
            }
        } while (__any_sync(0xFFFFFFFFu, c_next != 0));
    }
    v_out = v;
    const int32_t q2_l30 = __shfl_up_sync(0xFFFFFFFFu, q2, 1);
    if (lane == 31) {
        head_lane31 = CarryHead32{q1 + static_cast<int64_t>(q2_l30) + spill_out, static_cast<int64_t>(q2)};
    }
}

__device__ __forceinline__ void cf_warp_patch32(
    int lane, int64_t& v, CarryHead32 prev, const FastDivParams& dp, int* __restrict__ sticky_failed) {
    const int64_t sb = static_cast<int64_t>(dp.base);
    int32_t carry = 0;
    if (lane == 0) {
        v += prev.c0;
        carry = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
    } else if (lane == 1) {
        v += prev.c1;
        carry = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
    }
    if (__any_sync(0xFFFFFFFFu, carry != 0)) {
        do {
            if (lane == 31 && carry != 0) atomicExch(sticky_failed, 1);
            const int32_t inc = __shfl_up_sync(0xFFFFFFFFu, carry, 1);
            carry = 0;
            if (lane >= 1 && inc != 0) {
                v += static_cast<int64_t>(inc);
                carry = cf_norm_step1(v, sb, dp.min_d, dp.max_d);
            }
        } while (__any_sync(0xFFFFFFFFu, carry != 0));
    }
}

__device__ __forceinline__ CarryHead32 cf_load_prev_head(
    const CarryHead32* __restrict__ heads, int col_blk, int num_col_blks, int row, int Q) {
    const bool is_col0 = (col_blk == 0);
    const int prev_cb = is_col0 ? (num_col_blks - 1) : (col_blk - 1);
    const int prev_row = is_col0 ? ((row + Q - 1) & (Q - 1)) : row;
    CarryHead32 h = heads[prev_cb * Q + prev_row];
    if (is_col0 && row == 0) { h.c0 = -h.c0; h.c1 = -h.c1; }
    return h;
}

// ==================== FAMILY A: G == 4 PARALLEL-PLANE (n=15 t11 & n=16 t12 HERO PATH!) ====================
// Block = ModCount * 32 threads (128t = 4 warps for 4p -> ALL 4 SMSPs ACTIVE!).
// SMEM union: 8 KB (sm_u[16][ModCount][32] <-> sm_v[16][32]), 0 bank conflicts!
template<typename Tr>
__device__ __forceinline__ void cf_outer16_dit_to_smem(
    const uint32_t* __restrict__ a, const uint32_t* __restrict__ wi,
    const uint2* __restrict__ out_tw,
    int col, int unit_log, int pl, int mod_count, int c, uint32_t* __restrict__ sm_u) {
    constexpr uint32_t P = Tr::P;
    const int unit = 1 << unit_log;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[col + t * unit];
    apply_r16_tw_mont<Tr, true>(x, __ldg(&wi[col]));
#if GFPS_OPT_SCALE_ABSORB
    dft16_dit_s<Tr, true>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        sm_u[((t * mod_count + pl) << 5) + c] = red_p<P>(shoup2_lazy<P>(x[t], __ldg(&out_tw[t])));
    }
#else
    (void)out_tw;
    dft16_dit_s<Tr>(x);
    sm_u[((0 * mod_count + pl) << 5) + c] = red_p<P>(x[0]);
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        sm_u[((t * mod_count + pl) << 5) + c] = red_p<P>(shoup_lazy<P>(x[t], Tr::w32i(t), Tr::w32i_s(t)));
    }
#endif
}

template<typename Tr, int ModCount, int Plane>
__device__ __forceinline__ void cf_outer16_dif_from_smem(
    const int64_t* __restrict__ sm_v, uint32_t* __restrict__ a, const uint32_t* __restrict__ wf,
    int col, int unit_log, int c) {
    constexpr uint32_t P = Tr::P;
    const int unit = 1 << unit_log;
    uint32_t x[16];
    x[0] = cf_i64_to_mod<ModCount, Plane, true>(sm_v[c]);
    #pragma unroll
    for (int t = 1; t < 16; ++t) {
        x[t] = shoup_lazy<P>(cf_i64_to_mod<ModCount, Plane, true>(sm_v[(t << 5) + c]), Tr::w32(t), Tr::w32_s(t));
    }
    dft16_dif_s<Tr>(x);
    apply_r16_tw_mont<Tr, true>(x, __ldg(&wf[col]));
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[col + t * unit] = x[t];
}

// 3-Pass Universal Pass 2 (G == 4, Parallel-Plane): 4 warps = 4 planes DIT -> 4 warps = 4 rows/warp CRT+carry -> (r0, r1) + heads!
template<int ModCount, bool Dup, bool QFits64>
__global__ __launch_bounds__(ModCount * 32, 4) void gfps_outer16_dit_crt_carry_inplace_kernel(
    PlanePtrs r, ConstPtrs wi, ConstTw2 out_tw, int unit_log, FastDivParams dp, CarryHead32* __restrict__ heads) {
    __shared__ uint32_t sm_u[16 * ModCount * 32];
    __shared__ CarryHead32 sh_heads[16];
    const int tid = threadIdx.x;
    const int c = tid & 31, w = tid >> 5;
    const int col_blk = blockIdx.x;
    const int col = (col_blk << 5) + c;
    const int unit = 1 << unit_log;

    // Phase 1: ALL ModCount planes execute outer_dit<16> IN PARALLEL (1 warp per plane!)
    if (w == 0) cf_outer16_dit_to_smem<GfpsPrime<0>>(r.r[0], wi.p[0], out_tw.p[0], col, unit_log, 0, ModCount, c, sm_u);
    else if (w == 1) cf_outer16_dit_to_smem<GfpsPrime<1>>(r.r[1], wi.p[1], out_tw.p[1], col, unit_log, 1, ModCount, c, sm_u);
    else if constexpr (ModCount >= 3) {
        if (w == 2) cf_outer16_dit_to_smem<GfpsPrime<2>>(r.r[2], wi.p[2], out_tw.p[2], col, unit_log, 2, ModCount, c, sm_u);
        else if constexpr (ModCount == 4) {
            cf_outer16_dit_to_smem<GfpsPrime<3>>(r.r[3], wi.p[3], out_tw.p[3], col, unit_log, 3, ModCount, c, sm_u);
        }
    }
    __syncthreads();

    // Phase 2: ALL ModCount warps split 16 rows IN PARALLEL (only 4 rows/warp for 4p!), ROLLED (#pragma unroll 1) -> 0 code bloat!
    #pragma unroll 1
    for (int t = w; t < 16; t += ModCount) {
        const int base_u = (t * ModCount) << 5;
        const uint32_t u0 = sm_u[base_u + c];
        const uint32_t u1 = sm_u[base_u + 32 + c];
        const uint32_t u2 = (ModCount >= 3) ? sm_u[base_u + 64 + c] : 0u;
        const uint32_t u3 = (ModCount == 4) ? sm_u[base_u + 96 + c] : 0u;
        int64_t d0 = 0, q1 = 0, v = 0;
        int32_t q2 = 0;
        cf_crt_split<ModCount, Dup, QFits64>(u0, u1, u2, u3, dp, d0, q1, q2);
        CarryHead32 h31{};
        cf_warp_carry32(c, d0, q1, q2, dp, v, h31);
        if (c == 31) sh_heads[t] = h31;
        const int idx = col + t * unit;
        const uint64_t vu = static_cast<uint64_t>(v);
        r.r[0][idx] = static_cast<uint32_t>(vu);
        r.r[1][idx] = static_cast<uint32_t>(vu >> 32);
    }
    __syncthreads();
    if (tid < 16) heads[col_blk * 16 + tid] = sh_heads[tid];
}

// 3-Pass Universal Pass 3 (G == 4, Parallel-Plane): 4 warps patch -> sm_v -> 4 warps = 4 planes DIF IN PARALLEL!
template<int ModCount>
__global__ __launch_bounds__(ModCount * 32, 4) void gfps_outer16_patch_rns_dif_kernel(
    PlanePtrs r, ConstPtrs wf, int unit_log, FastDivParams dp,
    const CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    __shared__ int64_t sm_v[16 * 32]; // 4 KB
    __shared__ CarryHead32 sh_prev[16];
    const int tid = threadIdx.x;
    const int c = tid & 31, w = tid >> 5;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;
    const int unit = 1 << unit_log;

    if (tid < 16) sh_prev[tid] = cf_load_prev_head(heads, col_blk, num_col_blks, tid, 16);
    __syncthreads();

    #pragma unroll 1
    for (int t = w; t < 16; t += ModCount) {
        const int idx = col + t * unit;
        const uint64_t vu = static_cast<uint64_t>(r.r[0][idx]) | (static_cast<uint64_t>(r.r[1][idx]) << 32);
        int64_t v = static_cast<int64_t>(vu);
        cf_warp_patch32(c, v, sh_prev[t], dp, sticky_failed);
        sm_v[(t << 5) + c] = v;
    }
    __syncthreads();

    if (w == 0) cf_outer16_dif_from_smem<GfpsPrime<0>, ModCount, 0>(sm_v, r.r[0], wf.p[0], col, unit_log, c);
    else if (w == 1) cf_outer16_dif_from_smem<GfpsPrime<1>, ModCount, 1>(sm_v, r.r[1], wf.p[1], col, unit_log, c);
    else if constexpr (ModCount >= 3) {
        if (w == 2) cf_outer16_dif_from_smem<GfpsPrime<2>, ModCount, 2>(sm_v, r.r[2], wf.p[2], col, unit_log, c);
        else if constexpr (ModCount == 4) {
            cf_outer16_dif_from_smem<GfpsPrime<3>, ModCount, 3>(sm_v, r.r[3], wf.p[3], col, unit_log, c);
        }
    }
}

template<int ModCount>
__global__ __launch_bounds__(ModCount * 32, 4) void gfps_outer16_patch_rns_only_kernel(
    PlanePtrs r, int unit_log, FastDivParams dp,
    const CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    __shared__ CarryHead32 sh_prev[16];
    const int tid = threadIdx.x;
    const int c = tid & 31, w = tid >> 5;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;
    const int unit = 1 << unit_log;

    if (tid < 16) sh_prev[tid] = cf_load_prev_head(heads, col_blk, num_col_blks, tid, 16);
    __syncthreads();

    #pragma unroll 1
    for (int t = w; t < 16; t += ModCount) {
        const int idx = col + t * unit;
        const uint64_t vu = static_cast<uint64_t>(r.r[0][idx]) | (static_cast<uint64_t>(r.r[1][idx]) << 32);
        int64_t v = static_cast<int64_t>(vu);
        cf_warp_patch32(c, v, sh_prev[t], dp, sticky_failed);
        r.r[0][idx] = cf_i64_to_mod<ModCount, 0, false>(v);
        r.r[1][idx] = cf_i64_to_mod<ModCount, 1, false>(v);
        if constexpr (ModCount >= 3) r.r[2][idx] = cf_i64_to_mod<ModCount, 2, false>(v);
        if constexpr (ModCount == 4) r.r[3][idx] = cf_i64_to_mod<ModCount, 3, false>(v);
    }
}

// 2-PASS COOPERATIVE PARALLEL-PLANE (G == 4): 0 stack spills (separate sm_u + sm_v = 12 KB SMEM)!
template<int ModCount, bool Dup, bool QFits64>
__global__ __launch_bounds__(ModCount * 32, 4) void gfps_outer16_coop_fused_kernel(
    PlanePtrs r, ConstPtrs wi, ConstTw2 out_tw, ConstPtrs wf, int unit_log, FastDivParams dp,
    CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    __shared__ uint32_t sm_u[16 * ModCount * 32]; // 8 KB (4p)
    __shared__ int64_t  sm_v[16 * 32];            // 4 KB
    __shared__ CarryHead32 sh_heads[16];
    const int tid = threadIdx.x;
    const int c = tid & 31, w = tid >> 5;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;

    if (w == 0) cf_outer16_dit_to_smem<GfpsPrime<0>>(r.r[0], wi.p[0], out_tw.p[0], col, unit_log, 0, ModCount, c, sm_u);
    else if (w == 1) cf_outer16_dit_to_smem<GfpsPrime<1>>(r.r[1], wi.p[1], out_tw.p[1], col, unit_log, 1, ModCount, c, sm_u);
    else if constexpr (ModCount >= 3) {
        if (w == 2) cf_outer16_dit_to_smem<GfpsPrime<2>>(r.r[2], wi.p[2], out_tw.p[2], col, unit_log, 2, ModCount, c, sm_u);
        else if constexpr (ModCount == 4) {
            cf_outer16_dit_to_smem<GfpsPrime<3>>(r.r[3], wi.p[3], out_tw.p[3], col, unit_log, 3, ModCount, c, sm_u);
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int t = w; t < 16; t += ModCount) {
        const int base_u = (t * ModCount) << 5;
        const uint32_t u0 = sm_u[base_u + c];
        const uint32_t u1 = sm_u[base_u + 32 + c];
        const uint32_t u2 = (ModCount >= 3) ? sm_u[base_u + 64 + c] : 0u;
        const uint32_t u3 = (ModCount == 4) ? sm_u[base_u + 96 + c] : 0u;
        int64_t d0 = 0, q1 = 0, v = 0;
        int32_t q2 = 0;
        cf_crt_split<ModCount, Dup, QFits64>(u0, u1, u2, u3, dp, d0, q1, q2);
        CarryHead32 h31{};
        cf_warp_carry32(c, d0, q1, q2, dp, v, h31);
        if (c == 31) sh_heads[t] = h31;
        sm_v[(t << 5) + c] = v;
    }
    __syncthreads();
    if (tid < 16) heads[col_blk * 16 + tid] = sh_heads[tid];

    cg::this_grid().sync();

    if (tid < 16) sh_heads[tid] = cf_load_prev_head(heads, col_blk, num_col_blks, tid, 16);
    __syncthreads();

    #pragma unroll 1
    for (int t = w; t < 16; t += ModCount) {
        int64_t v = sm_v[(t << 5) + c];
        cf_warp_patch32(c, v, sh_heads[t], dp, sticky_failed);
        sm_v[(t << 5) + c] = v;
    }
    __syncthreads();

    if (w == 0) cf_outer16_dif_from_smem<GfpsPrime<0>, ModCount, 0>(sm_v, r.r[0], wf.p[0], col, unit_log, c);
    else if (w == 1) cf_outer16_dif_from_smem<GfpsPrime<1>, ModCount, 1>(sm_v, r.r[1], wf.p[1], col, unit_log, c);
    else if constexpr (ModCount >= 3) {
        if (w == 2) cf_outer16_dif_from_smem<GfpsPrime<2>, ModCount, 2>(sm_v, r.r[2], wf.p[2], col, unit_log, c);
        else if constexpr (ModCount == 4) {
            cf_outer16_dif_from_smem<GfpsPrime<3>, ModCount, 3>(sm_v, r.r[3], wf.p[3], col, unit_log, c);
        }
    }
}

// ==================== FAMILY B1: G in {5, 6} PARALLEL-PLANE (n=17 & n=18 HERO PATH!) ====================
// G=5 (Q=32, RL=2): ModCount*64 threads (256t for 4p), 16 KB SMEM union -> ALL 4 planes IN PARALLEL!
// G=6 (Q=64, RL=4): ModCount*128 threads (512t for 4p), 32 KB SMEM union -> ALL 4 planes IN PARALLEL!
template<typename Tr, int G>
__device__ __forceinline__ void cf_top_par_dit_to_regs(
    const uint32_t* __restrict__ a, const uint2* __restrict__ psi_qi, const uint2* __restrict__ tw_qi,
    const uint32_t* __restrict__ col_psii, int tile_log, int col, int c, int tt,
    uint32_t* __restrict__ smt_pl, uint32_t out[16]) {
    constexpr uint32_t P = Tr::P;
    constexpr int Q = 1 << G, RL = Q >> 4;
    const int rbase = tt << 4;
    uint32_t x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = a[((rbase + i) << tile_log) + col];
    apply_fused_col_tw_mont<Tr, G>(x, __ldg(&col_psii[col]), tt);
    if constexpr (RL == 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) dft4_dit_s<Tr>(x + 4 * k);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dft2_s<Tr>(x + 2 * k);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) smt_pl[((rbase + i) << 5) + c] = x[i];
    __syncthreads();

    x[0] = smt_pl[(tt << 5) + c];
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
        const int row = tt + r * RL;
        x[r] = shoup2_lazy<P>(smt_pl[(row << 5) + c], __ldg(&tw_qi[(r - 1) * RL + tt]));
    }
#if GFPS_OPT_SCALE_ABSORB
    dft16_dit_s<Tr, true>(x);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        out[r] = red_p<P>(shoup2_lazy<P>(x[r], __ldg(&psi_qi[row])));
    }
#else
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        uint32_t val = x[r];
        if (row > 0) val = shoup2_lazy<P>(val, __ldg(&psi_qi[row]));
        out[r] = red_p<P>(val);
    }
#endif
}

template<typename Tr, int ModCount, int Plane, int G>
__device__ __forceinline__ void cf_top_par_dif_from_smem(
    const int64_t* __restrict__ sm_v, uint32_t* __restrict__ a,
    const uint2* __restrict__ psi_q, const uint2* __restrict__ tw_q,
    const uint32_t* __restrict__ col_psi, int tile_log, int col, int c, int tt,
    uint32_t* __restrict__ smt_pl) {
    constexpr uint32_t P = Tr::P;
    constexpr int Q = 1 << G, RL = Q >> 4;
    uint32_t x[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        uint32_t val = cf_i64_to_mod<ModCount, Plane, true>(sm_v[(row << 5) + c]);
        if (row > 0) val = shoup2_lazy<P>(val, __ldg(&psi_q[row]));
        x[r] = val;
    }
    __syncthreads(); // done reading sm_v before overwriting smt union!
    dft16_dif_s<Tr, true>(x);
    smt_pl[(tt << 5) + c] = x[0];
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
        const int row = tt + r * RL;
        smt_pl[(row << 5) + c] = shoup2_lazy<P>(x[r], __ldg(&tw_q[(r - 1) * RL + tt]));
    }
    __syncthreads();

    const int rbase = tt << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = smt_pl[((rbase + i) << 5) + c];
    if constexpr (RL == 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) dft4_dif_s<Tr>(x + 4 * k);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dft2_s<Tr>(x + 2 * k);
    }
    apply_fused_col_tw_mont<Tr, G>(x, __ldg(&col_psi[col]), tt);
    #pragma unroll
    for (int i = 0; i < 16; ++i) a[((rbase + i) << tile_log) + col] = x[i];
}

template<int ModCount, int G, bool Dup, bool QFits64>
__global__ __launch_bounds__(ModCount * (1 << (G - 4)) * 32, (G == 5) ? 2 : 1) void gfps_top_par_dit_crt_carry_inplace_kernel(
    PlanePtrs r, ConstTw2 psi_qi, ConstTw2 tw_qi, ConstPtrs col_psii,
    int tile_log, FastDivParams dp, CarryHead32* __restrict__ heads) {
    constexpr int Q = 1 << G, RL = Q >> 4;
    constexpr int NWARPS = ModCount * RL;
    __shared__ uint32_t sm_buf[ModCount * Q * 32]; // 16 KB (G=5 4p), 32 KB (G=6 4p)
    __shared__ CarryHead32 sh_heads[Q];

    const int tid = threadIdx.x;
    const int c = tid & 31, warp = tid >> 5;
    const int pl = warp / RL, tt = warp % RL;
    const int col_blk = blockIdx.x;
    const int col = (col_blk << 5) + c;
    uint32_t* smt_pl = sm_buf + pl * (Q * 32);

    uint32_t out[16];
    if (pl == 0) cf_top_par_dit_to_regs<GfpsPrime<0>, G>(r.r[0], psi_qi.p[0], tw_qi.p[0], col_psii.p[0], tile_log, col, c, tt, smt_pl, out);
    else if (pl == 1) cf_top_par_dit_to_regs<GfpsPrime<1>, G>(r.r[1], psi_qi.p[1], tw_qi.p[1], col_psii.p[1], tile_log, col, c, tt, smt_pl, out);
    else if constexpr (ModCount >= 3) {
        if (pl == 2) cf_top_par_dit_to_regs<GfpsPrime<2>, G>(r.r[2], psi_qi.p[2], tw_qi.p[2], col_psii.p[2], tile_log, col, c, tt, smt_pl, out);
        else if constexpr (ModCount == 4) {
            cf_top_par_dit_to_regs<GfpsPrime<3>, G>(r.r[3], psi_qi.p[3], tw_qi.p[3], col_psii.p[3], tile_log, col, c, tt, smt_pl, out);
        }
    }
    __syncthreads();
    // Transpose plane-major smt -> row-major sm_u[row][pl][c] in the same buffer
    #pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        const int row = tt + rr * RL;
        sm_buf[((row * ModCount + pl) << 5) + c] = out[rr];
    }
    __syncthreads();

    #pragma unroll 1
    for (int row = warp; row < Q; row += NWARPS) {
        const int base_u = (row * ModCount) << 5;
        const uint32_t u0 = sm_buf[base_u + c];
        const uint32_t u1 = sm_buf[base_u + 32 + c];
        const uint32_t u2 = (ModCount >= 3) ? sm_buf[base_u + 64 + c] : 0u;
        const uint32_t u3 = (ModCount == 4) ? sm_buf[base_u + 96 + c] : 0u;
        int64_t d0 = 0, q1 = 0, v = 0;
        int32_t q2 = 0;
        cf_crt_split<ModCount, Dup, QFits64>(u0, u1, u2, u3, dp, d0, q1, q2);
        CarryHead32 h31{};
        cf_warp_carry32(c, d0, q1, q2, dp, v, h31);
        if (c == 31) sh_heads[row] = h31;
        const int idx = (row << tile_log) + col;
        const uint64_t vu = static_cast<uint64_t>(v);
        r.r[0][idx] = static_cast<uint32_t>(vu);
        r.r[1][idx] = static_cast<uint32_t>(vu >> 32);
    }
    __syncthreads();
    for (int row = tid; row < Q; row += blockDim.x) heads[col_blk * Q + row] = sh_heads[row];
}

template<int ModCount, int G>
__global__ __launch_bounds__(ModCount * (1 << (G - 4)) * 32, (G == 5) ? 2 : 1) void gfps_top_par_patch_rns_dif_kernel(
    PlanePtrs r, ConstTw2 psi_q, ConstTw2 tw_q, ConstPtrs col_psi,
    int tile_log, FastDivParams dp, const CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    constexpr int Q = 1 << G, RL = Q >> 4;
    constexpr int NWARPS = ModCount * RL;
    __shared__ union {
        uint32_t u[ModCount * Q * 32];
        int64_t  v[Q * 32];
    } sm;
    __shared__ CarryHead32 sh_prev[Q];

    const int tid = threadIdx.x;
    const int c = tid & 31, warp = tid >> 5;
    const int pl = warp / RL, tt = warp % RL;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;

    for (int row = tid; row < Q; row += blockDim.x) {
        sh_prev[row] = cf_load_prev_head(heads, col_blk, num_col_blks, row, Q);
    }
    __syncthreads();

    #pragma unroll 1
    for (int row = warp; row < Q; row += NWARPS) {
        const int idx = (row << tile_log) + col;
        const uint64_t vu = static_cast<uint64_t>(r.r[0][idx]) | (static_cast<uint64_t>(r.r[1][idx]) << 32);
        int64_t v = static_cast<int64_t>(vu);
        cf_warp_patch32(c, v, sh_prev[row], dp, sticky_failed);
        sm.v[(row << 5) + c] = v;
    }
    __syncthreads();

    uint32_t* smt_pl = sm.u + pl * (Q * 32);
    if (pl == 0) cf_top_par_dif_from_smem<GfpsPrime<0>, ModCount, 0, G>(sm.v, r.r[0], psi_q.p[0], tw_q.p[0], col_psi.p[0], tile_log, col, c, tt, smt_pl);
    else if (pl == 1) cf_top_par_dif_from_smem<GfpsPrime<1>, ModCount, 1, G>(sm.v, r.r[1], psi_q.p[1], tw_q.p[1], col_psi.p[1], tile_log, col, c, tt, smt_pl);
    else if constexpr (ModCount >= 3) {
        if (pl == 2) cf_top_par_dif_from_smem<GfpsPrime<2>, ModCount, 2, G>(sm.v, r.r[2], psi_q.p[2], tw_q.p[2], col_psi.p[2], tile_log, col, c, tt, smt_pl);
        else if constexpr (ModCount == 4) {
            cf_top_par_dif_from_smem<GfpsPrime<3>, ModCount, 3, G>(sm.v, r.r[3], psi_q.p[3], tw_q.p[3], col_psi.p[3], tile_log, col, c, tt, smt_pl);
        }
    }
}

template<int ModCount, int G, bool Dup, bool QFits64>
__global__ __launch_bounds__(ModCount * (1 << (G - 4)) * 32, 1) void gfps_top_par_coop_fused_kernel(
    PlanePtrs r,
    ConstTw2 psi_qi, ConstTw2 tw_qi, ConstPtrs col_psii,
    ConstTw2 psi_q, ConstTw2 tw_q, ConstPtrs col_psi,
    int tile_log, FastDivParams dp,
    CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    constexpr int Q = 1 << G, RL = Q >> 4;
    constexpr int NWARPS = ModCount * RL;
    __shared__ uint32_t sm_u[ModCount * Q * 32]; // 16 KB (G=5 4p), 32 KB (G=6 4p)
    __shared__ int64_t  sm_v[Q * 32];            // 8 KB (G=5), 16 KB (G=6) -> total <= 48 KB exact, 0 spills!

    const int tid = threadIdx.x;
    const int c = tid & 31, warp = tid >> 5;
    const int pl = warp / RL, tt = warp % RL;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;
    uint32_t* smt_pl = sm_u + pl * (Q * 32);

    uint32_t out[16];
    if (pl == 0) cf_top_par_dit_to_regs<GfpsPrime<0>, G>(r.r[0], psi_qi.p[0], tw_qi.p[0], col_psii.p[0], tile_log, col, c, tt, smt_pl, out);
    else if (pl == 1) cf_top_par_dit_to_regs<GfpsPrime<1>, G>(r.r[1], psi_qi.p[1], tw_qi.p[1], col_psii.p[1], tile_log, col, c, tt, smt_pl, out);
    else if constexpr (ModCount >= 3) {
        if (pl == 2) cf_top_par_dit_to_regs<GfpsPrime<2>, G>(r.r[2], psi_qi.p[2], tw_qi.p[2], col_psii.p[2], tile_log, col, c, tt, smt_pl, out);
        else if constexpr (ModCount == 4) {
            cf_top_par_dit_to_regs<GfpsPrime<3>, G>(r.r[3], psi_qi.p[3], tw_qi.p[3], col_psii.p[3], tile_log, col, c, tt, smt_pl, out);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        const int row = tt + rr * RL;
        sm_u[((row * ModCount + pl) << 5) + c] = out[rr];
    }
    __syncthreads();

    #pragma unroll 1
    for (int row = warp; row < Q; row += NWARPS) {
        const int base_u = (row * ModCount) << 5;
        const uint32_t u0 = sm_u[base_u + c];
        const uint32_t u1 = sm_u[base_u + 32 + c];
        const uint32_t u2 = (ModCount >= 3) ? sm_u[base_u + 64 + c] : 0u;
        const uint32_t u3 = (ModCount == 4) ? sm_u[base_u + 96 + c] : 0u;
        int64_t d0 = 0, q1 = 0, v = 0;
        int32_t q2 = 0;
        cf_crt_split<ModCount, Dup, QFits64>(u0, u1, u2, u3, dp, d0, q1, q2);
        CarryHead32 h31{};
        cf_warp_carry32(c, d0, q1, q2, dp, v, h31);
        if (c == 31) heads[col_blk * Q + row] = h31;
        sm_v[(row << 5) + c] = v;
    }

    cg::this_grid().sync();

    CarryHead32* sh_prev = reinterpret_cast<CarryHead32*>(sm_u);
    for (int row = tid; row < Q; row += blockDim.x) {
        sh_prev[row] = cf_load_prev_head(heads, col_blk, num_col_blks, row, Q);
    }
    __syncthreads();

    #pragma unroll 1
    for (int row = warp; row < Q; row += NWARPS) {
        int64_t v = sm_v[(row << 5) + c];
        cf_warp_patch32(c, v, sh_prev[row], dp, sticky_failed);
        sm_v[(row << 5) + c] = v;
    }
    __syncthreads();

    if (pl == 0) cf_top_par_dif_from_smem<GfpsPrime<0>, ModCount, 0, G>(sm_v, r.r[0], psi_q.p[0], tw_q.p[0], col_psi.p[0], tile_log, col, c, tt, smt_pl);
    else if (pl == 1) cf_top_par_dif_from_smem<GfpsPrime<1>, ModCount, 1, G>(sm_v, r.r[1], psi_q.p[1], tw_q.p[1], col_psi.p[1], tile_log, col, c, tt, smt_pl);
    else if constexpr (ModCount >= 3) {
        if (pl == 2) cf_top_par_dif_from_smem<GfpsPrime<2>, ModCount, 2, G>(sm_v, r.r[2], psi_q.p[2], tw_q.p[2], col_psi.p[2], tile_log, col, c, tt, smt_pl);
        else if constexpr (ModCount == 4) {
            cf_top_par_dif_from_smem<GfpsPrime<3>, ModCount, 3, G>(sm_v, r.r[3], psi_q.p[3], tw_q.p[3], col_psi.p[3], tile_log, col, c, tt, smt_pl);
        }
    }
}

// ==================== BATCH-EXIT PATCH+RNS FOR G in {5, 6} ====================
template<int ModCount, int G>
__global__ __launch_bounds__((1 << (G - 4)) * 32, 1) void gfps_top_patch_rns_only_kernel(
    PlanePtrs r, int tile_log, FastDivParams dp,
    const CarryHead32* __restrict__ heads, int* __restrict__ sticky_failed) {
    __shared__ CarryHead32 sh_prev[1 << G];
    constexpr int Q = 1 << G, RL = Q >> 4;
    const int t = threadIdx.x, c = t & 31, tt = t >> 5;
    const int col_blk = blockIdx.x;
    const int num_col_blks = gridDim.x;
    const int col = (col_blk << 5) + c;

    for (int row = t; row < Q; row += blockDim.x) {
        sh_prev[row] = cf_load_prev_head(heads, col_blk, num_col_blks, row, Q);
    }
    __syncthreads();

    #pragma unroll 1
    for (int rr = 0; rr < 16; ++rr) {
        const int row = tt + rr * RL;
        const int idx = (row << tile_log) + col;
        int64_t v = static_cast<int64_t>(static_cast<uint64_t>(r.r[0][idx]) | (static_cast<uint64_t>(r.r[1][idx]) << 32));
        cf_warp_patch32(c, v, sh_prev[row], dp, sticky_failed);
        r.r[0][idx] = cf_i64_to_mod<ModCount, 0, false>(v);
        r.r[1][idx] = cf_i64_to_mod<ModCount, 1, false>(v);
        if constexpr (ModCount >= 3) r.r[2][idx] = cf_i64_to_mod<ModCount, 2, false>(v);
        if constexpr (ModCount == 4) r.r[3][idx] = cf_i64_to_mod<ModCount, 3, false>(v);
    }
}

// ==================== DISPATCH HELPERS FOR FastNegacyclicNtt ====================
template<int ModCount, bool Dup, bool QFits64>
inline void launch_coop_fused_dispatch(
    const FastNegacyclicNtt& ntt, PlanePtrs r, const FastDivParams& dp,
    CarryHead32* heads, int* sticky_failed, cudaStream_t stream) {
    const int num_col_blks = (1 << ntt.tile_log) >> 5;
    const dim3 grid(num_col_blks, 1, 1);
    if (ntt.top_fuse_G == 0) {
        const dim3 block(ModCount * 32, 1, 1);
        ConstPtrs wi = ntt.stages[0].wi, wf = ntt.stages[0].wf;
        ConstTw2 otw = ntt.outer_out_tw_i;
        int ulog = ntt.stages[0].unit_log;
        FastDivParams dp_arg = dp;
        void* args[] = {&r, &wi, &otw, &wf, &ulog, &dp_arg, &heads, &sticky_failed};
        ck(cudaLaunchCooperativeKernel(
               reinterpret_cast<void*>(gfps_outer16_coop_fused_kernel<ModCount, Dup, QFits64>),
               grid, block, args, 0, stream),
           "launch outer16 coop fused");
    } else {
        int tlog = ntt.tile_log;
        ConstTw2 pqi = ntt.top_psi_i, tqi = ntt.top_tw_i, pq = ntt.top_psi_f, tq = ntt.top_tw_f;
        ConstPtrs cpi = ntt.top_col_i, cp = ntt.top_col_f;
        FastDivParams dp_arg = dp;
        void* args[] = {&r, &pqi, &tqi, &cpi, &pq, &tq, &cp, &tlog, &dp_arg, &heads, &sticky_failed};
        if (ntt.top_fuse_G == 5)
            ck(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(gfps_top_par_coop_fused_kernel<ModCount, 5, Dup, QFits64>), grid, dim3(ModCount * 64), args, 0, stream), "launch top5 par coop");
        else
            ck(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(gfps_top_par_coop_fused_kernel<ModCount, 6, Dup, QFits64>), grid, dim3(ModCount * 128), args, 0, stream), "launch top6 par coop");
    }
}

template<int ModCount, bool Dup, bool QFits64>
inline void launch_3pass_dit_carry_dispatch(
    const FastNegacyclicNtt& ntt, PlanePtrs r, const FastDivParams& dp,
    CarryHead32* heads, cudaStream_t stream) {
    const int num_col_blks = (1 << ntt.tile_log) >> 5;
    if (ntt.top_fuse_G == 0) {
        gfps_outer16_dit_crt_carry_inplace_kernel<ModCount, Dup, QFits64><<<num_col_blks, ModCount * 32, 0, stream>>>(
            r, ntt.stages[0].wi, ntt.outer_out_tw_i, ntt.stages[0].unit_log, dp, heads);
    } else if (ntt.top_fuse_G == 5) {
        gfps_top_par_dit_crt_carry_inplace_kernel<ModCount, 5, Dup, QFits64><<<num_col_blks, ModCount * 64, 0, stream>>>(
            r, ntt.top_psi_i, ntt.top_tw_i, ntt.top_col_i, ntt.tile_log, dp, heads);
    } else {
        gfps_top_par_dit_crt_carry_inplace_kernel<ModCount, 6, Dup, QFits64><<<num_col_blks, ModCount * 128, 0, stream>>>(
            r, ntt.top_psi_i, ntt.top_tw_i, ntt.top_col_i, ntt.tile_log, dp, heads);
    }
    ck(cudaGetLastError(), "launch 3-pass dit+crt+carry");
}

template<int ModCount>
inline void launch_3pass_patch_dif_dispatch(
    const FastNegacyclicNtt& ntt, PlanePtrs r, const FastDivParams& dp,
    const CarryHead32* heads, int* sticky_failed, cudaStream_t stream) {
    const int num_col_blks = (1 << ntt.tile_log) >> 5;
    if (ntt.top_fuse_G == 0) {
        gfps_outer16_patch_rns_dif_kernel<ModCount><<<num_col_blks, ModCount * 32, 0, stream>>>(
            r, ntt.stages[0].wf, ntt.stages[0].unit_log, dp, heads, sticky_failed);
    } else if (ntt.top_fuse_G == 5) {
        gfps_top_par_patch_rns_dif_kernel<ModCount, 5><<<num_col_blks, ModCount * 64, 0, stream>>>(
            r, ntt.top_psi_f, ntt.top_tw_f, ntt.top_col_f, ntt.tile_log, dp, heads, sticky_failed);
    } else {
        gfps_top_par_patch_rns_dif_kernel<ModCount, 6><<<num_col_blks, ModCount * 128, 0, stream>>>(
            r, ntt.top_psi_f, ntt.top_tw_f, ntt.top_col_f, ntt.tile_log, dp, heads, sticky_failed);
    }
    ck(cudaGetLastError(), "launch 3-pass patch+rns+dif");
}

template<int ModCount>
inline void launch_patch_rns_only_dispatch(
    const FastNegacyclicNtt& ntt, PlanePtrs r, const FastDivParams& dp,
    const CarryHead32* heads, int* sticky_failed, cudaStream_t stream) {
    const int num_col_blks = (1 << ntt.tile_log) >> 5;
    if (ntt.top_fuse_G == 0) {
        gfps_outer16_patch_rns_only_kernel<ModCount><<<num_col_blks, ModCount * 32, 0, stream>>>(
            r, ntt.stages[0].unit_log, dp, heads, sticky_failed);
    } else if (ntt.top_fuse_G == 5) {
        gfps_top_patch_rns_only_kernel<ModCount, 5><<<num_col_blks, 64, 0, stream>>>(
            r, ntt.tile_log, dp, heads, sticky_failed);
    } else {
        gfps_top_patch_rns_only_kernel<ModCount, 6><<<num_col_blks, 128, 0, stream>>>(
            r, ntt.tile_log, dp, heads, sticky_failed);
    }
    ck(cudaGetLastError(), "launch batch-exit patch+rns only");
}

template<int ModCount, bool QFits64>
inline bool can_launch_coop_fused(const FastNegacyclicNtt& ntt, int sm_count) {
    if (ntt.top_fuse_G >= 7) return false;
    const int num_col_blks = (1 << ntt.tile_log) >> 5;
    int max_blk = 0;
    cudaError_t err = cudaSuccess;
    if (ntt.top_fuse_G == 0) {
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blk, gfps_outer16_coop_fused_kernel<ModCount, false, QFits64>, ModCount * 32, 0);
    } else if (ntt.top_fuse_G == 5) {
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blk, gfps_top_par_coop_fused_kernel<ModCount, 5, false, QFits64>, ModCount * 64, 0);
    } else {
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blk, gfps_top_par_coop_fused_kernel<ModCount, 6, false, QFits64>, ModCount * 128, 0);
    }
    return (err == cudaSuccess) && (max_blk * sm_count >= num_col_blks);
}

} // namespace gfps_fused
