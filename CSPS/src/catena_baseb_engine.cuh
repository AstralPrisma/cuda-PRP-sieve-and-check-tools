// SPDX-License-Identifier: GPL-2.0-or-later
// Catena Siderum Base-B 1.0-Conv 3-Prime Linear-Folding NTT Engine (CSPS 2.0)
// Exploits exact Catena(x, terms=2, step=d) + c identity:
//   N = K * B^n + c,  B = x*(x+d),  K = (x+d)^d,  n = x+1,  M = n+d  ==>  B^M === -c * x^d (mod N)
// 1.0-Conv with 3 NTT primes < 2^30 (P0=943718401, P1=975175681, P2=880803841; P0*P1*P2/2 = 4.053e26):
//   - 5 kernels/bit instead of 15 (3x fewer kernel barriers!)
//   - 2.1x-3.3x fewer NTT point-transforms than 2.5-Conv Montgomery!
//   - Single static 64-bit CUDA Graph with device-side d_exp_msb bit lookup!
//   - 100% compatible with CSPS0001 15-bit Montgomery checkpoints.
#pragma once
#include "fast_montgomery_core.cuh"
#ifdef CSPS_USE_GMP
#include "catena_host_gmp.hpp"
#endif

#ifndef CSPS_OPT_BASEB_FUSED_UNPACK
#define CSPS_OPT_BASEB_FUSED_UNPACK 1
#endif
#ifndef CSPS_OPT_BASEB_CB128
#define CSPS_OPT_BASEB_CB128 1
#endif

namespace catena_baseb {
using boost::multiprecision::cpp_int;
using namespace fast_redc;
using namespace fast_redc::fast_detail;

static constexpr uint64_t kP0P1_u64 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1);
static constexpr uint64_t kInvP2_64 = static_cast<uint64_t>((~0ULL) / kP2); // floor(2^64 / 880803841)
static constexpr uint32_t kInvP0P1_P2 = 293601411u;
static constexpr uint32_t kInvP0P1_P2_S = static_cast<uint32_t>((static_cast<uint64_t>(kInvP0P1_P2) << 32) / kP2);

// Precomputed Granlund-Montgomery 2-by-1 division constants for constant 64-bit divisor B
struct BaseBDiv {
    uint64_t B;
    uint64_t B_norm;
    uint64_t v_inv;
    int lz;
    int64_t max_d; //  B / 2
    int64_t min_d; //  max_d - B + 1
};

inline BaseBDiv make_baseb_div(uint64_t B) {
    int lz = 0;
    uint64_t t = B;
    while ((t & (1ULL << 63)) == 0ULL) { t <<= 1; ++lz; }
    const uint64_t bn = B << lz;
    // v_inv = floor((2^128 - 1) / bn) - 2^64
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 num = (~static_cast<unsigned __int128>(0)) - (static_cast<unsigned __int128>(bn) << 64);
    const uint64_t v = static_cast<uint64_t>(num / bn);
#else
    // Portable exact computation via boost::cpp_int
    cpp_int full = (cpp_int(1) << 128) - 1;
    cpp_int q = full / bn - (cpp_int(1) << 64);
    const uint64_t v = static_cast<uint64_t>(q);
#endif
    const int64_t max_d = static_cast<int64_t>(B >> 1);
    const int64_t min_d = max_d - static_cast<int64_t>(B) + 1;
    return BaseBDiv{B, bn, v, lz, max_d, min_d};
}

// Exact 128-by-64 division when u1 < B_norm (0 hardware div, ~12 SASS insts!)
__device__ __forceinline__ void d_udiv128_norm(uint64_t u1, uint64_t u0, uint64_t bn, uint64_t v,
                                               uint64_t& q_out, uint64_t& r_out) {
    // q = ((u1 * v) + (u1 << 64) + u0) >> 64
    uint64_t q0 = u1 * v;
    uint64_t q1 = __umul64hi(u1, v);
    const uint64_t s0 = q0 + u0;
    const uint64_t c0 = (s0 < q0) ? 1ULL : 0ULL;
    q1 = q1 + u1 + c0 + 1ULL;
    // Wait: q1 could wrap to 0 if q == 2^64 (only possible if u1 == bn-1 and u0 huge), handle via r = u0 - q1*bn:
    uint64_t r = u0 - q1 * bn;
    if (r > s0) {
        --q1;
        r += bn;
    }
    if (r >= bn) {
        ++q1;
        r -= bn;
    }
    q_out = q1;
    r_out = r;
}

__device__ __forceinline__ void d_udiv128_by_B(uint64_t hi, uint64_t lo, const BaseBDiv& d,
                                               uint64_t& q_out, uint64_t& r_out) {
    // Requires hi < d.B
    const uint64_t u1 = (d.lz == 0) ? hi : ((hi << d.lz) | (lo >> (64 - d.lz)));
    const uint64_t u0 = lo << d.lz;
    uint64_t q, rn;
    d_udiv128_norm(u1, u0, d.B_norm, d.v_inv, q, rn);
    q_out = q;
    r_out = rn >> d.lz;
}

// Balanced signed 64-bit divmod by B: val = q * B + r, with r in [d.min_d, d.max_d]
__device__ __forceinline__ void d_bal_divmod64_B(int64_t val, const BaseBDiv& d, int64_t& q_out, int64_t& r_out) {
    const bool neg = (val < 0);
    const uint64_t aval = neg ? static_cast<uint64_t>(-val) : static_cast<uint64_t>(val);
    uint64_t q, r;
    if (aval < d.B) {
        q = 0ULL; r = aval;
    } else {
        d_udiv128_by_B(0ULL, aval, d, q, r);
    }
    int64_t sq = neg ? -static_cast<int64_t>(q) : static_cast<int64_t>(q);
    int64_t sr = neg ? -static_cast<int64_t>(r) : static_cast<int64_t>(r);
    if (sr > d.max_d) { sr -= static_cast<int64_t>(d.B); ++sq; }
    else if (sr < d.min_d) { sr += static_cast<int64_t>(d.B); --sq; }
    q_out = sq;
    r_out = sr;
}

// Fast-path balanced divmod by B when |val| < 1.5*B (0 udiv128 on steps 2/3/4!)
__device__ __forceinline__ void d_bal_norm_small_B(int64_t val, const BaseBDiv& d, int64_t& q_out, int64_t& r_out) {
    const int64_t Bs = static_cast<int64_t>(d.B);
    if (val <= d.max_d && val >= d.min_d) {
        q_out = 0LL; r_out = val;
    } else if (val > d.max_d && val <= d.max_d + Bs) {
        q_out = 1LL; r_out = val - Bs;
    } else if (val < d.min_d && val >= d.min_d - Bs) {
        q_out = -1LL; r_out = val + Bs;
    } else {
        d_bal_divmod64_B(val, d, q_out, r_out);
    }
}

// Exact 3-prime Garner CRT into centered signed 128-bit {lo, hi} in (-P0*P1*P2/2, P0*P1*P2/2)
__device__ __forceinline__ void d_crt3_signed(uint32_t r0, uint32_t r1, uint32_t r2,
                                              uint64_t& s_lo, int64_t& s_hi) {
    const uint64_t v01 = crt2_shoup_fast(r0, r1); // in [0, P0*P1)
    uint32_t a2 = min(r2, r2 - kP2);
    // Exact v01 mod kP2 via 64-bit Barrett (0 div!):
    const uint64_t q2 = __umul64hi(v01, kInvP2_64);
    uint32_t v01_p2 = static_cast<uint32_t>(v01 - q2 * static_cast<uint64_t>(kP2));
    v01_p2 = min(v01_p2, v01_p2 - kP2);
    uint32_t diff2 = a2 - v01_p2;
    diff2 = min(diff2, diff2 + kP2);
    uint32_t u2 = shoup_mul<kP2>(diff2, kInvP0P1_P2, kInvP0P1_P2_S);
    u2 = min(u2, u2 - kP2);
    if (u2 <= (kP2 >> 1)) {
        const uint64_t p_lo = static_cast<uint64_t>(u2) * kP0P1_u64;
        const uint64_t p_hi = __umul64hi(static_cast<uint64_t>(u2), kP0P1_u64);
        const uint64_t lo = v01 + p_lo;
        s_lo = lo;
        s_hi = static_cast<int64_t>(p_hi + static_cast<uint64_t>(lo < v01));
    } else {
        const uint64_t mag = static_cast<uint64_t>(kP2 - u2);
        const uint64_t p_lo = mag * kP0P1_u64;
        const uint64_t p_hi = __umul64hi(mag, kP0P1_u64);
        // S = v01 - {p_hi, p_lo} (strictly negative since p >= P0*P1 > v01)
        const uint64_t lo = v01 - p_lo;
        const uint64_t bor = (v01 < p_lo) ? 1ULL : 0ULL;
        s_lo = lo;
        s_hi = -static_cast<int64_t>(p_hi + bor);
    }
}

// Decompose signed 96-bit S = {s_hi, s_lo} into 3 balanced base-B digits (d0, d1, d2) such that S = d0 + d1*B + d2*B^2
__device__ __forceinline__ void d_decomp_crt3_baseB(uint64_t s_lo, int64_t s_hi, const BaseBDiv& d,
                                                    int64_t& d0, int64_t& d1, int64_t& d2) {
    const bool neg = (s_hi < 0);
    uint64_t a_lo = s_lo;
    uint64_t a_hi = static_cast<uint64_t>(s_hi);
    if (neg) {
        a_lo = 0ULL - s_lo;
        a_hi = static_cast<uint64_t>(-s_hi) - static_cast<uint64_t>(s_lo != 0ULL);
    }
    // Step 1: divide {a_hi, a_lo} by B -> q1 = {q1_hi, q1_lo}, rem0
    uint64_t q1_hi = 0ULL, r_hi = a_hi;
    if (a_hi >= d.B) d_udiv128_by_B(0ULL, a_hi, d, q1_hi, r_hi);
    uint64_t q1_lo, rem0;
    d_udiv128_by_B(r_hi, a_lo, d, q1_lo, rem0);
    // Step 2: divide {q1_hi, q1_lo} by B -> q2, rem1 (note q1_hi < B guaranteed for B >= 16)
    uint64_t q2, rem1;
    d_udiv128_by_B(q1_hi, q1_lo, d, q2, rem1);

    int64_t v0 = neg ? -static_cast<int64_t>(rem0) : static_cast<int64_t>(rem0);
    int64_t v1 = neg ? -static_cast<int64_t>(rem1) : static_cast<int64_t>(rem1);
    int64_t v2 = neg ? -static_cast<int64_t>(q2)   : static_cast<int64_t>(q2);
    if (v0 > d.max_d) { v0 -= static_cast<int64_t>(d.B); ++v1; }
    else if (v0 < d.min_d) { v0 += static_cast<int64_t>(d.B); --v1; }
    if (v1 > d.max_d) { v1 -= static_cast<int64_t>(d.B); ++v2; }
    else if (v1 < d.min_d) { v1 += static_cast<int64_t>(d.B); --v2; }
    d0 = v0; d1 = v1; d2 = v2;
}

// Fast 6-inst balanced int64_t digit mod P -> [0, 2*P) (0 64-bit div!)
template<uint32_t P>
__device__ __forceinline__ uint32_t baseb_load_mod_p(const int64_t* __restrict__ state, int idx, int active, int64_t bias_p) {
    if (idx >= active) return 0u;
    const uint64_t u = static_cast<uint64_t>(state[idx] + bias_p); // in [P, B + 3*P] < 7e10
    constexpr uint32_t R30 = (1u << 30) - P;
    constexpr uint32_t INVP_S = static_cast<uint32_t>((1ULL << 32) / P);
    const uint64_t s = (u & 0x3FFFFFFFULL) + (u >> 30) * static_cast<uint64_t>(R30);
    const uint32_t s2 = static_cast<uint32_t>(s & 0x3FFFFFFFULL) + static_cast<uint32_t>(s >> 30) * R30;
    const uint32_t q = __umulhi(s2, INVP_S);
    return s2 - q * P; // strictly in [0, 2*P)!
}

// ==================== 3-PLANE NTT KERNELS (REUSING FAST_MONTGOMERY_CORE PLANE FUNCS) ====================
// Convert balanced int64_t state[0..M-1] into 3 NTT planes r0, r1, r2 (coalesced, 1 pass if no fused DIF)
__global__ void baseb_unpack3_kernel(const int64_t* __restrict__ state,
                                     uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
                                     int M, int L, int64_t bias0, int64_t bias1, int64_t bias2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    if (i < M) {
        r0[i] = baseb_load_mod_p<kP0>(state, i, M, bias0);
        r1[i] = baseb_load_mod_p<kP1>(state, i, M, bias1);
        r2[i] = baseb_load_mod_p<kP2>(state, i, M, bias2);
    } else {
        r0[i] = 0u; r1[i] = 0u; r2[i] = 0u;
    }
}

// Fused 3-plane top DIF: InputMode=5 reads balanced int64_t state directly (0 unpack kernel!); InputMode=0 reads r0/r1/r2.
template<int G, int R, int C, int InputMode>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt3_top_fused_dif_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1, const uint32_t* __restrict__ rc2,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1, const uint32_t* __restrict__ rr2,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1, const uint2* __restrict__ tq2,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1, const uint32_t* __restrict__ cw2,
    int tile_log, int active) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if (blockIdx.y == 0) {
        if constexpr (G <= 3) top_fused_smallG_dif_plane<PrimeTraits<0>, G, R, InputMode>(state_in, r0, rc0, rr0, cw0, tile_log, active, smt);
        else                  top_fused_dif_plane<PrimeTraits<0>, G, R, C, InputMode>(state_in, r0, rc0, rr0, tq0, cw0, tile_log, active, smt);
    } else if (blockIdx.y == 1) {
        if constexpr (G <= 3) top_fused_smallG_dif_plane<PrimeTraits<1>, G, R, InputMode>(state_in, r1, rc1, rr1, cw1, tile_log, active, smt);
        else                  top_fused_dif_plane<PrimeTraits<1>, G, R, C, InputMode>(state_in, r1, rc1, rr1, tq1, cw1, tile_log, active, smt);
    } else {
        if constexpr (G <= 3) top_fused_smallG_dif_plane<PrimeTraits<2>, G, R, InputMode>(state_in, r2, rc2, rr2, cw2, tile_log, active, smt);
        else                  top_fused_dif_plane<PrimeTraits<2>, G, R, C, InputMode>(state_in, r2, rc2, rr2, tq2, cw2, tile_log, active, smt);
    }
}

template<int G, int R, int C, bool Scaled>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt3_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1, const uint32_t* __restrict__ rci2,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1, const uint32_t* __restrict__ rri2,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1, const uint2* __restrict__ tqi2,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1, const uint32_t* __restrict__ cwi2,
    uint32_t sb0, uint32_t sb1, uint32_t sb2, int tile_log, int out_limit) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if (blockIdx.y == 0) {
        if constexpr (G <= 3) top_fused_smallG_dit_plane<PrimeTraits<0>, G, R, Scaled>(r0, rci0, rri0, cwi0, sb0, tile_log, out_limit, smt);
        else                  top_fused_dit_plane<PrimeTraits<0>, G, R, C, Scaled>(r0, rci0, rri0, tqi0, cwi0, sb0, tile_log, out_limit, smt);
    } else if (blockIdx.y == 1) {
        if constexpr (G <= 3) top_fused_smallG_dit_plane<PrimeTraits<1>, G, R, Scaled>(r1, rci1, rri1, cwi1, sb1, tile_log, out_limit, smt);
        else                  top_fused_dit_plane<PrimeTraits<1>, G, R, C, Scaled>(r1, rci1, rri1, tqi1, cwi1, sb1, tile_log, out_limit, smt);
    } else {
        if constexpr (G <= 3) top_fused_smallG_dit_plane<PrimeTraits<2>, G, R, Scaled>(r2, rci2, rri2, cwi2, sb2, tile_log, out_limit, smt);
        else                  top_fused_dit_plane<PrimeTraits<2>, G, R, C, Scaled>(r2, rci2, rri2, tqi2, cwi2, sb2, tile_log, out_limit, smt);
    }
}

template<int TileLog, int InputMode>
__global__ void ntt3_small_tile_sq_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint2* __restrict__ tw_f0, const uint2* __restrict__ tw_f1, const uint2* __restrict__ tw_f2,
    const uint2* __restrict__ tw_i0, const uint2* __restrict__ tw_i1, const uint2* __restrict__ tw_i2,
    uint2 sc0, uint2 sc1, uint2 sc2, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5) + 1];
    if (blockIdx.y == 0)      small_tile_plane<PrimeTraits<0>, TileLog, true, false, InputMode>(state_in, r0, nullptr, tw_f0, tw_i0, sc0, active, s);
    else if (blockIdx.y == 1) small_tile_plane<PrimeTraits<1>, TileLog, true, false, InputMode>(state_in, r1, nullptr, tw_f1, tw_i1, sc1, active, s);
    else                      small_tile_plane<PrimeTraits<2>, TileLog, true, false, InputMode>(state_in, r2, nullptr, tw_f2, tw_i2, sc2, active, s);
}

template<bool AbsorbScale, int InputMode = 0>
__global__ __launch_bounds__(64, 12)
void ntt3_tile512_sq_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint2* __restrict__ f9_0, const uint2* __restrict__ f9_1, const uint2* __restrict__ f9_2,
    const uint2* __restrict__ f6_0, const uint2* __restrict__ f6_1, const uint2* __restrict__ f6_2,
    const uint2* __restrict__ i6_0, const uint2* __restrict__ i6_1, const uint2* __restrict__ i6_2,
    const uint2* __restrict__ i9_0, const uint2* __restrict__ i9_1, const uint2* __restrict__ i9_2,
    uint2 sc0, uint2 sc1, uint2 sc2, int active) {
    __shared__ uint32_t s[512];
    if (blockIdx.y == 0)      tile512_plane<PrimeTraits<0>, true, false, InputMode, AbsorbScale>(state_in, r0, nullptr, f9_0, f6_0, i6_0, i9_0, sc0, active, s);
    else if (blockIdx.y == 1) tile512_plane<PrimeTraits<1>, true, false, InputMode, AbsorbScale>(state_in, r1, nullptr, f9_1, f6_1, i6_1, i9_1, sc1, active, s);
    else                      tile512_plane<PrimeTraits<2>, true, false, InputMode, AbsorbScale>(state_in, r2, nullptr, f9_2, f6_2, i6_2, i9_2, sc2, active, s);
}

template<bool AbsorbScale, int InputMode = 0>
__global__ __launch_bounds__(128, 6)
void ntt3_tile1024_sq_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint2* __restrict__ f10_0, const uint2* __restrict__ f10_1, const uint2* __restrict__ f10_2,
    const uint2* __restrict__ f7_0,  const uint2* __restrict__ f7_1,  const uint2* __restrict__ f7_2,
    const uint2* __restrict__ i7_0,  const uint2* __restrict__ i7_1,  const uint2* __restrict__ i7_2,
    const uint2* __restrict__ i10_0, const uint2* __restrict__ i10_1, const uint2* __restrict__ i10_2,
    uint2 sc0, uint2 sc1, uint2 sc2, int active) {
    __shared__ uint32_t s[1024 + 32];
    if (blockIdx.y == 0)      tile1024_plane<PrimeTraits<0>, true, false, InputMode, AbsorbScale>(state_in, r0, nullptr, f10_0, f7_0, i7_0, i10_0, sc0, active, s);
    else if (blockIdx.y == 1) tile1024_plane<PrimeTraits<1>, true, false, InputMode, AbsorbScale>(state_in, r1, nullptr, f10_1, f7_1, i7_1, i10_1, sc1, active, s);
    else                      tile1024_plane<PrimeTraits<2>, true, false, InputMode, AbsorbScale>(state_in, r2, nullptr, f10_2, f7_2, i7_2, i10_2, sc2, active, s);
}

template<bool AbsorbScale, bool Occ3, int InputMode = 0>
__global__ __launch_bounds__(128, Occ3 ? 6 : 4)
void ntt3_tile2048_sq_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint2* __restrict__ f11_0, const uint2* __restrict__ f11_1, const uint2* __restrict__ f11_2,
    const uint2* __restrict__ f7_0,  const uint2* __restrict__ f7_1,  const uint2* __restrict__ f7_2,
    const uint2* __restrict__ i7_0,  const uint2* __restrict__ i7_1,  const uint2* __restrict__ i7_2,
    const uint2* __restrict__ i11_0, const uint2* __restrict__ i11_1, const uint2* __restrict__ i11_2,
    uint2 sc0, uint2 sc1, uint2 sc2, int active) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0)      tile2048_plane<PrimeTraits<0>, true, false, InputMode, AbsorbScale>(state_in, r0, nullptr, f11_0, f7_0, i7_0, i11_0, sc0, active, s);
    else if (blockIdx.y == 1) tile2048_plane<PrimeTraits<1>, true, false, InputMode, AbsorbScale>(state_in, r1, nullptr, f11_1, f7_1, i7_1, i11_1, sc1, active, s);
    else                      tile2048_plane<PrimeTraits<2>, true, false, InputMode, AbsorbScale>(state_in, r2, nullptr, f11_2, f7_2, i7_2, i11_2, sc2, active, s);
}

template<bool AbsorbScale, bool Occ3, int InputMode = 0>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, Occ3 ? 3 : 2)
#endif
void ntt3_tile4096_sq_kernel(
    const uint32_t* __restrict__ state_in,
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1, uint32_t* __restrict__ r2,
    const uint2* __restrict__ f12_0, const uint2* __restrict__ f12_1, const uint2* __restrict__ f12_2,
    const uint2* __restrict__ f8_0,  const uint2* __restrict__ f8_1,  const uint2* __restrict__ f8_2,
    const uint2* __restrict__ i8_0,  const uint2* __restrict__ i8_1,  const uint2* __restrict__ i8_2,
    const uint2* __restrict__ i12_0, const uint2* __restrict__ i12_1, const uint2* __restrict__ i12_2,
    uint2 sc0, uint2 sc1, uint2 sc2, int active) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0)      tile4096_plane<PrimeTraits<0>, true, false, InputMode, AbsorbScale>(state_in, r0, nullptr, f12_0, f8_0, i8_0, i12_0, sc0, active, s);
    else if (blockIdx.y == 1) tile4096_plane<PrimeTraits<1>, true, false, InputMode, AbsorbScale>(state_in, r1, nullptr, f12_1, f8_1, i8_1, i12_1, sc1, active, s);
    else                      tile4096_plane<PrimeTraits<2>, true, false, InputMode, AbsorbScale>(state_in, r2, nullptr, f12_2, f8_2, i8_2, i12_2, sc2, active, s);
}

// ==================== FUSED 3-PRIME CRT + LINEAR FOLD + BALANCED BASE-B CARRY KERNEL ====================
// Processes M digits in blocks of CarryBlk (256 threads/CTA, 1 digit/thread -> zero SMEM transpose!).
// Step d=1: B^M === -c*x (mod N). Step d=2: B^M === -c*(B - 2x) = -c*B + 2*c*x (mod N).
template<int StepD, int SignC>
__device__ __forceinline__ void d_eval_folded_contribs(int k, int M, int coeff_count, int64_t x_val,
                                                       const BaseBDiv& bd,
                                                       const uint32_t* __restrict__ r0,
                                                       const uint32_t* __restrict__ r1,
                                                       const uint32_t* __restrict__ r2,
                                                       int64_t& c0, int64_t& c1, int64_t& c2, int64_t& c3) {
    if (k < 0 || k >= M) { c0 = c1 = c2 = c3 = 0; return; }
    uint64_t slo; int64_t shi;
    d_crt3_signed(r0[k], r1[k], r2[k], slo, shi);
    int64_t a0, a1, a2;
    d_decomp_crt3_baseB(slo, shi, bd, a0, a1, a2);
    int64_t b0 = 0, b1 = 0, b2 = 0;
    const int kh = k + M;
    if (kh < coeff_count) {
        d_crt3_signed(r0[kh], r1[kh], r2[kh], slo, shi);
        d_decomp_crt3_baseB(slo, shi, bd, b0, b1, b2);
    }
    if constexpr (StepD == 1) {
        const int64_t fx = (SignC > 0) ? (-x_val) : x_val;
        c0 = a0 + fx * b0;
        c1 = a1 + fx * b1;
        c2 = a2 + fx * b2;
        c3 = 0;
    } else {
        const int64_t f2x = (SignC > 0) ? (2 * x_val) : (-2 * x_val);
        c0 = a0 + f2x * b0;
        c1 = a1 + f2x * b1 + ((SignC > 0) ? -b0 : b0);
        c2 = a2 + f2x * b2 + ((SignC > 0) ? -b1 : b1);
        c3 = (SignC > 0) ? -b2 : b2;
    }
}

template<int StepD, int SignC, int CarryBlk>
__global__ __launch_bounds__(CarryBlk, 4)
void baseb_crt_fold_carry_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1, const uint32_t* __restrict__ r2,
    int64_t* __restrict__ state_out, int64_t* __restrict__ block_carries, int64_t* __restrict__ d_tail,
    int M, int coeff_count, int64_t x_val, BaseBDiv bd, uint32_t scale_a,
    const uint64_t* __restrict__ exp_msb_words, const uint32_t* __restrict__ bit_cursor,
    uint32_t bit_off, uint32_t witness_val) {
    constexpr int NW = CarryBlk >> 5;
    if (exp_msb_words != nullptr) {
        const uint32_t bidx = *bit_cursor + bit_off;
        scale_a = (((exp_msb_words[bidx >> 6] >> (bidx & 63u)) & 1ULL) != 0ULL) ? witness_val : 1u;
    }
    const int b = blockIdx.x;
    const int b_start = b * CarryBlk;
    if (b_start >= M) return;
    const int b_len = min(CarryBlk, M - b_start);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int k = b_start + tid;

    __shared__ int64_t sh_c1[CarryBlk];
    __shared__ int64_t sh_c2[CarryBlk];
    __shared__ int64_t sh_c3[CarryBlk];
    __shared__ int64_t sh_h1;
    __shared__ int64_t sh_h2[2];
    __shared__ int64_t sh_h3[3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (tid < b_len) {
        d_eval_folded_contribs<StepD, SignC>(k, M, coeff_count, x_val, bd, r0, r1, r2, c0, c1, c2, c3);
    }
    // Parallel halo evaluation: threads 0, 1 (, 2) evaluate b_start-1, b_start-2 (, b_start-3) concurrently!
    if (tid < (StepD == 2 ? 3 : 2)) {
        const int hk = b_start - 1 - tid;
        int64_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        if (hk >= 0) d_eval_folded_contribs<StepD, SignC>(hk, M, coeff_count, x_val, bd, r0, r1, r2, u0, u1, u2, u3);
        if (tid == 0)      { sh_h1 = u1; sh_h2[1] = u2; sh_h3[2] = u3; }
        else if (tid == 1) { sh_h2[0] = u2; sh_h3[1] = u3; }
        else               { sh_h3[0] = u3; }
    }
    sh_c1[tid] = c1;
    sh_c2[tid] = c2;
    sh_c3[tid] = c3;
    __syncthreads();

    // Save tail contributions spilling past M (positions M, M+1, M+2) using already-computed SMEM/halo (0 extra evals!)
    if (b_start + b_len == M && tid == b_len - 1) {
        int64_t t0 = c1, t1 = c2, t2 = c3;
        if (b_len >= 2) {
            t0 += sh_c2[b_len - 2];
            t1 += sh_c3[b_len - 2];
        } else if (M >= 2) {
            t0 += sh_h2[1];
            t1 += sh_h3[2];
        }
        if (b_len >= 3) {
            t0 += sh_c3[b_len - 3];
        } else if (M >= 3) {
            t0 += (b_len == 2) ? sh_h3[2] : sh_h3[1];
        }
        d_tail[0] = t0 * static_cast<int64_t>(scale_a);
        d_tail[1] = t1 * static_cast<int64_t>(scale_a);
        d_tail[2] = t2 * static_cast<int64_t>(scale_a);
    }

    int64_t dig = 0;
    FastCarryMap mp{0LL, INT64_MAX};
    if (tid < b_len) {
        const int64_t in1 = (tid >= 1) ? sh_c1[tid - 1] : sh_h1;
        const int64_t in2 = (tid >= 2) ? sh_c2[tid - 2] : sh_h2[tid];
        const int64_t in3 = (StepD == 2) ? ((tid >= 3) ? sh_c3[tid - 3] : sh_h3[tid]) : 0LL;
        const int64_t sum = (c0 + in1 + in2 + in3) * static_cast<int64_t>(scale_a);
        int64_t q = 0, r = 0;
        d_bal_divmod64_B(sum, bd, q, r);
        dig = r;
        mp = FastCarryMap{q, INT64_MAX};
    }
    __syncthreads();
    sh_c1[tid] = (tid < b_len) ? mp.base : 0LL;
    __syncthreads();
    int64_t block_extra_carry = 0LL;
    if (tid == b_len - 1) block_extra_carry = sh_c1[tid];
    if (tid < b_len) {
        const int64_t prev_q = (tid > 0) ? sh_c1[tid - 1] : 0LL;
        int64_t q2 = 0, r2 = 0;
        d_bal_norm_small_B(dig + prev_q, bd, q2, r2);
        dig = r2;
        sh_c2[tid] = q2;
    } else {
        sh_c2[tid] = 0LL;
    }
    __syncthreads();
    if (tid == b_len - 1) block_extra_carry += sh_c2[tid];
    if (tid < b_len) {
        const int64_t prev_q2 = (tid > 0) ? sh_c2[tid - 1] : 0LL;
        int64_t q3 = 0, r3 = 0;
        d_bal_norm_small_B(dig + prev_q2, bd, q3, r3);
        dig = r3;
        if (dig == bd.max_d)      mp = FastCarryMap{q3, 1LL};
        else if (dig == bd.min_d) mp = FastCarryMap{q3 - 1LL, 0LL};
        else                      mp = FastCarryMap{q3, INT64_MAX};
    }

    // Standard exact warp/block FastCarryMap prefix scan!
    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (b_len + 31) >> 5;
        const int last_lane = min(31, b_len - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < b_len) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < b_len) {
        int64_t cin = 0LL;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0LL);
        if (cin != 0LL) {
            int64_t qf = 0, rf = 0;
            d_bal_norm_small_B(dig + cin, bd, qf, rf);
            dig = rf;
        }
        state_out[k] = dig;
        if (tid == b_len - 1) {
            block_carries[b] = eval_fcm(total_incl, 0LL) + block_extra_carry;
        }
    }
}

// Portable signed 128-bit integer (GCC + MSVC + CUDA device, 0 __int128, 0 hardware div!)
struct S128 { uint64_t lo; int64_t hi; };

__device__ __forceinline__ S128 s128_from_i64(int64_t v) {
    return S128{static_cast<uint64_t>(v), (v < 0) ? -1LL : 0LL};
}
__device__ __forceinline__ S128 s128_add(S128 a, S128 b) {
    const uint64_t lo = a.lo + b.lo;
    const int64_t hi = a.hi + b.hi + ((lo < a.lo) ? 1LL : 0LL);
    return S128{lo, hi};
}
__device__ __forceinline__ S128 s128_neg(S128 a) {
    const uint64_t lo = 0ULL - a.lo;
    const int64_t hi = -a.hi - ((a.lo != 0ULL) ? 1LL : 0LL);
    return S128{lo, hi};
}
__device__ __forceinline__ S128 s128_scale_i64(S128 a, int64_t k) {
    const bool neg = (a.hi < 0) ^ (k < 0);
    const S128 aa = (a.hi < 0) ? s128_neg(a) : a;
    const uint64_t uk = (k < 0) ? (0ULL - static_cast<uint64_t>(k)) : static_cast<uint64_t>(k);
    const uint64_t lo = aa.lo * uk;
    const uint64_t hi = __umul64hi(aa.lo, uk) + static_cast<uint64_t>(aa.hi) * uk;
    const S128 r{lo, static_cast<int64_t>(hi)};
    return neg ? s128_neg(r) : r;
}
__device__ __forceinline__ void d_bal_divmod_s128_B(S128 val, const BaseBDiv& d, S128& q_out, int64_t& r_out) {
    const bool neg = (val.hi < 0);
    const S128 aval = neg ? s128_neg(val) : val;
    const uint64_t a_hi = static_cast<uint64_t>(aval.hi);
    const uint64_t a_lo = aval.lo;
    uint64_t q_hi = 0ULL, r_hi = a_hi;
    if (a_hi >= d.B) d_udiv128_by_B(0ULL, a_hi, d, q_hi, r_hi);
    uint64_t q_lo = 0ULL, rem = 0ULL;
    if (r_hi == 0ULL && a_lo < d.B) {
        q_lo = 0ULL; rem = a_lo;
    } else {
        d_udiv128_by_B(r_hi, a_lo, d, q_lo, rem);
    }
    S128 sq{q_lo, static_cast<int64_t>(q_hi)};
    if (neg) sq = s128_neg(sq);
    int64_t sr = neg ? -static_cast<int64_t>(rem) : static_cast<int64_t>(rem);
    if (sr > d.max_d) {
        sr -= static_cast<int64_t>(d.B);
        sq = s128_add(sq, S128{1ULL, 0LL});
    } else if (sr < d.min_d) {
        sr += static_cast<int64_t>(d.B);
        sq = s128_add(sq, S128{~0ULL, -1LL});
    }
    q_out = sq;
    r_out = sr;
}

// 100% Parallel Single-CTA Resolve + Exact B^M === -c * x^d Linear Wrap Kernel (~1.5 us on RTX 5090, 0 __int128, 0 div!)
template<int StepD, int SignC, int CarryBlk>
__global__ void baseb_resolve_kernel(
    const int64_t* __restrict__ block_carries,
    int64_t* __restrict__ state,
    const int64_t* __restrict__ d_tail,
    int M, int nb, int64_t x_val, BaseBDiv bd,
    uint32_t* __restrict__ bit_cursor, uint32_t cursor_inc) {
    const int tid = threadIdx.x;
    __shared__ int64_t sh_carry[1024];
    __shared__ int64_t sh_next[1024];
    __shared__ int64_t sh_final_carry;
    __shared__ uint32_t sh_any_spill;

    for (int b = tid; b < nb; b += blockDim.x) {
        sh_carry[b] = block_carries[b];
        sh_next[b] = 0LL;
    }
    if (tid == 0) {
        sh_final_carry = block_carries[nb - 1];
        sh_any_spill = 0u;
    }
    __syncthreads();

    // Parallel carry propagation across all nb blocks (1 iteration with prob > 1 - 10^-600; loops if any block spills!)
    while (true) {
        for (int b = tid; b < nb; b += blockDim.x) {
            int64_t rem_c = 0LL;
            if (b > 0) {
                int64_t c = sh_carry[b - 1];
                if (c != 0LL) {
                    const int b_start = b * CarryBlk;
                    const int b_end = min(M, b_start + CarryBlk);
                    for (int pos = b_start; pos < b_end && c != 0LL; ++pos) {
                        int64_t q, r;
                        d_bal_divmod64_B(state[pos] + c, bd, q, r);
                        state[pos] = r;
                        c = q;
                    }
                    rem_c = c;
                }
            }
            sh_next[b] = rem_c;
            if (rem_c != 0LL && b + 1 < nb) atomicOr(&sh_any_spill, 1u);
        }
        __syncthreads();
        const uint32_t spill = sh_any_spill;
        if (tid == 0) sh_final_carry += sh_next[nb - 1];
        if (spill == 0u) break;
        __syncthreads();
        for (int b = tid; b < nb; b += blockDim.x) sh_carry[b] = sh_next[b];
        if (tid == 0) sh_any_spill = 0u;
        __syncthreads();
    }
    __syncthreads();

    // Thread 0 folds tail (t0, t1, t2) at (M, M+1, M+2) into digits (0..3) via exact B^M === -c * x^d (mod N)
    if (tid == 0) {
        S128 t0 = s128_add(s128_from_i64(sh_final_carry), s128_from_i64(d_tail[0]));
        S128 t1 = s128_from_i64(d_tail[1]);
        S128 t2 = s128_from_i64(d_tail[2]);
        while (true) {
            S128 a0, a1, a2, a3;
            if constexpr (StepD == 1) {
                const int64_t fx = (SignC > 0) ? (-x_val) : x_val;
                a0 = s128_scale_i64(t0, fx);
                a1 = s128_scale_i64(t1, fx);
                a2 = s128_scale_i64(t2, fx);
                a3 = S128{0ULL, 0LL};
            } else {
                const int64_t f2x = (SignC > 0) ? (2LL * x_val) : (-2LL * x_val);
                const int64_t fc  = (SignC > 0) ? -1LL : 1LL;
                a0 = s128_scale_i64(t0, f2x);
                a1 = s128_add(s128_scale_i64(t1, f2x), s128_scale_i64(t0, fc));
                a2 = s128_add(s128_scale_i64(t2, f2x), s128_scale_i64(t1, fc));
                a3 = s128_scale_i64(t2, fc);
            }
            S128 c{0ULL, 0LL};
            int pos = 0;
            while (pos < M) {
                S128 v = c;
                if (pos == 0)      v = s128_add(v, a0);
                else if (pos == 1) v = s128_add(v, a1);
                else if (pos == 2) v = s128_add(v, a2);
                else if (pos == 3) v = s128_add(v, a3);
                if (v.lo == 0ULL && v.hi == 0LL && pos >= 4) break;
                v = s128_add(v, s128_from_i64(state[pos]));
                int64_t r_dig = 0LL;
                d_bal_divmod_s128_B(v, bd, c, r_dig);
                state[pos] = r_dig;
                ++pos;
            }
            if (c.lo == 0ULL && c.hi == 0LL) break;
            t0 = c;
            t1 = S128{0ULL, 0LL};
            t2 = S128{0ULL, 0LL};
        }
        if (bit_cursor != nullptr && cursor_inc > 0u) *bit_cursor += cursor_inc;
    }
}

// ==================== 3-PRIME NTT PLAN ====================
struct NttPlan3 {
    int outer_m = 1, pow2_log = 5, len = 32, tile_log = 5, sm_count = 24;
    int top_fuse_G = 0, top_fuse_C = 32;
    bool tile_occ3 = false, absorb_scale = false;
    uint2 scale_inv0{}, scale_inv1{}, scale_inv2{};
    uint32_t sb0 = 0, sb1 = 0, sb2 = 0;
    const uint32_t *rc_f0 = nullptr, *rc_f1 = nullptr, *rc_f2 = nullptr;
    const uint32_t *rc_i0 = nullptr, *rc_i1 = nullptr, *rc_i2 = nullptr;
    const uint32_t *rr_f0 = nullptr, *rr_f1 = nullptr, *rr_f2 = nullptr;
    const uint32_t *rr_i0 = nullptr, *rr_i1 = nullptr, *rr_i2 = nullptr;
    const uint2    *tq_f0 = nullptr, *tq_f1 = nullptr, *tq_f2 = nullptr;
    const uint2    *tq_i0 = nullptr, *tq_i1 = nullptr, *tq_i2 = nullptr;
    const uint32_t *cw_f0 = nullptr, *cw_f1 = nullptr, *cw_f2 = nullptr;
    const uint32_t *cw_i0 = nullptr, *cw_i1 = nullptr, *cw_i2 = nullptr;
    const uint2 *tf_hi0 = nullptr, *tf_hi1 = nullptr, *tf_hi2 = nullptr;
    const uint2 *tf_lo0 = nullptr, *tf_lo1 = nullptr, *tf_lo2 = nullptr;
    const uint2 *ti_lo0 = nullptr, *ti_lo1 = nullptr, *ti_lo2 = nullptr;
    const uint2 *ti_hi0 = nullptr, *ti_hi1 = nullptr, *ti_hi2 = nullptr;
    const uint2 *sm_f0 = nullptr, *sm_f1 = nullptr, *sm_f2 = nullptr;
    const uint2 *sm_i0 = nullptr, *sm_i1 = nullptr, *sm_i2 = nullptr;
    uint8_t* slab = nullptr;

    void release() noexcept { if (slab) { cudaFree(slab); slab = nullptr; } }
    ~NttPlan3() { release(); }

    void init(int om, int s, int req_tl, bool mps_mode, int req_occ3, cudaStream_t stream) {
        release();
        outer_m = om; pow2_log = s; len = om * (1 << s);
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
            sm_count = sms;
        auto ntt3_supported = [](int om_v, int gu_v, int tl_v) {
            if (tl_v < 9 || tl_v > 12) return false;
            if (gu_v < 1) return false;
            if (om_v == 1) return gu_v <= 7;
            if (om_v == 3) return gu_v <= 6;
            return gu_v <= 5;
        };
        if (req_tl >= 9 && req_tl <= 12 && req_tl <= s && (s - req_tl == 0 || ntt3_supported(om, s - req_tl, req_tl))) {
            tile_log = req_tl;
        } else if (s >= 9) {
            int best_tl = std::min(s, 11);
            if (s >= 12 && (len >> 12) * 3 >= sm_count * (mps_mode ? 1 : 2) && (s == 12 || ntt3_supported(om, s - 12, 12))) best_tl = 12;
            else if (s >= 11 && (len >> 11) * 3 >= sm_count && (s == 11 || ntt3_supported(om, s - 11, 11))) best_tl = 11;
            else if (s >= 10 && (len >> 10) * 3 >= sm_count && (s == 10 || ntt3_supported(om, s - 10, 10))) best_tl = 10;
            else if (s == 9 || ntt3_supported(om, s - 9, 9)) best_tl = 9;
            else best_tl = std::min(s, 12);
            tile_log = best_tl;
        } else {
            tile_log = s;
        }
        const int Gu = s - tile_log;
        if (Gu > 0 && ntt3_supported(om, Gu, tile_log)) {
            top_fuse_G = Gu;
            top_fuse_C = std::max(16, select_top_fused_C(om, Gu, tile_log, sm_count, mps_mode));
        } else if (Gu == 0 && om == 1) {
            top_fuse_G = 0; top_fuse_C = 32;
        } else {
            for (int tl = std::min(s, 12); tl >= 9; --tl) {
                if (ntt3_supported(om, s - tl, tl)) {
                    tile_log = tl; top_fuse_G = s - tl;
                    top_fuse_C = std::max(16, select_top_fused_C(om, top_fuse_G, tile_log, sm_count, mps_mode));
                    break;
                }
            }
        }
        tile_occ3 = (req_occ3 >= 0) ? (req_occ3 == 1) : ((((len >> tile_log) * 3) > sm_count * 2) || mps_mode);
        absorb_scale = (KBN_OPT_SCALE_ABSORB != 0) && (top_fuse_G > 0) && (tile_log >= 9);

        auto make_sc = [&](uint32_t P, uint2& sc_out, uint32_t& sb_out) {
            uint32_t inv = pow_mod_host(static_cast<uint32_t>(len), P - 2u, P);
            uint32_t sc = to_mont_host(inv, P);
            sc_out = make_uint2(sc, shoup_host(sc, P));
            sb_out = to_mont_host(sc, P);
        };
        make_sc(kP0, scale_inv0, sb0);
        make_sc(kP1, scale_inv1, sb1);
        make_sc(kP2, scale_inv2, sb2);

        struct PendingCopy { size_t off; std::vector<uint8_t> data; const void** dst; };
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
            const int Q = 1 << top_fuse_G, RL = (top_fuse_G >= 4) ? (Q >> 4) : 1, S = 1 << tile_log, Pm = Q * S;
            if (outer_m > 1) {
                stage_u32(make_1root_mont(len, S, kP0, kG0, false), &rc_f0);
                stage_u32(make_1root_mont(len, S, kP1, kG1, false), &rc_f1);
                stage_u32(make_1root_mont(len, S, kP2, kG2, false), &rc_f2);
                stage_u32(make_1root_mont(len, S, kP0, kG0, true),  &rc_i0);
                stage_u32(make_1root_mont(len, S, kP1, kG1, true),  &rc_i1);
                stage_u32(make_1root_mont(len, S, kP2, kG2, true),  &rc_i2);
                stage_u32(make_1root_mont(len / S, Q, kP0, kG0, false), &rr_f0);
                stage_u32(make_1root_mont(len / S, Q, kP1, kG1, false), &rr_f1);
                stage_u32(make_1root_mont(len / S, Q, kP2, kG2, false), &rr_f2);
                stage_u32(make_1root_mont(len / S, Q, kP0, kG0, true),  &rr_i0);
                stage_u32(make_1root_mont(len / S, Q, kP1, kG1, true),  &rr_i1);
                stage_u32(make_1root_mont(len / S, Q, kP2, kG2, true),  &rr_i2);
            }
            if (top_fuse_G >= 5) {
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false), &tq_f0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false), &tq_f1);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP2, kG2, false), &tq_f2);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true),  &tq_i0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true),  &tq_i1);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP2, kG2, true),  &tq_i2);
            }
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, false), &cw_f0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, false), &cw_f1);
            stage_u32(make_1root_mont(Pm, S, kP2, kG2, false), &cw_f2);
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, true),  &cw_i0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, true),  &cw_i1);
            stage_u32(make_1root_mont(Pm, S, kP2, kG2, true),  &cw_i2);
        }
        if (tile_log == 11 || tile_log == 12) {
            const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false), &tf_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false), &tf_hi1);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP2, kG2, false), &tf_hi2);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false), &tf_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false), &tf_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP2, kG2, false), &tf_lo2);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true),  &ti_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true),  &ti_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP2, kG2, true),  &ti_lo2);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true),  &ti_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true),  &ti_hi1);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP2, kG2, true),  &ti_hi2);
        } else if (tile_log == 10 || tile_log == 9) {
            const int u_hi = 1 << (tile_log - 3), u_lo = 1 << (tile_log - 6);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, false), &tf_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, false), &tf_hi1);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP2, kG2, false), &tf_hi2);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, false), &tf_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, false), &tf_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP2, kG2, false), &tf_lo2);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, true),  &ti_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, true),  &ti_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP2, kG2, true),  &ti_lo2);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, true),  &ti_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, true),  &ti_hi1);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP2, kG2, true),  &ti_hi2);
        } else {
            stage_u2(make_small_pyramid_twiddles(tile_log, kP0, kG0, false), &sm_f0);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP1, kG1, false), &sm_f1);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP2, kG2, false), &sm_f2);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP0, kG0, true),  &sm_i0);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP1, kG1, true),  &sm_i1);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP2, kG2, true),  &sm_i2);
        }
        std::vector<uint8_t> host_slab(std::max<size_t>(total_bytes, 128u), 0);
        for (const auto& pc : copies) std::memcpy(host_slab.data() + pc.off, pc.data.data(), pc.data.size());
        ck(cudaMalloc(&slab, host_slab.size()), "ntt3 slab");
        ck(cudaMemcpyAsync(slab, host_slab.data(), host_slab.size(), cudaMemcpyHostToDevice, stream), "ntt3 slab up");
        ck(cudaStreamSynchronize(stream), "ntt3 slab sync");
        for (const auto& pc : copies) *pc.dst = slab + pc.off;
    }

    template<int G, int R, int C, int InputMode>
    void go_dif(const uint32_t* state_in, uint32_t* r0, uint32_t* r1, uint32_t* r2, int active, cudaStream_t st) const {
        constexpr int TH = top_fused_threads<G, R, C>();
        const int col_blocks = (1 << tile_log) / C;
        ntt3_top_fused_dif_kernel<G, R, C, InputMode><<<dim3(col_blocks, 3), TH, 0, st>>>(
            state_in, r0, r1, r2, rc_f0, rc_f1, rc_f2, rr_f0, rr_f1, rr_f2, tq_f0, tq_f1, tq_f2, cw_f0, cw_f1, cw_f2, tile_log, active);
    }

    template<int G, int R, int C, bool Scaled>
    void go_dit(uint32_t* r0, uint32_t* r1, uint32_t* r2, int out_limit, cudaStream_t st) const {
        constexpr int TH = top_fused_threads<G, R, C>();
        const int col_blocks = (1 << tile_log) / C;
        ntt3_top_fused_dit_kernel<G, R, C, Scaled><<<dim3(col_blocks, 3), TH, 0, st>>>(
            r0, r1, r2, rc_i0, rc_i1, rc_i2, rr_i0, rr_i1, rr_i2, tq_i0, tq_i1, tq_i2, cw_i0, cw_i1, cw_i2,
            sb0, sb1, sb2, tile_log, out_limit);
    }

    template<int InputMode>
    void launch_dif(const uint32_t* state_in, uint32_t* r0, uint32_t* r1, uint32_t* r2, int active, cudaStream_t st) const {
        if (top_fuse_G <= 0) return;
        if (outer_m == 1) {
            if (top_fuse_G == 1) go_dif<1, 1, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 2) go_dif<2, 1, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 3) go_dif<3, 1, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 4) go_dif<4, 1, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_dif<5, 1, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<5, 1, 32, InputMode>(state_in, r0, r1, r2, active, st); }
            else if (top_fuse_G == 6) { if (top_fuse_C == 16) go_dif<6, 1, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<6, 1, 32, InputMode>(state_in, r0, r1, r2, active, st); }
            else                      { if (top_fuse_C == 16) go_dif<7, 1, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<7, 1, 32, InputMode>(state_in, r0, r1, r2, active, st); }
        } else if (outer_m == 3) {
            if (top_fuse_G == 1) go_dif<1, 3, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 2) go_dif<2, 3, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 3) go_dif<3, 3, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 4) go_dif<4, 3, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_dif<5, 3, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<5, 3, 32, InputMode>(state_in, r0, r1, r2, active, st); }
            else                      { if (top_fuse_C == 16) go_dif<6, 3, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<6, 3, 32, InputMode>(state_in, r0, r1, r2, active, st); }
        } else {
            if (top_fuse_G == 1) go_dif<1, 5, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 2) go_dif<2, 5, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 3) go_dif<3, 5, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else if (top_fuse_G == 4) go_dif<4, 5, 32, InputMode>(state_in, r0, r1, r2, active, st);
            else                      { if (top_fuse_C == 16) go_dif<5, 5, 16, InputMode>(state_in, r0, r1, r2, active, st); else go_dif<5, 5, 32, InputMode>(state_in, r0, r1, r2, active, st); }
        }
    }

    void launch_dit_scaled(uint32_t* r0, uint32_t* r1, uint32_t* r2, int out_limit, cudaStream_t st) const {
        if (top_fuse_G <= 0) return;
        if (outer_m == 1) {
            if (top_fuse_G == 1) go_dit<1, 1, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 2) go_dit<2, 1, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 3) go_dit<3, 1, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 4) go_dit<4, 1, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_dit<5, 1, 16, true>(r0, r1, r2, out_limit, st); else go_dit<5, 1, 32, true>(r0, r1, r2, out_limit, st); }
            else if (top_fuse_G == 6) { if (top_fuse_C == 16) go_dit<6, 1, 16, true>(r0, r1, r2, out_limit, st); else go_dit<6, 1, 32, true>(r0, r1, r2, out_limit, st); }
            else                      { if (top_fuse_C == 16) go_dit<7, 1, 16, true>(r0, r1, r2, out_limit, st); else go_dit<7, 1, 32, true>(r0, r1, r2, out_limit, st); }
        } else if (outer_m == 3) {
            if (top_fuse_G == 1) go_dit<1, 3, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 2) go_dit<2, 3, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 3) go_dit<3, 3, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 4) go_dit<4, 3, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_dit<5, 3, 16, true>(r0, r1, r2, out_limit, st); else go_dit<5, 3, 32, true>(r0, r1, r2, out_limit, st); }
            else                      { if (top_fuse_C == 16) go_dit<6, 3, 16, true>(r0, r1, r2, out_limit, st); else go_dit<6, 3, 32, true>(r0, r1, r2, out_limit, st); }
        } else {
            if (top_fuse_G == 1) go_dit<1, 5, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 2) go_dit<2, 5, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 3) go_dit<3, 5, 32, true>(r0, r1, r2, out_limit, st);
            else if (top_fuse_G == 4) go_dit<4, 5, 32, true>(r0, r1, r2, out_limit, st);
            else                      { if (top_fuse_C == 16) go_dit<5, 5, 16, true>(r0, r1, r2, out_limit, st); else go_dit<5, 5, 32, true>(r0, r1, r2, out_limit, st); }
        }
    }

    template<int InputMode = 0>
    void convolve_square(const uint32_t* state_in, uint32_t* r0, uint32_t* r1, uint32_t* r2, int active, int out_limit, cudaStream_t st) const {
        const dim3 gr(len >> tile_log, 3);
        if (top_fuse_G > 0) {
            launch_dif<InputMode>(state_in, r0, r1, r2, active, st);
            if (tile_log == 12) {
                if (tile_occ3) ntt3_tile4096_sq_kernel<true, true, 0><<<gr, 256, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
                else           ntt3_tile4096_sq_kernel<true, false, 0><<<gr, 256, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            } else if (tile_log == 11) {
                if (tile_occ3) ntt3_tile2048_sq_kernel<true, true, 0><<<gr, 128, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
                else           ntt3_tile2048_sq_kernel<true, false, 0><<<gr, 128, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            } else if (tile_log == 10) {
                ntt3_tile1024_sq_kernel<true, 0><<<gr, 128, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            } else {
                ntt3_tile512_sq_kernel<true, 0><<<gr, 64, 0, st>>>(nullptr, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            }
            launch_dit_scaled(r0, r1, r2, out_limit, st);
        } else {
            if (tile_log == 12)      ntt3_tile4096_sq_kernel<false, false, InputMode><<<gr, 256, 0, st>>>(state_in, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 11) ntt3_tile2048_sq_kernel<false, false, InputMode><<<gr, 128, 0, st>>>(state_in, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 10) ntt3_tile1024_sq_kernel<false, InputMode><<<gr, 128, 0, st>>>(state_in, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 9)  ntt3_tile512_sq_kernel<false, InputMode><<<gr, 64, 0, st>>>(state_in, r0, r1, r2, tf_hi0, tf_hi1, tf_hi2, tf_lo0, tf_lo1, tf_lo2, ti_lo0, ti_lo1, ti_lo2, ti_hi0, ti_hi1, ti_hi2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 8)  ntt3_small_tile_sq_kernel<8, InputMode><<<gr, 128, 0, st>>>(state_in, r0, r1, r2, sm_f0, sm_f1, sm_f2, sm_i0, sm_i1, sm_i2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 7)  ntt3_small_tile_sq_kernel<7, InputMode><<<gr, 64,  0, st>>>(state_in, r0, r1, r2, sm_f0, sm_f1, sm_f2, sm_i0, sm_i1, sm_i2, scale_inv0, scale_inv1, scale_inv2, active);
            else if (tile_log == 6)  ntt3_small_tile_sq_kernel<6, InputMode><<<gr, 32,  0, st>>>(state_in, r0, r1, r2, sm_f0, sm_f1, sm_f2, sm_i0, sm_i1, sm_i2, scale_inv0, scale_inv1, scale_inv2, active);
            else                     ntt3_small_tile_sq_kernel<5, InputMode><<<gr, 16,  0, st>>>(state_in, r0, r1, r2, sm_f0, sm_f1, sm_f2, sm_i0, sm_i1, sm_i2, scale_inv0, scale_inv1, scale_inv2, active);
        }
    }
};

// Fast O(M log M) Newton reciprocal & divmod using fast_mul_cpu (eliminates Boost O(N^2) division on Windows!)
inline cpp_int fast_newton_recip(const cpp_int& d, uint32_t prec_bits) {
    const uint32_t dbits = static_cast<uint32_t>(boost::multiprecision::msb(d) + 1);
    const uint32_t target = std::max<uint32_t>(48u, prec_bits);
    uint32_t cur = 48u;
    const uint32_t init_sh = (dbits > 60u) ? (dbits - 60u) : 0u;
    const uint64_t dt60 = static_cast<uint64_t>(d >> init_sh) + (init_sh > 0u ? 1ull : 0ull);
    const uint32_t dt_bits = dbits - init_sh;
    cpp_int x = (cpp_int(1) << (dt_bits + cur)) / dt60;
    while (cur < target) {
        const uint32_t next = std::min(target, cur * 2u - 4u);
        const uint32_t dsh = (dbits > next + 8u) ? (dbits - (next + 8u)) : 0u;
        const cpp_int nd = (dsh > 0u) ? ((d >> dsh) + 1) : d;
        const uint32_t nd_bits = dbits - dsh;
        cpp_int prod = fast_mul_cpu(nd, x);
        cpp_int term = (cpp_int(1) << (nd_bits + cur + 1u)) - prod;
        cpp_int x2 = fast_mul_cpu(x, term);
        x = x2 >> (nd_bits + 2u * cur - next);
        cur = next;
    }
    if (target > prec_bits) x >>= (target - prec_bits);
    return x;
}

inline void fast_divmod_cpu(const cpp_int& a, const cpp_int& b, cpp_int& q, cpp_int& r) {
    if (a < b) { q = 0; r = a; return; }
    const uint32_t ba = static_cast<uint32_t>(boost::multiprecision::msb(a) + 1);
    const uint32_t bb = static_cast<uint32_t>(boost::multiprecision::msb(b) + 1);
    if (bb < 4096u || ba - bb < 64u) {
        boost::multiprecision::divide_qr(a, b, q, r);
        return;
    }
    const uint32_t delta = ba - bb;
    const uint32_t prec = delta + 16u;
    cpp_int u = fast_newton_recip(b, prec);
    const uint32_t sh_a = (ba > delta + 32u) ? (ba - (delta + 32u)) : 0u;
    cpp_int a_hi = a >> sh_a;
    q = fast_mul_cpu(a_hi, u) >> (ba + 16u - sh_a);
    r = a - fast_mul_cpu(q, b);
    while (r < 0) { --q; r += b; }
    while (r >= b) { ++q; r -= b; }
}

// Portable divide-and-conquer Base-B conversion (uses cached B^(2^k) + O(M log M) fast_divmod_cpu on non-GMP!)
inline void cpp_int_to_baseB_cached(const cpp_int& x, uint64_t B, size_t M,
                                    const std::vector<cpp_int>& pows, std::vector<int64_t>& out_bal) {
#ifdef CSPS_USE_GMP
    (void)pows;
    csps_host::cpp_int_to_baseB_gmp(x, B, M, out_bal);
    return;
#else
    out_bal.assign(M, 0);
    if (x == 0) return;
    std::vector<uint64_t> u_digs(M, 0);
    auto split = [&](auto&& self, const cpp_int& val, size_t off, size_t len, int lvl) -> void {
        if (val == 0 || off >= M) return;
        if (len <= 8) {
            cpp_int cur = val;
            for (size_t i = 0; i < len && off + i < M && cur != 0; ++i) {
                cpp_int q, r;
                boost::multiprecision::divide_qr(cur, pows[0], q, r);
                u_digs[off + i] = static_cast<uint64_t>(r);
                cur = std::move(q);
            }
            return;
        }
        size_t half = size_t(1) << lvl;
        while (half >= len && lvl > 0) { --lvl; half >>= 1; }
        cpp_int q, r;
        fast_divmod_cpu(val, pows[lvl], q, r);
        self(self, r, off, half, lvl - 1);
        self(self, q, off + half, len - half, lvl - 1);
    };
    split(split, x, 0, M, static_cast<int>(pows.size()) - 1);
    const int64_t max_d = static_cast<int64_t>(B >> 1);
    int64_t carry = 0;
    for (size_t i = 0; i < M; ++i) {
        int64_t v = static_cast<int64_t>(u_digs[i]) + carry;
        carry = 0;
        if (v > max_d) { v -= static_cast<int64_t>(B); carry = 1; }
        out_bal[i] = v;
    }
    if (carry != 0 && M > 0) out_bal[M - 1] += carry * static_cast<int64_t>(B);
#endif
}

inline cpp_int baseB_to_cpp_int_cached(const std::vector<int64_t>& bal, uint64_t B,
                                       const std::vector<cpp_int>& pows) {
#ifdef CSPS_USE_GMP
    (void)pows;
    return csps_host::baseB_to_cpp_int_gmp(bal, B);
#else
    const size_t M = bal.size();
    if (M == 0) return cpp_int(0);
    auto combine = [&](auto&& self, size_t off, size_t len, int lvl, int depth) -> cpp_int {
        if (len <= 8) {
            cpp_int acc = 0;
            for (size_t i = len; i-- > 0;) acc = acc * B + bal[off + i];
            return acc;
        }
        size_t half = size_t(1) << lvl;
        while (half >= len && lvl > 0) { --lvl; half >>= 1; }
        cpp_int lo, hi;
        if (depth < 2 && len >= 8192) {
            std::thread t_lo([&]() { lo = self(self, off, half, lvl - 1, depth + 1); });
            hi = self(self, off + half, len - half, lvl - 1, depth + 1);
            t_lo.join();
        } else {
            lo = self(self, off, half, lvl - 1, depth + 1);
            hi = self(self, off + half, len - half, lvl - 1, depth + 1);
        }
        return lo + fast_mul_cpu(hi, pows[lvl]);
    };
    return combine(combine, 0, M, static_cast<int>(pows.size()) - 1, 0);
#endif
}

// ==================== CATENA BASE-B 1.0-CONV ENGINE CLASS ====================
class CatenaBaseBEngine {
    uint64_t x_ = 0;
    int step_d_ = 1, sign_c_ = 1;
    int n_exp_ = 0, M_ = 0, L_ = 0, om_ = 1, s_ = 5;
    uint32_t ext_bits_ = 15, e_ext_ = 0;
    int m_ext_ = 0;
    uint32_t witness_ = 2;
    bool use_graphs_ = true;
    BaseBDiv bd_{};
    uint64_t K_val_ = 1;
    int64_t bias0_ = 0, bias1_ = 0, bias2_ = 0;
    int nb_ = 1;
    cpp_int n_, radix_power_;
    // Lazily cached host conversion/reduction tables (O(M log M), zero Boost O(N^2) division!)
    std::vector<cpp_int> baseB_pows_;
    cpp_int barrett_mu_, n_neg_inv_, r_mod_;
    uint32_t barrett_nbits_ = 0;
    bool has_barrett_mu_ = false, has_n_neg_inv_ = false, has_r_mod_ = false;

    cudaStream_t stream_ = nullptr;
    NttPlan3 ntt3_;
    uint8_t* work_slab_ = nullptr;
    uint32_t *r0_ = nullptr, *r1_ = nullptr, *r2_ = nullptr;
    int64_t* d_state_ = nullptr;
    int64_t* d_tail_ = nullptr;
    int64_t* d_carries_ = nullptr;

    cudaGraph_t graphs_[2]{nullptr, nullptr};
    cudaGraphExec_t exec_[2]{nullptr, nullptr};
    cudaGraph_t graph_win64_ = nullptr;
    cudaGraphExec_t exec_win64_ = nullptr;
    uint64_t* d_exp_msb_ = nullptr;
    uint32_t* d_bit_cursor_ = nullptr;
    size_t d_exp_words_cap_ = 0;
    bool have_win64_ = false;

    cudaEvent_t pace_ev_[2]{nullptr, nullptr};
    bool pace_armed_[2]{false, false};
    int pace_slot_ = 0;
    uint32_t pace_bits_ = 1024;

    int carry_blk_ = 256;
    static constexpr int kCarryBlk = 256;
    static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

    void launch_step(uint32_t scale_a, const uint64_t* exp_msb, const uint32_t* cursor,
                     uint32_t bit_off, uint32_t cursor_inc, cudaStream_t st) const {
#if CSPS_OPT_BASEB_FUSED_UNPACK
        ntt3_.convolve_square<5>(reinterpret_cast<const uint32_t*>(d_state_), r0_, r1_, r2_, M_, 2 * M_ - 1, st);
#else
        const int th_u = 256;
        baseb_unpack3_kernel<<<(L_ + th_u - 1) / th_u, th_u, 0, st>>>(
            d_state_, r0_, r1_, r2_, M_, L_, bias0_, bias1_, bias2_);
        ntt3_.convolve_square<0>(nullptr, r0_, r1_, r2_, M_, 2 * M_ - 1, st);
#endif
        auto go_cr = [&](auto sd_tag, auto sc_tag) {
            constexpr int SD = decltype(sd_tag)::value;
            constexpr int SC = decltype(sc_tag)::value;
            const int res_th = std::max(64, std::min(512, ((nb_ + 31) / 32) * 32));
            if (carry_blk_ == 128) {
                baseb_crt_fold_carry_kernel<SD, SC, 128><<<nb_, 128, 0, st>>>(
                    r0_, r1_, r2_, d_state_, d_carries_, d_tail_, M_, 2 * M_ - 1,
                    static_cast<int64_t>(x_), bd_, scale_a, exp_msb, cursor, bit_off, witness_);
                baseb_resolve_kernel<SD, SC, 128><<<1, res_th, 0, st>>>(
                    d_carries_, d_state_, d_tail_, M_, nb_, static_cast<int64_t>(x_), bd_,
                    const_cast<uint32_t*>(cursor), cursor_inc);
            } else {
                baseb_crt_fold_carry_kernel<SD, SC, 256><<<nb_, 256, 0, st>>>(
                    r0_, r1_, r2_, d_state_, d_carries_, d_tail_, M_, 2 * M_ - 1,
                    static_cast<int64_t>(x_), bd_, scale_a, exp_msb, cursor, bit_off, witness_);
                baseb_resolve_kernel<SD, SC, 256><<<1, res_th, 0, st>>>(
                    d_carries_, d_state_, d_tail_, M_, nb_, static_cast<int64_t>(x_), bd_,
                    const_cast<uint32_t*>(cursor), cursor_inc);
            }
        };
        if (step_d_ == 1) {
            if (sign_c_ > 0) go_cr(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else             go_cr(std::integral_constant<int, 1>{}, std::integral_constant<int, -1>{});
        } else {
            if (sign_c_ > 0) go_cr(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else             go_cr(std::integral_constant<int, 2>{}, std::integral_constant<int, -1>{});
        }
    }

    void release() noexcept {
        for (int i = 0; i < 2; ++i) { if (pace_ev_[i]) { cudaEventDestroy(pace_ev_[i]); pace_ev_[i] = nullptr; } pace_armed_[i] = false; }
        if (exec_win64_) { cudaGraphExecDestroy(exec_win64_); exec_win64_ = nullptr; }
        if (graph_win64_) { cudaGraphDestroy(graph_win64_); graph_win64_ = nullptr; }
        have_win64_ = false;
        if (d_exp_msb_) { cudaFree(d_exp_msb_); d_exp_msb_ = nullptr; d_exp_words_cap_ = 0; }
        if (d_bit_cursor_) { cudaFree(d_bit_cursor_); d_bit_cursor_ = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (exec_[i]) { cudaGraphExecDestroy(exec_[i]); exec_[i] = nullptr; }
            if (graphs_[i]) { cudaGraphDestroy(graphs_[i]); graphs_[i] = nullptr; }
        }
        if (work_slab_) { cudaFree(work_slab_); work_slab_ = nullptr; }
        ntt3_.release();
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

public:
    static bool supports(uint64_t x, uint64_t terms, int step_d, uint32_t witness = 2) {
        if (terms != 2 || (step_d != 1 && step_d != 2)) return false;
        if (witness < 2u || witness > 64u) return false;
        if (x < 16 || x > 250000) return false;
        // Ensure M <= 1024 * kCarryBlk (262,144) so single-CTA sh_cin[1024] holds all blocks!
        if (x + 1 + static_cast<uint64_t>(step_d) > static_cast<uint64_t>(1024 * kCarryBlk)) return false;
        return true;
    }

    CatenaBaseBEngine(uint64_t x, int step_d, int sign_c, const cpp_int& modulus,
                      uint32_t witness, bool use_graphs, uint32_t ext_bits)
        : x_(x), step_d_(step_d), sign_c_(sign_c), ext_bits_(ext_bits),
          witness_(witness), use_graphs_(use_graphs), n_(modulus) {
        const unsigned nbits = boost::multiprecision::msb(n_) + 1;
        unsigned needed_ext = (witness_ == 2u) ? (nbits + 1) : (boost::multiprecision::msb(n_ * witness_) + 1);
        m_ext_ = static_cast<int>((needed_ext + ext_bits_ - 1) / ext_bits_);
        e_ext_ = ext_bits_ * static_cast<uint32_t>(m_ext_);
        radix_power_ = cpp_int(1) << e_ext_;

        n_exp_ = static_cast<int>(x_ + 1ULL);
        M_ = n_exp_ + step_d_;
        const uint64_t B = x_ * (x_ + static_cast<uint64_t>(step_d_));
        K_val_ = (step_d_ == 1) ? (x_ + 1ULL) : ((x_ + 2ULL) * (x_ + 2ULL));
        bd_ = make_baseb_div(B);
        bias0_ = static_cast<int64_t>(((B >> 1) / kP0 + 2ULL) * kP0);
        bias1_ = static_cast<int64_t>(((B >> 1) / kP1 + 2ULL) * kP1);
        bias2_ = static_cast<int64_t>(((B >> 1) / kP2 + 2ULL) * kP2);
#if CSPS_OPT_BASEB_CB128
        carry_blk_ = (M_ <= 65536) ? 128 : 256;
#else
        carry_blk_ = 256;
#endif
        nb_ = (M_ + carry_blk_ - 1) / carry_blk_;

        // Pick shortest smooth linear convolution length L = om * 2^s >= 2*M - 1 (om in {1, 3, 5})
        // Note: om > 1 requires top-fused outer radix (tile_log >= 9, Gu >= 1 => s >= 10).
        const uint64_t min_L = static_cast<uint64_t>(2 * M_ - 1);
        int best_L = std::numeric_limits<int>::max(), best_om = 1, best_s = 5;
        for (int om : {1, 3, 5}) {
            int s = (om == 1) ? 5 : 10;
            const int max_s = (om == 1) ? 19 : ((om == 3) ? 18 : 17);
            while (static_cast<uint64_t>(om) * (1ULL << s) < min_L) ++s;
            if (s > max_s) continue;
            const int cL = om * (1 << s);
            if (cL < best_L || (cL == best_L && om < best_om)) { best_L = cL; best_om = om; best_s = s; }
        }
        L_ = best_L; om_ = best_om; s_ = best_s;

        try {
            ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "bb stream");
            ck(cudaEventCreateWithFlags(&pace_ev_[0], cudaEventDisableTiming), "bb p0");
            ck(cudaEventCreateWithFlags(&pace_ev_[1], cudaEventDisableTiming), "bb p1");
            const std::string layout_mode = detect_layout_mode();
            const bool is_mps = (layout_mode == "mps");

            const size_t sz_L = align256(static_cast<size_t>(L_) * 4);
            const size_t sz_st = align256(static_cast<size_t>(M_) * sizeof(int64_t));
            const size_t sz_mp = align256(static_cast<size_t>(nb_) * sizeof(int64_t));
            const size_t sz_tl = align256(4 * sizeof(int64_t));
            ck(cudaMalloc(&work_slab_, 3 * sz_L + sz_st + sz_mp + sz_tl), "bb slab");
            uint8_t* p = work_slab_;
            r0_ = reinterpret_cast<uint32_t*>(p); p += sz_L;
            r1_ = reinterpret_cast<uint32_t*>(p); p += sz_L;
            r2_ = reinterpret_cast<uint32_t*>(p); p += sz_L;
            d_state_ = reinterpret_cast<int64_t*>(p); p += sz_st;
            d_carries_ = reinterpret_cast<int64_t*>(p); p += sz_mp;
            d_tail_  = reinterpret_cast<int64_t*>(p);

            // Init state = 1 (standard residue domain!)
            ck(cudaMemsetAsync(d_state_, 0, sz_st, stream_), "bb st clr");
            int64_t one64 = 1;
            ck(cudaMemcpyAsync(d_state_, &one64, sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "bb st 1");

            // Quick autotune over tile_log in {10, 11, 12} & top_fuse_C (when L >= 8192 and graphs enabled)
            int dev = 0; cudaDeviceProp prop{};
            ck(cudaGetDevice(&dev), "bb dev");
            ck(cudaGetDeviceProperties(&prop, dev), "bb prop");
            const int sm_count = std::max(1, prop.multiProcessorCount);

            ntt3_.init(om_, s_, 0, is_mps, -1, stream_);
            std::string cache_tag = "default";
            const std::string bb_key = "csps_bb_v1|" + make_gfpps_layout_key(prop, om_, s_, 0, false, layout_mode);
            GfppsLayoutChoice bb_cached{};
            const bool no_auto = (std::getenv("GFPPS_NO_AUTOTUNE") && std::atoi(std::getenv("GFPPS_NO_AUTOTUNE")) != 0);
            bool need_bb_tune = use_graphs_ && !no_auto && s_ >= 11 && L_ >= 16384;
            if (need_bb_tune && lookup_gfpps_layout_cache(bb_key, bb_cached, cache_tag)) {
                const int ctl = bb_cached.tl_full, co3 = bb_cached.occ3_full ? 1 : 0;
                const int cc = (bb_cached.carry_blk == 128) ? 16 : 32;
                ntt3_.init(om_, s_, ctl, is_mps, co3, stream_);
                ntt3_.top_fuse_C = cc;
                need_bb_tune = false;
            }
            if (need_bb_tune) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<int> tls;
                for (int tl : {10, 11, 12}) {
                    if (tl > s_) continue;
                    const int gu = s_ - tl;
                    const bool ok = (gu == 0 && om_ == 1) || (gu >= 1 && ((om_ == 1 && gu <= 7) || (om_ == 3 && gu <= 6) || (om_ == 5 && gu <= 5)));
                    if (ok && !(tl == 10 && L_ > 327680)) tls.push_back(tl);
                }
                if (tls.size() > 1) {
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "bb e0"); ck(cudaEventCreate(&e1), "bb e1");
                    double best_ms = 1e30;
                    int best_tl = ntt3_.tile_log, best_c = ntt3_.top_fuse_C, best_o3 = ntt3_.tile_occ3 ? 1 : 0;
                    const int meas = (L_ <= 131072) ? 32 : 16;
                    for (int tl : tls) {
                        std::vector<int> o3s = (tl >= 11) ? std::vector<int>{0, 1} : std::vector<int>{0};
                        const int gu = s_ - tl;
                        std::vector<int> cs = (gu >= 5 && sm_count >= 128) ? std::vector<int>{16, 32} : std::vector<int>{32};
                        for (int o3 : o3s) {
                            ntt3_.init(om_, s_, tl, is_mps, o3, stream_);
                            for (int c_val : cs) {
                                ntt3_.top_fuse_C = c_val;
                                cudaGraph_t g; cudaGraphExec_t ex;
                                ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "bb tcap");
                                for (int k = 0; k < 4; ++k) launch_step((k & 1) ? witness_ : 1u, nullptr, nullptr, 0u, 0u, stream_);
                                ck(cudaStreamEndCapture(stream_, &g), "bb tend");
                                ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "bb tinst");
                                for (int w = 0; w < 2; ++w) ck(cudaGraphLaunch(ex, stream_), "bb tw");
                                ck(cudaStreamSynchronize(stream_), "bb tws");
                                ck(cudaEventRecord(e0, stream_), "bb te0");
                                for (int it = 0; it < meas; ++it) ck(cudaGraphLaunch(ex, stream_), "bb tm");
                                ck(cudaEventRecord(e1, stream_), "bb te1");
                                ck(cudaEventSynchronize(e1), "bb ts1");
                                float ms = 0.0f; ck(cudaEventElapsedTime(&ms, e0, e1), "bb tel");
                                cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
                                if (ms < best_ms) { best_ms = ms; best_tl = tl; best_c = c_val; best_o3 = o3; }
                            }
                        }
                    }
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                    ntt3_.init(om_, s_, best_tl, is_mps, best_o3, stream_);
                    ntt3_.top_fuse_C = best_c;
                    const double best_us = (best_ms * 1000.0) / (static_cast<double>(meas) * 4.0);
                    save_gfpps_layout_cache_atomic(bb_key, GfppsLayoutChoice{best_tl, best_o3 == 1, best_tl, best_o3 == 1, (best_c == 16) ? 128 : 256, best_us});
                    // Restore state = 1
                    ck(cudaMemsetAsync(d_state_, 0, sz_st, stream_), "bb rst clr");
                    ck(cudaMemcpyAsync(d_state_, &one64, sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "bb rst 1");
                    const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    cache_tag = "autotuned(" + std::to_string(static_cast<int>(tune_ms)) + "ms)";
                }
            }

            pace_bits_ = (L_ <= 65536) ? 2048u : ((L_ <= 196608) ? 1024u : 512u);

            if (use_graphs_) {
                for (int i = 0; i < 2; ++i) {
                    ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "bb cap1");
                    launch_step(i ? witness_ : 1u, nullptr, nullptr, 0u, 0u, stream_);
                    ck(cudaStreamEndCapture(stream_, &graphs_[i]), "bb end1");
                    ck(cudaGraphInstantiate(&exec_[i], graphs_[i], nullptr, nullptr, 0), "bb inst1");
                }
            }
            ck(cudaStreamSynchronize(stream_), "bb init sync");
            std::cout << "montgomery: ext_radix_bits=" << ext_bits_ << ", ext_limbs=" << m_ext_
                      << ", int_limbs=" << M_ << ", base_B=" << bd_.B << ", ntt_length=" << L_
                      << ", engine=1.0conv-baseB-3prime"
                      << ", layout=t" << ntt3_.tile_log << "/o" << (ntt3_.tile_occ3 ? 3 : 2)
                      << "/c" << ntt3_.top_fuse_C << ", mode=" << layout_mode << ", cache=" << cache_tag
                      << ", graphs=" << (use_graphs_ ? "yes" : "no") << "\n";
        } catch (...) { release(); throw; }
    }

    ~CatenaBaseBEngine() { release(); }
    int size() const { return m_ext_; }
    const cpp_int& r() const { return radix_power_; }
    uint32_t pace_bits() const { return pace_bits_; }

    void ensure_baseB_pows() {
#ifndef CSPS_USE_GMP
        if (!baseB_pows_.empty()) return;
        baseB_pows_.push_back(cpp_int(bd_.B));
        size_t span = 1;
        while (span * 2 < static_cast<size_t>(M_)) {
            baseB_pows_.push_back(fast_mul_cpu(baseB_pows_.back(), baseB_pows_.back()));
            span <<= 1;
        }
#endif
    }

    void ensure_barrett_mu() {
        if (has_barrett_mu_) return;
        const uint32_t nbits = static_cast<uint32_t>(boost::multiprecision::msb(n_) + 1);
        cpp_int x = fast_newton_recip(n_, e_ext_ + 16u);
        cpp_int mu = x >> 16u;
        cpp_int two_pow = cpp_int(1) << (e_ext_ + nbits);
        cpp_int rem = two_pow - fast_mul_cpu(mu, n_);
        while (rem < 0) { --mu; rem += n_; }
        while (rem >= n_) { ++mu; rem -= n_; }
        barrett_mu_ = std::move(mu);
        barrett_nbits_ = nbits;
        has_barrett_mu_ = true;
    }

    void ensure_n_neg_inv() {
        if (has_n_neg_inv_) return;
        cpp_int inv = 1;
        for (uint32_t k = 1; k < e_ext_;) {
            uint32_t next = std::min(e_ext_, k * 2u);
            cpp_int two_n = cpp_int(1) << next;
            cpp_int mk = two_n - 1;
            cpp_int prod = fast_mul_cpu(n_ & mk, inv) & mk;
            cpp_int factor = (two_n + 2 - prod) & mk;
            inv = fast_mul_cpu(inv, factor) & mk;
            k = next;
        }
        n_neg_inv_ = (cpp_int(1) << e_ext_) - inv;
        has_n_neg_inv_ = true;
    }

    // Set state from CSPS0001 external Montgomery residue (X * R_ext mod N) -> standard domain X mod N!
    void set_ext_mont(const cpp_int& mont_val) {
        check();
        cpp_int std_val;
#ifdef CSPS_USE_GMP
        if (!has_r_mod_) { r_mod_ = pow2_mod_fast(e_ext_, n_); has_r_mod_ = true; }
        cpp_int r_inv = csps_host::inv_mod_gmp(r_mod_, n_);
        std_val = csps_host::mul_mod_gmp(mont_val, r_inv, n_);
#else
        if (mont_val == 0) {
            std_val = 0;
        } else {
            // Exact CPU Montgomery REDC using cached -N^{-1} mod 2^{e_ext_} (2 fast_mul_cpu, ZERO % n_!)
            ensure_n_neg_inv();
            cpp_int mask = (cpp_int(1) << e_ext_) - 1;
            cpp_int m = fast_mul_cpu(mont_val & mask, n_neg_inv_) & mask;
            std_val = (mont_val + fast_mul_cpu(m, n_)) >> e_ext_;
            while (std_val >= n_) std_val -= n_;
        }
#endif
        ensure_baseB_pows();
        std::vector<int64_t> digs;
        cpp_int_to_baseB_cached(std_val, bd_.B, static_cast<size_t>(M_), baseB_pows_, digs);
        ck(cudaMemcpyAsync(d_state_, digs.data(), static_cast<size_t>(M_) * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "bb set");
        ck(cudaStreamSynchronize(stream_), "bb set sync");
    }

    bool prepare_win64(const std::vector<uint64_t>& exp_msb_words, uint32_t start_bit) {
        if (!use_graphs_ || exp_msb_words.empty()) return false;
        if (exp_msb_words.size() > d_exp_words_cap_) {
            if (exec_win64_) { cudaGraphExecDestroy(exec_win64_); exec_win64_ = nullptr; }
            if (graph_win64_) { cudaGraphDestroy(graph_win64_); graph_win64_ = nullptr; }
            have_win64_ = false;
            if (d_exp_msb_) { cudaFree(d_exp_msb_); d_exp_msb_ = nullptr; }
            d_exp_words_cap_ = exp_msb_words.size();
            ck(cudaMalloc(&d_exp_msb_, d_exp_words_cap_ * sizeof(uint64_t)), "bb d_exp_msb");
        }
        if (!d_bit_cursor_) ck(cudaMalloc(&d_bit_cursor_, sizeof(uint32_t)), "bb d_bit_cursor");
        ck(cudaMemcpyAsync(d_exp_msb_, exp_msb_words.data(), exp_msb_words.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "bb up exp");
        ck(cudaMemcpyAsync(d_bit_cursor_, &start_bit, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "bb up cur");
        if (!have_win64_) {
            ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "bb cap64");
            for (uint32_t k = 0; k < 64u; ++k) {
                launch_step(1u, d_exp_msb_, d_bit_cursor_, k, (k == 63u) ? 64u : 0u, stream_);
            }
            ck(cudaStreamEndCapture(stream_, &graph_win64_), "bb end64");
            ck(cudaGraphInstantiate(&exec_win64_, graph_win64_, nullptr, nullptr, 0), "bb inst64");
            have_win64_ = true;
        }
        return true;
    }

    void set_win64_cursor(uint32_t bit_pos) {
        if (d_bit_cursor_) ck(cudaMemcpyAsync(d_bit_cursor_, &bit_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "bb set cur");
    }

    bool step_win64() {
        if (!have_win64_) return false;
        ck(cudaGraphLaunch(exec_win64_, stream_), "bb launch64");
        return true;
    }

    void step(bool multiply) {
        if (exec_[multiply ? 1 : 0]) ck(cudaGraphLaunch(exec_[multiply ? 1 : 0], stream_), "bb launch1");
        else launch_step(multiply ? witness_ : 1u, nullptr, nullptr, 0u, 0u, stream_);
    }

    void pace() {
        ck(cudaEventRecord(pace_ev_[pace_slot_], stream_), "bb pace rec");
        pace_armed_[pace_slot_] = true;
        const int prev = pace_slot_ ^ 1;
        if (pace_armed_[prev]) { ck(cudaEventSynchronize(pace_ev_[prev]), "bb pace sync"); pace_armed_[prev] = false; }
        pace_slot_ = prev;
    }

    void check() {
        pace_armed_[0] = pace_armed_[1] = false;
        ck(cudaGetLastError(), "bb last launch");
        ck(cudaStreamSynchronize(stream_), "bb sync");
    }

    cpp_int decode() {
        check();
        std::vector<int64_t> digs(M_);
        ck(cudaMemcpyAsync(digs.data(), d_state_, static_cast<size_t>(M_) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "bb rd");
        ck(cudaStreamSynchronize(stream_), "bb rd sync");
        // Exact O(M) mod N using N = K * B^n + c (zero big division!):
        //   Carry-normalize digs[0..n-1] into [0, B), divide tiny top by K -> top = q*K + r,
        //   then X === lo + r*B^n - q*c (mod N), guaranteed within [-N, 2N)!
        const int64_t Bs = static_cast<int64_t>(bd_.B);
        std::vector<int64_t> lo_d(M_, 0);
        int64_t carry = 0;
        for (int i = 0; i < n_exp_; ++i) {
            int64_t v = digs[i] + carry;
            carry = 0;
            while (v < 0) { v += Bs; --carry; }
            while (v >= Bs) { v -= Bs; ++carry; }
            lo_d[i] = v;
        }
        cpp_int top = cpp_int(carry) + cpp_int(digs[n_exp_]);
        if (step_d_ == 2) top += cpp_int(digs[n_exp_ + 1]) * cpp_int(bd_.B);
        cpp_int q, r;
        boost::multiprecision::divide_qr(top, cpp_int(K_val_), q, r);
        if (r < 0) { r += cpp_int(K_val_); --q; }
        const uint64_t ru = static_cast<uint64_t>(r);
        lo_d[n_exp_] = static_cast<int64_t>(ru % bd_.B);
        if (step_d_ == 2) lo_d[n_exp_ + 1] = static_cast<int64_t>(ru / bd_.B);

        ensure_baseB_pows();
        cpp_int v = baseB_to_cpp_int_cached(lo_d, bd_.B, baseB_pows_);
        if (sign_c_ > 0) v -= q;
        else             v += q;
        while (v < 0) v += n_;
        while (v >= n_) v -= n_;
        return v;
    }

    cpp_int get_ext_mont() {
        cpp_int std_val = decode();
        if (std_val == 0) return 0;
#ifdef CSPS_USE_GMP
        if (!has_r_mod_) { r_mod_ = pow2_mod_fast(e_ext_, n_); has_r_mod_ = true; }
        return csps_host::mul_mod_gmp(std_val, r_mod_, n_);
#else
        // Exact O(M log M) Barrett mod N for (std_val << e_ext_) mod N (2 fast_mul_cpu, ZERO % n_!)
        ensure_barrett_mu();
        cpp_int q = fast_mul_cpu(std_val, barrett_mu_) >> barrett_nbits_;
        cpp_int rem = (std_val << e_ext_) - fast_mul_cpu(q, n_);
        while (rem < 0) rem += n_;
        while (rem >= n_) rem -= n_;
        return rem;
#endif
    }
};

} // namespace catena_baseb
