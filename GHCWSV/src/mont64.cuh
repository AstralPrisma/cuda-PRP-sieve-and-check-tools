// SPDX-License-Identifier: GPL-2.0-or-later
// GHCWSV v1.7 exact 64-bit modular arithmetic (zero-CALL Newton-Barrett, mm44, mm64, Shoup64, 3-IMAD Shift-Barrett).
#pragma once

__device__ __forceinline__ float d_rcp_approx_f32(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 3-step (3*n)^2 Newton-Hensel inverse: exact -n^{-1} mod 2^64 for any odd n.
__device__ __forceinline__ uint64_t d_mont64_ninv(uint64_t n) {
    uint32_t x32 = (3u * static_cast<uint32_t>(n)) ^ 2u;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    x32 *= 2u - static_cast<uint32_t>(n) * x32;
    uint64_t x = static_cast<uint64_t>(x32);
    x *= 2ULL - n * x;
    return 0ULL - x;
}

// Pure __umul64hi Montgomery multiplication for ALL odd p < 2^62 (a, b < p -> exact in [0, p)).
__device__ __forceinline__ uint64_t mm64_mul(uint64_t a, uint64_t b, uint64_t p, uint64_t ni64) {
    const uint64_t lo = a * b;
    const uint64_t hi = __umul64hi(a, b);
    const uint64_t t = lo * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = hi + th + static_cast<uint64_t>(lo != 0ULL);
    return (v >= p) ? (v - p) : v;
}

__device__ __forceinline__ uint64_t mm64_red(uint64_t a, uint64_t p, uint64_t ni64) {
    const uint64_t t = a * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = th + static_cast<uint64_t>(a != 0ULL);
    return (v >= p) ? (v - p) : v;
}

// Exact 32-bit-limb Montgomery multiplication for odd p < 2^44 (a, b < p -> exact in [0, p)).
__device__ __forceinline__ uint64_t mm44_mul(uint64_t a, uint64_t b, uint64_t p, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b);
    const uint32_t b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(p);
    const uint32_t n1 = static_cast<uint32_t>(p >> 32);

    const uint64_t p00 = static_cast<uint64_t>(a0) * b0;
    const uint64_t cross = (p00 >> 32)
                         + static_cast<uint64_t>(a0) * b1
                         + static_cast<uint64_t>(a1) * b0;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    uint32_t t1 = static_cast<uint32_t>(cross);
    uint64_t t2 = (cross >> 32) + static_cast<uint64_t>(a1) * b1;

    const uint32_t m0 = t0 * ni32;
    const uint64_t u0 = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(t1)
                      + static_cast<uint64_t>(m0) * n1
                      + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1);
    t2 += (u1 >> 32);

    const uint32_t m1 = t1 * ni32;
    const uint64_t v0 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m1) * n0;
    uint64_t r = t2 + static_cast<uint64_t>(m1) * n1 + (v0 >> 32);
    if (r >= p) r -= p;
    return r;
}

template <bool Fast44>
__device__ __forceinline__ uint64_t gh_mm(uint64_t a, uint64_t b, uint64_t p, uint64_t ni64) {
    if constexpr (Fast44) return mm44_mul(a, b, p, static_cast<uint32_t>(ni64));
    else return mm64_mul(a, b, p, ni64);
}

template <bool Fast44>
__device__ __forceinline__ uint64_t gh_pow_mont(uint64_t x, uint64_t e, uint64_t rmod, uint64_t p, uint64_t ni64) {
    uint64_t r = rmod;
    while (e) {
        if (e & 1ULL) r = gh_mm<Fast44>(r, x, p, ni64);
        e >>= 1;
        if (e) x = gh_mm<Fast44>(x, x, p, ni64);
    }
    return r;
}

// Carry-safe 64-bit Shoup lazy multiplication (exact for ALL p < 2^62, r < 2p -> [0, 2p)).
__device__ __forceinline__ uint64_t shoup64_lazy1(uint64_t r, uint64_t c, uint64_t w, uint64_t neg_p) {
    const uint64_t q = __umul64hi(r, w);
    return r * c + q * neg_p;
}

// Zero-CALL Newton reciprocal x2 ≈ 2^(63+S)/p (in [2^63, 2^64)) using 1-cycle rcp.approx.f32.
__device__ __forceinline__ uint64_t newton64_x2(uint64_t p, int& out_s) {
    const int s = __clzll(p);
    out_s = s;
    const uint64_t dn = p << s;
    const uint32_t d_hi = static_cast<uint32_t>(dn >> 32);
    const uint32_t d_lo = static_cast<uint32_t>(dn);
    const uint32_t x0 = static_cast<uint32_t>(d_rcp_approx_f32(static_cast<float>(d_hi)) * 4611686018427387904.0f);
    const uint64_t p1 = static_cast<uint64_t>(d_hi) * x0 + ((static_cast<uint64_t>(d_lo) * x0) >> 32);
    const int64_t e1 = static_cast<int64_t>((UINT64_C(1) << 62) - p1);
    const int64_t corr1 = (static_cast<int64_t>(x0) * (e1 >> 10)) >> 19;
    const uint64_t x1 = (static_cast<uint64_t>(x0) << 33) + static_cast<uint64_t>(corr1);
    const uint64_t p2 = __umul64hi(dn, x1);
    const int64_t e2 = static_cast<int64_t>((UINT64_C(1) << 63) - p2);
    const bool neg2 = (e2 < 0);
    const uint64_t ae2 = neg2 ? static_cast<uint64_t>(-e2) : static_cast<uint64_t>(e2);
    const uint64_t delta2 = __umul64hi(x1, ae2 << 1);
    return neg2 ? (x1 - delta2) : (x1 + delta2);
}

// Exact a * 2^64 mod p (0 <= a < p < 2^62) using shared newton64_x2 (0 divisions, 0 r2 needed!).
__device__ __forceinline__ uint64_t newton64_to_mont(uint64_t a, uint64_t p, uint64_t x2, int s) {
    if (a == 0ULL) return 0ULL;
    const uint64_t u = a << s;
    const uint64_t u_lo = u * x2;
    const uint64_t q = (__umul64hi(u, x2) << 1) | (u_lo >> 63);
    int64_t rem_s = static_cast<int64_t>(UINT64_C(0) - q * p);
    if (rem_s < 0) {
        do { rem_s += static_cast<int64_t>(p); } while (rem_s < 0);
    } else if (rem_s >= static_cast<int64_t>(p)) {
        do { rem_s -= static_cast<int64_t>(p); } while (rem_s >= static_cast<int64_t>(p));
    }
    return static_cast<uint64_t>(rem_s);
}

// Exact floor(a * 2^64 / p) for Shoup64 (0 <= a < p < 2^62).
__device__ __forceinline__ uint64_t newton64_shoup_q(uint64_t a, uint64_t p, uint64_t x2, int s) {
    if (a == 0ULL) return 0ULL;
    const uint64_t u = a << s;
    const uint64_t u_lo = u * x2;
    uint64_t q = (__umul64hi(u, x2) << 1) | (u_lo >> 63);
    int64_t rem_s = static_cast<int64_t>(UINT64_C(0) - q * p);
    if (rem_s < 0) {
        do { --q; rem_s += static_cast<int64_t>(p); } while (rem_s < 0);
    } else if (rem_s >= static_cast<int64_t>(p)) {
        do { ++q; rem_s -= static_cast<int64_t>(p); } while (rem_s >= static_cast<int64_t>(p));
    }
    return q;
}

// Exact R31 = floor(2^(S+31) / p) in [2^31, 2^32-1] where S = 64 - clzll(p) (0 divisions!).
__device__ __forceinline__ uint32_t newton_r31_exact(uint64_t p, uint64_t x2, int s) {
    const uint64_t dn = p << s;
    uint32_t r31 = static_cast<uint32_t>(x2 >> 32);
    while (__umul64hi(dn, static_cast<uint64_t>(r31)) >= (UINT64_C(1) << 31)) --r31;
    while (r31 < 0xFFFFFFFFu && __umul64hi(dn, static_cast<uint64_t>(r31) + 1ULL) < (UINT64_C(1) << 31)) ++r31;
    return r31;
}

// Exact 3-IMAD Shift-Barrett: (val << g) mod p for ALL odd p in [3, 2^62-1], val in [0, p-1], 1 <= g <= min(31, S-1).
// Proven: 0 <= (val * 2^g) - q * p < 3 * p < 2^64, so 64-bit unsigned subtraction is bit-exact!
__device__ __forceinline__ uint64_t shift_barrett_step(
    uint64_t val, uint32_t g, uint32_t S, uint32_t r31, uint64_t p) {
    const uint32_t h = static_cast<uint32_t>(val >> (S - 1u - g));
    const uint32_t q = __umulhi(h, r31);
    uint64_t r = (val << g) - static_cast<uint64_t>(q) * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

// Exact multi-chunk wrapper for arbitrary gap g >= 1 (single 3-IMAD step whenever g <= min(31, S-1)).
__device__ __forceinline__ uint64_t shift_barrett_any(
    uint64_t val, uint32_t g, uint32_t S, uint32_t r31, uint64_t p) {
    const uint32_t max_g = (S > 32u) ? 31u : (S - 1u);
    if (g <= max_g) return shift_barrett_step(val, g, S, r31, p);
    while (g > max_g) {
        val = shift_barrett_step(val, max_g, S, r31, p);
        g -= max_g;
    }
    return shift_barrett_step(val, g, S, r31, p);
}
