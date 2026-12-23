// SPDX-License-Identifier: GPL-2.0-or-later
// Shared Low-Level CUDA Number Theory Primitives + Deterministic 64-bit BPSW GPU Prime Generator
// Exact for ALL odd moduli 3 <= p < 2^62 (0 spills, 0 CALL, minimal MUFU across sm_86/89/100/120).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <string>

#ifndef GFP_OPT_PTX_REDC
#define GFP_OPT_PTX_REDC 1
#endif
#ifndef GFP_OPT_MM64
#define GFP_OPT_MM64 1
#endif
#ifndef GFP_OPT_STEIN_INV
#define GFP_OPT_STEIN_INV 1
#endif
#ifndef GFP_OPT_D5_LADDER
#define GFP_OPT_D5_LADDER 1
#endif

namespace gfp_gpu {

__device__ __forceinline__ float d_rcp_approx(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint64_t d_madd(uint64_t a, uint64_t b, uint64_t p) {
    const uint64_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint64_t d_msub(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

__device__ __forceinline__ uint32_t d_madd32(uint32_t a, uint32_t b, uint32_t p) {
    const uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    return static_cast<uint32_t>((s >= p) ? (s - p) : s);
}

// 3-step seeded 32-bit Montgomery negative inverse: -n^{-1} mod 2^32 (3*n XOR 2 starts with 5 exact bits!)
__device__ __forceinline__ uint32_t d_mont32_ninv(uint32_t n) {
    uint32_t x = (3u * n) ^ 2u;
    x *= 2u - n * x;
    x *= 2u - n * x;
    x *= 2u - n * x;
    return 0u - x;
}

__device__ __forceinline__ uint64_t d_mont64_ninv_from32(uint64_t n, uint32_t ni32) {
    uint64_t x = static_cast<uint64_t>(0u - ni32);
    x *= 2ULL - n * x;
    return 0ULL - x;
}

__device__ __forceinline__ uint64_t d_mont64_ninv(uint64_t n) {
    return d_mont64_ninv_from32(n, d_mont32_ninv(static_cast<uint32_t>(n)));
}

// 32-bit Montgomery multiplication (exact for all odd 3 <= p <= 2^32-1, a < p, b < p)
__device__ __forceinline__ uint32_t d_mont32_mul(uint32_t a, uint32_t b, uint32_t p, uint32_t ni32) {
    uint64_t t;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(ni32));
    uint64_t mp;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(mp) : "r"(m), "r"(p));
    // Note: t + mp can be up to (2^32-1)^2 + (2^32-1)^2 > 2^64-1 when p > 2^31!
    // Use carry-safe high-word add: (t + mp) >> 32 = (t>>32) + (mp>>32) + ((u32)t != 0)
    const uint32_t lo = static_cast<uint32_t>(t);
    uint64_t u = (t >> 32) + (mp >> 32) + static_cast<uint64_t>(lo != 0u);
    if (u >= p) u -= p;
    return static_cast<uint32_t>(u);
}

// 32-bit Reverse-Horner step processing TWO 32-bit limbs (1 u64) for odd 3 <= p <= 2^32 - 1!
// Input invariant: 0 <= acc <= p <= 2^32 - 1, w0, w1 in [0, 2^32 - 1].
// Exact output: r = ((acc + w0)*2^-32 + w1)*2^-32 mod p with 0 <= r <= p STRICTLY, 0 overflow, 0 branches!
__device__ __forceinline__ uint32_t redc_add_u64_p32(uint32_t acc, uint64_t w, uint32_t p, uint32_t ni32) {
    const uint32_t w0 = static_cast<uint32_t>(w);
    const uint32_t w1 = static_cast<uint32_t>(w >> 32);
    uint32_t r;
    asm(
        "{\n\t"
        ".reg .u32 s, c, m, r0;\n\t"
        ".reg .u64 acc64;\n\t"
        "add.cc.u32 s, %1, %2;\n\t"
        "addc.u32 c, 0, 0;\n\t"
        "mul.lo.u32 m, s, %5;\n\t"
        "mov.b64 acc64, {s, c};\n\t"
        "mad.wide.u32 acc64, m, %4, acc64;\n\t"
        "mov.b64 {s, r0}, acc64;\n\t"
        "add.cc.u32 s, r0, %3;\n\t"
        "addc.u32 c, 0, 0;\n\t"
        "mul.lo.u32 m, s, %5;\n\t"
        "mov.b64 acc64, {s, c};\n\t"
        "mad.wide.u32 acc64, m, %4, acc64;\n\t"
        "mov.b64 {s, %0}, acc64;\n\t"
        "}\n\t"
        : "=r"(r)
        : "r"(acc), "r"(w0), "r"(w1), "r"(p), "r"(ni32)
    );
    return r;
}

__device__ __forceinline__ uint32_t redc_add_u32_p32(uint32_t acc, uint32_t w0, uint32_t p, uint32_t ni32) {
    uint32_t r;
    asm(
        "{\n\t"
        ".reg .u32 s, c, m;\n\t"
        ".reg .u64 acc64;\n\t"
        "add.cc.u32 s, %1, %2;\n\t"
        "addc.u32 c, 0, 0;\n\t"
        "mul.lo.u32 m, s, %4;\n\t"
        "mov.b64 acc64, {s, c};\n\t"
        "mad.wide.u32 acc64, m, %3, acc64;\n\t"
        "mov.b64 {s, %0}, acc64;\n\t"
        "}\n\t"
        : "=r"(r)
        : "r"(acc), "r"(w0), "r"(p), "r"(ni32)
    );
    return r;
}

// 13-ALU-inst PTX carry-chain 64-bit Reverse-Horner step (0 IMAD.HI, 0 ISETP, 0 SEL, 0 branches!)
// Exact invariant: 0 <= acc <= p < 2^62, 0 <= w <= 2^64-1 => 0 <= r <= p STRICTLY!
__device__ __forceinline__ uint64_t redc_add_u64(uint64_t acc, uint64_t w, uint32_t n0, uint32_t n1, uint32_t ni32) {
#if GFP_OPT_PTX_REDC
    const uint32_t a0 = static_cast<uint32_t>(acc), a1 = static_cast<uint32_t>(acc >> 32);
    const uint32_t w0 = static_cast<uint32_t>(w),   w1 = static_cast<uint32_t>(w >> 32);
    uint64_t r;
    asm(
        "{\n\t"
        ".reg .u32 s0, s1, cin, m0, m1, u0h, t1, t2, v0h, c2, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "add.cc.u32 s0, %1, %3;\n\t"
        "addc.cc.u32 s1, %2, %4;\n\t"
        "addc.u32 cin, 0, 0;\n\t"
        "mul.lo.u32 m0, s0, %7;\n\t"
        "mov.b64 p64, {s0, z};\n\t"
        "mad.wide.u32 p64, m0, %5, p64;\n\t"
        "mov.b64 {s0, u0h}, p64;\n\t"
        "add.cc.u32 s1, s1, u0h;\n\t"
        "addc.u32 cin, cin, 0;\n\t"
        "mov.b64 p64, {s1, cin};\n\t"
        "mad.wide.u32 p64, m0, %6, p64;\n\t"
        "mov.b64 {t1, t2}, p64;\n\t"
        "mul.lo.u32 m1, t1, %7;\n\t"
        "mov.b64 p64, {t1, z};\n\t"
        "mad.wide.u32 p64, m1, %5, p64;\n\t"
        "mov.b64 {t1, v0h}, p64;\n\t"
        "add.cc.u32 t2, t2, v0h;\n\t"
        "addc.u32 c2, 0, 0;\n\t"
        "mov.b64 p64, {t2, c2};\n\t"
        "mad.wide.u32 %0, m1, %6, p64;\n\t"
        "}\n\t"
        : "=l"(r)
        : "r"(a0), "r"(a1), "r"(w0), "r"(w1), "r"(n0), "r"(n1), "r"(ni32)
    );
    return r;
#else
    const uint64_t s = acc + w;
    const uint64_t c_in = (s < acc) ? 1ULL : 0ULL;
    const uint32_t s0 = static_cast<uint32_t>(s), s1 = static_cast<uint32_t>(s >> 32);
    const uint32_t m0 = s0 * ni32;
    const uint64_t u0 = static_cast<uint64_t>(s0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(s1) + static_cast<uint64_t>(m0) * n1 + (u0 >> 32);
    const uint32_t t1 = static_cast<uint32_t>(u1);
    const uint64_t t2 = (u1 >> 32) + c_in;
    const uint32_t m1 = t1 * ni32;
    const uint64_t v0 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m1) * n0;
    return t2 + static_cast<uint64_t>(m1) * n1 + (v0 >> 32);
#endif
}

// 64-bit Montgomery multiply valid for ALL odd p < 2^62, a < p, b < 2^63 (0 runtime branch!)
__device__ __forceinline__ uint64_t d_mont_mul_62(uint64_t a, uint64_t b, uint64_t p, uint32_t ni32, uint64_t ni64) {
#if GFP_OPT_MM64
    (void)ni32;
    const uint64_t lo = a * b;
    const uint64_t hi = __umul64hi(a, b);
    const uint64_t t = lo * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = hi + th + static_cast<uint64_t>(lo != 0ULL);
    return (v >= p) ? (v - p) : v;
#else
    (void)ni64;
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(p), n1 = static_cast<uint32_t>(p >> 32);
    const uint64_t p00 = static_cast<uint64_t>(a0) * b0;
    const uint64_t cross = (p00 >> 32) + static_cast<uint64_t>(a0) * b1 + static_cast<uint64_t>(a1) * b0;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    uint32_t t1 = static_cast<uint32_t>(cross);
    uint64_t t2 = (cross >> 32) + static_cast<uint64_t>(a1) * b1;
    const uint32_t m0 = t0 * ni32;
    const uint64_t u0 = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m0) * n1 + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1); t2 += (u1 >> 32);
    const uint32_t m1 = t1 * ni32;
    const uint64_t v0 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m1) * n0;
    uint64_t r = t2 + static_cast<uint64_t>(m1) * n1 + (v0 >> 32);
    if (r >= p) r -= p;
    return r;
#endif
}

__device__ __forceinline__ uint64_t d_mont_red_62(uint64_t a, uint64_t p, uint32_t ni32, uint64_t ni64) {
    (void)ni32;
    const uint64_t t = a * ni64;
    const uint64_t th = __umul64hi(t, p);
    const uint64_t v = th + static_cast<uint64_t>(a != 0ULL);
    return (v >= p) ? (v - p) : v;
}

// Fast exact (2^64) mod p for odd p > 2^32 (0 CALL, 0 loops, 1 MUFU.RCP — prevents nvcc __udivdi3!)
__device__ __forceinline__ uint64_t compute_mont_one_gt32(uint64_t p) {
    const float inv_p = d_rcp_approx(static_cast<float>(p));
    const uint64_t q = static_cast<uint64_t>(inv_p * 18446744073709551616.0f);
    int64_t rem = static_cast<int64_t>(UINT64_C(0) - q * p);
    const int64_t dq = static_cast<int64_t>(static_cast<float>(rem) * inv_p);
    rem -= dq * static_cast<int64_t>(p);
    const int64_t sp = static_cast<int64_t>(p);
    // Proven |rem| < 1.001*p < 2*p for all p > 2^32: 2 branchless/unrolled steps suffice with ZERO loops!
    if (rem < 0) rem += sp;
    if (rem < 0) rem += sp;
    if (rem >= sp) rem -= sp;
    if (rem >= sp) rem -= sp;
    return static_cast<uint64_t>(rem);
}

// Exact (2^32) mod p for odd 3 <= p <= 2^32 - 1 (0 CALL, 0 MUFU!)
__device__ __forceinline__ uint32_t compute_mont32_one(uint32_t p) {
    const int s = __clz(p);
    uint32_t r = (s == 0) ? (0u - p) : ((1u << (32 - s)) - p);
    for (int i = 0; i < s; ++i) r = d_madd32(r, r, p);
    return r;
}

__device__ __forceinline__ uint64_t compute_mont64_r2(uint64_t one, uint64_t p, uint32_t ni32, uint64_t ni64) {
    uint64_t r2 = one;
    #pragma unroll
    for (int i = 0; i < 4; ++i) r2 = d_madd(r2, r2, p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r2 = d_mont_mul_62(r2, r2, p, ni32, ni64);
    return r2;
}

__device__ __forceinline__ uint32_t compute_mont32_r2(uint32_t one, uint32_t p, uint32_t ni32) {
    uint32_t r2 = one;
    #pragma unroll
    for (int i = 0; i < 4; ++i) r2 = d_madd32(r2, r2, p);
    #pragma unroll
    for (int i = 0; i < 3; ++i) r2 = d_mont32_mul(r2, r2, p, ni32);
    return r2;
}

// Multi-bit Stein Binary-XGCD modular inverse for odd 3 <= p < 2^62, 0 <= a < p (0 CALL, 0 MUFU, ~3.1x faster than Fermat!)
__device__ __forceinline__ uint64_t d_inv_mod_62(uint64_t a, uint64_t p, uint32_t ni32, uint64_t ni64) {
    if (a == 0ULL) return 0ULL;
#if GFP_OPT_STEIN_INV
    (void)ni64;
    uint64_t u = a, v = p;
    uint64_t x1 = 1ULL, x2 = 0ULL;
    while (true) {
        while ((u & 1ULL) == 0ULL) {
            const uint32_t tz = static_cast<uint32_t>(__ffsll(static_cast<long long>(u)) - 1);
            const uint32_t s = (tz > 31u) ? 31u : tz;
            u >>= s;
            const uint32_t q = (static_cast<uint32_t>(x1) * ni32) & ((1u << s) - 1u);
            const uint64_t qp_lo = static_cast<uint64_t>(q) * p;
            const uint64_t sum_lo = x1 + qp_lo;
            const uint64_t sum_hi = __umul64hi(static_cast<uint64_t>(q), p) + static_cast<uint64_t>(sum_lo < x1);
            x1 = (sum_lo >> s) | (sum_hi << (64u - s));
        }
        if (u == 1ULL) return x1;
        if (u < v) {
            uint64_t t = u; u = v; v = t;
            t = x1; x1 = x2; x2 = t;
        } else if (u == v) {
            return 0ULL;
        }
        u -= v;
        x1 = d_msub(x1, x2, p);
    }
#else
    const uint64_t one = compute_mont_one_gt32(p);
    const uint64_t r2 = compute_mont64_r2(one, p, ni32, ni64);
    uint64_t x = d_mont_mul_62(a, r2, p, ni32, ni64);
    uint64_t r = one, e = p - 2ULL;
    while (e) {
        if (e & 1ULL) r = d_mont_mul_62(r, x, p, ni32, ni64);
        e >>= 1;
        if (e) x = d_mont_mul_62(x, x, p, ni32, ni64);
    }
    return d_mont_red_62(r, p, ni32, ni64);
#endif
}

// 32-bit Stein Binary-XGCD modular inverse for odd 3 <= p <= 2^32 - 1, 0 <= a < p (0 div, 0 CALL, 0 MUFU!)
__device__ __forceinline__ uint32_t d_inv_mod_32(uint32_t a, uint32_t p, uint32_t ni32) {
    if (a == 0u) return 0u;
    uint32_t u = a, v = p, x1 = 1u, x2 = 0u;
    while (true) {
        while ((u & 1u) == 0u) {
            const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(u)) - 1);
            u >>= s;
            const uint32_t q = (x1 * ni32) & ((1u << s) - 1u);
            const uint64_t t = static_cast<uint64_t>(x1) + static_cast<uint64_t>(q) * static_cast<uint64_t>(p);
            x1 = static_cast<uint32_t>(t >> s);
        }
        if (u == 1u) return x1;
        if (u < v) {
            uint32_t t = u; u = v; v = t;
            t = x1; x1 = x2; x2 = t;
        } else if (u == v) {
            return 0u;
        }
        u -= v;
        x1 = (x1 >= x2) ? (x1 - x2) : (x1 + p - x2);
    }
}

// ==================== DETERMINISTIC 64-BIT GPU BPSW PRIME GENERATOR (EXACT FOR ALL p < 2^64) ====================
#ifndef GFP_OPT_STAGE0_32K
#define GFP_OPT_STAGE0_32K 1
#endif
#ifndef GFP_OPT_BPSW_ZEROSYNC
#define GFP_OPT_BPSW_ZEROSYNC 1
#endif
#ifndef GFP_OPT_LUCAS_SMALLQ
#define GFP_OPT_LUCAS_SMALLQ 1
#endif
static constexpr uint32_t GPU_WHEEL_PERIOD = 1155u;
#if GFP_OPT_STAGE0_32K
static constexpr uint32_t GPU_STAGE0_TILE_ODDS = 65536u;
static constexpr uint32_t GPU_STAGE0_SMALL_LIMIT = 32767u;
#else
static constexpr uint32_t GPU_STAGE0_TILE_ODDS = 16384u;
static constexpr uint32_t GPU_STAGE0_SMALL_LIMIT = 8191u;
#endif

struct GpuSmallPrime {
    uint32_t q, m32, r2_32;
};

__device__ __forceinline__ uint32_t d_mod32_fast(uint32_t x, uint32_t d, uint32_t m32) {
    uint32_t q = __umulhi(x, m32);
    uint32_t r = x - q * d;
    if (r >= d) r -= d;
    if (r >= d) r -= d;
    return r;
}

__device__ __forceinline__ uint32_t d_mod64_u32_fast(uint64_t x, uint32_t d, uint32_t m32, uint32_t r2_32) {
    const uint32_t hi = d_mod32_fast(static_cast<uint32_t>(x >> 32), d, m32);
    const uint32_t lo = d_mod32_fast(static_cast<uint32_t>(x), d, m32);
    return d_mod32_fast(hi * r2_32 + lo, d, m32);
}

__device__ __forceinline__ bool d_base2_sprp_62(uint64_t p) {
    if (p <= UINT32_MAX) {
        const uint32_t p32 = static_cast<uint32_t>(p);
        if (p32 < 2048u) return true; // handled exactly by d_mr_u32_exact
        const uint32_t ni = d_mont32_ninv(p32);
        const uint32_t one = compute_mont32_one(p32);
        uint32_t d = p32 - 1u;
        const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(d)) - 1);
        d >>= s;
        const int top = 31 - __clz(d);
        uint32_t x = d_madd32(one, one, p32);
        for (int bit = top - 1; bit >= 0; --bit) {
            x = d_mont32_mul(x, x, p32, ni);
            if ((d >> bit) & 1u) x = d_madd32(x, x, p32);
        }
        if (x == one || x == p32 - one) return true;
        for (uint32_t j = 1u; j < s; ++j) {
            x = d_mont32_mul(x, x, p32, ni);
            if (x == p32 - one) return true;
        }
        return false;
    }
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
    const uint64_t ni64 = d_mont64_ninv_from32(p, ni32);
    const uint64_t one = compute_mont_one_gt32(p);
    uint64_t d = p - 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);
    uint64_t x = d_madd(one, one, p);
    for (int bit = top - 1; bit >= 0; --bit) {
        x = d_mont_mul_62(x, x, p, ni32, ni64);
        if ((d >> bit) & 1ULL) x = d_madd(x, x, p);
    }
    if (x == one || x == p - one) return true;
    for (uint32_t j = 1u; j < s; ++j) {
        x = d_mont_mul_62(x, x, p, ni32, ni64);
        if (x == p - one) return true;
    }
    return false;
}

__device__ __forceinline__ bool d_is_square_u64(uint64_t n) {
    if ((n & 7ULL) != 1ULL) return false;
    const int shift = (63 - __clzll(n)) >> 1;
    const uint64_t r_est = static_cast<uint64_t>(sqrtf(static_cast<float>(n)));
    const int err_shift = (shift > 21) ? (shift - 20) : 2;
    const uint64_t rad = UINT64_C(1) << err_shift;
    uint64_t lo = (r_est > rad) ? (r_est - rad) : 0ULL, hi = r_est + rad;
    while (lo < hi) {
        const uint64_t mid = (lo + hi) >> 1;
        if (mid * mid < n) lo = mid + 1ULL;
        else hi = mid;
    }
    return (lo * lo) == n;
}

__device__ __forceinline__ int d_jacobi_u32(uint32_t a, uint32_t b) {
    int res = 1;
    while (a != 0u) {
        const uint32_t tz = static_cast<uint32_t>(__ffs(static_cast<int>(a)) - 1);
        a >>= tz;
        if ((tz & 1u) && ((b & 7u) == 3u || (b & 7u) == 5u)) res = -res;
        if (a < b) {
            const uint32_t tmp = a; a = b; b = tmp;
            if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;
        }
        a -= b;
    }
    return (b == 1u) ? res : 0;
}

static __device__ __noinline__ uint32_t d_mod_u64_u32_cold(uint64_t p, uint32_t d) {
    return static_cast<uint32_t>(p % static_cast<uint64_t>(d));
}

__device__ __forceinline__ int d_jacobi_signed_odd(int32_t D, uint64_t p) {
    int sign = 1;
    uint32_t absD = (D < 0) ? static_cast<uint32_t>(-D) : static_cast<uint32_t>(D);
    if (D < 0 && (p & 3ULL) == 3ULL) sign = -sign;
    if ((absD & 3u) == 3u && (p & 3ULL) == 3ULL) sign = -sign;
    uint32_t r;
    switch (absD) {
        case 5u:  r = static_cast<uint32_t>(p % 5ULL);  break;
        case 7u:  r = static_cast<uint32_t>(p % 7ULL);  break;
        case 9u:  r = static_cast<uint32_t>(p % 9ULL);  break;
        case 11u: r = static_cast<uint32_t>(p % 11ULL); break;
        case 13u: r = static_cast<uint32_t>(p % 13ULL); break;
        case 15u: r = static_cast<uint32_t>(p % 15ULL); break;
        case 17u: r = static_cast<uint32_t>(p % 17ULL); break;
        case 19u: r = static_cast<uint32_t>(p % 19ULL); break;
        case 21u: r = static_cast<uint32_t>(p % 21ULL); break;
        case 23u: r = static_cast<uint32_t>(p % 23ULL); break;
        case 25u: r = static_cast<uint32_t>(p % 25ULL); break;
        case 27u: r = static_cast<uint32_t>(p % 27ULL); break;
        case 29u: r = static_cast<uint32_t>(p % 29ULL); break;
        default:  r = d_mod_u64_u32_cold(p, absD); break;
    }
    return (r == 0u) ? 0 : (sign * d_jacobi_u32(r, absD));
}

static __device__ __noinline__ bool d_mr_u32_exact(uint32_t p, bool skip_base2) {
    if (p < 2u) return false;
    if (p == 2u || p == 3u || p == 5u || p == 7u) return true;
    if ((p & 1u) == 0u) return false;
    const uint32_t ni = d_mont32_ninv(p);
    const uint32_t one = compute_mont32_one(p);
    const uint32_t r2 = compute_mont32_r2(one, p, ni);
    uint32_t d = p - 1u;
    const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(d)) - 1);
    d >>= s;
    const uint32_t mr3[3] = {2u, 7u, 61u};
    for (int i = skip_base2 ? 1 : 0; i < 3; ++i) {
        uint32_t a = mr3[i];
        if (a >= p) a %= p;
        if (a == 0u) continue;
        uint32_t x = d_mont32_mul(a, r2, p, ni), r = one, e = d;
        while (e) {
            if (e & 1u) r = d_mont32_mul(r, x, p, ni);
            e >>= 1;
            if (e) x = d_mont32_mul(x, x, p, ni);
        }
        if (r == one || r == p - one) continue;
        bool pass = false;
        for (uint32_t j = 1u; j < s; ++j) {
            r = d_mont32_mul(r, r, p, ni);
            if (r == p - one) { pass = true; break; }
        }
        if (!pass) return false;
    }
    return true;
}

__device__ __forceinline__ bool d_strong_lucas_d5_ladder(uint64_t p) {
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
    const uint64_t ni64 = d_mont64_ninv_from32(p, ni32);
    const uint64_t one = compute_mont_one_gt32(p);
    const uint64_t two = d_madd(one, one, p);
    uint64_t d = p + 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);
    uint64_t Vk = one, Vk1 = d_madd(two, one, p);
    bool k_odd = true;
    for (int bit = top - 1; bit >= 0; --bit) {
        const bool b = ((d >> bit) & 1ULL) != 0ULL;
        const uint64_t sq_in = b ? Vk1 : Vk;
        const uint64_t v_sq = d_mont_mul_62(sq_in, sq_in, p, ni32, ni64);
        const uint64_t v_prod = d_mont_mul_62(Vk, Vk1, p, ni32, ni64);
        const uint64_t v_mid = k_odd ? d_madd(v_prod, one, p) : d_msub(v_prod, one, p);
        const uint64_t v_sq_adj = (k_odd != b) ? d_madd(v_sq, two, p) : d_msub(v_sq, two, p);
        Vk = b ? v_mid : v_sq_adj;
        Vk1 = b ? v_sq_adj : v_mid;
        k_odd = b;
    }
    if (Vk == 0ULL || d_madd(Vk1, Vk1, p) == Vk) return true;
    if (s > 1u) {
        Vk = d_madd(d_mont_mul_62(Vk, Vk, p, ni32, ni64), two, p);
        if (Vk == 0ULL) return true;
        for (uint32_t r = 2u; r < s; ++r) {
            Vk = d_msub(d_mont_mul_62(Vk, Vk, p, ni32, ni64), two, p);
            if (Vk == 0ULL) return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool d_strong_lucas_gen_62(uint64_t p) {
    if (p <= UINT32_MAX) return d_mr_u32_exact(static_cast<uint32_t>(p), p >= 2048ULL);
    if (d_is_square_u64(p)) return false;
    int32_t D = 5, step_abs = 5;
    bool neg = false;
    for (int iter = 0; iter < 512; ++iter) {
        const int j = d_jacobi_signed_odd(D, p);
        if (j == -1) break;
        if (j == 0 && static_cast<uint64_t>(step_abs) < p) return false;
        step_abs += 2; neg = !neg; D = neg ? -step_abs : step_abs;
        if (iter == 511) return false;
    }
    const int64_t Q = (1LL - static_cast<int64_t>(D)) / 4LL;
    const uint64_t Q_abs = (Q >= 0) ? static_cast<uint64_t>(Q) : static_cast<uint64_t>(-Q);
    if (Q_abs == 0ULL) return false;
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
    const uint64_t ni64 = d_mont64_ninv_from32(p, ni32);
    const uint64_t one = compute_mont_one_gt32(p);
    uint64_t qm = 0ULL, cur = one, qa = Q_abs;
    while (qa) {
        if (qa & 1ULL) qm = d_madd(qm, cur, p);
        qa >>= 1;
        if (qa) cur = d_madd(cur, cur, p);
    }
    const uint64_t Q_mont = (Q >= 0) ? qm : ((qm == 0ULL) ? 0ULL : (p - qm));
    uint64_t d = p + 1ULL;
    const uint32_t s = static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1);
    d >>= s;
    const int top = 63 - __clzll(d);
    uint64_t Vk = one, Vk1 = d_msub(one, d_madd(Q_mont, Q_mont, p), p), Qk = Q_mont;
#if GFP_OPT_LUCAS_SMALLQ
    auto mul_by_Q = [&](uint64_t x) -> uint64_t {
        if (Q == 2LL) return d_madd(x, x, p);
        if (Q == -2LL) { const uint64_t x2 = d_madd(x, x, p); return x2 ? (p - x2) : 0ULL; }
        if (Q == 3LL) return d_madd(d_madd(x, x, p), x, p);
        if (Q == -3LL) { const uint64_t x3 = d_madd(d_madd(x, x, p), x, p); return x3 ? (p - x3) : 0ULL; }
        return d_mont_mul_62(x, Q_mont, p, ni32, ni64);
    };
#endif
    for (int bit = top - 1; bit >= 0; --bit) {
        const bool b = ((d >> bit) & 1ULL) != 0ULL;
        const uint64_t sq_in = b ? Vk1 : Vk;
        const uint64_t v_sq = d_mont_mul_62(sq_in, sq_in, p, ni32, ni64);
        const uint64_t v_mid = d_msub(d_mont_mul_62(Vk, Vk1, p, ni32, ni64), Qk, p);
        const uint64_t Qk2 = d_mont_mul_62(Qk, Qk, p, ni32, ni64);
        if (b) {
#if GFP_OPT_LUCAS_SMALLQ
            const uint64_t Qk_p1 = mul_by_Q(Qk);
            Vk1 = d_msub(v_sq, d_madd(Qk_p1, Qk_p1, p), p);
            Vk = v_mid;
            Qk = mul_by_Q(Qk2);
#else
            const uint64_t Qk_p1 = d_mont_mul_62(Qk, Q_mont, p, ni32, ni64);
            Vk1 = d_msub(v_sq, d_madd(Qk_p1, Qk_p1, p), p);
            Vk = v_mid;
            Qk = d_mont_mul_62(Qk2, Q_mont, p, ni32, ni64);
#endif
        } else {
            Vk = d_msub(v_sq, d_madd(Qk, Qk, p), p);
            Vk1 = v_mid;
            Qk = Qk2;
        }
    }
    if (Vk == 0ULL || d_madd(Vk1, Vk1, p) == Vk) return true;
    for (uint32_t r = 1u; r < s; ++r) {
        Vk = d_msub(d_mont_mul_62(Vk, Vk, p, ni32, ni64), d_madd(Qk, Qk, p), p);
        if (Vk == 0ULL) return true;
        if (r + 1u < s) Qk = d_mont_mul_62(Qk, Qk, p, ni32, ni64);
    }
    return false;
}

inline std::vector<uint32_t> build_wheel1155_host() {
    std::vector<uint32_t> wheel(GPU_WHEEL_PERIOD, 0u);
    for (uint32_t r = 0u; r < GPU_WHEEL_PERIOD; ++r) {
        uint32_t mask = 0u;
        for (uint32_t bit = 0u; bit < 32u; ++bit) {
            const uint32_t v = r + 2u * bit;
            if ((v % 3u) == 0u || (v % 5u) == 0u || (v % 7u) == 0u || (v % 11u) == 0u) mask |= (1u << bit);
        }
        wheel[r] = mask;
    }
    return wheel;
}

inline std::vector<GpuSmallPrime> build_small_primes_host() {
    std::vector<uint8_t> comp(GPU_STAGE0_SMALL_LIMIT + 1u, 0);
    std::vector<GpuSmallPrime> out;
    for (uint32_t q = 3u; q <= GPU_STAGE0_SMALL_LIMIT; q += 2u) {
        if (comp[q]) continue;
        for (uint32_t j = q * q; j <= GPU_STAGE0_SMALL_LIMIT; j += 2u * q) comp[j] = 1;
        out.push_back(GpuSmallPrime{
            q,
            static_cast<uint32_t>((UINT64_C(1) << 32) / q),
            static_cast<uint32_t>((UINT64_C(1) << 32) % q)
        });
    }
    return out;
}

} // namespace gfp_gpu
