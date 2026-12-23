// SPDX-License-Identifier: GPL-2.0-or-later
// CSSV 2.0 Arithmetic & GPU Sieve Kernels (0 CALL, <=1 MUFU in prime setup, 0 local spills across sm_86/89/90/120)
#pragma once
#include "cssv_common.hpp"
#include <algorithm>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include "gfp_bpsw_gpu.cuh"
#define CSSV_HD __host__ __device__
#else
#define CSSV_HD
#endif

// Round 2 ablation switches (all enabled by default)
#ifndef CSSV_OPT_W2_TIER0
#define CSSV_OPT_W2_TIER0 1
#endif
#ifndef CSSV_OPT_BARRETT33
#define CSSV_OPT_BARRETT33 1
#endif
#ifndef CSSV_OPT_SQR47
#define CSSV_OPT_SQR47 1
#endif
#ifndef CSSV_OPT_INC_AMONT
#define CSSV_OPT_INC_AMONT 1
#endif
#ifndef CSSV_OPT_REG_SMALLT
#define CSSV_OPT_REG_SMALLT 1
#endif
#ifndef CSSV_OPT_FASTPROD
#define CSSV_OPT_FASTPROD 1
#endif
#ifndef CSSV_OPT_ILP_PAIR
#define CSSV_OPT_ILP_PAIR 1
#endif
#ifndef CSSV_OPT_KM33_DIRECT
#define CSSV_OPT_KM33_DIRECT 1
#endif
#ifndef CSSV_OPT_ILP4_RADIX4
#define CSSV_OPT_ILP4_RADIX4 1
#endif

namespace cssv {

struct Mod { u64 p, ninv, r2, one; };
struct Entry { u64 index, x, minus_value, plus_value; unsigned mask; };

struct alignas(16) CssvGpuHit {
    u64 prime;
    uint32_t idx;
    uint8_t sign_bit; // 0 = minus, 1 = plus
    uint8_t pad[3];
};

// Fast exact capped_value: 15^16 > 2^62 = MAX_P + 1, so ALL x >= 15 unconditionally return MAX_P + 1!
inline u64 capped_value(const Config& c, u64 x, int sign) {
    if (x >= 15ULL) return MAX_P + 1ULL;
    if (c.terms >= 2ULL && x >= 9ULL) return MAX_P + 1ULL;
    const u64 cap = MAX_P, limit = cap + 1ULL;
    auto multiply = [&](u64 a, u64 b) -> u64 { return (b && a > limit / b) ? (limit + 1ULL) : (a * b); };
    u64 product = 1ULL;
    for (u64 i = 0; i < c.terms; ++i) {
        u64 a = x + c.step * i, e = a + 1ULL, power = 1ULL;
        while (e) {
            if (e & 1ULL) {
                power = multiply(power, a);
                if (power > limit) return cap + 1ULL;
            }
            e >>= 1;
            if (e) a = multiply(a, a);
        }
        product = multiply(product, power);
        if (product > limit) return cap + 1ULL;
    }
    u64 n = (sign == 1) ? (product + 1ULL) : (product - 1ULL);
    return std::min<u64>(n, cap + 1ULL);
}

inline u64 compute_min_full_x(const Config& c) {
    u64 x = 1ULL;
    while (x < 15ULL) {
        if (capped_value(c, x, -1) > MAX_P && capped_value(c, x, 1) > MAX_P) break;
        ++x;
    }
    return x;
}

CSSV_HD inline u64 hd_high(u64 a, u64 b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#elif defined(_MSC_VER)
    u64 hi;
    _umul128(a, b, &hi);
    return hi;
#else
    return u64((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// ==================== HOST ARITHMETIC & CPU SCAN ====================
inline u64 hd_inv_mod64(u64 a, u64 p) {
    int64_t t = 0, nt = 1;
    u64 r = p, nr = a;
    while (nr != 0) {
        u64 q = r / nr;
        u64 rr = r - q * nr;
        int64_t tt = t - static_cast<int64_t>(q) * nt;
        r = nr; nr = rr;
        t = nt; nt = tt;
    }
    if (t < 0) t += static_cast<int64_t>(p);
    return static_cast<u64>(t);
}

inline u64 hd_mul(u64 a, u64 b, const Mod& m) {
    if (m.p == 2) return (a & b) & 1ULL;
    u64 lo = a * b, hi = hd_high(a, b), t = lo * m.ninv, mlo = t * m.p, mhi = hd_high(t, m.p);
    u64 out = hi + mhi + u64(lo + mlo < lo);
    return out >= m.p ? out - m.p : out;
}

inline Mod make_mod(u64 p) {
    if (p == 2) return {2, 0, 0, 1};
    u64 inv = 1;
    for (int i = 0; i < 6; ++i) inv *= 2 - p * inv;
    u64 one = (u64(0) - p) % p, r2 = one;
    for (int i = 0; i < 64; ++i) r2 = r2 >= p - r2 ? r2 - (p - r2) : r2 + r2;
    return {p, u64(0) - inv, r2, one};
}

inline u64 hd_power_reduced(u64 a_mod, u64 exp, const Mod& m) {
    u64 a = (m.p > 2) ? hd_mul(a_mod, m.r2, m) : a_mod;
    u64 value = m.one;
    while (exp) {
        if (exp & 1) value = hd_mul(value, a, m);
        exp >>= 1;
        if (exp) a = hd_mul(a, a, m);
    }
    return value;
}

inline u64 hd_term(u64 a, const Mod& m) {
    u64 am = (a < m.p) ? a : (a % m.p);
    if (!am) return 0;
    u64 pm1 = m.p - 1;
    u64 e = (a + 1 < pm1) ? (a + 1) : ((a + 1) % pm1);
    return hd_power_reduced(am, e, m);
}

inline u64 hd_inverse_term(u64 a, const Mod& m) {
    u64 am = (a < m.p) ? a : (a % m.p);
    u64 pm1 = m.p - 1;
    u64 e = (a + 1 < pm1) ? (a + 1) : ((a + 1) % pm1);
    if (e == 0) return m.one;
    if (m.p > 2 && e < (m.p >> 2)) return hd_power_reduced(hd_inv_mod64(am, m.p), e, m);
    return hd_power_reduced(am, pm1 - e, m);
}

inline void hd_mark(u64* factors, u64 idx, u64 p, unsigned* changed = nullptr) {
    if (p < factors[idx]) {
        factors[idx] = p;
        if (changed) *changed = 1u;
    }
}

inline void hd_match(const Config& c, const Entry& e, u64 product, const Mod& m, u64* factors, unsigned* changed = nullptr) {
    const u64 base = e.index * (c.both ? 2 : 1);
    if ((e.mask & 1) && product == m.one && e.minus_value > m.p) hd_mark(factors, base, m.p, changed);
    if ((e.mask & 2) && product == m.p - m.one && e.plus_value > m.p) hd_mark(factors, base + (c.both ? 1 : 0), m.p, changed);
}

inline void hd_scan(const Config& c, const Mod& m, const Entry* entries, u64 count, u64* factors, unsigned* changed = nullptr) {
    if (m.p != 2 && c.terms >= m.p) return;
    if (c.reference) {
        for (u64 i = 0; i < count; ++i) {
            u64 product = m.one;
            for (u64 j = 0; j < c.terms; ++j) {
                product = hd_mul(product, hd_term(entries[i].x + c.step * j, m), m);
                if (!product) break;
            }
            hd_match(c, entries[i], product, m, factors, changed);
        }
        return;
    }
    if (c.terms < 8) {
        u64 cache_a[8], cache_v[8];
        unsigned cache_n = 0;
        for (u64 i = 0; i < count; ++i) {
            const u64 x0 = entries[i].x;
            u64 next_a[8], next_v[8];
            u64 product = m.one;
            for (u64 j = 0; j < c.terms; ++j) {
                const u64 a = x0 + c.step * j;
                u64 v = 0;
                bool hit = false;
                for (unsigned k = 0; k < cache_n; ++k) if (cache_a[k] == a) { v = cache_v[k]; hit = true; break; }
                if (!hit) v = hd_term(a, m);
                next_a[j] = a; next_v[j] = v;
                product = hd_mul(product, v, m);
            }
            for (u64 j = 0; j < c.terms; ++j) { cache_a[j] = next_a[j]; cache_v[j] = next_v[j]; }
            cache_n = static_cast<unsigned>(c.terms);
            if (product) hd_match(c, entries[i], product, m, factors, changed);
        }
        return;
    }
    for (unsigned lane = 0; lane < c.step; ++lane) {
        bool initialized = false;
        u64 previous = 0, product = m.one, zeros = 0;
        for (u64 i = 0; i < count; ++i) {
            const Entry& e = entries[i];
            if (e.x % c.step != lane) continue;
            u64 gap = initialized ? (e.x - previous) / c.step : NONE;
            if (!initialized || gap >= c.terms / 2) {
                product = m.one; zeros = 0;
                for (u64 j = 0; j < c.terms; ++j) {
                    u64 v = hd_term(e.x + c.step * j, m);
                    if (v) product = hd_mul(product, v, m);
                    else ++zeros;
                }
            } else {
                for (u64 j = 0; j < gap; ++j) {
                    u64 outgoing = previous + c.step * j, incoming = outgoing + c.step * c.terms;
                    if (outgoing % m.p) product = hd_mul(product, hd_inverse_term(outgoing, m), m);
                    else --zeros;
                    u64 v = hd_term(incoming, m);
                    if (v) product = hd_mul(product, v, m);
                    else ++zeros;
                }
            }
            if (!zeros) hd_match(c, e, product, m, factors, changed);
            previous = e.x;
            initialized = true;
        }
    }
}

#ifdef __CUDACC__
// ==================== DEVICE ZERO-CALL PTX PRIMITIVES ====================

// Zero-CALL, zero-MUFU cold modulo for a >= m (never executed when AllGtMaxA=true!)
__device__ __forceinline__ u64 d_mod64_rare(u64 a, u64 m) {
    if (a < m) return a;
    if (a - m < m) return a - m;
    int s = __clzll(m) - __clzll(a);
    u64 ms = m << s;
    for (; s >= 0; --s) {
        if (a >= ms) a -= ms;
        ms >>= 1;
    }
    return a;
}

__device__ __forceinline__ uint32_t d_mod32_rare(u64 a, uint32_t m) {
    if (a < static_cast<u64>(m)) return static_cast<uint32_t>(a);
    return static_cast<uint32_t>(d_mod64_rare(a, static_cast<u64>(m)));
}

// Tier 0A (3 <= p < 2^30): 3-instruction lazy Montgomery mul, closed on [0, 2p) -> [0, 2p)!
__device__ __forceinline__ uint32_t d_mont30_mul_lazy(uint32_t a, uint32_t b, uint32_t p, uint32_t ni) {
    uint64_t t;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(ni));
    asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(t) : "r"(m), "r"(p));
    return static_cast<uint32_t>(t >> 32);
}

// Canonicalize v in [0, 2p) -> [0, p) for p < 2^30 via min(v, v - p) (2 insts: IADD3 + IMNMX)
__device__ __forceinline__ uint32_t d_canon30(uint32_t v, uint32_t p) {
    const uint32_t d = v - p;
    return (d < v) ? d : v;
}

// Tier 0B (2^30 <= p < 2^32): exact carry-safe Mont32 mul in [0, p) (0 IMAD.HI)
__device__ __forceinline__ uint32_t d_mont32_mul_exact(uint32_t a, uint32_t b, uint32_t p, uint32_t ni) {
    uint64_t t, u;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(ni));
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(u) : "r"(m), "r"(p), "l"(t));
    const uint32_t hi = static_cast<uint32_t>(u >> 32);
    return (u < t || hi >= p) ? (hi - p) : hi;
}

// Unified 64-bit PTX 2-limb CIOS lazy Mont62 mul: closed on [0, 2p) x [0, 2p) -> [0, 2p) for ALL odd p < 2^62!
// 17 SASS insts (8 IMAD.WIDE + 2 IMAD + 7 IADD3, 0 IMAD.HI, 0 ISETP, 0 SEL, needs ni32 only).
__device__ __forceinline__ u64 d_mont62_mul_lazy(u64 a, u64 b, uint32_t n0, uint32_t n1, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    u64 r;
    asm(
        "{\n\t"
        ".reg .u32 t0, t1, t2, t3, p00h, q01h, u0h, u1h, v0h, c1, m0, m1, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.wide.u32 p64, %1, %3;\n\t"
        "mov.b64 {t0, p00h}, p64;\n\t"
        "mov.b64 p64, {p00h, z};\n\t"
        "mad.wide.u32 p64, %2, %3, p64;\n\t"
        "mov.b64 {t1, t2}, p64;\n\t"
        "mul.lo.u32 m0, t0, %7;\n\t"
        "mov.b64 p64, {t0, z};\n\t"
        "mad.wide.u32 p64, m0, %5, p64;\n\t"
        "mov.b64 {t0, u0h}, p64;\n\t"
        "add.cc.u32 t1, t1, u0h;\n\t"
        "addc.u32 c1, 0, 0;\n\t"
        "mov.b64 p64, {t1, c1};\n\t"
        "mad.wide.u32 p64, m0, %6, p64;\n\t"
        "mov.b64 {t1, u1h}, p64;\n\t"
        "add.u32 t2, t2, u1h;\n\t"
        "mov.b64 p64, {t1, z};\n\t"
        "mad.wide.u32 p64, %1, %4, p64;\n\t"
        "mov.b64 {t1, q01h}, p64;\n\t"
        "add.cc.u32 t2, t2, q01h;\n\t"
        "addc.u32 t3, 0, 0;\n\t"
        "mov.b64 p64, {t2, t3};\n\t"
        "mad.wide.u32 p64, %2, %4, p64;\n\t"
        "mov.b64 {t2, t3}, p64;\n\t"
        "mul.lo.u32 m1, t1, %7;\n\t"
        "mov.b64 p64, {t1, z};\n\t"
        "mad.wide.u32 p64, m1, %5, p64;\n\t"
        "mov.b64 {t1, v0h}, p64;\n\t"
        "add.cc.u32 t2, t2, v0h;\n\t"
        "addc.u32 t3, t3, 0;\n\t"
        "mov.b64 p64, {t2, t3};\n\t"
        "mad.wide.u32 %0, m1, %6, p64;\n\t"
        "}\n\t"
        : "=l"(r)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(n0), "r"(n1), "r"(ni32)
    );
    return r;
}

// Dedicated PTX 2-limb SOS lazy squaring:
// Under47=true (p < 2^47, a < 2p < 2^48 => a1 < 2^16 => a1*a1 fits u32): 6 IMAD.WIDE + 3 IMAD!
// Under47=false (p < 2^62, a < 2p < 2^63): 7 IMAD.WIDE + 2 IMAD!
template<bool Under47>
__device__ __forceinline__ u64 d_mont62_sqr_lazy(u64 a, uint32_t n0, uint32_t n1, uint32_t ni32) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    u64 r;
    if constexpr (Under47 && CSSV_OPT_SQR47) {
        asm(
            "{\n\t"
            ".reg .u32 t0, t1, t2, t3, p00h, q0, q1, u0h, u1h, v0h, c1, m0, m1, a1sq, z;\n\t"
            ".reg .u64 p64;\n\t"
            "mov.u32 z, 0;\n\t"
            "mul.wide.u32 p64, %1, %1;\n\t"
            "mov.b64 {t0, p00h}, p64;\n\t"
            "mul.wide.u32 p64, %1, %2;\n\t"
            "mov.b64 {q0, q1}, p64;\n\t"
            "add.cc.u32 q0, q0, q0;\n\t"
            "addc.u32 q1, q1, q1;\n\t"
            "add.cc.u32 t1, p00h, q0;\n\t"
            "addc.u32 t2, q1, 0;\n\t"
            "mul.lo.u32 a1sq, %2, %2;\n\t"
            "add.cc.u32 t2, t2, a1sq;\n\t"
            "addc.u32 t3, 0, 0;\n\t"
            "mul.lo.u32 m0, t0, %5;\n\t"
            "mov.b64 p64, {t0, z};\n\t"
            "mad.wide.u32 p64, m0, %3, p64;\n\t"
            "mov.b64 {t0, u0h}, p64;\n\t"
            "add.cc.u32 t1, t1, u0h;\n\t"
            "addc.u32 c1, 0, 0;\n\t"
            "mov.b64 p64, {t1, c1};\n\t"
            "mad.wide.u32 p64, m0, %4, p64;\n\t"
            "mov.b64 {t1, u1h}, p64;\n\t"
            "add.cc.u32 t2, t2, u1h;\n\t"
            "addc.u32 t3, t3, 0;\n\t"
            "mul.lo.u32 m1, t1, %5;\n\t"
            "mov.b64 p64, {t1, z};\n\t"
            "mad.wide.u32 p64, m1, %3, p64;\n\t"
            "mov.b64 {t1, v0h}, p64;\n\t"
            "add.cc.u32 t2, t2, v0h;\n\t"
            "addc.u32 t3, t3, 0;\n\t"
            "mov.b64 p64, {t2, t3};\n\t"
            "mad.wide.u32 %0, m1, %4, p64;\n\t"
            "}\n\t"
            : "=l"(r)
            : "r"(a0), "r"(a1), "r"(n0), "r"(n1), "r"(ni32)
        );
    } else {
        asm(
            "{\n\t"
            ".reg .u32 t0, t1, t2, t3, p00h, q0, q1, u0h, u1h, v0h, c1, m0, m1, z;\n\t"
            ".reg .u64 p64;\n\t"
            "mov.u32 z, 0;\n\t"
            "mul.wide.u32 p64, %1, %1;\n\t"
            "mov.b64 {t0, p00h}, p64;\n\t"
            "mul.wide.u32 p64, %1, %2;\n\t"
            "mov.b64 {q0, q1}, p64;\n\t"
            "add.cc.u32 q0, q0, q0;\n\t"
            "addc.u32 q1, q1, q1;\n\t"
            "add.cc.u32 t1, p00h, q0;\n\t"
            "addc.u32 t2, q1, 0;\n\t"
            "mov.b64 p64, {t2, z};\n\t"
            "mad.wide.u32 p64, %2, %2, p64;\n\t"
            "mov.b64 {t2, t3}, p64;\n\t"
            "mul.lo.u32 m0, t0, %5;\n\t"
            "mov.b64 p64, {t0, z};\n\t"
            "mad.wide.u32 p64, m0, %3, p64;\n\t"
            "mov.b64 {t0, u0h}, p64;\n\t"
            "add.cc.u32 t1, t1, u0h;\n\t"
            "addc.u32 c1, 0, 0;\n\t"
            "mov.b64 p64, {t1, c1};\n\t"
            "mad.wide.u32 p64, m0, %4, p64;\n\t"
            "mov.b64 {t1, u1h}, p64;\n\t"
            "add.cc.u32 t2, t2, u1h;\n\t"
            "addc.u32 t3, t3, 0;\n\t"
            "mul.lo.u32 m1, t1, %5;\n\t"
            "mov.b64 p64, {t1, z};\n\t"
            "mad.wide.u32 p64, m1, %3, p64;\n\t"
            "mov.b64 {t1, v0h}, p64;\n\t"
            "add.cc.u32 t2, t2, v0h;\n\t"
            "addc.u32 t3, t3, 0;\n\t"
            "mov.b64 p64, {t2, t3};\n\t"
            "mad.wide.u32 %0, m1, %4, p64;\n\t"
            "}\n\t"
            : "=l"(r)
            : "r"(a0), "r"(a1), "r"(n0), "r"(n1), "r"(ni32)
        );
    }
    return r;
}

__device__ __forceinline__ u64 d_canon62(u64 v, u64 p) {
    return (v >= p) ? (v - p) : v;
}

// 33-bit Implicit-MSB Reciprocal Barrett small-base multiply: (val * a) mod p in [0, 2p)
// EXACT with ZERO final subtractions for ALL 2^32 < p < 2^62, val in [0, 2p), a < 2^29!
// Cost: 3 IMAD.WIDE + 1 IMAD.HI + 1 IMAD + ~6 ALU (0 branches, 0 subtracts!).
template<bool Kgt32 = false>
__device__ __forceinline__ u64 d_mul_small_u29_lazy(u64 val, uint32_t a, uint32_t n0, uint32_t n1,
                                                     uint32_t k, uint32_t m32) {
    const uint32_t v0 = static_cast<uint32_t>(val), v1 = static_cast<uint32_t>(val >> 32);
    uint32_t P0, P1, P2;
    asm(
        "{\n\t"
        ".reg .u32 p0h, z;\n\t"
        ".reg .u64 p64;\n\t"
        "mov.u32 z, 0;\n\t"
        "mul.wide.u32 p64, %3, %5;\n\t"
        "mov.b64 {%0, p0h}, p64;\n\t"
        "mov.b64 p64, {p0h, z};\n\t"
        "mad.wide.u32 p64, %4, %5, p64;\n\t"
        "mov.b64 {%1, %2}, p64;\n\t"
        "}\n\t"
        : "=&r"(P0), "=&r"(P1), "=&r"(P2)
        : "r"(v0), "r"(v1), "r"(a)
    );
    uint32_t hp;
    if constexpr (Kgt32 && CSSV_OPT_KM33_DIRECT) {
        hp = __funnelshift_r(P1, P2, k - 33u);
    } else {
        const uint32_t lo_w = (k == 32u) ? P0 : P1;
        const uint32_t hi_w = (k == 32u) ? P1 : P2;
        const uint32_t sh   = (k == 32u) ? 31u : (k - 33u);
        hp = __funnelshift_r(lo_w, hi_w, sh);
    }
    const uint32_t hm   = __umulhi(hp, m32);
    // Exact 33-bit (hp + hm) >> 2:
    uint32_t q;
    asm(
        "{\n\t"
        ".reg .u32 s, c;\n\t"
        "add.cc.u32 s, %1, %2;\n\t"
        "addc.u32 c, 0, 0;\n\t"
        "shf.r.wrap.b32 %0, s, c, 2;\n\t"
        "}\n\t"
        : "=r"(q) : "r"(hp), "r"(hm)
    );
    u64 rem;
    asm(
        "{\n\t"
        ".reg .u32 qp0, qp0h, qp1, r0, r1;\n\t"
        ".reg .u64 p64;\n\t"
        "mul.wide.u32 p64, %1, %4;\n\t"
        "mov.b64 {qp0, qp0h}, p64;\n\t"
        "mad.lo.u32 qp1, %1, %5, qp0h;\n\t"
        "sub.cc.u32 r0, %2, qp0;\n\t"
        "subc.u32 r1, %3, qp1;\n\t"
        "mov.b64 %0, {r0, r1};\n\t"
        "}\n\t"
        : "=l"(rem)
        : "r"(q), "r"(P0), "r"(P1), "r"(n0), "r"(n1)
    );
    return rem;
}

// Compute exact m32 = floor(2^(k+33) / p) - 2^32 for 2^32 < p < 2^62, k = 63 - clzll(p)
// Reuses inv_p from compute_mont_one_gt32 -> 0 extra MUFU, 0 CALL, 0 loops!
__device__ __forceinline__ uint32_t d_compute_m32_gt32(u64 p, uint32_t k, float inv_p) {
    const uint32_t n0 = static_cast<uint32_t>(p), n1 = static_cast<uint32_t>(p >> 32);
    const float pow2 = __uint_as_float((160u + k) << 23); // 127 + 33 + k = 160 + k in [192..221]
    u64 q64 = static_cast<u64>(inv_p * pow2);
    if (q64 < (1ULL << 32)) q64 = (1ULL << 32);
    if (q64 >= (1ULL << 33)) q64 = (1ULL << 33) - 1ULL;
    const uint32_t target2 = 1u << (k - 31u);

    auto residual96 = [&](uint32_t qlo, uint32_t& r0, uint32_t& r1, uint32_t& r2) {
        // prod = (2^32 + qlo) * p = {0, n0, n1} + qlo * p
        u64 w0 = static_cast<u64>(qlo) * n0;
        uint32_t p0 = static_cast<uint32_t>(w0);
        u64 w1 = (w0 >> 32) + static_cast<u64>(qlo) * n1 + static_cast<u64>(n0);
        uint32_t p1 = static_cast<uint32_t>(w1);
        uint32_t p2 = static_cast<uint32_t>(w1 >> 32) + n1;
        // R = {0, 0, target2} - {p0, p1, p2}
        asm(
            "sub.cc.u32  %0, 0, %3;\n\t"
            "subc.cc.u32 %1, 0, %4;\n\t"
            "subc.u32    %2, %5, %6;\n\t"
            : "=&r"(r0), "=&r"(r1), "=&r"(r2)
            : "r"(p0), "r"(p1), "r"(target2), "r"(p2)
        );
    };

    uint32_t r0, r1, r2;
    residual96(static_cast<uint32_t>(q64), r0, r1, r2);
    const bool neg = (static_cast<int32_t>(r2) < 0);
    uint32_t a0 = r0, a1 = r1, a2 = r2;
    if (neg) {
        asm(
            "sub.cc.u32  %0, 0, %3;\n\t"
            "subc.cc.u32 %1, 0, %4;\n\t"
            "subc.u32    %2, 0, %5;\n\t"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2)
            : "r"(r0), "r"(r1), "r"(r2)
        );
    }
    const float af = static_cast<float>(a2) * 18446744073709551616.0f
                   + static_cast<float>(a1) * 4294967296.0f
                   + static_cast<float>(a0);
    const int64_t mag = static_cast<int64_t>(af * inv_p);
    int64_t q_adj = static_cast<int64_t>(q64) + (neg ? -mag : mag);
    if (q_adj < (1LL << 32)) q_adj = (1LL << 32);
    if (q_adj >= (1LL << 33)) q_adj = (1LL << 33) - 1LL;
    uint32_t qlo = static_cast<uint32_t>(q_adj);
    residual96(qlo, r0, r1, r2);

    // At most 2 unrolled adjustments (proven <=1 for +-2 ULP rcp.approx)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        if (static_cast<int32_t>(r2) < 0) {
            --qlo;
            asm(
                "add.cc.u32  %0, %0, %3;\n\t"
                "addc.cc.u32 %1, %1, %4;\n\t"
                "addc.u32    %2, %2, 0;\n\t"
                : "+r"(r0), "+r"(r1), "+r"(r2)
                : "r"(n0), "r"(n1)
            );
        } else if (r2 > 0u || ((static_cast<u64>(r1) << 32) | r0) >= p) {
            ++qlo;
            asm(
                "sub.cc.u32  %0, %0, %3;\n\t"
                "subc.cc.u32 %1, %1, %4;\n\t"
                "subc.u32    %2, %2, 0;\n\t"
                : "+r"(r0), "+r"(r1), "+r"(r2)
                : "r"(n0), "r"(n1)
            );
        }
    }
    return qlo;
}

// PTX Multi-bit Stein Binary-XGCD for 62-bit p (0 CALL, 0 MUFU, 0 IMAD.HI, fixes CSSV 1.4 s>31 bug!)
__device__ __forceinline__ u64 d_inv_mod62_ptx(u64 a, u64 p, uint32_t ni32) {
    if (a == 0ULL) return 0ULL;
    const uint32_t n0 = static_cast<uint32_t>(p), n1 = static_cast<uint32_t>(p >> 32);
    u64 u = a, v = p, x1 = 1ULL, x2 = 0ULL;
    while (true) {
        while ((u & 1ULL) == 0ULL) {
            const uint32_t tz = static_cast<uint32_t>(__ffsll(static_cast<long long>(u)) - 1);
            const uint32_t s = (tz > 31u) ? 31u : tz;
            u >>= s;
            const uint32_t q = (static_cast<uint32_t>(x1) * ni32) & ((1u << s) - 1u);
            const uint32_t x1_0 = static_cast<uint32_t>(x1), x1_1 = static_cast<uint32_t>(x1 >> 32);
            uint32_t s0, s1, s2;
            asm(
                "{\n\t"
                ".reg .u32 p0h, c1, z;\n\t"
                ".reg .u64 p64;\n\t"
                "mov.u32 z, 0;\n\t"
                "mov.b64 p64, {%3, z};\n\t"
                "mad.wide.u32 p64, %5, %6, p64;\n\t"
                "mov.b64 {%0, p0h}, p64;\n\t"
                "add.cc.u32 p0h, p0h, %4;\n\t"
                "addc.u32 c1, 0, 0;\n\t"
                "mov.b64 p64, {p0h, c1};\n\t"
                "mad.wide.u32 p64, %5, %7, p64;\n\t"
                "mov.b64 {%1, %2}, p64;\n\t"
                "}\n\t"
                : "=&r"(s0), "=&r"(s1), "=&r"(s2)
                : "r"(x1_0), "r"(x1_1), "r"(q), "r"(n0), "r"(n1)
            );
            const uint32_t lo_r = __funnelshift_r(s0, s1, s);
            const uint32_t hi_r = __funnelshift_r(s1, s2, s);
            x1 = static_cast<u64>(lo_r) | (static_cast<u64>(hi_r) << 32);
        }
        if (u == 1ULL) return x1;
        if (u < v) {
            u64 t = u; u = v; v = t;
            t = x1; x1 = x2; x2 = t;
        } else if (u == v) {
            return 0ULL;
        }
        u -= v;
        x1 = (x1 >= x2) ? (x1 - x2) : (x1 + p - x2);
    }
}

// ==================== 4-TIER GPU OPERATIONS ====================
// Tier 0: 3 <= p < 2^30 (3-inst lazy Mont30 + w=2 sliding window + inc a_mont)
// Tier 1: 2^30 <= p < 2^32 (exact Mont32 + w=2 sliding window + inc a_mont)
// Tier 2: 2^32 <= p < 2^47 (6-WIDE lazy sqr47 + 8-WIDE CIOS + 33-bit Barrett small-base)
// Tier 3: 2^47 <= p < 2^62 (7-WIDE lazy sqr62 + 8-WIDE CIOS + 33-bit Barrett small-base)

template<int Tier> struct GpuTierOps;

struct Mont30Ctx { uint32_t p, ni, one, r2; };

template<>
struct GpuTierOps<0> {
    using Val = uint32_t;
    using Ctx = Mont30Ctx;
    static constexpr bool kIs64 = false;
    static constexpr uint32_t kMaxSmemMonoidB128 = 64u;
    static constexpr uint32_t kMaxSmemMonoidB64  = 128u;

    __device__ __forceinline__ static Ctx make(u64 p64) {
        const uint32_t p = static_cast<uint32_t>(p64);
        const uint32_t ni = gfp_gpu::d_mont32_ninv(p);
        const uint32_t one = gfp_gpu::compute_mont32_one(p);
        uint32_t r2 = one;
        #pragma unroll
        for (int i = 0; i < 4; ++i) r2 = gfp_gpu::d_madd32(r2, r2, p);
        #pragma unroll
        for (int i = 0; i < 3; ++i) r2 = d_mont30_mul_lazy(r2, r2, p, ni);
        r2 = d_canon30(r2, p);
        return {p, ni, one, r2};
    }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) { return d_mont30_mul_lazy(a, b, ctx.p, ctx.ni); }
    __device__ __forceinline__ static Val canon(Val v, const Ctx& ctx) { return d_canon30(v, ctx.p); }
    __device__ __forceinline__ static Val add_mod(Val a, Val b, const Ctx& ctx) {
        const uint32_t s = a + b;
        return (s >= ctx.p) ? (s - ctx.p) : s;
    }
    __device__ __forceinline__ static Val to_mont(u64 a, const Ctx& ctx, bool all_gt) {
        const uint32_t am = all_gt ? static_cast<uint32_t>(a) : d_mod32_rare(a, ctx.p);
        return d_canon30(d_mont30_mul_lazy(am, ctx.r2, ctx.p, ctx.ni), ctx.p);
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val to_mont_t(u64 a, const Ctx& ctx) {
        return to_mont(a, ctx, FastProd);
    }
    __device__ __forceinline__ static Val pow_mont(Val a_mont, u64 e, const Ctx& ctx) {
        if (e == 0ULL) return ctx.one;
        if (e == 1ULL) return a_mont;
        const int top = 63 - __clzll(e);
#if CSSV_OPT_W2_TIER0
        const uint32_t a2 = d_mont30_mul_lazy(a_mont, a_mont, ctx.p, ctx.ni);
        const uint32_t a3 = d_mont30_mul_lazy(a2, a_mont, ctx.p, ctx.ni);
        int bit = top;
        uint32_t val;
        if (bit >= 1 && ((e >> (bit - 1)) & 1ULL)) { val = a3; bit -= 2; }
        else { val = a_mont; bit -= 1; }
        while (bit >= 0) {
            if (!((e >> bit) & 1ULL)) {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                --bit;
            } else if (bit >= 1 && ((e >> (bit - 1)) & 1ULL)) {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, a3, ctx.p, ctx.ni);
                bit -= 2;
            } else {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, a_mont, ctx.p, ctx.ni);
                --bit;
            }
        }
        return val;
#else
        uint32_t val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
            if ((e >> bit) & 1ULL) val = d_mont30_mul_lazy(val, a_mont, ctx.p, ctx.ni);
        }
        return val;
#endif
    }
    __device__ __forceinline__ static Val pow_mont_u32(Val a_mont, uint32_t e, const Ctx& ctx) {
        if (e == 0u) return ctx.one;
        if (e == 1u) return a_mont;
        const int top = 31 - __clz(e);
#if CSSV_OPT_W2_TIER0
        const uint32_t a2 = d_mont30_mul_lazy(a_mont, a_mont, ctx.p, ctx.ni);
        const uint32_t a3 = d_mont30_mul_lazy(a2, a_mont, ctx.p, ctx.ni);
        int bit = top;
        uint32_t val;
        if (bit >= 1 && ((e >> (bit - 1)) & 1u)) { val = a3; bit -= 2; }
        else { val = a_mont; bit -= 1; }
        while (bit >= 0) {
            if (!((e >> bit) & 1u)) {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                --bit;
            } else if (bit >= 1 && ((e >> (bit - 1)) & 1u)) {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, a3, ctx.p, ctx.ni);
                bit -= 2;
            } else {
                val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
                val = d_mont30_mul_lazy(val, a_mont, ctx.p, ctx.ni);
                --bit;
            }
        }
        return val;
#else
        uint32_t val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = d_mont30_mul_lazy(val, val, ctx.p, ctx.ni);
            if ((e >> bit) & 1u) val = d_mont30_mul_lazy(val, a_mont, ctx.p, ctx.ni);
        }
        return val;
#endif
    }
    __device__ __forceinline__ static void pow_pair_fast(uint32_t /*a0*/, uint32_t /*a1*/, Val am0, Val am1,
                                                         uint32_t e0, uint32_t e1, const Ctx& ctx,
                                                         Val& o0, Val& o1) {
        const int top0 = 31 - __clz(e0), top1 = 31 - __clz(e1);
        if (top0 != top1 || top0 < 1) { o0 = pow_mont_u32(am0, e0, ctx); o1 = pow_mont_u32(am1, e1, ctx); return; }
        uint32_t v0 = am0, v1 = am1;
        for (int bit = top0 - 1; bit >= 0; --bit) {
            v0 = d_mont30_mul_lazy(v0, v0, ctx.p, ctx.ni);
            v1 = d_mont30_mul_lazy(v1, v1, ctx.p, ctx.ni);
            if ((e0 >> bit) & 1u) v0 = d_mont30_mul_lazy(v0, am0, ctx.p, ctx.ni);
            if ((e1 >> bit) & 1u) v1 = d_mont30_mul_lazy(v1, am1, ctx.p, ctx.ni);
        }
        o0 = v0; o1 = v1;
    }
    __device__ __forceinline__ static void pow_quad_fast(Val am0, Val am1, Val am2, Val am3,
                                                         uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3,
                                                         const Ctx& ctx,
                                                         Val& o0, Val& o1, Val& o2, Val& o3) {
        const int top0 = 31 - __clz(e0), top3 = 31 - __clz(e3);
        if (top0 != top3 || top0 < 2) {
            o0 = pow_mont_u32(am0, e0, ctx); o1 = pow_mont_u32(am1, e1, ctx);
            o2 = pow_mont_u32(am2, e2, ctx); o3 = pow_mont_u32(am3, e3, ctx);
            return;
        }
#if CSSV_OPT_ILP4_RADIX4
        const uint32_t a2_0 = d_mont30_mul_lazy(am0, am0, ctx.p, ctx.ni);
        const uint32_t a2_1 = d_mont30_mul_lazy(am1, am1, ctx.p, ctx.ni);
        const uint32_t a2_2 = d_mont30_mul_lazy(am2, am2, ctx.p, ctx.ni);
        const uint32_t a2_3 = d_mont30_mul_lazy(am3, am3, ctx.p, ctx.ni);
        const uint32_t a3_0 = d_mont30_mul_lazy(a2_0, am0, ctx.p, ctx.ni);
        const uint32_t a3_1 = d_mont30_mul_lazy(a2_1, am1, ctx.p, ctx.ni);
        const uint32_t a3_2 = d_mont30_mul_lazy(a2_2, am2, ctx.p, ctx.ni);
        const uint32_t a3_3 = d_mont30_mul_lazy(a2_3, am3, ctx.p, ctx.ni);
        const int top_even = top0 & ~1;
        auto init_v = [](uint32_t d, uint32_t a1, uint32_t a2, uint32_t a3) { return (d == 1u) ? a1 : ((d == 2u) ? a2 : a3); };
        uint32_t v0 = init_v((e0 >> top_even) & 3u, am0, a2_0, a3_0);
        uint32_t v1 = init_v((e1 >> top_even) & 3u, am1, a2_1, a3_1);
        uint32_t v2 = init_v((e2 >> top_even) & 3u, am2, a2_2, a3_2);
        uint32_t v3 = init_v((e3 >> top_even) & 3u, am3, a2_3, a3_3);
        for (int bit = top_even - 2; bit >= 0; bit -= 2) {
            v0 = d_mont30_mul_lazy(v0, v0, ctx.p, ctx.ni); v1 = d_mont30_mul_lazy(v1, v1, ctx.p, ctx.ni);
            v2 = d_mont30_mul_lazy(v2, v2, ctx.p, ctx.ni); v3 = d_mont30_mul_lazy(v3, v3, ctx.p, ctx.ni);
            v0 = d_mont30_mul_lazy(v0, v0, ctx.p, ctx.ni); v1 = d_mont30_mul_lazy(v1, v1, ctx.p, ctx.ni);
            v2 = d_mont30_mul_lazy(v2, v2, ctx.p, ctx.ni); v3 = d_mont30_mul_lazy(v3, v3, ctx.p, ctx.ni);
            const uint32_t d0 = (e0 >> bit) & 3u, d1 = (e1 >> bit) & 3u, d2 = (e2 >> bit) & 3u, d3 = (e3 >> bit) & 3u;
            if (d0) v0 = d_mont30_mul_lazy(v0, init_v(d0, am0, a2_0, a3_0), ctx.p, ctx.ni);
            if (d1) v1 = d_mont30_mul_lazy(v1, init_v(d1, am1, a2_1, a3_1), ctx.p, ctx.ni);
            if (d2) v2 = d_mont30_mul_lazy(v2, init_v(d2, am2, a2_2, a3_2), ctx.p, ctx.ni);
            if (d3) v3 = d_mont30_mul_lazy(v3, init_v(d3, am3, a2_3, a3_3), ctx.p, ctx.ni);
        }
        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
#else
        uint32_t v0 = am0, v1 = am1, v2 = am2, v3 = am3;
        for (int bit = top0 - 1; bit >= 0; --bit) {
            v0 = d_mont30_mul_lazy(v0, v0, ctx.p, ctx.ni);
            v1 = d_mont30_mul_lazy(v1, v1, ctx.p, ctx.ni);
            v2 = d_mont30_mul_lazy(v2, v2, ctx.p, ctx.ni);
            v3 = d_mont30_mul_lazy(v3, v3, ctx.p, ctx.ni);
            if ((e0 >> bit) & 1u) v0 = d_mont30_mul_lazy(v0, am0, ctx.p, ctx.ni);
            if ((e1 >> bit) & 1u) v1 = d_mont30_mul_lazy(v1, am1, ctx.p, ctx.ni);
            if ((e2 >> bit) & 1u) v2 = d_mont30_mul_lazy(v2, am2, ctx.p, ctx.ni);
            if ((e3 >> bit) & 1u) v3 = d_mont30_mul_lazy(v3, am3, ctx.p, ctx.ni);
        }
        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
#endif
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            const uint32_t a32 = static_cast<uint32_t>(a);
            const uint32_t am_mont = d_mont30_mul_lazy(a32, ctx.r2, ctx.p, ctx.ni);
            return pow_mont_u32(am_mont, a32 + 1u, ctx);
        } else {
            const uint32_t am = d_mod32_rare(a, ctx.p);
            if (!am) return 0u;
            const uint32_t pm1 = ctx.p - 1u;
            const u64 e = d_mod32_rare(a + 1ULL, pm1);
            const uint32_t am_mont = d_mont30_mul_lazy(am, ctx.r2, ctx.p, ctx.ni);
            return pow_mont_u32(am_mont, static_cast<uint32_t>(e), ctx);
        }
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val term_with_amont(u64 a, Val a_mont, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            return pow_mont_u32(a_mont, static_cast<uint32_t>(a) + 1u, ctx);
        } else {
            return term<false>(a, ctx);
        }
    }
    template<bool AllGtMaxA>
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) {
        const uint32_t am = AllGtMaxA ? static_cast<uint32_t>(a) : d_mod32_rare(a, ctx.p);
        if (!am) return 0u;
        const uint32_t pm1 = ctx.p - 1u;
        const u64 e = AllGtMaxA ? (a + 1ULL) : static_cast<u64>(d_mod32_rare(a + 1ULL, pm1));
        if (e == 0ULL) return ctx.one;
        if (e < (static_cast<u64>(ctx.p) >> 2)) {
            const uint32_t inv_a = gfp_gpu::d_inv_mod_32(am, ctx.p, ctx.ni);
            return pow_mont(d_mont30_mul_lazy(inv_a, ctx.r2, ctx.p, ctx.ni), e, ctx);
        }
        return pow_mont(d_mont30_mul_lazy(am, ctx.r2, ctx.p, ctx.ni), pm1 - e, ctx);
    }
};

template<>
struct GpuTierOps<1> {
    using Val = uint32_t;
    using Ctx = Mont30Ctx;
    static constexpr bool kIs64 = false;
    static constexpr uint32_t kMaxSmemMonoidB128 = 64u;
    static constexpr uint32_t kMaxSmemMonoidB64  = 128u;

    __device__ __forceinline__ static Ctx make(u64 p64) {
        const uint32_t p = static_cast<uint32_t>(p64);
        const uint32_t ni = gfp_gpu::d_mont32_ninv(p);
        const uint32_t one = gfp_gpu::compute_mont32_one(p);
        uint32_t r2 = one;
        #pragma unroll
        for (int i = 0; i < 4; ++i) r2 = gfp_gpu::d_madd32(r2, r2, p);
        #pragma unroll
        for (int i = 0; i < 3; ++i) r2 = d_mont32_mul_exact(r2, r2, p, ni);
        return {p, ni, one, r2};
    }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) { return d_mont32_mul_exact(a, b, ctx.p, ctx.ni); }
    __device__ __forceinline__ static Val canon(Val v, const Ctx&) { return v; }
    __device__ __forceinline__ static Val add_mod(Val a, Val b, const Ctx& ctx) { return gfp_gpu::d_madd32(a, b, ctx.p); }
    __device__ __forceinline__ static Val to_mont(u64 a, const Ctx& ctx, bool all_gt) {
        const uint32_t am = all_gt ? static_cast<uint32_t>(a) : d_mod32_rare(a, ctx.p);
        return d_mont32_mul_exact(am, ctx.r2, ctx.p, ctx.ni);
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val to_mont_t(u64 a, const Ctx& ctx) {
        return to_mont(a, ctx, FastProd);
    }
    __device__ __forceinline__ static Val pow_mont(Val a_mont, u64 e, const Ctx& ctx) {
        if (e == 0ULL) return ctx.one;
        if (e == 1ULL) return a_mont;
        const int top = 63 - __clzll(e);
#if CSSV_OPT_W2_TIER0
        const uint32_t a2 = d_mont32_mul_exact(a_mont, a_mont, ctx.p, ctx.ni);
        const uint32_t a3 = d_mont32_mul_exact(a2, a_mont, ctx.p, ctx.ni);
        int bit = top;
        uint32_t val;
        if (bit >= 1 && ((e >> (bit - 1)) & 1ULL)) { val = a3; bit -= 2; }
        else { val = a_mont; bit -= 1; }
        while (bit >= 0) {
            if (!((e >> bit) & 1ULL)) {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                --bit;
            } else if (bit >= 1 && ((e >> (bit - 1)) & 1ULL)) {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, a3, ctx.p, ctx.ni);
                bit -= 2;
            } else {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, a_mont, ctx.p, ctx.ni);
                --bit;
            }
        }
        return val;
#else
        uint32_t val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
            if ((e >> bit) & 1ULL) val = d_mont32_mul_exact(val, a_mont, ctx.p, ctx.ni);
        }
        return val;
#endif
    }
    __device__ __forceinline__ static Val pow_mont_u32(Val a_mont, uint32_t e, const Ctx& ctx) {
        if (e == 0u) return ctx.one;
        if (e == 1u) return a_mont;
        const int top = 31 - __clz(e);
#if CSSV_OPT_W2_TIER0
        const uint32_t a2 = d_mont32_mul_exact(a_mont, a_mont, ctx.p, ctx.ni);
        const uint32_t a3 = d_mont32_mul_exact(a2, a_mont, ctx.p, ctx.ni);
        int bit = top;
        uint32_t val;
        if (bit >= 1 && ((e >> (bit - 1)) & 1u)) { val = a3; bit -= 2; }
        else { val = a_mont; bit -= 1; }
        while (bit >= 0) {
            if (!((e >> bit) & 1u)) {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                --bit;
            } else if (bit >= 1 && ((e >> (bit - 1)) & 1u)) {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, a3, ctx.p, ctx.ni);
                bit -= 2;
            } else {
                val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
                val = d_mont32_mul_exact(val, a_mont, ctx.p, ctx.ni);
                --bit;
            }
        }
        return val;
#else
        uint32_t val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = d_mont32_mul_exact(val, val, ctx.p, ctx.ni);
            if ((e >> bit) & 1u) val = d_mont32_mul_exact(val, a_mont, ctx.p, ctx.ni);
        }
        return val;
#endif
    }
    __device__ __forceinline__ static void pow_pair_fast(uint32_t /*a0*/, uint32_t /*a1*/, Val am0, Val am1,
                                                         uint32_t e0, uint32_t e1, const Ctx& ctx,
                                                         Val& o0, Val& o1) {
        const int top0 = 31 - __clz(e0), top1 = 31 - __clz(e1);
        if (top0 != top1 || top0 < 1) { o0 = pow_mont_u32(am0, e0, ctx); o1 = pow_mont_u32(am1, e1, ctx); return; }
        uint32_t v0 = am0, v1 = am1;
        for (int bit = top0 - 1; bit >= 0; --bit) {
            v0 = d_mont32_mul_exact(v0, v0, ctx.p, ctx.ni);
            v1 = d_mont32_mul_exact(v1, v1, ctx.p, ctx.ni);
            if ((e0 >> bit) & 1u) v0 = d_mont32_mul_exact(v0, am0, ctx.p, ctx.ni);
            if ((e1 >> bit) & 1u) v1 = d_mont32_mul_exact(v1, am1, ctx.p, ctx.ni);
        }
        o0 = v0; o1 = v1;
    }
    __device__ __forceinline__ static void pow_quad_fast(Val am0, Val am1, Val am2, Val am3,
                                                         uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3,
                                                         const Ctx& ctx,
                                                         Val& o0, Val& o1, Val& o2, Val& o3) {
        const int top0 = 31 - __clz(e0), top3 = 31 - __clz(e3);
        if (top0 != top3 || top0 < 2) {
            o0 = pow_mont_u32(am0, e0, ctx); o1 = pow_mont_u32(am1, e1, ctx);
            o2 = pow_mont_u32(am2, e2, ctx); o3 = pow_mont_u32(am3, e3, ctx);
            return;
        }
        uint32_t v0 = am0, v1 = am1, v2 = am2, v3 = am3;
        for (int bit = top0 - 1; bit >= 0; --bit) {
            v0 = d_mont32_mul_exact(v0, v0, ctx.p, ctx.ni);
            v1 = d_mont32_mul_exact(v1, v1, ctx.p, ctx.ni);
            v2 = d_mont32_mul_exact(v2, v2, ctx.p, ctx.ni);
            v3 = d_mont32_mul_exact(v3, v3, ctx.p, ctx.ni);
            if ((e0 >> bit) & 1u) v0 = d_mont32_mul_exact(v0, am0, ctx.p, ctx.ni);
            if ((e1 >> bit) & 1u) v1 = d_mont32_mul_exact(v1, am1, ctx.p, ctx.ni);
            if ((e2 >> bit) & 1u) v2 = d_mont32_mul_exact(v2, am2, ctx.p, ctx.ni);
            if ((e3 >> bit) & 1u) v3 = d_mont32_mul_exact(v3, am3, ctx.p, ctx.ni);
        }
        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            const uint32_t a32 = static_cast<uint32_t>(a);
            return pow_mont_u32(d_mont32_mul_exact(a32, ctx.r2, ctx.p, ctx.ni), a32 + 1u, ctx);
        } else {
            const uint32_t am = d_mod32_rare(a, ctx.p);
            if (!am) return 0u;
            const uint32_t pm1 = ctx.p - 1u;
            const u64 e = d_mod32_rare(a + 1ULL, pm1);
            return pow_mont_u32(d_mont32_mul_exact(am, ctx.r2, ctx.p, ctx.ni), static_cast<uint32_t>(e), ctx);
        }
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val term_with_amont(u64 a, Val a_mont, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) return pow_mont_u32(a_mont, static_cast<uint32_t>(a) + 1u, ctx);
        else return term<false>(a, ctx);
    }
    template<bool AllGtMaxA>
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) {
        const uint32_t am = AllGtMaxA ? static_cast<uint32_t>(a) : d_mod32_rare(a, ctx.p);
        if (!am) return 0u;
        const uint32_t pm1 = ctx.p - 1u;
        const u64 e = AllGtMaxA ? (a + 1ULL) : static_cast<u64>(d_mod32_rare(a + 1ULL, pm1));
        if (e == 0ULL) return ctx.one;
        if (e < (static_cast<u64>(ctx.p) >> 2)) {
            const uint32_t inv_a = gfp_gpu::d_inv_mod_32(am, ctx.p, ctx.ni);
            return pow_mont(d_mont32_mul_exact(inv_a, ctx.r2, ctx.p, ctx.ni), e, ctx);
        }
        return pow_mont(d_mont32_mul_exact(am, ctx.r2, ctx.p, ctx.ni), pm1 - e, ctx);
    }
};

struct Mont62Ctx {
    u64 p, one;
    uint32_t n0, n1, ni32, k, m32;
};

template<bool Under47>
struct Mont62OpsBase {
    using Val = u64;
    using Ctx = Mont62Ctx;
    static constexpr bool kIs64 = true;
    static constexpr uint32_t kMaxSmemMonoidB128 = 32u;
    static constexpr uint32_t kMaxSmemMonoidB64  = 64u;

    __device__ __forceinline__ static Ctx make(u64 p) {
        const uint32_t n0 = static_cast<uint32_t>(p), n1 = static_cast<uint32_t>(p >> 32);
        const uint32_t ni32 = gfp_gpu::d_mont32_ninv(n0);
        const float inv_p = gfp_gpu::d_rcp_approx(static_cast<float>(p));
        // Compute one = 2^64 mod p reusing inv_p (1 shared MUFU.RCP total!)
        const u64 q = static_cast<u64>(inv_p * 18446744073709551616.0f);
        int64_t rem = static_cast<int64_t>(UINT64_C(0) - q * p);
        const int64_t dq = static_cast<int64_t>(static_cast<float>(rem) * inv_p);
        rem -= dq * static_cast<int64_t>(p);
        const int64_t sp = static_cast<int64_t>(p);
        if (rem < 0) rem += sp;
        if (rem < 0) rem += sp;
        if (rem >= sp) rem -= sp;
        if (rem >= sp) rem -= sp;
        const u64 one = static_cast<u64>(rem);
        const uint32_t k = static_cast<uint32_t>(63 - __clzll(p));
        const uint32_t m32 = d_compute_m32_gt32(p, k, inv_p);
        return {p, one, n0, n1, ni32, k, m32};
    }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) {
        return d_mont62_mul_lazy(a, b, ctx.n0, ctx.n1, ctx.ni32);
    }
    __device__ __forceinline__ static Val sqr(Val a, const Ctx& ctx) {
        return d_mont62_sqr_lazy<Under47>(a, ctx.n0, ctx.n1, ctx.ni32);
    }
    __device__ __forceinline__ static Val canon(Val v, const Ctx& ctx) { return d_canon62(v, ctx.p); }
    __device__ __forceinline__ static Val add_mod(Val a, Val b, const Ctx& ctx) { return gfp_gpu::d_madd(a, b, ctx.p); }

    __device__ __forceinline__ static u64 compute_r2(const Ctx& ctx) {
        u64 r2 = ctx.one;
        #pragma unroll
        for (int i = 0; i < 4; ++i) r2 = gfp_gpu::d_madd(r2, r2, ctx.p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) r2 = sqr(r2, ctx);
        return d_canon62(r2, ctx.p);
    }
    __device__ __forceinline__ static Val to_mont(u64 a, const Ctx& ctx, bool all_gt) {
        const u64 am = all_gt ? a : d_mod64_rare(a, ctx.p);
        if (am < (1ULL << 29)) {
            return d_canon62(d_mul_small_u29_lazy(ctx.one, static_cast<uint32_t>(am), ctx.n0, ctx.n1, ctx.k, ctx.m32), ctx.p);
        }
        return d_canon62(mul(am, compute_r2(ctx), ctx), ctx.p);
    }
    __device__ __forceinline__ static Val pow_small_u29(uint32_t am, Val a_mont, u64 e, const Ctx& ctx) {
        if (e == 0ULL) return ctx.one;
        if (e == 1ULL) return a_mont;
        const int top = 63 - __clzll(e);
        u64 val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = sqr(val, ctx);
            if ((e >> bit) & 1ULL) {
#if CSSV_OPT_BARRETT33
                val = d_mul_small_u29_lazy(val, am, ctx.n0, ctx.n1, ctx.k, ctx.m32);
#else
                val = mul(val, a_mont, ctx);
#endif
            }
        }
        return val;
    }
    __device__ __forceinline__ static Val pow_large(u64 am, u64 e, const Ctx& ctx) {
        if (e == 0ULL) return ctx.one;
        const u64 a_mont = mul(am, compute_r2(ctx), ctx);
        if (e == 1ULL) return a_mont;
        const int top = 63 - __clzll(e);
        u64 val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = sqr(val, ctx);
            if ((e >> bit) & 1ULL) val = mul(val, a_mont, ctx);
        }
        return val;
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val to_mont_t(u64 a, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            return d_canon62(d_mul_small_u29_lazy<true>(ctx.one, static_cast<uint32_t>(a), ctx.n0, ctx.n1, ctx.k, ctx.m32), ctx.p);
        } else {
            return to_mont(a, ctx, false);
        }
    }
    __device__ __forceinline__ static Val pow_small_u29_fast(uint32_t am, Val a_mont, uint32_t e, const Ctx& ctx) {
        const int top = 31 - __clz(e);
        u64 val = a_mont;
        for (int bit = top - 1; bit >= 0; --bit) {
            val = sqr(val, ctx);
            if ((e >> bit) & 1u) {
#if CSSV_OPT_BARRETT33
                val = d_mul_small_u29_lazy<true>(val, am, ctx.n0, ctx.n1, ctx.k, ctx.m32);
#else
                val = mul(val, a_mont, ctx);
#endif
            }
        }
        return val;
    }
    __device__ __forceinline__ static void pow_pair_fast(uint32_t a0, uint32_t a1, Val am0, Val am1,
                                                         uint32_t e0, uint32_t e1, const Ctx& ctx,
                                                         Val& o0, Val& o1) {
        const int top0 = 31 - __clz(e0), top1 = 31 - __clz(e1);
        if (top0 != top1 || top0 < 1) {
            o0 = pow_small_u29_fast(a0, am0, e0, ctx);
            o1 = pow_small_u29_fast(a1, am1, e1, ctx);
            return;
        }
        u64 v0 = am0, v1 = am1;
        for (int bit = top0 - 1; bit >= 0; --bit) {
            v0 = sqr(v0, ctx);
            v1 = sqr(v1, ctx);
            if ((e0 >> bit) & 1u) {
#if CSSV_OPT_BARRETT33
                v0 = d_mul_small_u29_lazy<true>(v0, a0, ctx.n0, ctx.n1, ctx.k, ctx.m32);
#else
                v0 = mul(v0, am0, ctx);
#endif
            }
            if ((e1 >> bit) & 1u) {
#if CSSV_OPT_BARRETT33
                v1 = d_mul_small_u29_lazy<true>(v1, a1, ctx.n0, ctx.n1, ctx.k, ctx.m32);
#else
                v1 = mul(v1, am1, ctx);
#endif
            }
        }
        o0 = v0; o1 = v1;
    }
    __device__ __forceinline__ static void pow_quad_fast(Val, Val, Val, Val, uint32_t, uint32_t, uint32_t, uint32_t,
                                                         const Ctx&, Val&, Val&, Val&, Val&) {}
    template<bool FastProd>
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            const uint32_t a32 = static_cast<uint32_t>(a);
            const u64 a_mont = d_mul_small_u29_lazy<true>(ctx.one, a32, ctx.n0, ctx.n1, ctx.k, ctx.m32);
            return pow_small_u29_fast(a32, a_mont, a32 + 1u, ctx);
        } else {
            const u64 am = d_mod64_rare(a, ctx.p);
            if (!am) return 0ULL;
            const u64 e = d_mod64_rare(a + 1ULL, ctx.p - 1ULL);
            if (am < (1ULL << 29)) {
                const uint32_t am32 = static_cast<uint32_t>(am);
                const u64 a_mont = d_mul_small_u29_lazy<false>(ctx.one, am32, ctx.n0, ctx.n1, ctx.k, ctx.m32);
                return pow_small_u29(am32, a_mont, e, ctx);
            }
            return pow_large(am, e, ctx);
        }
    }
    template<bool FastProd>
    __device__ __forceinline__ static Val term_with_amont(u64 a, Val a_mont, const Ctx& ctx) {
        if constexpr (FastProd && CSSV_OPT_FASTPROD) {
            const uint32_t a32 = static_cast<uint32_t>(a);
            return pow_small_u29_fast(a32, a_mont, a32 + 1u, ctx);
        } else {
            return term<false>(a, ctx);
        }
    }
    template<bool AllGtMaxA>
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) {
        const u64 am = AllGtMaxA ? a : d_mod64_rare(a, ctx.p);
        if (!am) return 0ULL;
        const u64 pm1 = ctx.p - 1ULL;
        const u64 e = AllGtMaxA ? (a + 1ULL) : d_mod64_rare(a + 1ULL, pm1);
        if (e == 0ULL) return ctx.one;
        if (e < (ctx.p >> 2)) {
            const u64 inv_a = d_inv_mod62_ptx(am, ctx.p, ctx.ni32);
            return pow_large(inv_a, e, ctx);
        }
        if (am < (1ULL << 29)) {
            const uint32_t am32 = static_cast<uint32_t>(am);
            const u64 a_mont = d_mul_small_u29_lazy(ctx.one, am32, ctx.n0, ctx.n1, ctx.k, ctx.m32);
            return pow_small_u29(am32, a_mont, pm1 - e, ctx);
        }
        return pow_large(am, pm1 - e, ctx);
    }
};

template<> struct GpuTierOps<2> : Mont62OpsBase<true>  {}; // 2^32 <= p < 2^47
template<> struct GpuTierOps<3> : Mont62OpsBase<false> {}; // 2^47 <= p < 2^62

// ==================== HIT EMISSION & ALIVE BITSET HELPERS ====================
__device__ __forceinline__ void d_emit_hit(u64 p, uint32_t idx, uint8_t sign_bit,
                                           CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                           uint32_t* __restrict__ d_hit_count,
                                           uint32_t* __restrict__ d_hit_ov) {
    const uint32_t slot = atomicAdd(d_hit_count, 1u);
    if (slot < hit_cap) {
        CssvGpuHit h;
        h.prime = p;
        h.idx = idx;
        h.sign_bit = sign_bit;
        h.pad[0] = h.pad[1] = h.pad[2] = 0;
        d_hits[slot] = h;
    } else {
        atomicExch(d_hit_ov, 1u);
    }
}

template<int Tier>
__device__ __forceinline__ void d_check_match(uint32_t idx, uint32_t mask,
                                              typename GpuTierOps<Tier>::Val prod_raw,
                                              const typename GpuTierOps<Tier>::Ctx& ctx,
                                              CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                              uint32_t* __restrict__ d_hit_count,
                                              uint32_t* __restrict__ d_hit_ov) {
    using Ops = GpuTierOps<Tier>;
    const auto prod = Ops::canon(prod_raw, ctx);
    if (prod == 0) return;
    if ((mask & 1u) && prod == Ops::one(ctx))
        d_emit_hit(Ops::prime(ctx), idx, 0u, d_hits, hit_cap, d_hit_count, d_hit_ov);
    if ((mask & 2u) && prod == Ops::neg_one(ctx))
        d_emit_hit(Ops::prime(ctx), idx, 1u, d_hits, hit_cap, d_hit_count, d_hit_ov);
}

// Helper for 32-bit SoA SMEM storage (0 bank conflicts for both u32 and u64!)
template<typename Val>
struct SmemBuf {
    uint32_t* lo;
    uint32_t* hi;
    uint32_t bdim;
    uint32_t tid;
    __device__ __forceinline__ SmemBuf(void* raw, uint32_t M, uint32_t bd, uint32_t t)
        : lo(reinterpret_cast<uint32_t*>(raw)),
          hi(reinterpret_cast<uint32_t*>(raw) + (sizeof(Val) == 8 ? (M * bd) : 0u)),
          bdim(bd), tid(t) {}
    __device__ __forceinline__ Val load(uint32_t r) const {
        if constexpr (sizeof(Val) == 4) {
            return lo[r * bdim + tid];
        } else {
            const uint32_t l = lo[r * bdim + tid];
            const uint32_t h = hi[r * bdim + tid];
            return static_cast<u64>(l) | (static_cast<u64>(h) << 32);
        }
    }
    __device__ __forceinline__ void store(uint32_t r, Val v) const {
        if constexpr (sizeof(Val) == 4) {
            lo[r * bdim + tid] = v;
        } else {
            lo[r * bdim + tid] = static_cast<uint32_t>(v);
            hi[r * bdim + tid] = static_cast<uint32_t>(v >> 32);
        }
    }
};

// ==================== SPECIALIZED SCAN ROUTINES (ZERO DIV/CALL, ZERO SMEM FOR T<=4) ====================
// Dense 2-bit alive bitset: d_alive[w] packs 16 candidates (bits [2k, 2k+1] = {minus_alive, plus_alive}).
// All 32 lanes in a warp read the identical d_alive[w] -> 100% warp-uniform L1 broadcast!

// Mode 0: terms == 2 specialized register sliding window (0 SMEM, 1.0 outer mul/cand!)
template<int Tier, int Step, bool AllGtMaxA>
__device__ __forceinline__ void d_scan_t2(u64 start_x, const uint32_t* __restrict__ d_alive,
                                          uint32_t idx_lo, uint32_t idx_hi,
                                          const typename GpuTierOps<Tier>::Ctx& ctx,
                                          CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                          uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    const uint32_t w_lo = idx_lo >> 4;
    const uint32_t w_hi = (idx_hi + 15u) >> 4;
    const Val step_one = (Step == 1) ? Ops::one(ctx) : Ops::add_mod(Ops::one(ctx), Ops::one(ctx), ctx);

    #pragma unroll
    for (uint32_t lane = 0u; lane < static_cast<uint32_t>(Step); ++lane) {
        u64 last_a = 0ULL;
        Val last_v = 0;
        u64 am_a = 0ULL;
        Val am_v = 0;
        auto eval_term = [&](u64 a) -> Val {
#if CSSV_OPT_INC_AMONT
            if constexpr (AllGtMaxA) {
                if (am_a != 0ULL && a == am_a + static_cast<u64>(Step)) {
                    am_v = Ops::add_mod(am_v, step_one, ctx);
                    am_a = a;
                    return Ops::template term_with_amont<true>(a, am_v, ctx);
                }
                am_v = Ops::template to_mont_t<AllGtMaxA>(a, ctx);
                am_a = a;
                return Ops::template term_with_amont<true>(a, am_v, ctx);
            } else {
                return Ops::template term<false>(a, ctx);
            }
#else
            return Ops::template term<AllGtMaxA>(a, ctx);
#endif
        };

        for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
            const uint32_t w = __ldg(&d_alive[w_idx]);
            if (w == 0u) continue;
            uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
            const uint32_t base_i = w_idx << 4;
            if constexpr (Step == 2) {
                const uint32_t par = static_cast<uint32_t>((start_x + base_i) & 1ULL);
                pair_bits &= (par == lane) ? 0x11111111u : 0x44444444u;
            }
            if (w_idx == w_lo && (idx_lo & 15u) != 0u) {
                pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
            }
#if CSSV_OPT_ILP_PAIR && CSSV_OPT_FASTPROD
            if constexpr (AllGtMaxA && Step == 1) {
                if (pair_bits == 0x55555555u && base_i + 16u <= idx_hi) {
                    const uint32_t x0 = static_cast<uint32_t>(start_x + static_cast<u64>(base_i));
                    if (last_a != static_cast<u64>(x0)) {
                        last_v = eval_term(static_cast<u64>(x0));
                        last_a = static_cast<u64>(x0);
                    }
                    // Ensure am_v tracks x0 in Montgomery domain
                    if (am_a != static_cast<u64>(x0)) { am_v = Ops::template to_mont_t<true>(static_cast<u64>(x0), ctx); am_a = x0; }
                    if constexpr (!Ops::kIs64) {
                        // Tier 0/1: 4-way lockstep ILP=4!
                        for (uint32_t g4 = 0u; g4 < 16u; g4 += 4u) {
                            const uint32_t a1 = x0 + g4 + 1u, a2 = a1 + 1u, a3 = a1 + 2u, a4 = a1 + 3u;
                            const Val am1 = Ops::add_mod(am_v, step_one, ctx);
                            const Val am2 = Ops::add_mod(am1,  step_one, ctx);
                            const Val am3 = Ops::add_mod(am2,  step_one, ctx);
                            const Val am4 = Ops::add_mod(am3,  step_one, ctx);
                            am_v = am4; am_a = a4;
                            Val t1, t2, t3, t4;
                            Ops::pow_quad_fast(am1, am2, am3, am4, a1 + 1u, a2 + 1u, a3 + 1u, a4 + 1u, ctx, t1, t2, t3, t4);
                            const uint32_t b_sh = g4 << 1;
                            d_check_match<Tier>(base_i + g4 + 0u, (w >> (b_sh + 0u)) & 3u, Ops::mul(last_v, t1, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            d_check_match<Tier>(base_i + g4 + 1u, (w >> (b_sh + 2u)) & 3u, Ops::mul(t1, t2, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            d_check_match<Tier>(base_i + g4 + 2u, (w >> (b_sh + 4u)) & 3u, Ops::mul(t2, t3, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            d_check_match<Tier>(base_i + g4 + 3u, (w >> (b_sh + 6u)) & 3u, Ops::mul(t3, t4, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            last_v = t4; last_a = a4;
                        }
                    } else {
                        // Tier 2/3: 2-way lockstep ILP=2!
                        for (uint32_t g2 = 0u; g2 < 16u; g2 += 2u) {
                            const uint32_t a1 = x0 + g2 + 1u, a2 = a1 + 1u;
                            const Val am1 = Ops::add_mod(am_v, step_one, ctx);
                            const Val am2 = Ops::add_mod(am1,  step_one, ctx);
                            am_v = am2; am_a = a2;
                            Val t1, t2;
                            Ops::pow_pair_fast(a1, a2, am1, am2, a1 + 1u, a2 + 1u, ctx, t1, t2);
                            const uint32_t b_sh = g2 << 1;
                            d_check_match<Tier>(base_i + g2 + 0u, (w >> (b_sh + 0u)) & 3u, Ops::mul(last_v, t1, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            d_check_match<Tier>(base_i + g2 + 1u, (w >> (b_sh + 2u)) & 3u, Ops::mul(t1, t2, ctx), ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                            last_v = t2; last_a = a2;
                        }
                    }
                    continue;
                }
            }
#endif
            while (pair_bits) {
                const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
                pair_bits &= pair_bits - 1u;
                const uint32_t idx = base_i + (bit2 >> 1);
                if (idx >= idx_hi) break;
                const uint32_t mask = (w >> bit2) & 3u;
                const u64 x = start_x + static_cast<u64>(idx);
                const Val v0 = (last_a == x) ? last_v : eval_term(x);
                const Val v1 = eval_term(x + static_cast<u64>(Step));
                last_a = x + static_cast<u64>(Step);
                last_v = v1;
                const Val prod = Ops::mul(v0, v1, ctx);
                d_check_match<Tier>(idx, mask, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
            }
        }
    }
}

// Mode 1: terms in {3, 4} specialized register sliding window (0 SMEM!)
template<int Tier, int TermsC, int Step, bool AllGtMaxA>
__device__ __forceinline__ void d_scan_t34(u64 start_x, const uint32_t* __restrict__ d_alive,
                                           uint32_t idx_lo, uint32_t idx_hi,
                                           const typename GpuTierOps<Tier>::Ctx& ctx,
                                           CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                           uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    const uint32_t w_lo = idx_lo >> 4;
    const uint32_t w_hi = (idx_hi + 15u) >> 4;
    const Val step_one = (Step == 1) ? Ops::one(ctx) : Ops::add_mod(Ops::one(ctx), Ops::one(ctx), ctx);

    #pragma unroll
    for (uint32_t lane = 0u; lane < static_cast<uint32_t>(Step); ++lane) {
        bool valid = false;
        u64 win_x = 0ULL;
        Val v[TermsC];
        u64 am_a = 0ULL;
        Val am_v = 0;
        auto eval_term = [&](u64 a) -> Val {
#if CSSV_OPT_INC_AMONT
            if constexpr (AllGtMaxA) {
                if (am_a != 0ULL && a == am_a + static_cast<u64>(Step)) {
                    am_v = Ops::add_mod(am_v, step_one, ctx);
                    am_a = a;
                    return Ops::template term_with_amont<true>(a, am_v, ctx);
                }
                am_v = Ops::template to_mont_t<AllGtMaxA>(a, ctx);
                am_a = a;
                return Ops::template term_with_amont<true>(a, am_v, ctx);
            } else {
                return Ops::template term<false>(a, ctx);
            }
#else
            return Ops::template term<AllGtMaxA>(a, ctx);
#endif
        };

        for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
            const uint32_t w = __ldg(&d_alive[w_idx]);
            if (w == 0u) continue;
            uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
            const uint32_t base_i = w_idx << 4;
            if constexpr (Step == 2) {
                const uint32_t par = static_cast<uint32_t>((start_x + base_i) & 1ULL);
                pair_bits &= (par == lane) ? 0x11111111u : 0x44444444u;
            }
            if (w_idx == w_lo && (idx_lo & 15u) != 0u) {
                pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
            }
            while (pair_bits) {
                const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
                pair_bits &= pair_bits - 1u;
                const uint32_t idx = base_i + (bit2 >> 1);
                if (idx >= idx_hi) break;
                const uint32_t mask = (w >> bit2) & 3u;
                const u64 x = start_x + static_cast<u64>(idx);
                const u64 gap = valid ? ((x - win_x) >> (Step - 1)) : static_cast<u64>(TermsC);
                if (!valid || gap >= static_cast<u64>(TermsC)) {
                    #pragma unroll
                    for (int r = 0; r < TermsC; ++r) v[r] = eval_term(x + static_cast<u64>(r * Step));
                    win_x = x;
                    valid = true;
                } else if (gap == 1ULL) {
                    #pragma unroll
                    for (int r = 0; r < TermsC - 1; ++r) v[r] = v[r + 1];
                    v[TermsC - 1] = eval_term(x + static_cast<u64>((TermsC - 1) * Step));
                    win_x = x;
                } else if (gap == 2ULL) {
                    if constexpr (TermsC == 3) {
                        v[0] = v[2];
                        v[1] = eval_term(x + static_cast<u64>(Step));
                        v[2] = eval_term(x + static_cast<u64>(2 * Step));
                    } else {
                        v[0] = v[2]; v[1] = v[3];
                        v[2] = eval_term(x + static_cast<u64>(2 * Step));
                        v[3] = eval_term(x + static_cast<u64>(3 * Step));
                    }
                    win_x = x;
                } else {
                    // TermsC == 4 && gap == 3
                    v[0] = v[TermsC - 1];
                    #pragma unroll
                    for (int r = 1; r < TermsC; ++r) v[r] = eval_term(x + static_cast<u64>(r * Step));
                    win_x = x;
                }
                Val prod;
                if constexpr (TermsC == 3) {
                    prod = Ops::mul(Ops::mul(v[0], v[1], ctx), v[2], ctx);
                } else {
                    prod = Ops::mul(Ops::mul(v[0], v[1], ctx), Ops::mul(v[2], v[3], ctx), ctx);
                }
                d_check_match<Tier>(idx, mask, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
            }
        }
    }
}

// Mode 2: Blocked Prefix-Suffix Monoid (32-bit SoA SMEM or L2-resident SoA Ring; ZERO inversions, fixed dead muls!)
template<int Tier, int Step, bool AllGtMaxA, bool UseGlobalRing>
__device__ __forceinline__ void d_scan_monoid(u64 start_x, uint32_t M,
                                              const uint32_t* __restrict__ d_alive,
                                              uint32_t idx_lo, uint32_t idx_hi,
                                              const typename GpuTierOps<Tier>::Ctx& ctx,
                                              CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                              uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov,
                                              void* buf_raw, uint32_t buf_stride, uint32_t buf_tid) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    const Val v_one = Ops::one(ctx);
    const Val step_one = (Step == 1) ? v_one : Ops::add_mod(v_one, v_one, ctx);
    SmemBuf<Val> buf(buf_raw, M, buf_stride, buf_tid);
    const uint32_t w_lo = idx_lo >> 4;
    const uint32_t w_hi = (idx_hi + 15u) >> 4;

    #pragma unroll
    for (uint32_t lane = 0u; lane < static_cast<uint32_t>(Step); ++lane) {
        bool valid = false;
        u64 blk_x0 = 0ULL;
        uint32_t pos = 0u;
        Val prefix = v_one;
        u64 am_a = 0ULL;
        Val am_v = 0;
        auto eval_term = [&](u64 a) -> Val {
#if CSSV_OPT_INC_AMONT
            if constexpr (AllGtMaxA) {
                if (am_a != 0ULL && a == am_a + static_cast<u64>(Step)) {
                    am_v = Ops::add_mod(am_v, step_one, ctx);
                    am_a = a;
                    return Ops::template term_with_amont<true>(a, am_v, ctx);
                }
                am_v = Ops::template to_mont_t<AllGtMaxA>(a, ctx);
                am_a = a;
                return Ops::template term_with_amont<true>(a, am_v, ctx);
            } else {
                return Ops::template term<false>(a, ctx);
            }
#else
            return Ops::template term<AllGtMaxA>(a, ctx);
#endif
        };

        for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
            const uint32_t w = __ldg(&d_alive[w_idx]);
            if (w == 0u) continue;
            uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
            const uint32_t base_i = w_idx << 4;
            if constexpr (Step == 2) {
                const uint32_t par = static_cast<uint32_t>((start_x + base_i) & 1ULL);
                pair_bits &= (par == lane) ? 0x11111111u : 0x44444444u;
            }
            if (w_idx == w_lo && (idx_lo & 15u) != 0u) {
                pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
            }
#if CSSV_OPT_ILP_PAIR && CSSV_OPT_FASTPROD
            if constexpr (AllGtMaxA) {
                const uint32_t par_full = (Step == 1) ? 0x55555555u
                    : (((static_cast<uint32_t>((start_x + base_i) & 1ULL) == lane) ? 0x11111111u : 0x44444444u));
                if (valid && pair_bits == par_full && base_i + 16u <= idx_hi) {
                    const uint32_t start_off = (Step == 1) ? 0u : ((static_cast<uint32_t>((start_x + base_i) & 1ULL) == lane) ? 0u : 1u);
                    const u64 first_x = start_x + static_cast<u64>(base_i + start_off);
                    const u64 expect_x = blk_x0 + static_cast<u64>(pos + 1u) * static_cast<u64>(Step);
                    if (first_x == expect_x) {
                        uint32_t k = start_off;
                        while (k < 16u) {
                            if (k + static_cast<uint32_t>(Step) < 16u && pos + 2u < M) {
                                const uint32_t a0 = static_cast<uint32_t>(blk_x0 + static_cast<u64>(M + pos) * static_cast<u64>(Step));
                                const uint32_t a1 = a0 + static_cast<uint32_t>(Step);
                                Val am0, am1;
                                if (am_a != 0ULL && static_cast<u64>(a0) == am_a + static_cast<u64>(Step)) {
                                    am0 = Ops::add_mod(am_v, step_one, ctx);
                                } else {
                                    am0 = Ops::template to_mont_t<true>(static_cast<u64>(a0), ctx);
                                }
                                am1 = Ops::add_mod(am0, step_one, ctx);
                                am_v = am1; am_a = a1;
                                Val v0, v1;
                                Ops::pow_pair_fast(a0, a1, am0, am1, a0 + 1u, a1 + 1u, ctx, v0, v1);
                                buf.store(pos, v0);
                                prefix = (pos == 0u) ? v0 : Ops::mul(prefix, v0, ctx);
                                ++pos;
                                d_check_match<Tier>(base_i + k, (w >> (k << 1)) & 3u, Ops::mul(buf.load(pos), prefix, ctx),
                                                    ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                                buf.store(pos, v1);
                                prefix = Ops::mul(prefix, v1, ctx);
                                ++pos;
                                const uint32_t k2 = k + static_cast<uint32_t>(Step);
                                d_check_match<Tier>(base_i + k2, (w >> (k2 << 1)) & 3u, Ops::mul(buf.load(pos), prefix, ctx),
                                                    ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                                k += static_cast<uint32_t>(2 * Step);
                            } else {
                                const Val v_in = eval_term(blk_x0 + static_cast<u64>(M + pos) * static_cast<u64>(Step));
                                buf.store(pos, v_in);
                                if (pos + 1u == M) {
                                    Val run = v_in;
                                    for (int r = static_cast<int>(M) - 2; r >= 0; --r) {
                                        run = Ops::mul(buf.load(static_cast<uint32_t>(r)), run, ctx);
                                        buf.store(static_cast<uint32_t>(r), run);
                                    }
                                    blk_x0 += static_cast<u64>(M) * static_cast<u64>(Step);
                                    pos = 0u;
                                    prefix = v_one;
                                } else {
                                    prefix = (pos == 0u) ? v_in : Ops::mul(prefix, v_in, ctx);
                                    ++pos;
                                }
                                const Val prod = (pos == 0u) ? buf.load(0u) : Ops::mul(buf.load(pos), prefix, ctx);
                                d_check_match<Tier>(base_i + k, (w >> (k << 1)) & 3u, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                                k += static_cast<uint32_t>(Step);
                            }
                        }
                        continue;
                    }
                }
            }
#endif
            while (pair_bits) {
                const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
                pair_bits &= pair_bits - 1u;
                const uint32_t idx = base_i + (bit2 >> 1);
                if (idx >= idx_hi) break;
                const uint32_t mask = (w >> bit2) & 3u;
                const u64 x = start_x + static_cast<u64>(idx);
                const u64 cur_x = blk_x0 + static_cast<u64>(pos) * static_cast<u64>(Step);
                const u64 gap = valid ? ((x - cur_x) >> (Step - 1)) : static_cast<u64>(M);

                if (!valid || gap >= static_cast<u64>(M)) {
                    blk_x0 = x;
                    pos = 0u;
                    prefix = v_one;
                    Val run = v_one;
                    for (int r = static_cast<int>(M) - 1; r >= 0; --r) {
                        const Val v = eval_term(blk_x0 + static_cast<u64>(r) * static_cast<u64>(Step));
                        run = (r == static_cast<int>(M) - 1) ? v : Ops::mul(v, run, ctx);
                        buf.store(static_cast<uint32_t>(r), run);
                    }
                    valid = true;
                } else {
                    for (u64 g = 0; g < gap; ++g) {
                        const Val v_in = eval_term(blk_x0 + static_cast<u64>(M + pos) * static_cast<u64>(Step));
                        buf.store(pos, v_in);
                        if (pos + 1u == M) {
                            Val run = v_in;
                            for (int r = static_cast<int>(M) - 2; r >= 0; --r) {
                                run = Ops::mul(buf.load(static_cast<uint32_t>(r)), run, ctx);
                                buf.store(static_cast<uint32_t>(r), run);
                            }
                            blk_x0 += static_cast<u64>(M) * static_cast<u64>(Step);
                            pos = 0u;
                            prefix = v_one;
                        } else {
                            prefix = (pos == 0u) ? v_in : Ops::mul(prefix, v_in, ctx);
                            ++pos;
                        }
                    }
                }
                const Val prod = (pos == 0u) ? buf.load(0u) : Ops::mul(buf.load(pos), prefix, ctx);
                d_check_match<Tier>(idx, mask, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
            }
        }
    }
}

// Mode 3: Large terms (> L2 ring cap) sliding window with zero-CALL PTX Stein XGCD
template<int Tier, int Step, bool AllGtMaxA>
__device__ __forceinline__ void d_scan_stein(u64 start_x, u64 M,
                                             const uint32_t* __restrict__ d_alive,
                                             uint32_t idx_lo, uint32_t idx_hi,
                                             const typename GpuTierOps<Tier>::Ctx& ctx,
                                             CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                             uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    const Val v_one = Ops::one(ctx);
    const u64 p = Ops::prime(ctx);
    const uint32_t w_lo = idx_lo >> 4;
    const uint32_t w_hi = (idx_hi + 15u) >> 4;

    #pragma unroll
    for (uint32_t lane = 0u; lane < static_cast<uint32_t>(Step); ++lane) {
        bool initialized = false;
        u64 previous = 0ULL, zeros = 0ULL;
        Val product = v_one;
        for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
            const uint32_t w = __ldg(&d_alive[w_idx]);
            if (w == 0u) continue;
            uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
            const uint32_t base_i = w_idx << 4;
            if constexpr (Step == 2) {
                const uint32_t par = static_cast<uint32_t>((start_x + base_i) & 1ULL);
                pair_bits &= (par == lane) ? 0x11111111u : 0x44444444u;
            }
            if (w_idx == w_lo && (idx_lo & 15u) != 0u) {
                pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
            }
            while (pair_bits) {
                const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
                pair_bits &= pair_bits - 1u;
                const uint32_t idx = base_i + (bit2 >> 1);
                if (idx >= idx_hi) break;
                const uint32_t mask = (w >> bit2) & 3u;
                const u64 x = start_x + static_cast<u64>(idx);
                const u64 gap = initialized ? ((x - previous) >> (Step - 1)) : M;
                if (!initialized || gap >= (M >> 1)) {
                    product = v_one;
                    zeros = 0ULL;
                    for (u64 j = 0; j < M; ++j) {
                        const Val v = Ops::canon(Ops::template term<AllGtMaxA>(x + j * static_cast<u64>(Step), ctx), ctx);
                        if (v) product = Ops::mul(product, v, ctx);
                        else ++zeros;
                    }
                } else {
                    for (u64 j = 0; j < gap; ++j) {
                        const u64 outgoing = previous + j * static_cast<u64>(Step);
                        const u64 incoming = outgoing + M * static_cast<u64>(Step);
                        if (AllGtMaxA || d_mod64_rare(outgoing, p) != 0ULL) {
                            product = Ops::mul(product, Ops::template inv_term<AllGtMaxA>(outgoing, ctx), ctx);
                        } else {
                            --zeros;
                        }
                        const Val v = Ops::canon(Ops::template term<AllGtMaxA>(incoming, ctx), ctx);
                        if (v) product = Ops::mul(product, v, ctx);
                        else ++zeros;
                    }
                }
                if (!zeros) d_check_match<Tier>(idx, mask, product, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                previous = x;
                initialized = true;
            }
        }
    }
}

// Mode 4: terms == 1 specialized kernel (0 SMEM)
template<int Tier, bool AllGtMaxA>
__device__ __forceinline__ void d_scan_t1(u64 start_x, const uint32_t* __restrict__ d_alive,
                                          uint32_t idx_lo, uint32_t idx_hi,
                                          const typename GpuTierOps<Tier>::Ctx& ctx,
                                          CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                          uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    const Val v_one = Ops::one(ctx);
    const uint32_t w_lo = idx_lo >> 4;
    const uint32_t w_hi = (idx_hi + 15u) >> 4;
    u64 am_a = 0ULL;
    Val am_v = 0;
    for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
        const uint32_t w = __ldg(&d_alive[w_idx]);
        if (w == 0u) continue;
        uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
        const uint32_t base_i = w_idx << 4;
        if (w_idx == w_lo && (idx_lo & 15u) != 0u) pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
        while (pair_bits) {
            const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
            pair_bits &= pair_bits - 1u;
            const uint32_t idx = base_i + (bit2 >> 1);
            if (idx >= idx_hi) break;
            const uint32_t mask = (w >> bit2) & 3u;
            const u64 x = start_x + static_cast<u64>(idx);
            Val prod;
#if CSSV_OPT_INC_AMONT
            if constexpr (AllGtMaxA) {
                if (am_a != 0ULL && x == am_a + 1ULL) { am_v = Ops::add_mod(am_v, v_one, ctx); am_a = x; }
                else { am_v = Ops::to_mont(x, ctx, true); am_a = x; }
                prod = Ops::template term_with_amont<true>(x, am_v, ctx);
            } else {
                prod = Ops::template term<false>(x, ctx);
            }
#else
            prod = Ops::template term<AllGtMaxA>(x, ctx);
#endif
            d_check_match<Tier>(idx, mask, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
        }
    }
}

// ==================== PERSISTENT DYNAMIC 2D WORK-STEALING KERNELS ====================
// Task indexing: chunk-major (ch = task / num_ptiles, pt = task % num_ptiles) -> all CTAs read the SAME <=4096-entry L1 slice!
// Meta layout (uint32_t d_meta[8]):
//   [0]=cand_cnt, [1]=d5_cnt, [2]=gen_cnt, [3]=n_primes, [4]=hit_cnt, [5]=hit_ov, [6]=task_cursor, [7]=reserved

__device__ __forceinline__ void compute_2d_tasks(uint32_t n_primes, uint32_t bdim, uint32_t count, u64 terms,
                                                 uint32_t grid_ctas, uint32_t& num_ptiles, uint32_t& chunk,
                                                 uint32_t& num_chunks, uint32_t& total_tasks) {
    num_ptiles = (n_primes + bdim - 1u) / bdim;
    if (num_ptiles == 0u || count == 0u) { chunk = 1u; num_chunks = 0u; total_tasks = 0u; return; }
    uint32_t min_chunk = (terms <= 8ULL) ? 256u : static_cast<uint32_t>(terms * 8ULL);
    if (min_chunk > count) min_chunk = count;
    // Align min_chunk up to multiple of 16 (d_alive word boundary) unless >= count
    if (min_chunk < count) min_chunk = (min_chunk + 15u) & ~15u;
    uint32_t max_chunk = (min_chunk > 4096u) ? min_chunk : 4096u;
    const uint32_t target_tasks = grid_ctas * 4u;
    uint32_t want_chunks = (num_ptiles >= target_tasks) ? 1u : ((target_tasks + num_ptiles - 1u) / num_ptiles);
    if (want_chunks == 1u && count > max_chunk) {
        chunk = max_chunk;
    } else if (want_chunks <= 1u) {
        chunk = count;
    } else {
        uint32_t c_est = (count + want_chunks - 1u) / want_chunks;
        if (c_est < min_chunk) c_est = min_chunk;
        if (c_est > max_chunk) c_est = max_chunk;
        if (c_est < count) c_est = (c_est + 15u) & ~15u;
        chunk = c_est;
    }
    if (chunk == 0u) chunk = 16u;
    num_chunks = (count + chunk - 1u) / chunk;
    total_tasks = num_ptiles * num_chunks;
}

// Kernel Mode IDs:
//   0 = terms==1, 1 = terms==2, 2 = terms==3, 3 = terms==4,
//   4 = SMEM monoid, 5 = L2 global ring monoid, 6 = Stein XGCD large-terms
template<int Tier, int Mode, int Step, bool AllGtMaxA, int BlockDim, int MinBlocks>
__global__ __launch_bounds__(BlockDim, MinBlocks)
void cssv_persistent_kernel(u64 start_x, uint32_t count, u64 terms,
                            const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_nprimes_ptr,
                            uint32_t prime_cap, uint32_t* __restrict__ d_task_cursor,
                            const uint32_t* __restrict__ d_alive,
                            CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                            uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov,
                            uint32_t* __restrict__ d_ring_global) {
    extern __shared__ uint32_t smem_dyn[];
    __shared__ uint32_t sh_task;

    const uint32_t raw_np = *d_nprimes_ptr;
    const uint32_t n_primes = (raw_np < prime_cap) ? raw_np : prime_cap;
    uint32_t num_ptiles, chunk, num_chunks, total_tasks;
    compute_2d_tasks(n_primes, BlockDim, count, terms, gridDim.x, num_ptiles, chunk, num_chunks, total_tasks);
    if (total_tasks == 0u) return;

    while (true) {
        if (threadIdx.x == 0u) sh_task = atomicAdd(d_task_cursor, 1u);
        __syncthreads();
        const uint32_t task = sh_task;
        if (task >= total_tasks) break;

        const uint32_t ch = task / num_ptiles;
        const uint32_t pt = task - ch * num_ptiles;
        const uint32_t p_idx = pt * BlockDim + threadIdx.x;
        const uint32_t idx_lo = ch * chunk;
        uint32_t idx_hi = idx_lo + chunk;
        if (idx_hi > count) idx_hi = count;

        if (p_idx < n_primes) {
            const u64 p = d_primes[p_idx];
            if (terms < p) {
                const auto ctx = GpuTierOps<Tier>::make(p);
                if constexpr (Mode == 0) {
                    d_scan_t1<Tier, AllGtMaxA>(start_x, d_alive, idx_lo, idx_hi, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                } else if constexpr (Mode == 1) {
                    d_scan_t2<Tier, Step, AllGtMaxA>(start_x, d_alive, idx_lo, idx_hi, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                } else if constexpr (Mode == 2) {
                    d_scan_t34<Tier, 3, Step, AllGtMaxA>(start_x, d_alive, idx_lo, idx_hi, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                } else if constexpr (Mode == 3) {
                    d_scan_t34<Tier, 4, Step, AllGtMaxA>(start_x, d_alive, idx_lo, idx_hi, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                } else if constexpr (Mode == 4) {
                    d_scan_monoid<Tier, Step, AllGtMaxA, false>(start_x, static_cast<uint32_t>(terms), d_alive, idx_lo, idx_hi,
                                                                ctx, d_hits, hit_cap, d_hit_count, d_hit_ov,
                                                                smem_dyn, BlockDim, threadIdx.x);
                } else if constexpr (Mode == 5) {
                    const uint32_t words_per_val = GpuTierOps<Tier>::kIs64 ? 2u : 1u;
                    uint32_t* cta_ring = d_ring_global + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(terms) * BlockDim * words_per_val;
                    d_scan_monoid<Tier, Step, AllGtMaxA, true>(start_x, static_cast<uint32_t>(terms), d_alive, idx_lo, idx_hi,
                                                               ctx, d_hits, hit_cap, d_hit_count, d_hit_ov,
                                                               cta_ring, BlockDim, threadIdx.x);
                } else {
                    d_scan_stein<Tier, Step, AllGtMaxA>(start_x, terms, d_alive, idx_lo, idx_hi, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                }
            }
        }
        __syncthreads();
    }
}

// Separate tiny cold kernel for --reference mode (keeps production kernels compact in L1 I-cache!)
template<int Tier, int Step>
__global__ __launch_bounds__(128, 4)
void cssv_reference_kernel(u64 start_x, uint32_t count, u64 terms,
                           const u64* __restrict__ d_primes, const uint32_t* __restrict__ d_nprimes_ptr,
                           uint32_t prime_cap, uint32_t* __restrict__ d_task_cursor,
                           const uint32_t* __restrict__ d_alive,
                           CssvGpuHit* __restrict__ d_hits, uint32_t hit_cap,
                           uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_ov) {
    __shared__ uint32_t sh_task;
    const uint32_t raw_np = *d_nprimes_ptr;
    const uint32_t n_primes = (raw_np < prime_cap) ? raw_np : prime_cap;
    uint32_t num_ptiles, chunk, num_chunks, total_tasks;
    compute_2d_tasks(n_primes, 128u, count, terms, gridDim.x, num_ptiles, chunk, num_chunks, total_tasks);
    if (total_tasks == 0u) return;

    while (true) {
        if (threadIdx.x == 0u) sh_task = atomicAdd(d_task_cursor, 1u);
        __syncthreads();
        const uint32_t task = sh_task;
        if (task >= total_tasks) break;
        const uint32_t ch = task / num_ptiles;
        const uint32_t pt = task - ch * num_ptiles;
        const uint32_t p_idx = pt * 128u + threadIdx.x;
        const uint32_t idx_lo = ch * chunk;
        uint32_t idx_hi = idx_lo + chunk;
        if (idx_hi > count) idx_hi = count;

        if (p_idx < n_primes) {
            const u64 p = d_primes[p_idx];
            if (terms < p) {
                using Ops = GpuTierOps<Tier>;
                using Val = typename Ops::Val;
                const auto ctx = Ops::make(p);
                const Val v_one = Ops::one(ctx);
                const uint32_t w_lo = idx_lo >> 4;
                const uint32_t w_hi = (idx_hi + 15u) >> 4;
                for (uint32_t w_idx = w_lo; w_idx < w_hi; ++w_idx) {
                    const uint32_t w = __ldg(&d_alive[w_idx]);
                    if (w == 0u) continue;
                    uint32_t pair_bits = (w | (w >> 1)) & 0x55555555u;
                    const uint32_t base_i = w_idx << 4;
                    if (w_idx == w_lo && (idx_lo & 15u) != 0u) pair_bits &= ~((1u << ((idx_lo & 15u) << 1)) - 1u);
                    while (pair_bits) {
                        const uint32_t bit2 = static_cast<uint32_t>(__ffs(static_cast<int>(pair_bits)) - 1);
                        pair_bits &= pair_bits - 1u;
                        const uint32_t idx = base_i + (bit2 >> 1);
                        if (idx >= idx_hi) break;
                        const uint32_t mask = (w >> bit2) & 3u;
                        const u64 x = start_x + static_cast<u64>(idx);
                        Val prod = v_one;
                        for (u64 j = 0; j < terms; ++j) {
                            const Val v = Ops::canon(Ops::template term<false>(x + j * static_cast<u64>(Step), ctx), ctx);
                            if (!v) { prod = 0; break; }
                            prod = Ops::mul(prod, v, ctx);
                        }
                        d_check_match<Tier>(idx, mask, prod, ctx, d_hits, hit_cap, d_hit_count, d_hit_ov);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Post-sieve 1-CTA alive-bit clearing kernel (<2 us, zero PCIe round-trip, preserves __ldg() legality & intra-batch min(p)!)
__global__ void cssv_apply_kills_kernel(uint32_t* __restrict__ d_alive,
                                        const CssvGpuHit* __restrict__ d_hits,
                                        const uint32_t* __restrict__ d_hit_count,
                                        const uint32_t* __restrict__ d_hit_ov,
                                        uint32_t hit_cap,
                                        u64 start_x, u64 min_full_x) {
    if (*d_hit_ov != 0u) return; // Overflowed segment will be rolled back & retried cleanly
    const uint32_t n_raw = *d_hit_count;
    const uint32_t n = (n_raw < hit_cap) ? n_raw : hit_cap;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const CssvGpuHit h = d_hits[i];
        if (start_x + static_cast<u64>(h.idx) >= min_full_x) {
            const uint32_t word = h.idx >> 4;
            const uint32_t bit = ((h.idx & 15u) << 1) + static_cast<uint32_t>(h.sign_bit);
            atomicAnd(&d_alive[word], ~(1u << bit));
        }
    }
}

// Device arithmetic unit-test kernel for --selftest (verifies m32, Barrett33, mont62_sqr_lazy, mont30_lazy, Stein XGCD!)
__global__ void cssv_arith_selftest_kernel(const u64* __restrict__ primes, const u64* __restrict__ vals_a,
                                           const u64* __restrict__ vals_b, uint32_t n,
                                           u64* __restrict__ out_m32, u64* __restrict__ out_barrett,
                                           u64* __restrict__ out_sqr, u64* __restrict__ out_mul,
                                           u64* __restrict__ out_inv) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 p = primes[i];
    const u64 a = vals_a[i];
    const u64 b = vals_b[i];
    if (p < (1ULL << 47)) {
        using Ops = GpuTierOps<2>;
        const auto ctx = Ops::make(p);
        out_m32[i] = ctx.m32;
        const u64 v_in = a + p; // deliberately lazy [p, 2p)!
        const uint32_t sm = static_cast<uint32_t>(b & ((1u << 29) - 1u));
        out_barrett[i] = Ops::canon(d_mul_small_u29_lazy(v_in, sm, ctx.n0, ctx.n1, ctx.k, ctx.m32), ctx);
        const u64 r2 = Ops::compute_r2(ctx);
        const u64 am = Ops::mul(a, r2, ctx);
        const u64 bm = Ops::mul(b, r2, ctx);
        out_sqr[i] = Ops::canon(Ops::mul(Ops::sqr(am, ctx), 1ULL, ctx), ctx);
        out_mul[i] = Ops::canon(Ops::mul(Ops::mul(am, bm, ctx), 1ULL, ctx), ctx);
        out_inv[i] = d_inv_mod62_ptx(a, p, ctx.ni32);
    } else {
        using Ops = GpuTierOps<3>;
        const auto ctx = Ops::make(p);
        out_m32[i] = ctx.m32;
        const u64 v_in = a + p; // deliberately lazy [p, 2p)!
        const uint32_t sm = static_cast<uint32_t>(b & ((1u << 29) - 1u));
        out_barrett[i] = Ops::canon(d_mul_small_u29_lazy(v_in, sm, ctx.n0, ctx.n1, ctx.k, ctx.m32), ctx);
        const u64 r2 = Ops::compute_r2(ctx);
        const u64 am = Ops::mul(a, r2, ctx);
        const u64 bm = Ops::mul(b, r2, ctx);
        out_sqr[i] = Ops::canon(Ops::mul(Ops::sqr(am, ctx), 1ULL, ctx), ctx);
        out_mul[i] = Ops::canon(Ops::mul(Ops::mul(am, bm, ctx), 1ULL, ctx), ctx);
        out_inv[i] = d_inv_mod62_ptx(a, p, ctx.ni32);
    }
}
#endif

} // namespace cssv
