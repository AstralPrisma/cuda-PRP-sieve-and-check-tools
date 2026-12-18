/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (C) 2026 AstralPrisma (A.P.)
 */
// Integer-only GPU interval sieve for N=b^(2^n)+1, version 1.5.
// SHA-256-protected single-file checkpoints support Ctrl+C and continued sieving.
// Linux build: nvcc -O3 -std=c++17 -arch=sm_89 --default-stream per-thread GFNSV.cu -o GFNSV
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "Shell32.lib")
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "gfnsv_state.hpp"
#include "gfnsv_output.hpp"
#include "gfnsv_efficiency.hpp"
#if defined(_MSC_VER)
#include <boost/multiprecision/cpp_int.hpp>
#endif

using u64 = unsigned long long;
#if defined(_MSC_VER)
using u128 = boost::multiprecision::uint128_t;
#else
using u128 = unsigned __int128;
#endif
static std::atomic<int> stopped{0};
static_assert(std::atomic<int>::is_always_lock_free,
              "interrupt flag must be signal-safe and lock-free");
static void stop_handler(int) { stopped = 1; }
#ifdef _WIN32
static BOOL WINAPI console_handler(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
        stopped = 1;
        return TRUE;
    }
    return FALSE;
}
#endif
static void install_stop_handlers() {
    std::signal(SIGINT, stop_handler);
#ifdef SIGBREAK
    std::signal(SIGBREAK, stop_handler);
#endif
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(console_handler, TRUE))
        throw std::runtime_error("cannot install Ctrl+C handler");
#endif
}
#ifdef _WIN32
static std::vector<std::string> utf8_command_line() {
    int count=0;
    wchar_t** args=CommandLineToArgvW(GetCommandLineW(),&count);
    if(!args)throw std::runtime_error("cannot read Unicode command line");
    std::vector<std::string> result;
    try {
        result.reserve(static_cast<std::size_t>(count));
        for(int i=0;i<count;++i) {
            const int length=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,nullptr,0,nullptr,nullptr);
            if(length<=0)throw std::runtime_error("invalid Unicode command line");
            std::string text(static_cast<std::size_t>(length),'\0');
            if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,text.data(),length,nullptr,nullptr))
                throw std::runtime_error("cannot convert command line to UTF-8");
            text.pop_back();
            result.push_back(std::move(text));
        }
    }catch(...) {LocalFree(args);throw;}
    LocalFree(args);
    return result;
}
#endif
static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
#define CUDA(x) ck((x), #x)
static constexpr u64 MAX_P = (1ULL << 62) - 1;
static constexpr unsigned ROOT_THREADS = 256;
static constexpr unsigned STAGE0_TILE_AP = 2048;
static constexpr unsigned WHEEL_PERIOD = 1155; // 3 * 5 * 7 * 11
static constexpr double PROGRESS_INTERVAL_SECONDS = 1.0;

// Round 2 micro-optimization feature toggles (for bundling + Leave-One-Out ablation)
#ifndef GFNSV_OPT_SH24
#define GFNSV_OPT_SH24 1
#endif
#ifndef GFNSV_OPT_SIEVE_BLKS_PER_SM
#define GFNSV_OPT_SIEVE_BLKS_PER_SM 5
#endif
#ifndef GFNSV_OPT_STAGE2_NOCALL
#define GFNSV_OPT_STAGE2_NOCALL 1
#endif
#ifndef GFNSV_OPT_OCC40
#define GFNSV_OPT_OCC40 1
#endif

// Constant memory tables (zero thread-local stack spills)
__device__ __constant__ uint32_t c_wheel1155[WHEEL_PERIOD];
__device__ __constant__ u64 c_mr3_witnesses[3] = {2ULL, 7ULL, 61ULL};
__device__ __constant__ unsigned c_qnr_fallback[13] = {
    67u, 71u, 73u, 79u, 83u, 89u, 97u, 101u, 103u, 107u, 109u, 113u, 127u
};

struct SievePrime {
    uint32_t q;
    uint32_t m32;     // floor(2^32 / q)
    uint32_t r2_32;   // 2^32 % q
    uint32_t neg_inv; // (-inv(2^(n+1), q)) % q
};

struct Mont {
    u64 p, ni, r2, one;
};

// Exact 64-byte AoS Prime record (2 x 32B sectors, 100% coalesced & CTA-uniform broadcast).
// For total >= 1024: s4_ord = (mult^1024) mod p (ordinary), s4_shoup = floor(s4_ord * 2^64 / p).
// For 256 <= total < 1024: s4_ord = (mult^256) in Mont domain, s4_shoup = 0.
struct alignas(16) Prime {
    u64 p, ni, one, h, mult, s4_ord, s4_shoup, start_mod;
};
static_assert(sizeof(Prime) == 64, "Prime must be exactly 64 bytes");

__device__ __forceinline__ u64 madd(u64 a, u64 b, u64 p) {
    const u64 s = a + b;
    return s >= p ? s - p : s;
}
__device__ __forceinline__ u64 msub(u64 a, u64 b, u64 p) {
    return a >= b ? (a - b) : (a + p - b);
}
__device__ __forceinline__ u64 mhalf(u64 a, u64 p) {
    return (a & 1ULL) ? ((a + p) >> 1) : (a >> 1);
}

__device__ __forceinline__ u64 mm64(u64 a, u64 b, u64 p, u64 ni) {
    const u64 lo = a * b, hi = __umul64hi(a, b), t = lo * ni;
    const u64 th = __umul64hi(t, p);
    const u64 v = hi + th + static_cast<u64>(lo != 0ULL);
    return v >= p ? v - p : v;
}
__device__ __forceinline__ u64 mm(u64 a, u64 b, const Mont& m) {
    return mm64(a, b, m.p, m.ni);
}

// Compute (2^64) mod p without 64-bit hardware/software division (0 CALL, 0 MUFU).
__device__ __forceinline__ u64 compute_mont_one(u64 p) {
    const int s = __clzll(p); // p < 2^62 => s >= 2
    u64 r = (1ULL << (64 - s)) - p; // exact 2^(64-s) mod p (< p)
    #pragma unroll 1
    for (int i = 0; i < s; ++i) {
        r = madd(r, r, p);
    }
    return r;
}

__device__ __forceinline__ Mont make_mont_no_r2(u64 p) {
    u64 x = 1;
    #pragma unroll
    for (int i = 0; i < 6; ++i) x *= 2ULL - p * x;
    return Mont{p, 0ULL - x, 0ULL, compute_mont_one(p)};
}

__device__ __forceinline__ Mont make_mont_full(u64 p) {
    Mont m = make_mont_no_r2(p);
    // 4 doublings (16*R) + 4 Montgomery squarings = 2^64*R = R^2 mod p.
    u64 x = m.one;
    x = madd(x, x, p);
    x = madd(x, x, p);
    x = madd(x, x, p);
    x = madd(x, x, p);
    x = mm(x, x, m);
    x = mm(x, x, m);
    x = mm(x, x, m);
    x = mm(x, x, m);
    m.r2 = x;
    return m;
}

__device__ __forceinline__ u64 mpow(u64 a, u64 e, const Mont& m) {
    u64 r = m.one;
    while (e) {
        if (e & 1ULL) r = mm(r, a, m);
        e >>= 1;
        if (e) a = mm(a, a, m);
    }
    return r;
}

// MSB-first base-2 strong probable prime test: every 1-bit is a free modular doubling (0 muls!),
// and requires NO m.r2!
__device__ __forceinline__ bool base2_sprp(u64 p, const Mont& m) {
    u64 d = p - 1ULL;
    const unsigned s = __ffsll(static_cast<long long>(d)) - 1u;
    d >>= s;
    const int top = 63 - __clzll(d);
    u64 x = madd(m.one, m.one, p); // 2 in Montgomery domain (top bit of d is 1)
    for (int bit = top - 1; bit >= 0; --bit) {
        x = mm(x, x, m);
        if ((d >> bit) & 1ULL) x = madd(x, x, p);
    }
    if (x == m.one || x == p - m.one) return true;
    for (unsigned j = 1u; j < s; ++j) {
        x = mm(x, x, m);
        if (x == p - m.one) return true;
    }
    return false;
}

// Exact integer perfect-square test for odd n < 2^62 (0 divisions, 0 CALL, 0 MUFU.RCP).
__device__ __forceinline__ bool is_square_u64(u64 n) {
    if ((n & 7ULL) != 1ULL) return false;
    const int shift = (63 - __clzll(n)) >> 1; // <= 30
    const u64 r_est = static_cast<u64>(sqrtf(static_cast<float>(n)));
    const int err_shift = (shift > 21) ? (shift - 20) : 2;
    const u64 rad = 1ULL << err_shift;
    u64 lo = (r_est > rad) ? (r_est - rad) : 0ULL;
    u64 hi = r_est + rad;
    while (lo < hi) {
        const u64 mid = (lo + hi) >> 1;
        if (mid * mid < n) lo = mid + 1ULL;
        else hi = mid;
    }
    return (lo * lo) == n;
}

// Fast 32-bit exact Jacobi symbol (a / b) for odd b >= 3, 0 <= a < b.
__device__ __forceinline__ int jacobi_u32(uint32_t a, uint32_t b) {
    int res = 1;
#if GFNSV_OPT_STAGE2_NOCALL
    // Division-free binary Jacobi (0 CALL, 0 MUFU)
    while (a != 0u) {
        const unsigned tz = __ffs(static_cast<int>(a)) - 1u;
        a >>= tz;
        if ((tz & 1u) && ((b & 7u) == 3u || (b & 7u) == 5u)) res = -res;
        if (a < b) {
            const uint32_t tmp = a; a = b; b = tmp;
            if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;
        }
        a -= b;
    }
#else
    while (a != 0u) {
        const unsigned tz = __ffs(static_cast<int>(a)) - 1u;
        if (tz) {
            a >>= tz;
            if ((tz & 1u) && ((b & 7u) == 3u || (b & 7u) == 5u)) res = -res;
        }
        const uint32_t tmp = a; a = b; b = tmp;
        if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;
        a %= b;
    }
#endif
    return (b == 1u) ? res : 0;
}

#if GFNSV_OPT_STAGE2_NOCALL
__device__ __noinline__ uint32_t mod_u64_u32_cold(u64 p, uint32_t d) {
    return static_cast<uint32_t>(p % static_cast<u64>(d));
}
#endif

// Exact signed Jacobi symbol (D / p) for odd D != 0, |D| < 2^31, odd p >= 3.
__device__ __forceinline__ int jacobi_signed_odd(int32_t D, u64 p) {
    int sign = 1;
    uint32_t absD;
    if (D < 0) {
        absD = static_cast<uint32_t>(-D);
        if ((p & 3ULL) == 3ULL) sign = -sign;
    } else {
        absD = static_cast<uint32_t>(D);
    }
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
#if GFNSV_OPT_STAGE2_NOCALL
        case 21u: r = static_cast<uint32_t>(p % 21ULL); break;
        case 23u: r = static_cast<uint32_t>(p % 23ULL); break;
        case 25u: r = static_cast<uint32_t>(p % 25ULL); break;
        case 27u: r = static_cast<uint32_t>(p % 27ULL); break;
        case 29u: r = static_cast<uint32_t>(p % 29ULL); break;
        default:  r = mod_u64_u32_cold(p, absD); break;
#else
        default:  r = static_cast<uint32_t>(p % static_cast<u64>(absD)); break;
#endif
    }
    if (r == 0u) return 0;
    return sign * jacobi_u32(r, absD);
}

// Deterministic 3-witness MR for small p < 4,759,123,141 (used for p < 2048 in BPSW).
#if GFNSV_OPT_STAGE2_NOCALL
__device__ __noinline__ bool mr_small_u64(u64 p, const Mont& m) {
#else
__device__ __forceinline__ bool mr_small_u64(u64 p, const Mont& m) {
#endif
    if (p < 2ULL) return false;
    if (p == 2ULL || p == 3ULL) return true;
    if ((p & 1ULL) == 0ULL) return false;
    u64 d = p - 1ULL;
    const unsigned s = __ffsll(static_cast<long long>(d)) - 1u;
    d >>= s;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        u64 a = c_mr3_witnesses[i];
        if (a >= p) a %= p;
        if (a == 0ULL) continue;
        u64 x = mpow(mm(a, m.r2, m), d, m);
        if (x == m.one || x == p - m.one) continue;
        bool pass = false;
        for (unsigned j = 1u; j < s; ++j) {
            x = mm(x, x, m);
            if (x == p - m.one) { pass = true; break; }
        }
        if (!pass) return false;
    }
    return true;
}

// Strong Lucas PRP test with Selfridge Method A parameters (P = 1, Q = (1 - D) / 4).
// Combined with Base-2 SPRP (Baillie-PSW), proven 100% deterministic for ALL p < 2^64 (Feitsma-Galway 2010).
__device__ __forceinline__ bool strong_lucas_selfridge(u64 p, const Mont& m) {
#if GFNSV_OPT_STAGE2_NOCALL
    if (p < 2048ULL) return mr_small_u64(p, m);
#else
    if (p < 1000ULL) return mr_small_u64(p, m);
#endif
    if (is_square_u64(p)) return false;

    int32_t D = 5;
    int32_t step_abs = 5;
    bool neg = false;
    for (int iter = 0; iter < 512; ++iter) {
        const int j = jacobi_signed_odd(D, p);
        if (j == -1) break;
        if (j == 0) {
            const u64 absD = static_cast<u64>(step_abs);
            if (absD < p) return false; // non-trivial factor found
        }
        step_abs += 2;
        neg = !neg;
        D = neg ? -step_abs : step_abs;
        if (iter == 511) return false;
    }

    const int64_t Q = (1LL - static_cast<int64_t>(D)) / 4LL;
#if GFNSV_OPT_STAGE2_NOCALL
    // p >= 2048 > 1027 >= |D| > |Q| => ZERO 64-bit modulo needed!
    const u64 D_mod = (D >= 0) ? static_cast<u64>(D) : (p - static_cast<u64>(-D));
    const u64 Q_abs = (Q >= 0) ? static_cast<u64>(Q) : static_cast<u64>(-Q);
    if (Q_abs == 0ULL) return false;
    const u64 Q_mod = (Q >= 0) ? Q_abs : (p - Q_abs);
#else
    const u64 D_mod = (D >= 0) ? (static_cast<u64>(D) % p) : (p - (static_cast<u64>(-D) % p));
    const u64 Q_abs = (Q >= 0) ? static_cast<u64>(Q) : static_cast<u64>(-Q);
    const u64 Q_rem = (Q_abs < p) ? Q_abs : (Q_abs % p);
    if (Q_rem == 0ULL) return false;
    const u64 Q_mod = (Q >= 0) ? Q_rem : (p - Q_rem);
#endif

    const u64 D_mont = mm(D_mod, m.r2, m);
    const u64 Q_mont = mm(Q_mod, m.r2, m);

    u64 d = p + 1ULL;
    const unsigned s = __ffsll(static_cast<long long>(d)) - 1u;
    d >>= s;

    const int top = 63 - __clzll(d);
    u64 U = m.one;
    u64 V = m.one; // P = 1
    u64 Qk = Q_mont;
    for (int bit = top - 1; bit >= 0; --bit) {
        // Double: k -> 2k
        U = mm(U, V, m);
        const u64 two_Qk = madd(Qk, Qk, p);
        V = msub(mm(V, V, m), two_Qk, p);
        Qk = mm(Qk, Qk, m);
        if ((d >> bit) & 1ULL) {
            // Add 1: 2k -> 2k + 1 (P = 1)
            const u64 U_new = mhalf(madd(U, V, p), p);
            const u64 V_new = mhalf(madd(mm(D_mont, U, m), V, p), p);
            U = U_new;
            V = V_new;
            Qk = mm(Qk, Q_mont, m);
        }
    }
    if (U == 0ULL || V == 0ULL) return true;
    for (unsigned r = 1u; r < s; ++r) {
        const u64 two_Qk = madd(Qk, Qk, p);
        V = msub(mm(V, V, m), two_Qk, p);
        if (V == 0ULL) return true;
        if (r + 1u < s) Qk = mm(Qk, Qk, m);
    }
    return false;
}

// Standalone full Baillie-PSW (used in selftest & arbitrary odd numbers).
__device__ bool is_prime_bpsw_dev(u64 p) {
    if (p < 2ULL) return false;
    if (p == 2ULL || p == 3ULL || p == 5ULL || p == 7ULL) return true;
    if ((p & 1ULL) == 0ULL) return false;
    const Mont m = make_mont_full(p);
    if (p < 2048ULL) return mr_small_u64(p, m);
    if (!base2_sprp(p, m)) return false;
    return strong_lucas_selfridge(p, m);
}

// Compile-time exact quadratic residue bitmask for odd prime c <= 61 (bit r == 1 iff r is QR or 0 mod c)
__host__ __device__ static constexpr u64 qr_mask_ct(unsigned c) {
    u64 mask = 1ULL;
    for (unsigned x = 1u; x < c; ++x) mask |= (1ULL << ((x * x) % c));
    return mask;
}

#if GFNSV_OPT_STAGE2_NOCALL
__device__ __noinline__ u64 find_qnr_fallback_cold(u64 p) {
    for (int i = 0; i < 13; ++i) {
        const uint32_t c = c_qnr_fallback[i];
        if (static_cast<u64>(c) < p) {
            const uint32_t r = static_cast<uint32_t>(p % static_cast<u64>(c));
            if (r != 0u && jacobi_u32(r, c) == -1) return static_cast<u64>(c);
        }
    }
    return 0ULL;
}
#endif

// Quadratic Reciprocity O(1) QNR search for p = k * 2^(n+1) + 1 (p == 1 mod 4 always).
// Fixes P0 n=1 bug: only uses qnr=2 when p == 5 (mod 8); for p == 1 (mod 8) searches odd primes!
__device__ __forceinline__ u64 find_qnr_mod4_1(u64 p, unsigned n) {
    if (n == 1u && (p & 7ULL) == 5ULL) return 2ULL;

    // For p == 1 (mod 4) and odd prime c: (c / p) == (p % c / c).
    #define TRY_QNR_C(C) do { \
        constexpr u64 _qr_m = qr_mask_ct(C); \
        if (static_cast<u64>(C) < p) { \
            const uint32_t r = static_cast<uint32_t>(p % static_cast<u64>(C)); \
            if (r != 0u && ((_qr_m >> r) & 1ULL) == 0ULL) return static_cast<u64>(C); \
        } \
    } while (0)
    TRY_QNR_C(3u);  TRY_QNR_C(5u);  TRY_QNR_C(7u);  TRY_QNR_C(11u);
    TRY_QNR_C(13u); TRY_QNR_C(17u); TRY_QNR_C(19u); TRY_QNR_C(23u);
    TRY_QNR_C(29u); TRY_QNR_C(31u); TRY_QNR_C(37u); TRY_QNR_C(41u);
    TRY_QNR_C(43u); TRY_QNR_C(47u); TRY_QNR_C(53u); TRY_QNR_C(59u);
    TRY_QNR_C(61u);
    #undef TRY_QNR_C

#if GFNSV_OPT_STAGE2_NOCALL
    return find_qnr_fallback_cold(p);
#else
    for (int i = 0; i < 13; ++i) {
        const uint32_t c = c_qnr_fallback[i];
        if (static_cast<u64>(c) < p) {
            const uint32_t r = static_cast<uint32_t>(p % static_cast<u64>(c));
            if (r != 0u && jacobi_u32(r, c) == -1) return static_cast<u64>(c);
        }
    }
    return 0ULL;
#endif
}

// O(1) float-seeded 2-step Newton-Raphson exact floor(s4_ord * 2^64 / p) for 1 <= s4_ord < p < 2^62.
// Strictly guarantees output == floor(s4_ord * 2^64 / p) (NEVER overestimates!).
__device__ __forceinline__ u64 compute_shoup64_newton(u64 s4_ord, u64 p) {
    const int s = __clzll(p); // p < 2^62 => s >= 2
    const u64 dn = p << s;    // dn in [2^63, 2^64)
    const uint32_t d_hi = static_cast<uint32_t>(dn >> 32);
    const uint32_t d_lo = static_cast<uint32_t>(dn);
    // x0 approx 2^62 / d_hi in [2^30, 2^31], represents 2^94 / dn (~22-23 bits)
    const uint32_t x0 = static_cast<uint32_t>(__frcp_rn(static_cast<float>(d_hi)) * 4611686018427387904.0f);
    const u64 p1 = static_cast<u64>(d_hi) * x0 + ((static_cast<u64>(d_lo) * x0) >> 32);
    const int64_t e1 = static_cast<int64_t>((1ULL << 62) - p1); // |e1| < 2^41
    const int64_t corr1 = (static_cast<int64_t>(x0) * (e1 >> 10)) >> 19;
    const u64 x1 = (static_cast<u64>(x0) << 33) + static_cast<u64>(corr1); // approx 2^127 / dn (~42+ bits)
    const u64 p2 = __umul64hi(dn, x1);
    const int64_t e2 = static_cast<int64_t>((1ULL << 63) - p2); // |e2| < 2^23
    const bool neg2 = (e2 < 0);
    const u64 ae2 = neg2 ? static_cast<u64>(-e2) : static_cast<u64>(e2);
    const u64 delta2 = __umul64hi(x1, ae2 << 1);
    const u64 x2 = neg2 ? (x1 - delta2) : (x1 + delta2); // approx 2^127 / dn (~63 bits)
    const u64 u = s4_ord << s;
    const u64 u_lo = u * x2;
    u64 q = (__umul64hi(u, x2) << 1) | (u_lo >> 63);
    // Exact signed 64-bit remainder: (s4_ord * 2^64 - q * p) == (-q * p) mod 2^64,
    // and |q - q_true| <= 1 => remainder in (-p, 2p) subset of int64_t since p < 2^62!
    int64_t rem_s = static_cast<int64_t>(0ULL - q * p);
    if (rem_s < 0) {
        do { --q; rem_s += static_cast<int64_t>(p); } while (rem_s < 0);
    } else if (rem_s >= static_cast<int64_t>(p)) {
        do { ++q; rem_s -= static_cast<int64_t>(p); } while (rem_s >= static_cast<int64_t>(p));
    }
    return q;
}

__device__ __forceinline__ uint32_t mod32_fast(uint32_t x, uint32_t q, uint32_t m32) {
    uint32_t r = x - __umulhi(x, m32) * q;
    return r >= q ? r - q : r;
}

__device__ __forceinline__ uint32_t mod64_u32_fast(u64 x, uint32_t q, uint32_t m32, uint32_t r2_32) {
    const uint32_t r_hi = mod32_fast(static_cast<uint32_t>(x >> 32), q, m32);
    const uint32_t r_lo = mod32_fast(static_cast<uint32_t>(x), q, m32);
    return mod32_fast(r_lo + r_hi * r2_32, q, m32);
}

// ==================== STAGE 0: 1D STRIDE-q WHEEL + SMEM BITMAP PRESIEVE ====================
// Each block of 256 threads sieves STAGE0_TILE_AP (2048) contiguous AP candidates into a 256B SMEM bitmap,
// then compacts surviving indices into d_s1_idx via warp prefix sum (1 atomicAdd / 256 APs).
__global__ __launch_bounds__(256, 6) void presieve_stage0(
    u64 kfirst, unsigned count, unsigned n,
    const SievePrime* __restrict__ primes_small, unsigned num_primes, unsigned max_small_q,
    uint32_t* __restrict__ s1_idx, unsigned* __restrict__ s1_count) {
    __shared__ uint32_t smem[STAGE0_TILE_AP / 32]; // 64 words = 256 B
    const unsigned tile_base = blockIdx.x * STAGE0_TILE_AP;
    if (tile_base >= count) return;
    const unsigned tile_len = min(STAGE0_TILE_AP, count - tile_base);
    const u64 k_tile = kfirst + tile_base;
    const u64 min_tile_p = (k_tile << (n + 1u)) + 1ULL;
    const bool use_wheel = (min_tile_p > 11ULL);
    const bool small_p_guard = (min_tile_p <= static_cast<u64>(max_small_q));
    const unsigned tid = threadIdx.x;

    // 1. Initialize 64-word bitmap via pre-baked {3,5,7,11} wheel (zero atomics for 3..11!)
    if (tid < (STAGE0_TILE_AP / 32)) {
        if (use_wheel) {
            constexpr uint32_t kWheelM32 = static_cast<uint32_t>((1ULL << 32) / WHEEL_PERIOD);
            constexpr uint32_t kWheelR2_32 = static_cast<uint32_t>((1ULL << 32) % WHEEL_PERIOD);
            const uint32_t rem0 = mod64_u32_fast(k_tile, WHEEL_PERIOD, kWheelM32, kWheelR2_32);
            uint32_t widx = rem0 + (tid << 5);
            if (widx >= WHEEL_PERIOD) widx -= WHEEL_PERIOD;
            if (widx >= WHEEL_PERIOD) widx -= WHEEL_PERIOD;
            smem[tid] = c_wheel1155[widx];
        } else {
            smem[tid] = 0u;
        }
    }
    __syncthreads();

    // 2. Sieve remaining small odd primes q <= max_small_q into SMEM bitmap
    // primes_small[0..3] are {3,5,7,11}; skip them when wheel was applied!
    const unsigned start_pi = use_wheel ? 4u : 0u;
    if (!small_p_guard) {
        for (unsigned pi = start_pi + tid; pi < num_primes; pi += 256u) {
            const SievePrime sp = primes_small[pi];
            const uint32_t rem = mod64_u32_fast(k_tile, sp.q, sp.m32, sp.r2_32);
            uint32_t pos = (sp.neg_inv >= rem) ? (sp.neg_inv - rem) : (sp.neg_inv + sp.q - rem);
            for (; pos < tile_len; pos += sp.q) {
                atomicOr(&smem[pos >> 5], 1u << (pos & 31u));
            }
        }
    } else {
        for (unsigned pi = start_pi + tid; pi < num_primes; pi += 256u) {
            const SievePrime sp = primes_small[pi];
            const uint32_t rem = mod64_u32_fast(k_tile, sp.q, sp.m32, sp.r2_32);
            uint32_t pos = (sp.neg_inv >= rem) ? (sp.neg_inv - rem) : (sp.neg_inv + sp.q - rem);
            for (; pos < tile_len; pos += sp.q) {
                const u64 p = ((k_tile + pos) << (n + 1u)) + 1ULL;
                if (p != static_cast<u64>(sp.q)) {
                    atomicOr(&smem[pos >> 5], 1u << (pos & 31u));
                }
            }
        }
    }
    __syncthreads();

    // 3. Compact surviving 0-bits (8 bits/thread) via warp-level prefix sum (1 atomic/warp)
    const unsigned bit_base = tid << 3;
    uint32_t surv8 = 0u;
    if (bit_base < tile_len) {
        const uint32_t inv_word = ~smem[tid >> 2];
        surv8 = (inv_word >> ((tid & 3u) << 3)) & 0xFFu;
        if (bit_base + 8u > tile_len) {
            surv8 &= (1u << (tile_len - bit_base)) - 1u;
        }
    }
    const unsigned lane = tid & 31u;
    const unsigned cnt = static_cast<unsigned>(__popc(surv8));
    unsigned pref = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned up = __shfl_up_sync(0xFFFFFFFFu, pref, off);
        if (lane >= static_cast<unsigned>(off)) pref += up;
    }
    unsigned warp_base = 0u;
    if (lane == 31u && pref > 0u) {
        warp_base = atomicAdd(s1_count, pref);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 31);
    unsigned out_pos = warp_base + pref - cnt;
    while (surv8) {
        const unsigned b = static_cast<unsigned>(__ffs(static_cast<int>(surv8)) - 1);
        surv8 &= surv8 - 1u;
        s1_idx[out_pos++] = tile_base + bit_base + b;
    }
}

// ==================== STAGE 1: DENSE BASE-2 SPRP + COMPACTION ====================
__global__ __launch_bounds__(64, 10) void prepare_stage1(
    u64 kfirst, unsigned n,
    const uint32_t* __restrict__ s1_idx, const unsigned* __restrict__ s1_count,
    uint32_t* __restrict__ s2_idx, unsigned* __restrict__ s2_count) {
    const unsigned total = *s1_count;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    const unsigned lane = threadIdx.x & 31u;
    // Grid-stride in whole warps so __ballot_sync is always full-warp aligned
    const unsigned rounded = (total + 31u) & ~31u;
    for (unsigned i = tid; i < rounded; i += stride) {
        bool pass = false;
        uint32_t idx = 0u;
        if (i < total) {
            idx = s1_idx[i];
            const u64 p = ((kfirst + idx) << (n + 1u)) + 1ULL;
            if (p < 2048ULL) {
                pass = true; // verified by exact small-prime test in Stage 2
            } else {
                const Mont m = make_mont_no_r2(p);
                pass = base2_sprp(p, m);
            }
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (mask) {
            unsigned base = 0u;
            if (lane == 0u) base = atomicAdd(s2_count, static_cast<unsigned>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass) {
                const unsigned rank = static_cast<unsigned>(__popc(mask & ((1u << lane) - 1u)));
                s2_idx[base + rank] = idx;
            }
        }
    }
}

// ==================== STAGE 2: DENSE BPSW/PROTH + O(1) QNR + s4_shoup ====================
template<bool FastRange>
__global__ __launch_bounds__(32, 16) void prepare_stage2(
    u64 kfirst, unsigned n, unsigned total_roots, u64 bstart,
    const uint32_t* __restrict__ s2_idx, const unsigned* __restrict__ s2_count,
    Prime* __restrict__ found, unsigned* __restrict__ found_count) {
    const unsigned total = *s2_count;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    const unsigned lane = threadIdx.x & 31u;
    const u64 proth_k_limit = 1ULL << (n + 1u);
    const unsigned rounded = (total + 31u) & ~31u;

    for (unsigned i = tid; i < rounded; i += stride) {
        bool is_prime = false;
        Prime rec{};
        if (i < total) {
            const uint32_t idx = s2_idx[i];
            const u64 k = kfirst + idx;
            const u64 p = (k << (n + 1u)) + 1ULL;
            const Mont m = make_mont_full(p);
            const u64 qnr = find_qnr_mod4_1(p, n);
            u64 h = 0ULL;

            if (qnr != 0ULL && k < proth_k_limit && p >= 5ULL) {
                // Proth's theorem: k < 2^(n+1) and qnr^((p-1)/2) == -1 (mod p) => 100% deterministic prime!
                h = mpow(mm(qnr, m.r2, m), k, m);
                u64 x = h;
                for (unsigned j = 0u; j < n; ++j) x = mm(x, x, m);
                is_prime = (x == p - m.one);
            } else {
                is_prime = strong_lucas_selfridge(p, m);
                if (is_prime) {
                    if (qnr != 0ULL) {
                        h = mpow(mm(qnr, m.r2, m), k, m);
                    } else {
                        for (u64 a = 2ULL;; ++a) {
                            h = mpow(mm(a, m.r2, m), k, m);
                            u64 x = h;
                            for (unsigned j = 0u; j < n; ++j) x = mm(x, x, m);
                            if (x == p - m.one) break;
                        }
                    }
                }
            }

            if (is_prime) {
                const u64 mult = mm(h, h, m);
                u64 s4_ord = 0ULL, s4_shoup = 0ULL;
                if (total_roots >= 4u * ROOT_THREADS) {
                    // mult^1024 via 10 squarings -> ordinary domain + O(1) Newton Shoup reciprocal
                    u64 st = mult;
                    #pragma unroll
                    for (int sq = 0; sq < 10; ++sq) st = mm(st, st, m);
                    s4_ord = mm(st, 1ULL, m);
                    s4_shoup = compute_shoup64_newton(s4_ord, p);
                } else if (total_roots >= ROOT_THREADS) {
                    // mult^256 in Montgomery domain
                    u64 st = mult;
                    #pragma unroll
                    for (int sq = 0; sq < 8; ++sq) st = mm(st, st, m);
                    s4_ord = st;
                }
                const u64 sm = FastRange ? 0ULL : ((bstart < p) ? bstart : (bstart % p));
                rec = Prime{p, m.ni, m.one, h, mult, s4_ord, s4_shoup, sm};
            }
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_prime);
        if (mask) {
            unsigned base = 0u;
            if (lane == 0u) base = atomicAdd(found_count, static_cast<unsigned>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (is_prime) {
                const unsigned rank = static_cast<unsigned>(__popc(mask & ((1u << lane) - 1u)));
                found[base + rank] = rec;
            }
        }
    }
}

// ==================== HIT RECORDING & EXACT CHECKS ====================
__device__ __forceinline__ bool same_as_factor(u64 b, unsigned n, u64 p) {
    // For n >= 6 and b >= 2: b^(2^n) >= 2^64 > MAX_P >= p-1, so p == N is impossible!
    if (n >= 6u || b >= p) return false;
    u64 v = b;
    const u64 target = p - 1ULL;
    for (unsigned j = 0u; j < n; ++j) {
        if (__umul64hi(v, v) != 0ULL) return false;
        v *= v;
        if (v > target) return false;
    }
    return v == target;
}

__device__ __noinline__ void record_root_hit(u64 idx, u64 p, unsigned n, u64 bstart, u64 slots,
                                             u64* first_factor, u64* removed_total) {
    do {
        if (__ldg(first_factor + idx) == 0ULL) {
            const u64 b = bstart + (idx << 1);
            if (!same_as_factor(b, n, p) && atomicCAS(first_factor + idx, 0ULL, p) == 0ULL)
                atomicAdd(removed_total, 1ULL);
        }
        idx += p;
    } while (idx < slots);
}

__device__ __forceinline__ void check_root_general(u64 r, u64 p, u64 sm, unsigned n, u64 bstart, u64 slots,
                                                   u64* first_factor, u64* removed_total) {
    u64 delta = (r >= sm) ? (r - sm) : (r + (p - sm));
    if (delta & 1ULL) delta += p;
    const u64 idx = delta >> 1;
    if (idx < slots) record_root_hit(idx, p, n, bstart, slots, first_factor, removed_total);
}

template<bool PairRoots, bool FastRange>
__device__ __forceinline__ void check_root_exact(u64 r, u64 p, u64 sm, u64 span2, unsigned n, u64 bstart, u64 slots,
                                                 u64* first_factor, u64* removed_total) {
    if constexpr (FastRange && PairRoots) {
        const u64 cand = (static_cast<uint32_t>(r) & 1u) ? (p - r) : r;
        const u64 d = cand - bstart;
        if (d < span2) record_root_hit(d >> 1, p, n, bstart, slots, first_factor, removed_total);
    } else if constexpr (FastRange && !PairRoots) {
        const u64 d = r - bstart;
        if (d < span2 && !(static_cast<uint32_t>(d) & 1u))
            record_root_hit(d >> 1, p, n, bstart, slots, first_factor, removed_total);
    } else {
        check_root_general(r, p, sm, n, bstart, slots, first_factor, removed_total);
        if constexpr (PairRoots) check_root_general(p - r, p, sm, n, bstart, slots, first_factor, removed_total);
    }
}

// Cold-path exact verification when coarse filter triggers on lazy R = 2*r in [0, 4*p)
template<bool PairRoots, int RangeMode>
__device__ __noinline__ void verify_lazy2_hit_cold(
    u64 R, const Prime* primes, unsigned pidx, unsigned n, u64 bstart, u64 slots,
    u64* first_factor, u64* removed_total) {
    const u64 p = primes[pidx].p;
    const u64 p2 = p << 1;
    if (R >= p2) R -= p2;
    const u64 r = R >> 1;
    const u64 sm = (RangeMode == 0) ? 0ULL : primes[pidx].start_mod;
    check_root_exact<PairRoots, (RangeMode == 0)>(r, p, sm, slots << 1, n, bstart, slots, first_factor, removed_total);
}

// Cold-path exact verification for lazy r in [0, 1.5*p) (p in [2^61, 2^62))
template<bool PairRoots, int RangeMode>
__device__ __noinline__ void verify_lazy1_hit_cold(
    u64 r, const Prime* primes, unsigned pidx, unsigned n, u64 bstart, u64 slots,
    u64* first_factor, u64* removed_total) {
    const u64 p = primes[pidx].p;
    if (r >= p) r -= p;
    const u64 sm = (RangeMode == 0) ? 0ULL : primes[pidx].start_mod;
    check_root_exact<PairRoots, (RangeMode == 0)>(r, p, sm, slots << 1, n, bstart, slots, first_factor, removed_total);
}

// 9-IMAD lazy R = 2*r Shoup step for p < 2^61: drops a0*s0 completely, ZERO loop-carried reduction!
// Uses neg_p = 0ULL - p so (R * s4_ord + q2 * neg_p) has ZERO 64-bit negation.
__device__ __forceinline__ u64 shoup_lazy2_9imad(u64 R, u64 s4_ord, u64 s4_shoup, u64 neg_p) {
    const uint32_t a0 = static_cast<uint32_t>(R);
    const uint32_t a1 = static_cast<uint32_t>(R >> 32);
    const uint32_t s0 = static_cast<uint32_t>(s4_shoup);
    const uint32_t s1 = static_cast<uint32_t>(s4_shoup >> 32);
    const u64 mid = static_cast<u64>(a1) * s0 + static_cast<u64>(a0) * s1;
    const u64 hi = static_cast<u64>(a1) * s1 + (mid >> 32);
    const u64 q2 = hi & ~1ULL;
    return R * s4_ord + q2 * neg_p;
}

// 10-IMAD lazy r in [0, 1.5*p) Shoup step for p in [2^61, 2^62): ZERO loop-carried reduction!
__device__ __forceinline__ u64 shoup_lazy1_10imad(u64 r, u64 s4_ord, u64 s4_shoup, u64 neg_p) {
    const u64 q = __umul64hi(r, s4_shoup);
    return r * s4_ord + q * neg_p;
}

template<int CoarseShift>
__device__ __forceinline__ uint32_t extract_coarse_hi(u64 R) {
    if constexpr (CoarseShift == 32) {
        return static_cast<uint32_t>(R >> 32);
    } else {
        // Single-instruction SHF.R.U32.HI for p < 2^44 (256x finer filter bins at P=1e12..1e13!)
        return __funnelshift_r(static_cast<uint32_t>(R), static_cast<uint32_t>(R >> 32), CoarseShift);
    }
}

// Folded coarse distance metric for lazy R = 2*r in [0, 4*p):
//   RangeMode == 0 (FastRange, b_end < 2^(CoarseShift-1)): min(d, p2h + 1 - d) <= 2   (4 insns)
//   RangeMode == 1 (MidRange / FastRange=false, p >= max(2*slots, 2^32..38), arbitrary 64-bit bstart!):
//                  |min(d, p2h + 1 - d) - s_fold| <= 3                                (6 insns)
template<int CoarseShift>
__device__ __forceinline__ uint32_t hi_dist_fast0(u64 R, uint32_t p2h, uint32_t p2h_p1) {
    const uint32_t h = extract_coarse_hi<CoarseShift>(R);
    const uint32_t d = static_cast<uint32_t>(abs(static_cast<int32_t>(h - p2h)));
    return min(d, p2h_p1 - d);
}

template<int CoarseShift>
__device__ __forceinline__ uint32_t hi_dist_general(u64 R, uint32_t p2h, uint32_t p2h_p1, uint32_t s_fold) {
    const uint32_t h = extract_coarse_hi<CoarseShift>(R);
    const uint32_t d = static_cast<uint32_t>(abs(static_cast<int32_t>(h - p2h)));
    const uint32_t f = min(d, p2h_p1 - d);
    return static_cast<uint32_t>(abs(static_cast<int32_t>(f - s_fold)));
}

// ==================== LARGE-n SIEVE KERNEL (total >= 1024, persistent grid-stride) ====================
// RangeMode:
//   0 = FastRange && b_end < 2^(CoarseShift-1) (4-insn coarse filter -> 40 regs, 0 spills, 6 blks/SM!)
//   1 = (FastRange || p >= 2*slots) && span2 < 2^(CoarseShift-1) (6-insn folded filter -> 48 regs, 0 spills, 5 blks/SM -> MAIN b=1.81e15 PATH!)
//   2 = Small p or huge span -> direct exact check (48 regs, 0 spills)
template<bool PairRoots, int RangeMode, bool Under61, int CoarseShift = 32>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define GFNSV_LARGE_MIN_BLOCKS(rm) 3
#else
#define GFNSV_LARGE_MIN_BLOCKS(rm) ((GFNSV_OPT_OCC40 && (rm) == 0) ? 6 : 5)
#endif
__global__ __launch_bounds__(256, GFNSV_LARGE_MIN_BLOCKS(RangeMode)) void sieve_roots_large(
    const Prime* __restrict__ primes, const unsigned* __restrict__ d_found,
    unsigned n, u64 bstart, u64 slots,
    u64* __restrict__ first_factor, u64* __restrict__ removed_total) {
    __shared__ u64 sh_lo[32];
    __shared__ u64 sh_hi[32];

    const unsigned found = *d_found;
    const unsigned total = 1u << (n - (PairRoots ? 1u : 0u));
    const unsigned iters = total >> 10; // total / (4 * 256) >= 1
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    for (unsigned pidx = blockIdx.x; pidx < found; pidx += gridDim.x) {
        const Prime rec = primes[pidx];
        const u64 p = rec.p;
        const u64 ni = rec.ni;
        const u64 one = rec.one;
        const u64 s4_ord = rec.s4_ord;
        const u64 s4_shoup = rec.s4_shoup;
        const u64 sm = (RangeMode == 0) ? 0ULL : rec.start_mod;

        // Cooperative 2-warp prefix product prologue (0 divergence, 0 divisions, 1 barrier):
        // Warp 0: sh_lo[l] = mult^l (Mont domain) in 5 __shfl_up_sync steps.
        // Warp 1: sh_hi[w] = h * mult^(32*w) (ordinary domain) in 5 squarings + 5 __shfl_up_sync steps!
        if (warp == 0u) {
            u64 val = (lane == 0u) ? one : rec.mult;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const u64 up = __shfl_up_sync(0xFFFFFFFFu, val, off);
                if (lane >= static_cast<unsigned>(off)) val = mm64(val, up, p, ni);
            }
            sh_lo[lane] = val;
        } else if (warp == 1u) {
            u64 val;
            if (lane == 0u) {
                val = mm64(rec.h, 1ULL, p, ni); // h in ordinary domain
            } else {
                u64 w32 = rec.mult;
                #pragma unroll
                for (int sq = 0; sq < 5; ++sq) w32 = mm64(w32, w32, p, ni);
                val = w32;
            }
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const u64 up = __shfl_up_sync(0xFFFFFFFFu, val, off);
                if (lane >= static_cast<unsigned>(off)) val = mm64(val, up, p, ni);
            }
            sh_hi[lane] = val;
        }
        __syncthreads();

        // 4 parallel independent Montgomery muls -> ordinary-domain starting roots r0..r3
        const u64 lo = sh_lo[lane];
        u64 r0 = mm64(sh_hi[warp],        lo, p, ni);
        u64 r1 = mm64(sh_hi[warp + 8u],   lo, p, ni);
        u64 r2 = mm64(sh_hi[warp + 16u],  lo, p, ni);
        u64 r3 = mm64(sh_hi[warp + 24u],  lo, p, ni);

        const u64 neg_p = 0ULL - p;

        if constexpr (Under61 && (RangeMode == 0 || RangeMode == 1)) {
            const uint32_t p2h = static_cast<uint32_t>((p << 1) >> CoarseShift);
            const uint32_t p2h_p1 = p2h + 1u;
            const uint32_t s_fold = [&]() -> uint32_t {
                if constexpr (RangeMode == 1) {
                    const uint32_t sh = static_cast<uint32_t>((sm << 1) >> CoarseShift);
                    return min(sh, p2h - sh);
                } else {
                    return 0u;
                }
            }();
            const uint32_t thresh = (RangeMode == 0) ? 2u : 3u;

            u64 R0 = r0 << 1;
            u64 R1 = r1 << 1;
            u64 R2 = r2 << 1;
            u64 R3 = r3 << 1;

            auto check4_lazy2 = [&]() {
                uint32_t m0, m1, m2, m3;
                if constexpr (RangeMode == 0) {
                    m0 = hi_dist_fast0<CoarseShift>(R0, p2h, p2h_p1);
                    m1 = hi_dist_fast0<CoarseShift>(R1, p2h, p2h_p1);
                    m2 = hi_dist_fast0<CoarseShift>(R2, p2h, p2h_p1);
                    m3 = hi_dist_fast0<CoarseShift>(R3, p2h, p2h_p1);
                } else {
                    m0 = hi_dist_general<CoarseShift>(R0, p2h, p2h_p1, s_fold);
                    m1 = hi_dist_general<CoarseShift>(R1, p2h, p2h_p1, s_fold);
                    m2 = hi_dist_general<CoarseShift>(R2, p2h, p2h_p1, s_fold);
                    m3 = hi_dist_general<CoarseShift>(R3, p2h, p2h_p1, s_fold);
                }
                const uint32_t mall = min(min(m0, m1), min(m2, m3));
                if (mall <= thresh) {
                    if (m0 <= thresh) verify_lazy2_hit_cold<PairRoots, RangeMode>(R0, primes, pidx, n, bstart, slots, first_factor, removed_total);
                    if (m1 <= thresh) verify_lazy2_hit_cold<PairRoots, RangeMode>(R1, primes, pidx, n, bstart, slots, first_factor, removed_total);
                    if (m2 <= thresh) verify_lazy2_hit_cold<PairRoots, RangeMode>(R2, primes, pidx, n, bstart, slots, first_factor, removed_total);
                    if (m3 <= thresh) verify_lazy2_hit_cold<PairRoots, RangeMode>(R3, primes, pidx, n, bstart, slots, first_factor, removed_total);
                }
            };

            // Peeled loop: iters - 1 full step iterations + 1 final check (eliminates branch inside loop!)
            for (unsigned it = 1u; it < iters; ++it) {
                check4_lazy2();
                R0 = shoup_lazy2_9imad(R0, s4_ord, s4_shoup, neg_p);
                R1 = shoup_lazy2_9imad(R1, s4_ord, s4_shoup, neg_p);
                R2 = shoup_lazy2_9imad(R2, s4_ord, s4_shoup, neg_p);
                R3 = shoup_lazy2_9imad(R3, s4_ord, s4_shoup, neg_p);
            }
            check4_lazy2();
        } else if constexpr (Under61 && RangeMode == 2) {
            // Small p (< max(2*slots, 2^32..38)) with 9-IMAD lazy R=2r stepping and exact check
            const u64 p2 = p << 1;
            const u64 span2 = slots << 1;
            u64 R0 = r0 << 1, R1 = r1 << 1, R2 = r2 << 1, R3 = r3 << 1;
            auto check4_small = [&]() {
                check_root_exact<PairRoots, false>((R0 >= p2 ? R0 - p2 : R0) >> 1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                check_root_exact<PairRoots, false>((R1 >= p2 ? R1 - p2 : R1) >> 1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                check_root_exact<PairRoots, false>((R2 >= p2 ? R2 - p2 : R2) >> 1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                check_root_exact<PairRoots, false>((R3 >= p2 ? R3 - p2 : R3) >> 1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            };
            for (unsigned it = 1u; it < iters; ++it) {
                check4_small();
                R0 = shoup_lazy2_9imad(R0, s4_ord, s4_shoup, neg_p);
                R1 = shoup_lazy2_9imad(R1, s4_ord, s4_shoup, neg_p);
                R2 = shoup_lazy2_9imad(R2, s4_ord, s4_shoup, neg_p);
                R3 = shoup_lazy2_9imad(R3, s4_ord, s4_shoup, neg_p);
            }
            check4_small();
        } else {
            // p in [2^61, 2^62): 10-IMAD lazy r in [0, 1.5*p) Shoup + hi32 filter
            const uint32_t ph = static_cast<uint32_t>(p >> 32);
            const uint32_t ph_p1 = ph + 1u;
            const uint32_t sh = static_cast<uint32_t>(sm >> 32);
            const uint32_t s_fold = min(sh, ph - sh);
            const u64 span2 = slots << 1;
            auto check4_lazy1 = [&]() {
                if constexpr (RangeMode == 0 || RangeMode == 1) {
                    auto dist1 = [&](u64 r) -> uint32_t {
                        const uint32_t h = static_cast<uint32_t>(r >> 32);
                        const uint32_t d = static_cast<uint32_t>(abs(static_cast<int32_t>(h - ph)));
                        const uint32_t f = min(d, ph_p1 - d);
                        if constexpr (RangeMode == 0) return f;
                        else return static_cast<uint32_t>(abs(static_cast<int32_t>(f - s_fold)));
                    };
                    const uint32_t m0 = dist1(r0), m1 = dist1(r1), m2 = dist1(r2), m3 = dist1(r3);
                    const uint32_t mall = min(min(m0, m1), min(m2, m3));
                    if (mall <= 3u) {
                        if (m0 <= 3u) verify_lazy1_hit_cold<PairRoots, RangeMode>(r0, primes, pidx, n, bstart, slots, first_factor, removed_total);
                        if (m1 <= 3u) verify_lazy1_hit_cold<PairRoots, RangeMode>(r1, primes, pidx, n, bstart, slots, first_factor, removed_total);
                        if (m2 <= 3u) verify_lazy1_hit_cold<PairRoots, RangeMode>(r2, primes, pidx, n, bstart, slots, first_factor, removed_total);
                        if (m3 <= 3u) verify_lazy1_hit_cold<PairRoots, RangeMode>(r3, primes, pidx, n, bstart, slots, first_factor, removed_total);
                    }
                } else {
                    check_root_exact<PairRoots, false>(r0 >= p ? r0 - p : r0, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                    check_root_exact<PairRoots, false>(r1 >= p ? r1 - p : r1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                    check_root_exact<PairRoots, false>(r2 >= p ? r2 - p : r2, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                    check_root_exact<PairRoots, false>(r3 >= p ? r3 - p : r3, p, sm, span2, n, bstart, slots, first_factor, removed_total);
                }
            };
            for (unsigned it = 1u; it < iters; ++it) {
                check4_lazy1();
                r0 = shoup_lazy1_10imad(r0, s4_ord, s4_shoup, neg_p);
                r1 = shoup_lazy1_10imad(r1, s4_ord, s4_shoup, neg_p);
                r2 = shoup_lazy1_10imad(r2, s4_ord, s4_shoup, neg_p);
                r3 = shoup_lazy1_10imad(r3, s4_ord, s4_shoup, neg_p);
            }
            check4_lazy1();
        }
        __syncthreads(); // ensure sh_lo/sh_hi safe before next grid-stride prime
    }
}

// ==================== SMALL-n SIEVE KERNEL (total < 1024, n <= 10) ====================
template<bool PairRoots, bool FastRange>
__global__ __launch_bounds__(256, 4) void sieve_roots_small(
    const Prime* __restrict__ primes, const unsigned* __restrict__ d_found,
    unsigned n, u64 bstart, u64 slots,
    u64* __restrict__ first_factor, u64* __restrict__ removed_total) {
    const unsigned found = *d_found;
    const unsigned total = 1u << (n - (PairRoots ? 1u : 0u));
    const u64 span2 = slots << 1;

    if (total < ROOT_THREADS) {
        const unsigned grp_shift = n - (PairRoots ? 1u : 0u);
        const unsigned primes_per_blk = ROOT_THREADS >> grp_shift;
        const unsigned total_blks = (found + primes_per_blk - 1u) / primes_per_blk;
        for (unsigned blk = blockIdx.x; blk < total_blks; blk += gridDim.x) {
            const unsigned pidx = blk * primes_per_blk + (threadIdx.x >> grp_shift);
            if (pidx >= found) continue;
            const unsigned local_tid = threadIdx.x & (total - 1u);
            const Prime rec = primes[pidx];
            const Mont m{rec.p, rec.ni, 0ULL, rec.one};
            const u64 r0 = mm(mm(rec.h, mpow(rec.mult, local_tid, m), m), 1ULL, m);
            check_root_exact<PairRoots, FastRange>(r0, rec.p, rec.start_mod, span2, n, bstart, slots, first_factor, removed_total);
        }
    } else {
        for (unsigned pidx = blockIdx.x; pidx < found; pidx += gridDim.x) {
            const Prime rec = primes[pidx];
            const Mont m{rec.p, rec.ni, 0ULL, rec.one};
            u64 r0 = mm(mm(rec.h, mpow(rec.mult, threadIdx.x, m), m), 1ULL, m);
            const u64 stride1 = rec.s4_ord; // Mont domain mult^256
            for (unsigned j = threadIdx.x; j < total; j += ROOT_THREADS) {
                check_root_exact<PairRoots, FastRange>(r0, rec.p, rec.start_mod, span2, n, bstart, slots, first_factor, removed_total);
                r0 = mm(r0, stride1, m);
            }
        }
    }
}

// ==================== SELFTEST DEVICE KERNEL ====================
__global__ void selftest_bpsw_kernel(const u64* inputs, uint8_t* results, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) results[i] = is_prime_bpsw_dev(inputs[i]) ? 1u : 0u;
}

__global__ void selftest_newton_kernel(const u64* ps, const u64* as, u64* out, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = compute_shoup64_newton(as[i], ps[i]);
}

// ==================== HOST ARITHMETIC (FAST MONTGOMERY FOR VERIFICATION) ====================
struct HostMont {
    u64 p, ni, one, r2;
};
static inline HostMont make_host_mont(u64 p) {
    u64 x = 1;
    for (int i = 0; i < 6; ++i) x *= 2ULL - p * x;
    const u64 one = static_cast<u64>((u128(1) << 64) % p);
    const u64 r2 = static_cast<u64>((u128(one) * one) % p);
    return HostMont{p, 0ULL - x, one, r2};
}
static inline u64 mm_host(u64 a, u64 b, const HostMont& m) {
    const u128 prod = u128(a) * b;
    const u64 lo = static_cast<u64>(prod);
    const u64 hi = static_cast<u64>(prod >> 64);
    const u64 t = lo * m.ni;
    const u64 th = static_cast<u64>((u128(t) * m.p) >> 64);
    const u64 v = hi + th + static_cast<u64>(lo != 0ULL);
    return v >= m.p ? v - m.p : v;
}
static inline u64 mpow_host(u64 a, u64 e, const HostMont& m) {
    u64 r = m.one;
    while (e) {
        if (e & 1ULL) r = mm_host(r, a, m);
        e >>= 1;
        if (e) a = mm_host(a, a, m);
    }
    return r;
}
static inline u64 pow_2n_host_mont(u64 b, unsigned n, u64 p) {
    const HostMont m = make_host_mont(p);
    u64 x = mm_host(b % p, m.r2, m);
    for (unsigned j = 0u; j < n; ++j) x = mm_host(x, x, m);
    return mm_host(x, 1ULL, m);
}
static bool prime_host(u64 p) {
    if (p < 2ULL) return false;
    for (u64 s : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (p == s) return true;
        if (p % s == 0ULL) return false;
    }
    const HostMont m = make_host_mont(p);
    u64 d = p - 1ULL; unsigned s = 0u; while (!(d & 1ULL)) { d >>= 1; ++s; }
    for (u64 a : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL}) {
        const u64 am = (a < p) ? a : (a % p);
        if (!am) continue;
        u64 x = mpow_host(mm_host(am, m.r2, m), d, m);
        if (x == m.one || x == p - m.one) continue;
        bool pass = false;
        for (unsigned j = 1u; j < s; ++j) {
            x = mm_host(x, x, m);
            if (x == p - m.one) { pass = true; break; }
        }
        if (!pass) return false;
    }
    return true;
}
static bool same_host(u64 b, unsigned n, u64 p) {
    if (n >= 6u || b >= p) return false;
    u64 v = b;
    for (unsigned j = 0u; j < n; ++j) {
        if (v > (p - 1ULL) / v) return false;
        v *= v;
    }
    return v == p - 1ULL;
}

static u64 number(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
    if (s.empty() || s[0] == '-' || s[0] == '+') throw std::runtime_error("invalid unsigned integer: " + s);
    auto pos = s.find_first_of("eE");
    if (pos != std::string::npos && s.rfind("0x", 0) != 0 && s.rfind("0X", 0) != 0) {
        u64 a = number(s.substr(0, pos)), e = number(s.substr(pos + 1));
        if (e > 19) throw std::runtime_error("integer exponent too large");
        for (u64 i = 0; i < e; ++i) { if (a > ~0ULL / 10) throw std::runtime_error("integer overflow"); a *= 10; }
        return a;
    }
    std::size_t used = 0;
    u64 v = std::stoull(s, &used, (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) ? 16 : 10);
    if (used != s.size()) throw std::runtime_error("invalid integer: " + s);
    return v;
}

struct Options {
    unsigned n = 16, batch = 65536, device = 0;
    bool batch_given = false, selftest = false;
    u64 bmin = 0, bmax = 0, pmin = 3, pmax = 0;
    bool verify = true, quiet = false, pairs = true;
    std::string out = "cand_gpu.txt", factors, format = "G";
    bool resume = false, n_given = false, bmin_given = false, bmax_given = false;
    bool pmin_given = false, pmax_given = false, format_given = false, out_given = false;
    std::string resume_file, resolved_state, state_out;
    bool inline_resume = false, output_owned = false, state_owned = false;
    double state_every = 30.0, progress_every = PROGRESS_INTERVAL_SECONDS;
    gfnsv_efficiency::Config efficiency;
};

static void usage() {
    std::cout << "GFNSV CUDA 1.3 (integer-only, 3-stage compacted BPSW/Proth + lazy R=2r Shoup)\n"
      << "  -n N -b BMIN -B BMAX -P PMAX [options]\n"
      << "  --selftest         run comprehensive GPU/CPU correctness self-tests\n"
      << "Ranges are inclusive. Only even b>=2 are considered. n=1..20; p<=2^62-1.\n"
      << "  -b, --bmin B       minimum base\n"
      << "  -B, --bmax B       maximum base (included)\n"
      << "  -n, --n N          GFN index: exponent=2^N (default 16 means 65536)\n"
      << "  -p, --pmin P       inclusive lower factor bound (default 3)\n"
      << "  -P, --pmax P       inclusive upper factor bound\n"
      << "  -w, --batch N      AP candidates per GPU batch (default: auto by SM count)\n"
      << "  --device N         CUDA device (default 0)\n"
      << "  -o, --outputterms FILE  candidate output; --out remains an alias\n"
      << "  -i, --inputterms FILE   resume a self-contained GFN/ABC file or old CUDA state\n"
      << "  --resume [FILE]    same resume operation; omitted FILE uses --out\n"
      << "  -f, --format G|A|base|expr  all outputs are self-contained; G=GFN (default)\n"
      << "  -O, --outputfactors FILE  OPTIONAL factor log; not needed for resume\n"
      << "  --progress-seconds S    progress interval, default 1; minimum 0.1\n"
      << "  --state-every S    periodic save interval in seconds, default 30; 0=interrupt/end only\n"
      << "  --checkpoint-info FILE  inspect a saved checkpoint without using the GPU\n"
      << "  --no-verify        omit independent CPU factor verification\n"
      << "  --verify           independently verify saved factors on CPU (default)\n"
      << "  --root-pairs       paired roots r and -r (default, faster)\n"
      << "  --full-roots       enumerate every root (reference path)\n"
      << "  -q, --quiet        hide progress; checkpoint/final messages remain\n"
      << "Lowest acceptable efficiency (supply all three, same units as GPRSV):\n"
      << "  -4, --max-factor-seconds S          stop after S seconds with no new removal\n"
      << "  -5, --max-average-factor-seconds S  stop when rolling seconds/removal exceeds S\n"
      << "      --spftarget S                   alias for -5\n"
      << "  -6, --efficiency-window-minutes M   full rolling window length\n"
      << "      --minutesforspf M               alias for -6\n";
}

static double duration_value(const std::string& text, const std::string& option, double minimum) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size() || !std::isfinite(value) || value < minimum || value <= 0)
        throw std::runtime_error(option + " must be a finite positive number");
    return value;
}

static Options options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string attached;
        bool has_attached = false;
        const auto equal = a.find('=');
        if (a.rfind("--", 0) == 0 && equal != std::string::npos) {
            attached = a.substr(equal + 1); a.resize(equal); has_attached = true;
        } else if (a.size() > 2 && a[0] == '-' && std::string("bBnpPwoOif456").find(a[1]) != std::string::npos) {
            attached = a.substr(2); a.resize(2); has_attached = true;
            if (!attached.empty() && attached[0] == '=') attached.erase(0, 1);
        }
        auto val = [&]() {
            if (has_attached) { has_attached = false; return attached; }
            if (++i >= argc) throw std::runtime_error("missing value for " + a);
            return std::string(argv[i]);
        };
        if (a == "--selftest") { o.selftest = true; }
        else if (a == "--n" || a == "-n") { u64 v = number(val()); if (v < 1 || v > 20) throw std::runtime_error("n must be 1..20"); o.n = unsigned(v); o.n_given = true; }
        else if (a == "--bmin" || a == "-b") { o.bmin = number(val()); o.bmin_given = true; }
        else if (a == "--bmax" || a == "-B") { o.bmax = number(val()); o.bmax_given = true; }
        else if (a == "--pmin" || a == "-p") { o.pmin = number(val()); o.pmin_given = true; }
        else if (a == "--pmax" || a == "-P") { o.pmax = number(val()); o.pmax_given = true; }
        else if (a == "--batch" || a == "-w") { u64 v = number(val()); if (v < 1 || v > 1048576) throw std::runtime_error("batch must be 1..1048576"); o.batch = unsigned(v); o.batch_given = true; }
        else if (a == "--device") { u64 v = number(val()); if (v > 1024) throw std::runtime_error("invalid device"); o.device = unsigned(v); }
        else if (a == "--out" || a == "--outputterms" || a == "-o") { o.out = val(); o.out_given = true; }
        else if (a == "--factors" || a == "--outputfactors" || a == "-O") o.factors = val();
        else if (a == "--format" || a == "-f") { o.format = val(); o.format_given = true; }
        else if (a == "--progress-seconds") o.progress_every = duration_value(val(), a, 0.1);
        else if (a == "-4" || a == "--max-factor-seconds" || a == "--max-no-factor-seconds")
            o.efficiency.max_factor_seconds = duration_value(val(), a, 0.0);
        else if (a == "-5" || a == "--max-average-factor-seconds" || a == "--max-average-seconds-per-factor" || a == "--spftarget")
            o.efficiency.max_average_factor_seconds = duration_value(val(), a, 0.0);
        else if (a == "-6" || a == "--efficiency-window-minutes" || a == "--minutesforspf")
            o.efficiency.window_minutes = duration_value(val(), a, 0.0);
        else if (a == "--state-every") {
            const std::string text = val(); std::size_t used = 0;
            o.state_every = std::stod(text, &used);
            if (used != text.size() || !std::isfinite(o.state_every) || o.state_every < 0 || o.state_every > 86400)
                throw std::runtime_error("--state-every must be 0..86400 seconds");
        }
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--verify") o.verify = true;
        else if (a == "--root-pairs") o.pairs = true;
        else if (a == "--full-roots") o.pairs = false;
        else if (a == "--quiet" || a == "-q") o.quiet = true;
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else if (a == "--resume" || a == "--inputterms" || a == "-i") {
            if (o.resume) throw std::runtime_error("--resume specified more than once");
            o.resume = true;
            if (a != "--resume" || has_attached || (i + 1 < argc && argv[i + 1][0] != '-')) o.resume_file = val();
        }
        else throw std::runtime_error("unknown option: " + a);
        if (has_attached) throw std::runtime_error(a + " does not accept a value");
    }
    if (o.selftest) return o;
    o.efficiency.validate();
    if (o.efficiency.max_factor_seconds > 0) { o.pmax = MAX_P; o.pmax_given = true; }
    if (!o.resume && (o.bmin < 2 || o.bmax < o.bmin || o.pmin < 3 || o.pmax < o.pmin || o.pmax > MAX_P))
        throw std::runtime_error("invalid b/p range (bmin>=2, pmax<=2^62-1)");
    if (o.format == "a" || o.format == "ABC" || o.format == "abc") o.format = "A";
    if (o.format == "g" || o.format == "GFN" || o.format == "gfn") o.format = "G";
    if (!gfnsv_output::is_view_format(o.format) && o.format != "base" && o.format != "expr")
        throw std::runtime_error("format must be G (GFN), A (ABC), base or expr; fixed-base NewPGen is not a GFN format");
    if (o.resume) {
        if (!o.resume_file.empty() && !o.out_given) o.out = o.resume_file;
        if (o.resume_file.empty()) o.resume_file = o.out;
        o.inline_resume = gfnsv_output::legacy_state(o.resume_file);
        o.resolved_state = gfnsv_output::resume_state(o.resume_file);
        if (!o.format_given) o.format = o.inline_resume ? "base" : gfnsv_output::view_format(o.resume_file);
    }
    if (o.out.empty()) throw std::runtime_error("output path must be nonempty");
    o.state_out = o.out;
    if (o.resume && gfnsv_state::same_path(o.out, o.resolved_state) && !gfnsv_state::same_path(o.out, o.resume_file))
        throw std::runtime_error("output must not overwrite a different input's legacy companion checkpoint");
    if (!o.factors.empty() &&
       (gfnsv_state::same_path(o.out, o.factors) ||
        gfnsv_state::same_path(o.state_out, o.factors) ||
        (o.resume && (gfnsv_state::same_path(o.resume_file, o.factors) || gfnsv_state::same_path(o.resolved_state, o.factors)))))
        throw std::runtime_error("candidate output, checkpoint and factor log must be different files");
    o.output_owned = o.resume && (gfnsv_state::same_path(o.out, o.resume_file) || gfnsv_state::same_path(o.out, o.resolved_state));
    o.state_owned = o.output_owned;
    if (!o.output_owned && gfnsv_output::exists(o.out))
        throw std::runtime_error("output exists; use --resume --out FILE to continue it");
    if (!o.resume && !o.factors.empty() && std::filesystem::exists(std::filesystem::u8path(o.factors)))
        throw std::runtime_error("factor output exists; choose a new path");
    return o;
}

template<class T> struct DeviceArray {
    T* p = nullptr;
    explicit DeviceArray(std::size_t n = 0) { if (n) CUDA(cudaMalloc(&p, n * sizeof(T))); }
    ~DeviceArray() { if (p) cudaFree(p); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};
template<class T> struct PinnedArray {
    T* p = nullptr;
    explicit PinnedArray(std::size_t n = 0) { if (n) CUDA(cudaMallocHost(&p, n * sizeof(T))); }
    ~PinnedArray() { if (p) cudaFreeHost(p); }
    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;
};

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Build 1D stride-q presieve prime table and 1155-bit {3,5,7,11} wheel table for exponent 2^(n+1).
static uint32_t mod_pow_u32(uint32_t a, uint32_t e, uint32_t mod) {
    u64 r = 1, x = a % mod;
    while (e) { if (e & 1u) r = (r * x) % mod; x = (x * x) % mod; e >>= 1; }
    return static_cast<uint32_t>(r);
}

static std::vector<SievePrime> build_presieve_tables(unsigned n, unsigned max_q, uint32_t wheel_out[WHEEL_PERIOD]) {
    std::vector<uint8_t> is_comp(max_q + 1, 0);
    std::vector<SievePrime> out;
    uint32_t wheel_neg_inv[4] = {};
    const uint32_t wheel_qs[4] = {3u, 5u, 7u, 11u};
    for (unsigned q = 3u; q <= max_q; q += 2u) {
        if (!is_comp[q]) {
            if (static_cast<u64>(q) * q <= max_q) {
                for (unsigned m = q * q; m <= max_q; m += 2u * q) is_comp[m] = 1;
            }
            const uint32_t p2 = mod_pow_u32(2u, n + 1u, q);
            const uint32_t inv_p2 = mod_pow_u32(p2, q - 2u, q);
            const uint32_t neg_inv = (inv_p2 == 0u) ? 0u : (q - inv_p2);
            const uint32_t m32 = static_cast<uint32_t>((1ULL << 32) / q);
            const uint32_t r2_32 = static_cast<uint32_t>((1ULL << 32) % q);
            out.push_back(SievePrime{q, m32, r2_32, neg_inv});
            for (int wi = 0; wi < 4; ++wi) if (q == wheel_qs[wi]) wheel_neg_inv[wi] = neg_inv;
        }
    }
    for (unsigned r = 0u; r < WHEEL_PERIOD; ++r) {
        uint32_t mask = 0u;
        for (unsigned b = 0u; b < 32u; ++b) {
            const unsigned k = r + b;
            if ((k % 3u) == wheel_neg_inv[0] || (k % 5u) == wheel_neg_inv[1] ||
                (k % 7u) == wheel_neg_inv[2] || (k % 11u) == wheel_neg_inv[3]) {
                mask |= (1u << b);
            }
        }
        wheel_out[r] = mask;
    }
    return out;
}

static u64 removed_count(const gfnsv_state::State& state) {
    return static_cast<u64>(std::count_if(state.factors.begin(), state.factors.end(),
        [](u64 factor) { return factor != 0ULL; }));
}

// Incremental factor verification tracker: guarantees every non-historical factor is verified
// strictly ONCE across the entire run (O(R_total) instead of O(K_saves * R_total)) while
// catching any revival or out-of-range corruption.
struct VerifyTracker {
    std::vector<u64> verified_bits;
    u64 verified_frontier = 0;
    bool initialized = false;

    void init_and_verify_existing(const gfnsv_state::State& state, bool do_verify) {
        const std::size_t slots = state.factors.size();
        verified_bits.assign((slots + 63u) / 64u, 0ULL);
        const u64 first = gfnsv_state::first_even(state);
        const u64 q = 1ULL << (state.n + 1u);
        const u64 frontier = gfnsv_state::next_p(state);
        std::vector<u64> used;
        for (std::size_t i = 0; i < slots; ++i) {
            const u64 p = state.factors[i];
            if (!p) continue;
            verified_bits[i >> 6] |= (1ULL << (i & 63u));
            if (!do_verify || gfnsv_state::is_historical_removed(state, i)) continue;
            const u64 b = first + 2ULL * static_cast<u64>(i);
            if (p < state.pmin || p > state.pmax || p >= frontier || (p - 1ULL) % q ||
                pow_2n_host_mont(b, state.n, p) != p - 1ULL || same_host(b, state.n, p))
                throw std::runtime_error("CPU factor verification failed at b=" + std::to_string(b));
            used.push_back(p);
        }
        if (do_verify && !used.empty()) {
            std::sort(used.begin(), used.end());
            used.erase(std::unique(used.begin(), used.end()), used.end());
            for (u64 p : used) if (!prime_host(p)) throw std::runtime_error("non-prime factor in checkpoint");
        }
        verified_frontier = frontier;
        initialized = true;
    }

    void verify_incremental(const gfnsv_state::State& state) {
        if (!initialized) { init_and_verify_existing(state, true); return; }
        const std::size_t slots = state.factors.size();
        const u64 first = gfnsv_state::first_even(state);
        const u64 q = 1ULL << (state.n + 1u);
        const u64 frontier = gfnsv_state::next_p(state);
        std::vector<u64> new_used;
        for (std::size_t i = 0; i < slots; ++i) {
            const u64 p = state.factors[i];
            const bool was_verified = ((verified_bits[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL;
            if (was_verified) {
                if (!p) throw std::runtime_error("verified removed candidate was revived at slot " + std::to_string(i));
                continue;
            }
            if (!p) continue;
            if (!gfnsv_state::is_historical_removed(state, i)) {
                const u64 b = first + 2ULL * static_cast<u64>(i);
                if (p < verified_frontier || p < state.pmin || p > state.pmax || p >= frontier ||
                    (p - 1ULL) % q || pow_2n_host_mont(b, state.n, p) != p - 1ULL || same_host(b, state.n, p))
                    throw std::runtime_error("CPU factor verification failed at b=" + std::to_string(b));
                new_used.push_back(p);
            }
            verified_bits[i >> 6] |= (1ULL << (i & 63u));
        }
        if (!new_used.empty()) {
            std::sort(new_used.begin(), new_used.end());
            new_used.erase(std::unique(new_used.begin(), new_used.end()), new_used.end());
            for (u64 p : new_used) if (!prime_host(p)) throw std::runtime_error("non-prime factor in checkpoint");
        }
        verified_frontier = frontier;
    }
};

static void persist_checkpoint(Options& opt, const gfnsv_state::State& state,
                               const char* reason, bool& factor_owned, VerifyTracker& vtrack) {
    if (opt.verify) vtrack.verify_incremental(state);
    const u64 alive = gfnsv_compact::write_state_atomic(opt.out, state, opt.format, opt.output_owned);
    opt.state_owned = true;
    opt.output_owned = true;
    std::cout << "checkpoint: saved path=" << opt.state_out
              << ", next_p=" << gfnsv_state::next_p(state)
              << ", survivors=" << alive
              << ", reason=" << reason << "\n";
    if (!opt.factors.empty()) {
        try {
            gfnsv_state::write_factors_atomic(opt.factors, state, factor_owned);
            factor_owned = true;
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("candidate checkpoint was saved, but factor export failed: ") + e.what());
        }
    }
}

static gfnsv_state::State initial_state(Options& opt, VerifyTracker& vtrack) {
    gfnsv_state::State state;
    if (opt.resume) {
        std::string saved_format;
        state = gfnsv_output::read_resume_state(opt.resolved_state, &saved_format);
        if (!opt.format_given && gfnsv_state::same_path(opt.resume_file, opt.resolved_state)) opt.format = saved_format;
        if ((opt.n_given && opt.n != state.n) ||
            (opt.bmin_given && opt.bmin != state.bmin) ||
            (opt.bmax_given && opt.bmax != state.bmax) ||
            (opt.pmin_given && opt.pmin != state.pmin) ||
            (opt.format_given && !gfnsv_output::is_view_format(opt.format) && (opt.format == "expr") != state.expr))
            throw std::runtime_error("resume n/base range/pmin/format does not match saved checkpoint");
        if (opt.pmax_given) {
            const u64 q = 1ULL << (state.n + 1u);
            const u64 first_k = gfnsv_state::first_k(state.pmin, state.n);
            const u64 processed_bound = state.next_k > first_k ? (state.next_k - 1ULL) * q + 1ULL : state.pmin - 1ULL;
            if (opt.pmax < state.pmin || opt.pmax > MAX_P || opt.pmax < processed_bound)
                throw std::runtime_error("--pmax cannot be below already processed factors or outside supported bounds");
            state.pmax = opt.pmax;
        }
        opt.n = state.n; opt.bmin = state.bmin; opt.bmax = state.bmax;
        opt.pmin = state.pmin; opt.pmax = state.pmax;
        if (!opt.inline_resume) gfnsv_output::validate_view_identity(opt.resume_file, state);
        if (!opt.factors.empty() && gfnsv_output::exists(opt.factors))
            gfnsv_compact::merge_factor_log(opt.factors, state);
        vtrack.init_and_verify_existing(state, opt.verify);
        std::cout << "resume: loaded path=" << opt.resume_file << ", next_p=" << gfnsv_state::next_p(state)
                  << ", survivors=" << (state.factors.size() - removed_count(state)) << "\n";
    } else {
        state.n = opt.n; state.bmin = opt.bmin; state.bmax = opt.bmax;
        state.pmin = opt.pmin; state.pmax = opt.pmax; state.expr = opt.format == "expr";
        state.next_k = gfnsv_state::first_k(state.pmin, state.n);
        const u64 slots = gfnsv_state::slot_count(state);
        state.factors.assign(static_cast<std::size_t>(slots), 0ULL);
        if (slots == 0) state.next_k = gfnsv_state::last_k(state.pmax, state.n) + 1ULL;
        vtrack.init_and_verify_existing(state, false);
    }
    return state;
}

static int checkpoint_info(const std::string& path) {
    const auto state_path = gfnsv_output::resume_state(path);
    const auto state = gfnsv_output::read_resume_state(state_path);
    gfnsv_output::validate_view_identity(path, state);
    std::cout << "checkpoint-info: n=" << state.n << ", bmin=" << state.bmin << ", bmax=" << state.bmax
              << ", pmin=" << state.pmin << ", pmax=" << state.pmax
              << ", next_p=" << gfnsv_state::next_p(state) << ", next_k=" << state.next_k
              << ", survivors=" << (state.factors.size() - removed_count(state))
              << ", complete=" << ((state.factors.empty() || state.next_k > gfnsv_state::last_k(state.pmax, state.n)) ? "yes" : "no") << "\n";
    return 0;
}

// Unified range-mode selector shared by prepare_stage2 and launch_sieve_batch (cannot disagree!)
static inline int select_sieve_range_mode(
    unsigned n, bool pairs, u64 k, unsigned batch, u64 first, u64 slots, int* out_shift = nullptr) {
    const unsigned total_roots = 1u << (n - (pairs ? 1u : 0u));
    const u64 min_batch_p = (k << (n + 1u)) + 1ULL;
    const u64 max_batch_p = ((k + (batch > 0u ? batch - 1ULL : 0ULL)) << (n + 1u)) + 1ULL;
    (void)max_batch_p;
    const u64 span2 = slots << 1;
    const u64 b_end_excl = first + span2;
    const bool fast_range = (b_end_excl >= first) && (min_batch_p >= b_end_excl);
    if (out_shift) *out_shift = 32;
    if (total_roots < 4u * ROOT_THREADS) return fast_range ? 0 : 2;
#if GFNSV_OPT_SH24
    if (min_batch_p >= (1ULL << 32) && max_batch_p < (1ULL << 44) && span2 < (1ULL << 23)) {
        if (fast_range && b_end_excl < (1ULL << 23)) {
            if (out_shift) *out_shift = 24;
            return 0;
        }
        if (fast_range || min_batch_p >= span2) {
            if (out_shift) *out_shift = 24;
            return 1;
        }
    }
#endif
    if (min_batch_p >= (1ULL << 38) && span2 < (1ULL << 31)) {
        if (fast_range && b_end_excl < (1ULL << 31)) return 0;
        if (fast_range || min_batch_p >= span2) return 1;
    }
    return 2;
}

// Helper to launch the right sieve kernel for one batch
static void launch_sieve_batch(
    const Prime* d_primes, const unsigned* d_found_ptr,
    unsigned n, bool pairs, u64 k, unsigned batch, u64 first, u64 slots,
    u64* d_factors, u64* d_removed_total, int sm_count, cudaStream_t stream) {
    const u64 max_batch_p = ((k + batch - 1ULL) << (n + 1u)) + 1ULL;
    const unsigned total_roots = 1u << (n - (pairs ? 1u : 0u));
    static int blks_per_sm = []() {
        if (const char* e = std::getenv("GFNSV_SIEVE_BLKS")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 8) return v;
        }
        return GFNSV_OPT_SIEVE_BLKS_PER_SM;
    }();
    const unsigned grid_blocks = static_cast<unsigned>(sm_count * blks_per_sm);
    int coarse_shift = 32;
    const int mode = select_sieve_range_mode(n, pairs, k, batch, first, slots, &coarse_shift);

    if (total_roots < 4u * ROOT_THREADS) {
        const bool fast_range = (mode == 0);
        if (pairs) {
            if (fast_range) sieve_roots_small<true, true><<<grid_blocks, ROOT_THREADS, 0, stream>>>(d_primes, d_found_ptr, n, first, slots, d_factors, d_removed_total);
            else            sieve_roots_small<true, false><<<grid_blocks, ROOT_THREADS, 0, stream>>>(d_primes, d_found_ptr, n, first, slots, d_factors, d_removed_total);
        } else {
            if (fast_range) sieve_roots_small<false, true><<<grid_blocks, ROOT_THREADS, 0, stream>>>(d_primes, d_found_ptr, n, first, slots, d_factors, d_removed_total);
            else            sieve_roots_small<false, false><<<grid_blocks, ROOT_THREADS, 0, stream>>>(d_primes, d_found_ptr, n, first, slots, d_factors, d_removed_total);
        }
        return;
    }

    const bool under61 = (max_batch_p < (1ULL << 61));

    #define DISPATCH_LARGE(PR, RM, U61, CS) \
        sieve_roots_large<PR, RM, U61, CS><<<grid_blocks, ROOT_THREADS, 0, stream>>>( \
            d_primes, d_found_ptr, n, first, slots, d_factors, d_removed_total)

    if (pairs) {
        if (under61) {
            if (mode == 0) {
                if (coarse_shift == 24) DISPATCH_LARGE(true, 0, true, 24);
                else                    DISPATCH_LARGE(true, 0, true, 32);
            } else if (mode == 1) {
                if (coarse_shift == 24) DISPATCH_LARGE(true, 1, true, 24);
                else                    DISPATCH_LARGE(true, 1, true, 32);
            } else {
                DISPATCH_LARGE(true, 2, true, 32);
            }
        } else {
            if (mode == 0) DISPATCH_LARGE(true, 0, false, 32);
            else if (mode == 1) DISPATCH_LARGE(true, 1, false, 32);
            else DISPATCH_LARGE(true, 2, false, 32);
        }
    } else {
        if (under61) {
            if (mode == 0) {
                if (coarse_shift == 24) DISPATCH_LARGE(false, 0, true, 24);
                else                    DISPATCH_LARGE(false, 0, true, 32);
            } else if (mode == 1) {
                if (coarse_shift == 24) DISPATCH_LARGE(false, 1, true, 24);
                else                    DISPATCH_LARGE(false, 1, true, 32);
            } else {
                DISPATCH_LARGE(false, 2, true, 32);
            }
        } else {
            if (mode == 0) DISPATCH_LARGE(false, 0, false, 32);
            else if (mode == 1) DISPATCH_LARGE(false, 1, false, 32);
            else DISPATCH_LARGE(false, 2, false, 32);
        }
    }
    #undef DISPATCH_LARGE
}

// ==================== COMPREHENSIVE SELF-TEST ====================
static int run_selftest(unsigned device) {
    CUDA(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, device));
    std::cout << "selftest: device=" << prop.name << " (" << prop.multiProcessorCount << " SMs)\n";

    // 1. Baillie-PSW verification: known Base-2 strong pseudoprimes, Carmichael numbers, squares,
    //    primes requiring high Selfridge |D|, small/large primes, and exhaustive agreement with 7-witness MR!
    std::vector<u64> test_nums = {
        2, 3, 4, 5, 7, 9, 13, 15, 17, 25, 41, 49, 73, 81, 97, 121, 169, 257, 341, 561, 641,
        1105, 1387, 1729, 2047, 2465, 2821, 3277, 4033, 4681, 6601, 8321, 15841, 29341, 41041,
        65537, 83201, 1373653, 25326001, 161038001, 3215031751ULL,
        4759123141ULL, 1122004669633ULL, 2152302898747ULL, 3474749660383ULL,
        341550071728321ULL, 3825123056546413051ULL,
        // Known Base-2 strong pseudoprimes (OEIS A001262) & squares of primes
        42799ULL, 49141ULL, 52633ULL, 65281ULL, 74665ULL, 80581ULL, 85489ULL, 88357ULL, 90751ULL,
        104653ULL, 130561ULL, 196093ULL, 220729ULL, 233017ULL, 252601ULL, 253241ULL, 256999ULL,
        1000000007ULL * 1000000007ULL, 2147483647ULL * 2147483647ULL,
        1093ULL * 1093ULL, 3511ULL * 3511ULL, // Wieferich squares (pass base-2 SPRP!)
        (1ULL << 61) - 1ULL,                  // Mersenne prime M61
        (1ULL << 62) - 57ULL,                 // largest prime < 2^62
        (1ULL << 62) - 1ULL                   // composite 2^62 - 1
    };
    // Add 50,000 consecutive AP candidates at small, mid (~1e12), and high (~2^61-1e8) scales
    for (u64 k = 1; k <= 10000; ++k) test_nums.push_back((k << 2) + 1ULL);
    for (u64 k = 0; k < 20000; ++k) test_nums.push_back(((1000000000000ULL >> 17) + k) * (1ULL << 17) + 1ULL);
    for (u64 k = 0; k < 20000; ++k) test_nums.push_back((((1ULL << 61) - (1ULL << 30)) / (1ULL << 17) + k) * (1ULL << 17) + 1ULL);
    // Add primes with large Selfridge |D| (squares mod small primes: 113, 193, 241, 313, 337, 457, 577, 1009, 1093, 1201, 40993, 100000000114689)
    for (u64 x : {113ULL, 193ULL, 241ULL, 313ULL, 337ULL, 457ULL, 577ULL, 1009ULL, 1201ULL, 40993ULL, 100000000114689ULL})
        test_nums.push_back(x);

    {
        const unsigned cnt = static_cast<unsigned>(test_nums.size());
        DeviceArray<u64> d_in(cnt);
        DeviceArray<uint8_t> d_out(cnt);
        CUDA(cudaMemcpy(d_in.p, test_nums.data(), cnt * sizeof(u64), cudaMemcpyHostToDevice));
        selftest_bpsw_kernel<<<(cnt + 255u) / 256u, 256u>>>(d_in.p, d_out.p, cnt);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        std::vector<uint8_t> h_out(cnt);
        CUDA(cudaMemcpy(h_out.data(), d_out.p, cnt, cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < cnt; ++i) {
            const bool want = prime_host(test_nums[i]);
            if (static_cast<bool>(h_out[i]) != want) {
                throw std::runtime_error("BPSW mismatch at p=" + std::to_string(test_nums[i]) +
                                         " gpu=" + std::to_string(h_out[i]) + " ref=" + std::to_string(want));
            }
        }
        std::cout << "  [1/3] Baillie-PSW (incl. Base-2 PSPs, Wieferich squares, 2^62 edge, 50k APs): OK (" << cnt << " tested)\n";
    }

    // 2. Newton O(1) s4_shoup exactness across 4..62 bit primes
    {
        std::vector<u64> ps, as;
        u64 rng = 0x123456789ABCDEF0ULL;
        auto nxt = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 2685821657736338717ULL; };
        for (int bits = 4; bits <= 62; ++bits) {
            for (int t = 0; t < 200; ++t) {
                const u64 lo = (bits <= 4) ? 5ULL : (1ULL << (bits - 1));
                const u64 hi = (bits == 62) ? MAX_P : ((1ULL << bits) - 1ULL);
                const u64 p = (lo + (nxt() % (hi - lo + 1ULL))) | 1ULL;
                const u64 a = 1ULL + (nxt() % (p - 1ULL));
                ps.push_back(p); as.push_back(a);
            }
        }
        ps.push_back(MAX_P); as.push_back(MAX_P - 1ULL);
        ps.push_back(MAX_P); as.push_back(1ULL);
        const unsigned cnt = static_cast<unsigned>(ps.size());
        DeviceArray<u64> d_p(cnt), d_a(cnt), d_o(cnt);
        CUDA(cudaMemcpy(d_p.p, ps.data(), cnt * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(d_a.p, as.data(), cnt * sizeof(u64), cudaMemcpyHostToDevice));
        selftest_newton_kernel<<<(cnt + 255u) / 256u, 256u>>>(d_p.p, d_a.p, d_o.p, cnt);
        CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        std::vector<u64> h_o(cnt);
        CUDA(cudaMemcpy(h_o.data(), d_o.p, cnt * sizeof(u64), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < cnt; ++i) {
            const u64 want = static_cast<u64>((u128(as[i]) << 64) / ps[i]);
            if (h_o[i] != want)
                throw std::runtime_error("Newton s4_shoup mismatch at p=" + std::to_string(ps[i]) +
                                         " a=" + std::to_string(as[i]));
        }
        std::cout << "  [2/3] Newton O(1) s4_shoup (4..62 bit exact floor): OK (" << cnt << " tested)\n";
    }

    // 3. Full GPU sieve vs exact CPU reference across n=1,2,8,9,10,11,12,16 (FastRange=true/false, PairRoots=true/false,
    //    bstart=1814570323000000 MidRange, p=17/41/73 n=1 p==1 mod 8, p>2^61!)
    struct Case { unsigned n; u64 bmin, bmax, pmin, pmax; bool pairs; const char* name; };
    std::vector<Case> cases = {
        {1, 2, 200, 3, 2000, true,  "n=1 pairs (p=5,13,17,41,73 mod 8 fix)"},
        {1, 2, 200, 3, 2000, false, "n=1 full-roots"},
        {1, 2, 38, 41, 41, true,    "n=1 p=41 silent-miss repro"},
        {2, 2, 300, 3, 5000, true,  "n=2 pairs"},
        {8, 2, 400, 3, 200000, true,"n=8 small packed pairs"},
        {9, 2, 400, 3, 300000, true,"n=9 total==256 pairs"},
        {10, 2, 400, 3, 400000, true,"n=10 total==512 pairs"},
        {11, 2, 400, 3, 600000, true,"n=11 total==1024 large kernel small-p"},
        {11, 2, 400, 3, 600000, false,"n=11 full-roots large kernel"},
        {12, 10000, 10400, 5000000000ULL, 5003000000ULL, true, "n=12 FastRange mode=0 shift=24 (P=5e9)"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 5000000000ULL, 5003000000ULL, true, "n=12 MidRange shift=24 b=1.81e15 (P=5e9)"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 1000000000000ULL, 1000003000000ULL, true, "n=12 MidRange shift=24 b=1.81e15 (P=1e12)"},
        {12, 10000, 10400, 300000000000ULL, 300002000000ULL, true, "n=12 FastRange mode=0 (p>=2^38)"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 300000000000ULL, 300003000000ULL, true, "n=12 MidRange FastRange=false b=1.81e15!"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 300000000000ULL, 300003000000ULL, false,"n=12 MidRange full-roots b=1.81e15"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 20000000000000ULL, 20000003000000ULL, true, "n=12 MidRange shift=32 b=1.81e15 (P=2e13)"},
        {12, 1814570323000000ULL, 1814570323000400ULL, 1000000000000000ULL, 1000000010000000ULL, true, "n=12 MidRange k>2^32 (P=1e15) wheel check"},
        {12, 10000, 10400, (1ULL << 61) + 1000000ULL, (1ULL << 61) + 2500000ULL, true, "n=12 p>2^61 lazy1 path"}
    };
    const unsigned max_q = 4096u;
    for (const auto& tc : cases) {
        gfnsv_state::State st;
        st.n = tc.n; st.bmin = tc.bmin; st.bmax = tc.bmax; st.pmin = tc.pmin; st.pmax = tc.pmax;
        const u64 first = gfnsv_state::first_even(st), slots = gfnsv_state::slot_count(st);
        const u64 k0 = gfnsv_state::first_k(tc.pmin, tc.n), k1 = gfnsv_state::last_k(tc.pmax, tc.n);
        const unsigned batch = static_cast<unsigned>(k1 - k0 + 1ULL);
        uint32_t wheel_h[WHEEL_PERIOD];
        const auto sp = build_presieve_tables(tc.n, max_q, wheel_h);
        CUDA(cudaMemcpyToSymbol(c_wheel1155, wheel_h, sizeof(wheel_h)));
        DeviceArray<SievePrime> d_sp(sp.size());
        CUDA(cudaMemcpy(d_sp.p, sp.data(), sp.size() * sizeof(SievePrime), cudaMemcpyHostToDevice));
        DeviceArray<u64> d_fac(slots), d_rem(1);
        CUDA(cudaMemset(d_fac.p, 0, slots * sizeof(u64)));
        CUDA(cudaMemset(d_rem.p, 0, sizeof(u64)));
        DeviceArray<uint32_t> d_s1(batch), d_s2(batch);
        DeviceArray<Prime> d_pr(batch);
        DeviceArray<unsigned> d_cnt(3);
        CUDA(cudaMemset(d_cnt.p, 0, 3 * sizeof(unsigned)));

        const unsigned s0_blks = (batch + STAGE0_TILE_AP - 1u) / STAGE0_TILE_AP;
        presieve_stage0<<<s0_blks, 256u>>>(k0, batch, tc.n, d_sp.p, static_cast<unsigned>(sp.size()), max_q, d_s1.p, &d_cnt.p[0]);
        prepare_stage1<<<prop.multiProcessorCount * 8, 64u>>>(k0, tc.n, d_s1.p, &d_cnt.p[0], d_s2.p, &d_cnt.p[1]);
        const unsigned total_roots = 1u << (tc.n - (tc.pairs ? 1u : 0u));
        const bool skip_sm = (select_sieve_range_mode(tc.n, tc.pairs, k0, batch, first, slots) == 0);
        if (skip_sm) prepare_stage2<true><<<prop.multiProcessorCount * 8, 32u>>>(k0, tc.n, total_roots, first, d_s2.p, &d_cnt.p[1], d_pr.p, &d_cnt.p[2]);
        else         prepare_stage2<false><<<prop.multiProcessorCount * 8, 32u>>>(k0, tc.n, total_roots, first, d_s2.p, &d_cnt.p[1], d_pr.p, &d_cnt.p[2]);
        launch_sieve_batch(d_pr.p, &d_cnt.p[2], tc.n, tc.pairs, k0, batch, first, slots, d_fac.p, d_rem.p, prop.multiProcessorCount, 0);
        CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());

        std::vector<u64> got(slots);
        CUDA(cudaMemcpy(got.data(), d_fac.p, slots * sizeof(u64), cudaMemcpyDeviceToHost));
        u64 gpu_rem = 0;
        CUDA(cudaMemcpy(&gpu_rem, d_rem.p, sizeof(u64), cudaMemcpyDeviceToHost));

        // Exact CPU reference (find smallest prime factor in [pmin, pmax] for every slot)
        std::vector<u64> ref(slots, 0ULL);
        for (u64 k = k0; k <= k1; ++k) {
            const u64 p = (k << (tc.n + 1u)) + 1ULL;
            if (!prime_host(p)) continue;
            for (u64 i = 0; i < slots; ++i) {
                if (ref[i]) continue;
                const u64 b = first + 2ULL * i;
                if (!same_host(b, tc.n, p) && pow_2n_host_mont(b, tc.n, p) == p - 1ULL) ref[i] = p;
            }
        }
        u64 ref_rem = 0;
        for (u64 i = 0; i < slots; ++i) {
            if (ref[i]) ++ref_rem;
            const bool got_hit = (got[i] != 0ULL), ref_hit = (ref[i] != 0ULL);
            if (got_hit != ref_hit) {
                throw std::runtime_error(std::string("selftest sieve mismatch in [") + tc.name + "] at b=" +
                    std::to_string(first + 2ULL * i) + " gpu_p=" + std::to_string(got[i]) + " ref_p=" + std::to_string(ref[i]));
            }
            if (got_hit && (pow_2n_host_mont(first + 2ULL * i, tc.n, got[i]) != got[i] - 1ULL || same_host(first + 2ULL * i, tc.n, got[i]) || !prime_host(got[i]))) {
                throw std::runtime_error(std::string("selftest invalid GPU factor in [") + tc.name + "]");
            }
        }
        if (gpu_rem != ref_rem) {
            throw std::runtime_error(std::string("selftest removed_total mismatch in [") + tc.name + "]");
        }
    }
    std::cout << "  [3/3] Full GPU sieve vs CPU brute-force reference (" << cases.size() << " cases incl. n=1 & MidRange b=1.81e15): OK\n";
    std::cout << "selftest ok: all checks passed\n";
    return 0;
}

void display_banner() {
    printf("%s\n", "════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n", "       .oooooo.        oooooooooooo     ooooo      ooo      .oooooo..o   oooooo     oooo        ");
    printf("%s\n", "      d8P'  `Y8b       `888'     `8     `888b.     `8'     d8P'    `Y8    `888.     .8'         ");
    printf("%s\n", "     888                888              8 `88b.    8      Y88bo.          `888.   .8'          ");
    printf("%s\n", "     888                888oooo8         8   `88b.  8       `'Y8888o.       `888. .8'           ");
    printf("%s\n", "     888     ooooo      888    '         8     `88b.8           `'Y88b       `888.8'            ");
    printf("%s\n", "     `88.    .88'  .o.  888         .o.  8       `888  .o. oo     .d8P .o.    `888'    .o.      ");
    printf("%s\n", "      `Y8bood8P'   Y8P o888o        Y8P o8o        `8  Y8P 8''88888P'  Y8P     `8'     Y8P      ");
    printf("%s\n", "════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n", "                                Generalized-Fermat-Number-Siever                                ");
    printf("%s\n", "                               Version 1.5 CUDA by A.P. Dec 2026                                ");
}

#include "console_utf8.hpp"

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    if (argc == 2 && std::string(argv[1]) == "--version") { std::cout << "GFNSV 1.5\n"; return 0; }
    display_banner();
    std::fflush(stdout);
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    try {
        install_stop_handlers();
#ifdef _WIN32
        auto utf8_args = utf8_command_line();
        std::vector<char*> argument_pointers;
        argument_pointers.reserve(utf8_args.size());
        for (auto& arg : utf8_args) argument_pointers.push_back(arg.data());
        argc = static_cast<int>(argument_pointers.size()); argv = argument_pointers.data();
#endif
        if (argc == 1) { usage(); return 0; }
        if (argc == 3 && std::string(argv[1]) == "--checkpoint-info") return checkpoint_info(argv[2]);
        Options o = options(argc, argv);
        if (o.selftest) return run_selftest(o.device);

        VerifyTracker vtrack;
        auto state = initial_state(o, vtrack);
        const u64 first = gfnsv_state::first_even(state), slots = state.factors.size();
        bool factor_owned = o.resume;
        if (!o.factors.empty()) gfnsv_state::validate_factor_destination(o.factors, state, factor_owned);
        const auto overall_started = Clock::now();
        double checkpoint_s = 0.0;
        const auto persist = [&](const char* reason) {
            const auto t = Clock::now();
            persist_checkpoint(o, state, reason, factor_owned, vtrack);
            checkpoint_s += seconds(t);
        };
        // Avoid redundant initial rewrite on clean v4 resume to same file; always create initial snapshot on fresh start/migration.
        const bool need_initial_persist = (!o.resume || !o.output_owned || o.inline_resume || o.pmax_given);
        if (need_initial_persist) persist("initial");
        const auto interrupted = [&]() {
            std::cerr << "interrupted: checkpoint saved; resume with --resume --out \"" << o.out << "\"\n";
            return 130;
        };
        if (stopped) { persist("interrupt"); return interrupted(); }
        const u64 q = 1ULL << (o.n + 1u), klast = gfnsv_state::last_k(o.pmax, o.n);
        if (slots == 0 || state.next_k > klast) {
            persist("complete");
            std::cout << "done: no new factor interval; survivors=" << (slots - removed_count(state))
                      << ", next_p=" << gfnsv_state::next_p(state) << "\n";
            return 0;
        }

        CUDA(cudaSetDevice(o.device));
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop, o.device));
        const int sm_count = std::max(1, prop.multiProcessorCount);
        std::size_t free_mem = 0, total_mem = 0; CUDA(cudaMemGetInfo(&free_mem, &total_mem));

        // SM-scaled default batch size (4060: 64K, 4090: 256K, 5090: 512K; capped at 128K for n>=19)
        if (!o.batch_given) {
            unsigned auto_b = (sm_count >= 140) ? 524288u : ((sm_count >= 80) ? 262144u : 65536u);
            if (o.n >= 19u && auto_b > 131072u) auto_b = 131072u;
            o.batch = auto_b;
        }
        // Ensure double-buffered workspace fits safely inside half of free VRAM
        auto calc_needed = [&](unsigned b) -> std::size_t {
            return slots * sizeof(u64) + 2u * (std::size_t(b) * (sizeof(Prime) + 2u * sizeof(uint32_t)) + 3u * sizeof(unsigned)) + sizeof(u64) + 65536u;
        };
        while (!o.batch_given && o.batch > 65536u && calc_needed(o.batch) > free_mem / 2u) o.batch >>= 1;
        if (calc_needed(o.batch) > free_mem / 2u)
            throw std::runtime_error("GPU free memory too low for safe allocation");

        unsigned presieve_max = 4096u;
        if (const char* env_pm = std::getenv("GFNSV_PRESIEVE_MAX")) {
            const unsigned v = static_cast<unsigned>(std::atoi(env_pm));
            if (v >= 127u && v <= 32768u) presieve_max = v;
        }
        uint32_t wheel_h[WHEEL_PERIOD];
        const auto sp_host = build_presieve_tables(o.n, presieve_max, wheel_h);
        CUDA(cudaMemcpyToSymbol(c_wheel1155, wheel_h, sizeof(wheel_h)));
        DeviceArray<SievePrime> d_sieve_primes(sp_host.size());
        CUDA(cudaMemcpy(d_sieve_primes.p, sp_host.data(), sp_host.size() * sizeof(SievePrime), cudaMemcpyHostToDevice));

        DeviceArray<u64> factors(slots);
        DeviceArray<u64> removed_total(1);
        const u64 initial_removed = removed_count(state);
        if (initial_removed == 0ULL) {
            CUDA(cudaMemset(factors.p, 0, slots * sizeof(u64)));
        } else {
            CUDA(cudaMemcpy(factors.p, state.factors.data(), slots * sizeof(u64), cudaMemcpyHostToDevice));
        }
        CUDA(cudaMemcpy(removed_total.p, &initial_removed, sizeof(u64), cudaMemcpyHostToDevice));

        // 2-slot double-buffered async ring across s_prep and s_sieve
        DeviceArray<uint32_t> d_s1_0(o.batch), d_s1_1(o.batch);
        DeviceArray<uint32_t> d_s2_0(o.batch), d_s2_1(o.batch);
        DeviceArray<Prime> d_pr_0(o.batch), d_pr_1(o.batch);
        DeviceArray<unsigned> d_cnt_0(3), d_cnt_1(3);
        uint32_t* d_s1[2] = {d_s1_0.p, d_s1_1.p};
        uint32_t* d_s2[2] = {d_s2_0.p, d_s2_1.p};
        Prime* d_pr[2] = {d_pr_0.p, d_pr_1.p};
        unsigned* d_cnt[2] = {d_cnt_0.p, d_cnt_1.p};
        PinnedArray<unsigned> h_found(2);
        PinnedArray<u64> h_removed(2);

        cudaStream_t s_prep = nullptr, s_sieve = nullptr;
        cudaEvent_t ev_prep_done[2] = {}, ev_sieve_done[2] = {};
        CUDA(cudaStreamCreateWithFlags(&s_prep, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&s_sieve, cudaStreamNonBlocking));
        for (int s = 0; s < 2; ++s) {
            CUDA(cudaEventCreateWithFlags(&ev_prep_done[s], cudaEventDisableTiming));
            CUDA(cudaEventCreateWithFlags(&ev_sieve_done[s], cudaEventDisableTiming));
        }

        u64 np = 0, nk = 0;
        u64 batches = 0, stop_after_batches = 0;
        if (const char* text = std::getenv("GFNSV_STOP_AFTER_BATCHES")) stop_after_batches = number(text);
        auto start = Clock::now();
        auto last_saved = start;
        auto last_progress = start;
        u64 last_reported_nk = 0;
        const u64 run_total_ap = klast - state.next_k + 1ULL;
        gfnsv_efficiency::Monitor efficiency(o.efficiency);
        u64 observed_removed = initial_removed;
        bool efficiency_stopped = false;
        std::string efficiency_reason;
        double gpu_wall_s = 0.0;

        const auto read_removed_sync = [&]() {
            u64 removed = 0;
            CUDA(cudaMemcpy(&removed, removed_total.p, sizeof(u64), cudaMemcpyDeviceToHost));
            if (removed < initial_removed || removed > slots)
                throw std::runtime_error("invalid GPU removal count");
            return removed;
        };
        const auto report_progress = [&](bool final_update, u64 cached_removed, bool has_cached) {
            if (o.quiet || nk == last_reported_nk) return;
            if (!final_update && seconds(last_progress) < o.progress_every) return;
            const u64 removed = has_cached ? cached_removed : read_removed_sync();
            const double elapsed = seconds(start);
            const u64 remaining_ap = run_total_ap - nk;
            const double eta = remaining_ap == 0 ? 0.0 : elapsed * (static_cast<double>(remaining_ap) / static_cast<double>(nk));
            std::cout << std::fixed << std::setprecision(3)
                      << "progress: p=" << ((state.next_k - 1ULL) * q + 1ULL) << ", primes=" << np
                      << ", survivors=" << (slots - removed)
                      << ", elapsed_s=" << elapsed << ", eta_s=";
            if (efficiency.enabled()) std::cout << "n/a(efficiency-stop)";
            else std::cout << eta;
            std::cout << "\n";
            last_progress = Clock::now();
            last_reported_nk = nk;
        };
        const auto snapshot = [&](const char* reason) {
            CUDA(cudaStreamSynchronize(s_sieve));
            CUDA(cudaMemcpy(state.factors.data(), factors.p, slots * sizeof(u64), cudaMemcpyDeviceToHost));
            if (read_removed_sync() != removed_count(state))
                throw std::runtime_error("GPU removal count does not match checkpoint factors");
            persist(reason);
            last_saved = Clock::now();
        };

        std::cout << "device=" << prop.name << ", n=" << o.n << ", candidates=" << slots
                  << ", p=[" << gfnsv_state::next_p(state) << "," << o.pmax << "], batch=" << o.batch
                  << ", root_pairs=" << (o.pairs ? "yes" : "no") << ", verify=" << (o.verify ? "yes" : "no")
                  << ", state_every=" << o.state_every << ", progress_every_s=" << o.progress_every << "\n";
        if (efficiency.enabled())
            std::cout << "efficiency: max_factor_seconds=" << o.efficiency.max_factor_seconds
                      << ", max_average_factor_seconds=" << o.efficiency.max_average_factor_seconds
                      << ", window_minutes=" << o.efficiency.window_minutes
                      << ", pmax=" << o.pmax << " (overrides -P); timers start fresh for this run\n";

        const unsigned total_roots = 1u << (o.n - (o.pairs ? 1u : 0u));
        const unsigned s1_grid = static_cast<unsigned>(sm_count * 10);
        const unsigned s2_grid = static_cast<unsigned>(sm_count * 12);

        bool slot_active[2] = {false, false};
        u64 slot_k[2] = {0, 0};
        unsigned slot_batch[2] = {0, 0};
        u64 next_launch_k = state.next_k;
        int cur_slot = 0;

        auto launch_slot = [&](int s, u64 k, unsigned batch) {
            if (slot_active[s]) {
                CUDA(cudaStreamWaitEvent(s_prep, ev_sieve_done[s], 0));
            }
            CUDA(cudaMemsetAsync(d_cnt[s], 0, 3u * sizeof(unsigned), s_prep));
            const unsigned s0_blks = (batch + STAGE0_TILE_AP - 1u) / STAGE0_TILE_AP;
            presieve_stage0<<<s0_blks, 256u, 0, s_prep>>>(
                k, batch, o.n, d_sieve_primes.p, static_cast<unsigned>(sp_host.size()), presieve_max,
                d_s1[s], &d_cnt[s][0]);
            prepare_stage1<<<s1_grid, 64u, 0, s_prep>>>(
                k, o.n, d_s1[s], &d_cnt[s][0], d_s2[s], &d_cnt[s][1]);
            const bool fast_range_s2 = (select_sieve_range_mode(o.n, o.pairs, k, batch, first, slots) == 0);
            if (fast_range_s2) {
                prepare_stage2<true><<<s2_grid, 32u, 0, s_prep>>>(
                    k, o.n, total_roots, first, d_s2[s], &d_cnt[s][1], d_pr[s], &d_cnt[s][2]);
            } else {
                prepare_stage2<false><<<s2_grid, 32u, 0, s_prep>>>(
                    k, o.n, total_roots, first, d_s2[s], &d_cnt[s][1], d_pr[s], &d_cnt[s][2]);
            }
            CUDA(cudaEventRecord(ev_prep_done[s], s_prep));

            CUDA(cudaStreamWaitEvent(s_sieve, ev_prep_done[s], 0));
            launch_sieve_batch(d_pr[s], &d_cnt[s][2], o.n, o.pairs, k, batch, first, slots,
                               factors.p, removed_total.p, sm_count, s_sieve);
            CUDA(cudaMemcpyAsync(&h_found.p[s], &d_cnt[s][2], sizeof(unsigned), cudaMemcpyDeviceToHost, s_sieve));
            if (efficiency.enabled() || !o.quiet) {
                CUDA(cudaMemcpyAsync(&h_removed.p[s], removed_total.p, sizeof(u64), cudaMemcpyDeviceToHost, s_sieve));
            }
            CUDA(cudaEventRecord(ev_sieve_done[s], s_sieve));
            CUDA(cudaGetLastError());

            slot_active[s] = true;
            slot_k[s] = k;
            slot_batch[s] = batch;
        };

        auto retire_slot = [&](int s) {
            if (!slot_active[s]) return;
            CUDA(cudaEventSynchronize(ev_sieve_done[s]));
            const unsigned found = h_found.p[s];
            np += found;
            nk += slot_batch[s];
            state.next_k = slot_k[s] + slot_batch[s];
            ++batches;
            slot_active[s] = false;

            u64 cur_rem = observed_removed;
            const bool has_rem = (efficiency.enabled() || !o.quiet);
            if (has_rem) {
                cur_rem = h_removed.p[s];
                if (cur_rem < initial_removed || cur_rem > slots)
                    throw std::runtime_error("invalid GPU removal count");
            }
            if (efficiency.enabled()) {
                if (cur_rem < observed_removed)
                    throw std::runtime_error("GPU removal count moved backwards");
                const auto status = efficiency.observe(seconds(start), cur_rem - observed_removed);
                observed_removed = cur_rem;
                efficiency_stopped = status.stop;
                efficiency_reason = status.reason;
            }
            report_progress(false, cur_rem, has_rem);
            if (stop_after_batches != 0 && batches >= stop_after_batches) stopped = 1;
        };

        auto gpu_t0 = Clock::now();
        // Prime the 2-slot pipeline: launch slot 0 immediately, then overlap slot 1 with slot 0!
        while (next_launch_k <= klast && !stopped && !efficiency_stopped) {
            // If current slot is active, retire it (its partner slot is executing on GPU while we wait)
            if (slot_active[cur_slot]) {
                retire_slot(cur_slot);
                if (stopped || efficiency_stopped) break;
                if (o.state_every > 0 && seconds(last_saved) >= o.state_every) {
                    // Drain partner slot in FIFO order before taking consistent checkpoint
                    retire_slot(1 - cur_slot);
                    gpu_wall_s += seconds(gpu_t0);
                    snapshot("periodic");
                    gpu_t0 = Clock::now();
                    if (stopped || efficiency_stopped || next_launch_k > klast) break;
                }
            }
            // Note: with efficiency stop or stop_after_batches==1, don't speculatively launch past limit
            if (stop_after_batches != 0 && (batches + (slot_active[1 - cur_slot] ? 1ULL : 0ULL)) >= stop_after_batches) {
                retire_slot(1 - cur_slot);
                break;
            }
            const unsigned batch = static_cast<unsigned>(std::min<u64>(o.batch, klast - next_launch_k + 1ULL));
            launch_slot(cur_slot, next_launch_k, batch);
            next_launch_k += batch;
            cur_slot = 1 - cur_slot;
        }
        // Drain remaining 1-2 in-flight slots in strict FIFO order
        if (slot_active[cur_slot] && slot_active[1 - cur_slot]) {
            if (slot_k[cur_slot] < slot_k[1 - cur_slot]) {
                retire_slot(cur_slot);
                retire_slot(1 - cur_slot);
            } else {
                retire_slot(1 - cur_slot);
                retire_slot(cur_slot);
            }
        } else {
            retire_slot(cur_slot);
            retire_slot(1 - cur_slot);
        }
        gpu_wall_s += seconds(gpu_t0);

        report_progress(true, 0ULL, false);
        if (efficiency_stopped && !stopped) {
            state.pmax = gfnsv_output::sieved_to(state);
            std::cout << "efficiency-stop: " << efficiency_reason
                      << "; completed prefix pmax=" << state.pmax << "\n";
        }
        snapshot(stopped ? "interrupt" : efficiency_stopped ? "efficiency" : "complete");

        for (int s = 0; s < 2; ++s) {
            cudaEventDestroy(ev_prep_done[s]);
            cudaEventDestroy(ev_sieve_done[s]);
        }
        cudaStreamDestroy(s_prep);
        cudaStreamDestroy(s_sieve);

        if (stopped) return interrupted();
        const u64 removed = removed_count(state);
        std::cout << std::fixed << std::setprecision(6)
                  << "done: tested_ap=" << nk << ", primes=" << np << ", roots=" << (np * (1ULL << o.n))
                  << ", removed=" << removed << ", survivors=" << (slots - removed)
                  << ", prepare_s=0.000000, sieve_s=" << gpu_wall_s
                  << ", gpu_wall_s=" << gpu_wall_s << ", checkpoint_s=" << checkpoint_s
                  << ", next_p=" << gfnsv_state::next_p(state) << ", total_s=" << seconds(overall_started) << "\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 1; }
}
