// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed Balanced-Signed 1.0-Conv Montgomery-Fold + Hybrid Mixed-Radix 3-Pass NTT Engine (GPRPS v2.10)
// Primes: P0=943718401 (225*2^22+1, g=7), P1=975175681 (465*2^21+1, g=17), inv(P0) mod P1 = 31
// P0*P1 = 920,291,234,367,406,081, Half = 460,145,617,183,703,040 (< 2^59)
#pragma once
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

// Round 2 orthogonal micro-optimization toggles (for bundling + Leave-One-Out ablation)
#ifndef KBN_OPT_MONT3
#define KBN_OPT_MONT3 1
#endif
#ifndef KBN_OPT_IMNMX
#define KBN_OPT_IMNMX 1
#endif
#ifndef KBN_OPT_LAZY4P
#define KBN_OPT_LAZY4P 1
#endif
#ifndef KBN_OPT_STAGE2_BANK
#define KBN_OPT_STAGE2_BANK 1
#endif
#ifndef KBN_OPT_COL_TW
#define KBN_OPT_COL_TW 1
#endif
#ifndef KBN_OPT_SCALE_ABSORB
#define KBN_OPT_SCALE_ABSORB 1
#endif
#ifndef KBN_OPT_TILE_LB
#define KBN_OPT_TILE_LB 1
#endif
#ifndef KBN_OPT_THREE_DIGIT
#define KBN_OPT_THREE_DIGIT 1
#endif
#ifndef KBN_OPT_CONCURRENT_WTOP
#define KBN_OPT_CONCURRENT_WTOP 1
#endif
#ifndef KBN_OPT_SMALL_QUOT
#define KBN_OPT_SMALL_QUOT 1
#endif
#ifndef KBN_OPT_POW2_SINGLE_PHASE
#define KBN_OPT_POW2_SINGLE_PHASE 1
#endif
#ifndef KBN_OPT_ATOMIC_RESOLVE
#define KBN_OPT_ATOMIC_RESOLVE 0
#endif

namespace fast_redc {
using boost::multiprecision::cpp_int;

inline void ck(cudaError_t e, const char* where = "CUDA") {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

// Fast CPU 2-prime 19-bit lazy-Shoup NTT multiply (0 divq in butterflies/scale/CRT, 0 extra deep copies, up to 79.7M-bit product!)
#define FAST_REDC_HAS_FAST_MUL_CPU 1
inline cpp_int fast_mul_cpu(const cpp_int& a, const cpp_int& b) {
    if (a == 0 || b == 0) return 0;
    const bool neg_a = (a < 0), neg_b = (b < 0);
    cpp_int abs_a_buf, abs_b_buf;
    const cpp_int* pa = &a;
    if (neg_a) { abs_a_buf = -a; pa = &abs_a_buf; }
    const bool sq = (&a == &b);
    const cpp_int* pb = sq ? pa : &b;
    if (!sq && neg_b) { abs_b_buf = -b; pb = &abs_b_buf; }

    const unsigned ba = boost::multiprecision::msb(*pa) + 1;
    const unsigned bb = sq ? ba : (boost::multiprecision::msb(*pb) + 1);
    if (ba < 4096 || bb < 4096) return a * b;
    const bool neg = neg_a ^ neg_b;

    std::vector<uint32_t> la, lb;
    export_bits(*pa, std::back_inserter(la), 19, false);
    if (!sq) export_bits(*pb, std::back_inserter(lb), 19, false);
    const size_t na = la.size(), nb = sq ? na : lb.size();
    // P0 = 943718401 (225*2^22+1, g=7), P1 = 998244353 (119*2^23+1, g=3), inv(P0) mod P1 = 844668317
    // P0*P1 / (2^19-1)^2 = 3,427,213 > 2^21 -> 100% exact for all L <= 2^22!
    constexpr uint32_t P0 = 943718401u, G0 = 7u, P1 = 998244353u, G1 = 3u, INV_P0_P1 = 844668317u;
    constexpr uint32_t INV_P0_P1_S = static_cast<uint32_t>((static_cast<uint64_t>(INV_P0_P1) << 32) / P1);
    if (std::min(na, nb) > 3400000) return a * b;
    size_t L = 1; while (L < na + nb) L <<= 1;
    if (L > (size_t(1) << 22)) return a * b;

    auto pm = [](uint32_t x, uint64_t e, uint32_t p) {
        uint64_t r = 1, v = x % p;
        while (e) { if (e & 1) r = (r * v) % p; v = (v * v) % p; e >>= 1; }
        return static_cast<uint32_t>(r);
    };
    auto shoup_cpu = [](uint32_t x, uint32_t w, uint32_t ws, uint32_t p) -> uint32_t {
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * ws) >> 32);
        return x * w - q * p; // strictly in [0, 2*p) for x < 4*p
    };
    std::vector<uint32_t> ws, wss;
    auto ntt = [&](std::vector<uint32_t>& v, bool inv, uint32_t p, uint32_t g) {
        const size_t n = v.size();
        const uint32_t p2 = 2u * p;
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) std::swap(v[i], v[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            uint32_t wl = pm(g, (p - 1ull) / len, p);
            if (inv) wl = pm(wl, p - 2ull, p);
            const size_t half = len >> 1;
            ws.resize(half); wss.resize(half);
            uint64_t cur = 1;
            for (size_t j = 0; j < half; ++j) {
                const uint32_t w = static_cast<uint32_t>(cur);
                ws[j] = w;
                wss[j] = static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
                cur = (cur * wl) % p;
            }
            for (size_t i = 0; i < n; i += len) {
                uint32_t* vp0 = v.data() + i;
                uint32_t* vp1 = vp0 + half;
                for (size_t j = 0; j < half; ++j) {
                    uint32_t u = vp0[j];
                    if (u >= p2) u -= p2;
                    const uint32_t w = shoup_cpu(vp1[j], ws[j], wss[j], p);
                    vp0[j] = u + w;
                    vp1[j] = u + p2 - w;
                }
            }
        }
        if (inv) {
            const uint32_t inv_n = pm(static_cast<uint32_t>(n), p - 2ull, p);
            const uint32_t inv_ns = static_cast<uint32_t>((static_cast<uint64_t>(inv_n) << 32) / p);
            for (auto& x : v) {
                uint32_t r = shoup_cpu(x, inv_n, inv_ns, p);
                if (r >= p) r -= p;
                x = r;
            }
        } else {
            for (auto& x : v) {
                if (x >= p2) x -= p2;
                if (x >= p) x -= p;
            }
        }
    };

    // 32-bit Montgomery reduction for pointwise multiply (0 divq!)
    auto mont_mul_cpu = [](uint32_t x, uint32_t y, uint32_t p, uint32_t nprime) -> uint32_t {
        const uint64_t t = static_cast<uint64_t>(x) * y;
        const uint32_t m = static_cast<uint32_t>(t) * nprime;
        uint32_t u = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * p) >> 32);
        return (u >= p) ? (u - p) : u;
    };
    constexpr uint32_t NP0 = 943718399u, NP1 = 998244351u;
    constexpr uint32_t R2_0 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P0) * ((1ull << 32) % P0)) % P0);
    constexpr uint32_t R2_1 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P1) * ((1ull << 32) % P1)) % P1);
    const uint32_t invL0_m = static_cast<uint32_t>((static_cast<uint64_t>(pm(static_cast<uint32_t>(L), P0 - 2ull, P0)) * R2_0) % P0);
    const uint32_t invL1_m = static_cast<uint32_t>((static_cast<uint64_t>(pm(static_cast<uint32_t>(L), P1 - 2ull, P1)) * R2_1) % P1);
    (void)invL0_m; (void)invL1_m;

    std::vector<uint32_t> a0(L, 0), a1(L, 0);
    for (size_t i = 0; i < na; ++i) a0[i] = a1[i] = la[i];
    ntt(a0, false, P0, G0); ntt(a1, false, P1, G1);
    if (sq) {
        for (size_t i = 0; i < L; ++i) {
            uint32_t v0 = mont_mul_cpu(a0[i], R2_0, P0, NP0);
            a0[i] = mont_mul_cpu(v0, a0[i], P0, NP0);
            uint32_t v1 = mont_mul_cpu(a1[i], R2_1, P1, NP1);
            a1[i] = mont_mul_cpu(v1, a1[i], P1, NP1);
        }
    } else {
        std::vector<uint32_t> b0(L, 0), b1(L, 0);
        for (size_t i = 0; i < nb; ++i) b0[i] = b1[i] = lb[i];
        ntt(b0, false, P0, G0); ntt(b1, false, P1, G1);
        for (size_t i = 0; i < L; ++i) {
            uint32_t v0 = mont_mul_cpu(a0[i], R2_0, P0, NP0);
            a0[i] = mont_mul_cpu(v0, b0[i], P0, NP0);
            uint32_t v1 = mont_mul_cpu(a1[i], R2_1, P1, NP1);
            a1[i] = mont_mul_cpu(v1, b1[i], P1, NP1);
        }
    }
    ntt(a0, true, P0, G0); ntt(a1, true, P1, G1);
    const size_t out_n = na + nb;
    std::vector<uint32_t> out(out_n + 6, 0);
    uint64_t carry = 0;
    constexpr uint32_t MASK19 = (1u << 19) - 1u;
    for (size_t i = 0; i < out_n; ++i) {
        const uint32_t x0 = a0[i], x1 = a1[i];
        const uint32_t diff = (x1 >= x0) ? (x1 - x0) : (x1 + P1 - x0);
        uint32_t t = shoup_cpu(diff, INV_P0_P1, INV_P0_P1_S, P1);
        if (t >= P1) t -= P1;
        const uint64_t c = static_cast<uint64_t>(x0) + static_cast<uint64_t>(P0) * t;
        const uint64_t lo = (c & MASK19) + (carry & MASK19);
        out[i] = static_cast<uint32_t>(lo & MASK19);
        carry = (c >> 19) + (carry >> 19) + (lo >> 19);
    }
    size_t pos = out_n;
    while (carry) { out[pos++] = static_cast<uint32_t>(carry & MASK19); carry >>= 19; }
    while (pos > 1 && out[pos - 1] == 0) --pos;
    cpp_int r = 0;
    import_bits(r, out.begin(), out.begin() + static_cast<std::ptrdiff_t>(pos), 19, false);
    return neg ? -r : r;
}

namespace fast_detail {
inline uint32_t pow_mod_host(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a % p;
    while (e) {
        if (e & 1) r = (r * x) % p;
        x = (x * x) % p;
        e >>= 1;
    }
    return static_cast<uint32_t>(r);
}
inline uint32_t shoup_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
}
inline uint32_t to_mont_host(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) % p);
}

static constexpr uint32_t kP0 = 943718401u;   // 225 * 2^22 + 1, g = 7
static constexpr uint32_t kP1 = 975175681u;   // 465 * 2^21 + 1, g = 17
static constexpr uint32_t kG0 = 7u;
static constexpr uint32_t kG1 = 17u;
static constexpr uint64_t kP0P1 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1); // 920291234367406081
static constexpr uint64_t kHalfP0P1 = (kP0P1 - 1ull) >> 1;                                  // 460145617183703040

template<int Plane> struct PrimeTraits;

template<> struct PrimeTraits<0> {
    static constexpr uint32_t P = 943718401u;
    static constexpr uint32_t NPRIME = 943718399u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W4 = 30720u,          W4_S = 139810u;
    static constexpr uint32_t W4I = 943687681u,     W4I_S = 4294827485u;
    static constexpr uint32_t W8_1 = 840113271u,    W8_1_S = 3823448838u;
    static constexpr uint32_t W8_3 = 412572973u,    W8_3_S = 1877665439u;
    static constexpr uint32_t W8I_1 = 531145428u,   W8I_1_S = 2417301856u;
    static constexpr uint32_t W8I_3 = 103605130u,   W8I_3_S = 471518457u;
    static constexpr uint32_t W16_1 = 732605208u,   W16_1_S = 3334167698u;
    static constexpr uint32_t W16_3 = 364165651u,   W16_3_S = 1657358338u;
    static constexpr uint32_t W16_5 = 779281113u,   W16_5_S = 3546594928u;
    static constexpr uint32_t W16_7 = 330873266u,   W16_7_S = 1505840995u;
    static constexpr uint32_t W16I_1 = 612845135u,  W16I_1_S = 2789126300u;
    static constexpr uint32_t W16I_3 = 164437288u,  W16I_3_S = 748372367u;
    static constexpr uint32_t W16I_5 = 579552750u,  W16I_5_S = 2637608957u;
    static constexpr uint32_t W16I_7 = 211113193u,  W16I_7_S = 960799597u;
    static constexpr uint32_t INV2 = 471859201u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 504997111u,      K3_S = 2298297960u;
    static constexpr uint32_t C5_M1 = 235929600u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 518128660u,   C5_M2_S = 2358061099u;
    static constexpr uint32_t C5_A = 20655776u,     C5_A_S = 94006731u;
    static constexpr uint32_t C5_B = 243047197u,    C5_B_S = 1106134797u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 420251950u; case 2: return 732605208u; case 3: return 602443520u;
            case 4: return 840113271u; case 5: return 569524618u; case 6: return 364165651u; case 7: return 109517827u;
            case 8: return 30720u; case 9: return 72178320u; case 10: return 779281113u; case 11: return 747090790u;
            case 12: return 412572973u; case 13: return 200828821u; case 14: return 330873266u; case 15: return 31545875u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 1912613317u; case 2: return 3334167698u; case 3: return 2741787394u;
            case 4: return 3823448838u; case 5: return 2591969814u; case 6: return 1657358338u; case 7: return 498427798u;
            case 8: return 139810u; case 9: return 328491553u; case 10: return 3546594928u; case 11: return 3400093191u;
            case 12: return 1877665439u; case 13: return 913994277u; case 14: return 1505840995u; case 15: return 143568782u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 912172526u; case 2: return 612845135u; case 3: return 742889580u;
            case 4: return 531145428u; case 5: return 196627611u; case 6: return 164437288u; case 7: return 871540081u;
            case 8: return 943687681u; case 9: return 834200574u; case 10: return 579552750u; case 11: return 374193783u;
            case 12: return 103605130u; case 13: return 341274881u; case 14: return 211113193u; case 15: return 523466451u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 4151398513u; case 2: return 2789126300u; case 3: return 3380973018u;
            case 4: return 2417301856u; case 5: return 894874104u; case 6: return 748372367u; case 7: return 3966475742u;
            case 8: return 4294827485u; case 9: return 3796539497u; case 10: return 2637608957u; case 11: return 1702997481u;
            case 12: return 471518457u; case 13: return 1553179901u; case 14: return 960799597u; case 15: return 2382353978u;
            default: return 4u;
        }
    }
};

template<> struct PrimeTraits<1> {
    static constexpr uint32_t P = 975175681u;
    static constexpr uint32_t NPRIME = 975175679u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W4 = 258702672u,      W4_S = 1139404455u;
    static constexpr uint32_t W4I = 716473009u,     W4I_S = 3155562840u;
    static constexpr uint32_t W8_1 = 403462385u,    W8_1_S = 1776969814u;
    static constexpr uint32_t W8_3 = 214123361u,    W8_3_S = 943063748u;
    static constexpr uint32_t W8I_1 = 761052320u,   W8I_1_S = 3351903547u;
    static constexpr uint32_t W8I_3 = 571713296u,   W8I_3_S = 2517997481u;
    static constexpr uint32_t W16_1 = 245439088u,   W16_1_S = 1080987638u;
    static constexpr uint32_t W16_3 = 468904544u,   W16_3_S = 2065196785u;
    static constexpr uint32_t W16_5 = 693070545u,   W16_5_S = 3052491343u;
    static constexpr uint32_t W16_7 = 529531012u,   W16_7_S = 2332214003u;
    static constexpr uint32_t W16I_1 = 445644669u,  W16I_1_S = 1962753292u;
    static constexpr uint32_t W16I_3 = 282105136u,  W16I_3_S = 1242475952u;
    static constexpr uint32_t W16I_5 = 506271137u,  W16I_5_S = 2229770510u;
    static constexpr uint32_t W16I_7 = 729736593u,  W16I_7_S = 3213979657u;
    static constexpr uint32_t INV2 = 487587841u,    INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 315414298u,      K3_S = 1389179530u;
    static constexpr uint32_t C5_M1 = 243793920u,   C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 670167092u,   C5_M2_S = 2951617640u;
    static constexpr uint32_t C5_A = 725715240u,    C5_A_S = 3196268408u;
    static constexpr uint32_t C5_B = 115729075u,    C5_B_S = 509705688u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 551465489u; case 2: return 245439088u; case 3: return 737067712u;
            case 4: return 403462385u; case 5: return 275646980u; case 6: return 468904544u; case 7: return 550121146u;
            case 8: return 258702672u; case 9: return 34381921u; case 10: return 693070545u; case 11: return 181205444u;
            case 12: return 214123361u; case 13: return 196560169u; case 14: return 529531012u; case 15: return 587893584u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 2428820043u; case 2: return 1080987638u; case 3: return 3246268113u;
            case 4: return 1776969814u; case 5: return 1214032289u; case 6: return 2065196785u; case 7: return 2422899152u;
            case 8: return 1139404455u; case 9: return 151428331u; case 10: return 3052491343u; case 11: return 798083331u;
            case 12: return 943063748u; case 13: return 865710162u; case 14: return 2332214003u; case 15: return 2589260341u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 387282097u; case 2: return 445644669u; case 3: return 778615512u;
            case 4: return 761052320u; case 5: return 793970237u; case 6: return 282105136u; case 7: return 940793760u;
            case 8: return 716473009u; case 9: return 425054535u; case 10: return 506271137u; case 11: return 699528701u;
            case 12: return 571713296u; case 13: return 238107969u; case 14: return 729736593u; case 15: return 423710192u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 1705706954u; case 2: return 1962753292u; case 3: return 3429257133u;
            case 4: return 3351903547u; case 5: return 3496883964u; case 6: return 1242475952u; case 7: return 4143538964u;
            case 8: return 3155562840u; case 9: return 1872068143u; case 10: return 2229770510u; case 11: return 3080935006u;
            case 12: return 2517997481u; case 13: return 1048699182u; case 14: return 3213979657u; case 15: return 1866147252u;
            default: return 4u;
        }
    }
};

template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
#if KBN_OPT_IMNMX
    const uint32_t s = a + b;
    return min(s, s - 2u * P);
#else
    uint32_t s = a + b; if (s >= 2u * P) s -= 2u * P; return s;
#endif
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
#if KBN_OPT_IMNMX
    const uint32_t d = a - b;
    return min(d, d + 2u * P);
#else
    uint32_t d = a + 2u * P - b; if (d >= 2u * P) d -= 2u * P; return d;
#endif
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub4p(uint32_t a, uint32_t b) {
    return a + 2u * P - b;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul(uint32_t a, uint32_t w, uint32_t ws) {
    return a * w - __umulhi(a, ws) * P;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul2(uint32_t a, uint2 tw) {
    return shoup_mul<P>(a, tw.x, tw.y);
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul_lazy(uint32_t a, uint32_t b) {
#if KBN_OPT_MONT3
    uint64_t t;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(NPRIME));
    asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(t) : "r"(m), "r"(P));
    return static_cast<uint32_t>(t >> 32);
#else
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
#endif
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul(uint32_t a, uint32_t b) {
    uint32_t u = mont_mul_lazy<P, NPRIME>(a, b);
#if KBN_OPT_IMNMX
    return min(u, u - P);
#else
    if (u >= P) u -= P;
    return u;
#endif
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_tw(uint32_t a, uint32_t b) {
#if KBN_OPT_COL_TW
    return mont_mul_lazy<P, NPRIME>(a, b);
#else
    return mont_mul<P, NPRIME>(a, b);
#endif
}

// InputMode: 0=in-place r[], 1=unsigned u32_in[0..active-1], 2=unsigned u32_in[0..len-1], 3=balanced signed i32_in[0..active-1]
template<uint32_t P, int InputMode>
__device__ __forceinline__ uint32_t load_input_elem(
    const uint32_t* __restrict__ u32_in, const uint32_t* __restrict__ r, int idx, int active) {
    if constexpr (InputMode == 1) {
        return (idx < active) ? u32_in[idx] : 0u;
    } else if constexpr (InputMode == 3) {
        if (idx >= active) return 0u;
        const int32_t dv = static_cast<int32_t>(u32_in[idx]);
        return static_cast<uint32_t>(dv + static_cast<int32_t>(P)); // strictly in (0, 2P), 0 branches!
    } else if constexpr (InputMode == 2) {
        return u32_in[idx];
    } else {
        return r[idx];
    }
}

template<typename Tr>
__device__ __forceinline__ void dft2_const(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dif_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    const uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dit_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    const uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}
template<typename Tr, int LazyMode = 0>
__device__ __forceinline__ void dft8_dif_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    const uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_mul<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    const uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_mul<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    const uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_mul<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    const uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    const uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_mul<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    const uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    const uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_mul<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);
    if constexpr (KBN_OPT_LAZY4P && LazyMode > 0) {
        x[0] = (LazyMode == 2) ? (u0 + u1) : add2p<P>(u0, u1);
        x[1] = sub4p<P>(u0, u1);
        x[2] = u2 + u3; x[3] = sub4p<P>(u2, u3);
        x[4] = u4 + u5; x[5] = sub4p<P>(u4, u5);
        x[6] = u6 + u7; x[7] = sub4p<P>(u6, u7);
    } else {
        x[0] = add2p<P>(u0, u1); x[1] = sub2p<P>(u0, u1);
        x[2] = add2p<P>(u2, u3); x[3] = sub2p<P>(u2, u3);
        x[4] = add2p<P>(u4, u5); x[5] = sub2p<P>(u4, u5);
        x[6] = add2p<P>(u6, u7); x[7] = sub2p<P>(u6, u7);
    }
}
template<typename Tr, bool LazyUpper = false>
__device__ __forceinline__ void dft8_dit_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    const uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    const uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    const uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_mul<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    const uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    const uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    const uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_mul<P>(sub4p<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    const uint32_t t5 = shoup_mul<P>(KBN_OPT_LAZY4P ? (u5 + u7) : add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    const uint32_t t7 = shoup_mul<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = add2p<P>(t0, t4);
    if constexpr (KBN_OPT_LAZY4P && LazyUpper) {
        x[4] = sub4p<P>(t0, t4);
        x[1] = t1 + t5; x[5] = sub4p<P>(t1, t5);
        x[2] = t2 + t6; x[6] = sub4p<P>(t2, t6);
        x[3] = t3 + t7; x[7] = sub4p<P>(t3, t7);
    } else {
        x[4] = sub2p<P>(t0, t4);
        x[1] = add2p<P>(t1, t5); x[5] = sub2p<P>(t1, t5);
        x[2] = add2p<P>(t2, t6); x[6] = sub2p<P>(t2, t6);
        x[3] = add2p<P>(t3, t7); x[7] = sub2p<P>(t3, t7);
    }
}
template<typename Tr, bool LazyTail = false>
__device__ __forceinline__ void dft16_dif_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    const uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_mul<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    const uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_mul<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    const uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_mul<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    const uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_mul<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    const uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_mul<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    const uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_mul<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    const uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_mul<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_const<Tr, LazyTail ? 1 : 0>(x);
    dft8_dif_const<Tr, LazyTail ? 2 : 0>(x + 8);
}
template<typename Tr, bool LazyTail = false>
__device__ __forceinline__ void dft16_dif_const_halfzero(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    x[8]  = x[0];
    x[9]  = shoup_mul<P>(x[1], Tr::W16_1, Tr::W16_1_S);
    x[10] = shoup_mul<P>(x[2], Tr::W8_1,  Tr::W8_1_S);
    x[11] = shoup_mul<P>(x[3], Tr::W16_3, Tr::W16_3_S);
    x[12] = shoup_mul<P>(x[4], Tr::W4,    Tr::W4_S);
    x[13] = shoup_mul<P>(x[5], Tr::W16_5, Tr::W16_5_S);
    x[14] = shoup_mul<P>(x[6], Tr::W8_3,  Tr::W8_3_S);
    x[15] = shoup_mul<P>(x[7], Tr::W16_7, Tr::W16_7_S);
    dft8_dif_const<Tr, LazyTail ? 1 : 0>(x);
    dft8_dif_const<Tr, LazyTail ? 2 : 0>(x + 8);
}
template<typename Tr>
__device__ __forceinline__ void dft16_dit_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_const<Tr, false>(x);
    dft8_dit_const<Tr, true>(x + 8);
    const uint32_t b8  = x[8];
    const uint32_t b9  = shoup_mul<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    const uint32_t b10 = shoup_mul<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    const uint32_t b11 = shoup_mul<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    const uint32_t b12 = shoup_mul<P>(x[12], Tr::W4I,    Tr::W4I_S);
    const uint32_t b13 = shoup_mul<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    const uint32_t b14 = shoup_mul<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    const uint32_t b15 = shoup_mul<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    const uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3];
    const uint32_t a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
    x[0] = add2p<P>(a0, b8);  x[8]  = sub2p<P>(a0, b8);
    x[1] = add2p<P>(a1, b9);  x[9]  = sub2p<P>(a1, b9);
    x[2] = add2p<P>(a2, b10); x[10] = sub2p<P>(a2, b10);
    x[3] = add2p<P>(a3, b11); x[11] = sub2p<P>(a3, b11);
    x[4] = add2p<P>(a4, b12); x[12] = sub2p<P>(a4, b12);
    x[5] = add2p<P>(a5, b13); x[13] = sub2p<P>(a5, b13);
    x[6] = add2p<P>(a6, b14); x[14] = sub2p<P>(a6, b14);
    x[7] = add2p<P>(a7, b15); x[15] = sub2p<P>(a7, b15);
}

template<typename Tr>
__device__ __forceinline__ void dft3_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x1, x2), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}
template<typename Tr>
__device__ __forceinline__ void dft3_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2) {
    constexpr uint32_t P = Tr::P;
    const uint32_t s = add2p<P>(x1, x2);
    y0 = add2p<P>(x0, s);
    const uint32_t m1 = sub2p<P>(x0, shoup_mul<P>(s, Tr::INV2, Tr::INV2_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(x2, x1), Tr::K3, Tr::K3_S);
    y1 = add2p<P>(m1, m2); y2 = sub2p<P>(m1, m2);
}
template<typename Tr>
__device__ __forceinline__ void dft5_fwd_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}
template<typename Tr>
__device__ __forceinline__ void dft5_inv_apply(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t x4,
                                               uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3, uint32_t& y4) {
    constexpr uint32_t P = Tr::P;
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    y1 = add2p<P>(p1, s1); y2 = add2p<P>(p2, s2);
    y3 = sub2p<P>(p2, s2); y4 = sub2p<P>(p1, s1);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_scaled_mont(uint32_t x[16], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0]  = mont_mul_lazy<P, NP>(x[0],  s);  x[8]  = mont_mul_lazy<P, NP>(x[8],  s1);
    x[4]  = mont_mul_lazy<P, NP>(x[4],  s2); x[12] = mont_mul_lazy<P, NP>(x[12], s3);
    x[2]  = mont_mul_lazy<P, NP>(x[2],  mont_tw<P, NP>(s,  u4));
    x[10] = mont_mul_lazy<P, NP>(x[10], mont_tw<P, NP>(s1, u4));
    x[6]  = mont_mul_lazy<P, NP>(x[6],  mont_tw<P, NP>(s2, u4));
    x[14] = mont_mul_lazy<P, NP>(x[14], mont_tw<P, NP>(s3, u4));
    const uint32_t u8 = mont_tw<P, NP>(u4, u4);
    x[1]  = mont_mul_lazy<P, NP>(x[1],  mont_tw<P, NP>(s,  u8));
    x[9]  = mont_mul_lazy<P, NP>(x[9],  mont_tw<P, NP>(s1, u8));
    x[5]  = mont_mul_lazy<P, NP>(x[5],  mont_tw<P, NP>(s2, u8));
    x[13] = mont_mul_lazy<P, NP>(x[13], mont_tw<P, NP>(s3, u8));
    const uint32_t u12 = mont_tw<P, NP>(u8, u4);
    x[3]  = mont_mul_lazy<P, NP>(x[3],  mont_tw<P, NP>(s,  u12));
    x[11] = mont_mul_lazy<P, NP>(x[11], mont_tw<P, NP>(s1, u12));
    x[7]  = mont_mul_lazy<P, NP>(x[7],  mont_tw<P, NP>(s2, u12));
    x[15] = mont_mul_lazy<P, NP>(x[15], mont_tw<P, NP>(s3, u12));
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_scaled_mont(uint32_t x[8], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0] = mont_mul_lazy<P, NP>(x[0], s);  x[4] = mont_mul_lazy<P, NP>(x[4], s1);
    x[2] = mont_mul_lazy<P, NP>(x[2], s2); x[6] = mont_mul_lazy<P, NP>(x[6], s3);
    x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(s,  u4));
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_tw<P, NP>(s1, u4));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(s2, u4));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_tw<P, NP>(s3, u4));
}
template<typename Tr>
__device__ __forceinline__ void apply_r4_scaled_mont(uint32_t x[4], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1);
    x[0] = mont_mul_lazy<P, NP>(x[0], s);
    x[2] = mont_mul_lazy<P, NP>(x[2], mont_tw<P, NP>(s, u1));
    x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(s, u2));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(s, u3));
}
template<typename Tr>
__device__ __forceinline__ void apply_r16_twiddles_1root(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    x[8] = mont_mul_lazy<P, NP>(x[8], w1); x[4] = mont_mul_lazy<P, NP>(x[4], w2);
    x[12] = mont_mul_lazy<P, NP>(x[12], w3); x[2] = mont_mul_lazy<P, NP>(x[2], w4);
    uint32_t a = mont_tw<P, NP>(w4, w1), b = mont_tw<P, NP>(w4, w2), c = mont_tw<P, NP>(w4, w3);
    const uint32_t w8 = mont_tw<P, NP>(w4, w4);
    x[10] = mont_mul_lazy<P, NP>(x[10], a); x[6] = mont_mul_lazy<P, NP>(x[6], b);
    x[14] = mont_mul_lazy<P, NP>(x[14], c); x[1] = mont_mul_lazy<P, NP>(x[1], w8);
    a = mont_tw<P, NP>(w8, w1); b = mont_tw<P, NP>(w8, w2); c = mont_tw<P, NP>(w8, w3);
    const uint32_t w12 = mont_tw<P, NP>(w8, w4);
    x[9] = mont_mul_lazy<P, NP>(x[9], a); x[5] = mont_mul_lazy<P, NP>(x[5], b);
    x[13] = mont_mul_lazy<P, NP>(x[13], c); x[3] = mont_mul_lazy<P, NP>(x[3], w12);
    a = mont_tw<P, NP>(w12, w1); b = mont_tw<P, NP>(w12, w2); c = mont_tw<P, NP>(w12, w3);
    x[11] = mont_mul_lazy<P, NP>(x[11], a); x[7] = mont_mul_lazy<P, NP>(x[7], b);
    x[15] = mont_mul_lazy<P, NP>(x[15], c);
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_twiddles_1root(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    x[4] = mont_mul_lazy<P, NP>(x[4], w1); x[2] = mont_mul_lazy<P, NP>(x[2], w2);
    x[6] = mont_mul_lazy<P, NP>(x[6], w3); x[1] = mont_mul_lazy<P, NP>(x[1], w4);
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_tw<P, NP>(w4, w1));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_tw<P, NP>(w4, w2));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_tw<P, NP>(w4, w3));
}
template<typename Tr>
__device__ __forceinline__ void apply_r4_twiddles_1root(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w1); x[1] = mont_mul_lazy<P, NP>(x[1], w2);
    x[3] = mont_mul_lazy<P, NP>(x[3], w3);
}

// ==================== SINGLE-STAGE OUTER KERNELS ====================
template<typename Tr, int InputMode>
__device__ __forceinline__ void radix3_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2;
    if constexpr (InputMode == 1 || InputMode == 3) {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + n2, active);
        x2 = 0u;
    } else {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + n2, active);
        x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * n2, active);
    }
    uint32_t y0, y1, y2;
    dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    r[j] = y0; r[j + n2] = mont_mul_lazy<P, NP>(y1, w1); r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
}

template<int InputMode>
__global__ void ntt_radix3_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix3_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, n2, active);
    else                 radix3_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, n2, active);
}

template<typename Tr>
__device__ __forceinline__ void radix3_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    const uint32_t u0 = r[j], u1 = mont_mul_lazy<P, NP>(r[j + n2], w1), u2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    uint32_t y0, y1, y2;
    dft3_inv_apply<Tr>(u0, u1, u2, y0, y1, y2);
    r[j] = y0; r[j + n2] = y1; r[j + 2 * n2] = y2;
}

__global__ void ntt_radix3_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix3_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix3_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix6_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int U, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    uint32_t x0, x1, x2, x3, x4, x5;
    if constexpr (InputMode == 1 || InputMode == 3) {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + U, active);
        x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * U, active);
        x3 = 0u; x4 = 0u; x5 = 0u;
    } else {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + U, active);
        x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * U, active);
        x3 = load_input_elem<P, InputMode>(u32_in, r, j + 3 * U, active);
        x4 = load_input_elem<P, InputMode>(u32_in, r, j + 4 * U, active);
        x5 = load_input_elem<P, InputMode>(u32_in, r, j + 5 * U, active);
    }
    uint32_t a0, a1, a2, b0, b1, b2;
    dft3_fwd_apply<Tr>(x0, x2, x4, a0, a1, a2);
    dft3_fwd_apply<Tr>(x1, x3, x5, b0, b1, b2);
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_tw<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_tw<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_tw<P, NP>(wb1, wb1);
    a1 = mont_mul_lazy<P, NP>(a1, wa1); a2 = mont_mul_lazy<P, NP>(a2, wa2);
    b1 = mont_mul_lazy<P, NP>(b1, wb1); b2 = mont_mul_lazy<P, NP>(b2, wb2);
    r[j] = add2p<P>(a0, b0);         r[j + U]     = mont_mul_lazy<P, NP>(sub2p<P>(a0, b0), w2s);
    r[j + 2 * U] = add2p<P>(a1, b1); r[j + 3 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a1, b1), w2s);
    r[j + 4 * U] = add2p<P>(a2, b2); r[j + 5 * U] = mont_mul_lazy<P, NP>(sub2p<P>(a2, b2), w2s);
}

template<int InputMode>
__global__ void ntt_radix6_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U, int active) {
    if (blockIdx.y == 0) radix6_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, U, active);
    else                 radix6_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, U, active);
}

template<typename Tr>
__device__ __forceinline__ void radix6_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int U) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= U) return;
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_tw<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_tw<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_tw<P, NP>(wb1, wb1);
    const uint32_t u0 = r[j],         v0 = mont_mul_lazy<P, NP>(r[j + U],     w2s);
    const uint32_t u1 = r[j + 2 * U], v1 = mont_mul_lazy<P, NP>(r[j + 3 * U], w2s);
    const uint32_t u2 = r[j + 4 * U], v2 = mont_mul_lazy<P, NP>(r[j + 5 * U], w2s);
    const uint32_t a0 = add2p<P>(u0, v0), b0 = sub2p<P>(u0, v0);
    const uint32_t a1 = mont_mul_lazy<P, NP>(add2p<P>(u1, v1), wa1), b1 = mont_mul_lazy<P, NP>(sub2p<P>(u1, v1), wb1);
    const uint32_t a2 = mont_mul_lazy<P, NP>(add2p<P>(u2, v2), wa2), b2 = mont_mul_lazy<P, NP>(sub2p<P>(u2, v2), wb2);
    uint32_t x0, x1, x2, x3, x4, x5;
    dft3_inv_apply<Tr>(a0, a1, a2, x0, x2, x4);
    dft3_inv_apply<Tr>(b0, b1, b2, x1, x3, x5);
    r[j] = x0; r[j + U] = x1; r[j + 2 * U] = x2; r[j + 3 * U] = x3; r[j + 4 * U] = x4; r[j + 5 * U] = x5;
}

__global__ void ntt_radix6_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int U) {
    if (blockIdx.y == 0) radix6_dit_plane<PrimeTraits<0>>(r0, w0, U);
    else                 radix6_dit_plane<PrimeTraits<1>>(r1, w1, U);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix5_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2, x3, x4;
    if constexpr (InputMode == 1 || InputMode == 3) {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + n2, active);
        x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * n2, active);
        x3 = 0u; x4 = 0u;
    } else {
        x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
        x1 = load_input_elem<P, InputMode>(u32_in, r, j + n2, active);
        x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * n2, active);
        x3 = load_input_elem<P, InputMode>(u32_in, r, j + 3 * n2, active);
        x4 = load_input_elem<P, InputMode>(u32_in, r, j + 4 * n2, active);
    }
    uint32_t y0, y1, y2, y3, y4;
    dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    const uint32_t w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    r[j] = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(y1, w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(y2, w2);
    r[j + 3 * n2] = mont_mul_lazy<P, NP>(y3, w3);
    r[j + 4 * n2] = mont_mul_lazy<P, NP>(y4, w4);
}

template<int InputMode>
__global__ void ntt_radix5_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2, int active) {
    if (blockIdx.y == 0) radix5_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, n2, active);
    else                 radix5_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, n2, active);
}

template<typename Tr>
__device__ __forceinline__ void radix5_dit_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ w_tab, int n2) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_tw<P, NP>(w1, w1);
    const uint32_t w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
    const uint32_t x0 = r[j];
    const uint32_t x1 = mont_mul_lazy<P, NP>(r[j + n2], w1), x2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    const uint32_t x3 = mont_mul_lazy<P, NP>(r[j + 3 * n2], w3), x4 = mont_mul_lazy<P, NP>(r[j + 4 * n2], w4);
    uint32_t y0, y1, y2, y3, y4;
    dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
    r[j] = y0; r[j + n2] = y1; r[j + 2 * n2] = y2; r[j + 3 * n2] = y3; r[j + 4 * n2] = y4;
}

__global__ void ntt_radix5_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int n2) {
    if (blockIdx.y == 0) radix5_dit_plane<PrimeTraits<0>>(r0, w0, n2);
    else                 radix5_dit_plane<PrimeTraits<1>>(r1, w1, n2);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix16_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    if constexpr (InputMode == 1 || InputMode == 3) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + t * unit, active);
        dft16_dif_const_halfzero<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + t * unit, active);
        dft16_dif_const<Tr>(x);
    }
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 3) void ntt_radix16_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix16_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix16_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix16_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 4)) + j;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 3) void ntt_radix16_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix16_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix16_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix8_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    if constexpr (InputMode == 1 || InputMode == 3) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) x[t] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + t * unit, active);
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + t * unit, active);
    }
    dft8_dif_const<Tr>(x);
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 4) void ntt_radix8_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix8_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix8_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix8_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 3)) + j;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft8_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

__global__ __launch_bounds__(256, 4) void ntt_radix8_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix8_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix8_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix4_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4];
    if constexpr (InputMode == 1 || InputMode == 3) {
        x[0] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos, active);
        x[1] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + unit, active);
        x[2] = x[3] = 0u;
    } else {
        x[0] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos, active);
        x[1] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + unit, active);
        x[2] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + 2 * unit, active);
        x[3] = load_input_elem<Tr::P, InputMode>(u32_in, a, pos + 3 * unit, active);
    }
    dft4_dif_const<Tr>(x);
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}

template<int InputMode>
__global__ void ntt_radix4_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix4_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix4_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix4_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 2)) + j;
    uint32_t x[4] = {a[pos], a[pos + unit], a[pos + 2 * unit], a[pos + 3 * unit]};
    apply_r4_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    dft4_dit_const<Tr>(x);
    a[pos] = x[0]; a[pos + unit] = x[1]; a[pos + 2 * unit] = x[2]; a[pos + 3 * unit] = x[3];
}

__global__ void ntt_radix4_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix4_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix4_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

template<typename Tr, int InputMode>
__device__ __forceinline__ void radix2_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ a,
    const uint32_t* __restrict__ w_tab, int unit_log, int groups, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t w = __ldg(&w_tab[j]);
    if constexpr (InputMode == 1 || InputMode == 3) {
        const uint32_t u = load_input_elem<P, InputMode>(u32_in, a, pos, active);
        a[pos] = u; a[pos + unit] = mont_mul_lazy<P, NP>(u, w);
    } else {
        const uint32_t u = load_input_elem<P, InputMode>(u32_in, a, pos, active);
        const uint32_t v = load_input_elem<P, InputMode>(u32_in, a, pos + unit, active);
        a[pos] = add2p<P>(u, v); a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
    }
}

template<int InputMode>
__global__ void ntt_radix2_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups, int active) {
    if (blockIdx.y == 0) radix2_dif_plane<PrimeTraits<0>, InputMode>(u32_in, r0, w0, unit_log, groups, active);
    else                 radix2_dif_plane<PrimeTraits<1>, InputMode>(u32_in, r1, w1, unit_log, groups, active);
}

template<typename Tr>
__device__ __forceinline__ void radix2_dit_plane(
    uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab, int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + 1)) + j;
    const uint32_t u = a[pos], v = mont_mul_lazy<P, NP>(a[pos + unit], __ldg(&w_tab[j]));
    a[pos] = add2p<P>(u, v); a[pos + unit] = sub2p<P>(u, v);
}

__global__ void ntt_radix2_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1, int unit_log, int groups) {
    if (blockIdx.y == 0) radix2_dit_plane<PrimeTraits<0>>(r0, w0, unit_log, groups);
    else                 radix2_dit_plane<PrimeTraits<1>>(r1, w1, unit_log, groups);
}

// ==================== 3-PASS FUSED MIXED-RADIX TOP-GROUP NTT (G in 1..9, C in {8, 16, 32}) ====================
__device__ __forceinline__ int bitrev4_fast(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}
__device__ __forceinline__ int bitrev5_fast(int v) {
    return ((v & 1) << 4) | ((v & 2) << 2) | (v & 4) | ((v & 8) >> 2) | ((v & 16) >> 4);
}
template<int C>
__device__ __forceinline__ int top_phys_row(int r) {
    if constexpr (C == 32) return r;
    else if constexpr (C == 16) return r ^ ((r >> 4) & 1);
    else return r ^ ((r >> 4) & 3); // C == 8
}

// Multiply x[0..15] at slots rho = 16*tt + i by scale_b0 * w1^ntt_freq(rho, 2^G) (G in 5..9)
template<typename Tr, int G>
__device__ __forceinline__ void apply_top_col_tw_1root(uint32_t x[16], uint32_t w1, int tt, uint32_t scale_b0) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    const uint32_t w2  = mont_tw<P, NP>(w1, w1);
    const uint32_t w4  = mont_tw<P, NP>(w2, w2);
    const uint32_t w8  = mont_tw<P, NP>(w4, w4);
    const uint32_t w16 = mont_tw<P, NP>(w8, w8);

    if constexpr (G == 9) {
        const uint32_t w32 = mont_tw<P, NP>(w16, w16);
        const int f0 = bitrev5_fast(tt);
        uint32_t b0 = scale_b0;
        if (f0 & 1)  b0 = mont_tw<P, NP>(b0, w1);
        if (f0 & 2)  b0 = mont_tw<P, NP>(b0, w2);
        if (f0 & 4)  b0 = mont_tw<P, NP>(b0, w4);
        if (f0 & 8)  b0 = mont_tw<P, NP>(b0, w8);
        if (f0 & 16) b0 = mont_tw<P, NP>(b0, w16);
        apply_r16_scaled_mont<Tr>(x, b0, w32);
        return;
    }

    constexpr int N_SUB = 16 / RL;
    const int f0 = bitrev4_fast(tt * N_SUB);
    uint32_t b0 = scale_b0;
    if (f0 & 1) b0 = mont_tw<P, NP>(b0, w1);
#if KBN_OPT_COL_TW
    if constexpr (G >= 6) { if (f0 & 2) b0 = mont_tw<P, NP>(b0, w2); }
    if constexpr (G >= 7) { if (f0 & 4) b0 = mont_tw<P, NP>(b0, w4); }
    if constexpr (G >= 8) { if (f0 & 8) b0 = mont_tw<P, NP>(b0, w8); }
#else
    if (f0 & 2) b0 = mont_tw<P, NP>(b0, w2);
    if (f0 & 4) b0 = mont_tw<P, NP>(b0, w4);
    if (f0 & 8) b0 = mont_tw<P, NP>(b0, w8);
#endif

    if constexpr (G == 8) {
        apply_r16_scaled_mont<Tr>(x, b0, w16);
    } else if constexpr (G == 7) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        apply_r8_scaled_mont<Tr>(x,     b0, w16);
        apply_r8_scaled_mont<Tr>(x + 8, b1, w16);
    } else if constexpr (G == 6) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        const uint32_t b2 = mont_tw<P, NP>(b0, w4);
        const uint32_t b3 = mont_tw<P, NP>(b1, w4);
        const uint32_t u1 = w16, u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bk = bs[k];
            x[4*k+0] = mont_mul_lazy<P, NP>(x[4*k+0], bk);
            x[4*k+2] = mont_mul_lazy<P, NP>(x[4*k+2], mont_tw<P, NP>(bk, u1));
            x[4*k+1] = mont_mul_lazy<P, NP>(x[4*k+1], mont_tw<P, NP>(bk, u2));
            x[4*k+3] = mont_mul_lazy<P, NP>(x[4*k+3], mont_tw<P, NP>(bk, u3));
        }
    } else if constexpr (G == 5) {
        const uint32_t b1 = mont_tw<P, NP>(b0, w8);
        const uint32_t b2 = mont_tw<P, NP>(b0, w4);
        const uint32_t b3 = mont_tw<P, NP>(b1, w4);
        const uint32_t b4 = mont_tw<P, NP>(b0, w2);
        const uint32_t b5 = mont_tw<P, NP>(b1, w2);
        const uint32_t b6 = mont_tw<P, NP>(b2, w2);
        const uint32_t b7 = mont_tw<P, NP>(b3, w2);
        const uint32_t bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t bk = bs[k];
            x[2*k+0] = mont_mul_lazy<P, NP>(x[2*k+0], bk);
            x[2*k+1] = mont_mul_lazy<P, NP>(x[2*k+1], mont_tw<P, NP>(bk, w16));
        }
    }
}

template<int G, int R, int C>
constexpr int top_fused_threads() {
    constexpr int rl = (G >= 4) ? (1 << (G > 4 ? (G - 4) : 0)) : 1;
    return rl * C * R;
}

template<int G, int R, int C>
constexpr int top_fused_min_blocks() {
    constexpr int th = top_fused_threads<G, R, C>();
    constexpr int smem = (G <= 4 && R == 1) ? 0 : (R * (1 << G) * C * 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int tgt_th = (R == 1) ? 768 : 512;
#else
    constexpr int tgt_th = (R == 1) ? 1024 : 576;
#endif
    constexpr int by_th = tgt_th / th;
    constexpr int by_smem = (smem == 0) ? 16 : (98304 / smem);
    constexpr int m1 = (by_th < by_smem) ? by_th : by_smem;
    constexpr int m2 = (m1 < 16) ? m1 : 16;
    return (smem >= 40960) ? 1 : ((m2 < 1) ? 1 : m2);
}

// Small G in {1, 2, 3} with R in {3, 5}, C = 32 (eliminates 5-pass fallback on L=20K, 40K, 49K, 82K!)
template<typename Tr, int G, int R, int InputMode>
__device__ __forceinline__ void top_fused_smallG_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint32_t* __restrict__ col_w1, int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int c = tid & 31, wid = tid >> 5;
    const int col = (blockIdx.x << 5) + c;
    const int pm = Q << tile_log;
    const uint32_t rc = __ldg(&rad_col[col]);
    for (int row = wid; row < Q; row += R) {
        const int j = (row << tile_log) + col;
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
        if constexpr (R == 3) {
            uint32_t x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
            uint32_t x1 = load_input_elem<P, InputMode>(u32_in, r, j + pm, active);
            uint32_t x2 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
            uint32_t y0, y1, y2;
            dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
            const uint32_t w2 = mont_tw<P, NP>(w1, w1);
            smt[row * 32 + c] = y0;
            smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
            smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
        } else {
            uint32_t x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
            uint32_t x1 = load_input_elem<P, InputMode>(u32_in, r, j + pm, active);
            uint32_t x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
            uint32_t x3 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 3 * pm, active);
            uint32_t x4 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 4 * pm, active);
            uint32_t y0, y1, y2, y3, y4;
            dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
            const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
            smt[row * 32 + c] = y0;
            smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
            smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
            smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
        }
    }
    __syncthreads();
    const int sl = wid;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = sm_sl[i * 32 + c];
    const uint32_t cw = __ldg(&col_w1[col]);
    if constexpr (G == 3) {
        dft8_dif_const<Tr>(x);
        apply_r8_twiddles_1root<Tr>(x, cw);
    } else if constexpr (G == 2) {
        dft4_dif_const<Tr>(x);
        apply_r4_twiddles_1root<Tr>(x, cw);
    } else {
        dft2_const<Tr>(x);
        x[1] = mont_mul_lazy<P, NP>(x[1], cw);
    }
    #pragma unroll
    for (int i = 0; i < Q; ++i) r_sl[(i << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R, bool Scaled>
__device__ __forceinline__ void top_fused_smallG_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint32_t* __restrict__ col_w1i, uint32_t scale_b0, int tile_log, int out_limit, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int c = tid & 31, wid = tid >> 5;
    const int col = (blockIdx.x << 5) + c;
    const int pm = Q << tile_log;
    const int sl = wid;
    uint32_t* sm_sl = smt + sl * SHW;
    const uint32_t* r_sl = r + sl * pm;
    uint32_t x[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) x[i] = r_sl[(i << tile_log) + col];
    const uint32_t cw = __ldg(&col_w1i[col]);
    if constexpr (G == 3) {
        if constexpr (Scaled) apply_r8_scaled_mont<Tr>(x, scale_b0, cw);
        else apply_r8_twiddles_1root<Tr>(x, cw);
        dft8_dit_const<Tr>(x);
    } else if constexpr (G == 2) {
        if constexpr (Scaled) apply_r4_scaled_mont<Tr>(x, scale_b0, cw);
        else apply_r4_twiddles_1root<Tr>(x, cw);
        dft4_dit_const<Tr>(x);
    } else {
        if constexpr (Scaled) {
            x[0] = mont_mul_lazy<P, NP>(x[0], scale_b0);
            x[1] = mont_mul_lazy<P, NP>(x[1], mont_tw<P, NP>(scale_b0, cw));
        } else {
            x[1] = mont_mul_lazy<P, NP>(x[1], cw);
        }
        dft2_const<Tr>(x);
    }
    #pragma unroll
    for (int i = 0; i < Q; ++i) sm_sl[i * 32 + c] = x[i];
    __syncthreads();
    const uint32_t rc = __ldg(&rad_coli[col]);
    for (int row = wid; row < Q; row += R) {
        const int j = (row << tile_log) + col;
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
        if constexpr (R == 3) {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1);
            const uint32_t x0 = smt[row * 32 + c];
            const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + c], w1);
            const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + c], w2);
            uint32_t y0, y1, y2;
            dft3_inv_apply<Tr>(x0, x1, x2, y0, y1, y2);
            if (j < out_limit) r[j] = y0;
            if (j + pm < out_limit) r[j + pm] = y1;
            if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
        } else {
            const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
            const uint32_t x0 = smt[row * 32 + c];
            const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + c], w1);
            const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + c], w2);
            const uint32_t x3 = mont_mul_lazy<P, NP>(smt[3 * SHW + row * 32 + c], w3);
            const uint32_t x4 = mont_mul_lazy<P, NP>(smt[4 * SHW + row * 32 + c], w4);
            uint32_t y0, y1, y2, y3, y4;
            dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
            if (j < out_limit) r[j] = y0;
            if (j + pm < out_limit) r[j + pm] = y1;
            if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
            if (j + 3 * pm < out_limit) r[j + 3 * pm] = y3;
            if (j + 4 * pm < out_limit) r[j + 4 * pm] = y4;
        }
    }
}

template<typename Tr, int G, int R, int C, int InputMode>
__device__ __forceinline__ void top_fused_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    if constexpr (G <= 3) {
        top_fused_smallG_dif_plane<Tr, G, R, InputMode>(u32_in, r, rad_col, rad_row, col_w1, tile_log, active, smt);
        return;
    }
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << C_SHIFT;
    const int pm = Q << tile_log;

    if constexpr (R > 1) {
        const int c = tid & (C - 1), r_gid = tid >> C_SHIFT, r_stride = R * RL;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        for (int row = r_gid; row < Q; row += r_stride) {
            const int j = (row << tile_log) + col;
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
            const int pr = top_phys_row<C>(row);
            if constexpr (R == 3) {
                uint32_t x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
                uint32_t x1 = load_input_elem<P, InputMode>(u32_in, r, j + pm, active);
                uint32_t x2 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
                uint32_t y0, y1, y2;
                dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                smt[pr * C + c] = y0;
                smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
                uint32_t x1 = load_input_elem<P, InputMode>(u32_in, r, j + pm, active);
                uint32_t x2 = load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
                uint32_t x3 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 3 * pm, active);
                uint32_t x4 = (InputMode == 1 || InputMode == 3) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 4 * pm, active);
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                smt[pr * C + c] = y0;
                smt[SHW + pr * C + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + pr * C + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(i) * C + c];
            dft16_dif_const<Tr>(x);
        } else if constexpr (InputMode == 1 || InputMode == 3) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = load_input_elem<P, InputMode>(u32_in, r, (i << tile_log) + col, active);
            dft16_dif_const_halfzero<Tr>(x);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = load_input_elem<P, InputMode>(u32_in, r, (i << tile_log) + col, active);
            dft16_dif_const<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
    } else {
        // G in {5, 6, 7, 8, 9}: Stage 0 (radix-16 down column) -> smem -> Stage 1
        if constexpr (R > 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) x[k] = sm_sl[top_phys_row<C>(tt + k * RL) * C + c];
            dft16_dif_const<Tr, true>(x);
        } else if constexpr (InputMode == 1 || InputMode == 3) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = load_input_elem<P, InputMode>(u32_in, r, ((tt + k * RL) << tile_log) + col, active);
            dft16_dif_const_halfzero<Tr, true>(x);
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) x[k] = load_input_elem<P, InputMode>(u32_in, r, ((tt + k * RL) << tile_log) + col, active);
            dft16_dif_const<Tr, true>(x);
        }
        if constexpr (R > 1) __syncthreads();
        sm_sl[top_phys_row<C>(tt) * C + c] = x[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
        }
        __syncthreads();

        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = sm_sl[top_phys_row<C>(rbase + i) * C + c];
        if constexpr (G == 9) {
            // C == 16: tid and tid^16 are in the SAME warp with identical col c and consecutive tt (2b, 2b+1)!
            const int p = tt & 1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                if (p == 0) {
                    x[i] = add2p<P>(x[i], other);
                } else {
                    x[i] = (i == 0) ? sub2p<P>(other, x[0]) : shoup_mul<P>(sub4p<P>(other, x[i]), Tr::w32(i), Tr::w32_s(i));
                }
            }
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 16) {
            dft16_dif_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dif_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1[col]), tt, Tr::R_MONT);
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
    }
}

template<typename Tr, int G, int R, int C, bool Scaled>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    uint32_t scale_b0, int tile_log, int out_limit, uint32_t* __restrict__ smt) {
    if constexpr (G <= 3) {
        top_fused_smallG_dit_plane<Tr, G, R, Scaled>(r, rad_coli, rad_rowi, col_w1i, scale_b0, tile_log, out_limit, smt);
        return;
    }
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * C, SHW = Q * C;
    constexpr int C_SHIFT = (C == 32) ? 5 : ((C == 16) ? 4 : 3);
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << C_SHIFT;
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & (C - 1), tt = t >> C_SHIFT;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        if constexpr (Scaled) apply_r16_scaled_mont<Tr>(x, scale_b0, __ldg(&col_w1i[col]));
        else apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int idx = (i << tile_log) + col;
                if (idx < out_limit) r[idx] = x[i];
            }
            return;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(i) * C + c] = x[i];
        }
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1i[col]), tt, Scaled ? scale_b0 : Tr::R_MONT);
        if constexpr (G == 9) {
            dft16_dit_const<Tr>(x);
            const int p = tt & 1;
            if (p == 1) {
                #pragma unroll
                for (int i = 1; i < 16; ++i) x[i] = shoup_mul<P>(x[i], Tr::w32i(i), Tr::w32i_s(i));
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                x[i] = (p == 0) ? add2p<P>(x[i], other) : sub2p<P>(other, x[i]);
            }
        } else if constexpr (RL == 16) {
            dft16_dit_const<Tr>(x);
        } else if constexpr (RL == 8) {
            dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
        } else if constexpr (RL == 4) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) dft4_dit_const<Tr>(x + 4 * k);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dft2_const<Tr>(x + 2 * k);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sm_sl[top_phys_row<C>(rbase + i) * C + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[top_phys_row<C>(tt) * C + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            x[k] = shoup_mul2<P>(sm_sl[top_phys_row<C>(tt + k * RL) * C + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        }
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int idx = ((tt + k * RL) << tile_log) + col;
                if (idx < out_limit) r[idx] = x[k];
            }
            return;
        } else {
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm_sl[top_phys_row<C>(tt + k * RL) * C + c] = x[k];
        }
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = tid & (C - 1), r_gid = tid >> C_SHIFT, r_stride = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        for (int row = r_gid; row < Q; row += r_stride) {
            const int j = (row << tile_log) + col2;
            const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_rowi[row]));
            const int pr = top_phys_row<C>(row);
            if constexpr (R == 3) {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1);
                const uint32_t x0 = smt[pr * C + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + pr * C + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + pr * C + cc], w2);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(x0, x1, x2, y0, y1, y2);
                if (j < out_limit) r[j] = y0;
                if (j + pm < out_limit) r[j + pm] = y1;
                if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
            } else {
                const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
                const uint32_t x0 = smt[pr * C + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + pr * C + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + pr * C + cc], w2);
                const uint32_t x3 = mont_mul_lazy<P, NP>(smt[3 * SHW + pr * C + cc], w3);
                const uint32_t x4 = mont_mul_lazy<P, NP>(smt[4 * SHW + pr * C + cc], w4);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                if (j < out_limit) r[j] = y0;
                if (j + pm < out_limit) r[j + pm] = y1;
                if (j + 2 * pm < out_limit) r[j + 2 * pm] = y2;
                if (j + 3 * pm < out_limit) r[j + 3 * pm] = y3;
                if (j + 4 * pm < out_limit) r[j + 4 * pm] = y4;
            }
        }
    }
}

template<int G, int R, int C, int InputMode>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt_top_fused_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1,
    int tile_log, int active) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0) top_fused_smallG_dif_plane<PrimeTraits<0>, G, R, InputMode>(u32_in, r0, rc0, rr0, cw0, tile_log, active, smt);
        else                 top_fused_smallG_dif_plane<PrimeTraits<1>, G, R, InputMode>(u32_in, r1, rc1, rr1, cw1, tile_log, active, smt);
    } else {
        if (blockIdx.y == 0) top_fused_dif_plane<PrimeTraits<0>, G, R, C, InputMode>(u32_in, r0, rc0, rr0, tq0, cw0, tile_log, active, smt);
        else                 top_fused_dif_plane<PrimeTraits<1>, G, R, C, InputMode>(u32_in, r1, rc1, rr1, tq1, cw1, tile_log, active, smt);
    }
}

template<int G, int R, int C, bool Scaled>
__global__ __launch_bounds__(top_fused_threads<G, R, C>(), top_fused_min_blocks<G, R, C>())
void ntt_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    uint32_t scale_b0_0, uint32_t scale_b0_1, int tile_log, int out_limit) {
    __shared__ uint32_t smt[(G <= 4 && R == 1) ? 1 : (R * (1 << G) * C)];
    if constexpr (G <= 3) {
        if (blockIdx.y == 0) top_fused_smallG_dit_plane<PrimeTraits<0>, G, R, Scaled>(r0, rci0, rri0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else                 top_fused_smallG_dit_plane<PrimeTraits<1>, G, R, Scaled>(r1, rci1, rri1, cwi1, scale_b0_1, tile_log, out_limit, smt);
    } else {
        if (blockIdx.y == 0) top_fused_dit_plane<PrimeTraits<0>, G, R, C, Scaled>(r0, rci0, rri0, tqi0, cwi0, scale_b0_0, tile_log, out_limit, smt);
        else                 top_fused_dit_plane<PrimeTraits<1>, G, R, C, Scaled>(r1, rci1, rri1, tqi1, cwi1, scale_b0_1, tile_log, out_limit, smt);
    }
}

// ==================== FUSED SHARED-MEMORY TILE KERNELS (512 / 1024 / 2048 / 4096) ====================
__device__ __forceinline__ int smem_pad(int i) { return i + (i >> 5); }
__device__ __forceinline__ int swz512_idx(int i) {
    const int a = (i >> 6) & 7;
    const int b = (i >> 3) & 7;
    const int c = i & 7;
    return (a << 6) | ((b ^ a) << 3) | (c ^ b);
}

template<typename Tr, int TileLog, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void small_tile_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd, const uint2* __restrict__ tw_inv,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    constexpr int TILE = 1 << TileLog, HALF = TILE >> 1;
    const int tid = threadIdx.x, base = blockIdx.x << TileLog;
    s[smem_pad(tid)]        = load_input_elem<P, InputMode>(u32_in, r, base + tid, active);
    s[smem_pad(tid + HALF)] = load_input_elem<P, InputMode>(u32_in, r, base + tid + HALF, active);
    __syncthreads();
    #pragma unroll
    for (int st = TileLog; st >= 1; --st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)], v = s[smem_pad(pos + half)];
        s[smem_pad(pos)]        = add2p<P>(u, v);
        s[smem_pad(pos + half)] = shoup_mul2<P>(sub4p<P>(u, v), __ldg(&tw_fwd[(half - 1) + j]));
        __syncthreads();
    }
    if constexpr (DifOnly) {
        r[base + tid]        = shoup_mul2<P>(s[smem_pad(tid)], scale_inv);
        r[base + tid + HALF] = shoup_mul2<P>(s[smem_pad(tid + HALF)], scale_inv);
        return;
    }
    if constexpr (Square) {
        const uint32_t v0 = s[smem_pad(tid)], v1 = s[smem_pad(tid + HALF)];
        s[smem_pad(tid)]        = mont_mul_lazy<P, NPRIME>(v0, shoup_mul2<P>(v0, scale_inv));
        s[smem_pad(tid + HALF)] = mont_mul_lazy<P, NPRIME>(v1, shoup_mul2<P>(v1, scale_inv));
    } else {
        s[smem_pad(tid)]        = mont_mul_lazy<P, NPRIME>(s[smem_pad(tid)],        mul[base + tid]);
        s[smem_pad(tid + HALF)] = mont_mul_lazy<P, NPRIME>(s[smem_pad(tid + HALF)], mul[base + tid + HALF]);
    }
    __syncthreads();
    #pragma unroll
    for (int st = 1; st <= TileLog; ++st) {
        const int half = 1 << (st - 1), grp = tid >> (st - 1), j = tid & (half - 1), pos = (grp << st) + j;
        const uint32_t u = s[smem_pad(pos)];
        const uint32_t v = shoup_mul2<P>(s[smem_pad(pos + half)], __ldg(&tw_inv[(half - 1) + j]));
        s[smem_pad(pos)] = add2p<P>(u, v); s[smem_pad(pos + half)] = sub2p<P>(u, v);
        __syncthreads();
    }
    r[base + tid] = s[smem_pad(tid)]; r[base + tid + HALF] = s[smem_pad(tid + HALF)];
}

template<int TileLog, bool Square, bool DifOnly, int InputMode>
__global__ void ntt_small_tile_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd0, const uint2* __restrict__ tw_fwd1,
    const uint2* __restrict__ tw_inv0, const uint2* __restrict__ tw_inv1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    constexpr int TILE = 1 << TileLog;
    __shared__ uint32_t s[TILE + (TILE >> 5) + 1];
    if (blockIdx.y == 0) small_tile_plane<PrimeTraits<0>, TileLog, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd0, tw_inv0, scale_inv0, active, s);
    else                 small_tile_plane<PrimeTraits<1>, TileLog, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd1, tw_inv1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile512 (64 threads, 8x8x8, swz512 [1,1,1], 2 KB SMEM, 4 barriers!)
template<typename Tr, bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__device__ __forceinline__ void tile512_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_9, const uint2* __restrict__ tw_fwd_6,
    const uint2* __restrict__ tw_inv_6, const uint2* __restrict__ tw_inv_9,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 9;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 6), active);
    dft8_dif_const<Tr, 1>(x);
    s[swz512_idx(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[swz512_idx(tid + (t << 6))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_9[(t - 1) * 64 + tid]));
    __syncthreads();

    const int g6 = tid >> 3, j6 = tid & 7, pos6 = (g6 << 6) + j6;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[swz512_idx(pos6 + (t << 3))];
    dft8_dif_const<Tr, 1>(x);
    s[swz512_idx(pos6)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[swz512_idx(pos6 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_6[(t - 1) * 8 + j6]));
    __syncthreads();

    const int cpos = tid << 3;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[swz512_idx(cpos + t)];
    dft8_dif_const<Tr, 0>(x);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[base + tid + (t << 6)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NP>(v, v);
            else x[t] = mont_mul_lazy<P, NP>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = mont_mul_lazy<P, NP>(x[t], mul[base + tid + (t << 6)]);
    }
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[swz512_idx(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[swz512_idx(pos6)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[swz512_idx(pos6 + (t << 3))], __ldg(&tw_inv_6[(t - 1) * 8 + j6]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[swz512_idx(pos6 + (t << 3))] = x[t];
    __syncthreads();

    x[0] = s[swz512_idx(tid)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[swz512_idx(tid + (t << 6))], __ldg(&tw_inv_9[(t - 1) * 64 + tid]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) r[base + tid + (t << 6)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__global__ __launch_bounds__(64, 12) void ntt_tile512_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_9_0, const uint2* __restrict__ tw_fwd_9_1,
    const uint2* __restrict__ tw_fwd_6_0, const uint2* __restrict__ tw_fwd_6_1,
    const uint2* __restrict__ tw_inv_6_0, const uint2* __restrict__ tw_inv_6_1,
    const uint2* __restrict__ tw_inv_9_0, const uint2* __restrict__ tw_inv_9_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[512];
    if (blockIdx.y == 0) tile512_plane<PrimeTraits<0>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r0, mul0, tw_fwd_9_0, tw_fwd_6_0, tw_inv_6_0, tw_inv_9_0, scale_inv0, active, s);
    else                 tile512_plane<PrimeTraits<1>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r1, mul1, tw_fwd_9_1, tw_fwd_6_1, tw_inv_6_1, tw_inv_9_1, scale_inv1, active, s);
}

// Fast 0-bank-conflict tile1024 (128 threads, 8x8x(2_shfl x 8), pad_biject [1,1,1], 4.2 KB SMEM, 4 barriers!)
template<typename Tr, bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__device__ __forceinline__ void tile1024_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_10, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7,  const uint2* __restrict__ tw_inv_10,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 10;
    uint32_t x[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 7), active);
    dft8_dif_const<Tr, 1>(x);
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_10[(t - 1) * 128 + tid]));
    __syncthreads();

    const int raw_g = tid >> 4;
    const int g7 = ((raw_g & 1) << 2) | (raw_g & 2) | (raw_g >> 2); // 1-way bank-conflict-free bijection!
    const int j7 = tid & 15, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[smem_pad(pos7 + (t << 4))];
    dft8_dif_const<Tr, 1>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 8; ++t) s[smem_pad(pos7 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 16 + j7]));
    __syncthreads();

    // Stage 2: 64 contiguous 16-pt blocks -> 1 warp-shuffle radix-2 + W16^t + dft8!
    const int cpos = tid << 3;
    #pragma unroll
    for (int t = 0; t < 8; ++t) x[t] = s[smem_pad(cpos + t)];
    const int p = tid & 1;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[t], 1);
        if (p == 0) {
            x[t] = add2p<P>(x[t], other);
        } else {
            x[t] = (t == 0) ? sub2p<P>(other, x[0]) : shoup_mul<P>(sub4p<P>(other, x[t]), Tr::w32(t * 2), Tr::w32_s(t * 2));
        }
    }
    dft8_dif_const<Tr, 0>(x);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[base + tid + (t << 7)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NP>(v, v);
            else x[t] = mont_mul_lazy<P, NP>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = mont_mul_lazy<P, NP>(x[t], mul[base + tid + (t << 7)]);
    }
    dft8_dit_const<Tr, false>(x);
    if (p == 1) {
        #pragma unroll
        for (int t = 1; t < 8; ++t) x[t] = shoup_mul<P>(x[t], Tr::w32i(t * 2), Tr::w32i_s(t * 2));
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, x[t], 1);
        x[t] = (p == 0) ? add2p<P>(x[t], other) : sub2p<P>(other, x[t]);
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 4))], __ldg(&tw_inv_7[(t - 1) * 16 + j7]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) s[smem_pad(pos7 + (t << 4))] = x[t];
    __syncthreads();

    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 8; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_10[(t - 1) * 128 + tid]));
    dft8_dit_const<Tr, false>(x);
    #pragma unroll
    for (int t = 0; t < 8; ++t) r[base + tid + (t << 7)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__global__ __launch_bounds__(128, 6) void ntt_tile1024_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_10_0, const uint2* __restrict__ tw_fwd_10_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_10_0, const uint2* __restrict__ tw_inv_10_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[1024 + 32];
    if (blockIdx.y == 0) tile1024_plane<PrimeTraits<0>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r0, mul0, tw_fwd_10_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_10_0, scale_inv0, active, s);
    else                 tile1024_plane<PrimeTraits<1>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r1, mul1, tw_fwd_10_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_10_1, scale_inv1, active, s);
}

template<typename Tr, bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__device__ __forceinline__ void tile2048_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_11, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7, const uint2* __restrict__ tw_inv_11,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    uint32_t x[16];
    if constexpr (InputMode == 1 || InputMode == 3) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 7), active);
        dft16_dif_const_halfzero<Tr, true>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 7), active);
        dft16_dif_const<Tr, true>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_11[(t - 1) * 128 + tid]));
    __syncthreads();
#if KBN_OPT_STAGE2_BANK
    const int w7 = tid >> 5, k7 = (tid >> 3) & 3;
    const int g7 = ((w7 & 2) << 2) | (k7 << 1) | (w7 & 1);
#else
    const int g7 = tid >> 3;
#endif
    const int j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos7 + (t << 3))];
    dft16_dif_const<Tr, true>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 8 + j7]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    if constexpr (DifOnly) {
        dft8_dif_const<Tr, 2>(x); dft8_dif_const<Tr, 2>(x + 8);
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    dft8_dif_const<Tr, 0>(x); dft8_dif_const<Tr, 0>(x + 8);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NPRIME>(v, v);
            else x[t] = mont_mul_lazy<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul_lazy<P, NPRIME>(x[t], mul[base + tid + (t << 7)]);
    }
    dft8_dit_const<Tr, false>(x); dft8_dit_const<Tr, false>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos7 + (t << 3))], __ldg(&tw_inv_7[(t - 1) * 8 + j7]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 7))], __ldg(&tw_inv_11[(t - 1) * 128 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 7)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode, bool AbsorbScale, bool Occ3>
__global__ __launch_bounds__(128, Occ3 ? 6 : 4) void ntt_tile2048_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0) tile2048_plane<PrimeTraits<0>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    else                 tile2048_plane<PrimeTraits<1>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
}

template<typename Tr, bool Square, bool DifOnly, int InputMode, bool AbsorbScale>
__device__ __forceinline__ void tile4096_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_12, const uint2* __restrict__ tw_fwd_8,
    const uint2* __restrict__ tw_inv_8, const uint2* __restrict__ tw_inv_12,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    uint32_t x[16];
    if constexpr (InputMode == 1 || InputMode == 3) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 8), active);
        dft16_dif_const_halfzero<Tr, true>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = load_input_elem<P, InputMode>(u32_in, r, base + tid + (t << 8), active);
        dft16_dif_const<Tr, true>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 8))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_12[(t - 1) * 256 + tid]));
    __syncthreads();
#if KBN_OPT_STAGE2_BANK
    const int g8 = ((tid >> 4) & ~3) | (((tid >> 4) & 1) << 1) | ((tid >> 5) & 1);
#else
    const int g8 = tid >> 4;
#endif
    const int j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos8 + (t << 4))];
    dft16_dif_const<Tr, true>(x);
    s[smem_pad(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_8[(t - 1) * 16 + j8]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    if constexpr (DifOnly) {
        dft16_dif_const<Tr, true>(x);
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    dft16_dif_const<Tr, false>(x);
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint32_t v = x[t];
            if constexpr (AbsorbScale) x[t] = mont_mul_lazy<P, NPRIME>(v, v);
            else x[t] = mont_mul_lazy<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul_lazy<P, NPRIME>(x[t], mul[base + tid + (t << 8)]);
    }
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(pos8 + (t << 4))], __ldg(&tw_inv_8[(t - 1) * 16 + j8]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = x[t];
    __syncthreads();
    x[0] = s[smem_pad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup_mul2<P>(s[smem_pad(tid + (t << 8))], __ldg(&tw_inv_12[(t - 1) * 256 + tid]));
    dft16_dit_const<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) r[base + tid + (t << 8)] = x[t];
}

template<bool Square, bool DifOnly, int InputMode, bool AbsorbScale, bool Occ3>
__global__ __launch_bounds__(256, Occ3 ? 3 : 2) void ntt_tile4096_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0) tile4096_plane<PrimeTraits<0>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    else                 tile4096_plane<PrimeTraits<1>, Square, DifOnly, InputMode, AbsorbScale>(u32_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
}

// ==================== REUSABLE MIXED-RADIX 3-PASS NTT PLAN (SINGLE SLAB) ====================
struct StagePlan {
    int radix, unit_log, groups;
    const uint32_t *w_fwd0 = nullptr, *w_fwd1 = nullptr, *w_inv0 = nullptr, *w_inv1 = nullptr;
};

static int bitrev_small(int v, int bits) {
    int r = 0; for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r;
}
static std::vector<uint32_t> make_1root_mont(int len, int count, uint32_t p, uint32_t prim_g, bool inv) {
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inv) wl = pow_mod_host(wl, p - 2ull, p);
    std::vector<uint32_t> tab(count); uint64_t cur = 1;
    for (int j = 0; j < count; ++j) { tab[j] = to_mont_host(static_cast<uint32_t>(cur), p); cur = (cur * wl) % p; }
    return tab;
}
static std::vector<uint2> make_shoup_radix_twiddles(int radix, int unit, uint32_t p, uint32_t prim_g, bool inv) {
    const int len = radix * unit;
    uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
    if (inv) wl = pow_mod_host(wl, p - 2ull, p);
    const int rbits = (radix == 16) ? 4 : (radix == 8) ? 3 : (radix == 4) ? 2 : 1;
    std::vector<uint2> tab(static_cast<size_t>(radix - 1) * unit);
    std::vector<uint32_t> wj(unit); uint64_t cur = 1;
    for (int j = 0; j < unit; ++j) { wj[j] = static_cast<uint32_t>(cur); cur = (cur * wl) % p; }
    for (int t = 1; t < radix; ++t) {
        const int exp = bitrev_small(t, rbits);
        for (int j = 0; j < unit; ++j) {
            const uint32_t w = pow_mod_host(wj[j], exp, p);
            tab[static_cast<size_t>(t - 1) * unit + j] = make_uint2(w, shoup_host(w, p));
        }
    }
    return tab;
}
static std::vector<uint2> make_small_pyramid_twiddles(int tile_log, uint32_t p, uint32_t prim_g, bool inv) {
    std::vector<uint2> tab((1 << tile_log) - 1);
    for (int st = 1; st <= tile_log; ++st) {
        const int len = 1 << st, half = len >> 1;
        uint32_t wl = pow_mod_host(prim_g, (p - 1ull) / static_cast<uint64_t>(len), p);
        if (inv) wl = pow_mod_host(wl, p - 2ull, p);
        uint64_t cur = 1;
        for (int j = 0; j < half; ++j) {
            const uint32_t w = static_cast<uint32_t>(cur);
            tab[half - 1 + j] = make_uint2(w, shoup_host(w, p));
            cur = (cur * wl) % p;
        }
    }
    return tab;
}

inline int select_top_fused_C(int om, int Gu, int tile_log, int sm_count) {
    if (Gu <= 4) return 32;
    if (Gu == 9 && om == 1) return 16;
    if (Gu == 8 && om == 3) return 8;
    if (Gu == 7 && om == 5) return 16;
    if (tile_log == 9 && Gu >= 6) return 8;
    if (tile_log <= 10 || (om * (1 << Gu) * 128 > 32768) || (Gu == 8 && om == 1)) return 16;
    if (((1 << tile_log) >> 5) * 2 < sm_count && Gu >= 5) return 16;
    return 32;
}

inline bool top_fused_supported(int om, int Gu, int tile_log) {
    if (tile_log < 9 || tile_log > 12) return false;
    if (Gu >= 1 && Gu <= 3) return (om == 3 || om == 5);
    if (om == 1) return (Gu >= 4 && Gu <= 9);
    if (om == 3) return (Gu >= 4 && Gu <= 8);
    if (om == 5) return (Gu >= 4 && Gu <= 7);
    return false;
}

struct NttPlan {
    int outer_m = 1, pow2_log = 5, len = 32, tile_log = 5, sm_count = 24;
    int top_fuse_G = 0, top_fuse_C = 32;
    bool outer_radix6 = false;
    bool tile_occ3 = false;
    bool absorb_scale = false;
    uint2 scale_inv0{}, scale_inv1{};
    uint32_t scale_b0_0 = 0, scale_b0_1 = 0; // R^2/L mod P in Mont domain!
    const uint32_t *outer_fwd0 = nullptr, *outer_fwd1 = nullptr, *outer_inv0 = nullptr, *outer_inv1 = nullptr;
    const uint32_t *rad_col_f0 = nullptr, *rad_col_f1 = nullptr, *rad_col_i0 = nullptr, *rad_col_i1 = nullptr;
    const uint32_t *rad_row_f0 = nullptr, *rad_row_f1 = nullptr, *rad_row_i0 = nullptr, *rad_row_i1 = nullptr;
    const uint2    *top_tw_f0  = nullptr, *top_tw_f1  = nullptr, *top_tw_i0  = nullptr, *top_tw_i1  = nullptr;
    const uint32_t *col_w1_f0  = nullptr, *col_w1_f1  = nullptr, *col_w1_i0  = nullptr, *col_w1_i1  = nullptr;
    std::vector<StagePlan> stages;
    const uint2 *tile_fwd_hi0 = nullptr, *tile_fwd_hi1 = nullptr, *tile_fwd_lo0 = nullptr, *tile_fwd_lo1 = nullptr;
    const uint2 *tile_inv_lo0 = nullptr, *tile_inv_lo1 = nullptr, *tile_inv_hi0 = nullptr, *tile_inv_hi1 = nullptr;
    const uint2 *small_fwd0 = nullptr, *small_fwd1 = nullptr, *small_inv0 = nullptr, *small_inv1 = nullptr;
    uint8_t* slab = nullptr;

    void release() noexcept {
        if (slab) { cudaFree(slab); slab = nullptr; }
        stages.clear();
        top_fuse_G = 0; top_fuse_C = 32;
    }
    ~NttPlan() { release(); }
    NttPlan() = default;
    NttPlan(const NttPlan&) = delete;
    NttPlan& operator=(const NttPlan&) = delete;
    NttPlan(NttPlan&& o) noexcept { *this = std::move(o); }
    NttPlan& operator=(NttPlan&& o) noexcept {
        if (this == &o) return *this;
        release();
        outer_m = o.outer_m; pow2_log = o.pow2_log; len = o.len; tile_log = o.tile_log; sm_count = o.sm_count;
        top_fuse_G = o.top_fuse_G; top_fuse_C = o.top_fuse_C; outer_radix6 = o.outer_radix6;
        tile_occ3 = o.tile_occ3; absorb_scale = o.absorb_scale;
        scale_inv0 = o.scale_inv0; scale_inv1 = o.scale_inv1;
        scale_b0_0 = o.scale_b0_0; scale_b0_1 = o.scale_b0_1;
        outer_fwd0 = o.outer_fwd0; outer_fwd1 = o.outer_fwd1; outer_inv0 = o.outer_inv0; outer_inv1 = o.outer_inv1;
        rad_col_f0 = o.rad_col_f0; rad_col_f1 = o.rad_col_f1; rad_col_i0 = o.rad_col_i0; rad_col_i1 = o.rad_col_i1;
        rad_row_f0 = o.rad_row_f0; rad_row_f1 = o.rad_row_f1; rad_row_i0 = o.rad_row_i0; rad_row_i1 = o.rad_row_i1;
        top_tw_f0 = o.top_tw_f0; top_tw_f1 = o.top_tw_f1; top_tw_i0 = o.top_tw_i0; top_tw_i1 = o.top_tw_i1;
        col_w1_f0 = o.col_w1_f0; col_w1_f1 = o.col_w1_f1; col_w1_i0 = o.col_w1_i0; col_w1_i1 = o.col_w1_i1;
        stages = std::move(o.stages);
        tile_fwd_hi0 = o.tile_fwd_hi0; tile_fwd_hi1 = o.tile_fwd_hi1; tile_fwd_lo0 = o.tile_fwd_lo0; tile_fwd_lo1 = o.tile_fwd_lo1;
        tile_inv_lo0 = o.tile_inv_lo0; tile_inv_lo1 = o.tile_inv_lo1; tile_inv_hi0 = o.tile_inv_hi0; tile_inv_hi1 = o.tile_inv_hi1;
        small_fwd0 = o.small_fwd0; small_fwd1 = o.small_fwd1; small_inv0 = o.small_inv0; small_inv1 = o.small_inv1;
        slab = o.slab; o.slab = nullptr;
        return *this;
    }

    void init(int om, int s, int req_tile_log = 0, bool mps_mode = false, int req_occ3 = -1, cudaStream_t stream = nullptr) {
        release();
        outer_m = om; pow2_log = s; len = om * (1 << s);
        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm_count = std::max(1, prop.multiProcessorCount);
        const bool allow_topfuse = !(std::getenv("FAST_NO_TOPFUSE") && std::atoi(std::getenv("FAST_NO_TOPFUSE")) != 0);

        if (req_tile_log >= 9 && req_tile_log <= 12 && req_tile_log <= s) {
            tile_log = req_tile_log;
        } else if (s >= 9) {
            // SM-aware default fallback (autotuner overrides this on normal runs)
            int best_tl = std::min(s, 11);
            if (s >= 12 && (len >> 12) * 2 >= sm_count * (mps_mode ? 1 : 2) && top_fused_supported(om, s - 12, 12)) {
                best_tl = 12;
            } else if (s >= 11 && (len >> 11) * 2 >= sm_count && top_fused_supported(om, s - 11, 11)) {
                best_tl = 11;
            } else if (s >= 10 && (len >> 10) * 2 >= sm_count && top_fused_supported(om, s - 10, 10)) {
                best_tl = 10;
            } else if (top_fused_supported(om, s - 9, 9)) {
                best_tl = 9;
            } else {
                best_tl = (s >= 11) ? 11 : s;
            }
            tile_log = best_tl;
            if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) {
                const int v = std::atoi(ft);
                if (v >= 9 && v <= 12 && v <= s) tile_log = v;
            }
        } else {
            tile_log = s;
        }

        const int Gu = s - tile_log;
        if (allow_topfuse && top_fused_supported(om, Gu, tile_log)) {
            top_fuse_G = Gu;
            top_fuse_C = select_top_fused_C(om, Gu, tile_log, sm_count);
        } else {
            top_fuse_G = 0;
            top_fuse_C = 32;
        }
        outer_radix6 = (top_fuse_G == 0) && (om == 3) && (s > tile_log) && (((s - tile_log) % 4) == 1);
        if (req_occ3 == 0 || req_occ3 == 1) {
            tile_occ3 = (req_occ3 == 1);
        } else {
            tile_occ3 = KBN_OPT_TILE_LB && ((((len >> tile_log) * 2) > (sm_count * 2)) || mps_mode);
        }
        if (const char* fo = std::getenv("GPRPS_FORCE_OCC3")) tile_occ3 = (std::atoi(fo) != 0);
        absorb_scale = (KBN_OPT_SCALE_ABSORB != 0) && (top_fuse_G > 0) && (tile_log >= 9);

        const uint32_t inv0 = pow_mod_host(static_cast<uint32_t>(len), kP0 - 2u, kP0);
        const uint32_t inv1 = pow_mod_host(static_cast<uint32_t>(len), kP1 - 2u, kP1);
        const uint32_t sc0 = to_mont_host(inv0, kP0), sc1 = to_mont_host(inv1, kP1);
        scale_inv0 = make_uint2(sc0, shoup_host(sc0, kP0));
        scale_inv1 = make_uint2(sc1, shoup_host(sc1, kP1));
        scale_b0_0 = to_mont_host(sc0, kP0); // R^2 / len mod P0
        scale_b0_1 = to_mont_host(sc1, kP1); // R^2 / len mod P1

        struct PendingCopy { size_t byte_off; std::vector<uint8_t> data; const void** dst; };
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
                stage_u32(make_1root_mont(len, S, kP0, kG0, false), &rad_col_f0);
                stage_u32(make_1root_mont(len, S, kP1, kG1, false), &rad_col_f1);
                stage_u32(make_1root_mont(len, S, kP0, kG0, true),  &rad_col_i0);
                stage_u32(make_1root_mont(len, S, kP1, kG1, true),  &rad_col_i1);
                stage_u32(make_1root_mont(len / S, Q, kP0, kG0, false), &rad_row_f0);
                stage_u32(make_1root_mont(len / S, Q, kP1, kG1, false), &rad_row_f1);
                stage_u32(make_1root_mont(len / S, Q, kP0, kG0, true),  &rad_row_i0);
                stage_u32(make_1root_mont(len / S, Q, kP1, kG1, true),  &rad_row_i1);
            }
            if (top_fuse_G >= 5) {
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false), &top_tw_f0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false), &top_tw_f1);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true),  &top_tw_i0);
                stage_u2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true),  &top_tw_i1);
            }
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, false), &col_w1_f0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, false), &col_w1_f1);
            stage_u32(make_1root_mont(Pm, S, kP0, kG0, true),  &col_w1_i0);
            stage_u32(make_1root_mont(Pm, S, kP1, kG1, true),  &col_w1_i1);
        } else {
            int st = pow2_log;
            if (outer_m > 1) {
                const int n2 = 1 << pow2_log;
                stage_u32(make_1root_mont(len, n2, kP0, kG0, false), &outer_fwd0);
                stage_u32(make_1root_mont(len, n2, kP1, kG1, false), &outer_fwd1);
                stage_u32(make_1root_mont(len, n2, kP0, kG0, true),  &outer_inv0);
                stage_u32(make_1root_mont(len, n2, kP1, kG1, true),  &outer_inv1);
                if (outer_radix6) st -= 1;
            }
            const bool prefer16 = ((st - tile_log) % 3) != 0;
            stages.reserve(6);
            auto add_st = [&](int r, int shift) {
                stages.push_back(StagePlan{r, st - shift, len / r});
                StagePlan& sp = stages.back();
                const int slen = 1 << st, unit = 1 << sp.unit_log;
                stage_u32(make_1root_mont(slen, unit, kP0, kG0, false), &sp.w_fwd0);
                stage_u32(make_1root_mont(slen, unit, kP1, kG1, false), &sp.w_fwd1);
                stage_u32(make_1root_mont(slen, unit, kP0, kG0, true),  &sp.w_inv0);
                stage_u32(make_1root_mont(slen, unit, kP1, kG1, true),  &sp.w_inv1);
                st -= shift;
            };
            if (prefer16) while (st - 4 >= tile_log) add_st(16, 4);
            while (st - 3 >= tile_log) add_st(8, 3);
            while (st - 2 >= tile_log) add_st(4, 2);
            while (st - 1 >= tile_log) add_st(2, 1);
        }

        if (tile_log == 11 || tile_log == 12) {
            const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false), &tile_fwd_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false), &tile_fwd_hi1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false), &tile_fwd_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false), &tile_fwd_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true),  &tile_inv_lo0);
            stage_u2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true),  &tile_inv_lo1);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true),  &tile_inv_hi0);
            stage_u2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true),  &tile_inv_hi1);
        } else if (tile_log == 10 || tile_log == 9) {
            const int u_hi = 1 << (tile_log - 3), u_lo = 1 << (tile_log - 6);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, false), &tile_fwd_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, false), &tile_fwd_hi1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, false), &tile_fwd_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, false), &tile_fwd_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP0, kG0, true),  &tile_inv_lo0);
            stage_u2(make_shoup_radix_twiddles(8, u_lo, kP1, kG1, true),  &tile_inv_lo1);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP0, kG0, true),  &tile_inv_hi0);
            stage_u2(make_shoup_radix_twiddles(8, u_hi, kP1, kG1, true),  &tile_inv_hi1);
        } else {
            stage_u2(make_small_pyramid_twiddles(tile_log, kP0, kG0, false), &small_fwd0);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP1, kG1, false), &small_fwd1);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP0, kG0, true),  &small_inv0);
            stage_u2(make_small_pyramid_twiddles(tile_log, kP1, kG1, true),  &small_inv1);
        }

        total_bytes = std::max<size_t>(128u, total_bytes);
        ck(cudaMalloc(&slab, total_bytes), "ntt slab malloc");
        std::vector<uint8_t> host_slab(total_bytes, 0);
        for (const auto& pc : copies) {
            std::memcpy(host_slab.data() + pc.byte_off, pc.data.data(), pc.data.size());
            *(pc.dst) = slab + pc.byte_off;
        }
        if (stream) {
            ck(cudaMemcpyAsync(slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice, stream), "ntt slab upload async");
            ck(cudaStreamSynchronize(stream), "ntt slab upload sync");
        } else {
            ck(cudaMemcpy(slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice), "ntt slab upload");
        }
    }

    template<int FirstMode, int G, int R, int C>
    void go_top_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, int active, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) / C, 2);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dif_kernel<G, R, C, FirstMode><<<gr, th, 0, stream>>>(
            u32_src, dst0, dst1, rad_col_f0, rad_col_f1, rad_row_f0, rad_row_f1,
            top_tw_f0, top_tw_f1, col_w1_f0, col_w1_f1, tile_log, active);
    }

    template<int G, int R, int C, bool Scaled>
    void go_top_dit(uint32_t* dst0, uint32_t* dst1, int out_limit, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) / C, 2);
        const int th = top_fused_threads<G, R, C>();
        ntt_top_fused_dit_kernel<G, R, C, Scaled><<<gr, th, 0, stream>>>(
            dst0, dst1, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, scale_b0_0, scale_b0_1, tile_log, out_limit);
    }

    template<int FirstMode>
    void launch_outer_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          int active, bool& consumed, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            consumed = true;
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 1, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<FirstMode, 5, 1, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 5, 1, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<FirstMode, 6, 1, 8>(u32_src, dst0, dst1, active, stream); else if (top_fuse_C == 16) go_top_dif<FirstMode, 6, 1, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 6, 1, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif<FirstMode, 7, 1, 8>(u32_src, dst0, dst1, active, stream); else if (top_fuse_C == 16) go_top_dif<FirstMode, 7, 1, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 7, 1, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dif<FirstMode, 8, 1, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 8, 1, 32>(u32_src, dst0, dst1, active, stream); }
                else                      go_top_dif<FirstMode, 9, 1, 16>(u32_src, dst0, dst1, active, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dif<FirstMode, 1, 3, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 2) go_top_dif<FirstMode, 2, 3, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 3) go_top_dif<FirstMode, 3, 3, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 4) go_top_dif<FirstMode, 4, 3, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<FirstMode, 5, 3, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 5, 3, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<FirstMode, 6, 3, 8>(u32_src, dst0, dst1, active, stream); else if (top_fuse_C == 16) go_top_dif<FirstMode, 6, 3, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 6, 3, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dif<FirstMode, 7, 3, 8>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 7, 3, 16>(u32_src, dst0, dst1, active, stream); }
                else                      go_top_dif<FirstMode, 8, 3, 8>(u32_src, dst0, dst1, active, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dif<FirstMode, 1, 5, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 2) go_top_dif<FirstMode, 2, 5, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 3) go_top_dif<FirstMode, 3, 5, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 4) go_top_dif<FirstMode, 4, 5, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dif<FirstMode, 5, 5, 16>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 5, 5, 32>(u32_src, dst0, dst1, active, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dif<FirstMode, 6, 5, 8>(u32_src, dst0, dst1, active, stream); else go_top_dif<FirstMode, 6, 5, 16>(u32_src, dst0, dst1, active, stream); }
                else                      go_top_dif<FirstMode, 7, 5, 16>(u32_src, dst0, dst1, active, stream);
            }
            return;
        }
        const int th = 256;
        auto gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        consumed = false;
        if (outer_radix6) {
            const int U = 1 << (pow2_log - 1);
            ntt_radix6_dif_kernel<FirstMode><<<dim3(gx(U), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, U, active);
            consumed = true;
        } else if (outer_m == 3) {
            const int n2 = 1 << pow2_log;
            ntt_radix3_dif_kernel<FirstMode><<<dim3(gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, active);
            consumed = true;
        } else if (outer_m == 5) {
            const int n2 = 1 << pow2_log;
            ntt_radix5_dif_kernel<FirstMode><<<dim3(gx(n2), 2), th, 0, stream>>>(u32_src, dst0, dst1, outer_fwd0, outer_fwd1, n2, active);
            consumed = true;
        }
        for (const auto& sp : stages) {
            const dim3 gr(gx(sp.groups), 2);
            if (!consumed) {
                if (sp.radix == 16) ntt_radix16_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else ntt_radix2_dif_kernel<FirstMode><<<gr, th, 0, stream>>>(u32_src, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                consumed = true;
            } else {
                if (sp.radix == 16) ntt_radix16_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 8) ntt_radix8_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else if (sp.radix == 4) ntt_radix4_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
                else ntt_radix2_dif_kernel<0><<<gr, th, 0, stream>>>(nullptr, dst0, dst1, sp.w_fwd0, sp.w_fwd1, sp.unit_log, sp.groups, active);
            }
        }
    }

    template<bool Square, bool DifOnly, int TileInputMode, bool AbsorbScale>
    void launch_tile_mode(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          const uint32_t* mul0, const uint32_t* mul1,
                          int active, cudaStream_t stream) const {
        const dim3 gr(len >> tile_log, 2);
        auto go_small = [&](auto tag) {
            constexpr int TL = decltype(tag)::value;
            ntt_small_tile_kernel<TL, Square, DifOnly, TileInputMode><<<gr, 1 << (TL - 1), 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, small_fwd0, small_fwd1, small_inv0, small_inv1,
                scale_inv0, scale_inv1, active);
        };
        if (tile_log == 12) {
            if (tile_occ3) ntt_tile4096_kernel<Square, DifOnly, TileInputMode, AbsorbScale, true><<<gr, 256, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
            else ntt_tile4096_kernel<Square, DifOnly, TileInputMode, AbsorbScale, false><<<gr, 256, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 11) {
            if (tile_occ3) ntt_tile2048_kernel<Square, DifOnly, TileInputMode, AbsorbScale, true><<<gr, 128, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
            else ntt_tile2048_kernel<Square, DifOnly, TileInputMode, AbsorbScale, false><<<gr, 128, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 10) {
            ntt_tile1024_kernel<Square, DifOnly, TileInputMode, AbsorbScale><<<gr, 128, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 9) {
            ntt_tile512_kernel<Square, DifOnly, TileInputMode, AbsorbScale><<<gr, 64, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 8) go_small(std::integral_constant<int, 8>{});
        else if (tile_log == 7)    go_small(std::integral_constant<int, 7>{});
        else if (tile_log == 6)    go_small(std::integral_constant<int, 6>{});
        else                       go_small(std::integral_constant<int, 5>{});
    }

    template<bool Scaled>
    void launch_outer_dit_impl(uint32_t* dst0, uint32_t* dst1, int out_limit, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dit<4, 1, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 1, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<5, 1, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 1, 8, Scaled>(dst0, dst1, out_limit, stream); else if (top_fuse_C == 16) go_top_dit<6, 1, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<6, 1, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit<7, 1, 8, Scaled>(dst0, dst1, out_limit, stream); else if (top_fuse_C == 16) go_top_dit<7, 1, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<7, 1, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 8) { if (top_fuse_C == 16) go_top_dit<8, 1, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<8, 1, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else                      go_top_dit<9, 1, 16, Scaled>(dst0, dst1, out_limit, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 1)      go_top_dit<1, 3, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 3, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 3, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 3, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 3, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<5, 3, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 3, 8, Scaled>(dst0, dst1, out_limit, stream); else if (top_fuse_C == 16) go_top_dit<6, 3, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<6, 3, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 7) { if (top_fuse_C == 8) go_top_dit<7, 3, 8, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<7, 3, 16, Scaled>(dst0, dst1, out_limit, stream); }
                else                      go_top_dit<8, 3, 8, Scaled>(dst0, dst1, out_limit, stream);
            } else {
                if (top_fuse_G == 1)      go_top_dit<1, 5, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 5, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 5, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 5, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 5) { if (top_fuse_C == 16) go_top_dit<5, 5, 16, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<5, 5, 32, Scaled>(dst0, dst1, out_limit, stream); }
                else if (top_fuse_G == 6) { if (top_fuse_C == 8) go_top_dit<6, 5, 8, Scaled>(dst0, dst1, out_limit, stream); else go_top_dit<6, 5, 16, Scaled>(dst0, dst1, out_limit, stream); }
                else                      go_top_dit<7, 5, 16, Scaled>(dst0, dst1, out_limit, stream);
            }
            return;
        }
        const int th = 256;
        auto gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const dim3 gr(gx(sp.groups), 2);
            if (sp.radix == 16) ntt_radix16_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else if (sp.radix == 8) ntt_radix8_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else if (sp.radix == 4) ntt_radix4_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
            else ntt_radix2_dit_kernel<<<gr, th, 0, stream>>>(dst0, dst1, sp.w_inv0, sp.w_inv1, sp.unit_log, sp.groups);
        }
        if (outer_radix6) {
            const int U = 1 << (pow2_log - 1);
            ntt_radix6_dit_kernel<<<dim3(gx(U), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, U);
        } else if (outer_m == 3) {
            const int n2 = 1 << pow2_log;
            ntt_radix3_dit_kernel<<<dim3(gx(n2), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, n2);
        } else if (outer_m == 5) {
            const int n2 = 1 << pow2_log;
            ntt_radix5_dit_kernel<<<dim3(gx(n2), 2), th, 0, stream>>>(dst0, dst1, outer_inv0, outer_inv1, n2);
        }
    }

    template<int FirstMode>
    void cache(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, int active, cudaStream_t stream) const {
        bool consumed = false;
        launch_outer_dif<FirstMode>(u32_src, dst0, dst1, active, consumed, stream);
        if (consumed) launch_tile_mode<false, true, 0, false>(nullptr, dst0, dst1, nullptr, nullptr, active, stream);
        else          launch_tile_mode<false, true, FirstMode, false>(u32_src, dst0, dst1, nullptr, nullptr, active, stream);
    }

    template<bool Square, int FirstMode>
    void convolve(const uint32_t* u32_src, uint32_t* r0, uint32_t* r1,
                  const uint32_t* mul0, const uint32_t* mul1, int active, cudaStream_t stream,
                  int out_limit = 0) const {
        if (out_limit <= 0 || out_limit > len) out_limit = len;
        bool consumed = false;
        launch_outer_dif<FirstMode>(u32_src, r0, r1, active, consumed, stream);
        const bool do_absorb = Square && absorb_scale;
        if (do_absorb) {
            if (consumed) launch_tile_mode<Square, false, 0, true>(nullptr, r0, r1, mul0, mul1, active, stream);
            else          launch_tile_mode<Square, false, FirstMode, true>(u32_src, r0, r1, mul0, mul1, active, stream);
            launch_outer_dit_impl<true>(r0, r1, out_limit, stream);
        } else {
            if (consumed) launch_tile_mode<Square, false, 0, false>(nullptr, r0, r1, mul0, mul1, active, stream);
            else          launch_tile_mode<Square, false, FirstMode, false>(u32_src, r0, r1, mul0, mul1, active, stream);
            launch_outer_dit_impl<false>(r0, r1, out_limit, stream);
        }
    }
};

inline cpp_int limbs_to_z(const std::vector<uint32_t>& l, int g) {
    const size_t total_bits = l.size() * static_cast<size_t>(g);
    std::vector<uint8_t> bytes((total_bits + 7) / 8, 0);
    uint64_t acc = 0; int ab = 0; size_t pos = 0;
    for (uint32_t d : l) {
        acc |= static_cast<uint64_t>(d) << ab;
        ab += g;
        while (ab >= 8) { bytes[pos++] = static_cast<uint8_t>(acc & 0xFFu); acc >>= 8; ab -= 8; }
    }
    if (ab > 0) bytes[pos++] = static_cast<uint8_t>(acc & 0xFFu);
    while (pos > 1 && bytes[pos - 1] == 0) --pos;
    cpp_int z = 0;
    import_bits(z, bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(pos), 8, false);
    return z;
}

} // namespace fast_detail
} // namespace fast_redc

// ==================== GENERAL-BASE BALANCED-SIGNED 1.0-CONV MONTGOMERY-FOLD ENGINE ====================
namespace gprps_fast {
using namespace fast_redc::fast_detail;
using boost::multiprecision::cpp_int;

struct S128 { int64_t hi; uint64_t lo; };

__device__ __forceinline__ S128 s128_from_i64(int64_t v) {
    return S128{(v < 0) ? -1ll : 0ll, static_cast<uint64_t>(v)};
}
__device__ __forceinline__ S128 s128_add_i64(S128 a, int64_t b) {
    const uint64_t bu = static_cast<uint64_t>(b);
    const uint64_t lo = a.lo + bu;
    const int64_t bhi = (b < 0) ? -1ll : 0ll;
    return S128{a.hi + bhi + static_cast<int64_t>(lo < a.lo), lo};
}
__device__ __forceinline__ S128 s128_neg(S128 a) {
    const uint64_t lo = 0ull - a.lo;
    const int64_t hi = ~a.hi + static_cast<int64_t>(lo == 0ull);
    return S128{hi, lo};
}
__device__ __forceinline__ S128 s128_shl(S128 a, int s) {
    if (s <= 0 || s >= 64) return a;
    return S128{(a.hi << s) | static_cast<int64_t>(a.lo >> (64 - s)), a.lo << s};
}
__device__ __forceinline__ S128 s128_mul_u64(S128 a, uint64_t b) {
    const bool neg = (a.hi < 0);
    const S128 mag = neg ? s128_neg(a) : a;
    const uint64_t lo = mag.lo * b;
    const uint64_t hi = __umul64hi(mag.lo, b) + static_cast<uint64_t>(mag.hi) * b;
    S128 res{static_cast<int64_t>(hi), lo};
    return neg ? s128_neg(res) : res;
}

struct FastDiv64 {
    uint64_t d, dn, v;
    int s;
};
struct FastDiv32 {
    uint32_t rad, v32, recip32;
    int s;
    uint64_t recip64;
};

inline FastDiv64 make_fast_div64(uint64_t d) {
    int s = 0;
    uint64_t t = d;
    while ((t & (1ull << 63)) == 0ull) { t <<= 1; ++s; }
    const uint64_t dn = d << s;
    using u128_t = boost::multiprecision::uint128_t;
    const u128_t num = (u128_t(UINT64_MAX - dn) << 64) | u128_t(UINT64_MAX);
    const uint64_t v = static_cast<uint64_t>(num / dn);
    return FastDiv64{d, dn, v, s};
}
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

__device__ __forceinline__ void div2x1_gm(
    uint64_t u1, uint64_t u0, uint64_t dn, uint64_t v, uint64_t& q_out, uint64_t& r_out) {
    const uint64_t q0 = u1 * v, q1 = __umul64hi(u1, v);
    const uint64_t s0 = q0 + u0;
    uint64_t s1 = q1 + u1 + static_cast<uint64_t>(s0 < q0);
    const uint64_t p_lo = s1 * dn, p_hi = __umul64hi(s1, dn);
    uint64_t r_lo = u0 - p_lo, r_hi = u1 - p_hi - static_cast<uint64_t>(u0 < p_lo);
    if (r_hi != 0ull || r_lo >= dn) {
        ++s1;
        const uint64_t nb = static_cast<uint64_t>(r_lo < dn);
        r_lo -= dn; r_hi -= nb;
        if (r_hi != 0ull || r_lo >= dn) { ++s1; r_lo -= dn; }
    }
    q_out = s1; r_out = r_lo;
}

// Exact centered division of signed S128 x by d (1 <= d < 2^32, |x| < d * 2^62):
// x = q * d + r with r in [-(d>>1), (d-1)>>1]. 0 CALL, 0 MUFU!
__device__ __forceinline__ void s128_divmod_centered_gm(
    S128 x, const FastDiv64& fd, int64_t& q_out, int64_t& r_out) {
    const uint64_t half_d = fd.d >> 1;
    const S128 shifted = s128_add_i64(x, static_cast<int64_t>(half_d));
    const bool neg = (shifted.hi < 0);
    const S128 mag = neg ? s128_neg(shifted) : shifted;
    const int s = fd.s; // s in [32, 63] for d < 2^32
    const uint64_t u1 = (static_cast<uint64_t>(mag.hi) << s) | (mag.lo >> (64 - s));
    const uint64_t u0 = mag.lo << s;
    uint64_t qmag = 0ull, rn = 0ull;
    div2x1_gm(u1, u0, fd.dn, fd.v, qmag, rn);
    const uint64_t rem = rn >> s;
    int64_t q = 0;
    uint64_t u = 0;
    if (!neg) {
        q = static_cast<int64_t>(qmag);
        u = rem;
    } else if (rem == 0ull) {
        q = -static_cast<int64_t>(qmag);
        u = 0ull;
    } else {
        q = -static_cast<int64_t>(qmag) - 1ll;
        u = fd.d - rem;
    }
    q_out = q;
    r_out = static_cast<int64_t>(u) - static_cast<int64_t>(half_d);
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
__device__ __forceinline__ uint32_t divmod_u32_barrett(
    uint32_t v, uint32_t rad32, uint32_t recip32, uint32_t& rem) {
    uint32_t q = __umulhi(v, recip32);
    uint32_t r = v - q * rad32;
    if (r >= rad32) { r -= rad32; ++q; }
    rem = r;
    return q;
}

__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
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

__device__ __forceinline__ uint64_t crt2_biased(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int idx, int coeff_count, uint64_t bias_u64, uint64_t neg_shift_u64) {
    if (idx < 0 || idx >= coeff_count) return bias_u64;
    const uint64_t u = crt2_shoup_fast(r0[idx], r1[idx]);
    return u + ((u > kHalfP0P1) ? neg_shift_u64 : bias_u64);
}

// 2-Field Carry Map (exact isomorphism for balanced digits on seg_len >= 4 > exact_pos!)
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
__device__ __forceinline__ void split_u64_to_digits(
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
            const uint32_t q2 = divmod_u64_u32_gm(q1, fd, a1);
            a3 = divmod_u32_barrett(q2, fd.rad, fd.recip32, a2);
        }
    }
}

template<bool IsPow2Radix, bool ThreeDigit>
__device__ __forceinline__ uint32_t divmod_small_sum(uint32_t s, int g, uint32_t mask, uint32_t rad32, uint32_t& rem) {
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
__device__ __forceinline__ void build_fcm_from_u4(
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

// Single-buffer 0-bank-conflict swiz64_4 + Split-Upper-First (4 limbs/thread) + coalesced swiz32_4 store!
// Round 2 upgrades: CALL=0 SMEM halo, SmallQuot 32-bit GM inner fold, single-phase Pow2, atomic-last-CTA resolve!
template<bool IsPow2Radix, bool Scaled, bool ThreeDigit, int BlockLimbs>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : ((BlockLimbs == 512) ? 6 : 8))
void crt_mont_fold_general_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ digits_i32, FastCarryMap* __restrict__ block_maps,
    S128* __restrict__ w_top_out, uint32_t* __restrict__ done_cnt,
    int low, int active, int coeff_count, int num_blocks,
    int g, FastDiv32 fd, FastDiv64 fd_D, int exact_pos, uint64_t D, int c, uint32_t scale_w,
    uint64_t bias_u64, uint64_t neg_shift_u64, uint32_t Bp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    constexpr bool UsePow2SinglePhase = IsPow2Radix && (KBN_OPT_POW2_SINGLE_PHASE != 0) && (BlockLimbs <= 512);
    const uint32_t rad32 = fd.rad;
    const uint32_t mask = rad32 - 1u;
    const uint32_t half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ uint64_t shc[BlockLimbs];
    __shared__ uint64_t shc_hi_p2[UsePow2SinglePhase ? BlockLimbs : 1];
    __shared__ uint32_t warp_tail[NumWarps > 1 ? NumWarps : 1][3];
    __shared__ uint64_t warp_tail_p2[UsePow2SinglePhase && (NumWarps > 1) ? NumWarps : 1][6];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];
    __shared__ uint32_t sh_u_tail[8];
    __shared__ int32_t sh_vlo_tail[8];
    __shared__ int32_t sh_vhi_tail[8];
    __shared__ uint32_t sh_h[4][4]; // 0-CALL SMEM halo!
    __shared__ uint32_t sh_is_last;
    __shared__ int64_t sh_wrap_delta;

    auto finish_atomic_resolve = [&]() {
#if KBN_OPT_ATOMIC_RESOLVE
        if (num_blocks > 1024) return;
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t total_ctas = gridDim.x;
            sh_is_last = (atomicAdd(done_cnt, 1u) == total_ctas - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (!sh_is_last) return;
        if (tid == 0) *done_cnt = 0u;

        // Inline chunked resolve_and_patch on the single last-finishing CTA (0 extra kernel launch!)
        constexpr int ThShift = (BlockThreads == 256) ? 8 : ((BlockThreads == 128) ? 7 : ((BlockThreads == 64) ? 6 : 5));
        const int chunk = (num_blocks + BlockThreads - 1) >> ThShift; // bit shift, 0 MUFU!
        const int start = tid * chunk;
        const int end = min(num_blocks, start + chunk);
        FastCarryMap v{0ll, INT64_MAX};
        if (start < end) {
            v = block_maps[start];
            for (int i = start + 1; i < end; ++i) v = compose_fcm(v, block_maps[i]);
        }
        FastCarryMap wscan = warp_scan_fcm(v, lane);
        FastCarryMap total_incl = wscan;
        if constexpr (NumWarps > 1) {
            if (lane == 31) warp_agg[warp] = wscan;
            __syncthreads();
            if (tid == 0) {
                FastCarryMap acc = warp_agg[0];
                for (int w = 1; w < NumWarps; ++w) { acc = compose_fcm(acc, warp_agg[w]); warp_agg[w] = acc; }
            }
            __syncthreads();
            if (warp > 0) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
        }
        if (tid == BlockThreads - 1) {
            const int64_t carry_end = eval_fcm(total_incl, 0ll);
            const S128 c_out = s128_add_i64(*w_top_out, carry_end);
            int64_t q_top = 0ll, r_top = 0ll;
            s128_divmod_centered_gm(c_out, fd_D, q_top, r_top);
            const int64_t wrap_delta = (c == -1) ? q_top : -q_top;
            sh_wrap_delta = wrap_delta;
            const int64_t extra_wrap = eval_fcm(total_incl, wrap_delta) - carry_end;
            int64_t r_final = r_top + extra_wrap;
            for (int j = 0; j < active - low; ++j) {
                const int64_t vp = r_final + static_cast<int64_t>(half_u);
                uint32_t u = 0u;
                if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(vp) & mask; r_final = vp >> g; }
                else { r_final = divmod_i64_barrett_fast(vp, rad32, fd.recip64, u); }
                digits_i32[low + j] = static_cast<int32_t>(u) - half_i;
            }
        }
        __syncthreads();
        FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
        if (start < end) {
            const int64_t wrap_delta = sh_wrap_delta;
            int64_t cin = wrap_delta;
            if (tid > 0) {
                if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
                else cin = eval_fcm(prev_in_warp, wrap_delta);
            }
            for (int blk = start; blk < end; ++blk) {
                int64_t c_in = cin;
                if (blk + 1 < end) cin = eval_fcm(block_maps[blk], cin);
                if (c_in != 0ll) {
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
            }
        }
#else
        (void)done_cnt; (void)fd_D; (void)sh_is_last; (void)sh_wrap_delta;
#endif
    };

    auto run_wtop = [&]() {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        S128 w_top{0ll, 0ull};
        const int j_hi = tail_len - 1;
        const int idx_hi = 2 * low + j_hi;
        uint32_t a0_c = 0, a1_c = 0, a2_c = 0, a3_c = 0;
        uint32_t a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
        uint32_t a0_2 = 0, a1_2 = 0, a2_2 = 0, a3_2 = 0;
        uint32_t a0_3 = 0, a1_3 = 0, a2_3 = 0, a3_3 = 0;
        split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx_hi, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_c, a1_c, a2_c, a3_c);
        split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx_hi - 1, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_1, a1_1, a2_1, a3_1);
        split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx_hi - 2, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_2, a1_2, a2_2, a3_2);
        if constexpr (!ThreeDigit) {
            split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx_hi - 3, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_3, a1_3, a2_3, a3_3);
        }
        for (int j = j_hi; j >= 0; --j) {
            const int idx = 2 * low + j;
            uint32_t a0_4 = 0, a1_4 = 0, a2_4 = 0, a3_4 = 0;
            if constexpr (ThreeDigit) {
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx - 3, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_3, a1_3, a2_3, a3_3);
            } else {
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(crt2_biased(r0, r1, idx - 4, coeff_count, bias_u64, neg_shift_u64), g, mask, fd, a0_4, a1_4, a2_4, a3_4);
            }
            const uint32_t s0 = a0_c + a1_1 + a2_2 + (ThreeDigit ? 0u : a3_3);
            const uint32_t s1 = a0_1 + a1_2 + a2_3 + (ThreeDigit ? 0u : a3_4);
            uint32_t r0v = 0u, r1v = 0u;
            divmod_small_sum<IsPow2Radix, ThreeDigit>(s0, g, mask, rad32, r0v);
            const uint32_t q1v = divmod_small_sum<IsPow2Radix, ThreeDigit>(s1, g, mask, rad32, r1v);
            const int64_t vj = static_cast<int64_t>(r0v + q1v) - static_cast<int64_t>(Bp);
            if constexpr (IsPow2Radix) w_top = s128_shl(w_top, g);
            else w_top = s128_mul_u64(w_top, static_cast<uint64_t>(rad32));
            w_top = s128_add_i64(w_top, vj);
            a0_c = a0_1; a1_c = a1_1; a2_c = a2_1; a3_c = a3_1;
            a0_1 = a0_2; a1_1 = a1_2; a2_1 = a2_2; a3_1 = a3_2;
            a0_2 = a0_3; a1_2 = a1_3; a2_2 = a2_3; a3_2 = a3_3;
            if constexpr (!ThreeDigit) { a0_3 = a0_4; a1_3 = a1_4; a2_3 = a2_4; a3_3 = a3_4; }
        }
        if constexpr (Scaled) w_top = s128_mul_u64(w_top, static_cast<uint64_t>(scale_w));
        *w_top_out = w_top;
    };

#if KBN_OPT_CONCURRENT_WTOP
    if (blockIdx.x == 0) {
        if (tid == 0) run_wtop();
        finish_atomic_resolve();
        return;
    }
    const int b = blockIdx.x - 1;
#else
    const int b = blockIdx.x;
#endif
    if (b >= num_blocks) return;

    int b_start = 0, b_end = 0;
    fold_block_bounds<BlockLimbs>(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    int32_t vlo[4], vhi[4];

    if constexpr (UsePow2SinglePhase) {
        // Fast Single-Phase Dual-Buffer Pow2 path: 2 barriers total instead of 5, 0 CALL!
        const int g2 = g << 1, g3 = g2 + g;
        const bool has_g3 = (!ThreeDigit) && (g < 20);
        for (int k = tid; k < b_len; k += BlockThreads) {
            shc[swiz64_4(k)]       = crt2_biased(r0, r1, b_start + k,       coeff_count, bias_u64, neg_shift_u64);
            shc_hi_p2[swiz64_4(k)] = crt2_biased(r0, r1, low + b_start + k, coeff_count, bias_u64, neg_shift_u64);
        }
        __syncthreads();
        uint64_t l_loc[4], h_loc[4];
        uint64_t lt3 = 0, lt2 = 0, lt1 = 0, ht3 = 0, ht2 = 0, ht1 = 0;
        if (is_full4) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                l_loc[m] = shc[swiz64_4(t_start + m)];
                h_loc[m] = shc_hi_p2[swiz64_4(t_start + m)];
            }
            lt3 = l_loc[1]; lt2 = l_loc[2]; lt1 = l_loc[3];
            ht3 = h_loc[1]; ht2 = h_loc[2]; ht1 = h_loc[3];
        }
        uint64_t lc3 = __shfl_up_sync(0xFFFFFFFFu, lt3, 1);
        uint64_t lc2 = __shfl_up_sync(0xFFFFFFFFu, lt2, 1);
        uint64_t lc1 = __shfl_up_sync(0xFFFFFFFFu, lt1, 1);
        uint64_t hc3 = __shfl_up_sync(0xFFFFFFFFu, ht3, 1);
        uint64_t hc2 = __shfl_up_sync(0xFFFFFFFFu, ht2, 1);
        uint64_t hc1 = __shfl_up_sync(0xFFFFFFFFu, ht1, 1);
        uint64_t lc4 = has_g3 ? __shfl_up_sync(0xFFFFFFFFu, l_loc[0], 1) : 0ull;
        uint64_t hc4 = has_g3 ? __shfl_up_sync(0xFFFFFFFFu, h_loc[0], 1) : 0ull;
        if constexpr (NumWarps > 1) {
            if (lane == 31 && tid < active_threads) {
                warp_tail_p2[warp][0] = lt3; warp_tail_p2[warp][1] = lt2; warp_tail_p2[warp][2] = lt1;
                warp_tail_p2[warp][3] = ht3; warp_tail_p2[warp][4] = ht2; warp_tail_p2[warp][5] = ht1;
            }
            __syncthreads();
            if (lane == 0 && warp > 0 && tid < active_threads) {
                lc3 = warp_tail_p2[warp - 1][0]; lc2 = warp_tail_p2[warp - 1][1]; lc1 = warp_tail_p2[warp - 1][2];
                hc3 = warp_tail_p2[warp - 1][3]; hc2 = warp_tail_p2[warp - 1][4]; hc1 = warp_tail_p2[warp - 1][5];
                if (has_g3) {
                    lc4 = shc[swiz64_4(t_start - 4)];
                    hc4 = shc_hi_p2[swiz64_4(t_start - 4)];
                }
            }
        }
        if (tid == 0) {
            lc3 = crt2_biased(r0, r1, b_start - 3, coeff_count, bias_u64, neg_shift_u64);
            lc2 = crt2_biased(r0, r1, b_start - 2, coeff_count, bias_u64, neg_shift_u64);
            lc1 = crt2_biased(r0, r1, b_start - 1, coeff_count, bias_u64, neg_shift_u64);
            hc3 = crt2_biased(r0, r1, low + b_start - 3, coeff_count, bias_u64, neg_shift_u64);
            hc2 = crt2_biased(r0, r1, low + b_start - 2, coeff_count, bias_u64, neg_shift_u64);
            hc1 = crt2_biased(r0, r1, low + b_start - 1, coeff_count, bias_u64, neg_shift_u64);
            if (has_g3) {
                lc4 = crt2_biased(r0, r1, b_start - 4, coeff_count, bias_u64, neg_shift_u64);
                hc4 = crt2_biased(r0, r1, low + b_start - 4, coeff_count, bias_u64, neg_shift_u64);
            }
        }
        if (tid < active_threads) {
            uint64_t ls_prev = (lc1 & mask) + ((lc2 >> g) & mask) + ((lc3 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (lc4 >> g3) : 0ull);
            uint64_t hs_prev = (hc1 & mask) + ((hc2 >> g) & mask) + ((hc3 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (hc4 >> g3) : 0ull);
            const int32_t bpi = static_cast<int32_t>(Bp);
            if (is_full4) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint64_t l0 = l_loc[m], h0 = h_loc[m];
                    const uint64_t ls0 = (l0 & mask) + ((lc1 >> g) & mask) + ((lc2 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (lc3 >> g3) : 0ull);
                    const uint64_t hs0 = (h0 & mask) + ((hc1 >> g) & mask) + ((hc2 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (hc3 >> g3) : 0ull);
                    vlo[m] = static_cast<int32_t>((ls0 & mask) + (ls_prev >> g)) - bpi;
                    vhi[m] = static_cast<int32_t>((hs0 & mask) + (hs_prev >> g)) - bpi;
                    ls_prev = ls0; lc3 = lc2; lc2 = lc1; lc1 = l0;
                    hs_prev = hs0; hc3 = hc2; hc2 = hc1; hc1 = h0;
                }
            } else {
                const int seg_len = t_end - t_start;
                for (int m = 0; m < seg_len; ++m) {
                    const uint64_t l0 = shc[swiz64_4(t_start + m)], h0 = shc_hi_p2[swiz64_4(t_start + m)];
                    const uint64_t ls0 = (l0 & mask) + ((lc1 >> g) & mask) + ((lc2 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (lc3 >> g3) : 0ull);
                    const uint64_t hs0 = (h0 & mask) + ((hc1 >> g) & mask) + ((hc2 >> g2) & (ThreeDigit ? ~0ull : uint64_t(mask))) + (has_g3 ? (hc3 >> g3) : 0ull);
                    sh_vlo_tail[m] = static_cast<int32_t>((ls0 & mask) + (ls_prev >> g)) - bpi;
                    sh_vhi_tail[m] = static_cast<int32_t>((hs0 & mask) + (hs_prev >> g)) - bpi;
                    ls_prev = ls0; lc3 = lc2; lc2 = lc1; lc1 = l0;
                    hs_prev = hs0; hc3 = hc2; hc2 = hc1; hc1 = h0;
                }
            }
        }
        if constexpr (NumWarps > 1) __syncthreads();
    } else {
        // General radix (and B=1024 Pow2): Single-buffer 0-bank-conflict swiz64_4 + 0-CALL SMEM halo!
        auto relax_stream = [&](int stream_base, int32_t v_out[4], int32_t* v_tail_smem) {
            for (int k = tid; k < b_len; k += BlockThreads) {
                shc[swiz64_4(k)] = crt2_biased(r0, r1, stream_base + k, coeff_count, bias_u64, neg_shift_u64);
            }
            // 0-CALL SMEM halo: lanes 0..3 split 4 halo elements into sh_h[0..3][tid] (NO __shfl_sync inside if!)
            if (tid < 4) {
                const uint64_t uh = crt2_biased(r0, r1, stream_base - 4 + tid, coeff_count, bias_u64, neg_shift_u64);
                uint32_t h0, h1, h2, h3;
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(uh, g, mask, fd, h0, h1, h2, h3);
                sh_h[0][tid] = h0; sh_h[1][tid] = h1; sh_h[2][tid] = h2;
                if constexpr (!ThreeDigit) sh_h[3][tid] = h3;
            }
            __syncthreads();

            uint32_t p0 = 0u, p1 = 0u, p2 = 0u, rem3 = 0u;
            uint32_t out_t0 = 0u, out_t1 = 0u, out_pk = 0u;
            if (is_full4) {
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                uint32_t a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3;
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(shc[swiz64_4(t_start + 0)], g, mask, fd, a0_0, a1_0, a2_0, a3_0);
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(shc[swiz64_4(t_start + 1)], g, mask, fd, a0_1, a1_1, a2_1, a3_1);
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(shc[swiz64_4(t_start + 2)], g, mask, fd, a0_2, a1_2, a2_2, a3_2);
                split_u64_to_digits<IsPow2Radix, ThreeDigit>(shc[swiz64_4(t_start + 3)], g, mask, fd, a0_3, a1_3, a2_3, a3_3);
                p0 = a0_0;
                p1 = a0_1 + a1_0;
                p2 = a0_2 + a1_1 + a2_0;
                const uint32_t s3 = a0_3 + a1_2 + a2_1 + (ThreeDigit ? 0u : a3_0);
                const uint32_t q3 = divmod_small_sum<IsPow2Radix, ThreeDigit>(s3, g, mask, rad32, rem3);
                out_t0 = a1_3 + a2_2 + (ThreeDigit ? 0u : a3_1);
                if constexpr (ThreeDigit) { out_pk = (a2_3 << 2) | q3; }
                else { out_t1 = a2_3 + a3_2; out_pk = (a3_3 << 2) | q3; }
            }

            uint32_t in_t0 = __shfl_up_sync(0xFFFFFFFFu, out_t0, 1);
            uint32_t in_t1 = ThreeDigit ? 0u : __shfl_up_sync(0xFFFFFFFFu, out_t1, 1);
            uint32_t in_pk = __shfl_up_sync(0xFFFFFFFFu, out_pk, 1);
            if constexpr (NumWarps > 1) {
                if (lane == 31 && tid < active_threads) {
                    warp_tail[warp][0] = out_t0; warp_tail[warp][1] = out_t1; warp_tail[warp][2] = out_pk;
                }
                __syncthreads();
                if (lane == 0 && warp > 0 && tid < active_threads) {
                    in_t0 = warp_tail[warp - 1][0]; in_t1 = warp_tail[warp - 1][1]; in_pk = warp_tail[warp - 1][2];
                }
            }
            uint32_t b0 = in_t0;
            uint32_t b1 = ThreeDigit ? (in_pk >> 2) : in_t1;
            uint32_t b2 = ThreeDigit ? 0u : (in_pk >> 2);
            uint32_t q_prev = in_pk & 3u;
            if (tid == 0) {
                const uint32_t h3_0 = ThreeDigit ? 0u : sh_h[3][0];
                const uint32_t h3_1 = ThreeDigit ? 0u : sh_h[3][1];
                const uint32_t h3_2 = ThreeDigit ? 0u : sh_h[3][2];
                const uint32_t h3_3 = ThreeDigit ? 0u : sh_h[3][3];
                uint32_t dum = 0u;
                const uint32_t sprev = sh_h[0][3] + sh_h[1][2] + sh_h[2][1] + h3_0;
                q_prev = divmod_small_sum<IsPow2Radix, ThreeDigit>(sprev, g, mask, rad32, dum);
                b0 = sh_h[1][3] + sh_h[2][2] + h3_1;
                b1 = sh_h[2][3] + h3_2;
                b2 = h3_3;
            }

            if (is_full4) {
                uint32_t r0v, r1v, r2v;
                const uint32_t q0 = divmod_small_sum<IsPow2Radix, ThreeDigit>(p0 + b0, g, mask, rad32, r0v);
                const uint32_t q1 = divmod_small_sum<IsPow2Radix, ThreeDigit>(p1 + b1, g, mask, rad32, r1v);
                const uint32_t q2 = divmod_small_sum<IsPow2Radix, ThreeDigit>(p2 + b2, g, mask, rad32, r2v);
                const int32_t bpi = static_cast<int32_t>(Bp);
                v_out[0] = static_cast<int32_t>(r0v + q_prev) - bpi;
                v_out[1] = static_cast<int32_t>(r1v + q0) - bpi;
                v_out[2] = static_cast<int32_t>(r2v + q1) - bpi;
                v_out[3] = static_cast<int32_t>(rem3 + q2) - bpi;
            } else if (tid < active_threads) {
                const int seg_len = t_end - t_start;
                uint32_t c_b0 = b0, c_b1 = b1, c_b2 = b2, qp = q_prev;
                const int32_t bpi = static_cast<int32_t>(Bp);
                for (int m = 0; m < seg_len; ++m) {
                    uint32_t x0, x1, x2, x3;
                    split_u64_to_digits<IsPow2Radix, ThreeDigit>(shc[swiz64_4(t_start + m)], g, mask, fd, x0, x1, x2, x3);
                    uint32_t rm = 0u;
                    const uint32_t qm = divmod_small_sum<IsPow2Radix, ThreeDigit>(x0 + c_b0, g, mask, rad32, rm);
                    v_tail_smem[m] = static_cast<int32_t>(rm + qp) - bpi;
                    qp = qm; c_b0 = c_b1 + x1; c_b1 = c_b2 + x2; c_b2 = ThreeDigit ? 0u : x3;
                }
            }
            __syncthreads();
        };

        relax_stream(b_start, vlo, sh_vlo_tail);
        relax_stream(low + b_start, vhi, sh_vhi_tail);
    }

    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        const int64_t mul_lo = (c == 1) ? -static_cast<int64_t>(D) : static_cast<int64_t>(D);
        const int64_t sw64 = static_cast<int64_t>(scale_w);
        int64_t carry = 0ll;
        if (is_full4) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int64_t term = static_cast<int64_t>(vhi[m]) + mul_lo * static_cast<int64_t>(vlo[m]);
                const int64_t vp = (Scaled ? (term * sw64) : term) + carry + static_cast<int64_t>(half_u);
                if constexpr (IsPow2Radix) {
                    u_reg[m] = static_cast<uint32_t>(vp) & mask;
                    carry = vp >> g;
                } else {
                    uint32_t um = 0u;
#if KBN_OPT_SMALL_QUOT
                    carry = divmod_i64_u32_gm(vp, fd, um);
#else
                    carry = divmod_i64_barrett_fast(vp, rad32, fd.recip64, um);
#endif
                    u_reg[m] = um;
                }
            }
            build_fcm_from_u4<IsPow2Radix>(u_reg, carry, rad32, mask, g, exact_pos, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            for (int m = 0; m < seg_len; ++m) {
                const int64_t term = static_cast<int64_t>(sh_vhi_tail[m]) + mul_lo * static_cast<int64_t>(sh_vlo_tail[m]);
                const int64_t vp = (Scaled ? (term * sw64) : term) + carry + static_cast<int64_t>(half_u);
                uint32_t um = 0u;
                if constexpr (IsPow2Radix) { um = static_cast<uint32_t>(vp) & mask; carry = vp >> g; }
                else {
#if KBN_OPT_SMALL_QUOT
                    carry = divmod_i64_u32_gm(vp, fd, um);
#else
                    carry = divmod_i64_barrett_fast(vp, rad32, fd.recip64, um);
#endif
                }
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
            for (int w = 1; w < num_warps; ++w) {
                acc = compose_fcm(acc, warp_agg[w]);
                warp_agg[w] = acc;
            }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }

    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    int32_t* sh32 = reinterpret_cast<int32_t*>(shc);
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
            {
                int32_t v3 = static_cast<int32_t>(u_reg[3]) + static_cast<int32_t>(cin);
                if (v3 < 0) v3 += static_cast<int32_t>(rad32);
                else if (v3 >= static_cast<int32_t>(rad32)) v3 -= static_cast<int32_t>(rad32);
                sh32[swiz32_4(t_start + 3)] = v3 - half_i;
            }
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
    for (int k = tid; k < b_len; k += BlockThreads) {
        digits_i32[b_start + k] = sh32[swiz32_4(k)];
    }
#if !KBN_OPT_CONCURRENT_WTOP
    if (b == num_blocks - 1 && tid == 0) run_wtop();
#endif
    finish_atomic_resolve();
}

// Coalesced 1-kernel in-place multiply by small witness w (2..2^30-1) modulo N = D*M + c (4 limbs/thread, 0 CALL!)
template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : 6)
void mul_small_block_kernel(
    int32_t* __restrict__ digits_i32, FastCarryMap* __restrict__ block_maps,
    S128* __restrict__ w_top_out,
    int low, int active, int num_blocks,
    int g, FastDiv32 fd, int exact_pos, uint32_t witness) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    int b_start = 0, b_end = 0;
    fold_block_bounds<BlockLimbs>(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    __shared__ int32_t sh32[BlockLimbs];
    __shared__ uint32_t sh_u_tail[8];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];

    // 100% coalesced load!
    for (int k = tid; k < b_len; k += BlockThreads) sh32[swiz32_4(k)] = digits_i32[b_start + k];
    __syncthreads();

    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0ll;
        const int64_t w64 = static_cast<int64_t>(witness);
        if (is_full4) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int64_t vp = static_cast<int64_t>(sh32[swiz32_4(t_start + m)]) * w64 + carry + static_cast<int64_t>(half_u);
                if constexpr (IsPow2Radix) { u_reg[m] = static_cast<uint32_t>(vp) & mask; carry = vp >> g; }
                else { uint32_t um = 0u; carry = divmod_i64_barrett_fast(vp, rad32, fd.recip64, um); u_reg[m] = um; }
            }
            build_fcm_from_u4<IsPow2Radix>(u_reg, carry, rad32, mask, g, exact_pos, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            for (int m = 0; m < seg_len; ++m) {
                const int64_t vp = static_cast<int64_t>(sh32[swiz32_4(t_start + m)]) * w64 + carry + static_cast<int64_t>(half_u);
                uint32_t um = 0u;
                if constexpr (IsPow2Radix) { um = static_cast<uint32_t>(vp) & mask; carry = vp >> g; }
                else { carry = divmod_i64_barrett_fast(vp, rad32, fd.recip64, um); }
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
    __syncthreads(); // ensure all reads from sh32 finished before writing back!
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

    if (b == num_blocks - 1 && tid == 0) {
        S128 w_top{0ll, 0ull};
        for (int j = active - low - 1; j >= 0; --j) {
            if constexpr (IsPow2Radix) w_top = s128_shl(w_top, g);
            else w_top = s128_mul_u64(w_top, static_cast<uint64_t>(rad32));
            w_top = s128_add_i64(w_top, static_cast<int64_t>(digits_i32[low + j]) * static_cast<int64_t>(witness));
        }
        *w_top_out = w_top;
    }
}

// 1-CTA Fused Resolve & Patch for num_blocks <= 1024 (<= 512t, K in {1,2}, __launch_bounds__(512, 2), CALL=0, MUFU=0!)
template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(512, 2) void resolve_and_patch_general_kernel(
    int32_t* __restrict__ digits_i32, const FastCarryMap* __restrict__ block_maps,
    const S128* __restrict__ w_top_in,
    int low, int active, int num_blocks,
    int g, FastDiv32 fd, FastDiv64 fd_D, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nthreads = blockDim.x;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const bool two_per_t = (num_blocks > 512);
    const int b0 = two_per_t ? (tid << 1) : tid;
    const int active_t = two_per_t ? ((num_blocks + 1) >> 1) : num_blocks;
    const int num_warps = (active_t + 31) >> 5;

    __shared__ FastCarryMap warp_agg[16];
    __shared__ int64_t sh_wrap_delta;

    FastCarryMap m0 = (b0 < num_blocks) ? block_maps[b0] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap v = m0;
    if (two_per_t && (b0 + 1) < num_blocks) v = compose_fcm(m0, block_maps[b0 + 1]);

    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_t - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    // Hoisted OUT of if (warp == 0) so PTXAS proves full CTA convergence -> 0 WARPSYNC, 0 CALL!
    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if (warp == 0 && lane == num_warps - 1) {
        const int64_t carry_end = eval_fcm(wa, 0ll);
        const S128 c_out = s128_add_i64(*w_top_in, carry_end);
        int64_t q_top = 0ll, r_top = 0ll;
        s128_divmod_centered_gm(c_out, fd_D, q_top, r_top);
        const int64_t wrap_delta = (c == -1) ? q_top : -q_top;
        sh_wrap_delta = wrap_delta;
        const int64_t extra_wrap = eval_fcm(wa, wrap_delta) - carry_end;
        int64_t r_final = r_top + extra_wrap;
        for (int j = 0; j < active - low; ++j) {
            const int64_t vp = r_final + static_cast<int64_t>(half_u);
            uint32_t u = 0u;
            if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(vp) & mask; r_final = vp >> g; }
            else { r_final = divmod_i64_barrett_fast(vp, rad32, fd.recip64, u); }
            digits_i32[low + j] = static_cast<int32_t>(u) - half_i;
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_t) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    (void)nthreads;
    if (tid < active_t) {
        const int64_t wrap_delta = sh_wrap_delta;
        int64_t cin = wrap_delta;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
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
        patch_blk(b0, cin);
        if (two_per_t && (b0 + 1) < num_blocks) {
            const int64_t cin1 = eval_fcm(m0, cin);
            patch_blk(b0 + 1, cin1);
        }
    }
}

// 2-Kernel Split for 1024 < num_blocks <= 4096 (0 serial loop, 0 CALL, 0 MUFU!)
template<bool IsPow2Radix>
__global__ __launch_bounds__(512, 2) void resolve_block_cin_general_kernel(
    int32_t* __restrict__ digits_i32, const FastCarryMap* __restrict__ block_maps,
    int64_t* __restrict__ block_cin_out, const S128* __restrict__ w_top_in,
    int low, int active, int num_blocks, int chunk, int active_chunks,
    int g, FastDiv32 fd, FastDiv64 fd_D, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t rad32 = fd.rad, mask = rad32 - 1u, half_u = rad32 >> 1;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int start = tid * chunk;
    const int end = min(num_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[16];
    __shared__ int64_t sh_wrap_delta;

    FastCarryMap v{0ll, INT64_MAX};
    if (start < end) {
        v = block_maps[start];
        for (int i = start + 1; i < end; ++i) v = compose_fcm(v, block_maps[i]);
    }
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_chunks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if (warp == 0 && lane == num_warps - 1) {
        const int64_t carry_end = eval_fcm(wa, 0ll);
        const S128 c_out = s128_add_i64(*w_top_in, carry_end);
        int64_t q_top = 0ll, r_top = 0ll;
        s128_divmod_centered_gm(c_out, fd_D, q_top, r_top);
        const int64_t wrap_delta = (c == -1) ? q_top : -q_top;
        sh_wrap_delta = wrap_delta;
        const int64_t extra_wrap = eval_fcm(wa, wrap_delta) - carry_end;
        int64_t r_final = r_top + extra_wrap;
        for (int j = 0; j < active - low; ++j) {
            const int64_t vp = r_final + static_cast<int64_t>(half_u);
            uint32_t u = 0u;
            if constexpr (IsPow2Radix) { u = static_cast<uint32_t>(vp) & mask; r_final = vp >> g; }
            else { r_final = divmod_i64_barrett_fast(vp, rad32, fd.recip64, u); }
            digits_i32[low + j] = static_cast<int32_t>(u) - half_i;
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (start < end) {
        const int64_t wrap_delta = sh_wrap_delta;
        int64_t cin = wrap_delta;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
        for (int i = start; i < end; ++i) {
            block_cin_out[i] = cin;
            if (i + 1 < end) cin = eval_fcm(block_maps[i], cin);
        }
    }
}

template<bool IsPow2Radix, int BlockLimbs>
__global__ __launch_bounds__(64, 8) void patch_blocks_general_kernel(
    int32_t* __restrict__ digits_i32, const int64_t* __restrict__ block_cin,
    int low, int num_blocks, int g, FastDiv32 fd) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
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

// Zero-alloc decode helper: copy balanced digits_i32[0..active-1] -> (r0, r1) with upper zeroing (0 NTTs!)
__global__ void load_decode_identity_kernel(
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

// ==================== HOST PLANNING, CONVERSIONS & LAYOUT AUTOTUNER ====================
struct GeneralPlan {
    int g = 0, low = 0, top_d = 0, active = 0, outer_m = 1, pow2_log = 0, len = 0, exact_pos = 3;
    bool is_pow2_radix = false;
    bool three_digit = false;
    uint64_t radix = 0, D = 0;
    uint64_t bias_u64 = 0, neg_shift_u64 = 0;
    uint32_t Bp = 0;
};

inline bool select_general_plan(uint64_t k, uint64_t b, uint64_t n, int force_g, GeneralPlan& out) {
    if (k == 0 || b < 2 || n < 128 || b > 900000000ull) return false;
    int best_L = std::numeric_limits<int>::max();
    GeneralPlan best{};
    const bool is_b2 = (b == 2);
    constexpr uint64_t kMaxActive = 3ull * (1ull << 19); // 1,572,864 -> covers KBBPS up to b = 1,225,514!
    using u128_t = boost::multiprecision::uint128_t;

    uint64_t rad = 1;
    for (int cg = 1; cg <= 32; ++cg) {
        if (rad > (1ull << 25) / b) break;
        rad *= b;
        if (force_g > 0 && cg != force_g) continue;
        if (force_g == 0 && rad < 16384ull && rad <= (1ull << 25) / b) continue;
        if (rad >= (1ull << 25)) break;
        const uint64_t clow = n / static_cast<uint64_t>(cg);
        if (clow < 8 || clow > kMaxActive) continue;
        const int crem = static_cast<int>(n % static_cast<uint64_t>(cg));
        uint64_t brem = 1;
        bool ov = false;
        for (int i = 0; i < crem; ++i) {
            if (brem > UINT32_MAX / b) { ov = true; break; }
            brem *= b;
        }
        if (ov || k > UINT32_MAX / brem) continue;
        const uint64_t cD = k * brem;
        if (cD == 0 || cD >= (KBN_OPT_SMALL_QUOT ? 0xFFFF0000ull : (1ull << 32))) continue;

        // Exact balanced capacity for r_final in [-(D>>1)-1, ((D-1)>>1)+1]
        const uint64_t half_r = rad >> 1;
        const uint64_t max_d = rad - 1ull - half_r;
        int ctop = 1;
        {
            u128_t geom = 1, rpow_t = 1;
            const u128_t need_neg = u128_t(cD >> 1) + 1;
            const u128_t need_pos = u128_t((cD - 1ull) >> 1) + 1;
            while (u128_t(half_r) * geom < need_neg || u128_t(max_d) * geom < need_pos) {
                rpow_t *= rad;
                geom += rpow_t;
                ++ctop;
            }
        }
        const uint64_t cact = clow + static_cast<uint64_t>(ctop);
        if (cact > kMaxActive) continue;

        // Exact balanced signed 2-prime CRT bound: active * floor(rad/2)^2 <= kHalfP0P1
        const u128_t max_cj_128 = u128_t(cact) * u128_t(half_r) * u128_t(half_r);
        if (max_cj_128 > u128_t(kHalfP0P1)) continue;
        const uint64_t max_cj = static_cast<uint64_t>(max_cj_128);

        // Single-digit BIAS = Bp * rad^p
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
        const uint64_t bias_u64 = static_cast<uint64_t>(bias128);
        const uint64_t neg_shift_u64 = bias_u64 - kP0P1; // wrapping two's-complement!
        const uint32_t Bp = static_cast<uint32_t>(bp128);
        if (Bp == 0u || Bp >= rad) continue;

        const int ep = (rad >= 131072ull) ? 2 : 3;
        if (ep == 3 && rad > 1600000ull) continue;
        const u128_t r_pow = (ep == 2) ? rad_p2 : rad_p3;
        if (r_pow <= u128_t(cD) * 4 + 64) continue;
        // Also guard int64 unscaled fold: (cD + 2) * (rad + 4) < 2^61
        if (u128_t(cD + 2ull) * u128_t(rad + 4ull) >= (u128_t(1) << 61)) continue;

        const int ms[3] = {1, 3, 5};
        for (int mi = 0; mi < 3; ++mi) {
            int om = ms[mi];
            int s = (2 * cact >= 512) ? 9 : 7;
            while (static_cast<uint64_t>(om) * (1ull << s) < 2 * cact) ++s;
            if (s > 21) continue;
            if (om == 3 && s > 20) continue;
            if (om == 5 && s > 19) continue;
            const int L = om * (1 << s);
            if (L < best_L || (L == best_L && om < best.outer_m) ||
                (L == best_L && om == best.outer_m && cg > best.g)) {
                best_L = L;
                best.g = cg; best.low = static_cast<int>(clow); best.top_d = ctop;
                best.active = static_cast<int>(cact); best.outer_m = om; best.pow2_log = s;
                best.len = L; best.exact_pos = ep; best.is_pow2_radix = is_b2;
                best.three_digit = is_3d; best.radix = rad; best.D = cD;
                best.bias_u64 = bias_u64; best.neg_shift_u64 = neg_shift_u64; best.Bp = Bp;
            }
        }
        (void)max_cj;
    }
    if (best_L == std::numeric_limits<int>::max()) return false;
    out = best;
    return true;
}

inline cpp_int fast_pow_u64(uint64_t b, uint64_t n) {
    if (b > 0 && (b & (b - 1ull)) == 0) {
        unsigned sh = 0; uint64_t tb = b; while ((tb >>= 1) != 0) ++sh;
        return cpp_int(1) << (static_cast<size_t>(sh) * static_cast<size_t>(n));
    }
    cpp_int r = 1, base = b;
    while (n) {
        if (n & 1ull) r = (r == 1) ? base : fast_redc::fast_mul_cpu(r, base);
        n >>= 1;
        if (n) base = fast_redc::fast_mul_cpu(base, base);
    }
    return r;
}

// Fast O(1)-pow-lookup divide-and-conquer base-rad conversion to cpp_int!
inline cpp_int digits_to_cpp_int(const std::vector<uint32_t>& d, int count, uint64_t rad, bool is_pow2, int g) {
    if (is_pow2) {
        std::vector<uint32_t> sub(d.begin(), d.begin() + count);
        return limbs_to_z(sub, g);
    }
    std::vector<cpp_int> pows;
    pows.push_back(cpp_int(rad)); // pows[k] = rad^(2^k)
    auto get_pow2 = [&](int bit) -> const cpp_int& {
        while (static_cast<int>(pows.size()) <= bit) {
            pows.push_back(fast_redc::fast_mul_cpu(pows.back(), pows.back()));
        }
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

// Convert balanced signed int32_t digits -> canonical unsigned [0, N) uint32_t digits in O(active) on host!
inline int balanced_to_canonical_unsigned(
    const std::vector<int32_t>& bal, std::vector<uint32_t>& out,
    int low, int active, uint64_t rad, uint64_t D, int c) {
    out.assign(static_cast<size_t>(active), 0u);
    const int64_t rad64 = static_cast<int64_t>(rad);
    int64_t carry = 0;
    for (int i = 0; i < low; ++i) {
        int64_t v = static_cast<int64_t>(bal[i]) + carry;
        int64_t q = v / rad64;
        int64_t r = v - q * rad64;
        if (r < 0) { r += rad64; --q; }
        out[i] = static_cast<uint32_t>(r);
        carry = q;
    }
    int64_t top_v = 0;
    for (int i = active - 1; i >= low; --i) top_v = top_v * rad64 + static_cast<int64_t>(bal[i]);
    top_v += carry;

    auto add_n = [&]() {
        int64_t cy = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = static_cast<int64_t>(out[i]) + ni + cy;
            if (v >= rad64) { v -= rad64; cy = 1ll; }
            else cy = 0ll;
            out[i] = static_cast<uint32_t>(v);
        }
        top_v += static_cast<int64_t>((c == 1) ? D : (D - 1ull)) + cy;
    };
    auto cmp_n = [&]() -> int {
        if (c == 1) {
            if (top_v != static_cast<int64_t>(D)) return (top_v > static_cast<int64_t>(D)) ? 1 : -1;
            for (int i = low - 1; i >= 1; --i) if (out[i] != 0u) return 1;
            return (out[0] > 1u) ? 1 : (out[0] == 1u ? 0 : -1);
        } else {
            if (top_v != static_cast<int64_t>(D - 1ull)) return (top_v > static_cast<int64_t>(D - 1ull)) ? 1 : -1;
            for (int i = low - 1; i >= 0; --i) if (out[i] != static_cast<uint32_t>(rad - 1ull)) return -1;
            return 0;
        }
    };
    auto sub_n = [&]() {
        int64_t borrow = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = static_cast<int64_t>(out[i]) - ni - borrow;
            if (v < 0) { v += rad64; borrow = 1ll; }
            else borrow = 0ll;
            out[i] = static_cast<uint32_t>(v);
        }
        top_v -= static_cast<int64_t>((c == 1) ? D : (D - 1ull)) + borrow;
    };

    int adj = 0;
    while (top_v < 0) { add_n(); ++adj; }
    while (cmp_n() >= 0) { sub_n(); ++adj; }
    uint64_t rem = static_cast<uint64_t>(top_v);
    for (int i = low; i < active; ++i) {
        out[i] = static_cast<uint32_t>(rem % rad);
        rem /= rad;
    }
    return adj;
}

// Convert unsigned [0, N) uint32_t digits -> balanced signed [-half, rad-1-half] int32_t digits in O(active)!
inline void unsigned_to_balanced_digits(
    const std::vector<uint32_t>& u, std::vector<int32_t>& bal,
    int low, int active, uint64_t rad, uint64_t D, int c) {
    bal.assign(static_cast<size_t>(active), 0);
    const int64_t rad64 = static_cast<int64_t>(rad);
    const int64_t half64 = static_cast<int64_t>(rad >> 1);
    const int64_t max_d = rad64 - 1ll - half64;
    // First shift X into [-N/2, +N/2] by subtracting N if top > D/2, guaranteeing top_v fits inside balanced top_d!
    std::vector<int64_t> tmp(static_cast<size_t>(active));
    for (int i = 0; i < active; ++i) tmp[i] = static_cast<int64_t>(u[i]);
    int64_t top_v = 0;
    for (int i = active - 1; i >= low; --i) top_v = top_v * rad64 + tmp[i];
    if (top_v > static_cast<int64_t>(D >> 1)) {
        int64_t borrow = (c == 1) ? 1ll : 0ll;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0ll : (rad64 - 1ll);
            int64_t v = tmp[i] - ni - borrow;
            if (v < 0) { v += rad64; borrow = 1ll; }
            else borrow = 0ll;
            tmp[i] = v;
        }
        top_v -= static_cast<int64_t>((c == 1) ? D : (D - 1ull)) + borrow;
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
    for (int i = low; i < active; ++i) {
        int64_t vp = top_v + half64;
        int64_t q = vp / rad64;
        int64_t r = vp - q * rad64;
        if (r < 0) { r += rad64; --q; }
        bal[i] = static_cast<int32_t>(r - half64);
        top_v = q;
    }
}

// ==================== SHARED PRIMESEEKER ATOMIC LAYOUT CACHE & MODE ====================
struct GprpsLayoutChoice {
    int tile_log = 11;
    int fold_blk_limbs = 256;
    bool tile_occ3 = false;
    double us_per_sq = 0.0;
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

inline std::string resolve_layout_cache_path(const char* default_filename = "gprps_layout_cache_v1.txt") {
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
        return (p / default_filename).u8string();
    }
    return raw;
}

inline std::string sanitize_gpu_name(const char* name) {
    std::string gpu;
    for (const char* p = name; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isalnum(c) || c == '-' || c == '_') gpu.push_back(static_cast<char>(c));
        else if (gpu.empty() || gpu.back() != '_') gpu.push_back('_');
    }
    while (!gpu.empty() && gpu.back() == '_') gpu.pop_back();
    return gpu.empty() ? std::string("GPU") : gpu;
}

inline std::string make_gprps_layout_key(
    const cudaDeviceProp& prop, const GeneralPlan& cfg, const std::string& mode) {
    std::ostringstream oss;
    oss << "gprps_v3|" << sanitize_gpu_name(prop.name)
        << "|cc" << prop.major << prop.minor
        << "|sm" << prop.multiProcessorCount
        << "|om" << cfg.outer_m
        << "|s" << cfg.pow2_log
        << "|p2" << (cfg.is_pow2_radix ? 1 : 0)
        << "|" << mode;
    return oss.str();
}

inline std::mutex& gprps_layout_cache_mutex() { static std::mutex m; return m; }
inline std::unordered_map<std::string, GprpsLayoutChoice>& gprps_layout_mem_cache() {
    static std::unordered_map<std::string, GprpsLayoutChoice> mp;
    return mp;
}

inline bool parse_gprps_layout_val(const std::string& val, GprpsLayoutChoice& out) {
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos <= val.size()) {
        size_t comma = val.find(',', pos);
        if (comma == std::string::npos) { parts.push_back(val.substr(pos)); break; }
        parts.push_back(val.substr(pos, comma - pos));
        pos = comma + 1;
    }
    if (parts.size() < 3) return false;
    try {
        const int tl = std::stoi(parts[0]);
        const int fb = std::stoi(parts[1]);
        const int o3 = std::stoi(parts[2]);
        const double us = (parts.size() >= 4) ? std::stod(parts[3]) : 0.0;
        if (tl < 9 || tl > 12) return false;
        if (fb != 128 && fb != 256 && fb != 512 && fb != 1024) return false;
        if (o3 != 0 && o3 != 1) return false;
        out = GprpsLayoutChoice{tl, fb, o3 == 1, us};
        return true;
    } catch (...) { return false; }
}

inline bool lookup_gprps_layout_cache(const std::string& key, GprpsLayoutChoice& out, std::string& source_tag) {
    {
        std::lock_guard<std::mutex> lk(gprps_layout_cache_mutex());
        const auto it = gprps_layout_mem_cache().find(key);
        if (it != gprps_layout_mem_cache().end()) { out = it->second; source_tag = "mem-hit"; return true; }
    }
    const std::string path = resolve_layout_cache_path("gprps_layout_cache_v1.txt");
    if (path.empty()) return false;
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) return false;
    std::string line;
    bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        if (eq == key.size() && line.compare(0, eq, key) == 0) {
            GprpsLayoutChoice parsed{};
            if (parse_gprps_layout_val(line.substr(eq + 1), parsed)) { out = parsed; found = true; }
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(gprps_layout_cache_mutex());
        gprps_layout_mem_cache()[key] = out;
        source_tag = "disk-hit";
    }
    return found;
}

inline bool save_gprps_layout_cache_atomic(const std::string& key, const GprpsLayoutChoice& choice) {
    {
        std::lock_guard<std::mutex> lk(gprps_layout_cache_mutex());
        gprps_layout_mem_cache()[key] = choice;
    }
    const std::string path_str = resolve_layout_cache_path("gprps_layout_cache_v1.txt");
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
                const size_t eq = line.find('=');
                if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) continue;
                kept.push_back(std::move(line));
            }
        }
        std::ostringstream entry;
        entry << key << "=" << choice.tile_log << "," << choice.fold_blk_limbs << ","
              << (choice.tile_occ3 ? 1 : 0) << "," << std::fixed << std::setprecision(3) << choice.us_per_sq;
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
            if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                ok = true; break;
            }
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

// ==================== FastGeneralEngine ====================
struct FastGeneralEngine {
    GeneralPlan cfg;
    int c = -1;
    int fold_blk_limbs = 256;
    int num_blocks = 1;
    int sm_count = 24;
    FastDiv32 fd_rad{};
    FastDiv64 fd_D{};
    NttPlan ntt;
    uint8_t* work_slab = nullptr;
    std::vector<void*> extra_allocs;
    int32_t* digits_i32 = nullptr;
    uint32_t *r0 = nullptr, *r1 = nullptr;
    FastCarryMap* block_maps = nullptr;
    int64_t* block_cin = nullptr;
    S128* w_top_dev = nullptr;
    uint32_t* done_cnt_dev = nullptr;

    template<typename T>
    T* dmalloc(size_t cnt) {
        T* p = nullptr; fast_redc::ck(cudaMalloc(&p, cnt * sizeof(T)), "gprps dmalloc");
        extra_allocs.push_back(p); return p;
    }

    static int choose_fallback_fold_blk(int low, int sm_cnt) {
        const int opts[4] = {128, 256, 512, 1024};
        for (int b : opts) {
            const int nb = std::max(1, (low + b - 1) / b);
            if (nb <= 1024 && (b == 1024 || nb <= sm_cnt * 6)) return b;
        }
        return 1024;
    }

    static void launch_fold_on(
        const GeneralPlan& cfg, int c, int fold_blk, int nb, const FastDiv32& fd_rad, const FastDiv64& fd_D,
        const uint32_t* r0, const uint32_t* r1, int32_t* dig, FastCarryMap* bmaps, int64_t* bcin, S128* wtop,
        uint32_t* done_cnt, bool scaled, uint32_t scale_w, cudaStream_t stream) {
        const int cc = 2 * cfg.active - 1;
        auto go = [&](auto pow2_tag, auto sc_tag, auto d3_tag, auto blk_tag) {
            constexpr bool P2 = decltype(pow2_tag)::value;
            constexpr bool SC = decltype(sc_tag)::value;
            constexpr bool D3 = decltype(d3_tag)::value;
            constexpr int BL = decltype(blk_tag)::value;
            const int grid_fold = KBN_OPT_CONCURRENT_WTOP ? (nb + 1) : nb;
            crt_mont_fold_general_kernel<P2, SC, D3, BL><<<grid_fold, BL >> 2, 0, stream>>>(
                r0, r1, dig, bmaps, wtop, done_cnt, cfg.low, cfg.active, cc, nb,
                cfg.g, fd_rad, fd_D, cfg.exact_pos, cfg.D, c, scale_w,
                cfg.bias_u64, cfg.neg_shift_u64, cfg.Bp);
            if (nb <= 1024) {
#if !KBN_OPT_ATOMIC_RESOLVE
                const int active_t = (nb > 512) ? ((nb + 1) >> 1) : nb;
                const int rth = std::max(32, std::min(512, ((active_t + 31) / 32) * 32));
                resolve_and_patch_general_kernel<P2, BL><<<1, rth, 0, stream>>>(
                    dig, bmaps, wtop, cfg.low, cfg.active, nb, cfg.g, fd_rad, fd_D, c);
#endif
            } else {
                const int chunk = (nb + 511) / 512;
                const int active_chunks = (nb + chunk - 1) / chunk;
                resolve_block_cin_general_kernel<P2><<<1, 512, 0, stream>>>(
                    dig, bmaps, bcin, wtop, cfg.low, cfg.active, nb, chunk, active_chunks, cfg.g, fd_rad, fd_D, c);
                patch_blocks_general_kernel<P2, BL><<<(nb + 63) / 64, 64, 0, stream>>>(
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

    void init(const GeneralPlan& plan, int sign_c, bool allow_autotune = true, bool use_graphs = true,
              bool cache_allowed = true, cudaStream_t stream = nullptr) {
        release();
        cfg = plan; c = sign_c;
        fd_rad = make_fast_div32(static_cast<uint32_t>(cfg.radix));
        fd_D = make_fast_div64(cfg.D);

        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm_count = std::max(1, prop.multiProcessorCount);

        // Allocate single contiguous 256-byte-aligned working slab (sized for min fold_blk=128 -> max num_blocks)
        const int max_nb = std::max(1, (cfg.low + 127) / 128);
        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        const size_t sz_dig = align256(static_cast<size_t>(cfg.active) * sizeof(int32_t));
        const size_t sz_r   = align256(static_cast<size_t>(cfg.len) * sizeof(uint32_t));
        const size_t sz_bm  = align256(static_cast<size_t>(max_nb) * sizeof(FastCarryMap));
        const size_t sz_bc  = align256(static_cast<size_t>(max_nb) * sizeof(int64_t));
        const size_t sz_wt  = align256(sizeof(S128));
        const size_t sz_dc  = align256(sizeof(uint32_t));
        const size_t slab_bytes = sz_dig + 2 * sz_r + sz_bm + sz_bc + sz_wt + sz_dc;
        fast_redc::ck(cudaMalloc(&work_slab, slab_bytes), "gprps work slab");
        uint8_t* ptr = work_slab;
        digits_i32   = reinterpret_cast<int32_t*>(ptr); ptr += sz_dig;
        r0           = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        r1           = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        block_maps   = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_bm;
        block_cin    = reinterpret_cast<int64_t*>(ptr); ptr += sz_bc;
        w_top_dev    = reinterpret_cast<S128*>(ptr); ptr += sz_wt;
        done_cnt_dev = reinterpret_cast<uint32_t*>(ptr);
        fast_redc::ck(cudaMemsetAsync(done_cnt_dev, 0, sizeof(uint32_t), stream ? stream : cudaStreamPerThread), "gprps dc clr");

        const std::string layout_mode = detect_layout_mode();
        const bool is_mps = (layout_mode == "mps");
        const bool no_auto_env = (std::getenv("GPRPS_NO_AUTOTUNE") && std::atoi(std::getenv("GPRPS_NO_AUTOTUNE")) != 0);
        int forced_tl = 0, forced_fb = 0, forced_o3 = -1;
        if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) {
            int v = std::atoi(ft); if (v >= 9 && v <= 12 && v <= cfg.pow2_log) forced_tl = v;
        }
        if (const char* ff = std::getenv("GPRPS_FORCE_FOLD_BLK")) {
            int v = std::atoi(ff); if (v == 128 || v == 256 || v == 512 || v == 1024) forced_fb = v;
        }
        if (const char* fo = std::getenv("GPRPS_FORCE_OCC3")) forced_o3 = (std::atoi(fo) != 0) ? 1 : 0;

        // Candidate fold_blk_limbs (2..3 points)
        std::vector<int> fb_cands;
        if (forced_fb != 0) {
            fb_cands.push_back(forced_fb);
        } else {
            for (int b : {128, 256, 512, 1024}) {
                const int nb = std::max(1, (cfg.low + b - 1) / b);
                if (nb > 4096) continue;
                if (cfg.low <= 35000 && b > (is_mps ? 512 : 256)) continue;
                if (cfg.low > 35000 && cfg.low <= 100000 && b > 512) continue;
                if (cfg.low > 100000 && cfg.low <= 300000 && b < 256) continue;
                if (cfg.low > 300000 && b < (cfg.low <= 600000 ? 256 : 512)) continue;
                fb_cands.push_back(b);
            }
            if (fb_cands.empty()) fb_cands.push_back(choose_fallback_fold_blk(cfg.low, sm_count));
        }

        // Candidate (tile_log, occ3) (1..4 points)
        std::vector<std::pair<int, bool>> ntt_cands;
        if (cfg.pow2_log >= 9) {
            std::vector<int> tl_raw;
            if (forced_tl != 0) {
                tl_raw.push_back(forced_tl);
            } else {
                bool any_3pass = false;
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > cfg.pow2_log) continue;
                    const int Gu = cfg.pow2_log - tl;
                    if (Gu == 0 || top_fused_supported(cfg.outer_m, Gu, tl)) any_3pass = true;
                }
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > cfg.pow2_log) continue;
                    const int Gu = cfg.pow2_log - tl;
                    const bool is_3p = (Gu == 0) || top_fused_supported(cfg.outer_m, Gu, tl);
                    if (any_3pass && !is_3p) continue;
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
                if (tl <= 10 || !KBN_OPT_TILE_LB) {
                    ntt_cands.push_back({tl, false});
                } else if (forced_o3 != -1) {
                    ntt_cands.push_back({tl, forced_o3 == 1});
                } else {
                    const int t_ctas = (cfg.len >> tl) * 2;
                    ntt_cands.push_back({tl, false});
                    if (t_ctas > sm_count * 2 || is_mps) ntt_cands.push_back({tl, true});
                }
            }
        }

        const bool fully_auto = (forced_tl == 0 && forced_fb == 0 && forced_o3 == -1);
        const std::string cache_key = make_gprps_layout_key(prop, cfg, layout_mode);
        GprpsLayoutChoice chosen{};
        chosen.tile_log = ntt_cands.empty() ? cfg.pow2_log : ntt_cands[0].first;
        chosen.tile_occ3 = ntt_cands.empty() ? false : ntt_cands[0].second;
        chosen.fold_blk_limbs = fb_cands[0];

        auto in_cands = [&](const GprpsLayoutChoice& lc) {
            bool ok_fb = std::find(fb_cands.begin(), fb_cands.end(), lc.fold_blk_limbs) != fb_cands.end();
            bool ok_ntt = ntt_cands.empty();
            for (const auto& nc : ntt_cands) if (nc.first == lc.tile_log && nc.second == lc.tile_occ3) ok_ntt = true;
            return ok_fb && ok_ntt;
        };

        std::string cache_tag = "single";
        bool need_tune = allow_autotune && use_graphs && !no_auto_env && (cfg.pow2_log >= 9) &&
                         (fb_cands.size() > 1 || ntt_cands.size() > 1);
        if (need_tune && fully_auto && cache_allowed && lookup_gprps_layout_cache(cache_key, chosen, cache_tag) && in_cands(chosen)) {
            need_tune = false;
        }

        if (need_tune) {
            // 2-Stage Factored K-Way Self-Concurrent Palindrome Microbenchmark!
            const auto tune_t0 = std::chrono::steady_clock::now();
            int tune_streams = 1;
            if (is_mps) {
                tune_streams = (cfg.len <= 65536) ? 8 : ((cfg.len <= 196608) ? 6 : ((cfg.len <= 1048576) ? 4 : 2));
                if (const char* pct_env = std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")) {
                    const int pct = std::atoi(pct_env);
                    if (pct > 0 && pct < 50) tune_streams = std::min(tune_streams, 2);
                }
                if (const char* env_ks = std::getenv("GPRPS_MPS_TUNE_STREAMS")) {
                    const int v = std::atoi(env_ks); if (v >= 1 && v <= 8) tune_streams = v;
                }
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    while (tune_streams > 1 && static_cast<size_t>(tune_streams - 1) * slab_bytes > std::min<size_t>(free_b / 16u, 64ull << 20))
                        --tune_streams;
                }
            }

            struct TuneCtx {
                cudaStream_t st = nullptr;
                int32_t* dig = nullptr;
                uint32_t *r0 = nullptr, *r1 = nullptr;
                FastCarryMap* bm = nullptr;
                int64_t* bc = nullptr;
                S128* wt = nullptr;
                uint32_t* dc = nullptr;
                cudaEvent_t done_ev = nullptr;
            };
            std::vector<TuneCtx> ctxs(static_cast<size_t>(tune_streams));
            uint8_t* extra_slab = nullptr;
            cudaStream_t own_st0 = nullptr;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            auto cleanup_tune = [&]() noexcept {
                for (size_t s = 1; s < ctxs.size(); ++s) {
                    if (ctxs[s].done_ev) cudaEventDestroy(ctxs[s].done_ev);
                    if (ctxs[s].st) cudaStreamDestroy(ctxs[s].st);
                }
                if (extra_slab) cudaFree(extra_slab);
                if (own_st0) cudaStreamDestroy(own_st0);
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
            };
            try {
                fast_redc::ck(cudaEventCreate(&ev0), "tune ev0");
                fast_redc::ck(cudaEventCreate(&ev1), "tune ev1");
                if (stream) ctxs[0].st = stream;
                else { fast_redc::ck(cudaStreamCreateWithFlags(&own_st0, cudaStreamNonBlocking), "tune st0"); ctxs[0].st = own_st0; }
                ctxs[0].dig = digits_i32; ctxs[0].r0 = r0; ctxs[0].r1 = r1;
                ctxs[0].bm = block_maps; ctxs[0].bc = block_cin; ctxs[0].wt = w_top_dev; ctxs[0].dc = done_cnt_dev;
                if (tune_streams > 1) {
                    fast_redc::ck(cudaMalloc(&extra_slab, slab_bytes * static_cast<size_t>(tune_streams - 1)), "tune extra slab");
                    for (int s = 1; s < tune_streams; ++s) {
                        fast_redc::ck(cudaStreamCreateWithFlags(&ctxs[s].st, cudaStreamNonBlocking), "tune st");
                        fast_redc::ck(cudaEventCreateWithFlags(&ctxs[s].done_ev, cudaEventDisableTiming), "tune ev");
                        uint8_t* p = extra_slab + slab_bytes * static_cast<size_t>(s - 1);
                        ctxs[s].dig = reinterpret_cast<int32_t*>(p); p += sz_dig;
                        ctxs[s].r0  = reinterpret_cast<uint32_t*>(p); p += sz_r;
                        ctxs[s].r1  = reinterpret_cast<uint32_t*>(p); p += sz_r;
                        ctxs[s].bm  = reinterpret_cast<FastCarryMap*>(p); p += sz_bm;
                        ctxs[s].bc  = reinterpret_cast<int64_t*>(p); p += sz_bc;
                        ctxs[s].wt  = reinterpret_cast<S128*>(p); p += sz_wt;
                        ctxs[s].dc  = reinterpret_cast<uint32_t*>(p);
                    }
                }
                // Init deterministic balanced state (digits[low]=1) on all streams
                std::vector<int32_t> h1(static_cast<size_t>(cfg.active), 0);
                h1[cfg.low] = 1;
                for (int s = 0; s < tune_streams; ++s) {
                    fast_redc::ck(cudaMemcpyAsync(ctxs[s].dig, h1.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, ctxs[s].st), "tune init");
                    fast_redc::ck(cudaMemsetAsync(ctxs[s].dc, 0, sizeof(uint32_t), ctxs[s].st), "tune dc clr");
                    fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "tune init sync");
                }

                const int warm_g = (cfg.len <= 131072) ? 3 : 2;
                const int meas_g = is_mps
                    ? ((cfg.len <= 98304) ? 10 : ((cfg.len <= 327680) ? 6 : 4))
                    : ((cfg.len <= 98304) ? 20 : ((cfg.len <= 327680) ? 12 : 6));
                const int cc = 2 * cfg.active - 1;

                auto time_cand = [&](const NttPlan& np, int fb) -> double {
                    const int nb = std::max(1, (cfg.low + fb - 1) / fb);
                    std::vector<cudaGraph_t> grs(static_cast<size_t>(tune_streams), nullptr);
                    std::vector<cudaGraphExec_t> exs(static_cast<size_t>(tune_streams), nullptr);
                    for (int s = 0; s < tune_streams; ++s) {
                        fast_redc::ck(cudaStreamBeginCapture(ctxs[s].st, cudaStreamCaptureModeThreadLocal), "t cap");
                        for (int k = 0; k < 4; ++k) {
                            np.convolve<true, 3>(reinterpret_cast<const uint32_t*>(ctxs[s].dig), ctxs[s].r0, ctxs[s].r1, nullptr, nullptr, cfg.active, ctxs[s].st, cc);
                            launch_fold_on(cfg, c, fb, nb, fd_rad, fd_D, ctxs[s].r0, ctxs[s].r1, ctxs[s].dig, ctxs[s].bm, ctxs[s].bc, ctxs[s].wt, ctxs[s].dc, false, 1u, ctxs[s].st);
                        }
                        fast_redc::ck(cudaStreamEndCapture(ctxs[s].st, &grs[s]), "t end");
                        fast_redc::ck(cudaGraphInstantiate(&exs[s], grs[s], nullptr, nullptr, 0), "t inst");
                    }
                    for (int w = 0; w < warm_g; ++w)
                        for (int s = 0; s < tune_streams; ++s)
                            fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "t warm");
                    for (int s = 0; s < tune_streams; ++s) fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "t wsync");

                    fast_redc::ck(cudaEventRecord(ev0, ctxs[0].st), "t ev0");
                    for (int s = 1; s < tune_streams; ++s) fast_redc::ck(cudaStreamWaitEvent(ctxs[s].st, ev0, 0), "t join0");
                    for (int m = 0; m < meas_g; ++m)
                        for (int s = 0; s < tune_streams; ++s)
                            fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "t meas");
                    for (int s = 1; s < tune_streams; ++s) {
                        fast_redc::ck(cudaEventRecord(ctxs[s].done_ev, ctxs[s].st), "t done");
                        fast_redc::ck(cudaStreamWaitEvent(ctxs[0].st, ctxs[s].done_ev, 0), "t join1");
                    }
                    fast_redc::ck(cudaEventRecord(ev1, ctxs[0].st), "t ev1");
                    fast_redc::ck(cudaEventSynchronize(ev1), "t sync");
                    float ms = 0.0f;
                    fast_redc::ck(cudaEventElapsedTime(&ms, ev0, ev1), "t elap");
                    for (int s = 0; s < tune_streams; ++s) { cudaGraphExecDestroy(exs[s]); cudaGraphDestroy(grs[s]); }
                    return static_cast<double>(ms);
                };

                // Pre-build unique tile_log NttPlans (at most 3)
                std::unordered_map<int, NttPlan> np_pool;
                for (const auto& nc : ntt_cands) {
                    if (np_pool.find(nc.first) == np_pool.end()) {
                        np_pool[nc.first].init(cfg.outer_m, cfg.pow2_log, nc.first, is_mps, nc.second ? 1 : 0, ctxs[0].st);
                    }
                }

                // Stage A: Fold block-size palindrome sweep
                int best_fb = fb_cands[0];
                if (fb_cands.size() > 1) {
                    const int mid_tl = ntt_cands[ntt_cands.size() / 2].first;
                    NttPlan& np_ref = np_pool[mid_tl];
                    np_ref.tile_occ3 = is_mps && KBN_OPT_TILE_LB && (mid_tl >= 11);
                    std::vector<double> fsum(fb_cands.size(), 0.0);
                    for (size_t i = 0; i < fb_cands.size(); ++i) fsum[i] += time_cand(np_ref, fb_cands[i]);
                    for (size_t i = fb_cands.size(); i-- > 0;) fsum[i] += time_cand(np_ref, fb_cands[i]);
                    size_t bi = 0;
                    for (size_t i = 1; i < fb_cands.size(); ++i) if (fsum[i] < fsum[bi]) bi = i;
                    best_fb = fb_cands[bi];
                }

                // Stage B: (tile_log, occ3) palindrome sweep
                size_t best_ni = 0;
                double best_us = 0.0;
                const double total_sqs = 2.0 * static_cast<double>(meas_g) * 4.0 * static_cast<double>(tune_streams);
                std::vector<double> nsum(ntt_cands.size(), 0.0);
                if (ntt_cands.size() > 1) {
                    for (size_t i = 0; i < ntt_cands.size(); ++i) {
                        NttPlan& np_ref = np_pool[ntt_cands[i].first];
                        np_ref.tile_occ3 = ntt_cands[i].second;
                        nsum[i] += time_cand(np_ref, best_fb);
                    }
                    for (size_t i = ntt_cands.size(); i-- > 0;) {
                        NttPlan& np_ref = np_pool[ntt_cands[i].first];
                        np_ref.tile_occ3 = ntt_cands[i].second;
                        nsum[i] += time_cand(np_ref, best_fb);
                    }
                    for (size_t i = 1; i < ntt_cands.size(); ++i) if (nsum[i] < nsum[best_ni]) best_ni = i;
                    best_us = (nsum[best_ni] * 1000.0) / total_sqs;
                } else {
                    NttPlan& np_ref = np_pool[ntt_cands[0].first];
                    np_ref.tile_occ3 = ntt_cands[0].second;
                    best_us = (time_cand(np_ref, best_fb) * 1000.0) / (total_sqs * 0.5);
                }

                chosen = GprpsLayoutChoice{ntt_cands[best_ni].first, best_fb, ntt_cands[best_ni].second, best_us};
                ntt = std::move(np_pool[chosen.tile_log]);
                ntt.tile_occ3 = chosen.tile_occ3;
                cleanup_tune();

                const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tune_t0).count();
                bool saved_disk = false;
                if (fully_auto && cache_allowed) saved_disk = save_gprps_layout_cache_atomic(cache_key, chosen);
                cache_tag = (fully_auto && cache_allowed) ? (saved_disk ? "miss->saved" : "miss->mem") : "forced-tuned";
                std::cout << "layout-autotune: mode=" << layout_mode
                          << (tune_streams > 1 ? ("(k" + std::to_string(tune_streams) + ")") : "")
                          << ", cache=" << cache_tag
                          << ", selected=t" << chosen.tile_log << "/b" << chosen.fold_blk_limbs << "/o" << (chosen.tile_occ3 ? 3 : 2)
                          << " (" << std::fixed << std::setprecision(2) << chosen.us_per_sq << " us/sq), tune_ms="
                          << std::setprecision(1) << tune_ms << "\n";
            } catch (...) {
                cleanup_tune();
                throw;
            }
        } else {
            if (cache_tag == "disk-hit" || cache_tag == "mem-hit") {
                std::cout << "layout-autotune: mode=" << layout_mode << ", cache=" << cache_tag
                          << ", selected=t" << chosen.tile_log << "/b" << chosen.fold_blk_limbs
                          << "/o" << (chosen.tile_occ3 ? 3 : 2) << "\n";
            }
            if (forced_fb == 0 && cache_tag == "single") chosen.fold_blk_limbs = choose_fallback_fold_blk(cfg.low, sm_count);
            ntt.init(cfg.outer_m, cfg.pow2_log, chosen.tile_log, is_mps, chosen.tile_occ3 ? 1 : 0, stream);
        }

        fold_blk_limbs = chosen.fold_blk_limbs;
        num_blocks = std::max(1, (cfg.low + fold_blk_limbs - 1) / fold_blk_limbs);
    }

    void release() noexcept {
        ntt.release();
        if (work_slab) { cudaFree(work_slab); work_slab = nullptr; }
        for (void* p : extra_allocs) cudaFree(p);
        extra_allocs.clear();
        digits_i32 = nullptr; r0 = nullptr; r1 = nullptr; block_maps = nullptr; block_cin = nullptr; w_top_dev = nullptr;
    }
    ~FastGeneralEngine() { release(); }

    bool can_fuse_scale_w(uint32_t w32) const {
        if (w32 < 2u) return false;
        using u128_t = boost::multiprecision::uint128_t;
        const u128_t r_pow = (cfg.exact_pos == 2)
            ? (u128_t(cfg.radix) * cfg.radix)
            : (u128_t(cfg.radix) * cfg.radix * cfg.radix);
        const u128_t max_val = u128_t(w32) * (cfg.D + 2ull) * (cfg.radix + 16ull);
        const u128_t max_carry = u128_t(w32) * (cfg.D + 16ull) * 2ull + 16ull;
        const u128_t max_wtop = u128_t(w32) * ((cfg.D >> 1) + 4ull) * ((cfg.D >> 1) + 4ull);
        const bool q32_ok = (!KBN_OPT_SMALL_QUOT) || (u128_t(w32) * (cfg.D + 16ull) < u128_t(0xFFFF0000ull));
        return q32_ok &&
               (max_val < (u128_t(1) << 61)) &&
               (max_carry < r_pow) &&
               (max_wtop < u128_t(cfg.D) * (1ull << 61));
    }

    void launch_square(cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        ntt.convolve<true, 3>(reinterpret_cast<const uint32_t*>(digits_i32), r0, r1, nullptr, nullptr, cfg.active, stream, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, fd_D, r0, r1, digits_i32, block_maps, block_cin, w_top_dev, done_cnt_dev, false, 1u, stream);
    }
    void launch_square_scaled(uint32_t scale_w, cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        ntt.convolve<true, 3>(reinterpret_cast<const uint32_t*>(digits_i32), r0, r1, nullptr, nullptr, cfg.active, stream, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, fd_D, r0, r1, digits_i32, block_maps, block_cin, w_top_dev, done_cnt_dev, true, scale_w, stream);
    }
    void launch_mul_cached(const uint32_t* m0, const uint32_t* m1, cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        ntt.convolve<false, 3>(reinterpret_cast<const uint32_t*>(digits_i32), r0, r1, m0, m1, cfg.active, stream, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, fd_D, r0, r1, digits_i32, block_maps, block_cin, w_top_dev, done_cnt_dev, false, 1u, stream);
    }
    void launch_mul_small(uint32_t witness, cudaStream_t stream) const {
        auto go = [&](auto p2_tag, auto blk_tag) {
            constexpr bool P2 = decltype(p2_tag)::value;
            constexpr int BL = decltype(blk_tag)::value;
            mul_small_block_kernel<P2, BL><<<num_blocks, BL >> 2, 0, stream>>>(
                digits_i32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks, cfg.g, fd_rad, cfg.exact_pos, witness);
            if (num_blocks <= 1024) {
                const int active_t = (num_blocks > 512) ? ((num_blocks + 1) >> 1) : num_blocks;
                const int rth = std::max(32, std::min(512, ((active_t + 31) / 32) * 32));
                resolve_and_patch_general_kernel<P2, BL><<<1, rth, 0, stream>>>(
                    digits_i32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks, cfg.g, fd_rad, fd_D, c);
            } else {
                const int chunk = (num_blocks + 511) / 512;
                const int active_chunks = (num_blocks + chunk - 1) / chunk;
                resolve_block_cin_general_kernel<P2><<<1, 512, 0, stream>>>(
                    digits_i32, block_maps, block_cin, w_top_dev, cfg.low, cfg.active, num_blocks, chunk, active_chunks, cfg.g, fd_rad, fd_D, c);
                patch_blocks_general_kernel<P2, BL><<<(num_blocks + 63) / 64, 64, 0, stream>>>(
                    digits_i32, block_cin, cfg.low, num_blocks, cfg.g, fd_rad);
            }
        };
        auto disp = [&](auto p2) {
            if (fold_blk_limbs == 128)      go(p2, std::integral_constant<int, 128>{});
            else if (fold_blk_limbs == 256) go(p2, std::integral_constant<int, 256>{});
            else if (fold_blk_limbs == 512) go(p2, std::integral_constant<int, 512>{});
            else                            go(p2, std::integral_constant<int, 1024>{});
        };
        if (cfg.is_pow2_radix) disp(std::true_type{});
        else                   disp(std::false_type{});
    }

    void upload_mont_one(cudaStream_t stream) const {
        std::vector<int32_t> h(static_cast<size_t>(cfg.active), 0);
        h[cfg.low] = 1;
        fast_redc::ck(cudaMemcpyAsync(digits_i32, h.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, stream), "up mont1");
    }

    // Zero-alloc, 0-NTT decode: REDC(X_mont * 1) directly via load_decode_identity + 1 fold pass!
    void decode_to_host_balanced(std::vector<int32_t>& out, cudaStream_t stream) const {
        const int cc = 2 * cfg.active - 1;
        load_decode_identity_kernel<<<(cc + 255) / 256, 256, 0, stream>>>(digits_i32, r0, r1, cfg.active, cc);
        launch_fold_on(cfg, c, fold_blk_limbs, num_blocks, fd_rad, fd_D, r0, r1, digits_i32, block_maps, block_cin, w_top_dev, done_cnt_dev, false, 1u, stream);
        out.resize(static_cast<size_t>(cfg.active));
        fast_redc::ck(cudaMemcpyAsync(out.data(), digits_i32, static_cast<size_t>(cfg.active) * 4, cudaMemcpyDeviceToHost, stream), "dec dl");
        fast_redc::ck(cudaStreamSynchronize(stream), "dec sync");
    }
};

} // namespace gprps_fast
