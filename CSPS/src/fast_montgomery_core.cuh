// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed Balanced-Signed 2.5-Conv Half-Length Montgomery REDC + Hybrid Mixed-Radix 3-Pass NTT Engine (GFPPS v1.7)
// Primes: P0=943718401 (225*2^22+1, g=7), P1=975175681 (465*2^21+1, g=17), inv(P0) mod P1 = 31
// P0*P1 = 920,291,234,367,406,081, Half = 460,145,617,183,703,040 (< 2^59)
#pragma once
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#if defined(CSPS_USE_GMP) && !defined(GFPPS_USE_GMP)
#define GFPPS_USE_GMP
#endif
#ifdef GFPPS_USE_GMP
#include <gmp.h>
#endif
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
#ifndef CSPS_OPT_LAZY_MUL_TILE
#define CSPS_OPT_LAZY_MUL_TILE 1
#endif
#ifndef CSPS_OPT_WIN64_GRAPH
#define CSPS_OPT_WIN64_GRAPH 1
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
    auto ntt = [&](std::vector<uint32_t>& v, bool inv, uint32_t p, uint32_t g) {
        std::vector<uint32_t> ws, wss;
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
    auto run_plane = [&](std::vector<uint32_t>& ap, uint32_t P, uint32_t G, uint32_t NP, uint32_t R2) {
        ntt(ap, false, P, G);
        if (sq) {
            for (size_t i = 0; i < L; ++i) {
                uint32_t v = mont_mul_cpu(ap[i], R2, P, NP);
                ap[i] = mont_mul_cpu(v, ap[i], P, NP);
            }
        } else {
            std::vector<uint32_t> bp(L, 0);
            for (size_t i = 0; i < nb; ++i) bp[i] = lb[i];
            ntt(bp, false, P, G);
            for (size_t i = 0; i < L; ++i) {
                uint32_t v = mont_mul_cpu(ap[i], R2, P, NP);
                ap[i] = mont_mul_cpu(v, bp[i], P, NP);
            }
        }
        ntt(ap, true, P, G);
    };
    if (L >= 65536u) {
        std::thread t1([&]() { run_plane(a1, P1, G1, NP1, R2_1); });
        run_plane(a0, P0, G0, NP0, R2_0);
        t1.join();
    } else {
        run_plane(a0, P0, G0, NP0, R2_0);
        run_plane(a1, P1, G1, NP1, R2_1);
    }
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
static constexpr uint32_t kP2 = 880803841u;   // 105 * 2^23 + 1, g = 26
static constexpr uint32_t kG0 = 7u;
static constexpr uint32_t kG1 = 17u;
static constexpr uint32_t kG2 = 26u;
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

template<> struct PrimeTraits<2> {
    static constexpr uint32_t P = 880803841u;
    static constexpr uint32_t NPRIME = 880803839u;
    static constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    static constexpr uint32_t W4 = 121444121u, W4_S = 592184665u;
    static constexpr uint32_t W4I = 759359720u, W4I_S = 3702782630u;
    static constexpr uint32_t W8_1 = 547680885u, W8_1_S = 2670596312u;
    static constexpr uint32_t W8_3 = 541389217u, W8_3_S = 2639916940u;
    static constexpr uint32_t W8I_1 = 339414624u, W8I_1_S = 1655050355u;
    static constexpr uint32_t W8I_3 = 333122956u, W8I_3_S = 1624370983u;
    static constexpr uint32_t W16_1 = 836988352u, W16_1_S = 4081314626u;
    static constexpr uint32_t W16_3 = 313224560u, W16_3_S = 1527342614u;
    static constexpr uint32_t W16_5 = 636555056u, W16_5_S = 3103963698u;
    static constexpr uint32_t W16_7 = 598721714u, W16_7_S = 2919481116u;
    static constexpr uint32_t W16I_1 = 282082127u, W16I_1_S = 1375486179u;
    static constexpr uint32_t W16I_3 = 244248785u, W16I_3_S = 1191003597u;
    static constexpr uint32_t W16I_5 = 567579281u, W16I_5_S = 2767624681u;
    static constexpr uint32_t W16I_7 = 43815489u, W16I_7_S = 213652669u;
    static constexpr uint32_t INV2 = 440401921u, INV2_S = 2147483650u;
    static constexpr uint32_t K3 = 609793630u, K3_S = 2973469887u;
    static constexpr uint32_t C5_M1 = 220200960u, C5_M1_S = 1073741822u;
    static constexpr uint32_t C5_M2 = 763127070u, C5_M2_S = 3721152946u;
    static constexpr uint32_t C5_A = 690446628u, C5_A_S = 3366749267u;
    static constexpr uint32_t C5_B = 417189810u, C5_B_S = 2034296975u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 170630252u; case 2: return 836988352u; case 3: return 99169475u;
            case 4: return 547680885u; case 5: return 447326900u; case 6: return 313224560u; case 7: return 146049807u;
            case 8: return 121444121u; case 9: return 539295489u; case 10: return 636555056u; case 11: return 833226874u;
            case 12: return 541389217u; case 13: return 815708753u; case 14: return 598721714u; case 15: return 796895405u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 832025608u; case 2: return 4081314626u; case 3: return 483569248u;
            case 4: return 2670596312u; case 5: return 2181251167u; case 6: return 1527342614u; case 7: return 712166677u;
            case 8: return 592184665u; case 9: return 2629707524u; case 10: return 3103963698u; case 11: return 4062972942u;
            case 12: return 2639916940u; case 13: return 3977551248u; case 14: return 2919481116u; case 15: return 3885813779u;
            default: return 4u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) {
        switch (k) {
            case 0: return 1u; case 1: return 83908436u; case 2: return 282082127u; case 3: return 65095088u;
            case 4: return 339414624u; case 5: return 47576967u; case 6: return 244248785u; case 7: return 341508352u;
            case 8: return 759359720u; case 9: return 734754034u; case 10: return 567579281u; case 11: return 433476941u;
            case 12: return 333122956u; case 13: return 781634366u; case 14: return 43815489u; case 15: return 710173589u;
            default: return 1u;
        }
    }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) {
        switch (k) {
            case 0: return 4u; case 1: return 409153516u; case 2: return 1375486179u; case 3: return 317416047u;
            case 4: return 1655050355u; case 5: return 231994353u; case 6: return 1191003597u; case 7: return 1665259771u;
            case 8: return 3702782630u; case 9: return 3582800618u; case 10: return 2767624681u; case 11: return 2113716128u;
            case 12: return 1624370983u; case 13: return 3811398047u; case 14: return 213652669u; case 15: return 3462941687u;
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

// InputMode: 0=in-place r[], 1=unsigned half-zero u32_in[0..active-1], 2=unsigned full u32_in[0..len-1],
//            3=balanced signed half-zero i32_in[0..active-1], 4=balanced signed full i32_in[0..len-1],
//            5=balanced signed 64-bit half-zero i64_in[0..active-1] (|dv| <= 3.5e10, Base-B 1.0-Conv fused DIF!)
template<uint32_t P, int InputMode>
__device__ __forceinline__ uint32_t load_input_elem(
    const uint32_t* __restrict__ u32_in, const uint32_t* __restrict__ r, int idx, int active) {
    if constexpr (InputMode == 1) {
        return (idx < active) ? u32_in[idx] : 0u;
    } else if constexpr (InputMode == 3) {
        if (idx >= active) return 0u;
        const int32_t dv = static_cast<int32_t>(u32_in[idx]);
        return static_cast<uint32_t>(dv + static_cast<int32_t>(P)); // strictly in (0, 2P), 0 branches!
    } else if constexpr (InputMode == 4) {
        const int32_t dv = static_cast<int32_t>(u32_in[idx]);
        return static_cast<uint32_t>(dv + static_cast<int32_t>(P)); // full-length signed (Conv 3 / half NTT)
    } else if constexpr (InputMode == 5) {
        if (idx >= active) return 0u;
        const int64_t dv = reinterpret_cast<const int64_t*>(u32_in)[idx];
        constexpr int64_t BIAS = static_cast<int64_t>(48ULL * static_cast<uint64_t>(P));
        constexpr uint32_t R30 = (1u << 30) - P;
        const uint64_t u = static_cast<uint64_t>(dv + BIAS);
        const uint64_t s = (u & 0x3FFFFFFFULL) + (u >> 30) * static_cast<uint64_t>(R30);
        const uint32_t s2 = static_cast<uint32_t>(s & 0x3FFFFFFFULL) + static_cast<uint32_t>(s >> 30) * R30;
        return s2 - (s2 >> 30) * P; // strictly in [0, 2*P), 0 div!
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

#ifndef FAST_REDC_NTT_PLANES_ONLY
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
#endif // !FAST_REDC_NTT_PLANES_ONLY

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
    if constexpr (R == 1) {
        uint32_t x[Q];
        if constexpr (InputMode == 1 || InputMode == 3) {
            constexpr int QH = Q >> 1;
            #pragma unroll
            for (int i = 0; i < QH; ++i) x[i] = load_input_elem<P, InputMode>(u32_in, r, (i << tile_log) + col, active);
            #pragma unroll
            for (int i = QH; i < Q; ++i) x[i] = 0u;
        } else {
            #pragma unroll
            for (int i = 0; i < Q; ++i) x[i] = load_input_elem<P, InputMode>(u32_in, r, (i << tile_log) + col, active);
        }
        const uint32_t cw = __ldg(&col_w1[col]);
        if constexpr (G == 3) { dft8_dif_const<Tr>(x); apply_r8_twiddles_1root<Tr>(x, cw); }
        else if constexpr (G == 2) { dft4_dif_const<Tr>(x); apply_r4_twiddles_1root<Tr>(x, cw); }
        else { dft2_const<Tr>(x); x[1] = mont_mul_lazy<P, NP>(x[1], cw); }
        #pragma unroll
        for (int i = 0; i < Q; ++i) r[(i << tile_log) + col] = x[i];
        return;
    }
    const uint32_t rc = __ldg(&rad_col[col]);
    for (int row = wid; row < Q; row += R) {
        const int j = (row << tile_log) + col;
        const uint32_t w1 = mont_tw<P, NP>(rc, __ldg(&rad_row[row]));
        if constexpr (R == 3) {
            uint32_t x0 = load_input_elem<P, InputMode>(u32_in, r, j, active);
            uint32_t x1 = load_input_elem<P, InputMode>(u32_in, r, j + pm, active);
            uint32_t x2 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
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
            uint32_t x3 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 3 * pm, active);
            uint32_t x4 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 4 * pm, active);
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
    if constexpr (R == 1) {
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            const int idx = (i << tile_log) + col;
            if (idx < out_limit) r[idx] = x[i];
        }
        return;
    } else {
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
                uint32_t x2 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 2 * pm, active);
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
                uint32_t x3 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 3 * pm, active);
                uint32_t x4 = (InputMode == 1 || InputMode == 3 || InputMode == 5) ? 0u : load_input_elem<P, InputMode>(u32_in, r, j + 4 * pm, active);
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
        for (int t = 0; t < 16; ++t) {
            uint32_t v = shoup_mul2<P>(x[t], scale_inv);
#if CSPS_OPT_LAZY_MUL_TILE
            v = min(v, v - P);
#endif
            r[base + tid + (t << 7)] = v;
        }
        return;
    }
#if CSPS_OPT_LAZY_MUL_TILE
    if constexpr (!Square) {
        dft8_dif_const<Tr, 2>(x); dft8_dif_const<Tr, 2>(x + 8);
    } else {
        dft8_dif_const<Tr, 0>(x); dft8_dif_const<Tr, 0>(x + 8);
    }
#else
    dft8_dif_const<Tr, 0>(x); dft8_dif_const<Tr, 0>(x + 8);
#endif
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
        for (int t = 0; t < 16; ++t) {
            uint32_t v = shoup_mul2<P>(x[t], scale_inv);
#if CSPS_OPT_LAZY_MUL_TILE
            v = min(v, v - P);
#endif
            r[base + tid + (t << 8)] = v;
        }
        return;
    }
#if CSPS_OPT_LAZY_MUL_TILE
    dft16_dif_const<Tr, !Square>(x);
#else
    dft16_dif_const<Tr, false>(x);
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(256, 2) void ntt_tile4096_kernel(
#else
__global__ __launch_bounds__(256, Occ3 ? 3 : 2) void ntt_tile4096_kernel(
#endif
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

inline int select_top_fused_C(int om, int Gu, int tile_log, int sm_count, bool mps_mode = false) {
    if (Gu <= 4) return 32;
    if (Gu == 9 && om == 1) return 16;
    if (Gu == 8 && om == 3) return 8;
    if (Gu == 7 && om == 5) return 16;
    if (tile_log == 9 && Gu >= 6) return 8;
    if (tile_log <= 10 || (om * (1 << Gu) * 128 > 32768) || (Gu == 8 && om == 1)) return 16;
    if (!mps_mode && ((1 << tile_log) >> 5) * 2 < sm_count && Gu >= 5) return 16;
    return 32;
}

inline std::vector<int> valid_top_fused_Cs(int om, int Gu, int tile_log, int sm_count) {
    if (Gu <= 4) return {32};
    if (Gu == 9 && om == 1) return {16};
    if (Gu == 8 && om == 3) return {8};
    if (Gu == 7 && om == 5) return {16};
    if (tile_log == 9 && Gu >= 6) return {8};
    if (sm_count >= 128) {
        if (om == 1 && (Gu == 6 || Gu == 7)) return (tile_log == 10) ? std::vector<int>{8, 16} : std::vector<int>{16, 32};
        if (om == 3 && Gu == 6) return (tile_log == 10) ? std::vector<int>{8, 16} : std::vector<int>{16, 32};
        if (om == 3 && Gu == 7) return {8, 16};
        if (om == 5 && Gu == 6) return {8, 16};
        if (Gu == 5 || (om == 1 && Gu == 8)) return {16, 32};
    }
    return {select_top_fused_C(om, Gu, tile_log, sm_count, false)};
}

inline bool top_fused_supported(int om, int Gu, int tile_log) {
    if (tile_log < 9 || tile_log > 12) return false;
    if (Gu >= 1 && Gu <= 3) return (om == 1 || om == 3 || om == 5);
    if (om == 1) return (Gu >= 4 && Gu <= 9);
    if (om == 3) return (Gu >= 4 && Gu <= 8);
    if (om == 5) return (Gu >= 4 && Gu <= 7);
    return false;
}

#ifndef FAST_REDC_NTT_PLANES_ONLY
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
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
            sm_count = sms;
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
            top_fuse_C = select_top_fused_C(om, Gu, tile_log, sm_count, mps_mode);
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
        if (const char* fo = std::getenv("GFPPS_FORCE_OCC3")) tile_occ3 = (std::atoi(fo) != 0);
        else if (const char* fo2 = std::getenv("GPRPS_FORCE_OCC3")) tile_occ3 = (std::atoi(fo2) != 0);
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
                if (top_fuse_G == 1)      go_top_dif<FirstMode, 1, 1, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 2) go_top_dif<FirstMode, 2, 1, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 3) go_top_dif<FirstMode, 3, 1, 32>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 4) go_top_dif<FirstMode, 4, 1, 32>(u32_src, dst0, dst1, active, stream);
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
                if (top_fuse_G == 1)      go_top_dit<1, 1, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 2) go_top_dit<2, 1, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 3) go_top_dit<3, 1, 32, Scaled>(dst0, dst1, out_limit, stream);
                else if (top_fuse_G == 4) go_top_dit<4, 1, 32, Scaled>(dst0, dst1, out_limit, stream);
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
#endif // !FAST_REDC_NTT_PLANES_ONLY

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

#ifndef GFPPS_OPT_DLB_CARRY
#define GFPPS_OPT_DLB_CARRY 0
#endif
// ==================== 2.5-CONV CARRY & RESOLVE (BALANCED-SIGNED + UNSIGNED, CarryBlk in {128,256,512,1024}) ====================
struct UCarryMap { uint64_t base, thresh; };
struct FastCarryMap { int64_t base, thresh; };

struct alignas(64) DlbSlot {
    uint64_t state;       // (epoch << 2) | (1=LOCAL, 2=PREFIX)
    uint64_t loc_base;
    uint64_t loc_thresh;
    uint64_t pref_base;
    uint64_t pref_thresh;
    uint64_t pad[3];
};

__device__ __forceinline__ uint64_t dlb_ld_acq_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void dlb_st_rel_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(v));
}
__device__ __forceinline__ uint64_t dlb_ld_cg_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__host__ __device__ __forceinline__ uint64_t eval_ucm(const UCarryMap& m, uint64_t x) {
    return m.base + static_cast<uint64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ UCarryMap compose_ucm(const UCarryMap& left, const UCarryMap& right) {
    if (right.thresh <= left.base)     return UCarryMap{right.base + 1, UINT64_MAX};
    if (right.thresh >  left.base + 1) return UCarryMap{right.base,     UINT64_MAX};
    return UCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ UCarryMap shfl_up_ucm(UCarryMap v, int d) {
    return UCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, d), __shfl_up_sync(0xFFFFFFFFu, v.thresh, d)};
}
__device__ __forceinline__ UCarryMap warp_scan_ucm(UCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        UCarryMap prev = shfl_up_ucm(v, off);
        if (lane >= off) v = compose_ucm(prev, v);
    }
    return v;
}

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.base + static_cast<int64_t>(x >= m.thresh);
}
__host__ __device__ __forceinline__ FastCarryMap compose_fcm(const FastCarryMap& left, const FastCarryMap& right) {
    if (right.thresh <= left.base)     return FastCarryMap{right.base + 1, INT64_MAX};
    if (right.thresh >  left.base + 1) return FastCarryMap{right.base,     INT64_MAX};
    return FastCarryMap{right.base, left.thresh};
}
__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int d) {
    return FastCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.base, d), __shfl_up_sync(0xFFFFFFFFu, v.thresh, d)};
}
__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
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

static constexpr uint64_t kSignedCrtBias = 1ull << 59;

__device__ __forceinline__ uint64_t crt2_signed_biased_fast(uint32_t a, uint32_t b) {
    const uint64_t u = crt2_shoup_fast(a, b);
    const uint64_t base = u + kSignedCrtBias;
    return (u > kHalfP0P1) ? (base - kP0P1) : base;
}

__device__ __forceinline__ int swiz64_4(int k) { return k ^ ((k >> 4) & 3); }
__device__ __forceinline__ int swiz32_4(int k) { return k ^ ((k >> 5) & 3); }

#ifndef FAST_REDC_NTT_PLANES_ONLY
__global__ void advance_bit_cursor_kernel(uint32_t* cursor, uint32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *cursor += delta;
}

template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ out_i32, FastCarryMap* __restrict__ block_maps,
    int coeff_count, int out_len, int g, uint32_t scale_a, uint32_t add0,
    const uint64_t* __restrict__ exp_msb_words = nullptr, const uint32_t* __restrict__ bit_cursor = nullptr,
    uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
    if (exp_msb_words != nullptr) {
        const uint32_t bidx = *bit_cursor + bit_off;
        scale_a = (((exp_msb_words[bidx >> 6] >> (bidx & 63u)) & 1ull) != 0ull) ? witness_val : 1u;
    }
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x;
    const int b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (40 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                const int gi = b_start - off;
                return (gi >= 0 && gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        int64_t carry = (b == 0 && tid == 0) ? static_cast<int64_t>(add0) : 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si * static_cast<int64_t>(scale_a) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + (1ull << 40);
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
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
    int32_t* sh32 = reinterpret_cast<int32_t*>(shc);
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, 0ll);
        }
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + (1ull << 40);
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sh32[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sh32[swiz32_4(k)];
    }
}

// Single-pass Decoupled-Lookback Linear Carry (Signed): eliminates resolve_and_patch<false> kernel + 2nd global pass!
template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_dlb_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ out_i32, uint64_t* __restrict__ dlb_ctrl, DlbSlot* __restrict__ dlb_slots,
    int coeff_count, int out_len, int nb, int g, uint32_t scale_a, uint32_t add0) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int sh_b;
    __shared__ uint64_t sh_ep;
    __shared__ int64_t sh_cin_b;
    __shared__ FastCarryMap sh_blk_map;
    if (tid == 0) {
        sh_b = static_cast<int>(atomicAdd(reinterpret_cast<unsigned int*>(dlb_ctrl), 1u));
        sh_ep = dlb_ld_acq_u64(dlb_ctrl + 1);
    }
    __syncthreads();
    const int b = sh_b;
    const uint64_t ep = sh_ep;
    const int b_start = b * CarryBlk;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (40 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                const int gi = b_start - off;
                return (gi >= 0 && gi < coeff_count) ? crt2_signed_biased_fast(r0[gi], r1[gi]) : kSignedCrtBias;
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        int64_t carry = (b == 0 && tid == 0) ? static_cast<int64_t>(add0) : 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si * static_cast<int64_t>(scale_a) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + (1ull << 40);
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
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
    if (tid == active_threads - 1) sh_blk_map = total_incl;
    __syncthreads();

    if (tid == 0) {
        const FastCarryMap my_loc = sh_blk_map;
        if (b == 0) {
            dlb_slots[0].pref_base = static_cast<uint64_t>(my_loc.base);
            dlb_slots[0].pref_thresh = static_cast<uint64_t>(my_loc.thresh);
            dlb_st_rel_u64(&dlb_slots[0].state, (ep << 2) | 2ull);
            sh_cin_b = 0ll;
        } else {
            dlb_slots[b].loc_base = static_cast<uint64_t>(my_loc.base);
            dlb_slots[b].loc_thresh = static_cast<uint64_t>(my_loc.thresh);
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 1ull);
            bool have_agg = false;
            FastCarryMap agg{0ll, INT64_MAX};
            for (int p = b - 1; p >= 0; --p) {
                uint64_t st;
                do { st = dlb_ld_acq_u64(&dlb_slots[p].state); } while ((st >> 2) != ep);
                if ((st & 3ull) == 2ull) {
                    FastCarryMap pm{static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].pref_base)),
                                    static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].pref_thresh))};
                    agg = have_agg ? compose_fcm(pm, agg) : pm;
                    break;
                } else {
                    FastCarryMap lm{static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].loc_base)),
                                    static_cast<int64_t>(dlb_ld_cg_u64(&dlb_slots[p].loc_thresh))};
                    agg = have_agg ? compose_fcm(lm, agg) : lm;
                    have_agg = true;
                }
            }
            const FastCarryMap my_pref = compose_fcm(agg, my_loc);
            dlb_slots[b].pref_base = static_cast<uint64_t>(my_pref.base);
            dlb_slots[b].pref_thresh = static_cast<uint64_t>(my_pref.thresh);
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 2ull);
            sh_cin_b = eval_fcm(agg, 0ll);
        }
        if (b == nb - 1) {
            *dlb_ctrl = 0ull;
            dlb_st_rel_u64(dlb_ctrl + 1, ep + 1ull);
        }
    }
    __syncthreads();

    int32_t* sh32 = reinterpret_cast<int32_t*>(shc);
    if (tid < active_threads) {
        const int64_t cin_b = sh_cin_b;
        int64_t cin = (tid == 0) ? cin_b : eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_b);
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + (1ull << 40);
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sh32[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sh32[swiz32_4(k)];
    }
}

template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_cyclic_add_carry_signed_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const int32_t* __restrict__ t_i32,
    int32_t* __restrict__ out_i32, FastCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x;
    const int b_start = b * CarryBlk;
    if (b_start >= m_len) return;
    const int b_len = min(CarryBlk, m_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int g2 = g << 1;
    const int g3 = ThreeDigit ? 0 : (g2 + g);
    const int64_t Bp = static_cast<int64_t>(1ull << (ThreeDigit ? (59 - g2) : (59 - g3)));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (40 - g));

    __shared__ uint64_t shc[CarryBlk];
    __shared__ int32_t sht[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][3];
    __shared__ FastCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = crt2_signed_biased_fast(r0[gi], r1[gi]);
            sht[swiz32_4(k)] = t_i32[gi] + t_i32[m_len + gi];
        }
    }
    __syncthreads();

    uint64_t loc[4];
    uint64_t t3 = kSignedCrtBias, t2 = kSignedCrtBias, t1 = kSignedCrtBias;
    if (tid < active_threads) {
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4 + j)];
        t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t u3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t u2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t u1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t3; warp_tail[warp][1] = t2; warp_tail[warp][2] = t1;
        }
        __syncthreads();
    }

    uint32_t ud[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) {
                int gi = b_start - off;
                if (gi < 0) gi += m_len;
                return crt2_signed_biased_fast(r0[gi], r1[gi]);
            };
            if constexpr (!ThreeDigit) u3 = ld(3);
            u2 = ld(2); u1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) u3 = warp_tail[warp - 1][0];
                u2 = warp_tail[warp - 1][1]; u1 = warp_tail[warp - 1][2];
            }
        }
        const int t4 = tid << 2;
        int64_t carry = 0ll;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t u0 = loc[j];
            int64_t si;
            if constexpr (ThreeDigit) {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + (static_cast<int64_t>(u2 >> g2) - Bp);
            } else {
                si = static_cast<int64_t>(u0 & mask) + static_cast<int64_t>((u1 >> g) & mask)
                   + static_cast<int64_t>((u2 >> g2) & mask) + (static_cast<int64_t>(u3 >> g3) - Bp);
                u3 = u2;
            }
            u2 = u1; u1 = u0;
            const int64_t val = si + static_cast<int64_t>(sht[swiz32_4(t4 + j)]) + carry + static_cast<int64_t>(half_i);
            const uint64_t vu = static_cast<uint64_t>(val) + (1ull << 40);
            ud[j] = static_cast<uint32_t>(vu & mask);
            carry = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_min = (ud[3] == 0u), high_max = (ud[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(ud[0]) | (static_cast<uint64_t>(ud[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(ud[2]) << g2); r_pow <<= g; }
        else { high_min &= (ud[2] == 0u); high_max &= (ud[2] == mask); }
        if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
        else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
        else               mp = FastCarryMap{carry,        INT64_MAX};
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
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
    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, 0ll);
        }
        const int t4 = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ll) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(ud[j]) + cin) + (1ull << 40);
                ud[j] = static_cast<uint32_t>(vu & mask);
                cin = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            sht[swiz32_4(t4 + j)] = static_cast<int32_t>(ud[j]) - half_i;
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) out_i32[b_start + k] = sht[swiz32_4(k)];
    }
}
template<bool CyclicWrap, int CarryBlk>
__global__ void resolve_and_patch_signed_kernel(
    const FastCarryMap* __restrict__ block_maps,
    int32_t* __restrict__ out_i32,
    int out_len, int num_blocks, int g) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (40 - g));

    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap;
    __shared__ uint32_t sh_full_cnt, sh_part_cnt, sh_first_stop;
    __shared__ int sh_full_blk[1024], sh_part_blk[1024];
    __shared__ int32_t sh_full_val[1024], sh_part_c[1024];

    if (tid == 0) { sh_wrap = 0ll; sh_full_cnt = 0u; sh_part_cnt = 0u; }
    __syncthreads();

    FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const int64_t w1 = eval_fcm(wa, 0ll);
            sh_wrap = eval_fcm(wa, w1);
        }
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < num_blocks) {
        const int64_t wrap_in = CyclicWrap ? sh_wrap : 0ll;
        int64_t cin = wrap_in;
        if (tid > 0) {
            FastCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_fcm(excl, wrap_in);
        }
        if (cin != 0ll) {
            const int b_start = tid * CarryBlk;
            const int b_end = min(out_len, b_start + CarryBlk);
            const int head_end = min(b_end, b_start + 4);
            int64_t c = cin;
            for (int i = b_start; i < head_end && c != 0ll; ++i) {
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(out_i32[i]) + static_cast<int64_t>(half_i) + c) + (1ull << 40);
                out_i32[i] = static_cast<int32_t>(vu & mask) - half_i;
                c = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
            if (c != 0ll && head_end < b_end) {
                const bool full_prop = (c > 0ll && v.thresh >= 1ll && cin >= v.thresh) ||
                                       (c < 0ll && v.thresh <= 0ll && cin < v.thresh);
                if (full_prop) {
                    const uint32_t slot = atomicAdd(&sh_full_cnt, 1u);
                    sh_full_blk[slot] = tid;
                    sh_full_val[slot] = (c > 0ll) ? (-half_i) : (half_i - 1);
                } else {
                    const uint32_t slot = atomicAdd(&sh_part_cnt, 1u);
                    sh_part_blk[slot] = tid;
                    sh_part_c[slot] = static_cast<int32_t>(c);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t full_cnt = sh_full_cnt;
    if (full_cnt > 0u) {
        constexpr int RemQuads = (CarryBlk - 4) >> 2;
        const int total_quads = static_cast<int>(full_cnt) * RemQuads;
        for (int qidx = tid; qidx < total_quads; qidx += blockDim.x) {
            const int fi = qidx / RemQuads;
            const int qoff = qidx - fi * RemQuads;
            const int pos = sh_full_blk[fi] * CarryBlk + 4 + (qoff << 2);
            if (pos + 4 <= out_len) {
                const int32_t fv = sh_full_val[fi];
                *reinterpret_cast<int4*>(out_i32 + pos) = make_int4(fv, fv, fv, fv);
            } else {
                const int32_t fv = sh_full_val[fi];
                for (int p = pos; p < out_len; ++p) out_i32[p] = fv;
            }
        }
    }

    const uint32_t part_cnt = sh_part_cnt;
    for (uint32_t pi = 0; pi < part_cnt; ++pi) {
        const int blk = sh_part_blk[pi];
        const int32_t c_in = sh_part_c[pi];
        const int b_start = blk * CarryBlk;
        const int b_len = min(CarryBlk, out_len - b_start);
        const int active_threads = b_len >> 2;
        if (tid == 0) sh_first_stop = static_cast<uint32_t>(active_threads);
        __syncthreads();

        int32_t d[4];
        const int32_t prop_val = (c_in > 0) ? (half_i - 1) : (-half_i);
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            bool all_prop = true;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[j] = out_i32[base + j];
                all_prop &= (d[j] == prop_val);
            }
            if (!all_prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
        }
        __syncthreads();

        const int stop_tid = static_cast<int>(sh_first_stop);
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            const int32_t fill_v = (c_in > 0) ? (-half_i) : (half_i - 1);
            if (tid < stop_tid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_i32[base + j] = fill_v;
            } else if (tid == stop_tid) {
                int64_t c = static_cast<int64_t>(c_in);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c == 0ll) break;
                    const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(d[j]) + static_cast<int64_t>(half_i) + c) + (1ull << 40);
                    out_i32[base + j] = static_cast<int32_t>(vu & mask) - half_i;
                    c = static_cast<int64_t>(vu >> g) - val_shift_carry;
                }
            }
        }
        __syncthreads();
    }
}

template<bool CyclicWrap>
__global__ void resolve_signed_block_cin_kernel(
    const FastCarryMap* __restrict__ block_maps,
    int64_t* __restrict__ block_cin_out,
    int num_blocks, int chunk, int active_chunks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int start = tid * chunk, end = min(num_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap;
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
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const int64_t w1 = eval_fcm(wa, 0ll);
            sh_wrap = eval_fcm(wa, w1);
        }
    }
    __syncthreads();
    FastCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (start < end) {
        const int64_t wrap_in = CyclicWrap ? sh_wrap : 0ll;
        int64_t cin = wrap_in;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_in);
        for (int i = start; i < end; ++i) {
            block_cin_out[i] = cin;
            if (i + 1 < end) cin = eval_fcm(block_maps[i], cin);
        }
    }
}

template<int CarryBlk>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : 6)
void patch_signed_carry_kernel(
    int32_t* __restrict__ out_i32, const int64_t* __restrict__ block_cin, int out_len, int g) {
    const int b = blockIdx.x;
    const int64_t cin0 = block_cin[b];
    if (cin0 == 0ll) return;
    const int b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2, tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    const int32_t half_i = static_cast<int32_t>(1u << (g - 1));
    const int64_t val_shift_carry = static_cast<int64_t>(1ull << (40 - g));

    __shared__ int32_t sh_carry_from_t0;
    __shared__ uint32_t sh_first_stop;
    if (tid == 0) {
        int64_t c = cin0;
        for (int j = 0; j < 4 && c != 0ll; ++j) {
            const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(out_i32[b_start + j]) + static_cast<int64_t>(half_i) + c) + (1ull << 40);
            out_i32[b_start + j] = static_cast<int32_t>(vu & mask) - half_i;
            c = static_cast<int64_t>(vu >> g) - val_shift_carry;
        }
        sh_carry_from_t0 = static_cast<int32_t>(c);
        sh_first_stop = static_cast<uint32_t>(active_threads);
    }
    __syncthreads();
    const int32_t c_in = sh_carry_from_t0;
    if (c_in == 0) return;

    int32_t d[4];
    const int32_t prop_val = (c_in > 0) ? (half_i - 1) : (-half_i);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        bool all_prop = true;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { d[j] = out_i32[base + j]; all_prop &= (d[j] == prop_val); }
        if (!all_prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
    }
    __syncthreads();
    const int stop_tid = static_cast<int>(sh_first_stop);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        const int32_t fill_v = (c_in > 0) ? (-half_i) : (half_i - 1);
        if (tid < stop_tid) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) out_i32[base + j] = fill_v;
        } else if (tid == stop_tid) {
            int64_t c = static_cast<int64_t>(c_in);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c == 0ll) break;
                const uint64_t vu = static_cast<uint64_t>(static_cast<int64_t>(d[j]) + static_cast<int64_t>(half_i) + c) + (1ull << 40);
                out_i32[base + j] = static_cast<int32_t>(vu & mask) - half_i;
                c = static_cast<int64_t>(vu >> g) - val_shift_carry;
            }
        }
    }
}

template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_u_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int coeff_count, int out_len, int g, uint32_t scale_a, uint32_t add0,
    const uint64_t* __restrict__ exp_msb_words = nullptr, const uint32_t* __restrict__ bit_cursor = nullptr,
    uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
    if (exp_msb_words != nullptr) {
        const uint32_t bidx = *bit_cursor + bit_off;
        scale_a = (((exp_msb_words[bidx >> 6] >> (bidx & 63u)) & 1ull) != 0ull) ? witness_val : 1u;
    }
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x, b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = ThreeDigit ? 0 : (g2 + g);

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][4];
    __shared__ UCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
        }
    }
    __syncthreads();

    uint64_t loc[4], t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4i + j)];
        t4 = loc[0]; t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1), c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1), c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
        }
        __syncthreads();
    }

    uint32_t d[4];
    UCarryMap mp{0ull, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) { const int gi = b_start - off; return (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull; };
            if constexpr (!ThreeDigit) c4 = ld(4);
            c3 = ld(3); c2 = ld(2); c1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) c4 = warp_tail[warp - 1][0];
                c3 = warp_tail[warp - 1][1]; c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
            }
        }
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (ThreeDigit ? 0ull : (c4 >> g3));
        uint64_t carry = (b == 0 && tid == 0) ? static_cast<uint64_t>(add0) : 0ull;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t c0 = loc[j];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (ThreeDigit ? 0ull : (c3 >> g3));
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v * static_cast<uint64_t>(scale_a) + carry;
            d[j] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    UCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            UCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_ucm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_ucm(warp_agg[warp - 1], wscan);
    }
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    uint32_t* sh32 = reinterpret_cast<uint32_t*>(shc);
    if (tid < active_threads) {
        uint64_t cin = 0ull;
        if (tid > 0) cin = eval_ucm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ull);
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ull) { const uint64_t val = static_cast<uint64_t>(d[j]) + cin; d[j] = static_cast<uint32_t>(val & mask); cin = val >> g; }
            sh32[swiz32_4(t4i + j)] = d[j];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) { const int k = tid + s * BT; if (k < b_len) out_u32[b_start + k] = sh32[swiz32_4(k)]; }
}

// Single-pass Decoupled-Lookback Linear Carry (Unsigned): eliminates resolve_and_patch<false> + 2nd global pass!
template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_linear_scale_carry_dlb_u_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ out_u32, uint64_t* __restrict__ dlb_ctrl, DlbSlot* __restrict__ dlb_slots,
    int coeff_count, int out_len, int nb, int g, uint32_t scale_a, uint32_t add0) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int sh_b;
    __shared__ uint64_t sh_ep, sh_cin_b;
    __shared__ UCarryMap sh_blk_map;
    if (tid == 0) {
        sh_b = static_cast<int>(atomicAdd(reinterpret_cast<unsigned int*>(dlb_ctrl), 1u));
        sh_ep = dlb_ld_acq_u64(dlb_ctrl + 1);
    }
    __syncthreads();
    const int b = sh_b;
    const uint64_t ep = sh_ep;
    const int b_start = b * CarryBlk;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = ThreeDigit ? 0 : (g2 + g);

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][4];
    __shared__ UCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = (gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
        }
    }
    __syncthreads();

    uint64_t loc[4], t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4i + j)];
        t4 = loc[0]; t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1), c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1), c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
        }
        __syncthreads();
    }

    uint32_t d[4];
    UCarryMap mp{0ull, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) { const int gi = b_start - off; return (gi >= 0 && gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull; };
            if constexpr (!ThreeDigit) c4 = ld(4);
            c3 = ld(3); c2 = ld(2); c1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) c4 = warp_tail[warp - 1][0];
                c3 = warp_tail[warp - 1][1]; c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
            }
        }
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (ThreeDigit ? 0ull : (c4 >> g3));
        uint64_t carry = (b == 0 && tid == 0) ? static_cast<uint64_t>(add0) : 0ull;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t c0 = loc[j];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (ThreeDigit ? 0ull : (c3 >> g3));
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v * static_cast<uint64_t>(scale_a) + carry;
            d[j] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    UCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            UCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_ucm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_ucm(warp_agg[warp - 1], wscan);
    }
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid == active_threads - 1) sh_blk_map = total_incl;
    __syncthreads();

    if (tid == 0) {
        const UCarryMap my_loc = sh_blk_map;
        if (b == 0) {
            dlb_slots[0].pref_base = my_loc.base;
            dlb_slots[0].pref_thresh = my_loc.thresh;
            dlb_st_rel_u64(&dlb_slots[0].state, (ep << 2) | 2ull);
            sh_cin_b = 0ull;
        } else {
            dlb_slots[b].loc_base = my_loc.base;
            dlb_slots[b].loc_thresh = my_loc.thresh;
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 1ull);
            bool have_agg = false;
            UCarryMap agg{0ull, UINT64_MAX};
            for (int p = b - 1; p >= 0; --p) {
                uint64_t st;
                do { st = dlb_ld_acq_u64(&dlb_slots[p].state); } while ((st >> 2) != ep);
                if ((st & 3ull) == 2ull) {
                    UCarryMap pm{dlb_ld_cg_u64(&dlb_slots[p].pref_base), dlb_ld_cg_u64(&dlb_slots[p].pref_thresh)};
                    agg = have_agg ? compose_ucm(pm, agg) : pm;
                    break;
                } else {
                    UCarryMap lm{dlb_ld_cg_u64(&dlb_slots[p].loc_base), dlb_ld_cg_u64(&dlb_slots[p].loc_thresh)};
                    agg = have_agg ? compose_ucm(lm, agg) : lm;
                    have_agg = true;
                }
            }
            const UCarryMap my_pref = compose_ucm(agg, my_loc);
            dlb_slots[b].pref_base = my_pref.base;
            dlb_slots[b].pref_thresh = my_pref.thresh;
            dlb_st_rel_u64(&dlb_slots[b].state, (ep << 2) | 2ull);
            sh_cin_b = eval_ucm(agg, 0ull);
        }
        if (b == nb - 1) {
            *dlb_ctrl = 0ull;
            dlb_st_rel_u64(dlb_ctrl + 1, ep + 1ull);
        }
    }
    __syncthreads();

    uint32_t* sh32 = reinterpret_cast<uint32_t*>(shc);
    if (tid < active_threads) {
        const uint64_t cin_b = sh_cin_b;
        uint64_t cin = (tid == 0) ? cin_b : eval_ucm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_b);
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ull) { const uint64_t val = static_cast<uint64_t>(d[j]) + cin; d[j] = static_cast<uint32_t>(val & mask); cin = val >> g; }
            sh32[swiz32_4(t4i + j)] = d[j];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) { const int k = tid + s * BT; if (k < b_len) out_u32[b_start + k] = sh32[swiz32_4(k)]; }
}

template<int CarryBlk, bool ThreeDigit>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : ((CarryBlk == 512) ? 6 : 8))
void crt_cyclic_add_carry_u_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ t_u32,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    constexpr int BT = CarryBlk >> 2;
    constexpr int NW = BT >> 5;
    const int b = blockIdx.x, b_start = b * CarryBlk;
    if (b_start >= m_len) return;
    const int b_len = min(CarryBlk, m_len - b_start);
    const int active_threads = b_len >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = ThreeDigit ? 0 : (g2 + g);

    __shared__ uint64_t shc[CarryBlk];
    __shared__ uint32_t sht[CarryBlk];
    __shared__ uint64_t warp_tail[NW > 1 ? NW : 1][4];
    __shared__ UCarryMap warp_agg[NW > 1 ? NW : 1];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k = tid + s * BT;
        if (k < b_len) {
            const int gi = b_start + k;
            shc[swiz64_4(k)] = crt2_shoup_fast(r0[gi], r1[gi]);
            sht[swiz32_4(k)] = t_u32[gi] + t_u32[m_len + gi];
        }
    }
    __syncthreads();

    uint64_t loc[4], t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) loc[j] = shc[swiz64_4(t4i + j)];
        t4 = loc[0]; t3 = loc[1]; t2 = loc[2]; t1 = loc[3];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1), c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1), c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if constexpr (NW > 1) {
        if (lane == 31 && tid < active_threads) {
            warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
        }
        __syncthreads();
    }

    uint32_t d[4];
    UCarryMap mp{0ull, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) { int gi = b_start - off; if (gi < 0) gi += m_len; return crt2_shoup_fast(r0[gi], r1[gi]); };
            if constexpr (!ThreeDigit) c4 = ld(4);
            c3 = ld(3); c2 = ld(2); c1 = ld(1);
        } else if constexpr (NW > 1) {
            if (lane == 0) {
                if constexpr (!ThreeDigit) c4 = warp_tail[warp - 1][0];
                c3 = warp_tail[warp - 1][1]; c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
            }
        }
        const int t4i = tid << 2;
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (ThreeDigit ? 0ull : (c4 >> g3));
        uint64_t carry = 0ull;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t c0 = loc[j];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (ThreeDigit ? 0ull : (c3 >> g3));
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v + static_cast<uint64_t>(sht[swiz32_4(t4i + j)]) + carry;
            d[j] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    UCarryMap total_incl = wscan;
    if constexpr (NW > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            UCarryMap acc = warp_agg[0];
            for (int w = 1; w < num_warps; ++w) { acc = compose_ucm(acc, warp_agg[w]); warp_agg[w] = acc; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_ucm(warp_agg[warp - 1], wscan);
    }
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < active_threads) {
        uint64_t cin = 0ull;
        if (tid > 0) cin = eval_ucm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ull);
        const int t4i = tid << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cin != 0ull) { const uint64_t val = static_cast<uint64_t>(d[j]) + cin; d[j] = static_cast<uint32_t>(val & mask); cin = val >> g; }
            sht[swiz32_4(t4i + j)] = d[j];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) { const int k = tid + s * BT; if (k < b_len) out_u32[b_start + k] = sht[swiz32_4(k)]; }
}

template<bool CyclicWrap, int CarryBlk>
__global__ void resolve_and_patch_u_kernel(
    const UCarryMap* __restrict__ block_maps, uint32_t* __restrict__ out_u32,
    int out_len, int num_blocks, int g) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    const uint32_t mask = (1u << g) - 1u;
    __shared__ UCarryMap warp_agg[32];
    __shared__ uint64_t sh_wrap;
    __shared__ uint32_t sh_full_cnt, sh_part_cnt, sh_first_non_mask;
    __shared__ int sh_full_blk[1024], sh_part_blk[1024];
    __shared__ uint32_t sh_part_c[1024];

    if (tid == 0) { sh_wrap = 0ull; sh_full_cnt = 0u; sh_part_cnt = 0u; }
    __syncthreads();

    UCarryMap v = (tid < num_blocks) ? block_maps[tid] : UCarryMap{0ull, UINT64_MAX};
    UCarryMap wscan = warp_scan_ucm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    UCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : UCarryMap{0ull, UINT64_MAX};
    wa = warp_scan_ucm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const uint64_t w1 = eval_ucm(wa, 0ull);
            sh_wrap = eval_ucm(wa, w1);
        }
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < num_blocks) {
        const uint64_t wrap_in = CyclicWrap ? sh_wrap : 0ull;
        uint64_t cin = wrap_in;
        if (tid > 0) cin = eval_ucm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_in);
        if (cin != 0ull) {
            const int b_start = tid * CarryBlk;
            const int b_end = min(out_len, b_start + CarryBlk);
            const int head_end = min(b_end, b_start + 4);
            uint64_t c = cin;
            for (int i = b_start; i < head_end && c != 0ull; ++i) {
                const uint64_t val = static_cast<uint64_t>(out_u32[i]) + c;
                out_u32[i] = static_cast<uint32_t>(val & mask);
                c = val >> g;
            }
            if (c != 0ull && head_end < b_end) {
                if (v.thresh <= cin) {
                    const uint32_t slot = atomicAdd(&sh_full_cnt, 1u);
                    sh_full_blk[slot] = tid;
                } else {
                    const uint32_t slot = atomicAdd(&sh_part_cnt, 1u);
                    sh_part_blk[slot] = tid;
                    sh_part_c[slot] = static_cast<uint32_t>(c);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t full_cnt = sh_full_cnt;
    if (full_cnt > 0u) {
        constexpr int RemQuads = (CarryBlk - 4) >> 2;
        const int total_quads = static_cast<int>(full_cnt) * RemQuads;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int q = tid; q < total_quads; q += blockDim.x) {
            const int fi = q / RemQuads;
            const int qoff = q - fi * RemQuads;
            const int pos = sh_full_blk[fi] * CarryBlk + 4 + (qoff << 2);
            if (pos + 4 <= out_len) *reinterpret_cast<uint4*>(out_u32 + pos) = z4;
            else for (int p = pos; p < out_len; ++p) out_u32[p] = 0u;
        }
    }

    const uint32_t part_cnt = sh_part_cnt;
    for (uint32_t pi = 0; pi < part_cnt; ++pi) {
        const int blk = sh_part_blk[pi];
        const uint32_t c_in = sh_part_c[pi];
        const int b_start = blk * CarryBlk, b_len = min(CarryBlk, out_len - b_start);
        const int active_threads = b_len >> 2;
        if (tid == 0) sh_first_non_mask = static_cast<uint32_t>(active_threads);
        __syncthreads();

        uint32_t d[4];
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            bool all_mask = true;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { d[j] = out_u32[base + j]; all_mask &= (d[j] == mask); }
            if (!all_mask) atomicMin(&sh_first_non_mask, static_cast<uint32_t>(tid));
        }
        __syncthreads();

        const int stop_tid = static_cast<int>(sh_first_non_mask);
        if (tid >= 1 && tid < active_threads) {
            const int base = b_start + (tid << 2);
            if (tid < stop_tid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_u32[base + j] = 0u;
            } else if (tid == stop_tid) {
                uint64_t c = c_in;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (c == 0ull) break;
                    const uint64_t val = static_cast<uint64_t>(d[j]) + c;
                    out_u32[base + j] = static_cast<uint32_t>(val & mask);
                    c = val >> g;
                }
            }
        }
        __syncthreads();
    }
}

template<bool CyclicWrap>
__global__ void resolve_u_block_cin_kernel(
    const UCarryMap* __restrict__ block_maps, uint64_t* __restrict__ block_cin_out,
    int num_blocks, int chunk, int active_chunks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int start = tid * chunk, end = min(num_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;
    __shared__ UCarryMap warp_agg[32];
    __shared__ uint64_t sh_wrap;
    UCarryMap v{0ull, UINT64_MAX};
    if (start < end) {
        v = block_maps[start];
        for (int i = start + 1; i < end; ++i) v = compose_ucm(v, block_maps[i]);
    }
    UCarryMap wscan = warp_scan_ucm(v, lane);
    const int last_lane = min(31, active_chunks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();
    UCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : UCarryMap{0ull, UINT64_MAX};
    wa = warp_scan_ucm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    if constexpr (CyclicWrap) {
        if (warp == 0 && lane == num_warps - 1) {
            const uint64_t w1 = eval_ucm(wa, 0ull);
            sh_wrap = eval_ucm(wa, w1);
        }
    }
    __syncthreads();
    UCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (start < end) {
        const uint64_t wrap_in = CyclicWrap ? sh_wrap : 0ull;
        uint64_t cin = wrap_in;
        if (tid > 0) cin = eval_ucm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_in);
        for (int i = start; i < end; ++i) {
            block_cin_out[i] = cin;
            if (i + 1 < end) cin = eval_ucm(block_maps[i], cin);
        }
    }
}

template<int CarryBlk>
__global__ __launch_bounds__(CarryBlk >> 2, (CarryBlk == 1024) ? 4 : 6)
void patch_u_carry_kernel(
    uint32_t* __restrict__ out_u32, const uint64_t* __restrict__ block_cin, int out_len, int g) {
    const int b = blockIdx.x;
    const uint64_t cin0 = block_cin[b];
    if (cin0 == 0ull) return;
    const int b_start = b * CarryBlk;
    if (b_start >= out_len) return;
    const int b_len = min(CarryBlk, out_len - b_start);
    const int active_threads = b_len >> 2, tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    __shared__ uint32_t sh_carry_from_t0, sh_first_non_mask;
    if (tid == 0) {
        uint64_t c = cin0;
        for (int j = 0; j < 4 && c != 0ull; ++j) {
            const uint64_t v = static_cast<uint64_t>(out_u32[b_start + j]) + c;
            out_u32[b_start + j] = static_cast<uint32_t>(v & mask);
            c = v >> g;
        }
        sh_carry_from_t0 = static_cast<uint32_t>(c);
        sh_first_non_mask = static_cast<uint32_t>(active_threads);
    }
    __syncthreads();
    if (sh_carry_from_t0 == 0u) return;
    uint32_t d[4];
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        bool all_mask = true;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { d[j] = out_u32[base + j]; all_mask &= (d[j] == mask); }
        if (!all_mask) atomicMin(&sh_first_non_mask, static_cast<uint32_t>(tid));
    }
    __syncthreads();
    const int stop_tid = static_cast<int>(sh_first_non_mask);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 2);
        if (tid < stop_tid) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) out_u32[base + j] = 0u;
        } else if (tid == stop_tid) {
            uint64_t c = sh_carry_from_t0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c == 0ull) break;
                const uint64_t v = static_cast<uint64_t>(d[j]) + c;
                out_u32[base + j] = static_cast<uint32_t>(v & mask);
                c = v >> g;
            }
        }
    }
}

__global__ void zero_tail_kernel(uint32_t* dst, int from, int to) {
    const int i = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < to) dst[i] = 0u;
}
__global__ void check_all_zero_kernel(const uint32_t* a, int m_len, uint32_t* nonzero_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m_len && a[i] != 0u) atomicOr(nonzero_flag, 1u);
}
#endif // !FAST_REDC_NTT_PLANES_ONLY
inline std::vector<uint32_t> z_to_limbs(const cpp_int& z, int g, int count) {
    std::vector<uint32_t> out(count, 0);
    if (z == 0) return out;
    std::vector<uint8_t> bytes;
    export_bits(z, std::back_inserter(bytes), 8, false);
    const uint32_t mask = (1u << g) - 1u;
    uint64_t acc = 0; int ab = 0; int idx = 0;
    for (uint8_t b : bytes) {
        acc |= static_cast<uint64_t>(b) << ab;
        ab += 8;
        while (ab >= g && idx < count) {
            out[idx++] = static_cast<uint32_t>(acc & mask);
            acc >>= g; ab -= g;
        }
    }
    if (ab > 0 && idx < count) out[idx++] = static_cast<uint32_t>(acc & mask);
    return out;
}

inline std::vector<int32_t> z_to_balanced_limbs(const cpp_int& z_in, int g, int count) {
    auto u = z_to_limbs(z_in, g, count);
    std::vector<int32_t> out(count, 0);
    const int64_t B = 1ll << g, half = B >> 1;
    int64_t c = 0;
    for (int i = 0; i < count; ++i) {
        int64_t v = static_cast<int64_t>(u[i]) + c;
        if (v >= half) { out[i] = static_cast<int32_t>(v - B); c = 1; }
        else { out[i] = static_cast<int32_t>(v); c = 0; }
    }
    return out;
}

inline cpp_int balanced_limbs_to_z(const std::vector<int32_t>& l, int g) {
    const size_t n = l.size();
    std::vector<uint32_t> pos_u(n, 0), neg_u(n, 0);
    bool has_neg = false;
    for (size_t i = 0; i < n; ++i) {
        if (l[i] >= 0) pos_u[i] = static_cast<uint32_t>(l[i]);
        else { neg_u[i] = static_cast<uint32_t>(-l[i]); has_neg = true; }
    }
    cpp_int r = limbs_to_z(pos_u, g);
    if (has_neg) r -= limbs_to_z(neg_u, g);
    return r;
}

inline cpp_int pow2_mod_fast(uint32_t e, const cpp_int& n) {
    const unsigned nbits = boost::multiprecision::msb(n) + 1;
    if (e < nbits) return cpp_int(1) << e;
#ifdef GFPPS_USE_GMP
    mpz_t zn, zr;
    mpz_init(zn); mpz_init(zr);
    std::vector<uint8_t> bytes;
    export_bits(n, std::back_inserter(bytes), 8, false);
    mpz_import(zn, bytes.size(), -1, 1, -1, 0, bytes.data());
    mpz_setbit(zr, e);
    mpz_mod(zr, zr, zn);
    std::vector<uint8_t> out_b((mpz_sizeinbase(zr, 2) + 7) / 8 + 1, 0);
    size_t used = 0;
    mpz_export(out_b.data(), &used, -1, 1, -1, 0, zr);
    mpz_clear(zn); mpz_clear(zr);
    cpp_int res = 0;
    if (used > 0) import_bits(res, out_b.begin(), out_b.begin() + static_cast<std::ptrdiff_t>(used), 8, false);
    return res;
#else
    const uint32_t delta = e - nbits;
    if (delta <= 128 || nbits <= 8192) {
        cpp_int r = (cpp_int(1) << nbits) - n;
        for (uint32_t i = 0; i < delta; ++i) { r <<= 1; if (r >= n) r -= n; }
        return r;
    }
    const uint32_t k = delta + 32u;
    const uint32_t sh = (nbits > k) ? (nbits - k) : 0u;
    const cpp_int n_top = n >> sh;
    const uint32_t keff = static_cast<uint32_t>(boost::multiprecision::msb(n_top) + 1);
    const uint32_t target_prec = std::max<uint32_t>(48u, delta + 16u);
    uint32_t cur = 48u;
    const uint32_t init_sh = (keff > 60u) ? (keff - 60u) : 0u;
    const uint64_t nt60 = static_cast<uint64_t>(n_top >> init_sh) + (init_sh > 0u ? 1ull : 0ull);
    const uint32_t nt_bits = keff - init_sh;
    cpp_int x = (cpp_int(1) << (nt_bits + cur)) / nt60;
    while (cur < target_prec) {
        const uint32_t next = std::min(target_prec, cur * 2u - 4u);
        const uint32_t dsh = (keff > next + 8u) ? (keff - (next + 8u)) : 0u;
        const cpp_int nd = (dsh > 0u) ? ((n_top >> dsh) + 1) : n_top;
        const uint32_t dbits = keff - dsh;
        cpp_int prod = fast_redc::fast_mul_cpu(nd, x);
        cpp_int term = (cpp_int(1) << (dbits + cur + 1u)) - prod;
        cpp_int x2 = fast_redc::fast_mul_cpu(x, term);
        x = x2 >> (dbits + 2u * cur - next);
        cur = next;
    }
    cpp_int q = x >> (target_prec - delta);
    cpp_int r = (cpp_int(1) << e) - fast_redc::fast_mul_cpu(q, n);
    while (r < 0) r += n;
    while (r >= n) r -= n;
    return r;
#endif
}

struct GfppsLayoutChoice {
    int tl_full = 11; bool occ3_full = false;
    int tl_half = 11; bool occ3_half = false;
    int carry_blk = 1024; double us_per_bit = 0.0;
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
    return ((std::getenv("CUDA_MPS_PIPE_DIRECTORY") != nullptr) ||
            (std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != nullptr)) ? "mps" : "serial";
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
    if (raw.back() == '/' || raw.back() == '\\' || std::filesystem::is_directory(p, ec))
        return (p / "gfpps_layout_cache_v2.txt").u8string();
    return raw;
}

inline std::string make_gfpps_layout_key(const cudaDeviceProp& prop, int om, int s, int g, bool use_signed, const std::string& mode) {
    std::string gpu;
    for (const char* p = prop.name; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isalnum(c) || c == '-' || c == '_') gpu.push_back(static_cast<char>(c));
        else if (gpu.empty() || gpu.back() != '_') gpu.push_back('_');
    }
    while (!gpu.empty() && gpu.back() == '_') gpu.pop_back();
    if (gpu.empty()) gpu = "GPU";
    std::ostringstream oss;
    oss << "gfpps_v2|" << gpu << "|cc" << prop.major << prop.minor << "|sm" << prop.multiProcessorCount
        << "|eng25c" << (use_signed ? "s" : "u") << "|om" << om << "|s" << s << "|g" << g << "|" << mode;
    return oss.str();
}

inline std::mutex& gfpps_layout_mutex() { static std::mutex m; return m; }
inline std::unordered_map<std::string, GfppsLayoutChoice>& gfpps_layout_mem() {
    static std::unordered_map<std::string, GfppsLayoutChoice> mp; return mp;
}

inline bool parse_gfpps_layout_val(const std::string& val, GfppsLayoutChoice& out) {
    std::vector<std::string> parts; size_t pos = 0;
    while (pos <= val.size()) {
        size_t c = val.find(',', pos);
        if (c == std::string::npos) { parts.push_back(val.substr(pos)); break; }
        parts.push_back(val.substr(pos, c - pos)); pos = c + 1;
    }
    if (parts.size() < 5) return false;
    try {
        int tlf = std::stoi(parts[0]), o3f = std::stoi(parts[1]), tlh = std::stoi(parts[2]), o3h = std::stoi(parts[3]), cb = std::stoi(parts[4]);
        double us = (parts.size() >= 6) ? std::stod(parts[5]) : 0.0;
        if (tlf < 5 || tlf > 12 || tlh < 5 || tlh > 12 || (o3f != 0 && o3f != 1) || (o3h != 0 && o3h != 1)) return false;
        if (cb != 128 && cb != 256 && cb != 512 && cb != 1024) return false;
        out = GfppsLayoutChoice{tlf, o3f == 1, tlh, o3h == 1, cb, us};
        return true;
    } catch (...) { return false; }
}

inline bool lookup_gfpps_layout_cache(const std::string& key, GfppsLayoutChoice& out, std::string& tag) {
    {
        std::lock_guard<std::mutex> lk(gfpps_layout_mutex());
        auto it = gfpps_layout_mem().find(key);
        if (it != gfpps_layout_mem().end()) { out = it->second; tag = "mem-hit"; return true; }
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
            GfppsLayoutChoice p{};
            if (parse_gfpps_layout_val(line.substr(eq + 1), p)) { out = p; found = true; }
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(gfpps_layout_mutex());
        gfpps_layout_mem()[key] = out; tag = "disk-hit";
    }
    return found;
}

inline bool save_gfpps_layout_cache_atomic(const std::string& key, const GfppsLayoutChoice& choice) {
    {
        std::lock_guard<std::mutex> lk(gfpps_layout_mutex());
        gfpps_layout_mem()[key] = choice;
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
        entry << key << "=" << choice.tl_full << "," << (choice.occ3_full ? 1 : 0) << ","
              << choice.tl_half << "," << (choice.occ3_half ? 1 : 0) << ","
              << choice.carry_blk << "," << std::fixed << std::setprecision(3) << choice.us_per_bit;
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

} // namespace fast_detail
#ifndef FAST_REDC_NTT_PLANES_ONLY
class FastMontgomeryEngine {
    uint32_t ext_bits_ = 15;
    int m_ext_ = 0;
    int g_ = 16, m_ = 32, len_ = 64, om_ = 1, s_ = 5;
    int carry_blk_ = 1024, nb_m_ = 1, nb_2m_ = 1;
    uint32_t e_ext_ = 0, e_int_ = 0;
    bool use_signed_ = true;
    cpp_int n_, radix_power_;
    uint32_t witness_ = 2;
    bool use_graphs_ = true;
    const std::atomic<bool>* stop_flag_ = nullptr;
    cudaStream_t stream_ = nullptr;
    fast_detail::NttPlan ntt_full_, ntt_half_;

    uint8_t* work_slab_ = nullptr;
    uint32_t *r0_ = nullptr, *r1_ = nullptr;
    uint32_t *fi0_ = nullptr, *fi1_ = nullptr;
    uint32_t *hn0_ = nullptr, *hn1_ = nullptr;
    uint32_t *cmul0_ = nullptr, *cmul1_ = nullptr;
    uint32_t *t_u32_ = nullptr, *q_u32_ = nullptr;
    uint32_t *d_state_ = nullptr, *d_tmp_ = nullptr, *d_b_ = nullptr;
    uint32_t *d_one_m_ = nullptr, *d_ord1_ = nullptr;
    uint32_t *d_rext_m_ = nullptr, *d_ext2int_ = nullptr;
    uint8_t* maps_buf_ = nullptr;
    uint64_t* cin_buf_ = nullptr;
    uint64_t* dlb_ctrl_ = nullptr;
    fast_detail::DlbSlot* dlb_slots_ = nullptr;
    uint32_t* d_flag_ = nullptr;
    bool ext_conv_ready_ = false;
    bool cmul_ready_ = false;

    cudaGraph_t graphs_[2]{nullptr, nullptr};
    cudaGraphExec_t exec_[2]{nullptr, nullptr};
    cudaGraph_t graphs4_[16]{};
    cudaGraphExec_t exec4_[16]{};
    cudaGraph_t graph64_0_ = nullptr, graph64_1_ = nullptr;
    cudaGraphExec_t exec64_0_ = nullptr, exec64_1_ = nullptr;
    cudaGraph_t graph_win64_ = nullptr;
    cudaGraphExec_t exec_win64_ = nullptr;
    uint64_t* d_exp_msb_ = nullptr;
    uint32_t* d_bit_cursor_ = nullptr;
    size_t d_exp_words_cap_ = 0;
    bool have_graphs4_ = false, have_graphs64_ = false, have_win64_ = false;
    uint32_t pending_pat_ = 0u;
    int pending_bits_ = 0;

    cudaEvent_t pace_ev_[2]{nullptr, nullptr};
    bool pace_armed_[2]{false, false};
    int pace_slot_ = 0;
    uint32_t pace_bits_ = 512;

    static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

    void ensure_cmul_alloc() {
        if (cmul_ready_) return;
        ck(cudaMalloc(&cmul0_, static_cast<size_t>(len_) * 4), "cmul0");
        ck(cudaMalloc(&cmul1_, static_cast<size_t>(len_) * 4), "cmul1");
        cmul_ready_ = true;
    }

    template<bool CyclicWrap, bool S, int CB>
    static void launch_resolve_impl(uint8_t* maps_buf, uint64_t* cin_buf,
                                    uint32_t* out_u32, int out_len, int nb, int g, cudaStream_t st) {
        if (nb <= 1024) {
            const int th = std::max(std::max(128, CB >> 2), std::min(1024, ((nb + 31) / 32) * 32));
            if constexpr (S) {
                fast_detail::resolve_and_patch_signed_kernel<CyclicWrap, CB><<<1, th, 0, st>>>(
                    reinterpret_cast<const fast_detail::FastCarryMap*>(maps_buf),
                    reinterpret_cast<int32_t*>(out_u32), out_len, nb, g);
            } else {
                fast_detail::resolve_and_patch_u_kernel<CyclicWrap, CB><<<1, th, 0, st>>>(
                    reinterpret_cast<const fast_detail::UCarryMap*>(maps_buf),
                    out_u32, out_len, nb, g);
            }
        } else {
            const int th = std::max(32, std::min(1024, ((nb + 31) / 32) * 32));
            const int chunk = (nb + th - 1) / th;
            const int active_chunks = (nb + chunk - 1) / chunk;
            if constexpr (S) {
                fast_detail::resolve_signed_block_cin_kernel<CyclicWrap><<<1, th, 0, st>>>(
                    reinterpret_cast<const fast_detail::FastCarryMap*>(maps_buf),
                    reinterpret_cast<int64_t*>(cin_buf), nb, chunk, active_chunks);
                fast_detail::patch_signed_carry_kernel<CB><<<nb, CB >> 2, 0, st>>>(
                    reinterpret_cast<int32_t*>(out_u32), reinterpret_cast<const int64_t*>(cin_buf), out_len, g);
            } else {
                fast_detail::resolve_u_block_cin_kernel<CyclicWrap><<<1, th, 0, st>>>(
                    reinterpret_cast<const fast_detail::UCarryMap*>(maps_buf),
                    cin_buf, nb, chunk, active_chunks);
                fast_detail::patch_u_carry_kernel<CB><<<nb, CB >> 2, 0, st>>>(
                    out_u32, cin_buf, out_len, g);
            }
        }
    }

    template<bool CyclicWrap>
    static void launch_resolve_on(bool use_signed, int carry_blk, uint8_t* maps_buf, uint64_t* cin_buf,
                                  uint32_t* out_u32, int out_len, int nb, int g, cudaStream_t st) {
        if (use_signed) {
            if (carry_blk == 128)      launch_resolve_impl<CyclicWrap, true, 128>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else if (carry_blk == 256) launch_resolve_impl<CyclicWrap, true, 256>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else if (carry_blk == 512) launch_resolve_impl<CyclicWrap, true, 512>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else                       launch_resolve_impl<CyclicWrap, true, 1024>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
        } else {
            if (carry_blk == 128)      launch_resolve_impl<CyclicWrap, false, 128>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else if (carry_blk == 256) launch_resolve_impl<CyclicWrap, false, 256>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else if (carry_blk == 512) launch_resolve_impl<CyclicWrap, false, 512>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
            else                       launch_resolve_impl<CyclicWrap, false, 1024>(maps_buf, cin_buf, out_u32, out_len, nb, g, st);
        }
    }

    template<bool S, bool D3, int CB>
    static void launch_linear_carry_impl(bool use_dlb, const uint32_t* r0, const uint32_t* r1, uint32_t* out_u32,
                                         uint8_t* maps_buf, uint64_t* dlb_ctrl, fast_detail::DlbSlot* dlb_slots,
                                         int coeff_count, int out_len, int nb, int g, uint32_t scale_a, uint32_t add0, cudaStream_t st,
                                         const uint64_t* exp_msb = nullptr, const uint32_t* bit_cursor = nullptr,
                                         uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
        if (use_dlb && exp_msb == nullptr) {
            if constexpr (S) {
                fast_detail::crt_linear_scale_carry_dlb_signed_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                    r0, r1, reinterpret_cast<int32_t*>(out_u32), dlb_ctrl, dlb_slots,
                    coeff_count, out_len, nb, g, scale_a, add0);
            } else {
                fast_detail::crt_linear_scale_carry_dlb_u_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                    r0, r1, out_u32, dlb_ctrl, dlb_slots,
                    coeff_count, out_len, nb, g, scale_a, add0);
            }
        } else {
            if constexpr (S) {
                fast_detail::crt_linear_scale_carry_signed_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                    r0, r1, reinterpret_cast<int32_t*>(out_u32),
                    reinterpret_cast<fast_detail::FastCarryMap*>(maps_buf),
                    coeff_count, out_len, g, scale_a, add0, exp_msb, bit_cursor, bit_off, witness_val);
            } else {
                fast_detail::crt_linear_scale_carry_u_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                    r0, r1, out_u32, reinterpret_cast<fast_detail::UCarryMap*>(maps_buf),
                    coeff_count, out_len, g, scale_a, add0, exp_msb, bit_cursor, bit_off, witness_val);
            }
        }
    }

    template<bool S, bool D3>
    static void launch_linear_carry_cb(bool use_dlb, int carry_blk, const uint32_t* r0, const uint32_t* r1, uint32_t* out_u32,
                                       uint8_t* maps_buf, uint64_t* dlb_ctrl, fast_detail::DlbSlot* dlb_slots,
                                       int coeff_count, int out_len, int nb, int g, uint32_t scale_a, uint32_t add0, cudaStream_t st,
                                       const uint64_t* exp_msb = nullptr, const uint32_t* bit_cursor = nullptr,
                                       uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
        if (carry_blk == 128)      launch_linear_carry_impl<S, D3, 128>(use_dlb, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
        else if (carry_blk == 256) launch_linear_carry_impl<S, D3, 256>(use_dlb, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
        else if (carry_blk == 512) launch_linear_carry_impl<S, D3, 512>(use_dlb, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
        else                       launch_linear_carry_impl<S, D3, 1024>(use_dlb, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
    }

    static void launch_linear_carry_on(bool use_signed, int carry_blk, int g,
                                       const uint32_t* r0, const uint32_t* r1, uint32_t* out_u32,
                                       uint8_t* maps_buf, uint64_t* cin_buf,
                                       uint64_t* dlb_ctrl, fast_detail::DlbSlot* dlb_slots,
                                       int coeff_count, int out_len, int nb, uint32_t scale_a, uint32_t add0, cudaStream_t st,
                                       const uint64_t* exp_msb = nullptr, const uint32_t* bit_cursor = nullptr,
                                       uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
        const bool three_dig = (g >= 20);
#if GFPPS_OPT_DLB_CARRY
        const bool use_dlb = (exp_msb == nullptr && nb > 1 && dlb_ctrl != nullptr && dlb_slots != nullptr);
#else
        const bool use_dlb = false;
#endif
        if (use_signed) {
            if (three_dig) launch_linear_carry_cb<true, true>(use_dlb, carry_blk, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
            else           launch_linear_carry_cb<true, false>(use_dlb, carry_blk, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
        } else {
            if (three_dig) launch_linear_carry_cb<false, true>(use_dlb, carry_blk, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
            else           launch_linear_carry_cb<false, false>(use_dlb, carry_blk, r0, r1, out_u32, maps_buf, dlb_ctrl, dlb_slots, coeff_count, out_len, nb, g, scale_a, add0, st, exp_msb, bit_cursor, bit_off, witness_val);
        }
        if (!use_dlb && nb > 1) launch_resolve_on<false>(use_signed, carry_blk, maps_buf, cin_buf, out_u32, out_len, nb, g, st);
    }

    template<bool S, bool D3, int CB>
    static void launch_cyclic_carry_impl(const uint32_t* r0, const uint32_t* r1, const uint32_t* t_u32,
                                         uint32_t* out_u32, uint8_t* maps_buf, int m_len, int nb, int g, cudaStream_t st) {
        if constexpr (S) {
            fast_detail::crt_cyclic_add_carry_signed_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                r0, r1, reinterpret_cast<const int32_t*>(t_u32), reinterpret_cast<int32_t*>(out_u32),
                reinterpret_cast<fast_detail::FastCarryMap*>(maps_buf), m_len, g);
        } else {
            fast_detail::crt_cyclic_add_carry_u_kernel<CB, D3><<<nb, CB >> 2, 0, st>>>(
                r0, r1, t_u32, out_u32, reinterpret_cast<fast_detail::UCarryMap*>(maps_buf), m_len, g);
        }
    }

    template<bool S, bool D3>
    static void launch_cyclic_carry_cb(int carry_blk, const uint32_t* r0, const uint32_t* r1, const uint32_t* t_u32,
                                       uint32_t* out_u32, uint8_t* maps_buf, int m_len, int nb, int g, cudaStream_t st) {
        if (carry_blk == 128)      launch_cyclic_carry_impl<S, D3, 128>(r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
        else if (carry_blk == 256) launch_cyclic_carry_impl<S, D3, 256>(r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
        else if (carry_blk == 512) launch_cyclic_carry_impl<S, D3, 512>(r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
        else                       launch_cyclic_carry_impl<S, D3, 1024>(r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
    }

    static void launch_cyclic_carry_on(bool use_signed, int carry_blk, int g,
                                       const uint32_t* r0, const uint32_t* r1, const uint32_t* t_u32,
                                       uint32_t* out_u32, uint8_t* maps_buf, uint64_t* cin_buf,
                                       int m_len, int nb, cudaStream_t st) {
        const bool three_dig = (g >= 20);
        if (use_signed) {
            if (three_dig) launch_cyclic_carry_cb<true, true>(carry_blk, r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
            else           launch_cyclic_carry_cb<true, false>(carry_blk, r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
        } else {
            if (three_dig) launch_cyclic_carry_cb<false, true>(carry_blk, r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
            else           launch_cyclic_carry_cb<false, false>(carry_blk, r0, r1, t_u32, out_u32, maps_buf, m_len, nb, g, st);
        }
        launch_resolve_on<true>(use_signed, carry_blk, maps_buf, cin_buf, out_u32, m_len, nb, g, st);
    }

    static void mont_on(const fast_detail::NttPlan& ntt_full, const fast_detail::NttPlan& ntt_half,
                        bool use_signed, int carry_blk, int m_len, int g,
                        const uint32_t* x, const uint32_t* y, uint32_t* out,
                        uint32_t* r0, uint32_t* r1, uint32_t* t_u32, uint32_t* q_u32,
                        const uint32_t* fi0, const uint32_t* fi1, const uint32_t* hn0, const uint32_t* hn1,
                        uint32_t* cmul0, uint32_t* cmul1,
                        uint8_t* maps_buf, uint64_t* cin_buf,
                        uint64_t* dlb_ctrl, fast_detail::DlbSlot* dlb_slots,
                        bool square, uint32_t scale_a,
                        const uint32_t* cached0, const uint32_t* cached1, cudaStream_t st,
                        const uint64_t* exp_msb = nullptr, const uint32_t* bit_cursor = nullptr,
                        uint32_t bit_off = 0u, uint32_t witness_val = 1u) {
        const int nb_m  = (m_len + carry_blk - 1) / carry_blk;
        const int nb_2m = (2 * m_len + carry_blk - 1) / carry_blk;
        if (use_signed) {
            if (square) ntt_full.convolve<true, 3>(x, r0, r1, nullptr, nullptr, m_len, st, 2 * m_len - 1);
            else if (cached0) ntt_full.convolve<false, 3>(x, r0, r1, cached0, cached1, m_len, st, 2 * m_len - 1);
            else {
                ntt_full.cache<3>(y, cmul0, cmul1, m_len, st);
                ntt_full.convolve<false, 3>(x, r0, r1, cmul0, cmul1, m_len, st, 2 * m_len - 1);
            }
            launch_linear_carry_on(true, carry_blk, g, r0, r1, t_u32, maps_buf, cin_buf, dlb_ctrl, dlb_slots, 2 * m_len - 1, 2 * m_len, nb_2m, scale_a, 0u, st, exp_msb, bit_cursor, bit_off, witness_val);
            ntt_full.convolve<false, 3>(t_u32, r0, r1, fi0, fi1, m_len, st, m_len);
            launch_linear_carry_on(true, carry_blk, g, r0, r1, q_u32, maps_buf, cin_buf, dlb_ctrl, dlb_slots, 2 * m_len - 1, m_len, nb_m, 1u, 0u, st);
            ntt_half.convolve<false, 4>(q_u32, r0, r1, hn0, hn1, m_len, st, m_len);
            launch_cyclic_carry_on(true, carry_blk, g, r0, r1, t_u32, out, maps_buf, cin_buf, m_len, nb_m, st);
        } else {
            if (square) ntt_full.convolve<true, 1>(x, r0, r1, nullptr, nullptr, m_len, st, 2 * m_len - 1);
            else if (cached0) ntt_full.convolve<false, 1>(x, r0, r1, cached0, cached1, m_len, st, 2 * m_len - 1);
            else {
                ntt_full.cache<1>(y, cmul0, cmul1, m_len, st);
                ntt_full.convolve<false, 1>(x, r0, r1, cmul0, cmul1, m_len, st, 2 * m_len - 1);
            }
            launch_linear_carry_on(false, carry_blk, g, r0, r1, t_u32, maps_buf, cin_buf, dlb_ctrl, dlb_slots, 2 * m_len - 1, 2 * m_len, nb_2m, scale_a, 0u, st, exp_msb, bit_cursor, bit_off, witness_val);
            ntt_full.convolve<false, 1>(t_u32, r0, r1, fi0, fi1, m_len, st, m_len);
            launch_linear_carry_on(false, carry_blk, g, r0, r1, q_u32, maps_buf, cin_buf, dlb_ctrl, dlb_slots, 2 * m_len - 1, m_len, nb_m, 1u, 0u, st);
            ntt_half.convolve<false, 2>(q_u32, r0, r1, hn0, hn1, m_len, st, m_len);
            launch_cyclic_carry_on(false, carry_blk, g, r0, r1, t_u32, out, maps_buf, cin_buf, m_len, nb_m, st);
        }
    }

    void full_mul_mod_R(const uint32_t* x_u32, const uint32_t* c0, const uint32_t* c1,
                        uint32_t* out_u32, uint32_t add0 = 0) {
        if (use_signed_) ntt_full_.convolve<false, 3>(x_u32, r0_, r1_, c0, c1, m_, stream_, m_);
        else             ntt_full_.convolve<false, 1>(x_u32, r0_, r1_, c0, c1, m_, stream_, m_);
        launch_linear_carry_on(use_signed_, carry_blk_, g_, r0_, r1_, out_u32, maps_buf_, cin_buf_, dlb_ctrl_, dlb_slots_,
                               2 * m_ - 1, m_, nb_m_, 1u, add0, stream_);
    }

    void mont(const uint32_t* x, const uint32_t* y, uint32_t* out,
              bool square = false, uint32_t scale_a = 1u,
              const uint32_t* cached0 = nullptr, const uint32_t* cached1 = nullptr) {
        if (!square && !cached0) ensure_cmul_alloc();
        mont_on(ntt_full_, ntt_half_, use_signed_, carry_blk_, m_, g_,
                x, y, out, r0_, r1_, t_u32_, q_u32_, fi0_, fi1_, hn0_, hn1_, cmul0_, cmul1_,
                maps_buf_, cin_buf_, dlb_ctrl_, dlb_slots_, square, scale_a, cached0, cached1, stream_);
    }

    void put_raw(uint32_t* dst, const cpp_int& z) {
        if (use_signed_) {
            auto h = fast_detail::z_to_balanced_limbs(z, g_, m_);
            ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(m_) * 4, cudaMemcpyHostToDevice, stream_), "put_raw_s");
            ck(cudaStreamSynchronize(stream_), "put_raw_s sync");
        } else {
            auto h = fast_detail::z_to_limbs(z, g_, m_);
            ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(m_) * 4, cudaMemcpyHostToDevice, stream_), "put_raw_u");
            ck(cudaStreamSynchronize(stream_), "put_raw_u sync");
        }
    }

    cpp_int get_raw(const uint32_t* src) {
        if (use_signed_) {
            std::vector<int32_t> h(m_);
            ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToHost, stream_), "get_raw_s");
            ck(cudaStreamSynchronize(stream_), "get_raw_s sync");
            return fast_detail::balanced_limbs_to_z(h, g_);
        } else {
            std::vector<uint32_t> h(m_);
            ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToHost, stream_), "get_raw_u");
            ck(cudaStreamSynchronize(stream_), "get_raw_u sync");
            return fast_detail::limbs_to_z(h, g_);
        }
    }

    void pow2_mont_domain(uint32_t exp_val, uint32_t* out) {
        ck(cudaMemcpyAsync(out, d_one_m_, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToDevice, stream_), "pow2 init");
        if (exp_val == 0) return;
        int top = 31;
        while (top > 0 && ((exp_val >> top) & 1u) == 0) --top;
        for (int bit = top; bit >= 0; --bit) mont(out, out, out, true, ((exp_val >> bit) & 1u) ? 2u : 1u);
    }

    void ensure_ext_converters() {
        if (ext_conv_ready_) return;
        pow2_mont_domain(e_int_ - e_ext_, d_ext2int_);
        pow2_mont_domain(e_ext_, d_tmp_);
        mont(d_tmp_, d_ord1_, d_rext_m_, false, 1u);
        ext_conv_ready_ = true;
    }

    void flush_pending() {
        if (pending_bits_ == 0) return;
        for (int b = pending_bits_ - 1; b >= 0; --b) {
            const bool mul = ((pending_pat_ >> b) & 1u) != 0u;
            if (exec_[mul ? 1 : 0]) ck(cudaGraphLaunch(exec_[mul ? 1 : 0], stream_), "launch step flush");
            else mont(d_state_, d_state_, d_state_, true, mul ? witness_ : 1u);
        }
        pending_pat_ = 0u; pending_bits_ = 0;
    }

    void release() noexcept {
        for (int i = 0; i < 2; ++i) { if (pace_ev_[i]) { cudaEventDestroy(pace_ev_[i]); pace_ev_[i] = nullptr; } pace_armed_[i] = false; }
        if (exec_win64_) { cudaGraphExecDestroy(exec_win64_); exec_win64_ = nullptr; }
        if (graph_win64_) { cudaGraphDestroy(graph_win64_); graph_win64_ = nullptr; }
        have_win64_ = false;
        if (d_exp_msb_) { cudaFree(d_exp_msb_); d_exp_msb_ = nullptr; d_exp_words_cap_ = 0; }
        if (d_bit_cursor_) { cudaFree(d_bit_cursor_); d_bit_cursor_ = nullptr; }
        if (exec64_0_) { cudaGraphExecDestroy(exec64_0_); exec64_0_ = nullptr; }
        if (graph64_0_) { cudaGraphDestroy(graph64_0_); graph64_0_ = nullptr; }
        if (exec64_1_) { cudaGraphExecDestroy(exec64_1_); exec64_1_ = nullptr; }
        if (graph64_1_) { cudaGraphDestroy(graph64_1_); graph64_1_ = nullptr; }
        have_graphs64_ = false;
        for (int p = 0; p < 16; ++p) {
            if (exec4_[p]) { cudaGraphExecDestroy(exec4_[p]); exec4_[p] = nullptr; }
            if (graphs4_[p]) { cudaGraphDestroy(graphs4_[p]); graphs4_[p] = nullptr; }
        }
        have_graphs4_ = false;
        for (int i = 0; i < 2; ++i) {
            if (exec_[i]) { cudaGraphExecDestroy(exec_[i]); exec_[i] = nullptr; }
            if (graphs_[i]) { cudaGraphDestroy(graphs_[i]); graphs_[i] = nullptr; }
        }
        if (cmul0_) { cudaFree(cmul0_); cmul0_ = nullptr; }
        if (cmul1_) { cudaFree(cmul1_); cmul1_ = nullptr; }
        cmul_ready_ = false;
        if (work_slab_) { cudaFree(work_slab_); work_slab_ = nullptr; }
        ntt_full_.release(); ntt_half_.release();
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

public:
    FastMontgomeryEngine(const cpp_int& modulus, uint32_t witness, bool use_graphs,
                         uint32_t ext_bits, const std::atomic<bool>* stop_flag = nullptr)
        : ext_bits_(ext_bits), n_(modulus), witness_(witness), use_graphs_(use_graphs), stop_flag_(stop_flag) {
        if (n_ < 3 || (n_ & 1) == 0)
            throw std::runtime_error("Montgomery modulus must be odd and >= 3");
        const unsigned nbits = boost::multiprecision::msb(n_) + 1;
        unsigned needed_ext = (witness_ == 2u) ? (nbits + 1) : (boost::multiprecision::msb(n_ * witness_) + 1);
        m_ext_ = static_cast<int>((needed_ext + ext_bits_ - 1) / ext_bits_);
        if (m_ext_ < 1 || m_ext_ > (1 << 20))
            throw std::runtime_error("modulus exceeds supported limb/NTT limit");
        e_ext_ = ext_bits_ * static_cast<uint32_t>(m_ext_);
        radix_power_ = cpp_int(1) << e_ext_;

        struct Shape { int m = std::numeric_limits<int>::max(), g = 16, om = 1, s = 5; };
        const uint64_t req_bits = std::max<uint64_t>(static_cast<uint64_t>(nbits) + 34ull, static_cast<uint64_t>(e_ext_));
        auto pick_shape = [&](bool is_signed) -> Shape {
            Shape best;
            const int max_cg = is_signed ? 23 : 22;
            for (int cg = 16; cg <= max_cg; ++cg) {
                const uint64_t min_m = (req_bits + cg - 1) / cg;
                const uint64_t max_d = is_signed ? (1ull << (cg - 1)) : ((1ull << cg) - 1ull);
                const uint64_t sq_d = max_d * max_d;
                const uint64_t crt_cap = is_signed ? fast_detail::kHalfP0P1 : (fast_detail::kP0P1 - 1ull);
                const int oms[3] = {1, 3, 5};
                for (int oi = 0; oi < 3; ++oi) {
                    int om = oms[oi], s = 5;
                    while (static_cast<uint64_t>(om) * (1ull << s) < min_m) ++s;
                    if (s > 20) continue;
                    const uint64_t cm = static_cast<uint64_t>(om) * (1ull << s);
                    if (cm > crt_cap / sq_d) continue;
                    if (static_cast<int>(cm) < best.m ||
                        (static_cast<int>(cm) == best.m && om < best.om) ||
                        (static_cast<int>(cm) == best.m && om == best.om && cg < best.g))
                        best = Shape{static_cast<int>(cm), cg, om, s};
                }
            }
            return best;
        };

        Shape sh_u = pick_shape(false), sh_s = pick_shape(true);
        // Auto-select Balanced-Signed whenever it shrinks NTT length or eliminates radix-3/5; otherwise Unsigned!
        use_signed_ = (sh_s.m < sh_u.m) || (sh_s.m == sh_u.m && sh_s.om < sh_u.om);
        if (const char* env_s = std::getenv("GFPPS_SIGNED_MODE")) {
            if (std::string(env_s) == "0" || std::string(env_s) == "unsigned") use_signed_ = false;
            else if (std::string(env_s) == "1" || std::string(env_s) == "signed") use_signed_ = true;
            else if (std::string(env_s) == "auto") use_signed_ = (sh_s.m < sh_u.m) || (sh_s.m == sh_u.m && sh_s.om < sh_u.om);
        }
        if (!use_signed_ && sh_u.m == std::numeric_limits<int>::max()) use_signed_ = true;
        const Shape chosen_sh = use_signed_ ? sh_s : sh_u;
        if (chosen_sh.m == std::numeric_limits<int>::max())
            throw std::runtime_error("CRT coefficient range exceeded");

        g_ = chosen_sh.g; m_ = chosen_sh.m; om_ = chosen_sh.om; s_ = chosen_sh.s; len_ = 2 * m_;
        e_int_ = static_cast<uint32_t>(g_) * static_cast<uint32_t>(m_);
        carry_blk_ = (m_ <= 32768) ? 256 : ((m_ <= 131072) ? 512 : 1024);
        nb_m_ = (m_ + carry_blk_ - 1) / carry_blk_;
        nb_2m_ = (2 * m_ + carry_blk_ - 1) / carry_blk_;

        try {
            ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
            ck(cudaEventCreateWithFlags(&pace_ev_[0], cudaEventDisableTiming), "pace0");
            ck(cudaEventCreateWithFlags(&pace_ev_[1], cudaEventDisableTiming), "pace1");

            int dev = 0; cudaDeviceProp prop{};
            ck(cudaGetDevice(&dev), "get dev");
            ck(cudaGetDeviceProperties(&prop, dev), "get dev prop");
            const int sm_count = std::max(1, prop.multiProcessorCount);
            const std::string layout_mode = fast_detail::detect_layout_mode();
            const bool is_mps = (layout_mode == "mps");

            const int max_nb_2m = std::max(1, (2 * m_ + 127) / 128);
            const size_t sz_len = align256(static_cast<size_t>(len_) * 4);
            const size_t sz_m   = align256(static_cast<size_t>(m_) * 4);
            const size_t sz_2m  = align256(static_cast<size_t>(2 * m_) * 4);
            const size_t sz_map = align256(static_cast<size_t>(max_nb_2m) * 16);
            const size_t sz_cin = align256(static_cast<size_t>(max_nb_2m) * 8);
            const size_t sz_dctrl = align256(16);
            const size_t sz_dslot = align256(static_cast<size_t>(max_nb_2m) * sizeof(fast_detail::DlbSlot));
            const size_t sz_flg = align256(4);
            const size_t total_slab = 4 * sz_len + 2 * sz_m + sz_2m + 8 * sz_m + sz_map + sz_cin + sz_dctrl + sz_dslot + sz_flg;
            ck(cudaMalloc(&work_slab_, total_slab), "work_slab");
            uint8_t* ptr = work_slab_;
            auto take_u32 = [&](size_t bytes) { uint32_t* p = reinterpret_cast<uint32_t*>(ptr); ptr += bytes; return p; };
            r0_ = take_u32(sz_len); r1_ = take_u32(sz_len);
            fi0_ = take_u32(sz_len); fi1_ = take_u32(sz_len);
            hn0_ = take_u32(sz_m);   hn1_ = take_u32(sz_m);
            t_u32_ = take_u32(sz_2m);
            q_u32_ = take_u32(sz_m);
            d_state_ = take_u32(sz_m);
            d_tmp_ = take_u32(sz_m);
            d_b_ = take_u32(sz_m);
            d_one_m_ = take_u32(sz_m);
            d_ord1_ = take_u32(sz_m);
            d_rext_m_ = take_u32(sz_m);
            d_ext2int_ = take_u32(sz_m);
            maps_buf_ = ptr; ptr += sz_map;
            cin_buf_ = reinterpret_cast<uint64_t*>(ptr); ptr += sz_cin;
            dlb_ctrl_ = reinterpret_cast<uint64_t*>(ptr); ptr += sz_dctrl;
            dlb_slots_ = reinterpret_cast<fast_detail::DlbSlot*>(ptr); ptr += sz_dslot;
            d_flag_ = take_u32(sz_flg);
            const uint64_t init_dlb[2] = {0ull, 1ull};
            ck(cudaMemcpyAsync(dlb_ctrl_, init_dlb, 16, cudaMemcpyHostToDevice, stream_), "dlb ctrl init");
            ck(cudaMemsetAsync(dlb_slots_, 0, sz_dslot, stream_), "dlb slots clr");

            ntt_half_.init(om_, s_, 0, is_mps, -1, stream_);
            ntt_full_.init(om_, s_ + 1, 0, is_mps, -1, stream_);

            put_raw(d_tmp_, n_);
            if (use_signed_) { ntt_full_.cache<3>(d_tmp_, fi0_, fi1_, m_, stream_); ntt_half_.cache<4>(d_tmp_, hn0_, hn1_, m_, stream_); }
            else             { ntt_full_.cache<1>(d_tmp_, fi0_, fi1_, m_, stream_); ntt_half_.cache<2>(d_tmp_, hn0_, hn1_, m_, stream_); }

            ck(cudaMemsetAsync(d_ord1_, 0, static_cast<size_t>(m_) * 4, stream_), "ord1 clr");
            uint32_t one = 1u;
            ck(cudaMemcpyAsync(d_ord1_, &one, 4, cudaMemcpyHostToDevice, stream_), "ord1 set");

            if (e_int_ <= 2048) {
                cpp_int mask = (cpp_int(1) << e_int_) - 1, inv = 1;
                for (unsigned k = 1; k < e_int_;) {
                    unsigned next = std::min(e_int_, k * 2);
                    cpp_int mk = (cpp_int(1) << next) - 1;
                    inv = (inv * (2 - (n_ & mk) * inv)) & mk;
                    k = next;
                }
                cpp_int negInv = (-inv) & mask;
                if (((n_ * negInv + 1) & mask) != 0) throw std::runtime_error("Montgomery inverse validation failed");
                put_raw(d_b_, negInv);
            } else {
                ensure_cmul_alloc();
                const unsigned seed_limbs = 16, seed_bits = static_cast<unsigned>(g_) * seed_limbs;
                cpp_int smask = (cpp_int(1) << seed_bits) - 1, inv = 1;
                for (unsigned k = 1; k < seed_bits;) {
                    unsigned next = std::min(seed_bits, k * 2);
                    cpp_int mk = (cpp_int(1) << next) - 1;
                    inv = (inv * (2 - (n_ & mk) * inv)) & mk;
                    k = next;
                }
                put_raw(d_b_, (-inv) & smask);
                int cur = static_cast<int>(seed_limbs);
                while (cur < m_) {
                    if (stop_flag_ && stop_flag_->load(std::memory_order_relaxed))
                        throw std::runtime_error("interrupted during Montgomery setup");
                    const int next = std::min(m_, cur * 2);
                    full_mul_mod_R(d_b_, fi0_, fi1_, d_tmp_, 2u);
                    if (use_signed_) ntt_full_.cache<3>(d_tmp_, cmul0_, cmul1_, m_, stream_);
                    else             ntt_full_.cache<1>(d_tmp_, cmul0_, cmul1_, m_, stream_);
                    full_mul_mod_R(d_b_, cmul0_, cmul1_, d_b_, 0u);
                    if (next < m_) fast_detail::zero_tail_kernel<<<(m_ - next + 255) / 256, 256, 0, stream_>>>(d_b_, next, m_);
                    cur = next;
                }
                full_mul_mod_R(d_b_, fi0_, fi1_, d_tmp_, 1u);
                ck(cudaMemsetAsync(d_flag_, 0, 4, stream_), "inv chk clr");
                fast_detail::check_all_zero_kernel<<<(m_ + 255) / 256, 256, 0, stream_>>>(d_tmp_, m_, d_flag_);
                uint32_t bad = 0;
                ck(cudaMemcpyAsync(&bad, d_flag_, 4, cudaMemcpyDeviceToHost, stream_), "inv chk rd");
                ck(cudaStreamSynchronize(stream_), "inv chk sync");
                if (bad != 0u) throw std::runtime_error("GPU Montgomery inverse validation failed");
            }
            if (cmul_ready_) { cudaFree(cmul0_); cudaFree(cmul1_); cmul0_ = cmul1_ = nullptr; cmul_ready_ = false; }
            put_raw(d_tmp_, n_);

            cpp_int rmod = fast_detail::pow2_mod_fast(e_int_, n_);
            put_raw(d_one_m_, rmod);
            ck(cudaMemcpyAsync(d_state_, d_one_m_, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToDevice, stream_), "init state");

            const bool no_auto = (std::getenv("GFPPS_NO_AUTOTUNE") && std::atoi(std::getenv("GFPPS_NO_AUTOTUNE")) != 0);
            int forced_tlf = 0, forced_tlh = 0, forced_cb = 0, forced_o3 = -1;
            if (const char* v = std::getenv("GFPPS_FORCE_TILE_FULL")) { int x = std::atoi(v); if (x >= 9 && x <= 12 && x <= s_ + 1) forced_tlf = x; }
            if (const char* v = std::getenv("GFPPS_FORCE_TILE_HALF")) { int x = std::atoi(v); if (x >= 9 && x <= 12 && x <= s_) forced_tlh = x; }
            if (const char* v = std::getenv("GFPPS_FORCE_CARRY_BLK")) { int x = std::atoi(v); if (x == 128 || x == 256 || x == 512 || x == 1024) forced_cb = x; }
            if (const char* v = std::getenv("GFPPS_FORCE_OCC3"))      { forced_o3 = (std::atoi(v) != 0) ? 1 : 0; }

            auto build_ntt_cands = [&](int ps, int forced_tl) {
                std::vector<std::pair<int, bool>> out;
                if (ps < 9) { out.push_back({ps, false}); return out; }
                const int plen = om_ * (1 << ps);
                std::vector<int> tls;
                if (forced_tl != 0) tls.push_back(forced_tl);
                else {
                    bool any_3p = false;
                    for (int tl : {9, 10, 11, 12}) {
                        if (tl > ps) continue;
                        const int Gu = ps - tl;
                        if (Gu == 0 || fast_detail::top_fused_supported(om_, Gu, tl)) any_3p = true;
                    }
                    for (int tl : {9, 10, 11, 12}) {
                        if (tl > ps) continue;
                        const int Gu = ps - tl;
                        if (any_3p && !(Gu == 0 || fast_detail::top_fused_supported(om_, Gu, tl))) continue;
                        const int t_ctas = (plen >> tl) * 2;
                        if (t_ctas > sm_count * 16 && tl < 12) continue;
                        if (tl == 12 && !is_mps && t_ctas < sm_count / 2) continue;
                        if (tl == 9 && (is_mps || plen > std::max(98304, sm_count * 1152))) continue;
                        if (tl == 10 && plen > 327680) continue;
                        if (is_mps && tl == 10 && ps >= 12 && plen >= 32768) continue;
                        tls.push_back(tl);
                    }
                    if (tls.empty()) tls.push_back(std::min(ps, 11));
                }
                for (int tl : tls) {
                    if (tl <= 10 || !KBN_OPT_TILE_LB) out.push_back({tl, false});
                    else if (forced_o3 != -1) out.push_back({tl, forced_o3 == 1});
                    else {
                        out.push_back({tl, false});
                        if (((plen >> tl) * 2) > sm_count * 2 || is_mps) out.push_back({tl, true});
                    }
                }
                return out;
            };

            std::vector<int> cb_cands;
            if (forced_cb != 0) cb_cands.push_back(forced_cb);
            else {
                for (int cb : {128, 256, 512, 1024}) {
                    if (m_ < cb) continue;
                    if (is_mps && cb < 512) continue;
                    if (!is_mps && m_ <= 32768 && cb > 512) continue;
                    if (m_ > 32768 && m_ <= 131072 && cb < 256 && !(cb == 128 && !is_mps && sm_count >= 128 && (2 * m_) / 128 <= 1024)) continue;
                    if (m_ > 131072 && cb < 512) continue;
                    cb_cands.push_back(cb);
                }
                if (cb_cands.empty()) cb_cands.push_back(1024);
            }

            auto full_cands = build_ntt_cands(s_ + 1, forced_tlf);
            auto half_cands = build_ntt_cands(s_, forced_tlh);

            const bool fully_auto = (forced_tlf == 0 && forced_tlh == 0 && forced_cb == 0 && forced_o3 == -1);
            const std::string cache_key = fast_detail::make_gfpps_layout_key(prop, om_, s_, g_, use_signed_, layout_mode);
            fast_detail::GfppsLayoutChoice chosen{full_cands[0].first, full_cands[0].second, half_cands[0].first, half_cands[0].second, cb_cands[0], 0.0};

            auto in_cands = [&](const fast_detail::GfppsLayoutChoice& lc) {
                bool ok_cb = std::find(cb_cands.begin(), cb_cands.end(), lc.carry_blk) != cb_cands.end();
                bool ok_f = false, ok_h = false;
                for (auto& x : full_cands) if (x.first == lc.tl_full && x.second == lc.occ3_full) ok_f = true;
                for (auto& x : half_cands) if (x.first == lc.tl_half && x.second == lc.occ3_half) ok_h = true;
                return ok_cb && ok_f && ok_h;
            };

            std::string cache_tag = "default";
            bool need_tune = use_graphs_ && !no_auto && (s_ >= 9) && (nbits >= 16384) &&
                             (cb_cands.size() > 1 || full_cands.size() > 1 || half_cands.size() > 1);
            if (need_tune && fully_auto && fast_detail::lookup_gfpps_layout_cache(cache_key, chosen, cache_tag) && in_cands(chosen))
                need_tune = false;

            if (need_tune) {
                const auto tune_t0 = std::chrono::steady_clock::now();
                int tune_streams = 1;
                const size_t per_s_bytes = 2 * sz_len + sz_2m + 2 * sz_m + sz_map + sz_cin + sz_dctrl + sz_dslot;
                if (is_mps) {
                    tune_streams = (len_ <= 65536) ? 8 : ((len_ <= 196608) ? 6 : ((len_ <= 524288) ? 4 : 2));
                    const int sm_cap_st = (sm_count <= 32) ? 2 : ((sm_count <= 80) ? 4 : 8);
                    const int l2_cap_st = std::max(2, static_cast<int>((0.60 * static_cast<double>(prop.l2CacheSize)) / std::max<double>(1.0, 56.0 * static_cast<double>(m_))));
                    tune_streams = std::min(tune_streams, std::min(sm_cap_st, l2_cap_st));
                    if (const char* pct_env = std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")) {
                        int pct = std::atoi(pct_env); if (pct > 0 && pct < 50) tune_streams = std::min(tune_streams, 2);
                    }
                    if (const char* env_ks = std::getenv("GFPPS_MPS_TUNE_STREAMS")) {
                        int v = std::atoi(env_ks); if (v >= 1 && v <= 8) tune_streams = v;
                    }
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                        while (tune_streams > 1 && static_cast<size_t>(tune_streams - 1) * per_s_bytes > std::min<size_t>(free_b / 16u, 128ull << 20))
                            --tune_streams;
                    }
                }
                struct TuneCtx {
                    cudaStream_t st = nullptr;
                    uint32_t *r0 = nullptr, *r1 = nullptr, *t_u32 = nullptr, *q_u32 = nullptr, *state = nullptr;
                    uint8_t* maps = nullptr; uint64_t* cin = nullptr;
                    uint64_t* dlb_ctrl = nullptr; fast_detail::DlbSlot* dlb_slots = nullptr;
                    cudaEvent_t done_ev = nullptr;
                };
                std::vector<TuneCtx> ctxs(static_cast<size_t>(tune_streams));
                uint8_t* extra_slab = nullptr; cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                auto cleanup_tune = [&]() noexcept {
                    for (size_t k = 1; k < ctxs.size(); ++k) {
                        if (ctxs[k].done_ev) cudaEventDestroy(ctxs[k].done_ev);
                        if (ctxs[k].st) cudaStreamDestroy(ctxs[k].st);
                    }
                    if (extra_slab) cudaFree(extra_slab);
                    if (ev0) cudaEventDestroy(ev0); if (ev1) cudaEventDestroy(ev1);
                };
                try {
                    ck(cudaEventCreate(&ev0), "t ev0"); ck(cudaEventCreate(&ev1), "t ev1");
                    ctxs[0] = TuneCtx{stream_, r0_, r1_, t_u32_, q_u32_, d_state_, maps_buf_, cin_buf_, dlb_ctrl_, dlb_slots_, nullptr};
                    if (tune_streams > 1) {
                        ck(cudaMalloc(&extra_slab, per_s_bytes * static_cast<size_t>(tune_streams - 1)), "t slab");
                        for (int k = 1; k < tune_streams; ++k) {
                            ck(cudaStreamCreateWithFlags(&ctxs[k].st, cudaStreamNonBlocking), "t st");
                            ck(cudaEventCreateWithFlags(&ctxs[k].done_ev, cudaEventDisableTiming), "t dev");
                            uint8_t* p = extra_slab + per_s_bytes * static_cast<size_t>(k - 1);
                            ctxs[k].r0 = reinterpret_cast<uint32_t*>(p); p += sz_len;
                            ctxs[k].r1 = reinterpret_cast<uint32_t*>(p); p += sz_len;
                            ctxs[k].t_u32 = reinterpret_cast<uint32_t*>(p); p += sz_2m;
                            ctxs[k].q_u32 = reinterpret_cast<uint32_t*>(p); p += sz_m;
                            ctxs[k].state = reinterpret_cast<uint32_t*>(p); p += sz_m;
                            ctxs[k].maps = p; p += sz_map;
                            ctxs[k].cin = reinterpret_cast<uint64_t*>(p); p += sz_cin;
                            ctxs[k].dlb_ctrl = reinterpret_cast<uint64_t*>(p); p += sz_dctrl;
                            ctxs[k].dlb_slots = reinterpret_cast<fast_detail::DlbSlot*>(p);
                            const uint64_t init_d[2] = {0ull, 1ull};
                            ck(cudaMemcpyAsync(ctxs[k].dlb_ctrl, init_d, 16, cudaMemcpyHostToDevice, ctxs[k].st), "t dlb c");
                            ck(cudaMemsetAsync(ctxs[k].dlb_slots, 0, sz_dslot, ctxs[k].st), "t dlb s");
                            ck(cudaMemcpyAsync(ctxs[k].state, d_one_m_, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToDevice, ctxs[k].st), "t init");
                            ck(cudaStreamSynchronize(ctxs[k].st), "t sync");
                        }
                    }

                    std::unordered_map<int, fast_detail::NttPlan> full_pool, half_pool;
                    for (auto& fc : full_cands) if (full_pool.find(fc.first) == full_pool.end()) full_pool[fc.first].init(om_, s_ + 1, fc.first, is_mps, fc.second ? 1 : 0, stream_);
                    for (auto& hc : half_cands) if (half_pool.find(hc.first) == half_pool.end()) half_pool[hc.first].init(om_, s_, hc.first, is_mps, hc.second ? 1 : 0, stream_);

                    int cached_tlf = -1, cached_tlh = -1;
                    auto ensure_cached = [&](const fast_detail::NttPlan& npf, const fast_detail::NttPlan& nph) {
                        if (cached_tlf != npf.tile_log) {
                            if (use_signed_) npf.cache<3>(d_b_, fi0_, fi1_, m_, stream_);
                            else             npf.cache<1>(d_b_, fi0_, fi1_, m_, stream_);
                            cached_tlf = npf.tile_log;
                        }
                        if (cached_tlh != nph.tile_log) {
                            if (use_signed_) nph.cache<4>(d_tmp_, hn0_, hn1_, m_, stream_);
                            else             nph.cache<2>(d_tmp_, hn0_, hn1_, m_, stream_);
                            cached_tlh = nph.tile_log;
                        }
                        ck(cudaStreamSynchronize(stream_), "t cache sync");
                    };

                    const int warm_g = 2;
                    const int meas_g = is_mps ? ((len_ <= 98304) ? 8 : ((len_ <= 327680) ? 5 : 3))
                                              : ((len_ <= 98304) ? 14 : ((len_ <= 327680) ? 8 : 5));
                    auto time_cand = [&](const fast_detail::NttPlan& npf, const fast_detail::NttPlan& nph, int cb) -> double {
                        ensure_cached(npf, nph);
                        std::vector<cudaGraph_t> grs(static_cast<size_t>(tune_streams), nullptr);
                        std::vector<cudaGraphExec_t> exs(static_cast<size_t>(tune_streams), nullptr);
                        for (int k = 0; k < tune_streams; ++k) {
                            ck(cudaStreamBeginCapture(ctxs[k].st, cudaStreamCaptureModeThreadLocal), "t cap");
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t sc = (b & 1) ? witness_ : 1u;
                                mont_on(npf, nph, use_signed_, cb, m_, g_,
                                        ctxs[k].state, ctxs[k].state, ctxs[k].state,
                                        ctxs[k].r0, ctxs[k].r1, ctxs[k].t_u32, ctxs[k].q_u32,
                                        fi0_, fi1_, hn0_, hn1_, nullptr, nullptr,
                                        ctxs[k].maps, ctxs[k].cin, ctxs[k].dlb_ctrl, ctxs[k].dlb_slots,
                                        true, sc, nullptr, nullptr, ctxs[k].st);
                            }
                            ck(cudaStreamEndCapture(ctxs[k].st, &grs[k]), "t end");
                            ck(cudaGraphInstantiate(&exs[k], grs[k], nullptr, nullptr, 0), "t inst");
                        }
                        for (int w = 0; w < warm_g; ++w) for (int k = 0; k < tune_streams; ++k) ck(cudaGraphLaunch(exs[k], ctxs[k].st), "t w");
                        for (int k = 0; k < tune_streams; ++k) ck(cudaStreamSynchronize(ctxs[k].st), "t ws");
                        ck(cudaEventRecord(ev0, ctxs[0].st), "t e0");
                        for (int k = 1; k < tune_streams; ++k) ck(cudaStreamWaitEvent(ctxs[k].st, ev0, 0), "t j0");
                        for (int it = 0; it < meas_g; ++it) for (int k = 0; k < tune_streams; ++k) ck(cudaGraphLaunch(exs[k], ctxs[k].st), "t m");
                        for (int k = 1; k < tune_streams; ++k) {
                            ck(cudaEventRecord(ctxs[k].done_ev, ctxs[k].st), "t d");
                            ck(cudaStreamWaitEvent(ctxs[0].st, ctxs[k].done_ev, 0), "t j1");
                        }
                        ck(cudaEventRecord(ev1, ctxs[0].st), "t e1");
                        ck(cudaEventSynchronize(ev1), "t s1");
                        float ms = 0.0f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "t el");
                        for (int k = 0; k < tune_streams; ++k) { cudaGraphExecDestroy(exs[k]); cudaGraphDestroy(grs[k]); }
                        return static_cast<double>(ms);
                    };

                    const double total_bits_t = 2.0 * static_cast<double>(meas_g) * 4.0 * static_cast<double>(tune_streams);
                    int best_cb = cb_cands[0];
                    if (cb_cands.size() > 1) {
                        const auto& rf = full_cands[full_cands.size() / 2];
                        const auto& rh = half_cands[half_cands.size() / 2];
                        full_pool[rf.first].tile_occ3 = rf.second;
                        half_pool[rh.first].tile_occ3 = rh.second;
                        std::vector<double> csum(cb_cands.size(), 0.0);
                        for (size_t i = 0; i < cb_cands.size(); ++i) csum[i] += time_cand(full_pool[rf.first], half_pool[rh.first], cb_cands[i]);
                        for (size_t i = cb_cands.size(); i-- > 0;) csum[i] += time_cand(full_pool[rf.first], half_pool[rh.first], cb_cands[i]);
                        size_t bi = 0; for (size_t i = 1; i < cb_cands.size(); ++i) if (csum[i] < csum[bi]) bi = i;
                        best_cb = cb_cands[bi];
                    }
                    size_t best_fi = 0;
                    if (full_cands.size() > 1) {
                        const auto& rh = half_cands[half_cands.size() / 2];
                        half_pool[rh.first].tile_occ3 = rh.second;
                        std::vector<double> fsum(full_cands.size(), 0.0);
                        for (size_t i = 0; i < full_cands.size(); ++i) { full_pool[full_cands[i].first].tile_occ3 = full_cands[i].second; fsum[i] += time_cand(full_pool[full_cands[i].first], half_pool[rh.first], best_cb); }
                        for (size_t i = full_cands.size(); i-- > 0;) { full_pool[full_cands[i].first].tile_occ3 = full_cands[i].second; fsum[i] += time_cand(full_pool[full_cands[i].first], half_pool[rh.first], best_cb); }
                        for (size_t i = 1; i < full_cands.size(); ++i) if (fsum[i] < fsum[best_fi]) best_fi = i;
                    }
                    size_t best_hi = 0; double best_us = 0.0;
                    full_pool[full_cands[best_fi].first].tile_occ3 = full_cands[best_fi].second;
                    if (half_cands.size() > 1) {
                        std::vector<double> hsum(half_cands.size(), 0.0);
                        for (size_t i = 0; i < half_cands.size(); ++i) { half_pool[half_cands[i].first].tile_occ3 = half_cands[i].second; hsum[i] += time_cand(full_pool[full_cands[best_fi].first], half_pool[half_cands[i].first], best_cb); }
                        for (size_t i = half_cands.size(); i-- > 0;) { half_pool[half_cands[i].first].tile_occ3 = half_cands[i].second; hsum[i] += time_cand(full_pool[full_cands[best_fi].first], half_pool[half_cands[i].first], best_cb); }
                        for (size_t i = 1; i < half_cands.size(); ++i) if (hsum[i] < hsum[best_hi]) best_hi = i;
                        best_us = (hsum[best_hi] * 1000.0) / total_bits_t;
                    } else {
                        half_pool[half_cands[0].first].tile_occ3 = half_cands[0].second;
                        best_us = (time_cand(full_pool[full_cands[best_fi].first], half_pool[half_cands[0].first], best_cb) * 2000.0) / total_bits_t;
                    }

                    chosen = fast_detail::GfppsLayoutChoice{full_cands[best_fi].first, full_cands[best_fi].second, half_cands[best_hi].first, half_cands[best_hi].second, best_cb, best_us};
                    if (fully_auto) fast_detail::save_gfpps_layout_cache_atomic(cache_key, chosen);
                    const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tune_t0).count();
                    cache_tag = "autotuned(" + std::to_string(tune_streams) + "st," + std::to_string(static_cast<int>(tune_ms)) + "ms)";
                    ck(cudaMemcpyAsync(d_state_, d_one_m_, static_cast<size_t>(m_) * 4, cudaMemcpyDeviceToDevice, stream_), "restore state");
                    cleanup_tune();
                } catch (...) { cleanup_tune(); throw; }
            }

            carry_blk_ = chosen.carry_blk;
            nb_m_ = (m_ + carry_blk_ - 1) / carry_blk_;
            nb_2m_ = (2 * m_ + carry_blk_ - 1) / carry_blk_;
            if (ntt_full_.tile_log != chosen.tl_full || ntt_full_.tile_occ3 != chosen.occ3_full)
                ntt_full_.init(om_, s_ + 1, chosen.tl_full, is_mps, chosen.occ3_full ? 1 : 0, stream_);
            if (ntt_half_.tile_log != chosen.tl_half || ntt_half_.tile_occ3 != chosen.occ3_half)
                ntt_half_.init(om_, s_, chosen.tl_half, is_mps, chosen.occ3_half ? 1 : 0, stream_);

            if (use_signed_) { ntt_full_.cache<3>(d_b_, fi0_, fi1_, m_, stream_); ntt_half_.cache<4>(d_tmp_, hn0_, hn1_, m_, stream_); }
            else             { ntt_full_.cache<1>(d_b_, fi0_, fi1_, m_, stream_); ntt_half_.cache<2>(d_tmp_, hn0_, hn1_, m_, stream_); }

            if (chosen.us_per_bit > 0.5) {
                uint32_t pb = static_cast<uint32_t>(30000.0 / chosen.us_per_bit);
                pace_bits_ = std::max<uint32_t>(64u, std::min<uint32_t>(2048u, (pb + 3u) & ~3u));
            } else {
                pace_bits_ = (m_ <= 32768) ? 1024u : ((m_ <= 163840) ? 512u : 256u);
            }

            if (use_graphs_) {
                for (int i = 0; i < 2; ++i) {
                    ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cap step");
                    mont(d_state_, d_state_, d_state_, true, i ? witness_ : 1u);
                    ck(cudaStreamEndCapture(stream_, &graphs_[i]), "end step");
                    ck(cudaGraphInstantiate(&exec_[i], graphs_[i], nullptr, nullptr, 0), "inst step");
                }
                if (nbits >= 1024) {
                    for (int p = 0; p < 16; ++p) {
                        ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cap step4");
                        for (int bit = 3; bit >= 0; --bit) mont(d_state_, d_state_, d_state_, true, ((p >> bit) & 1) ? witness_ : 1u);
                        ck(cudaStreamEndCapture(stream_, &graphs4_[p]), "end step4");
                        ck(cudaGraphInstantiate(&exec4_[p], graphs4_[p], nullptr, nullptr, 0), "inst step4");
                    }
                    have_graphs4_ = true;
                }
                if (nbits >= 8192) {
                    ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cap step64_0");
                    for (int k = 0; k < 64; ++k) mont(d_state_, d_state_, d_state_, true, 1u);
                    ck(cudaStreamEndCapture(stream_, &graph64_0_), "end step64_0");
                    ck(cudaGraphInstantiate(&exec64_0_, graph64_0_, nullptr, nullptr, 0), "inst step64_0");
                    ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cap step64_1");
                    for (int k = 0; k < 64; ++k) mont(d_state_, d_state_, d_state_, true, witness_);
                    ck(cudaStreamEndCapture(stream_, &graph64_1_), "end step64_1");
                    ck(cudaGraphInstantiate(&exec64_1_, graph64_1_, nullptr, nullptr, 0), "inst step64_1");
                    have_graphs64_ = true;
                }
            }
            ck(cudaStreamSynchronize(stream_), "init sync");
            std::cout << "montgomery: ext_radix_bits=" << ext_bits_ << ", ext_limbs=" << m_ext_
                      << ", int_limbs=" << m_ << ", g=" << g_ << ", ntt_length=" << len_
                      << ", engine=2.5conv-" << (use_signed_ ? "signed" : "unsigned") << "-redc"
                      << ", layout=tf" << ntt_full_.tile_log << "/o" << (ntt_full_.tile_occ3 ? 3 : 2)
                      << "+th" << ntt_half_.tile_log << "/o" << (ntt_half_.tile_occ3 ? 3 : 2)
                      << "/cb" << carry_blk_ << ", mode=" << layout_mode << ", cache=" << cache_tag
                      << ", graphs=" << (use_graphs_ ? "yes" : "no") << "\n";
        } catch (...) { release(); throw; }
    }

    ~FastMontgomeryEngine() { release(); }
    int size() const { return m_ext_; }
    const cpp_int& r() const { return radix_power_; }
    uint32_t pace_bits() const { return pace_bits_; }

    void set_canonical(const cpp_int& val_in) {
        flush_pending(); ensure_ext_converters();
        cpp_int val = val_in;
        if (val >= n_) val %= n_;
        put_raw(d_tmp_, val);
        mont(d_tmp_, d_ext2int_, d_state_, false, 1u);
        ck(cudaStreamSynchronize(stream_), "set sync");
    }

    void step(bool multiply) {
        if (have_graphs4_) {
            pending_pat_ = (pending_pat_ << 1) | (multiply ? 1u : 0u);
            if (++pending_bits_ == 4) {
                ck(cudaGraphLaunch(exec4_[pending_pat_], stream_), "launch step4");
                pending_pat_ = 0u; pending_bits_ = 0;
            }
            return;
        }
        if (exec_[multiply ? 1 : 0]) ck(cudaGraphLaunch(exec_[multiply ? 1 : 0], stream_), "launch step");
        else mont(d_state_, d_state_, d_state_, true, multiply ? witness_ : 1u);
    }

    bool step64(bool multiply) {
        if (!have_graphs64_ || pending_bits_ != 0) return false;
        ck(cudaGraphLaunch(multiply ? exec64_1_ : exec64_0_, stream_), "launch step64");
        return true;
    }

    // Upload MSB-first exponent bitset (bit_idx = 0..total_bits-1) and capture 1 static 64-bit CUDA Graph!
    bool prepare_win64(const std::vector<uint64_t>& exp_msb_words, uint32_t start_bit) {
#if CSPS_OPT_WIN64_GRAPH
        if (!use_graphs_ || exp_msb_words.empty()) return false;
        flush_pending();
        if (exp_msb_words.size() > d_exp_words_cap_) {
            if (exec_win64_) { cudaGraphExecDestroy(exec_win64_); exec_win64_ = nullptr; }
            if (graph_win64_) { cudaGraphDestroy(graph_win64_); graph_win64_ = nullptr; }
            have_win64_ = false;
            if (d_exp_msb_) { cudaFree(d_exp_msb_); d_exp_msb_ = nullptr; }
            d_exp_words_cap_ = exp_msb_words.size();
            ck(cudaMalloc(&d_exp_msb_, d_exp_words_cap_ * sizeof(uint64_t)), "d_exp_msb");
        }
        if (!d_bit_cursor_) ck(cudaMalloc(&d_bit_cursor_, sizeof(uint32_t)), "d_bit_cursor");
        ck(cudaMemcpyAsync(d_exp_msb_, exp_msb_words.data(), exp_msb_words.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "up exp_msb");
        ck(cudaMemcpyAsync(d_bit_cursor_, &start_bit, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "up cursor");
        if (!have_win64_) {
            ck(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cap win64");
            for (uint32_t k = 0; k < 64u; ++k) {
                mont_on(ntt_full_, ntt_half_, use_signed_, carry_blk_, m_, g_,
                        d_state_, d_state_, d_state_, r0_, r1_, t_u32_, q_u32_,
                        fi0_, fi1_, hn0_, hn1_, cmul0_, cmul1_, maps_buf_, cin_buf_, dlb_ctrl_, dlb_slots_,
                        true, 1u, nullptr, nullptr, stream_, d_exp_msb_, d_bit_cursor_, k, witness_);
            }
            fast_detail::advance_bit_cursor_kernel<<<1, 1, 0, stream_>>>(d_bit_cursor_, 64u);
            ck(cudaStreamEndCapture(stream_, &graph_win64_), "end win64");
            ck(cudaGraphInstantiate(&exec_win64_, graph_win64_, nullptr, nullptr, 0), "inst win64");
            have_win64_ = true;
        }
        return true;
#else
        (void)exp_msb_words; (void)start_bit; return false;
#endif
    }

    void set_win64_cursor(uint32_t bit_pos) {
        if (d_bit_cursor_) ck(cudaMemcpyAsync(d_bit_cursor_, &bit_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "set cursor");
    }

    bool step_win64() {
        if (!have_win64_ || pending_bits_ != 0) return false;
        ck(cudaGraphLaunch(exec_win64_, stream_), "launch win64");
        return true;
    }

    void pace() {
        ck(cudaEventRecord(pace_ev_[pace_slot_], stream_), "pace rec");
        pace_armed_[pace_slot_] = true;
        const int prev = pace_slot_ ^ 1;
        if (pace_armed_[prev]) { ck(cudaEventSynchronize(pace_ev_[prev]), "pace sync"); pace_armed_[prev] = false; }
        pace_slot_ = prev;
    }

    void check() {
        flush_pending();
        pace_armed_[0] = pace_armed_[1] = false;
        ck(cudaGetLastError(), "last launch");
        ck(cudaStreamSynchronize(stream_), "synchronize");
    }

    cpp_int get_ext_mont() {
        check(); ensure_ext_converters();
        mont(d_state_, d_rext_m_, d_tmp_, false, 1u);
        cpp_int v = get_raw(d_tmp_);
        for (int it = 0; it < 4 && v < 0; ++it) v += n_;
        for (int it = 0; it < 4 && v >= n_; ++it) v -= n_;
        if (v < 0 || v >= n_) throw std::runtime_error("Montgomery ext residue out of bounds");
        return v;
    }

    cpp_int decode() {
        check();
        mont(d_state_, d_ord1_, d_tmp_, false, 1u);
        cpp_int v = get_raw(d_tmp_);
        for (int it = 0; it < 4 && v < 0; ++it) v += n_;
        for (int it = 0; it < 4 && v >= n_; ++it) v -= n_;
        if (v < 0 || v >= n_) throw std::runtime_error("Montgomery decoded residue out of bounds");
        return v;
    }
};
#endif // !FAST_REDC_NTT_PLANES_ONLY

} // namespace fast_redc
