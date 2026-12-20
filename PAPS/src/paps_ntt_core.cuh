// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS — Extracted Zero-Spill 3-Pass Mixed-Radix NTT Core & Carry-Map Helpers (from GPRPS v2.10)
// Excludes all unused gprps_fast::FastGeneralEngine / general-radix fold kernels (0 dead kernels!)
#pragma once
#include "paps_cpu_ntt.hpp"
// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed Balanced-Signed 1.0-Conv Montgomery-Fold + Hybrid Mixed-Radix 3-Pass NTT Engine (GPRPS v2.10)
// Primes: P0=943718401 (225*2^22+1, g=7), P1=975175681 (465*2^21+1, g=17), inv(P0) mod P1 = 31
// P0*P1 = 920,291,234,367,406,081, Half = 460,145,617,183,703,040 (< 2^59)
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
    if (((1 << tile_log) >> 5) * 2 < sm_count * 2 && Gu >= 5) return 16;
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
        if constexpr (Square) {
            if (absorb_scale) {
                if (consumed) launch_tile_mode<true, false, 0, true>(nullptr, r0, r1, mul0, mul1, active, stream);
                else          launch_tile_mode<true, false, FirstMode, true>(u32_src, r0, r1, mul0, mul1, active, stream);
                launch_outer_dit_impl<true>(r0, r1, out_limit, stream);
                return;
            }
        }
        {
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


namespace gprps_fast {
using namespace fast_redc::fast_detail;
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


} // namespace gprps_fast
