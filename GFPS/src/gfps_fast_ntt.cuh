// SPDX-License-Identifier: GPL-2.0-or-later
// High-speed 3-Pass Fused Split-Prime Negacyclic NTT for GFPS v4.8 (3-prime and 4-prime RNS):
//   - All 4 primes strictly < 2^30: 100% branchless lazy [0, 2P) Harvey-Shoup & Montgomery!
//   - 3-Pass Fused Top-Group NTT (G = log_m - tile_log in {5, 6, 7, 8}):
//       * Fuses ALL outer stages + negacyclic twist/untwist into ONE column-tiled top pass each way!
//       * Cuts GFPS-17/18/19/20 from 5 global passes -> 3 global passes (-40% NTT memory traffic)!
//       * Zero-padding C=32 shared memory (0 bank conflicts) + 1-load-per-16-elem col_psi[col] (<=16 KB L1)!
//   - Zero-bank-conflict XOR-swizzled tile2048/tile4096 (1-way conflict-free across all 3 stages, 0 pad!)
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gfps_fast {

// Round 2 orthogonal micro-optimization toggles (for bundling + Leave-One-Out ablation)
#ifndef GFPS_OPT_MONT3
#define GFPS_OPT_MONT3 1
#endif
#ifndef GFPS_OPT_SCALE_ABSORB
#define GFPS_OPT_SCALE_ABSORB 1
#endif
#ifndef GFPS_OPT_LAZY4P
#define GFPS_OPT_LAZY4P 1
#endif
#ifndef GFPS_OPT_STAGE2_BANK
#define GFPS_OPT_STAGE2_BANK 1
#endif
#ifndef GFPS_OPT_COL_TW
#define GFPS_OPT_COL_TW 1
#endif
#ifndef GFPS_OPT_IMNMX
#define GFPS_OPT_IMNMX 1
#endif
#ifndef GFPS_OPT_TILE_LB
#define GFPS_OPT_TILE_LB 1
#endif

inline void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
}

inline uint32_t pow_mod_h(uint32_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1, x = a % p;
    while (e) { if (e & 1) r = (r * x) % p; x = (x * x) % p; e >>= 1; }
    return static_cast<uint32_t>(r);
}
inline uint32_t shoup_h(uint32_t w, uint32_t p) { return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p); }
inline uint32_t to_mont_h(uint32_t w, uint32_t p) { return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) % p); }

template<int Plane> struct GfpsPrime;

template<> struct GfpsPrime<0> {
    static constexpr uint32_t P = 998244353u, G = 3u, NPRIME = 998244351u;
    static constexpr uint32_t W4 = 911660635u, W4_S = 3922439030u;
    static constexpr uint32_t W4I = 86583718u, W4I_S = 372528265u;
    static constexpr uint32_t W8_1 = 372528824u, W8_1_S = 1602813089u;
    static constexpr uint32_t W8_3 = 488723995u, W8_3_S = 2102745253u;
    static constexpr uint32_t W8I_1 = 509520358u, W8I_1_S = 2192222042u;
    static constexpr uint32_t W8I_3 = 625715529u, W8I_3_S = 2692154206u;
    static constexpr uint32_t W16_1 = 929031873u, W16_1_S = 3997179147u;
    static constexpr uint32_t W16_3 = 628914303u, W16_3_S = 2705916998u;
    static constexpr uint32_t W16_5 = 373294451u, W16_5_S = 1606107216u;
    static constexpr uint32_t W16_7 = 661054123u, W16_7_S = 2844199249u;
    static constexpr uint32_t W16I_1 = 337190230u, W16I_1_S = 1450768046u;
    static constexpr uint32_t W16I_3 = 624949902u, W16I_3_S = 2688860079u;
    static constexpr uint32_t W16I_5 = 369330050u, W16I_5_S = 1589050297u;
    static constexpr uint32_t W16I_7 = 69212480u, W16I_7_S = 297788148u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) { switch (k) { case 0: return 1u; case 1: return 452798380u; case 2: return 929031873u; case 3: return 666194801u; case 4: return 372528824u; case 5: return 170256584u; case 6: return 628914303u; case 7: return 863921598u; case 8: return 911660635u; case 9: return 617152567u; case 10: return 373294451u; case 11: return 543653592u; case 12: return 488723995u; case 13: return 645684063u; case 14: return 661054123u; case 15: return 910687289u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) { switch (k) { case 0: return 4u; case 1: return 1948174540u; case 2: return 3997179147u; case 3: return 2866317124u; case 4: return 1602813089u; case 5: return 732532528u; case 6: return 2705916998u; case 7: return 3717040821u; case 8: return 3922439030u; case 9: return 2655311882u; case 10: return 1606107216u; case 11: return 2339080998u; case 12: return 2102745253u; case 13: return 2778069243u; case 14: return 2844199249u; case 15: return 3918251189u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) { switch (k) { case 0: return 1u; case 1: return 87557064u; case 2: return 337190230u; case 3: return 352560290u; case 4: return 509520358u; case 5: return 454590761u; case 6: return 624949902u; case 7: return 381091786u; case 8: return 86583718u; case 9: return 134322755u; case 10: return 369330050u; case 11: return 827987769u; case 12: return 625715529u; case 13: return 332049552u; case 14: return 69212480u; case 15: return 545445973u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) { switch (k) { case 0: return 4u; case 1: return 376716106u; case 2: return 1450768046u; case 3: return 1516898052u; case 4: return 2192222042u; case 5: return 1955886297u; case 6: return 2688860079u; case 7: return 1639655413u; case 8: return 372528265u; case 9: return 577926474u; case 10: return 1589050297u; case 11: return 3562434767u; case 12: return 2692154206u; case 13: return 1428650171u; case 14: return 297788148u; case 15: return 2346792755u; default: return 1u; } }
};
template<> struct GfpsPrime<1> {
    static constexpr uint32_t P = 1004535809u, G = 3u, NPRIME = 1004535807u;
    static constexpr uint32_t W4 = 483363861u, W4_S = 2066658009u;
    static constexpr uint32_t W4I = 521171948u, W4I_S = 2228309286u;
    static constexpr uint32_t W8_1 = 395918948u, W8_1_S = 1692780803u;
    static constexpr uint32_t W8_3 = 823254837u, W8_3_S = 3519887065u;
    static constexpr uint32_t W8I_1 = 181280972u, W8I_1_S = 775080230u;
    static constexpr uint32_t W8I_3 = 608616861u, W8I_3_S = 2602186492u;
    static constexpr uint32_t W16_1 = 691095095u, W16_1_S = 2954828294u;
    static constexpr uint32_t W16_3 = 486770339u, W16_3_S = 2081222658u;
    static constexpr uint32_t W16_5 = 232236581u, W16_5_S = 992944712u;
    static constexpr uint32_t W16_7 = 564277960u, W16_7_S = 2412612235u;
    static constexpr uint32_t W16I_1 = 440257849u, W16I_1_S = 1882355060u;
    static constexpr uint32_t W16I_3 = 772299228u, W16I_3_S = 3302022583u;
    static constexpr uint32_t W16I_5 = 517765470u, W16I_5_S = 2213744637u;
    static constexpr uint32_t W16I_7 = 313440714u, W16I_7_S = 1340139001u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) { switch (k) { case 0: return 1u; case 1: return 67253981u; case 2: return 691095095u; case 3: return 914699543u; case 4: return 395918948u; case 5: return 193428933u; case 6: return 486770339u; case 7: return 732321352u; case 8: return 483363861u; case 9: return 984912019u; case 10: return 232236581u; case 11: return 441646171u; case 12: return 823254837u; case 13: return 237230421u; case 14: return 564277960u; case 15: return 768315922u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) { switch (k) { case 0: return 4u; case 1: return 287549379u; case 2: return 2954828294u; case 3: return 3910865683u; case 4: return 1692780803u; case 5: return 827019737u; case 6: return 2081222658u; case 7: return 3131094211u; case 8: return 2066658009u; case 9: return 4211064327u; case 10: return 992944712u; case 11: return 1888290933u; case 12: return 3519887065u; case 13: return 1014296245u; case 14: return 2412612235u; case 15: return 3284991663u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) { switch (k) { case 0: return 1u; case 1: return 236219887u; case 2: return 440257849u; case 3: return 767305388u; case 4: return 181280972u; case 5: return 562889638u; case 6: return 772299228u; case 7: return 19623790u; case 8: return 521171948u; case 9: return 272214457u; case 10: return 517765470u; case 11: return 811106876u; case 12: return 608616861u; case 13: return 89836266u; case 14: return 313440714u; case 15: return 937281828u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) { switch (k) { case 0: return 4u; case 1: return 1009975632u; case 2: return 1882355060u; case 3: return 3280671050u; case 4: return 775080230u; case 5: return 2406676362u; case 6: return 3302022583u; case 7: return 83902968u; case 8: return 2228309286u; case 9: return 1163873084u; case 10: return 2213744637u; case 11: return 3467947558u; case 12: return 2602186492u; case 13: return 384101612u; case 14: return 1340139001u; case 15: return 4007417916u; default: return 1u; } }
};
template<> struct GfpsPrime<2> {
    static constexpr uint32_t P = 975175681u, G = 17u, NPRIME = 975175679u;
    static constexpr uint32_t W4 = 258702672u, W4_S = 1139404455u;
    static constexpr uint32_t W4I = 716473009u, W4I_S = 3155562840u;
    static constexpr uint32_t W8_1 = 403462385u, W8_1_S = 1776969814u;
    static constexpr uint32_t W8_3 = 214123361u, W8_3_S = 943063748u;
    static constexpr uint32_t W8I_1 = 761052320u, W8I_1_S = 3351903547u;
    static constexpr uint32_t W8I_3 = 571713296u, W8I_3_S = 2517997481u;
    static constexpr uint32_t W16_1 = 245439088u, W16_1_S = 1080987638u;
    static constexpr uint32_t W16_3 = 468904544u, W16_3_S = 2065196785u;
    static constexpr uint32_t W16_5 = 693070545u, W16_5_S = 3052491343u;
    static constexpr uint32_t W16_7 = 529531012u, W16_7_S = 2332214003u;
    static constexpr uint32_t W16I_1 = 445644669u, W16I_1_S = 1962753292u;
    static constexpr uint32_t W16I_3 = 282105136u, W16I_3_S = 1242475952u;
    static constexpr uint32_t W16I_5 = 506271137u, W16I_5_S = 2229770510u;
    static constexpr uint32_t W16I_7 = 729736593u, W16I_7_S = 3213979657u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) { switch (k) { case 0: return 1u; case 1: return 551465489u; case 2: return 245439088u; case 3: return 737067712u; case 4: return 403462385u; case 5: return 275646980u; case 6: return 468904544u; case 7: return 550121146u; case 8: return 258702672u; case 9: return 34381921u; case 10: return 693070545u; case 11: return 181205444u; case 12: return 214123361u; case 13: return 196560169u; case 14: return 529531012u; case 15: return 587893584u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) { switch (k) { case 0: return 4u; case 1: return 2428820043u; case 2: return 1080987638u; case 3: return 3246268113u; case 4: return 1776969814u; case 5: return 1214032289u; case 6: return 2065196785u; case 7: return 2422899152u; case 8: return 1139404455u; case 9: return 151428331u; case 10: return 3052491343u; case 11: return 798083331u; case 12: return 943063748u; case 13: return 865710162u; case 14: return 2332214003u; case 15: return 2589260341u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) { switch (k) { case 0: return 1u; case 1: return 387282097u; case 2: return 445644669u; case 3: return 778615512u; case 4: return 761052320u; case 5: return 793970237u; case 6: return 282105136u; case 7: return 940793760u; case 8: return 716473009u; case 9: return 425054535u; case 10: return 506271137u; case 11: return 699528701u; case 12: return 571713296u; case 13: return 238107969u; case 14: return 729736593u; case 15: return 423710192u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) { switch (k) { case 0: return 4u; case 1: return 1705706954u; case 2: return 1962753292u; case 3: return 3429257133u; case 4: return 3351903547u; case 5: return 3496883964u; case 6: return 1242475952u; case 7: return 4143538964u; case 8: return 3155562840u; case 9: return 1872068143u; case 10: return 2229770510u; case 11: return 3080935006u; case 12: return 2517997481u; case 13: return 1048699182u; case 14: return 3213979657u; case 15: return 1866147252u; default: return 1u; } }
};
template<> struct GfpsPrime<3> {
    static constexpr uint32_t P = 943718401u, G = 7u, NPRIME = 943718399u;
    static constexpr uint32_t W4 = 30720u, W4_S = 139810u;
    static constexpr uint32_t W4I = 943687681u, W4I_S = 4294827485u;
    static constexpr uint32_t W8_1 = 840113271u, W8_1_S = 3823448838u;
    static constexpr uint32_t W8_3 = 412572973u, W8_3_S = 1877665439u;
    static constexpr uint32_t W8I_1 = 531145428u, W8I_1_S = 2417301856u;
    static constexpr uint32_t W8I_3 = 103605130u, W8I_3_S = 471518457u;
    static constexpr uint32_t W16_1 = 732605208u, W16_1_S = 3334167698u;
    static constexpr uint32_t W16_3 = 364165651u, W16_3_S = 1657358338u;
    static constexpr uint32_t W16_5 = 779281113u, W16_5_S = 3546594928u;
    static constexpr uint32_t W16_7 = 330873266u, W16_7_S = 1505840995u;
    static constexpr uint32_t W16I_1 = 612845135u, W16I_1_S = 2789126300u;
    static constexpr uint32_t W16I_3 = 164437288u, W16I_3_S = 748372367u;
    static constexpr uint32_t W16I_5 = 579552750u, W16I_5_S = 2637608957u;
    static constexpr uint32_t W16I_7 = 211113193u, W16I_7_S = 960799597u;
    __device__ __forceinline__ static constexpr uint32_t w32(int k) { switch (k) { case 0: return 1u; case 1: return 420251950u; case 2: return 732605208u; case 3: return 602443520u; case 4: return 840113271u; case 5: return 569524618u; case 6: return 364165651u; case 7: return 109517827u; case 8: return 30720u; case 9: return 72178320u; case 10: return 779281113u; case 11: return 747090790u; case 12: return 412572973u; case 13: return 200828821u; case 14: return 330873266u; case 15: return 31545875u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32_s(int k) { switch (k) { case 0: return 4u; case 1: return 1912613317u; case 2: return 3334167698u; case 3: return 2741787394u; case 4: return 3823448838u; case 5: return 2591969814u; case 6: return 1657358338u; case 7: return 498427798u; case 8: return 139810u; case 9: return 328491553u; case 10: return 3546594928u; case 11: return 3400093191u; case 12: return 1877665439u; case 13: return 913994277u; case 14: return 1505840995u; case 15: return 143568782u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i(int k) { switch (k) { case 0: return 1u; case 1: return 912172526u; case 2: return 612845135u; case 3: return 742889580u; case 4: return 531145428u; case 5: return 196627611u; case 6: return 164437288u; case 7: return 871540081u; case 8: return 943687681u; case 9: return 834200574u; case 10: return 579552750u; case 11: return 374193783u; case 12: return 103605130u; case 13: return 341274881u; case 14: return 211113193u; case 15: return 523466451u; default: return 1u; } }
    __device__ __forceinline__ static constexpr uint32_t w32i_s(int k) { switch (k) { case 0: return 4u; case 1: return 4151398513u; case 2: return 2789126300u; case 3: return 3380973018u; case 4: return 2417301856u; case 5: return 894874104u; case 6: return 748372367u; case 7: return 3966475742u; case 8: return 4294827485u; case 9: return 3796539497u; case 10: return 2637608957u; case 11: return 1702997481u; case 12: return 471518457u; case 13: return 1553179901u; case 14: return 960799597u; case 15: return 2382353978u; default: return 1u; } }
};

template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
#if GFPS_OPT_IMNMX
    const uint32_t s = a + b;
    return min(s, s - 2u * P);
#else
    uint32_t s = a + b; if (s >= 2u * P) s -= 2u * P; return s;
#endif
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
#if GFPS_OPT_IMNMX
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
__device__ __forceinline__ uint32_t shoup_lazy(uint32_t a, uint32_t w, uint32_t ws) {
    return a * w - __umulhi(a, ws) * P;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup2_lazy(uint32_t a, uint2 tw) {
    return shoup_lazy<P>(a, tw.x, tw.y);
}
template<uint32_t P>
__device__ __forceinline__ uint32_t red_p(uint32_t a) {
#if GFPS_OPT_IMNMX
    const uint32_t t = min(a, a - 2u * P);
    return min(t, t - P);
#else
    if (a >= 2u * P) a -= 2u * P;
    if (a >= P) a -= P;
    return a;
#endif
}
template<uint32_t P, uint32_t NP>
__device__ __forceinline__ uint32_t mont_lazy(uint32_t a, uint32_t b) {
#if GFPS_OPT_MONT3
    // 3-insn IMAD.WIDE hardware carry chain: (a*b + ((a*b)_lo * NP) * P) >> 32
    // Exact for all a,b < 2*P (< 2^31) since 4*P^2 + 2^32*P < 8.4e18 < 2^64, output < 1.94*P < 2*P!
    uint64_t t;
    uint32_t m;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(t) : "r"(a), "r"(b));
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(m) : "r"(static_cast<uint32_t>(t)), "r"(NP));
    asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(t) : "r"(m), "r"(P));
    return static_cast<uint32_t>(t >> 32);
#else
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NP, mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
#endif
}
template<uint32_t P, uint32_t NP>
__device__ __forceinline__ uint32_t mont_p(uint32_t a, uint32_t b) {
    uint32_t u = mont_lazy<P, NP>(a, b);
#if GFPS_OPT_IMNMX
    return min(u, u - P);
#else
    if (u >= P) u -= P;
    return u;
#endif
}

template<typename Tr>
__device__ __forceinline__ void dft2_s(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dif_s(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_lazy<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dit_s(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_lazy<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}
// LazyMode: 0 = all < 2P; 1 = x[0] < 2P, x[1..7] < 4P; 2 = all < 4P
template<typename Tr, int LazyMode = 0>
__device__ __forceinline__ void dft8_dif_s(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_lazy<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_lazy<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_lazy<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_lazy<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_lazy<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);
    if constexpr (GFPS_OPT_LAZY4P && LazyMode > 0) {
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
// LazyUpper: false = all < 2P; true = x[0] < 2P, x[1..7] < 4P (feeds shoup_lazy in dft16_dit_s!)
template<typename Tr, bool LazyUpper = false>
__device__ __forceinline__ void dft8_dit_s(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_lazy<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_lazy<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_lazy<P>(sub4p<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    uint32_t t5 = shoup_lazy<P>(GFPS_OPT_LAZY4P ? (u5 + u7) : add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    uint32_t t7 = shoup_lazy<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = add2p<P>(t0, t4);
    if constexpr (GFPS_OPT_LAZY4P && LazyUpper) {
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
// LazyTail: false = all < 2P; true = x[0] < 2P, x[1..15] < 4P (feeds shoup2_lazy twiddles!)
template<typename Tr, bool LazyTail = false>
__device__ __forceinline__ void dft16_dif_s(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_lazy<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_lazy<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_lazy<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_lazy<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_lazy<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_lazy<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_lazy<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_s<Tr, LazyTail ? 1 : 0>(x);
    dft8_dif_s<Tr, LazyTail ? 2 : 0>(x + 8);
}
// LazyAllOut: false = all < 2P; true = all < 4P (feeds shoup2_lazy untwist/scale!)
template<typename Tr, bool LazyAllOut = false>
__device__ __forceinline__ void dft16_dit_s(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_s<Tr, false>(x);
    dft8_dit_s<Tr, true>(x + 8);
    uint32_t b8 = x[8];
    uint32_t b9  = shoup_lazy<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    uint32_t b10 = shoup_lazy<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    uint32_t b11 = shoup_lazy<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    uint32_t b12 = shoup_lazy<P>(x[12], Tr::W4I,    Tr::W4I_S);
    uint32_t b13 = shoup_lazy<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    uint32_t b14 = shoup_lazy<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    uint32_t b15 = shoup_lazy<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    uint32_t a0=x[0],a1=x[1],a2=x[2],a3=x[3],a4=x[4],a5=x[5],a6=x[6],a7=x[7];
    if constexpr (GFPS_OPT_LAZY4P && LazyAllOut) {
        x[0]=a0+b8;  x[8]=sub4p<P>(a0,b8);
        x[1]=a1+b9;  x[9]=sub4p<P>(a1,b9);
        x[2]=a2+b10; x[10]=sub4p<P>(a2,b10);
        x[3]=a3+b11; x[11]=sub4p<P>(a3,b11);
        x[4]=a4+b12; x[12]=sub4p<P>(a4,b12);
        x[5]=a5+b13; x[13]=sub4p<P>(a5,b13);
        x[6]=a6+b14; x[14]=sub4p<P>(a6,b14);
        x[7]=a7+b15; x[15]=sub4p<P>(a7,b15);
    } else {
        x[0]=add2p<P>(a0,b8);  x[8]=sub2p<P>(a0,b8);
        x[1]=add2p<P>(a1,b9);  x[9]=sub2p<P>(a1,b9);
        x[2]=add2p<P>(a2,b10); x[10]=sub2p<P>(a2,b10);
        x[3]=add2p<P>(a3,b11); x[11]=sub2p<P>(a3,b11);
        x[4]=add2p<P>(a4,b12); x[12]=sub2p<P>(a4,b12);
        x[5]=add2p<P>(a5,b13); x[13]=sub2p<P>(a5,b13);
        x[6]=add2p<P>(a6,b14); x[14]=sub2p<P>(a6,b14);
        x[7]=add2p<P>(a7,b15); x[15]=sub2p<P>(a7,b15);
    }
}

template<uint32_t P, uint32_t NP>
__device__ __forceinline__ uint32_t mont_tw(uint32_t a, uint32_t b) {
#if GFPS_OPT_COL_TW
    return mont_lazy<P, NP>(a, b);
#else
    return mont_p<P, NP>(a, b);
#endif
}

// Multiply x[0..R-1] by s * u^bitrev(i) in Montgomery domain (s and u in Mont domain)
template<typename Tr>
__device__ __forceinline__ void apply_r16_scaled_mont(uint32_t x[16], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0]  = mont_lazy<P, NP>(x[0],  s);  x[8]  = mont_lazy<P, NP>(x[8],  s1);
    x[4]  = mont_lazy<P, NP>(x[4],  s2); x[12] = mont_lazy<P, NP>(x[12], s3);
    x[2]  = mont_lazy<P, NP>(x[2],  mont_tw<P, NP>(s,  u4));
    x[10] = mont_lazy<P, NP>(x[10], mont_tw<P, NP>(s1, u4));
    x[6]  = mont_lazy<P, NP>(x[6],  mont_tw<P, NP>(s2, u4));
    x[14] = mont_lazy<P, NP>(x[14], mont_tw<P, NP>(s3, u4));
    const uint32_t u8 = mont_tw<P, NP>(u4, u4);
    x[1]  = mont_lazy<P, NP>(x[1],  mont_tw<P, NP>(s,  u8));
    x[9]  = mont_lazy<P, NP>(x[9],  mont_tw<P, NP>(s1, u8));
    x[5]  = mont_lazy<P, NP>(x[5],  mont_tw<P, NP>(s2, u8));
    x[13] = mont_lazy<P, NP>(x[13], mont_tw<P, NP>(s3, u8));
    const uint32_t u12 = mont_tw<P, NP>(u8, u4);
    x[3]  = mont_lazy<P, NP>(x[3],  mont_tw<P, NP>(s,  u12));
    x[11] = mont_lazy<P, NP>(x[11], mont_tw<P, NP>(s1, u12));
    x[7]  = mont_lazy<P, NP>(x[7],  mont_tw<P, NP>(s2, u12));
    x[15] = mont_lazy<P, NP>(x[15], mont_tw<P, NP>(s3, u12));
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_scaled_mont(uint32_t x[8], uint32_t s, uint32_t u1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t u2 = mont_tw<P, NP>(u1, u1), u3 = mont_tw<P, NP>(u2, u1), u4 = mont_tw<P, NP>(u2, u2);
    const uint32_t s1 = mont_tw<P, NP>(s, u1), s2 = mont_tw<P, NP>(s, u2), s3 = mont_tw<P, NP>(s, u3);
    x[0] = mont_lazy<P, NP>(x[0], s);  x[4] = mont_lazy<P, NP>(x[4], s1);
    x[2] = mont_lazy<P, NP>(x[2], s2); x[6] = mont_lazy<P, NP>(x[6], s3);
    x[1] = mont_lazy<P, NP>(x[1], mont_tw<P, NP>(s,  u4));
    x[5] = mont_lazy<P, NP>(x[5], mont_tw<P, NP>(s1, u4));
    x[3] = mont_lazy<P, NP>(x[3], mont_tw<P, NP>(s2, u4));
    x[7] = mont_lazy<P, NP>(x[7], mont_tw<P, NP>(s3, u4));
}

template<typename Tr, bool MergedScale>
__device__ __forceinline__ void apply_r16_tw_mont(uint32_t x[16], uint32_t root_in) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    if constexpr (MergedScale) {
        apply_r16_scaled_mont<Tr>(x, root_in, mont_tw<P, NP>(root_in, root_in));
    } else {
        const uint32_t w1 = root_in, w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
        x[8] = mont_lazy<P, NP>(x[8], w1); x[4] = mont_lazy<P, NP>(x[4], w2);
        x[12] = mont_lazy<P, NP>(x[12], w3); x[2] = mont_lazy<P, NP>(x[2], w4);
        uint32_t a = mont_tw<P, NP>(w4, w1), b = mont_tw<P, NP>(w4, w2), c = mont_tw<P, NP>(w4, w3);
        const uint32_t w8 = mont_tw<P, NP>(w4, w4);
        x[10] = mont_lazy<P, NP>(x[10], a); x[6] = mont_lazy<P, NP>(x[6], b);
        x[14] = mont_lazy<P, NP>(x[14], c); x[1] = mont_lazy<P, NP>(x[1], w8);
        a = mont_tw<P, NP>(w8, w1); b = mont_tw<P, NP>(w8, w2); c = mont_tw<P, NP>(w8, w3);
        const uint32_t w12 = mont_tw<P, NP>(w8, w4);
        x[9] = mont_lazy<P, NP>(x[9], a); x[5] = mont_lazy<P, NP>(x[5], b);
        x[13] = mont_lazy<P, NP>(x[13], c); x[3] = mont_lazy<P, NP>(x[3], w12);
        a = mont_tw<P, NP>(w12, w1); b = mont_tw<P, NP>(w12, w2); c = mont_tw<P, NP>(w12, w3);
        x[11] = mont_lazy<P, NP>(x[11], a); x[7] = mont_lazy<P, NP>(x[7], b); x[15] = mont_lazy<P, NP>(x[15], c);
    }
}
template<typename Tr, bool MergedScale>
__device__ __forceinline__ void apply_r8_tw_mont(uint32_t x[8], uint32_t root_in) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    if constexpr (MergedScale) {
        apply_r8_scaled_mont<Tr>(x, root_in, mont_tw<P, NP>(root_in, root_in));
    } else {
        const uint32_t w1 = root_in, w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1), w4 = mont_tw<P, NP>(w2, w2);
        x[4] = mont_lazy<P, NP>(x[4], w1); x[2] = mont_lazy<P, NP>(x[2], w2);
        x[6] = mont_lazy<P, NP>(x[6], w3); x[1] = mont_lazy<P, NP>(x[1], w4);
        x[5] = mont_lazy<P, NP>(x[5], mont_tw<P, NP>(w4, w1));
        x[3] = mont_lazy<P, NP>(x[3], mont_tw<P, NP>(w4, w2));
        x[7] = mont_lazy<P, NP>(x[7], mont_tw<P, NP>(w4, w3));
    }
}
template<typename Tr, bool MergedScale>
__device__ __forceinline__ void apply_r4_tw_mont(uint32_t x[4], uint32_t root_in) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t s  = MergedScale ? root_in : 0u;
    const uint32_t w1 = MergedScale ? mont_tw<P, NP>(s, s) : root_in;
    const uint32_t w2 = mont_tw<P, NP>(w1, w1), w3 = mont_tw<P, NP>(w2, w1);
    if constexpr (MergedScale) {
        x[0] = mont_lazy<P, NP>(x[0], s);
        x[2] = mont_lazy<P, NP>(x[2], mont_tw<P, NP>(s, w1));
        x[1] = mont_lazy<P, NP>(x[1], mont_tw<P, NP>(s, w2));
        x[3] = mont_lazy<P, NP>(x[3], mont_tw<P, NP>(s, w3));
    } else {
        x[2] = mont_lazy<P, NP>(x[2], w1); x[1] = mont_lazy<P, NP>(x[1], w2); x[3] = mont_lazy<P, NP>(x[3], w3);
    }
}

struct PlanePtrs { uint32_t* r[4]; };
struct ConstPtrs { const uint32_t* p[4]; };
struct ConstTw2  { const uint2* p[4]; };
struct Scale4    { uint2 s[4]; };

// ==================== 3-PASS FUSED TOP-GROUP NEGACYCLIC KERNELS (G in 5..8, C = 32) ====================
__device__ __forceinline__ int bitrev4_dev(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}

// Multiply x[0..15] at slots rho = 16*tt + i by psi^col * omega^(col * ntt_freq(rho, 2^G))
// using ONLY ONE uint32 load s = col_psi[col] (in Mont domain)!
template<typename Tr, int G>
__device__ __forceinline__ void apply_fused_col_tw_mont(uint32_t x[16], uint32_t s, int tt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    constexpr int N_SUB = 16 / RL;
    const uint32_t w1  = mont_tw<P, NP>(s, s);
    const uint32_t w2  = mont_tw<P, NP>(w1, w1);
    const uint32_t w4  = mont_tw<P, NP>(w2, w2);
    const uint32_t w8  = mont_tw<P, NP>(w4, w4);
    const uint32_t w16 = mont_tw<P, NP>(w8, w8);
    const int f0 = bitrev4_dev(tt * N_SUB);
    uint32_t b0 = s;
    if (f0 & 1) b0 = mont_tw<P, NP>(b0, w1);
#if GFPS_OPT_COL_TW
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
            x[4 * k + 0] = mont_lazy<P, NP>(x[4 * k + 0], bk);
            x[4 * k + 2] = mont_lazy<P, NP>(x[4 * k + 2], mont_tw<P, NP>(bk, u1));
            x[4 * k + 1] = mont_lazy<P, NP>(x[4 * k + 1], mont_tw<P, NP>(bk, u2));
            x[4 * k + 3] = mont_lazy<P, NP>(x[4 * k + 3], mont_tw<P, NP>(bk, u3));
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
            x[2 * k + 0] = mont_lazy<P, NP>(x[2 * k + 0], bk);
            x[2 * k + 1] = mont_lazy<P, NP>(x[2 * k + 1], mont_tw<P, NP>(bk, w16));
        }
    }
}

template<typename Tr, int G>
__device__ __forceinline__ void top_fused_dif_plane(
    uint32_t* __restrict__ a, const uint2* __restrict__ psi_q, const uint2* __restrict__ tw_q,
    const uint32_t* __restrict__ col_psi, int tile_log, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P;
    constexpr int Q = 1 << G, RL = Q >> 4;
    const int t = threadIdx.x, c = t & 31, tt = t >> 5;
    const int col = (blockIdx.x << 5) + c;

    uint32_t x[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        uint32_t v = a[(row << tile_log) + col];
        if (row > 0) v = shoup2_lazy<P>(v, __ldg(&psi_q[row]));
        x[r] = v;
    }
    dft16_dif_s<Tr, true>(x);
    smt[(tt << 5) + c] = x[0];
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
        const int row = tt + r * RL;
        smt[(row << 5) + c] = shoup2_lazy<P>(x[r], __ldg(&tw_q[(r - 1) * RL + tt]));
    }
    __syncthreads();

    const int rbase = tt << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = smt[((rbase + i) << 5) + c];
    if constexpr (RL == 16) {
        dft16_dif_s<Tr>(x);
    } else if constexpr (RL == 8) {
        dft8_dif_s<Tr>(x); dft8_dif_s<Tr>(x + 8);
    } else if constexpr (RL == 4) {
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

template<typename Tr, int G>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ a, const uint2* __restrict__ psi_qi, const uint2* __restrict__ tw_qi,
    const uint32_t* __restrict__ col_psii, int tile_log, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P;
    constexpr int Q = 1 << G, RL = Q >> 4;
    const int t = threadIdx.x, c = t & 31, tt = t >> 5;
    const int col = (blockIdx.x << 5) + c;
    const int rbase = tt << 4;

    uint32_t x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = a[((rbase + i) << tile_log) + col];
    apply_fused_col_tw_mont<Tr, G>(x, __ldg(&col_psii[col]), tt);
    if constexpr (RL == 16) {
        dft16_dit_s<Tr>(x);
    } else if constexpr (RL == 8) {
        dft8_dit_s<Tr>(x); dft8_dit_s<Tr>(x + 8);
    } else if constexpr (RL == 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) dft4_dit_s<Tr>(x + 4 * k);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dft2_s<Tr>(x + 2 * k);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) smt[((rbase + i) << 5) + c] = x[i];
    __syncthreads();

    x[0] = smt[(tt << 5) + c];
    #pragma unroll
    for (int r = 1; r < 16; ++r) {
        const int row = tt + r * RL;
        x[r] = shoup2_lazy<P>(smt[(row << 5) + c], __ldg(&tw_qi[(r - 1) * RL + tt]));
    }
#if GFPS_OPT_SCALE_ABSORB
    dft16_dit_s<Tr, true>(x);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        a[(row << tile_log) + col] = red_p<P>(shoup2_lazy<P>(x[r], __ldg(&psi_qi[row])));
    }
#else
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = tt + r * RL;
        uint32_t v = x[r];
        if (row > 0) v = shoup2_lazy<P>(v, __ldg(&psi_qi[row]));
        a[(row << tile_log) + col] = red_p<P>(v);
    }
#endif
}

template<int G>
__global__ __launch_bounds__((1 << (G - 4)) * 32) void gfps_top_fused_dif_kernel(
    PlanePtrs r, ConstTw2 psi_q, ConstTw2 tw_q, ConstPtrs col_psi, int tile_log) {
    __shared__ uint32_t smt[(1 << G) * 32];
    const int pl = blockIdx.y;
    if (pl == 0) top_fused_dif_plane<GfpsPrime<0>, G>(r.r[0], psi_q.p[0], tw_q.p[0], col_psi.p[0], tile_log, smt);
    else if (pl == 1) top_fused_dif_plane<GfpsPrime<1>, G>(r.r[1], psi_q.p[1], tw_q.p[1], col_psi.p[1], tile_log, smt);
    else if (pl == 2) top_fused_dif_plane<GfpsPrime<2>, G>(r.r[2], psi_q.p[2], tw_q.p[2], col_psi.p[2], tile_log, smt);
    else top_fused_dif_plane<GfpsPrime<3>, G>(r.r[3], psi_q.p[3], tw_q.p[3], col_psi.p[3], tile_log, smt);
}

template<int G>
__global__ __launch_bounds__((1 << (G - 4)) * 32) void gfps_top_fused_dit_kernel(
    PlanePtrs r, ConstTw2 psi_qi, ConstTw2 tw_qi, ConstPtrs col_psii, int tile_log) {
    __shared__ uint32_t smt[(1 << G) * 32];
    const int pl = blockIdx.y;
    if (pl == 0) top_fused_dit_plane<GfpsPrime<0>, G>(r.r[0], psi_qi.p[0], tw_qi.p[0], col_psii.p[0], tile_log, smt);
    else if (pl == 1) top_fused_dit_plane<GfpsPrime<1>, G>(r.r[1], psi_qi.p[1], tw_qi.p[1], col_psii.p[1], tile_log, smt);
    else if (pl == 2) top_fused_dit_plane<GfpsPrime<2>, G>(r.r[2], psi_qi.p[2], tw_qi.p[2], col_psii.p[2], tile_log, smt);
    else top_fused_dit_plane<GfpsPrime<3>, G>(r.r[3], psi_qi.p[3], tw_qi.p[3], col_psii.p[3], tile_log, smt);
}

// ==================== SINGLE-STAGE OUTER KERNELS (G == 1..4 or fallback) ====================
template<typename Tr, int Radix, bool TwistIn>
__device__ __forceinline__ void outer_dif_plane(uint32_t* __restrict__ a,
                                                const uint32_t* __restrict__ w_tab,
                                                int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    constexpr int RBits = (Radix == 16) ? 4 : (Radix == 8) ? 3 : (Radix == 4) ? 2 : 1;
    constexpr int WStep = 16 / Radix;
    (void)WStep;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + RBits)) + j;
    uint32_t x[Radix];
    x[0] = a[pos];
    #pragma unroll
    for (int t = 1; t < Radix; ++t) {
        uint32_t v = a[pos + t * unit];
        if constexpr (TwistIn) v = shoup_lazy<P>(v, Tr::w32(t * WStep), Tr::w32_s(t * WStep));
        x[t] = v;
    }
    const uint32_t r0 = __ldg(&w_tab[j]);
    if constexpr (Radix == 16) {
        dft16_dif_s<Tr>(x);
        apply_r16_tw_mont<Tr, TwistIn>(x, r0);
    } else if constexpr (Radix == 8) {
        dft8_dif_s<Tr>(x);
        apply_r8_tw_mont<Tr, TwistIn>(x, r0);
    } else if constexpr (Radix == 4) {
        dft4_dif_s<Tr>(x);
        apply_r4_tw_mont<Tr, TwistIn>(x, r0);
    } else {
        uint32_t u = x[0], v = x[1];
        if constexpr (TwistIn) {
            const uint32_t w1 = mont_p<P, NP>(r0, r0);
            x[0] = mont_lazy<P, NP>(add2p<P>(u, v), r0);
            x[1] = mont_lazy<P, NP>(sub2p<P>(u, v), mont_p<P, NP>(r0, w1));
        } else {
            x[0] = add2p<P>(u, v);
            x[1] = mont_lazy<P, NP>(sub2p<P>(u, v), r0);
        }
    }
    #pragma unroll
    for (int t = 0; t < Radix; ++t) a[pos + t * unit] = x[t];
}

template<int Radix, bool TwistIn>
__global__ __launch_bounds__(256, 2) void gfps_outer_dif_kernel(
    PlanePtrs r, ConstPtrs w, int unit_log, int groups) {
    const int pl = blockIdx.y;
    if (pl == 0) outer_dif_plane<GfpsPrime<0>, Radix, TwistIn>(r.r[0], w.p[0], unit_log, groups);
    else if (pl == 1) outer_dif_plane<GfpsPrime<1>, Radix, TwistIn>(r.r[1], w.p[1], unit_log, groups);
    else if (pl == 2) outer_dif_plane<GfpsPrime<2>, Radix, TwistIn>(r.r[2], w.p[2], unit_log, groups);
    else outer_dif_plane<GfpsPrime<3>, Radix, TwistIn>(r.r[3], w.p[3], unit_log, groups);
}

template<typename Tr, int Radix, bool UntwistOut>
__device__ __forceinline__ void outer_dit_plane(uint32_t* __restrict__ a,
                                                const uint32_t* __restrict__ w_tab,
                                                const uint2* __restrict__ out_tw,
                                                int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    constexpr int RBits = (Radix == 16) ? 4 : (Radix == 8) ? 3 : (Radix == 4) ? 2 : 1;
    constexpr int WStep = 16 / Radix;
    (void)WStep;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + RBits)) + j;
    uint32_t x[Radix];
    #pragma unroll
    for (int t = 0; t < Radix; ++t) x[t] = a[pos + t * unit];
    const uint32_t r0 = __ldg(&w_tab[j]);
    if constexpr (Radix == 16) {
        apply_r16_tw_mont<Tr, UntwistOut>(x, r0);
        dft16_dit_s<Tr, (UntwistOut && GFPS_OPT_SCALE_ABSORB)>(x);
    } else if constexpr (Radix == 8) {
        apply_r8_tw_mont<Tr, UntwistOut>(x, r0);
        dft8_dit_s<Tr>(x);
    } else if constexpr (Radix == 4) {
        apply_r4_tw_mont<Tr, UntwistOut>(x, r0);
        dft4_dit_s<Tr>(x);
    } else {
        if constexpr (UntwistOut) {
            const uint32_t w1 = mont_tw<P, NP>(r0, r0);
            const uint32_t u = mont_lazy<P, NP>(x[0], r0);
            const uint32_t v = mont_lazy<P, NP>(x[1], mont_tw<P, NP>(r0, w1));
            x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
        } else {
            const uint32_t u = x[0], v = mont_lazy<P, NP>(x[1], r0);
            x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
        }
    }
    if constexpr (UntwistOut) {
#if GFPS_OPT_SCALE_ABSORB
        #pragma unroll
        for (int t = 0; t < Radix; ++t) {
            a[pos + t * unit] = red_p<P>(shoup2_lazy<P>(x[t], __ldg(&out_tw[t])));
        }
#else
        (void)out_tw;
        a[pos] = red_p<P>(x[0]);
        #pragma unroll
        for (int t = 1; t < Radix; ++t) {
            a[pos + t * unit] = red_p<P>(shoup_lazy<P>(x[t], Tr::w32i(t * WStep), Tr::w32i_s(t * WStep)));
        }
#endif
    } else {
        (void)out_tw;
        #pragma unroll
        for (int t = 0; t < Radix; ++t) a[pos + t * unit] = x[t];
    }
}

template<int Radix, bool UntwistOut>
__global__ __launch_bounds__(256, 2) void gfps_outer_dit_kernel(
    PlanePtrs r, ConstPtrs w, ConstTw2 out_tw, int unit_log, int groups) {
    const int pl = blockIdx.y;
    if (pl == 0) outer_dit_plane<GfpsPrime<0>, Radix, UntwistOut>(r.r[0], w.p[0], out_tw.p[0], unit_log, groups);
    else if (pl == 1) outer_dit_plane<GfpsPrime<1>, Radix, UntwistOut>(r.r[1], w.p[1], out_tw.p[1], unit_log, groups);
    else if (pl == 2) outer_dit_plane<GfpsPrime<2>, Radix, UntwistOut>(r.r[2], w.p[2], out_tw.p[2], unit_log, groups);
    else outer_dit_plane<GfpsPrime<3>, Radix, UntwistOut>(r.r[3], w.p[3], out_tw.p[3], unit_log, groups);
}

// Zero-pad, 1-way bank-conflict-free bijection across all 3 stages of tile2048 & tile4096!
template<bool UseSwz>
__device__ __forceinline__ int tile_si(int i) {
    if constexpr (UseSwz) return i ^ ((i >> 5) & 15) ^ (((i >> 7) & 3) << 3);
    else return i + (i >> 5);
}

template<typename Tr, bool TwistBoth, bool UseSwz>
__device__ __forceinline__ void tile2048_sq_plane(
    uint32_t* __restrict__ r, const uint2* __restrict__ psi2, const uint2* __restrict__ invpsi2,
    const uint2* __restrict__ tf11, const uint2* __restrict__ tf7,
    const uint2* __restrict__ ti7,  const uint2* __restrict__ ti11,
    uint2 scale_inv, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 7);
        uint32_t v = r[idx];
        if constexpr (TwistBoth) v = shoup2_lazy<P>(v, __ldg(&psi2[idx]));
        x[t] = v;
    }
    dft16_dif_s<Tr, true>(x);
    s[tile_si<UseSwz>(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile_si<UseSwz>(tid + (t << 7))] = shoup2_lazy<P>(x[t], __ldg(&tf11[(t - 1) * 128 + tid]));
    __syncthreads();
#if GFPS_OPT_STAGE2_BANK
    // 1-way bank-conflict-free g7 bijection for i+(i>>5): within each warp, 4*g7 steps by 8 mod 32 -> 0 conflicts!
    const int w7 = tid >> 5, k7 = (tid >> 3) & 3;
    const int g7 = ((w7 & 2) << 2) | (k7 << 1) | (w7 & 1);
#else
    const int g7 = tid >> 3;
#endif
    const int j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile_si<UseSwz>(pos7 + (t << 3))];
    dft16_dif_s<Tr, true>(x);
    s[tile_si<UseSwz>(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile_si<UseSwz>(pos7 + (t << 3))] = shoup2_lazy<P>(x[t], __ldg(&tf7[(t - 1) * 8 + j7]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile_si<UseSwz>(cpos + t)];
    dft8_dif_s<Tr>(x); dft8_dif_s<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t v = x[t];
#if GFPS_OPT_SCALE_ABSORB
        (void)scale_inv;
        x[t] = mont_lazy<P, NP>(v, v);
#else
        x[t] = mont_lazy<P, NP>(v, shoup2_lazy<P>(v, scale_inv));
#endif
    }
    dft8_dit_s<Tr>(x); dft8_dit_s<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile_si<UseSwz>(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[tile_si<UseSwz>(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_lazy<P>(s[tile_si<UseSwz>(pos7 + (t << 3))], __ldg(&ti7[(t - 1) * 8 + j7]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile_si<UseSwz>(pos7 + (t << 3))] = x[t];
    __syncthreads();
    x[0] = s[tile_si<UseSwz>(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_lazy<P>(s[tile_si<UseSwz>(tid + (t << 7))], __ldg(&ti11[(t - 1) * 128 + tid]));
    dft16_dit_s<Tr, TwistBoth>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 7);
        uint32_t v = x[t];
        if constexpr (TwistBoth) v = red_p<P>(shoup2_lazy<P>(v, __ldg(&invpsi2[idx])));
        r[idx] = v;
    }
}

template<bool TwistBoth, bool UseSwz, bool Occ3>
__global__ __launch_bounds__(128, Occ3 ? 6 : 4) void gfps_tile2048_sq_kernel(
    PlanePtrs r, ConstTw2 psi2, ConstTw2 invpsi2,
    ConstTw2 tf11, ConstTw2 tf7, ConstTw2 ti7, ConstTw2 ti11, Scale4 sc) {
    __shared__ uint32_t s[UseSwz ? 2048 : (2048 + 64)];
    const int pl = blockIdx.y;
    if (pl == 0) tile2048_sq_plane<GfpsPrime<0>, TwistBoth, UseSwz>(r.r[0], psi2.p[0], invpsi2.p[0], tf11.p[0], tf7.p[0], ti7.p[0], ti11.p[0], sc.s[0], s);
    else if (pl == 1) tile2048_sq_plane<GfpsPrime<1>, TwistBoth, UseSwz>(r.r[1], psi2.p[1], invpsi2.p[1], tf11.p[1], tf7.p[1], ti7.p[1], ti11.p[1], sc.s[1], s);
    else if (pl == 2) tile2048_sq_plane<GfpsPrime<2>, TwistBoth, UseSwz>(r.r[2], psi2.p[2], invpsi2.p[2], tf11.p[2], tf7.p[2], ti7.p[2], ti11.p[2], sc.s[2], s);
    else tile2048_sq_plane<GfpsPrime<3>, TwistBoth, UseSwz>(r.r[3], psi2.p[3], invpsi2.p[3], tf11.p[3], tf7.p[3], ti7.p[3], ti11.p[3], sc.s[3], s);
}

template<typename Tr, bool TwistBoth, bool UseSwz>
__device__ __forceinline__ void tile4096_sq_plane(
    uint32_t* __restrict__ r, const uint2* __restrict__ psi2, const uint2* __restrict__ invpsi2,
    const uint2* __restrict__ tf12, const uint2* __restrict__ tf8,
    const uint2* __restrict__ ti8,  const uint2* __restrict__ ti12,
    uint2 scale_inv, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    uint32_t x[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 8);
        uint32_t v = r[idx];
        if constexpr (TwistBoth) v = shoup2_lazy<P>(v, __ldg(&psi2[idx]));
        x[t] = v;
    }
    dft16_dif_s<Tr, true>(x);
    s[tile_si<UseSwz>(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile_si<UseSwz>(tid + (t << 8))] = shoup2_lazy<P>(x[t], __ldg(&tf12[(t - 1) * 256 + tid]));
    __syncthreads();
#if GFPS_OPT_STAGE2_BANK
    // 1-way bank-conflict-free g8 bijection for i+(i>>5): lanes 0..15 & 16..31 differ by 2 in g8 -> +16 banks -> 0 conflicts!
    const int g8 = ((tid >> 4) & ~3) | (((tid >> 4) & 1) << 1) | ((tid >> 5) & 1);
#else
    const int g8 = tid >> 4;
#endif
    const int j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile_si<UseSwz>(pos8 + (t << 4))];
    dft16_dif_s<Tr, true>(x);
    s[tile_si<UseSwz>(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[tile_si<UseSwz>(pos8 + (t << 4))] = shoup2_lazy<P>(x[t], __ldg(&tf8[(t - 1) * 16 + j8]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[tile_si<UseSwz>(cpos + t)];
    dft16_dif_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint32_t v = x[t];
#if GFPS_OPT_SCALE_ABSORB
        (void)scale_inv;
        x[t] = mont_lazy<P, NP>(v, v);
#else
        x[t] = mont_lazy<P, NP>(v, shoup2_lazy<P>(v, scale_inv));
#endif
    }
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile_si<UseSwz>(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[tile_si<UseSwz>(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_lazy<P>(s[tile_si<UseSwz>(pos8 + (t << 4))], __ldg(&ti8[(t - 1) * 16 + j8]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[tile_si<UseSwz>(pos8 + (t << 4))] = x[t];
    __syncthreads();
    x[0] = s[tile_si<UseSwz>(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_lazy<P>(s[tile_si<UseSwz>(tid + (t << 8))], __ldg(&ti12[(t - 1) * 256 + tid]));
    dft16_dit_s<Tr, TwistBoth>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 8);
        uint32_t v = x[t];
        if constexpr (TwistBoth) v = red_p<P>(shoup2_lazy<P>(v, __ldg(&invpsi2[idx])));
        r[idx] = v;
    }
}

template<bool TwistBoth, bool UseSwz, bool Occ3>
__global__ __launch_bounds__(256, Occ3 ? 3 : 2) void gfps_tile4096_sq_kernel(
    PlanePtrs r, ConstTw2 psi2, ConstTw2 invpsi2,
    ConstTw2 tf12, ConstTw2 tf8, ConstTw2 ti8, ConstTw2 ti12, Scale4 sc) {
    __shared__ uint32_t s[UseSwz ? 4096 : (4096 + 128)];
    const int pl = blockIdx.y;
    if (pl == 0) tile4096_sq_plane<GfpsPrime<0>, TwistBoth, UseSwz>(r.r[0], psi2.p[0], invpsi2.p[0], tf12.p[0], tf8.p[0], ti8.p[0], ti12.p[0], sc.s[0], s);
    else if (pl == 1) tile4096_sq_plane<GfpsPrime<1>, TwistBoth, UseSwz>(r.r[1], psi2.p[1], invpsi2.p[1], tf12.p[1], tf8.p[1], ti8.p[1], ti12.p[1], sc.s[1], s);
    else if (pl == 2) tile4096_sq_plane<GfpsPrime<2>, TwistBoth, UseSwz>(r.r[2], psi2.p[2], invpsi2.p[2], tf12.p[2], tf8.p[2], ti8.p[2], ti12.p[2], sc.s[2], s);
    else tile4096_sq_plane<GfpsPrime<3>, TwistBoth, UseSwz>(r.r[3], psi2.p[3], invpsi2.p[3], tf12.p[3], tf8.p[3], ti8.p[3], ti12.p[3], sc.s[3], s);
}

struct FastNegacyclicNtt {
    int log_len = 0, len = 0, mod_count = 0, tile_log = 12, sm_count = 24;
    int top_fuse_G = 0;  // 5..8 when fused 3-pass top group is active, else 0
    bool use_swz = true;
    bool tile_occ3 = false; // 3 CTA/SM (80 regs) when tile grid > 2*sm_count or MPS mode; 2 CTA/SM otherwise!
    bool enabled = false;
    struct Stage { int radix, unit_log, groups; ConstPtrs wf{}, wi{}; };
    std::vector<Stage> stages;
    ConstTw2 top_psi_f{}, top_psi_i{}, top_tw_f{}, top_tw_i{};
    ConstPtrs top_col_f{}, top_col_i{};
    ConstTw2 outer_out_tw_i{}; // 16-entry absorbed (w32i * R/L) table for outer_dit UntwistOut
    ConstTw2 psi2{}, invpsi2{};
    ConstTw2 tf_hi{}, tf_lo{}, ti_lo{}, ti_hi{};
    Scale4 sc{};
    std::vector<void*> allocs;

    static int bitrev(int v, int b) { int r = 0; for (int i = 0; i < b; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r; }

    void release() noexcept {
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        stages.clear();
        top_fuse_G = 0;
        enabled = false;
    }
    ~FastNegacyclicNtt() { release(); }

    void init(int log_m, int mods, int requested_tile_log = 0, bool mps_mode = false) {
        release();
        if (log_m < 11 || log_m > 20 || mods < 2 || mods > 4) return;
        log_len = log_m; len = 1 << log_m; mod_count = mods;
        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm_count = std::max(1, prop.multiProcessorCount);
        use_swz = (std::getenv("GFPS_USE_SWZ") && std::atoi(std::getenv("GFPS_USE_SWZ")) != 0);
        const bool allow_topfuse = !(std::getenv("GFPS_NO_TOPFUSE") && std::atoi(std::getenv("GFPS_NO_TOPFUSE")) != 0);

        if ((requested_tile_log == 11 || requested_tile_log == 12) && requested_tile_log <= log_m) {
            tile_log = requested_tile_log;
        } else {
            // Safe default fallback when autotuner is disabled/unavailable
            tile_log = (log_m == 11 || (log_m >= 13 && log_m <= 15) || (log_m == 17 && sm_count < 64)) ? 11 : 12;
            if (const char* ft = std::getenv("GFPS_FORCE_TILE_LOG")) {
                const int v = std::atoi(ft);
                if ((v == 11 || v == 12) && v <= log_m) tile_log = v;
            }
        }
        // Adaptive tile occupancy: use 3 CTA/SM (80 regs) ONLY when tile CTAs exceed 2*SM (e.g. n>=19 on 4090, n>=16 on 4060) or MPS!
        tile_occ3 = GFPS_OPT_TILE_LB && ((((len >> tile_log) * mod_count) > (sm_count * 2)) || mps_mode);
        static constexpr uint32_t Ps[4] = {998244353u, 1004535809u, 975175681u, 943718401u};
        static constexpr uint32_t Gs[4] = {3u, 3u, 17u, 7u};

        // Pack all tables into a single contiguous device allocation (1 cudaMalloc + 1 cudaMemcpy vs 40!)
        struct PendingCopy { size_t byte_off; std::vector<uint8_t> data; void** dst_ptr; };
        std::vector<PendingCopy> copies;
        size_t total_bytes = 0;
        auto stage_u32 = [&](const std::vector<uint32_t>& v, const uint32_t** dst) {
            total_bytes = (total_bytes + 15u) & ~size_t(15u);
            PendingCopy pc{total_bytes, std::vector<uint8_t>(v.size() * 4), reinterpret_cast<void**>(const_cast<uint32_t**>(dst))};
            std::memcpy(pc.data.data(), v.data(), pc.data.size());
            total_bytes += pc.data.size();
            copies.push_back(std::move(pc));
        };
        auto stage_u2 = [&](const std::vector<uint2>& v, const uint2** dst) {
            total_bytes = (total_bytes + 15u) & ~size_t(15u);
            PendingCopy pc{total_bytes, std::vector<uint8_t>(v.size() * 8), reinterpret_cast<void**>(const_cast<uint2**>(dst))};
            std::memcpy(pc.data.data(), v.data(), pc.data.size());
            total_bytes += pc.data.size();
            copies.push_back(std::move(pc));
        };
        auto make_tw2 = [&](int unit, uint32_t p, uint32_t g, bool inv) {
            const int slen = 16 * unit;
            uint32_t wl = pow_mod_h(g, (p - 1ull) / slen, p);
            if (inv) wl = pow_mod_h(wl, p - 2ull, p);
            std::vector<uint2> tab(15 * unit);
            std::vector<uint32_t> wj(unit); uint64_t cur = 1;
            for (int j = 0; j < unit; ++j) { wj[j] = static_cast<uint32_t>(cur); cur = (cur * wl) % p; }
            for (int t = 1; t < 16; ++t) {
                const int exp = bitrev(t, 4);
                for (int j = 0; j < unit; ++j) {
                    const uint32_t w = pow_mod_h(wj[j], exp, p);
                    tab[(t - 1) * unit + j] = make_uint2(w, shoup_h(w, p));
                }
            }
            return tab;
        };

        for (int k = 0; k < mods; ++k) {
            const uint32_t p = Ps[k];
            const uint32_t inv_l = to_mont_h(pow_mod_h(static_cast<uint32_t>(len), p - 2ull, p), p);
            sc.s[k] = make_uint2(inv_l, shoup_h(inv_l, p));
        }

        const int Gu = log_len - tile_log;
        if (allow_topfuse && Gu >= 5 && Gu <= 8) {
            top_fuse_G = Gu;
            const int Q = 1 << Gu, RL = Q >> 4, S = 1 << tile_log;
            for (int k = 0; k < mods; ++k) {
                const uint32_t p = Ps[k], g = Gs[k];
                const uint32_t psi = pow_mod_h(g, (p - 1ull) / (2ull * len), p);
                const uint32_t psii = pow_mod_h(psi, p - 2ull, p);
                const uint32_t psiQ = pow_mod_h(psi, static_cast<uint64_t>(S), p);
                const uint32_t psiQi = pow_mod_h(psiQ, p - 2ull, p);
                std::vector<uint2> pqf(Q), pqi(Q);
                uint64_t uf = 1;
                uint64_t ui = GFPS_OPT_SCALE_ABSORB ? static_cast<uint64_t>(sc.s[k].x) : 1ull;
                for (int r = 0; r < Q; ++r) {
                    pqf[r] = make_uint2(static_cast<uint32_t>(uf), shoup_h(static_cast<uint32_t>(uf), p));
                    pqi[r] = make_uint2(static_cast<uint32_t>(ui), shoup_h(static_cast<uint32_t>(ui), p));
                    uf = (uf * psiQ) % p; ui = (ui * psiQi) % p;
                }
                stage_u2(pqf, &top_psi_f.p[k]);
                stage_u2(pqi, &top_psi_i.p[k]);
                stage_u2(make_tw2(RL, p, g, false), &top_tw_f.p[k]);
                stage_u2(make_tw2(RL, p, g, true),  &top_tw_i.p[k]);
                std::vector<uint32_t> cf(S), ci(S);
                uint64_t vf = 1, vi = 1;
                for (int c = 0; c < S; ++c) {
                    cf[c] = to_mont_h(static_cast<uint32_t>(vf), p);
                    ci[c] = to_mont_h(static_cast<uint32_t>(vi), p);
                    vf = (vf * psi) % p; vi = (vi * psii) % p;
                }
                stage_u32(cf, &top_col_f.p[k]);
                stage_u32(ci, &top_col_i.p[k]);
            }
        } else {
            int st = log_len;
            const bool pref16 = ((st - tile_log) % 3) != 0;
            stages.reserve(4);
            auto add_st = [&](int radix, int shift) {
                const bool is_first = stages.empty();
                stages.emplace_back();
                Stage& sp = stages.back();
                sp.radix = radix; sp.unit_log = st - shift; sp.groups = len / radix;
                const int slen = 1 << st, unit = 1 << sp.unit_log;
                for (int k = 0; k < mods; ++k) {
                    const uint32_t p = Ps[k], g = Gs[k];
                    const uint64_t ord = is_first ? (2ull * slen) : static_cast<uint64_t>(slen);
                    const uint32_t wf = pow_mod_h(g, (p - 1ull) / ord, p);
                    const uint32_t wi = pow_mod_h(wf, p - 2ull, p);
                    std::vector<uint32_t> tf(unit), ti(unit);
                    uint64_t cf = 1, ci = 1;
                    for (int j = 0; j < unit; ++j) {
                        tf[j] = to_mont_h(static_cast<uint32_t>(cf), p);
                        ti[j] = to_mont_h(static_cast<uint32_t>(ci), p);
                        cf = (cf * wf) % p; ci = (ci * wi) % p;
                    }
                    stage_u32(tf, &sp.wf.p[k]);
                    stage_u32(ti, &sp.wi.p[k]);
                }
                st -= shift;
            };
            if (pref16) while (st - 4 >= tile_log) add_st(16, 4);
            while (st - 3 >= tile_log) add_st(8, 3);
            while (st - 2 >= tile_log) add_st(4, 2);
            while (st - 1 >= tile_log) add_st(2, 1);

            if (stages.empty()) {
                for (int k = 0; k < mods; ++k) {
                    const uint32_t p = Ps[k], g = Gs[k];
                    const uint32_t p1 = pow_mod_h(g, (p - 1ull) / (2ull * len), p);
                    const uint32_t ip1 = pow_mod_h(p1, p - 2ull, p);
                    std::vector<uint2> tf(len), ti(len);
                    uint64_t u = 1;
                    uint64_t v = GFPS_OPT_SCALE_ABSORB ? static_cast<uint64_t>(sc.s[k].x) : 1ull;
                    for (int i = 0; i < len; ++i) {
                        const uint32_t uu = static_cast<uint32_t>(u), vv = static_cast<uint32_t>(v);
                        tf[i] = make_uint2(uu, shoup_h(uu, p));
                        ti[i] = make_uint2(vv, shoup_h(vv, p));
                        u = (u * p1) % p; v = (v * ip1) % p;
                    }
                    stage_u2(tf, &psi2.p[k]);
                    stage_u2(ti, &invpsi2.p[k]);
                }
            } else {
                // Build 16-entry absorbed inverse untwist table: out_tw_i[t] = (w32i(t * WStep) * R / len) mod p
                const int radix0 = stages[0].radix;
                const int wstep0 = 16 / radix0;
                for (int k = 0; k < mods; ++k) {
                    const uint32_t p = Ps[k], g = Gs[k];
                    const uint32_t w32_inv1 = pow_mod_h(pow_mod_h(g, (p - 1ull) / 32ull, p), p - 2ull, p);
                    std::vector<uint2> ot(16);
                    for (int t = 0; t < radix0; ++t) {
                        const uint32_t wi = pow_mod_h(w32_inv1, static_cast<uint64_t>(t * wstep0), p);
                        const uint32_t val = static_cast<uint32_t>((static_cast<uint64_t>(wi) * sc.s[k].x) % p);
                        ot[t] = make_uint2(val, shoup_h(val, p));
                    }
                    stage_u2(ot, &outer_out_tw_i.p[k]);
                }
            }
        }

        const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
        for (int k = 0; k < mods; ++k) {
            stage_u2(make_tw2(u_hi, Ps[k], Gs[k], false), &tf_hi.p[k]);
            stage_u2(make_tw2(u_lo, Ps[k], Gs[k], false), &tf_lo.p[k]);
            stage_u2(make_tw2(u_lo, Ps[k], Gs[k], true),  &ti_lo.p[k]);
            stage_u2(make_tw2(u_hi, Ps[k], Gs[k], true),  &ti_hi.p[k]);
        }

        uint8_t* slab = nullptr;
        ck(cudaMalloc(&slab, total_bytes), "gfps_fast slab malloc");
        allocs.push_back(slab);
        std::vector<uint8_t> host_slab(total_bytes, 0);
        for (const auto& pc : copies) {
            std::memcpy(host_slab.data() + pc.byte_off, pc.data.data(), pc.data.size());
            *(pc.dst_ptr) = slab + pc.byte_off;
        }
        ck(cudaMemcpy(slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice), "gfps_fast slab upload");
        enabled = true;
    }

    // Launch forward DIF only (used on batch entry before fused carry steps)
    void launch_dif_only(const PlanePtrs& r, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            const dim3 gr((1 << tile_log) >> 5, mod_count);
            if (top_fuse_G == 5)      gfps_top_fused_dif_kernel<5><<<gr, 64,  0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else if (top_fuse_G == 6) gfps_top_fused_dif_kernel<6><<<gr, 128, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else if (top_fuse_G == 7) gfps_top_fused_dif_kernel<7><<<gr, 256, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else                      gfps_top_fused_dif_kernel<8><<<gr, 512, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            return;
        }
        auto pick_th = [&](int groups) {
            if (((groups + 127) / 128) * mod_count < sm_count && ((groups + 63) / 64) * mod_count <= sm_count) return 64;
            return (groups * mod_count < sm_count * 512) ? 128 : 256;
        };
        auto gx = [](int w, int th) { return std::max(1, (w + th - 1) / th); };
        for (size_t i = 0; i < stages.size(); ++i) {
            const auto& sp = stages[i];
            const int th = pick_th(sp.groups);
            const dim3 gr(gx(sp.groups, th), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
            }
        }
    }

    // Launch inverse DIT only (used in patch-in-DIF fused step)
    void launch_dit_only(const PlanePtrs& r, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            const dim3 gr((1 << tile_log) >> 5, mod_count);
            if (top_fuse_G == 5)      gfps_top_fused_dit_kernel<5><<<gr, 64,  0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else if (top_fuse_G == 6) gfps_top_fused_dit_kernel<6><<<gr, 128, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else if (top_fuse_G == 7) gfps_top_fused_dit_kernel<7><<<gr, 256, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else                      gfps_top_fused_dit_kernel<8><<<gr, 512, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            return;
        }
        auto pick_th = [&](int groups) {
            if (((groups + 127) / 128) * mod_count < sm_count && ((groups + 63) / 64) * mod_count <= sm_count) return 64;
            return (groups * mod_count < sm_count * 512) ? 128 : 256;
        };
        auto gx = [](int w, int th) { return std::max(1, (w + th - 1) / th); };
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const int th = pick_th(sp.groups);
            const dim3 gr(gx(sp.groups, th), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
            }
        }
    }

    // Whether this NTT configuration supports direct parallel-plane 3-pass carry fusion (G == 4 outer16 OR G in {5, 6} top_fused)
    bool supports_carry_fusion() const {
        if (!enabled) return false;
        if (top_fuse_G == 5 || top_fuse_G == 6) return true;
        return (stages.size() == 1 && stages[0].radix == 16);
    }

    template<bool TwistBoth>
    void launch_tile(const PlanePtrs& r, cudaStream_t stream) const {
        const dim3 gr(len >> tile_log, mod_count);
        if (tile_log == 11) {
            if (use_swz) {
                if (tile_occ3) gfps_tile2048_sq_kernel<TwistBoth, true, true><<<gr, 128, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
                else           gfps_tile2048_sq_kernel<TwistBoth, true, false><<<gr, 128, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            } else {
                if (tile_occ3) gfps_tile2048_sq_kernel<TwistBoth, false, true><<<gr, 128, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
                else           gfps_tile2048_sq_kernel<TwistBoth, false, false><<<gr, 128, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            }
        } else {
            if (use_swz) {
                if (tile_occ3) gfps_tile4096_sq_kernel<TwistBoth, true, true><<<gr, 256, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
                else           gfps_tile4096_sq_kernel<TwistBoth, true, false><<<gr, 256, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            } else {
                if (tile_occ3) gfps_tile4096_sq_kernel<TwistBoth, false, true><<<gr, 256, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
                else           gfps_tile4096_sq_kernel<TwistBoth, false, false><<<gr, 256, 0, stream>>>(r, psi2, invpsi2, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            }
        }
    }

    void launch_negacyclic_square(uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3, cudaStream_t stream) const {
        PlanePtrs r{{r0, r1, r2, r3}};
        if (top_fuse_G > 0) {
            const dim3 gr((1 << tile_log) >> 5, mod_count);
            if (top_fuse_G == 5)      gfps_top_fused_dif_kernel<5><<<gr, 64,  0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else if (top_fuse_G == 6) gfps_top_fused_dif_kernel<6><<<gr, 128, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else if (top_fuse_G == 7) gfps_top_fused_dif_kernel<7><<<gr, 256, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            else                      gfps_top_fused_dif_kernel<8><<<gr, 512, 0, stream>>>(r, top_psi_f, top_tw_f, top_col_f, tile_log);
            launch_tile<false>(r, stream);
            if (top_fuse_G == 5)      gfps_top_fused_dit_kernel<5><<<gr, 64,  0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else if (top_fuse_G == 6) gfps_top_fused_dit_kernel<6><<<gr, 128, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else if (top_fuse_G == 7) gfps_top_fused_dit_kernel<7><<<gr, 256, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            else                      gfps_top_fused_dit_kernel<8><<<gr, 512, 0, stream>>>(r, top_psi_i, top_tw_i, top_col_i, tile_log);
            return;
        }
        auto pick_th = [&](int groups) { return (groups * mod_count < sm_count * 512) ? 128 : 256; };
        auto gx = [](int w, int th) { return std::max(1, (w + th - 1) / th); };
        if (stages.empty()) {
            launch_tile<true>(r, stream);
            return;
        }
        for (size_t i = 0; i < stages.size(); ++i) {
            const auto& sp = stages[i];
            const int th = pick_th(sp.groups);
            const dim3 gr(gx(sp.groups, th), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wf, sp.unit_log, sp.groups);
            }
        }
        launch_tile<false>(r, stream);
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const int th = pick_th(sp.groups);
            const dim3 gr(gx(sp.groups, th), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wi, outer_out_tw_i, sp.unit_log, sp.groups);
            }
        }
    }
};

} // namespace gfps_fast
