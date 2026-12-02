// SPDX-License-Identifier: GPL-2.0-or-later
// High-speed split-prime negacyclic NTT for GFPS (3-prime and 4-prime RNS):
//   - Strict [0, P) arithmetic (safe for P3 = 1224736769 > 2^30!)
//   - Zero 64-bit modulo (% P): 1-root Montgomery outer stages + uint2 Harvey-Shoup inner tiles
//   - Fused forward twist in first outer DIF + fused inverse twist in last outer DIT
//   - Split prime planes via blockIdx.y (0..mod_count-1) + bank-conflict-free tile2048/tile4096
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gfps_fast {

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
};
template<> struct GfpsPrime<2> {
    static constexpr uint32_t P = 469762049u, G = 3u, NPRIME = 469762047u;
    static constexpr uint32_t W4 = 450151958u, W4_S = 4115675035u;
    static constexpr uint32_t W4I = 19610091u, W4I_S = 179292260u;
    static constexpr uint32_t W8_1 = 129701348u, W8_1_S = 1185840893u;
    static constexpr uint32_t W8_3 = 443138433u, W8_3_S = 4051551378u;
    static constexpr uint32_t W8I_1 = 26623616u, W8I_1_S = 243415917u;
    static constexpr uint32_t W8I_3 = 340060701u, W8I_3_S = 3109126402u;
    static constexpr uint32_t W16_1 = 426037461u, W16_1_S = 3895199635u;
    static constexpr uint32_t W16_3 = 444569212u, W16_3_S = 4064632786u;
    static constexpr uint32_t W16_5 = 104677229u, W16_5_S = 957048948u;
    static constexpr uint32_t W16_7 = 111570435u, W16_7_S = 1020072546u;
    static constexpr uint32_t W16I_1 = 358191614u, W16I_1_S = 3274894749u;
    static constexpr uint32_t W16I_3 = 365084820u, W16I_3_S = 3337918347u;
    static constexpr uint32_t W16I_5 = 25192837u, W16I_5_S = 230334509u;
    static constexpr uint32_t W16I_7 = 43724588u, W16I_7_S = 399767660u;
};
template<> struct GfpsPrime<3> {
    static constexpr uint32_t P = 1224736769u, G = 3u, NPRIME = 1224736767u;
    static constexpr uint32_t W4 = 1200230554u, W4_S = 4209027692u;
    static constexpr uint32_t W4I = 24506215u, W4I_S = 85939603u;
    static constexpr uint32_t W8_1 = 961581489u, W8_1_S = 3372121383u;
    static constexpr uint32_t W8_3 = 231848332u, W8_3_S = 813057163u;
    static constexpr uint32_t W8I_1 = 992888437u, W8I_1_S = 3481910132u;
    static constexpr uint32_t W8I_3 = 263155280u, W8I_3_S = 922845912u;
    static constexpr uint32_t W16_1 = 428631042u, W16_1_S = 1503144474u;
    static constexpr uint32_t W16_3 = 323433336u, W16_3_S = 1134231971u;
    static constexpr uint32_t W16_5 = 666813361u, W16_5_S = 2338413976u;
    static constexpr uint32_t W16_7 = 853017291u, W16_7_S = 2991403100u;
    static constexpr uint32_t W16I_1 = 371719478u, W16I_1_S = 1303564195u;
    static constexpr uint32_t W16I_3 = 557923408u, W16I_3_S = 1956553319u;
    static constexpr uint32_t W16I_5 = 901303433u, W16I_5_S = 3160735324u;
    static constexpr uint32_t W16I_7 = 796105727u, W16I_7_S = 2791822821u;
};

// Strict [0, P) arithmetic — safe for all P < 2^31 (including P3 = 1224736769)!
template<uint32_t P>
__device__ __forceinline__ uint32_t addp(uint32_t a, uint32_t b) {
    uint32_t s = a + b; if (s >= P) s -= P; return s;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t subp(uint32_t a, uint32_t b) {
    uint32_t d = a + P - b; if (d >= P) d -= P; return d;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_p(uint32_t a, uint32_t w, uint32_t ws) {
    uint32_t r = a * w - __umulhi(a, ws) * P;
    if (r >= P) r -= P;
    return r;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup2_p(uint32_t a, uint2 tw) {
    return shoup_p<P>(a, tw.x, tw.y);
}
template<uint32_t P, uint32_t NP>
__device__ __forceinline__ uint32_t mont_p(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NP, mp_hi = __umulhi(m, P);
    uint32_t u = hi + mp_hi + static_cast<uint32_t>(lo != 0u);
    if (u >= P) u -= P;
    return u;
}

template<typename Tr>
__device__ __forceinline__ void dft8_dif_s(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = addp<P>(x[0], x[4]), t4 = subp<P>(x[0], x[4]);
    uint32_t t1 = addp<P>(x[1], x[5]), t5 = shoup_p<P>(subp<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    uint32_t t2 = addp<P>(x[2], x[6]), t6 = shoup_p<P>(subp<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    uint32_t t3 = addp<P>(x[3], x[7]), t7 = shoup_p<P>(subp<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    uint32_t u0 = addp<P>(t0, t2), u2 = subp<P>(t0, t2);
    uint32_t u1 = addp<P>(t1, t3), u3 = shoup_p<P>(subp<P>(t1, t3), Tr::W4, Tr::W4_S);
    uint32_t u4 = addp<P>(t4, t6), u6 = subp<P>(t4, t6);
    uint32_t u5 = addp<P>(t5, t7), u7 = shoup_p<P>(subp<P>(t5, t7), Tr::W4, Tr::W4_S);
    x[0] = addp<P>(u0, u1); x[1] = subp<P>(u0, u1);
    x[2] = addp<P>(u2, u3); x[3] = subp<P>(u2, u3);
    x[4] = addp<P>(u4, u5); x[5] = subp<P>(u4, u5);
    x[6] = addp<P>(u6, u7); x[7] = subp<P>(u6, u7);
}
template<typename Tr>
__device__ __forceinline__ void dft8_dit_s(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u0 = addp<P>(x[0], x[1]), u1 = subp<P>(x[0], x[1]);
    uint32_t u2 = addp<P>(x[2], x[3]), u3 = shoup_p<P>(subp<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    uint32_t u4 = addp<P>(x[4], x[5]), u5 = subp<P>(x[4], x[5]);
    uint32_t u6 = addp<P>(x[6], x[7]), u7 = shoup_p<P>(subp<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    uint32_t t0 = addp<P>(u0, u2), t2 = subp<P>(u0, u2);
    uint32_t t1 = addp<P>(u1, u3), t3 = subp<P>(u1, u3);
    uint32_t t4 = addp<P>(u4, u6), t6 = shoup_p<P>(subp<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    uint32_t t5 = shoup_p<P>(addp<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    uint32_t t7 = shoup_p<P>(subp<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = addp<P>(t0, t4); x[4] = subp<P>(t0, t4);
    x[1] = addp<P>(t1, t5); x[5] = subp<P>(t1, t5);
    x[2] = addp<P>(t2, t6); x[6] = subp<P>(t2, t6);
    x[3] = addp<P>(t3, t7); x[7] = subp<P>(t3, t7);
}
template<typename Tr>
__device__ __forceinline__ void dft16_dif_s(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    uint32_t a0 = addp<P>(x[0], x[8]),  a8  = subp<P>(x[0], x[8]);
    uint32_t a1 = addp<P>(x[1], x[9]),  a9  = shoup_p<P>(subp<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    uint32_t a2 = addp<P>(x[2], x[10]), a10 = shoup_p<P>(subp<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    uint32_t a3 = addp<P>(x[3], x[11]), a11 = shoup_p<P>(subp<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    uint32_t a4 = addp<P>(x[4], x[12]), a12 = shoup_p<P>(subp<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    uint32_t a5 = addp<P>(x[5], x[13]), a13 = shoup_p<P>(subp<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    uint32_t a6 = addp<P>(x[6], x[14]), a14 = shoup_p<P>(subp<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    uint32_t a7 = addp<P>(x[7], x[15]), a15 = shoup_p<P>(subp<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_s<Tr>(x); dft8_dif_s<Tr>(x + 8);
}
template<typename Tr>
__device__ __forceinline__ void dft16_dit_s(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_s<Tr>(x); dft8_dit_s<Tr>(x + 8);
    uint32_t b8 = x[8];
    uint32_t b9  = shoup_p<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    uint32_t b10 = shoup_p<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    uint32_t b11 = shoup_p<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    uint32_t b12 = shoup_p<P>(x[12], Tr::W4I,    Tr::W4I_S);
    uint32_t b13 = shoup_p<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    uint32_t b14 = shoup_p<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    uint32_t b15 = shoup_p<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    uint32_t a0=x[0],a1=x[1],a2=x[2],a3=x[3],a4=x[4],a5=x[5],a6=x[6],a7=x[7];
    x[0]=addp<P>(a0,b8);  x[8]=subp<P>(a0,b8);
    x[1]=addp<P>(a1,b9);  x[9]=subp<P>(a1,b9);
    x[2]=addp<P>(a2,b10); x[10]=subp<P>(a2,b10);
    x[3]=addp<P>(a3,b11); x[11]=subp<P>(a3,b11);
    x[4]=addp<P>(a4,b12); x[12]=subp<P>(a4,b12);
    x[5]=addp<P>(a5,b13); x[13]=subp<P>(a5,b13);
    x[6]=addp<P>(a6,b14); x[14]=subp<P>(a6,b14);
    x[7]=addp<P>(a7,b15); x[15]=subp<P>(a7,b15);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dif_s(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = addp<P>(x[0], x[2]), t2 = subp<P>(x[0], x[2]);
    uint32_t t1 = addp<P>(x[1], x[3]), t3 = shoup_p<P>(subp<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = addp<P>(t0, t1); x[1] = subp<P>(t0, t1);
    x[2] = addp<P>(t2, t3); x[3] = subp<P>(t2, t3);
}
template<typename Tr>
__device__ __forceinline__ void dft4_dit_s(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = addp<P>(x[0], x[1]), t1 = subp<P>(x[0], x[1]);
    uint32_t t2 = addp<P>(x[2], x[3]), t3 = shoup_p<P>(subp<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = addp<P>(t0, t2); x[2] = subp<P>(t0, t2);
    x[1] = addp<P>(t1, t3); x[3] = subp<P>(t1, t3);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_tw(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_p<P, NP>(w1, w1), w3 = mont_p<P, NP>(w2, w1), w4 = mont_p<P, NP>(w2, w2);
    x[8] = mont_p<P, NP>(x[8], w1); x[4] = mont_p<P, NP>(x[4], w2);
    x[12] = mont_p<P, NP>(x[12], w3); x[2] = mont_p<P, NP>(x[2], w4);
    uint32_t a = mont_p<P, NP>(w4, w1), b = mont_p<P, NP>(w4, w2), c = mont_p<P, NP>(w4, w3);
    const uint32_t w8 = mont_p<P, NP>(w4, w4);
    x[10] = mont_p<P, NP>(x[10], a); x[6] = mont_p<P, NP>(x[6], b);
    x[14] = mont_p<P, NP>(x[14], c); x[1] = mont_p<P, NP>(x[1], w8);
    a = mont_p<P, NP>(w8, w1); b = mont_p<P, NP>(w8, w2); c = mont_p<P, NP>(w8, w3);
    const uint32_t w12 = mont_p<P, NP>(w8, w4);
    x[9] = mont_p<P, NP>(x[9], a); x[5] = mont_p<P, NP>(x[5], b);
    x[13] = mont_p<P, NP>(x[13], c); x[3] = mont_p<P, NP>(x[3], w12);
    a = mont_p<P, NP>(w12, w1); b = mont_p<P, NP>(w12, w2); c = mont_p<P, NP>(w12, w3);
    x[11] = mont_p<P, NP>(x[11], a); x[7] = mont_p<P, NP>(x[7], b); x[15] = mont_p<P, NP>(x[15], c);
}
template<typename Tr>
__device__ __forceinline__ void apply_r8_tw(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_p<P, NP>(w1, w1), w3 = mont_p<P, NP>(w2, w1), w4 = mont_p<P, NP>(w2, w2);
    x[4] = mont_p<P, NP>(x[4], w1); x[2] = mont_p<P, NP>(x[2], w2);
    x[6] = mont_p<P, NP>(x[6], w3); x[1] = mont_p<P, NP>(x[1], w4);
    x[5] = mont_p<P, NP>(x[5], mont_p<P, NP>(w4, w1));
    x[3] = mont_p<P, NP>(x[3], mont_p<P, NP>(w4, w2));
    x[7] = mont_p<P, NP>(x[7], mont_p<P, NP>(w4, w3));
}
template<typename Tr>
__device__ __forceinline__ void apply_r4_tw(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_p<P, NP>(w1, w1), w3 = mont_p<P, NP>(w2, w1);
    x[2] = mont_p<P, NP>(x[2], w1); x[1] = mont_p<P, NP>(x[1], w2); x[3] = mont_p<P, NP>(x[3], w3);
}

struct PlanePtrs { uint32_t* r[4]; };
struct ConstPtrs { const uint32_t* p[4]; };
struct ConstTw2  { const uint2* p[4]; };
struct Scale4    { uint2 s[4]; };

template<typename Tr, int Radix, bool TwistIn>
__device__ __forceinline__ void outer_dif_plane(uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab,
                                                const uint32_t* __restrict__ psi, int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    constexpr int RBits = (Radix == 16) ? 4 : (Radix == 8) ? 3 : (Radix == 4) ? 2 : 1;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + RBits)) + j;
    uint32_t x[Radix];
    #pragma unroll
    for (int t = 0; t < Radix; ++t) {
        const int p = pos + t * unit;
        uint32_t v = a[p];
        if constexpr (TwistIn) v = mont_p<P, NP>(v, __ldg(&psi[p]));
        x[t] = v;
    }
    if constexpr (Radix == 16) { dft16_dif_s<Tr>(x); apply_r16_tw<Tr>(x, __ldg(&w_tab[j])); }
    else if constexpr (Radix == 8) { dft8_dif_s<Tr>(x); apply_r8_tw<Tr>(x, __ldg(&w_tab[j])); }
    else if constexpr (Radix == 4) { dft4_dif_s<Tr>(x); apply_r4_tw<Tr>(x, __ldg(&w_tab[j])); }
    else {
        uint32_t u = x[0], v = x[1];
        x[0] = addp<P>(u, v); x[1] = mont_p<P, NP>(subp<P>(u, v), __ldg(&w_tab[j]));
    }
    #pragma unroll
    for (int t = 0; t < Radix; ++t) a[pos + t * unit] = x[t];
}

template<int Radix, bool TwistIn>
__global__ __launch_bounds__(256, 4) void gfps_outer_dif_kernel(
    PlanePtrs r, ConstPtrs w, ConstPtrs psi, int unit_log, int groups) {
    const int pl = blockIdx.y;
    if (pl == 0) outer_dif_plane<GfpsPrime<0>, Radix, TwistIn>(r.r[0], w.p[0], psi.p[0], unit_log, groups);
    else if (pl == 1) outer_dif_plane<GfpsPrime<1>, Radix, TwistIn>(r.r[1], w.p[1], psi.p[1], unit_log, groups);
    else if (pl == 2) outer_dif_plane<GfpsPrime<2>, Radix, TwistIn>(r.r[2], w.p[2], psi.p[2], unit_log, groups);
    else outer_dif_plane<GfpsPrime<3>, Radix, TwistIn>(r.r[3], w.p[3], psi.p[3], unit_log, groups);
}

template<typename Tr, int Radix, bool UntwistOut>
__device__ __forceinline__ void outer_dit_plane(uint32_t* __restrict__ a, const uint32_t* __restrict__ w_tab,
                                                const uint32_t* __restrict__ invpsi, int unit_log, int groups) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= groups) return;
    constexpr int RBits = (Radix == 16) ? 4 : (Radix == 8) ? 3 : (Radix == 4) ? 2 : 1;
    const int unit = 1 << unit_log, block = idx >> unit_log, j = idx & (unit - 1);
    const int pos = (block << (unit_log + RBits)) + j;
    uint32_t x[Radix];
    #pragma unroll
    for (int t = 0; t < Radix; ++t) x[t] = a[pos + t * unit];
    if constexpr (Radix == 16) { apply_r16_tw<Tr>(x, __ldg(&w_tab[j])); dft16_dit_s<Tr>(x); }
    else if constexpr (Radix == 8) { apply_r8_tw<Tr>(x, __ldg(&w_tab[j])); dft8_dit_s<Tr>(x); }
    else if constexpr (Radix == 4) { apply_r4_tw<Tr>(x, __ldg(&w_tab[j])); dft4_dit_s<Tr>(x); }
    else {
        uint32_t u = x[0], v = mont_p<P, NP>(x[1], __ldg(&w_tab[j]));
        x[0] = addp<P>(u, v); x[1] = subp<P>(u, v);
    }
    #pragma unroll
    for (int t = 0; t < Radix; ++t) {
        const int p = pos + t * unit;
        uint32_t v = x[t];
        if constexpr (UntwistOut) v = mont_p<P, NP>(v, __ldg(&invpsi[p]));
        a[p] = v;
    }
}

template<int Radix, bool UntwistOut>
__global__ __launch_bounds__(256, 4) void gfps_outer_dit_kernel(
    PlanePtrs r, ConstPtrs w, ConstPtrs invpsi, int unit_log, int groups) {
    const int pl = blockIdx.y;
    if (pl == 0) outer_dit_plane<GfpsPrime<0>, Radix, UntwistOut>(r.r[0], w.p[0], invpsi.p[0], unit_log, groups);
    else if (pl == 1) outer_dit_plane<GfpsPrime<1>, Radix, UntwistOut>(r.r[1], w.p[1], invpsi.p[1], unit_log, groups);
    else if (pl == 2) outer_dit_plane<GfpsPrime<2>, Radix, UntwistOut>(r.r[2], w.p[2], invpsi.p[2], unit_log, groups);
    else outer_dit_plane<GfpsPrime<3>, Radix, UntwistOut>(r.r[3], w.p[3], invpsi.p[3], unit_log, groups);
}

__device__ __forceinline__ int spad(int i) { return i + (i >> 5); }

template<typename Tr, bool TwistBoth>
__device__ __forceinline__ void tile2048_sq_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ psi, const uint32_t* __restrict__ invpsi,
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
        if constexpr (TwistBoth) v = mont_p<P, NP>(v, __ldg(&psi[idx]));
        x[t] = v;
    }
    dft16_dif_s<Tr>(x);
    s[spad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[spad(tid + (t << 7))] = shoup2_p<P>(x[t], __ldg(&tf11[(t - 1) * 128 + tid]));
    __syncthreads();
    const int g7 = tid >> 3, j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[spad(pos7 + (t << 3))];
    dft16_dif_s<Tr>(x);
    s[spad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[spad(pos7 + (t << 3))] = shoup2_p<P>(x[t], __ldg(&tf7[(t - 1) * 8 + j7]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[spad(cpos + t)];
    dft8_dif_s<Tr>(x); dft8_dif_s<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_p<P, NP>(v, shoup2_p<P>(v, scale_inv)); }
    dft8_dit_s<Tr>(x); dft8_dit_s<Tr>(x + 8);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[spad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[spad(pos7)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_p<P>(s[spad(pos7 + (t << 3))], __ldg(&ti7[(t - 1) * 8 + j7]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[spad(pos7 + (t << 3))] = x[t];
    __syncthreads();
    x[0] = s[spad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_p<P>(s[spad(tid + (t << 7))], __ldg(&ti11[(t - 1) * 128 + tid]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 7);
        uint32_t v = x[t];
        if constexpr (TwistBoth) v = mont_p<P, NP>(v, __ldg(&invpsi[idx]));
        r[idx] = v;
    }
}

template<bool TwistBoth>
__global__ __launch_bounds__(128, 8) void gfps_tile2048_sq_kernel(
    PlanePtrs r, ConstPtrs psi, ConstPtrs invpsi,
    ConstTw2 tf11, ConstTw2 tf7, ConstTw2 ti7, ConstTw2 ti11, Scale4 sc) {
    __shared__ uint32_t s[2048 + 64];
    const int pl = blockIdx.y;
    if (pl == 0) tile2048_sq_plane<GfpsPrime<0>, TwistBoth>(r.r[0], psi.p[0], invpsi.p[0], tf11.p[0], tf7.p[0], ti7.p[0], ti11.p[0], sc.s[0], s);
    else if (pl == 1) tile2048_sq_plane<GfpsPrime<1>, TwistBoth>(r.r[1], psi.p[1], invpsi.p[1], tf11.p[1], tf7.p[1], ti7.p[1], ti11.p[1], sc.s[1], s);
    else if (pl == 2) tile2048_sq_plane<GfpsPrime<2>, TwistBoth>(r.r[2], psi.p[2], invpsi.p[2], tf11.p[2], tf7.p[2], ti7.p[2], ti11.p[2], sc.s[2], s);
    else tile2048_sq_plane<GfpsPrime<3>, TwistBoth>(r.r[3], psi.p[3], invpsi.p[3], tf11.p[3], tf7.p[3], ti7.p[3], ti11.p[3], sc.s[3], s);
}

template<typename Tr, bool TwistBoth>
__device__ __forceinline__ void tile4096_sq_plane(
    uint32_t* __restrict__ r, const uint32_t* __restrict__ psi, const uint32_t* __restrict__ invpsi,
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
        if constexpr (TwistBoth) v = mont_p<P, NP>(v, __ldg(&psi[idx]));
        x[t] = v;
    }
    dft16_dif_s<Tr>(x);
    s[spad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[spad(tid + (t << 8))] = shoup2_p<P>(x[t], __ldg(&tf12[(t - 1) * 256 + tid]));
    __syncthreads();
    const int g8 = tid >> 4, j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[spad(pos8 + (t << 4))];
    dft16_dif_s<Tr>(x);
    s[spad(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[spad(pos8 + (t << 4))] = shoup2_p<P>(x[t], __ldg(&tf8[(t - 1) * 16 + j8]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[spad(cpos + t)];
    dft16_dif_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_p<P, NP>(v, shoup2_p<P>(v, scale_inv)); }
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[spad(cpos + t)] = x[t];
    __syncthreads();
    x[0] = s[spad(pos8)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_p<P>(s[spad(pos8 + (t << 4))], __ldg(&ti8[(t - 1) * 16 + j8]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) s[spad(pos8 + (t << 4))] = x[t];
    __syncthreads();
    x[0] = s[spad(tid)];
    #pragma unroll
    for (int t = 1; t < 16; ++t) x[t] = shoup2_p<P>(s[spad(tid + (t << 8))], __ldg(&ti12[(t - 1) * 256 + tid]));
    dft16_dit_s<Tr>(x);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int idx = base + tid + (t << 8);
        uint32_t v = x[t];
        if constexpr (TwistBoth) v = mont_p<P, NP>(v, __ldg(&invpsi[idx]));
        r[idx] = v;
    }
}

template<bool TwistBoth>
__global__ __launch_bounds__(256, 4) void gfps_tile4096_sq_kernel(
    PlanePtrs r, ConstPtrs psi, ConstPtrs invpsi,
    ConstTw2 tf12, ConstTw2 tf8, ConstTw2 ti8, ConstTw2 ti12, Scale4 sc) {
    __shared__ uint32_t s[4096 + 128];
    const int pl = blockIdx.y;
    if (pl == 0) tile4096_sq_plane<GfpsPrime<0>, TwistBoth>(r.r[0], psi.p[0], invpsi.p[0], tf12.p[0], tf8.p[0], ti8.p[0], ti12.p[0], sc.s[0], s);
    else if (pl == 1) tile4096_sq_plane<GfpsPrime<1>, TwistBoth>(r.r[1], psi.p[1], invpsi.p[1], tf12.p[1], tf8.p[1], ti8.p[1], ti12.p[1], sc.s[1], s);
    else if (pl == 2) tile4096_sq_plane<GfpsPrime<2>, TwistBoth>(r.r[2], psi.p[2], invpsi.p[2], tf12.p[2], tf8.p[2], ti8.p[2], ti12.p[2], sc.s[2], s);
    else tile4096_sq_plane<GfpsPrime<3>, TwistBoth>(r.r[3], psi.p[3], invpsi.p[3], tf12.p[3], tf8.p[3], ti8.p[3], ti12.p[3], sc.s[3], s);
}

struct FastNegacyclicNtt {
    int log_len = 0, len = 0, mod_count = 0, tile_log = 12;
    bool enabled = false;
    struct Stage { int radix, unit_log, groups; ConstPtrs wf{}, wi{}; };
    std::vector<Stage> stages;
    ConstPtrs psi{}, invpsi{};
    ConstTw2 tf_hi{}, tf_lo{}, ti_lo{}, ti_hi{};
    Scale4 sc{};
    std::vector<void*> allocs;

    static int bitrev(int v, int b) { int r = 0; for (int i = 0; i < b; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r; }

    void release() noexcept {
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        stages.clear();
        enabled = false;
    }
    ~FastNegacyclicNtt() { release(); }

    void init(int log_m, int mods) {
        release();
        if (log_m < 11 || log_m > 21 || (mods != 3 && mods != 4)) return;
        log_len = log_m; len = 1 << log_m; mod_count = mods;
        tile_log = (log_m == 11 || log_m == 17) ? 11 : 12;
        static constexpr uint32_t Ps[4] = {998244353u, 1004535809u, 469762049u, 1224736769u};
        static constexpr uint32_t Gs[4] = {3u, 3u, 3u, 3u};

        auto up_u32 = [&](const std::vector<uint32_t>& v) {
            uint32_t* p = nullptr; ck(cudaMalloc(&p, v.size() * 4), "gfps_fast u32");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "gfps_fast cp32");
            return p;
        };
        auto up_u2 = [&](const std::vector<uint2>& v) {
            uint2* p = nullptr; ck(cudaMalloc(&p, v.size() * 8), "gfps_fast u2");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 8, cudaMemcpyHostToDevice), "gfps_fast cp2");
            return p;
        };

        // Montgomery twist tables psi^i and psi^{-i}
        for (int k = 0; k < mods; ++k) {
            const uint32_t p = Ps[k], g = Gs[k];
            const uint32_t p1 = pow_mod_h(g, (p - 1ull) / (2ull * len), p);
            const uint32_t ip1 = pow_mod_h(p1, p - 2ull, p);
            std::vector<uint32_t> tf(len), ti(len);
            uint64_t u = 1, v = 1;
            for (int i = 0; i < len; ++i) {
                tf[i] = to_mont_h(static_cast<uint32_t>(u), p);
                ti[i] = to_mont_h(static_cast<uint32_t>(v), p);
                u = (u * p1) % p; v = (v * ip1) % p;
            }
            psi.p[k] = up_u32(tf);
            invpsi.p[k] = up_u32(ti);
            const uint32_t inv_l = to_mont_h(pow_mod_h(static_cast<uint32_t>(len), p - 2ull, p), p);
            sc.s[k] = make_uint2(inv_l, shoup_h(inv_l, p));
        }

        // Outer stages (from log_len down to tile_log)
        int st = log_len;
        const bool pref16 = ((st - tile_log) % 3) != 0;
        auto add_st = [&](int radix, int shift) {
            Stage sp; sp.radix = radix; sp.unit_log = st - shift; sp.groups = len / radix;
            const int slen = 1 << st, unit = 1 << sp.unit_log;
            for (int k = 0; k < mods; ++k) {
                const uint32_t p = Ps[k], g = Gs[k];
                uint32_t wf = pow_mod_h(g, (p - 1ull) / slen, p);
                uint32_t wi = pow_mod_h(wf, p - 2ull, p);
                std::vector<uint32_t> tf(unit), ti(unit);
                uint64_t cf = 1, ci = 1;
                for (int j = 0; j < unit; ++j) {
                    tf[j] = to_mont_h(static_cast<uint32_t>(cf), p);
                    ti[j] = to_mont_h(static_cast<uint32_t>(ci), p);
                    cf = (cf * wf) % p; ci = (ci * wi) % p;
                }
                sp.wf.p[k] = up_u32(tf);
                sp.wi.p[k] = up_u32(ti);
            }
            stages.push_back(sp);
            st -= shift;
        };
        if (pref16) while (st - 4 >= tile_log) add_st(16, 4);
        while (st - 3 >= tile_log) add_st(8, 3);
        while (st - 2 >= tile_log) add_st(4, 2);
        while (st - 1 >= tile_log) add_st(2, 1);

        // Tile uint2 Harvey-Shoup tables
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
        const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
        for (int k = 0; k < mods; ++k) {
            tf_hi.p[k] = up_u2(make_tw2(u_hi, Ps[k], Gs[k], false));
            tf_lo.p[k] = up_u2(make_tw2(u_lo, Ps[k], Gs[k], false));
            ti_lo.p[k] = up_u2(make_tw2(u_lo, Ps[k], Gs[k], true));
            ti_hi.p[k] = up_u2(make_tw2(u_hi, Ps[k], Gs[k], true));
        }
        enabled = true;
    }

    void launch_negacyclic_square(uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3, cudaStream_t stream) const {
        PlanePtrs r{{r0, r1, r2, r3}};
        const int th = 256;
        auto gx = [th](int w) { return std::max(1, (w + th - 1) / th); };
        if (stages.empty()) {
            const dim3 gr(len >> tile_log, mod_count);
            if (tile_log == 11) gfps_tile2048_sq_kernel<true><<<gr, 128, 0, stream>>>(r, psi, invpsi, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            else                gfps_tile4096_sq_kernel<true><<<gr, 256, 0, stream>>>(r, psi, invpsi, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            return;
        }
        for (size_t i = 0; i < stages.size(); ++i) {
            const auto& sp = stages[i];
            const dim3 gr(gx(sp.groups), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dif_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dif_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dif_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
                else gfps_outer_dif_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wf, psi, sp.unit_log, sp.groups);
            }
        }
        {
            const dim3 gr(len >> tile_log, mod_count);
            if (tile_log == 11) gfps_tile2048_sq_kernel<false><<<gr, 128, 0, stream>>>(r, psi, invpsi, tf_hi, tf_lo, ti_lo, ti_hi, sc);
            else                gfps_tile4096_sq_kernel<false><<<gr, 256, 0, stream>>>(r, psi, invpsi, tf_hi, tf_lo, ti_lo, ti_hi, sc);
        }
        for (int i = static_cast<int>(stages.size()) - 1; i >= 0; --i) {
            const auto& sp = stages[i];
            const dim3 gr(gx(sp.groups), mod_count);
            if (i == 0) {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, true><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, true><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, true><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, true><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
            } else {
                if (sp.radix == 16) gfps_outer_dit_kernel<16, false><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else if (sp.radix == 8) gfps_outer_dit_kernel<8, false><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else if (sp.radix == 4) gfps_outer_dit_kernel<4, false><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
                else gfps_outer_dit_kernel<2, false><<<gr, th, 0, stream>>>(r, sp.wi, invpsi, sp.unit_log, sp.groups);
            }
        }
    }
};

} // namespace gfps_fast
