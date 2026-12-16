// SPDX-License-Identifier: GPL-2.0-or-later
// Shared 2.5-Convolution Half-Length Redundant Montgomery REDC + Hybrid Mixed-Radix NTT Engine
// Primes: P0=943718401 (g=7), P1=975175681 (g=17), inv(P0) mod P1 = 31, P0*P1 = 9.203e17
#pragma once
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fast_redc {
using boost::multiprecision::cpp_int;

inline void ck(cudaError_t e, const char* where = "CUDA") {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

// Fast CPU 2-prime NTT multiply for large candidate construction (>4096 bits)
inline cpp_int fast_mul_cpu(const cpp_int& a, const cpp_int& b) {
    if (a == 0 || b == 0) return 0;
    const unsigned ba = boost::multiprecision::msb(a < 0 ? cpp_int(-a) : a) + 1;
    const unsigned bb = boost::multiprecision::msb(b < 0 ? cpp_int(-b) : b) + 1;
    if (ba < 4096 || bb < 4096) return a * b;
    const bool neg = (a < 0) ^ (b < 0);
    const bool sq = (&a == &b);
    std::vector<uint16_t> la, lb;
    export_bits(a < 0 ? cpp_int(-a) : a, std::back_inserter(la), 16, false);
    if (!sq) export_bits(b < 0 ? cpp_int(-b) : b, std::back_inserter(lb), 16, false);
    const size_t na = la.size(), nb = sq ? na : lb.size();
    if (std::min(na, nb) > 4000000) return a * b;
    size_t L = 1; while (L < na + nb) L <<= 1;
    if (L > (1u << 22)) return a * b;
    auto pm = [](uint32_t x, uint64_t e, uint32_t p) {
        uint64_t r = 1, v = x % p;
        while (e) { if (e & 1) r = (r * v) % p; v = (v * v) % p; e >>= 1; }
        return static_cast<uint32_t>(r);
    };
    auto ntt = [&](std::vector<uint32_t>& v, bool inv, uint32_t p, uint32_t g) {
        const size_t n = v.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) std::swap(v[i], v[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            uint32_t wl = pm(g, (p - 1ull) / len, p);
            if (inv) wl = pm(wl, p - 2ull, p);
            const size_t half = len >> 1;
            std::vector<uint32_t> ws(half); uint64_t cur = 1;
            for (size_t j = 0; j < half; ++j) { ws[j] = static_cast<uint32_t>(cur); cur = (cur * wl) % p; }
            for (size_t i = 0; i < n; i += len) for (size_t j = 0; j < half; ++j) {
                uint32_t u = v[i + j], w = static_cast<uint32_t>((static_cast<uint64_t>(v[i + j + half]) * ws[j]) % p);
                uint32_t s = u + w; if (s >= p) s -= p;
                uint32_t d = (u >= w) ? (u - w) : (u + p - w);
                v[i + j] = s; v[i + j + half] = d;
            }
        }
        if (inv) {
            const uint32_t inv_n = pm(static_cast<uint32_t>(n), p - 2ull, p);
            for (auto& x : v) x = static_cast<uint32_t>((static_cast<uint64_t>(x) * inv_n) % p);
        }
    };
    constexpr uint32_t P0 = 880803841u, G0 = 26u, P1 = 943718401u, G1 = 7u;
    std::vector<uint32_t> a0(L, 0), a1(L, 0);
    for (size_t i = 0; i < na; ++i) a0[i] = a1[i] = la[i];
    ntt(a0, false, P0, G0); ntt(a1, false, P1, G1);
    if (sq) {
        for (size_t i = 0; i < L; ++i) {
            a0[i] = static_cast<uint32_t>((static_cast<uint64_t>(a0[i]) * a0[i]) % P0);
            a1[i] = static_cast<uint32_t>((static_cast<uint64_t>(a1[i]) * a1[i]) % P1);
        }
    } else {
        std::vector<uint32_t> b0(L, 0), b1(L, 0);
        for (size_t i = 0; i < nb; ++i) b0[i] = b1[i] = lb[i];
        ntt(b0, false, P0, G0); ntt(b1, false, P1, G1);
        for (size_t i = 0; i < L; ++i) {
            a0[i] = static_cast<uint32_t>((static_cast<uint64_t>(a0[i]) * b0[i]) % P0);
            a1[i] = static_cast<uint32_t>((static_cast<uint64_t>(a1[i]) * b1[i]) % P1);
        }
    }
    ntt(a0, true, P0, G0); ntt(a1, true, P1, G1);
    const size_t out_n = na + nb;
    std::vector<uint16_t> out(out_n + 4, 0);
    uint64_t carry = 0;
    for (size_t i = 0; i < out_n; ++i) {
        uint32_t x0 = a0[i], x1 = a1[i], diff = (x1 >= x0) ? (x1 - x0) : (x1 + P1 - x0);
        uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(diff) * 15ull) % P1);
        uint64_t c = static_cast<uint64_t>(x0) + static_cast<uint64_t>(P0) * t;
        uint64_t lo = (c & 0xFFFFull) + (carry & 0xFFFFull);
        out[i] = static_cast<uint16_t>(lo & 0xFFFFull);
        carry = (c >> 16) + (carry >> 16) + (lo >> 16);
    }
    size_t pos = out_n;
    while (carry) { out[pos++] = static_cast<uint16_t>(carry & 0xFFFFull); carry >>= 16; }
    while (pos > 1 && out[pos - 1] == 0) --pos;
    cpp_int r = 0;
    import_bits(r, out.begin(), out.begin() + static_cast<std::ptrdiff_t>(pos), 16, false);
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

static constexpr uint32_t kP0 = 943718401u;   // 15 * 15 * 2^22 + 1, g = 7
static constexpr uint32_t kP1 = 975175681u;   // 31 * 15 * 2^21 + 1, g = 17
static constexpr uint32_t kG0 = 7u;
static constexpr uint32_t kG1 = 17u;
static constexpr uint64_t kP0P1 = static_cast<uint64_t>(kP0) * static_cast<uint64_t>(kP1);

template<int Plane> struct PrimeTraits;

template<> struct PrimeTraits<0> {
    static constexpr uint32_t P = 943718401u;
    static constexpr uint32_t NPRIME = 943718399u;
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
};

template<> struct PrimeTraits<1> {
    static constexpr uint32_t P = 975175681u;
    static constexpr uint32_t NPRIME = 975175679u;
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
};

template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul(uint32_t a, uint32_t w, uint32_t ws) {
    return a * w - __umulhi(a, ws) * P;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t shoup_mul2(uint32_t a, uint2 tw) {
    return shoup_mul<P>(a, tw.x, tw.y);
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    uint32_t u = hi + mp_hi + static_cast<uint32_t>(lo != 0u);
    if (u >= P) u -= P;
    return u;
}
template<uint32_t P, uint32_t NPRIME>
__device__ __forceinline__ uint32_t mont_mul_lazy(uint32_t a, uint32_t b) {
    const uint32_t lo = a * b, hi = __umulhi(a, b);
    const uint32_t m = lo * NPRIME, mp_hi = __umulhi(m, P);
    return hi + mp_hi + static_cast<uint32_t>(lo != 0u);
}
template<uint32_t P>
__device__ __forceinline__ uint32_t add2p(uint32_t a, uint32_t b) {
    uint32_t s = a + b; if (s >= 2u * P) s -= 2u * P; return s;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub2p(uint32_t a, uint32_t b) {
    uint32_t d = a + 2u * P - b; if (d >= 2u * P) d -= 2u * P; return d;
}
template<uint32_t P>
__device__ __forceinline__ uint32_t sub4p(uint32_t a, uint32_t b) {
    return a + 2u * P - b;
}

template<typename Tr>
__device__ __forceinline__ void dft8_dif_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[4]), t4 = sub2p<P>(x[0], x[4]);
    uint32_t t1 = add2p<P>(x[1], x[5]), t5 = shoup_mul<P>(sub4p<P>(x[1], x[5]), Tr::W8_1, Tr::W8_1_S);
    uint32_t t2 = add2p<P>(x[2], x[6]), t6 = shoup_mul<P>(sub4p<P>(x[2], x[6]), Tr::W4,   Tr::W4_S);
    uint32_t t3 = add2p<P>(x[3], x[7]), t7 = shoup_mul<P>(sub4p<P>(x[3], x[7]), Tr::W8_3, Tr::W8_3_S);
    uint32_t u0 = add2p<P>(t0, t2), u2 = sub2p<P>(t0, t2);
    uint32_t u1 = add2p<P>(t1, t3), u3 = shoup_mul<P>(sub4p<P>(t1, t3), Tr::W4, Tr::W4_S);
    uint32_t u4 = add2p<P>(t4, t6), u6 = sub2p<P>(t4, t6);
    uint32_t u5 = add2p<P>(t5, t7), u7 = shoup_mul<P>(sub4p<P>(t5, t7), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(u0, u1); x[1] = sub2p<P>(u0, u1);
    x[2] = add2p<P>(u2, u3); x[3] = sub2p<P>(u2, u3);
    x[4] = add2p<P>(u4, u5); x[5] = sub2p<P>(u4, u5);
    x[6] = add2p<P>(u6, u7); x[7] = sub2p<P>(u6, u7);
}

template<typename Tr>
__device__ __forceinline__ void dft8_dit_const(uint32_t x[8]) {
    constexpr uint32_t P = Tr::P;
    uint32_t u0 = add2p<P>(x[0], x[1]), u1 = sub2p<P>(x[0], x[1]);
    uint32_t u2 = add2p<P>(x[2], x[3]), u3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    uint32_t u4 = add2p<P>(x[4], x[5]), u5 = sub2p<P>(x[4], x[5]);
    uint32_t u6 = add2p<P>(x[6], x[7]), u7 = shoup_mul<P>(sub4p<P>(x[6], x[7]), Tr::W4I, Tr::W4I_S);
    uint32_t t0 = add2p<P>(u0, u2), t2 = sub2p<P>(u0, u2);
    uint32_t t1 = add2p<P>(u1, u3), t3 = sub2p<P>(u1, u3);
    uint32_t t4 = add2p<P>(u4, u6), t6 = shoup_mul<P>(sub4p<P>(u4, u6), Tr::W4I, Tr::W4I_S);
    uint32_t t5 = shoup_mul<P>(add2p<P>(u5, u7), Tr::W8I_1, Tr::W8I_1_S);
    uint32_t t7 = shoup_mul<P>(sub4p<P>(u5, u7), Tr::W8I_3, Tr::W8I_3_S);
    x[0] = add2p<P>(t0, t4); x[4] = sub2p<P>(t0, t4);
    x[1] = add2p<P>(t1, t5); x[5] = sub2p<P>(t1, t5);
    x[2] = add2p<P>(t2, t6); x[6] = sub2p<P>(t2, t6);
    x[3] = add2p<P>(t3, t7); x[7] = sub2p<P>(t3, t7);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dif_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    uint32_t a0 = add2p<P>(x[0], x[8]),  a8  = sub2p<P>(x[0], x[8]);
    uint32_t a1 = add2p<P>(x[1], x[9]),  a9  = shoup_mul<P>(sub4p<P>(x[1], x[9]),  Tr::W16_1, Tr::W16_1_S);
    uint32_t a2 = add2p<P>(x[2], x[10]), a10 = shoup_mul<P>(sub4p<P>(x[2], x[10]), Tr::W8_1,  Tr::W8_1_S);
    uint32_t a3 = add2p<P>(x[3], x[11]), a11 = shoup_mul<P>(sub4p<P>(x[3], x[11]), Tr::W16_3, Tr::W16_3_S);
    uint32_t a4 = add2p<P>(x[4], x[12]), a12 = shoup_mul<P>(sub4p<P>(x[4], x[12]), Tr::W4,    Tr::W4_S);
    uint32_t a5 = add2p<P>(x[5], x[13]), a13 = shoup_mul<P>(sub4p<P>(x[5], x[13]), Tr::W16_5, Tr::W16_5_S);
    uint32_t a6 = add2p<P>(x[6], x[14]), a14 = shoup_mul<P>(sub4p<P>(x[6], x[14]), Tr::W8_3,  Tr::W8_3_S);
    uint32_t a7 = add2p<P>(x[7], x[15]), a15 = shoup_mul<P>(sub4p<P>(x[7], x[15]), Tr::W16_7, Tr::W16_7_S);
    x[0]=a0; x[1]=a1; x[2]=a2; x[3]=a3; x[4]=a4; x[5]=a5; x[6]=a6; x[7]=a7;
    x[8]=a8; x[9]=a9; x[10]=a10; x[11]=a11; x[12]=a12; x[13]=a13; x[14]=a14; x[15]=a15;
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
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
    dft8_dif_const<Tr>(x);
    dft8_dif_const<Tr>(x + 8);
}

template<typename Tr>
__device__ __forceinline__ void dft16_dit_const(uint32_t x[16]) {
    constexpr uint32_t P = Tr::P;
    dft8_dit_const<Tr>(x);
    dft8_dit_const<Tr>(x + 8);
    uint32_t b8  = x[8];
    uint32_t b9  = shoup_mul<P>(x[9],  Tr::W16I_1, Tr::W16I_1_S);
    uint32_t b10 = shoup_mul<P>(x[10], Tr::W8I_1,  Tr::W8I_1_S);
    uint32_t b11 = shoup_mul<P>(x[11], Tr::W16I_3, Tr::W16I_3_S);
    uint32_t b12 = shoup_mul<P>(x[12], Tr::W4I,    Tr::W4I_S);
    uint32_t b13 = shoup_mul<P>(x[13], Tr::W16I_5, Tr::W16I_5_S);
    uint32_t b14 = shoup_mul<P>(x[14], Tr::W8I_3,  Tr::W8I_3_S);
    uint32_t b15 = shoup_mul<P>(x[15], Tr::W16I_7, Tr::W16I_7_S);
    uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3];
    uint32_t a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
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
__device__ __forceinline__ void dft4_dif_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[2]), t2 = sub2p<P>(x[0], x[2]);
    uint32_t t1 = add2p<P>(x[1], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[1], x[3]), Tr::W4, Tr::W4_S);
    x[0] = add2p<P>(t0, t1); x[1] = sub2p<P>(t0, t1);
    x[2] = add2p<P>(t2, t3); x[3] = sub2p<P>(t2, t3);
}

template<typename Tr>
__device__ __forceinline__ void dft4_dit_const(uint32_t x[4]) {
    constexpr uint32_t P = Tr::P;
    uint32_t t0 = add2p<P>(x[0], x[1]), t1 = sub2p<P>(x[0], x[1]);
    uint32_t t2 = add2p<P>(x[2], x[3]), t3 = shoup_mul<P>(sub4p<P>(x[2], x[3]), Tr::W4I, Tr::W4I_S);
    x[0] = add2p<P>(t0, t2); x[2] = sub2p<P>(t0, t2);
    x[1] = add2p<P>(t1, t3); x[3] = sub2p<P>(t1, t3);
}

template<typename Tr>
__device__ __forceinline__ void apply_r16_twiddles_1root(uint32_t x[16], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    x[8] = mont_mul_lazy<P, NP>(x[8], w1); x[4] = mont_mul_lazy<P, NP>(x[4], w2);
    x[12] = mont_mul_lazy<P, NP>(x[12], w3); x[2] = mont_mul_lazy<P, NP>(x[2], w4);
    uint32_t a = mont_mul<P, NP>(w4, w1), b = mont_mul<P, NP>(w4, w2), c = mont_mul<P, NP>(w4, w3);
    const uint32_t w8 = mont_mul<P, NP>(w4, w4);
    x[10] = mont_mul_lazy<P, NP>(x[10], a); x[6] = mont_mul_lazy<P, NP>(x[6], b);
    x[14] = mont_mul_lazy<P, NP>(x[14], c); x[1] = mont_mul_lazy<P, NP>(x[1], w8);
    a = mont_mul<P, NP>(w8, w1); b = mont_mul<P, NP>(w8, w2); c = mont_mul<P, NP>(w8, w3);
    const uint32_t w12 = mont_mul<P, NP>(w8, w4);
    x[9] = mont_mul_lazy<P, NP>(x[9], a); x[5] = mont_mul_lazy<P, NP>(x[5], b);
    x[13] = mont_mul_lazy<P, NP>(x[13], c); x[3] = mont_mul_lazy<P, NP>(x[3], w12);
    a = mont_mul<P, NP>(w12, w1); b = mont_mul<P, NP>(w12, w2); c = mont_mul<P, NP>(w12, w3);
    x[11] = mont_mul_lazy<P, NP>(x[11], a); x[7] = mont_mul_lazy<P, NP>(x[7], b);
    x[15] = mont_mul_lazy<P, NP>(x[15], c);
}

template<typename Tr>
__device__ __forceinline__ void apply_r8_twiddles_1root(uint32_t x[8], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    x[4] = mont_mul_lazy<P, NP>(x[4], w1); x[2] = mont_mul_lazy<P, NP>(x[2], w2);
    x[6] = mont_mul_lazy<P, NP>(x[6], w3); x[1] = mont_mul_lazy<P, NP>(x[1], w4);
    x[5] = mont_mul_lazy<P, NP>(x[5], mont_mul<P, NP>(w4, w1));
    x[3] = mont_mul_lazy<P, NP>(x[3], mont_mul<P, NP>(w4, w2));
    x[7] = mont_mul_lazy<P, NP>(x[7], mont_mul<P, NP>(w4, w3));
}

template<typename Tr>
__device__ __forceinline__ void apply_r4_twiddles_1root(uint32_t x[4], uint32_t w1) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const uint32_t w2 = mont_mul<P, NP>(w1, w1), w3 = mont_mul<P, NP>(w2, w1);
    x[2] = mont_mul_lazy<P, NP>(x[2], w1); x[1] = mont_mul_lazy<P, NP>(x[1], w2);
    x[3] = mont_mul_lazy<P, NP>(x[3], w3);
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

// InputMode: 0 = in-place r[], 1 = u32_in[0..active-1] with upper half zero, 2 = u32_in[0..len-1] full!
template<typename Tr, int InputMode>
__device__ __forceinline__ void radix3_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ w_tab, int n2, int active) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n2) return;
    uint32_t x0, x1, x2;
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + n2]; x2 = u32_in[j + 2 * n2];
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2];
    }
    uint32_t y0, y1, y2;
    dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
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
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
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
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + U < active) ? u32_in[j + U] : 0u;
        x2 = (j + 2 * U < active) ? u32_in[j + 2 * U] : 0u;
        x3 = 0u; x4 = 0u; x5 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + U]; x2 = u32_in[j + 2 * U];
        x3 = u32_in[j + 3 * U]; x4 = u32_in[j + 4 * U]; x5 = u32_in[j + 5 * U];
    } else {
        x0 = r[j]; x1 = r[j + U]; x2 = r[j + 2 * U];
        x3 = r[j + 3 * U]; x4 = r[j + 4 * U]; x5 = r[j + 5 * U];
    }
    uint32_t a0, a1, a2, b0, b1, b2;
    dft3_fwd_apply<Tr>(x0, x2, x4, a0, a1, a2);
    dft3_fwd_apply<Tr>(x1, x3, x5, b0, b1, b2);
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_mul<P, NP>(wb1, wb1);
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
    const uint32_t wa1 = __ldg(&w_tab[j]), wa2 = mont_mul<P, NP>(wa1, wa1);
    const uint32_t w2s = mont_mul<P, NP>(wa2, wa1);
    const uint32_t wb1 = __ldg(&w_tab[j + U]), wb2 = mont_mul<P, NP>(wb1, wb1);
    const uint32_t u0 = r[j],         v0 = mont_mul_lazy<P, NP>(r[j + U],     w2s);
    const uint32_t u1 = r[j + 2 * U], v1 = mont_mul_lazy<P, NP>(r[j + 3 * U], w2s);
    const uint32_t u2 = r[j + 4 * U], v2 = mont_mul_lazy<P, NP>(r[j + 5 * U], w2s);
    uint32_t a0 = add2p<P>(u0, v0), b0 = sub2p<P>(u0, v0);
    uint32_t a1 = mont_mul_lazy<P, NP>(add2p<P>(u1, v1), wa1), b1 = mont_mul_lazy<P, NP>(sub2p<P>(u1, v1), wb1);
    uint32_t a2 = mont_mul_lazy<P, NP>(add2p<P>(u2, v2), wa2), b2 = mont_mul_lazy<P, NP>(sub2p<P>(u2, v2), wb2);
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
    if constexpr (InputMode == 1) {
        x0 = (j < active) ? u32_in[j] : 0u;
        x1 = (j + n2 < active) ? u32_in[j + n2] : 0u;
        x2 = (j + 2 * n2 < active) ? u32_in[j + 2 * n2] : 0u;
        x3 = 0u; x4 = 0u;
    } else if constexpr (InputMode == 2) {
        x0 = u32_in[j]; x1 = u32_in[j + n2]; x2 = u32_in[j + 2 * n2];
        x3 = u32_in[j + 3 * n2]; x4 = u32_in[j + 4 * n2];
    } else {
        x0 = r[j]; x1 = r[j + n2]; x2 = r[j + 2 * n2]; x3 = r[j + 3 * n2]; x4 = r[j + 4 * n2];
    }
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x1, x4), t4 = sub4p<P>(x2, x3);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    r[j] = y0;
    r[j + n2]     = mont_mul_lazy<P, NP>(add2p<P>(p1, s1), w1);
    r[j + 2 * n2] = mont_mul_lazy<P, NP>(add2p<P>(p2, s2), w2);
    r[j + 3 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p2, s2), w3);
    r[j + 4 * n2] = mont_mul_lazy<P, NP>(sub2p<P>(p1, s1), w4);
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
    const uint32_t w1 = __ldg(&w_tab[j]), w2 = mont_mul<P, NP>(w1, w1);
    const uint32_t w3 = mont_mul<P, NP>(w2, w1), w4 = mont_mul<P, NP>(w2, w2);
    const uint32_t x0 = r[j];
    const uint32_t x1 = mont_mul_lazy<P, NP>(r[j + n2], w1), x2 = mont_mul_lazy<P, NP>(r[j + 2 * n2], w2);
    const uint32_t x3 = mont_mul_lazy<P, NP>(r[j + 3 * n2], w3), x4 = mont_mul_lazy<P, NP>(r[j + 4 * n2], w4);
    const uint32_t t1 = add2p<P>(x1, x4), t2 = add2p<P>(x2, x3);
    const uint32_t t3 = sub4p<P>(x4, x1), t4 = sub4p<P>(x3, x2);
    const uint32_t y0 = add2p<P>(x0, add2p<P>(t1, t2));
    const uint32_t m1 = add2p<P>(x0, shoup_mul<P>(t1 + t2, Tr::C5_M1, Tr::C5_M1_S));
    const uint32_t m2 = shoup_mul<P>(sub4p<P>(t1, t2), Tr::C5_M2, Tr::C5_M2_S);
    const uint32_t s1 = add2p<P>(shoup_mul<P>(t3, Tr::C5_A, Tr::C5_A_S), shoup_mul<P>(t4, Tr::C5_B, Tr::C5_B_S));
    const uint32_t s2 = sub2p<P>(shoup_mul<P>(t3, Tr::C5_B, Tr::C5_B_S), shoup_mul<P>(t4, Tr::C5_A, Tr::C5_A_S));
    const uint32_t p1 = add2p<P>(m1, m2), p2 = sub2p<P>(m1, m2);
    r[j] = y0; r[j + n2] = add2p<P>(p1, s1); r[j + 2 * n2] = add2p<P>(p2, s2);
    r[j + 3 * n2] = sub2p<P>(p2, s2); r[j + 4 * n2] = sub2p<P>(p1, s1);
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
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int p = pos + t * unit; x[t] = (p < active) ? u32_in[p] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[pos + t * unit];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = a[pos + t * unit];
        dft16_dif_const<Tr>(x);
    }
    apply_r16_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 16; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 4) void ntt_radix16_dif_kernel(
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

__global__ __launch_bounds__(256, 4) void ntt_radix16_dit_kernel(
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
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { const int p = pos + t * unit; x[t] = (p < active) ? u32_in[p] : 0u; }
        x[4] = x[5] = x[6] = x[7] = 0u;
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = u32_in[pos + t * unit];
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) x[t] = a[pos + t * unit];
    }
    dft8_dif_const<Tr>(x);
    apply_r8_twiddles_1root<Tr>(x, __ldg(&w_tab[j]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[pos + t * unit] = x[t];
}

template<int InputMode>
__global__ __launch_bounds__(256, 6) void ntt_radix8_dif_kernel(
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

__global__ __launch_bounds__(256, 6) void ntt_radix8_dit_kernel(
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
    if constexpr (InputMode == 1) {
        x[0] = (pos < active) ? u32_in[pos] : 0u;
        x[1] = (pos + unit < active) ? u32_in[pos + unit] : 0u;
        x[2] = x[3] = 0u;
    } else if constexpr (InputMode == 2) {
        x[0] = u32_in[pos]; x[1] = u32_in[pos + unit]; x[2] = u32_in[pos + 2 * unit]; x[3] = u32_in[pos + 3 * unit];
    } else {
        x[0] = a[pos]; x[1] = a[pos + unit]; x[2] = a[pos + 2 * unit]; x[3] = a[pos + 3 * unit];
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
    if constexpr (InputMode == 1) {
        const uint32_t u = (pos < active) ? u32_in[pos] : 0u;
        a[pos] = u; a[pos + unit] = mont_mul_lazy<P, NP>(u, w);
    } else if constexpr (InputMode == 2) {
        const uint32_t u = u32_in[pos], v = u32_in[pos + unit];
        a[pos] = add2p<P>(u, v); a[pos + unit] = mont_mul_lazy<P, NP>(sub2p<P>(u, v), w);
    } else {
        const uint32_t u = a[pos], v = a[pos + unit];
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

// ==================== FUSED SHARED-MEMORY TILE KERNELS ====================

// ==================== 3-PASS FUSED MIXED-RADIX TOP-GROUP NTT (C = 32, ZERO-PAD, 1-ROOT MONT) ====================
template<typename Tr>
__device__ __forceinline__ void dft2_const(uint32_t x[2]) {
    constexpr uint32_t P = Tr::P;
    const uint32_t u = x[0], v = x[1];
    x[0] = add2p<P>(u, v); x[1] = sub2p<P>(u, v);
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

__device__ __forceinline__ int bitrev4_fast(int v) {
    return ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
}

// Multiply x[0..15] at slots rho = 16*tt + i by w1^ntt_freq(rho, 2^G) using 1 uint32 load w1 = col_w1[col]!
template<typename Tr, int G>
__device__ __forceinline__ void apply_top_col_tw_1root(uint32_t x[16], uint32_t w1, int tt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int RL = 1 << (G - 4);
    constexpr int N_SUB = 16 / RL;
    if constexpr (G == 4) {
        apply_r16_twiddles_1root<Tr>(x, w1);
        return;
    }
    const uint32_t w2  = mont_mul<P, NP>(w1, w1);
    const uint32_t w4  = mont_mul<P, NP>(w2, w2);
    const uint32_t w8  = mont_mul<P, NP>(w4, w4);
    const uint32_t w16 = mont_mul<P, NP>(w8, w8);
    // R_mont = 2^32 mod P = (-P) % P? No: 2^32 mod P = (uint32_t)((1ull<<32)%P)
    constexpr uint32_t R_MONT = static_cast<uint32_t>((1ull << 32) % P);
    const int f0 = bitrev4_fast(tt * N_SUB);
    uint32_t b0 = R_MONT;
    if (f0 & 1) b0 = mont_mul<P, NP>(b0, w1);
    if (f0 & 2) b0 = mont_mul<P, NP>(b0, w2);
    if (f0 & 4) b0 = mont_mul<P, NP>(b0, w4);
    if (f0 & 8) b0 = mont_mul<P, NP>(b0, w8);

    if constexpr (G == 8) {
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t s1 = mont_mul<P, NP>(b0, u1), s2 = mont_mul<P, NP>(b0, u2), s3 = mont_mul<P, NP>(b0, u3);
        x[0]  = mont_mul_lazy<P, NP>(x[0],  b0); x[8]  = mont_mul_lazy<P, NP>(x[8],  s1);
        x[4]  = mont_mul_lazy<P, NP>(x[4],  s2); x[12] = mont_mul_lazy<P, NP>(x[12], s3);
        x[2]  = mont_mul_lazy<P, NP>(x[2],  mont_mul<P, NP>(b0, u4));
        x[10] = mont_mul_lazy<P, NP>(x[10], mont_mul<P, NP>(s1, u4));
        x[6]  = mont_mul_lazy<P, NP>(x[6],  mont_mul<P, NP>(s2, u4));
        x[14] = mont_mul_lazy<P, NP>(x[14], mont_mul<P, NP>(s3, u4));
        const uint32_t u8 = mont_mul<P, NP>(u4, u4);
        x[1]  = mont_mul_lazy<P, NP>(x[1],  mont_mul<P, NP>(b0, u8));
        x[9]  = mont_mul_lazy<P, NP>(x[9],  mont_mul<P, NP>(s1, u8));
        x[5]  = mont_mul_lazy<P, NP>(x[5],  mont_mul<P, NP>(s2, u8));
        x[13] = mont_mul_lazy<P, NP>(x[13], mont_mul<P, NP>(s3, u8));
        const uint32_t u12 = mont_mul<P, NP>(u8, u4);
        x[3]  = mont_mul_lazy<P, NP>(x[3],  mont_mul<P, NP>(b0, u12));
        x[11] = mont_mul_lazy<P, NP>(x[11], mont_mul<P, NP>(s1, u12));
        x[7]  = mont_mul_lazy<P, NP>(x[7],  mont_mul<P, NP>(s2, u12));
        x[15] = mont_mul_lazy<P, NP>(x[15], mont_mul<P, NP>(s3, u12));
    } else if constexpr (G == 7) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1), u4 = mont_mul<P, NP>(u2, u2);
        const uint32_t bs[2] = {b0, b1};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t s = bs[k];
            const uint32_t s1 = mont_mul<P, NP>(s, u1), s2 = mont_mul<P, NP>(s, u2), s3 = mont_mul<P, NP>(s, u3);
            x[8*k+0] = mont_mul_lazy<P, NP>(x[8*k+0], s);  x[8*k+4] = mont_mul_lazy<P, NP>(x[8*k+4], s1);
            x[8*k+2] = mont_mul_lazy<P, NP>(x[8*k+2], s2); x[8*k+6] = mont_mul_lazy<P, NP>(x[8*k+6], s3);
            x[8*k+1] = mont_mul_lazy<P, NP>(x[8*k+1], mont_mul<P, NP>(s,  u4));
            x[8*k+5] = mont_mul_lazy<P, NP>(x[8*k+5], mont_mul<P, NP>(s1, u4));
            x[8*k+3] = mont_mul_lazy<P, NP>(x[8*k+3], mont_mul<P, NP>(s2, u4));
            x[8*k+7] = mont_mul_lazy<P, NP>(x[8*k+7], mont_mul<P, NP>(s3, u4));
        }
    } else if constexpr (G == 6) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t u1 = w16, u2 = mont_mul<P, NP>(u1, u1), u3 = mont_mul<P, NP>(u2, u1);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bk = bs[k];
            x[4*k+0] = mont_mul_lazy<P, NP>(x[4*k+0], bk);
            x[4*k+2] = mont_mul_lazy<P, NP>(x[4*k+2], mont_mul<P, NP>(bk, u1));
            x[4*k+1] = mont_mul_lazy<P, NP>(x[4*k+1], mont_mul<P, NP>(bk, u2));
            x[4*k+3] = mont_mul_lazy<P, NP>(x[4*k+3], mont_mul<P, NP>(bk, u3));
        }
    } else if constexpr (G == 5) {
        const uint32_t b1 = mont_mul<P, NP>(b0, w8);
        const uint32_t b2 = mont_mul<P, NP>(b0, w4);
        const uint32_t b3 = mont_mul<P, NP>(b1, w4);
        const uint32_t b4 = mont_mul<P, NP>(b0, w2);
        const uint32_t b5 = mont_mul<P, NP>(b1, w2);
        const uint32_t b6 = mont_mul<P, NP>(b2, w2);
        const uint32_t b7 = mont_mul<P, NP>(b3, w2);
        const uint32_t bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t bk = bs[k];
            x[2*k+0] = mont_mul_lazy<P, NP>(x[2*k+0], bk);
            x[2*k+1] = mont_mul_lazy<P, NP>(x[2*k+1], mont_mul<P, NP>(bk, w16));
        }
    }
}

template<typename Tr, int G, int R, int InputMode>
__device__ __forceinline__ void top_fused_dif_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_col, const uint32_t* __restrict__ rad_row,
    const uint2* __restrict__ tw_q, const uint32_t* __restrict__ col_w1,
    int tile_log, int active, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;

    if constexpr (R > 1) {
        const int c = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col = col_base + c;
        const uint32_t rc = __ldg(&rad_col[col]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_row[row]));
            if constexpr (R == 3) {
                uint32_t x0, x1, x2;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = 0u; // active <= len/2 = 1.5*pm < 2*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                }
                uint32_t y0, y1, y2;
                dft3_fwd_apply<Tr>(x0, x1, x2, y0, y1, y2);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
            } else {
                uint32_t x0, x1, x2, x3, x4;
                if constexpr (InputMode == 1) {
                    x0 = (j < active) ? u32_in[j] : 0u;
                    x1 = (j + pm < active) ? u32_in[j + pm] : 0u;
                    x2 = (j + 2 * pm < active) ? u32_in[j + 2 * pm] : 0u;
                    x3 = 0u; x4 = 0u; // active <= len/2 = 2.5*pm < 3*pm!
                } else if constexpr (InputMode == 2) {
                    x0 = u32_in[j]; x1 = u32_in[j + pm]; x2 = u32_in[j + 2 * pm];
                    x3 = u32_in[j + 3 * pm]; x4 = u32_in[j + 4 * pm];
                } else {
                    x0 = r[j]; x1 = r[j + pm]; x2 = r[j + 2 * pm];
                    x3 = r[j + 3 * pm]; x4 = r[j + 4 * pm];
                }
                uint32_t y0, y1, y2, y3, y4;
                dft5_fwd_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                smt[row * 32 + c] = y0;
                smt[SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y1, w1);
                smt[2 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y2, w2);
                smt[3 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y3, w3);
                smt[4 * SHW + row * 32 + c] = mont_mul_lazy<P, NP>(y4, w4);
            }
        }
        __syncthreads();
    }

    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        if constexpr (R > 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = sm_sl[i * 32 + c];
            dft16_dif_const<Tr>(x);
        } else if constexpr (InputMode == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = (i << tile_log) + col;
                x[i] = (idx < active) ? u32_in[idx] : 0u;
            }
            dft16_dif_const_halfzero<Tr>(x);
        } else if constexpr (InputMode == 2) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = u32_in[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = r[(i << tile_log) + col];
            dft16_dif_const<Tr>(x);
        }
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1[col]));
        #pragma unroll
        for (int i = 0; i < 16; ++i) r_sl[(i << tile_log) + col] = x[i];
        return;
    }

    // G in {5, 6, 7, 8}: Stage 0 (radix-16 down column) -> smem -> Stage 1 (radix-RL in registers)
    if constexpr (R > 1) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = sm_sl[(tt + k * RL) * 32 + c];
        dft16_dif_const<Tr>(x);
    } else if constexpr (InputMode == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = ((tt + k * RL) << tile_log) + col;
            x[k] = (idx < active) ? u32_in[idx] : 0u;
        }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = u32_in[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = r[((tt + k * RL) << tile_log) + col];
        dft16_dif_const<Tr>(x);
    }
    if constexpr (R > 1) __syncthreads(); // ensure all reads of sm_sl finished before overwrite
    sm_sl[tt * 32 + c] = x[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        sm_sl[(tt + k * RL) * 32 + c] = shoup_mul2<P>(x[k], __ldg(&tw_q[(k - 1) * RL + tt]));
    }
    __syncthreads();

    const int rbase = tt << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = sm_sl[(rbase + i) * 32 + c];
    if constexpr (RL == 16) {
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
    apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1[col]), tt);
    #pragma unroll
    for (int i = 0; i < 16; ++i) r_sl[((rbase + i) << tile_log) + col] = x[i];
}

template<typename Tr, int G, int R>
__device__ __forceinline__ void top_fused_dit_plane(
    uint32_t* __restrict__ r,
    const uint32_t* __restrict__ rad_coli, const uint32_t* __restrict__ rad_rowi,
    const uint2* __restrict__ tw_qi, const uint32_t* __restrict__ col_w1i,
    int tile_log, uint32_t* __restrict__ smt) {
    constexpr uint32_t P = Tr::P, NP = Tr::NPRIME;
    constexpr int Q = 1 << G, RL = Q >> 4, T1 = RL * 32, SHW = Q * 32;
    const int tid = threadIdx.x;
    const int col_base = blockIdx.x << 5;
    const int pm = Q << tile_log;
    const int sl = (R == 1) ? 0 : (tid / T1);
    const int t  = (R == 1) ? tid : (tid - sl * T1);
    const int c  = t & 31, tt = t >> 5;
    const int col = col_base + c;
    uint32_t* sm_sl = smt + sl * SHW;
    uint32_t* r_sl  = r + sl * pm;
    uint32_t x[16];

    if constexpr (G == 4) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[(i << tile_log) + col];
        apply_r16_twiddles_1root<Tr>(x, __ldg(&col_w1i[col]));
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[(i << tile_log) + col] = x[i];
            return;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm_sl[i * 32 + c] = x[i];
        }
    } else {
        const int rbase = tt << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = r_sl[((rbase + i) << tile_log) + col];
        apply_top_col_tw_1root<Tr, G>(x, __ldg(&col_w1i[col]), tt);
        if constexpr (RL == 16) {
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
        for (int i = 0; i < 16; ++i) sm_sl[(rbase + i) * 32 + c] = x[i];
        __syncthreads();

        x[0] = sm_sl[tt * 32 + c];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            x[k] = shoup_mul2<P>(sm_sl[(tt + k * RL) * 32 + c], __ldg(&tw_qi[(k - 1) * RL + tt]));
        }
        dft16_dit_const<Tr>(x);
        if constexpr (R == 1) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) r[((tt + k * RL) << tile_log) + col] = x[k];
            return;
        } else {
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm_sl[(tt + k * RL) * 32 + c] = x[k];
        }
    }

    if constexpr (R > 1) {
        __syncthreads();
        const int cc = tid & 31, wid = tid >> 5, nwarps = R * RL;
        const int col2 = col_base + cc;
        const uint32_t rc = __ldg(&rad_coli[col2]);
        for (int row = wid; row < Q; row += nwarps) {
            const int j = (row << tile_log) + col2;
            const uint32_t w1 = mont_mul<P, NP>(rc, __ldg(&rad_rowi[row]));
            if constexpr (R == 3) {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                uint32_t y0, y1, y2;
                dft3_inv_apply<Tr>(x0, x1, x2, y0, y1, y2);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2;
            } else {
                const uint32_t w2 = mont_mul<P, NP>(w1, w1);
                const uint32_t w3 = mont_mul<P, NP>(w2, w1);
                const uint32_t w4 = mont_mul<P, NP>(w2, w2);
                const uint32_t x0 = smt[row * 32 + cc];
                const uint32_t x1 = mont_mul_lazy<P, NP>(smt[SHW + row * 32 + cc], w1);
                const uint32_t x2 = mont_mul_lazy<P, NP>(smt[2 * SHW + row * 32 + cc], w2);
                const uint32_t x3 = mont_mul_lazy<P, NP>(smt[3 * SHW + row * 32 + cc], w3);
                const uint32_t x4 = mont_mul_lazy<P, NP>(smt[4 * SHW + row * 32 + cc], w4);
                uint32_t y0, y1, y2, y3, y4;
                dft5_inv_apply<Tr>(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4);
                r[j] = y0; r[j + pm] = y1; r[j + 2 * pm] = y2; r[j + 3 * pm] = y3; r[j + 4 * pm] = y4;
            }
        }
    }
}

template<int G, int R, int InputMode>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dif_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rc0, const uint32_t* __restrict__ rc1,
    const uint32_t* __restrict__ rr0, const uint32_t* __restrict__ rr1,
    const uint2* __restrict__ tq0, const uint2* __restrict__ tq1,
    const uint32_t* __restrict__ cw0, const uint32_t* __restrict__ cw1,
    int tile_log, int active) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dif_plane<PrimeTraits<0>, G, R, InputMode>(u32_in, r0, rc0, rr0, tq0, cw0, tile_log, active, smt);
    else                 top_fused_dif_plane<PrimeTraits<1>, G, R, InputMode>(u32_in, r1, rc1, rr1, tq1, cw1, tile_log, active, smt);
}

template<int G, int R>
__global__ __launch_bounds__((1 << (G - 4)) * 32 * R) void ntt_top_fused_dit_kernel(
    uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ rci0, const uint32_t* __restrict__ rci1,
    const uint32_t* __restrict__ rri0, const uint32_t* __restrict__ rri1,
    const uint2* __restrict__ tqi0, const uint2* __restrict__ tqi1,
    const uint32_t* __restrict__ cwi0, const uint32_t* __restrict__ cwi1,
    int tile_log) {
    __shared__ uint32_t smt[R * (1 << G) * 32];
    if (blockIdx.y == 0) top_fused_dit_plane<PrimeTraits<0>, G, R>(r0, rci0, rri0, tqi0, cwi0, tile_log, smt);
    else                 top_fused_dit_plane<PrimeTraits<1>, G, R>(r1, rci1, rri1, tqi1, cwi1, tile_log, smt);
}

__device__ __forceinline__ int smem_pad(int i) { return i + (i >> 5); }

template<typename Tr, int TileLog, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void small_tile_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd, const uint2* __restrict__ tw_inv,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    constexpr int TILE = 1 << TileLog, HALF = TILE >> 1;
    const int tid = threadIdx.x, base = blockIdx.x << TileLog;
    if constexpr (InputMode == 1) {
        const int i0 = base + tid, i1 = base + tid + HALF;
        s[smem_pad(tid)]        = (i0 < active) ? u32_in[i0] : 0u;
        s[smem_pad(tid + HALF)] = (i1 < active) ? u32_in[i1] : 0u;
    } else if constexpr (InputMode == 2) {
        s[smem_pad(tid)]        = u32_in[base + tid];
        s[smem_pad(tid + HALF)] = u32_in[base + tid + HALF];
    } else {
        s[smem_pad(tid)]        = r[base + tid];
        s[smem_pad(tid + HALF)] = r[base + tid + HALF];
    }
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
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(v0, shoup_mul2<P>(v0, scale_inv));
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(v1, shoup_mul2<P>(v1, scale_inv));
    } else {
        s[smem_pad(tid)]        = mont_mul<P, NPRIME>(s[smem_pad(tid)],        mul[base + tid]);
        s[smem_pad(tid + HALF)] = mont_mul<P, NPRIME>(s[smem_pad(tid + HALF)], mul[base + tid + HALF]);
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

template<typename Tr, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void tile2048_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_11, const uint2* __restrict__ tw_fwd_7,
    const uint2* __restrict__ tw_inv_7, const uint2* __restrict__ tw_inv_11,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 11;
    uint32_t x[16];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int idx = base + tid + (t << 7); x[t] = (idx < active) ? u32_in[idx] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[base + tid + (t << 7)];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 7)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 7))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_11[(t - 1) * 128 + tid]));
    __syncthreads();
    const int g7 = tid >> 3, j7 = tid & 7, pos7 = (g7 << 7) + j7;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos7 + (t << 3))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos7)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos7 + (t << 3))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_7[(t - 1) * 8 + j7]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft8_dif_const<Tr>(x); dft8_dif_const<Tr>(x + 8);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + cpos + t] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv)); }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + cpos + t]);
    }
    dft8_dit_const<Tr>(x); dft8_dit_const<Tr>(x + 8);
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

template<bool Square, bool DifOnly, int InputMode>
__global__ __launch_bounds__(128, 8) void ntt_tile2048_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_11_0, const uint2* __restrict__ tw_fwd_11_1,
    const uint2* __restrict__ tw_fwd_7_0,  const uint2* __restrict__ tw_fwd_7_1,
    const uint2* __restrict__ tw_inv_7_0,  const uint2* __restrict__ tw_inv_7_1,
    const uint2* __restrict__ tw_inv_11_0, const uint2* __restrict__ tw_inv_11_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[2048 + 64];
    if (blockIdx.y == 0) tile2048_plane<PrimeTraits<0>, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd_11_0, tw_fwd_7_0, tw_inv_7_0, tw_inv_11_0, scale_inv0, active, s);
    else                 tile2048_plane<PrimeTraits<1>, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd_11_1, tw_fwd_7_1, tw_inv_7_1, tw_inv_11_1, scale_inv1, active, s);
}

template<typename Tr, bool Square, bool DifOnly, int InputMode>
__device__ __forceinline__ void tile4096_plane(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r, const uint32_t* __restrict__ mul,
    const uint2* __restrict__ tw_fwd_12, const uint2* __restrict__ tw_fwd_8,
    const uint2* __restrict__ tw_inv_8, const uint2* __restrict__ tw_inv_12,
    uint2 scale_inv, int active, uint32_t* __restrict__ s) {
    constexpr uint32_t P = Tr::P, NPRIME = Tr::NPRIME;
    const int tid = threadIdx.x, base = blockIdx.x << 12;
    uint32_t x[16];
    if constexpr (InputMode == 1) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) { const int idx = base + tid + (t << 8); x[t] = (idx < active) ? u32_in[idx] : 0u; }
        dft16_dif_const_halfzero<Tr>(x);
    } else if constexpr (InputMode == 2) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = u32_in[base + tid + (t << 8)];
        dft16_dif_const<Tr>(x);
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = r[base + tid + (t << 8)];
        dft16_dif_const<Tr>(x);
    }
    s[smem_pad(tid)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(tid + (t << 8))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_12[(t - 1) * 256 + tid]));
    __syncthreads();
    const int g8 = tid >> 4, j8 = tid & 15, pos8 = (g8 << 8) + j8;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(pos8 + (t << 4))];
    dft16_dif_const<Tr>(x);
    s[smem_pad(pos8)] = x[0];
    #pragma unroll
    for (int t = 1; t < 16; ++t) s[smem_pad(pos8 + (t << 4))] = shoup_mul2<P>(x[t], __ldg(&tw_fwd_8[(t - 1) * 16 + j8]));
    __syncthreads();
    const int cpos = tid << 4;
    #pragma unroll
    for (int t = 0; t < 16; ++t) x[t] = s[smem_pad(cpos + t)];
    dft16_dif_const<Tr>(x);
    if constexpr (DifOnly) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[base + cpos + t] = shoup_mul2<P>(x[t], scale_inv);
        return;
    }
    if constexpr (Square) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) { const uint32_t v = x[t]; x[t] = mont_mul<P, NPRIME>(v, shoup_mul2<P>(v, scale_inv)); }
    } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) x[t] = mont_mul<P, NPRIME>(x[t], mul[base + cpos + t]);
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

template<bool Square, bool DifOnly, int InputMode>
__global__ __launch_bounds__(256, 4) void ntt_tile4096_kernel(
    const uint32_t* __restrict__ u32_in, uint32_t* __restrict__ r0, uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ mul0, const uint32_t* __restrict__ mul1,
    const uint2* __restrict__ tw_fwd_12_0, const uint2* __restrict__ tw_fwd_12_1,
    const uint2* __restrict__ tw_fwd_8_0,  const uint2* __restrict__ tw_fwd_8_1,
    const uint2* __restrict__ tw_inv_8_0,  const uint2* __restrict__ tw_inv_8_1,
    const uint2* __restrict__ tw_inv_12_0, const uint2* __restrict__ tw_inv_12_1,
    uint2 scale_inv0, uint2 scale_inv1, int active) {
    __shared__ uint32_t s[4096 + 128];
    if (blockIdx.y == 0) tile4096_plane<PrimeTraits<0>, Square, DifOnly, InputMode>(u32_in, r0, mul0, tw_fwd_12_0, tw_fwd_8_0, tw_inv_8_0, tw_inv_12_0, scale_inv0, active, s);
    else                 tile4096_plane<PrimeTraits<1>, Square, DifOnly, InputMode>(u32_in, r1, mul1, tw_fwd_12_1, tw_fwd_8_1, tw_inv_8_1, tw_inv_12_1, scale_inv1, active, s);
}

// ==================== ZERO-CUB WARP-SHUFFLE CARRY & ARITHMETIC KERNELS ====================
struct UCarryMap { uint64_t base, thresh; };
struct SCarryMap { int64_t low, t1, t2; };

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

__host__ __device__ __forceinline__ int64_t eval_scm(const SCarryMap& m, int64_t x) {
    return m.low + static_cast<int64_t>(x >= m.t1) + static_cast<int64_t>(x >= m.t2);
}
__host__ __device__ __forceinline__ SCarryMap compose_scm(const SCarryMap& left, const SCarryMap& right) {
    const int64_t y0 = eval_scm(right, left.low);
    const int64_t y1 = eval_scm(right, left.low + 1);
    const int64_t y2 = eval_scm(right, left.low + 2);
    SCarryMap out{y0, INT64_MAX, INT64_MAX};
    int cnt = 0;
    for (int64_t i = 0; i < y1 - y0 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t1; else out.t2 = left.t1; }
    for (int64_t i = 0; i < y2 - y1 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t2; else out.t2 = left.t2; }
    return out;
}
__device__ __forceinline__ SCarryMap shfl_up_scm(SCarryMap v, int d) {
    return SCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.low, d),
                     __shfl_up_sync(0xFFFFFFFFu, v.t1, d),
                     __shfl_up_sync(0xFFFFFFFFu, v.t2, d)};
}
__device__ __forceinline__ SCarryMap warp_scan_scm(SCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        SCarryMap prev = shfl_up_scm(v, off);
        if (lane >= off) v = compose_scm(prev, v);
    }
    return v;
}

__device__ __forceinline__ uint64_t crt2_shoup_fast(uint32_t a, uint32_t b) {
    if (a >= kP0) a -= kP0;
    if (b >= kP1) b -= kP1;
    const uint32_t diff = (b >= a) ? (b - a) : (b + kP1 - a);
    const uint32_t q = __umulhi(diff, 136u);
    uint32_t t = diff * 31u - q * kP1;
    if (t >= kP1) t -= kP1;
    return static_cast<uint64_t>(a) + static_cast<uint64_t>(kP0) * static_cast<uint64_t>(t);
}

static constexpr int kCarryThreads = 128;
static constexpr int kCarryBlockLimbs = 1024; // 128 * 8; note m is ALWAYS a multiple of 32 (>= 32)!

__device__ __forceinline__ int swiz64_fast(int k) { return k ^ ((k >> 4) & 7); }
__device__ __forceinline__ int swiz32_8_fast(int k) { return k ^ ((k >> 5) & 7); }

// Conv 1 (out_len = 2*m, scale = 1 or a) & Conv 2 (out_len = m, scale = 1):
// ZERO-BANK-CONFLICT SWIZ64 + warp-shuffle 4-element boundary + 100% COALESCED global stores!
__global__ __launch_bounds__(128, 6) void crt_linear_scale_carry_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int coeff_count, int out_len, int g, uint32_t scale_a, uint32_t add0) {
    const int b = blockIdx.x;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= out_len) return;
    const int b_len = min(kCarryBlockLimbs, out_len - b_start); // multiple of 32 (>= 32)
    const int active_threads = b_len >> 3; // multiple of 4 (>= 4)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = g2 + g;

    __shared__ uint64_t shc[kCarryBlockLimbs];
    __shared__ uint64_t warp_tail[4][4];
    __shared__ UCarryMap warp_agg[4];

    for (int k = tid; k < b_len; k += kCarryThreads) {
        const int gi = b_start + k;
        shc[swiz64_fast(k)] = (gi < coeff_count) ? crt2_shoup_fast(r0[gi], r1[gi]) : 0ull;
    }
    __syncthreads();

    uint64_t loc[8];
    uint64_t t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t8 = tid << 3;
        #pragma unroll
        for (int m = 0; m < 8; ++m) loc[m] = shc[swiz64_fast(t8 + m)];
        t4 = loc[4]; t3 = loc[5]; t2 = loc[6]; t1 = loc[7];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1);
    uint64_t c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if (lane == 31 && tid < active_threads) {
        warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
    }
    __syncthreads();

    uint32_t d[8];
    UCarryMap mp{0, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            c4 = (b_start >= 4 && b_start - 4 < coeff_count) ? crt2_shoup_fast(r0[b_start - 4], r1[b_start - 4]) : 0ull;
            c3 = (b_start >= 3 && b_start - 3 < coeff_count) ? crt2_shoup_fast(r0[b_start - 3], r1[b_start - 3]) : 0ull;
            c2 = (b_start >= 2 && b_start - 2 < coeff_count) ? crt2_shoup_fast(r0[b_start - 2], r1[b_start - 2]) : 0ull;
            c1 = (b_start >= 1 && b_start - 1 < coeff_count) ? crt2_shoup_fast(r0[b_start - 1], r1[b_start - 1]) : 0ull;
        } else if (lane == 0) {
            c4 = warp_tail[warp - 1][0]; c3 = warp_tail[warp - 1][1];
            c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
        }
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        uint64_t carry = (b == 0 && tid == 0) ? static_cast<uint64_t>(add0) : 0ull;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint64_t c0 = loc[m];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v * static_cast<uint64_t>(scale_a) + carry;
            d[m] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask) & (d[4] == mask) & (d[5] == mask) & (d[6] == mask) & (d[7] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            UCarryMap prev = shfl_up_ucm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_ucm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    uint32_t* sh32 = reinterpret_cast<uint32_t*>(shc);
    if (tid < active_threads) {
        uint64_t cin = 0;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, 0);
        }
        const int t8 = tid << 3;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (cin != 0) {
                const uint64_t val = static_cast<uint64_t>(d[m]) + cin;
                d[m] = static_cast<uint32_t>(val & mask);
                cin = val >> g;
            }
            sh32[swiz32_8_fast(t8 + m)] = d[m];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    for (int k = tid; k < b_len; k += kCarryThreads) out_u32[b_start + k] = sh32[swiz32_8_fast(k)];
}

// Conv 3 (HALF-LENGTH m cyclic!): ZERO-BANK-CONFLICT SWIZ64 + COALESCED t_u32 loads & COALESCED out_u32 stores!
__global__ __launch_bounds__(128, 6) void crt_cyclic_add_carry_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const uint32_t* __restrict__ t_u32,
    uint32_t* __restrict__ out_u32, UCarryMap* __restrict__ block_maps,
    int m_len, int g) {
    const int b = blockIdx.x;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;
    const int g2 = g << 1, g3 = g2 + g;

    __shared__ uint64_t shc[kCarryBlockLimbs];
    __shared__ uint32_t sht[kCarryBlockLimbs]; // coalesced t_lo + t_hi (fits in 4 KB -> total 12 KB smem!)
    __shared__ uint64_t warp_tail[4][4];
    __shared__ UCarryMap warp_agg[4];

    for (int k = tid; k < b_len; k += kCarryThreads) {
        const int gi = b_start + k;
        shc[swiz64_fast(k)] = crt2_shoup_fast(r0[gi], r1[gi]);
        sht[swiz32_8_fast(k)] = t_u32[gi] + t_u32[m_len + gi]; // sum < 2^(g+1) <= 2^23, fits easily in uint32_t!
    }
    __syncthreads();

    uint64_t loc[8];
    uint64_t t4 = 0, t3 = 0, t2 = 0, t1 = 0;
    if (tid < active_threads) {
        const int t8 = tid << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) loc[j] = shc[swiz64_fast(t8 + j)];
        t4 = loc[4]; t3 = loc[5]; t2 = loc[6]; t1 = loc[7];
    }
    uint64_t c4 = __shfl_up_sync(0xFFFFFFFFu, t4, 1);
    uint64_t c3 = __shfl_up_sync(0xFFFFFFFFu, t3, 1);
    uint64_t c2 = __shfl_up_sync(0xFFFFFFFFu, t2, 1);
    uint64_t c1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
    if (lane == 31 && tid < active_threads) {
        warp_tail[warp][0] = t4; warp_tail[warp][1] = t3; warp_tail[warp][2] = t2; warp_tail[warp][3] = t1;
    }
    __syncthreads();

    uint32_t d[8];
    UCarryMap mp{0, UINT64_MAX};
    if (tid < active_threads) {
        if (tid == 0) {
            auto ld = [&](int off) { int gi = b_start - off; if (gi < 0) gi += m_len; return crt2_shoup_fast(r0[gi], r1[gi]); };
            c4 = ld(4); c3 = ld(3); c2 = ld(2); c1 = ld(1);
        } else if (lane == 0) {
            c4 = warp_tail[warp - 1][0]; c3 = warp_tail[warp - 1][1];
            c2 = warp_tail[warp - 1][2]; c1 = warp_tail[warp - 1][3];
        }
        const int t8 = tid << 3;
        uint64_t s_prev = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t c0 = loc[j];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            const uint64_t val = v + static_cast<uint64_t>(sht[swiz32_8_fast(t8 + j)]) + carry;
            d[j] = static_cast<uint32_t>(val & mask);
            carry = val >> g;
        }
        const int exact_pos = (g >= 18) ? 2 : 3;
        bool high_max = (d[3] == mask) & (d[4] == mask) & (d[5] == mask) & (d[6] == mask) & (d[7] == mask);
        uint64_t low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        uint64_t r_pow = 1ull << g2;
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << g2); r_pow <<= g; }
        else { high_max &= (d[2] == mask); }
        mp = UCarryMap{carry, high_max ? (r_pow - low_val) : UINT64_MAX};
    }

    UCarryMap wscan = warp_scan_ucm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            UCarryMap prev = shfl_up_ucm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_ucm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < active_threads) {
        uint64_t cin = 0;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, 0);
        }
        const int t8 = tid << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (cin != 0) {
                const uint64_t val = static_cast<uint64_t>(d[j]) + cin;
                d[j] = static_cast<uint32_t>(val & mask);
                cin = val >> g;
            }
            sht[swiz32_8_fast(t8 + j)] = d[j];
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    __syncthreads();
    for (int k = tid; k < b_len; k += kCarryThreads) out_u32[b_start + k] = sht[swiz32_8_fast(k)];
}

// Single-block warp-shuffle block-carry-in resolver (supports up to 1024 blocks = 20M+ bits)!
template<bool CyclicWrap>
__global__ void resolve_unsigned_block_cin_kernel(
    const UCarryMap* __restrict__ block_maps,
    uint64_t* __restrict__ block_cin_out,
    int num_blocks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ UCarryMap warp_agg[32];
    __shared__ uint64_t sh_wrap;

    UCarryMap v = (tid < num_blocks) ? block_maps[tid] : UCarryMap{0, UINT64_MAX};
    UCarryMap wscan = warp_scan_ucm(v, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        UCarryMap wa = (lane < num_warps) ? warp_agg[lane] : UCarryMap{0, UINT64_MAX};
        wa = warp_scan_ucm(wa, lane);
        if (lane < num_warps) warp_agg[lane] = wa;
        if constexpr (CyclicWrap) {
            if (lane == num_warps - 1) {
                const uint64_t w1 = eval_ucm(wa, 0);
                const uint64_t w2 = eval_ucm(wa, w1);
                sh_wrap = w2;
            }
        }
    }
    __syncthreads();

    UCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_ucm(warp_agg[warp - 1], wscan) : wscan;
    UCarryMap prev_in_warp = shfl_up_ucm(total_incl, 1);
    if (tid < num_blocks) {
        const uint64_t wrap_in = CyclicWrap ? sh_wrap : 0ull;
        uint64_t cin = wrap_in;
        if (tid > 0) {
            UCarryMap excl = (lane == 0) ? warp_agg[warp - 1] : prev_in_warp;
            cin = eval_ucm(excl, wrap_in);
        }
        block_cin_out[tid] = cin;
    }
}

// Parallel carry patcher: eliminates 1-thread serial loop across all-mask top padding blocks (~78 us -> ~2 us)!
__global__ __launch_bounds__(128, 6) void patch_unsigned_carry_kernel(
    uint32_t* __restrict__ out_u32,
    const uint64_t* __restrict__ block_cin,
    int out_len, int g) {
    const int b = blockIdx.x;
    const uint64_t cin0 = block_cin[b];
    if (cin0 == 0ull) return;
    const int b_start = b * kCarryBlockLimbs;
    if (b_start >= out_len) return;
    const int b_len = min(kCarryBlockLimbs, out_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;

    __shared__ uint32_t sh_carry_from_t0;
    __shared__ uint32_t sh_first_non_mask;

    if (tid == 0) {
        uint64_t c = cin0;
        for (int j = 0; j < 8 && c != 0ull; ++j) {
            const uint64_t v = static_cast<uint64_t>(out_u32[b_start + j]) + c;
            out_u32[b_start + j] = static_cast<uint32_t>(v & mask);
            c = v >> g;
        }
        sh_carry_from_t0 = static_cast<uint32_t>(c); // strictly 0 or 1 (cin0 < 2^32 < B^8)
        sh_first_non_mask = static_cast<uint32_t>(active_threads);
    }
    __syncthreads();

    if (sh_carry_from_t0 == 0u) return;

    uint32_t d[8];
    bool all_mask = true;
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d[j] = out_u32[base + j];
            all_mask &= (d[j] == mask);
        }
        if (!all_mask) atomicMin(&sh_first_non_mask, static_cast<uint32_t>(tid));
    }
    __syncthreads();

    const int stop_tid = static_cast<int>(sh_first_non_mask);
    if (tid >= 1 && tid < active_threads) {
        const int base = b_start + (tid << 3);
        if (tid < stop_tid) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = 0u;
        } else if (tid == stop_tid) {
            uint64_t c = sh_carry_from_t0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (c == 0ull) break;
                const uint64_t v = static_cast<uint64_t>(d[j]) + c;
                out_u32[base + j] = static_cast<uint32_t>(v & mask);
                c = v >> g;
            }
        }
    }
}

// Fast dual sub_mod_2N: given a, b in [0, 2*N), computes out = (a - b) mod N in [0, 2*N)!
// Also supports optional add_mode (a + b) mod 2N when SubB == false!
template<bool SubB>
__global__ __launch_bounds__(128, 6) void addsub_mod_2n_prepare_kernel(
    const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, const uint32_t* __restrict__ n2,
    uint32_t* __restrict__ y_out, uint32_t* __restrict__ z_out,
    SCarryMap* __restrict__ maps_y, SCarryMap* __restrict__ maps_z,
    int m_len, int g) {
    const int blk = blockIdx.x;
    const int b_start = blk * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = (1u << g) - 1u;

    __shared__ SCarryMap wy_agg[4], wz_agg[4];
    uint32_t dy[8], dz[8];
    SCarryMap my{0, INT64_MAX, INT64_MAX}, mz{0, INT64_MAX, INT64_MAX};

    if (tid < active_threads) {
        const int base = b_start + (tid << 3);
        int64_t cy = 0, cz = 0;
        bool y_all0 = true, y_allm = true, z_all0 = true, z_allm = true;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t ai = static_cast<int64_t>(a[base + j]);
            const int64_t bi = static_cast<int64_t>(b[base + j]);
            const int64_t n2i = static_cast<int64_t>(n2[base + j]);
            const int64_t vy = (SubB ? (ai - bi) : (ai + bi)) + cy;
            const int64_t vz = (SubB ? (ai - bi + n2i) : (ai + bi - n2i)) + cz;
            dy[j] = static_cast<uint32_t>(vy & static_cast<int64_t>(mask)); cy = vy >> g;
            dz[j] = static_cast<uint32_t>(vz & static_cast<int64_t>(mask)); cz = vz >> g;
            y_all0 &= (dy[j] == 0u); y_allm &= (dy[j] == mask);
            z_all0 &= (dz[j] == 0u); z_allm &= (dz[j] == mask);
        }
        // Incoming carry is strictly in {-1, 0, +1}!
        my = SCarryMap{cy - static_cast<int64_t>(y_all0),
                       y_all0 ? 0 : (y_allm ? 1 : INT64_MAX),
                       (y_all0 && y_allm) ? 1 : INT64_MAX};
        mz = SCarryMap{cz - static_cast<int64_t>(z_all0),
                       z_all0 ? 0 : (z_allm ? 1 : INT64_MAX),
                       (z_all0 && z_allm) ? 1 : INT64_MAX};
    }

    SCarryMap wsy = warp_scan_scm(my, lane), wsz = warp_scan_scm(mz, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) { wy_agg[warp] = wsy; wz_agg[warp] = wsz; }
    __syncthreads();

    if (warp == 0) {
        SCarryMap way = (lane < num_warps) ? wy_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        SCarryMap waz = (lane < num_warps) ? wz_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            SCarryMap py = shfl_up_scm(way, off), pz = shfl_up_scm(waz, off);
            if (lane >= off && lane < num_warps) { way = compose_scm(py, way); waz = compose_scm(pz, waz); }
        }
        if (lane < num_warps) { wy_agg[lane] = way; wz_agg[lane] = waz; }
    }
    __syncthreads();

    SCarryMap ty = (warp > 0 && tid < active_threads) ? compose_scm(wy_agg[warp - 1], wsy) : wsy;
    SCarryMap tz = (warp > 0 && tid < active_threads) ? compose_scm(wz_agg[warp - 1], wsz) : wsz;
    SCarryMap py = shfl_up_scm(ty, 1), pz = shfl_up_scm(tz, 1);
    if (tid < active_threads) {
        int64_t ciy = 0, ciz = 0;
        if (tid > 0) {
            ciy = eval_scm((lane == 0) ? wy_agg[warp - 1] : py, 0);
            ciz = eval_scm((lane == 0) ? wz_agg[warp - 1] : pz, 0);
        }
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ciy != 0) { int64_t v = static_cast<int64_t>(dy[j]) + ciy; dy[j] = static_cast<uint32_t>(v & mask); ciy = v >> g; }
            if (ciz != 0) { int64_t v = static_cast<int64_t>(dz[j]) + ciz; dz[j] = static_cast<uint32_t>(v & mask); ciz = v >> g; }
            y_out[base + j] = dy[j];
            z_out[base + j] = dz[j];
        }
        if (tid == active_threads - 1) { maps_y[blk] = ty; maps_z[blk] = tz; }
    }
}

template<bool SubB>
__global__ void addsub_mod_2n_resolve_kernel(
    const SCarryMap* __restrict__ maps_y, const SCarryMap* __restrict__ maps_z,
    int32_t* __restrict__ block_cin_out, uint32_t* __restrict__ use_z_out, int num_blocks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int num_warps = (num_blocks + 31) >> 5;
    __shared__ SCarryMap wy_agg[32], wz_agg[32];
    __shared__ uint32_t sh_use_z;

    SCarryMap vy = (tid < num_blocks) ? maps_y[tid] : SCarryMap{0, INT64_MAX, INT64_MAX};
    SCarryMap vz = (tid < num_blocks) ? maps_z[tid] : SCarryMap{0, INT64_MAX, INT64_MAX};
    SCarryMap wsy = warp_scan_scm(vy, lane), wsz = warp_scan_scm(vz, lane);
    const int last_lane = min(31, num_blocks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) { wy_agg[warp] = wsy; wz_agg[warp] = wsz; }
    __syncthreads();

    if (warp == 0) {
        SCarryMap way = (lane < num_warps) ? wy_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        SCarryMap waz = (lane < num_warps) ? wz_agg[lane] : SCarryMap{0, INT64_MAX, INT64_MAX};
        way = warp_scan_scm(way, lane); waz = warp_scan_scm(waz, lane);
        if (lane < num_warps) { wy_agg[lane] = way; wz_agg[lane] = waz; }
        if (lane == num_warps - 1) {
            // For SubB: y = a - b, z = a - b + 2N. Use z iff y < 0 (carry_out < 0).
            // For !SubB: y = a + b, z = a + b - 2N. Use z iff z >= 0 (carry_out >= 0).
            const uint32_t uz = SubB ? static_cast<uint32_t>(eval_scm(way, 0) < 0)
                                     : static_cast<uint32_t>(eval_scm(waz, 0) >= 0);
            sh_use_z = uz;
            *use_z_out = uz;
        }
    }
    __syncthreads();

    SCarryMap ty = (warp > 0 && tid < num_blocks) ? compose_scm(wy_agg[warp - 1], wsy) : wsy;
    SCarryMap tz = (warp > 0 && tid < num_blocks) ? compose_scm(wz_agg[warp - 1], wsz) : wsz;
    SCarryMap py = shfl_up_scm(ty, 1), pz = shfl_up_scm(tz, 1);
    if (tid < num_blocks) {
        int32_t cin = 0;
        if (tid > 0) {
            if (sh_use_z) cin = static_cast<int32_t>(eval_scm((lane == 0) ? wz_agg[warp - 1] : pz, 0));
            else          cin = static_cast<int32_t>(eval_scm((lane == 0) ? wy_agg[warp - 1] : py, 0));
        }
        block_cin_out[tid] = cin;
    }
}

__global__ __launch_bounds__(128, 6) void addsub_mod_2n_apply_kernel(
    const uint32_t* __restrict__ y_in, const uint32_t* __restrict__ z_in,
    const int32_t* __restrict__ block_cin, const uint32_t* __restrict__ use_z_ptr,
    uint32_t* __restrict__ out_u32, int m_len, int g) {
    const int blk = blockIdx.x;
    const int b_start = blk * kCarryBlockLimbs;
    if (b_start >= m_len) return;
    const int b_len = min(kCarryBlockLimbs, m_len - b_start);
    const int active_threads = b_len >> 3;
    const int tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    const uint32_t* src = (*use_z_ptr) ? z_in : y_in;
    const int32_t cin = block_cin[blk];

    uint32_t d[8];
    if (tid < active_threads) {
        const int base = b_start + (tid << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = src[base + j];
    }
    if (cin == 0) {
        if (tid < active_threads) {
            const int base = b_start + (tid << 3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = d[j];
        }
        return;
    }

    __shared__ uint32_t sh_first_stop;
    if (tid == 0) sh_first_stop = static_cast<uint32_t>(active_threads);
    __syncthreads();

    if (tid < active_threads) {
        bool prop = true;
        const uint32_t prop_val = (cin > 0) ? mask : 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) prop &= (d[j] == prop_val);
        if (!prop) atomicMin(&sh_first_stop, static_cast<uint32_t>(tid));
    }
    __syncthreads();

    if (tid < active_threads) {
        const int stop_tid = static_cast<int>(sh_first_stop);
        const int base = b_start + (tid << 3);
        if (tid < stop_tid) {
            const uint32_t fill = (cin > 0) ? 0u : mask;
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = fill;
        } else if (tid == stop_tid) {
            int64_t c = static_cast<int64_t>(cin);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (c != 0) {
                    const int64_t v = static_cast<int64_t>(d[j]) + c;
                    d[j] = static_cast<uint32_t>(v & static_cast<int64_t>(mask));
                    c = v >> g;
                }
                out_u32[base + j] = d[j];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) out_u32[base + j] = d[j];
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

// ==================== REUSABLE NTT PLAN (SUPPORTS BOTH FULL 2m AND HALF m!) ====================
struct StagePlan {
    int radix, unit_log, groups;
    uint32_t *w_fwd0 = nullptr, *w_fwd1 = nullptr, *w_inv0 = nullptr, *w_inv1 = nullptr;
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

struct NttPlan {
    int outer_m = 1, pow2_log = 5, len = 32, tile_log = 5;
    int top_fuse_G = 0; // 4..8 when fused 3-pass top group is active, else 0
    bool outer_radix6 = false;
    uint2 scale_inv0{}, scale_inv1{};
    uint32_t *outer_fwd0 = nullptr, *outer_fwd1 = nullptr, *outer_inv0 = nullptr, *outer_inv1 = nullptr;
    // Fused top-group tiny L1/L2 twiddles (<= 32 KB total!)
    uint32_t *rad_col_f0 = nullptr, *rad_col_f1 = nullptr, *rad_col_i0 = nullptr, *rad_col_i1 = nullptr;
    uint32_t *rad_row_f0 = nullptr, *rad_row_f1 = nullptr, *rad_row_i0 = nullptr, *rad_row_i1 = nullptr;
    uint2    *top_tw_f0  = nullptr, *top_tw_f1  = nullptr, *top_tw_i0  = nullptr, *top_tw_i1  = nullptr;
    uint32_t *col_w1_f0  = nullptr, *col_w1_f1  = nullptr, *col_w1_i0  = nullptr, *col_w1_i1  = nullptr;
    std::vector<StagePlan> stages;
    uint2 *tile_fwd_hi0 = nullptr, *tile_fwd_hi1 = nullptr, *tile_fwd_lo0 = nullptr, *tile_fwd_lo1 = nullptr;
    uint2 *tile_inv_lo0 = nullptr, *tile_inv_lo1 = nullptr, *tile_inv_hi0 = nullptr, *tile_inv_hi1 = nullptr;
    uint2 *small_fwd0 = nullptr, *small_fwd1 = nullptr, *small_inv0 = nullptr, *small_inv1 = nullptr;

    void init(int om, int s, std::vector<void*>& allocs) {
        outer_m = om; pow2_log = s; len = om * (1 << s);
        top_fuse_G = 0;
        const bool allow_topfuse = !(std::getenv("FAST_NO_TOPFUSE") && std::atoi(std::getenv("FAST_NO_TOPFUSE")) != 0);
        auto max_fused_G = [](int r) { return (r == 1) ? 8 : (r == 3) ? 7 : 6; };

        if (s >= 11) {
            // Pick tile_log in {11, 12}: prefer tile_log=12 only when len >= 262144 (keeps >=128 tile blocks on big GPUs!)
            if (allow_topfuse && (om << s) >= (1 << 18) && s >= 16 && (s - 12) >= 4 && (s - 12) <= max_fused_G(om)) {
                tile_log = 12;
            } else if (allow_topfuse && (s - 11) >= 4 && (s - 11) <= max_fused_G(om)) {
                tile_log = 11;
            } else if (s >= 12 && om == 3 && ((s - 12) % 4) == 1) {
                tile_log = 12;
            } else {
                tile_log = 11;
            }
            if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) {
                const int v = std::atoi(ft);
                if ((v == 11 || v == 12) && v <= s) tile_log = v;
            }
        } else {
            tile_log = s;
        }
        const int Gu = s - tile_log;
        if (allow_topfuse && (tile_log == 11 || tile_log == 12) && Gu >= 4 && Gu <= max_fused_G(om)) {
            top_fuse_G = Gu;
        }
        outer_radix6 = (top_fuse_G == 0) && (om == 3) && (s > tile_log) && (((s - tile_log) % 4) == 1);

        auto up_w = [&](const std::vector<uint32_t>& v) {
            uint32_t* p = nullptr; ck(cudaMalloc(&p, v.size() * 4), "ntt w");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "ntt w cp");
            return p;
        };
        auto up_tw2 = [&](const std::vector<uint2>& v) {
            uint2* p = nullptr; ck(cudaMalloc(&p, v.size() * 8), "ntt tw2");
            allocs.push_back(p);
            ck(cudaMemcpy(p, v.data(), v.size() * 8, cudaMemcpyHostToDevice), "ntt tw2 cp");
            return p;
        };

        const uint32_t inv0 = pow_mod_host(static_cast<uint32_t>(len), kP0 - 2u, kP0);
        const uint32_t inv1 = pow_mod_host(static_cast<uint32_t>(len), kP1 - 2u, kP1);
        const uint32_t sc0 = to_mont_host(inv0, kP0), sc1 = to_mont_host(inv1, kP1);
        scale_inv0 = make_uint2(sc0, shoup_host(sc0, kP0));
        scale_inv1 = make_uint2(sc1, shoup_host(sc1, kP1));

        if (top_fuse_G > 0) {
            const int Q = 1 << top_fuse_G, RL = Q >> 4, S = 1 << tile_log, Pm = Q * S;
            if (outer_m > 1) {
                rad_col_f0 = up_w(make_1root_mont(len, S, kP0, kG0, false));
                rad_col_f1 = up_w(make_1root_mont(len, S, kP1, kG1, false));
                rad_col_i0 = up_w(make_1root_mont(len, S, kP0, kG0, true));
                rad_col_i1 = up_w(make_1root_mont(len, S, kP1, kG1, true));
                // rad_row[row] = (w_P^S)^row = w_{R*Q}^row (order R*Q = len / S)
                rad_row_f0 = up_w(make_1root_mont(len / S, Q, kP0, kG0, false));
                rad_row_f1 = up_w(make_1root_mont(len / S, Q, kP1, kG1, false));
                rad_row_i0 = up_w(make_1root_mont(len / S, Q, kP0, kG0, true));
                rad_row_i1 = up_w(make_1root_mont(len / S, Q, kP1, kG1, true));
            }
            if (RL > 1) {
                top_tw_f0 = up_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, false));
                top_tw_f1 = up_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, false));
                top_tw_i0 = up_tw2(make_shoup_radix_twiddles(16, RL, kP0, kG0, true));
                top_tw_i1 = up_tw2(make_shoup_radix_twiddles(16, RL, kP1, kG1, true));
            }
            col_w1_f0 = up_w(make_1root_mont(Pm, S, kP0, kG0, false));
            col_w1_f1 = up_w(make_1root_mont(Pm, S, kP1, kG1, false));
            col_w1_i0 = up_w(make_1root_mont(Pm, S, kP0, kG0, true));
            col_w1_i1 = up_w(make_1root_mont(Pm, S, kP1, kG1, true));
        } else {
            int st = pow2_log;
            if (outer_m > 1) {
                const int n2 = 1 << pow2_log;
                outer_fwd0 = up_w(make_1root_mont(len, n2, kP0, kG0, false));
                outer_fwd1 = up_w(make_1root_mont(len, n2, kP1, kG1, false));
                outer_inv0 = up_w(make_1root_mont(len, n2, kP0, kG0, true));
                outer_inv1 = up_w(make_1root_mont(len, n2, kP1, kG1, true));
                if (outer_radix6) st -= 1;
            }
            const bool prefer16 = ((st - tile_log) % 3) != 0;
            auto add_st = [&](int r, int shift) {
                StagePlan sp{r, st - shift, len / r};
                const int slen = 1 << st, unit = 1 << sp.unit_log;
                sp.w_fwd0 = up_w(make_1root_mont(slen, unit, kP0, kG0, false));
                sp.w_fwd1 = up_w(make_1root_mont(slen, unit, kP1, kG1, false));
                sp.w_inv0 = up_w(make_1root_mont(slen, unit, kP0, kG0, true));
                sp.w_inv1 = up_w(make_1root_mont(slen, unit, kP1, kG1, true));
                stages.push_back(sp);
                st -= shift;
            };
            if (prefer16) while (st - 4 >= tile_log) add_st(16, 4);
            while (st - 3 >= tile_log) add_st(8, 3);
            while (st - 2 >= tile_log) add_st(4, 2);
            while (st - 1 >= tile_log) add_st(2, 1);
        }

        if (tile_log == 11 || tile_log == 12) {
            const int u_hi = 1 << (tile_log - 4), u_lo = 1 << (tile_log - 8);
            tile_fwd_hi0 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, false));
            tile_fwd_hi1 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, false));
            tile_fwd_lo0 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, false));
            tile_fwd_lo1 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, false));
            tile_inv_lo0 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP0, kG0, true));
            tile_inv_lo1 = up_tw2(make_shoup_radix_twiddles(16, u_lo, kP1, kG1, true));
            tile_inv_hi0 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP0, kG0, true));
            tile_inv_hi1 = up_tw2(make_shoup_radix_twiddles(16, u_hi, kP1, kG1, true));
        } else {
            small_fwd0 = up_tw2(make_small_pyramid_twiddles(tile_log, kP0, kG0, false));
            small_fwd1 = up_tw2(make_small_pyramid_twiddles(tile_log, kP1, kG1, false));
            small_inv0 = up_tw2(make_small_pyramid_twiddles(tile_log, kP0, kG0, true));
            small_inv1 = up_tw2(make_small_pyramid_twiddles(tile_log, kP1, kG1, true));
        }
    }

    template<int FirstMode, int G, int R>
    void go_top_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1, int active, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dif_kernel<G, R, FirstMode><<<gr, th, 0, stream>>>(
            u32_src, dst0, dst1, rad_col_f0, rad_col_f1, rad_row_f0, rad_row_f1,
            top_tw_f0, top_tw_f1, col_w1_f0, col_w1_f1, tile_log, active);
    }

    template<int G, int R>
    void go_top_dit(uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        const dim3 gr((1 << tile_log) >> 5, 2);
        const int th = (1 << (G - 4)) * 32 * R;
        ntt_top_fused_dit_kernel<G, R><<<gr, th, 0, stream>>>(
            dst0, dst1, rad_col_i0, rad_col_i1, rad_row_i0, rad_row_i1,
            top_tw_i0, top_tw_i1, col_w1_i0, col_w1_i1, tile_log);
    }

    template<int FirstMode>
    void launch_outer_dif(const uint32_t* u32_src, uint32_t* dst0, uint32_t* dst1,
                          int active, bool& consumed, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            consumed = true;
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 6) go_top_dif<FirstMode, 6, 1>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 7) go_top_dif<FirstMode, 7, 1>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 8, 1>(u32_src, dst0, dst1, active, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 3>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 3>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 6) go_top_dif<FirstMode, 6, 3>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 7, 3>(u32_src, dst0, dst1, active, stream);
            } else {
                if (top_fuse_G == 4)      go_top_dif<FirstMode, 4, 5>(u32_src, dst0, dst1, active, stream);
                else if (top_fuse_G == 5) go_top_dif<FirstMode, 5, 5>(u32_src, dst0, dst1, active, stream);
                else                      go_top_dif<FirstMode, 6, 5>(u32_src, dst0, dst1, active, stream);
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

    template<bool Square, bool DifOnly, int TileInputMode>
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
        if (tile_log == 11) {
            ntt_tile2048_kernel<Square, DifOnly, TileInputMode><<<gr, 128, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 12) {
            ntt_tile4096_kernel<Square, DifOnly, TileInputMode><<<gr, 256, 0, stream>>>(
                u32_src, dst0, dst1, mul0, mul1, tile_fwd_hi0, tile_fwd_hi1, tile_fwd_lo0, tile_fwd_lo1,
                tile_inv_lo0, tile_inv_lo1, tile_inv_hi0, tile_inv_hi1, scale_inv0, scale_inv1, active);
        } else if (tile_log == 10) go_small(std::integral_constant<int, 10>{});
        else if (tile_log == 9)    go_small(std::integral_constant<int, 9>{});
        else if (tile_log == 8)    go_small(std::integral_constant<int, 8>{});
        else if (tile_log == 7)    go_small(std::integral_constant<int, 7>{});
        else if (tile_log == 6)    go_small(std::integral_constant<int, 6>{});
        else                       go_small(std::integral_constant<int, 5>{});
    }

    void launch_outer_dit(uint32_t* dst0, uint32_t* dst1, cudaStream_t stream) const {
        if (top_fuse_G > 0) {
            if (outer_m == 1) {
                if (top_fuse_G == 4)      go_top_dit<4, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dit<6, 1>(dst0, dst1, stream);
                else if (top_fuse_G == 7) go_top_dit<7, 1>(dst0, dst1, stream);
                else                      go_top_dit<8, 1>(dst0, dst1, stream);
            } else if (outer_m == 3) {
                if (top_fuse_G == 4)      go_top_dit<4, 3>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 3>(dst0, dst1, stream);
                else if (top_fuse_G == 6) go_top_dit<6, 3>(dst0, dst1, stream);
                else                      go_top_dit<7, 3>(dst0, dst1, stream);
            } else {
                if (top_fuse_G == 4)      go_top_dit<4, 5>(dst0, dst1, stream);
                else if (top_fuse_G == 5) go_top_dit<5, 5>(dst0, dst1, stream);
                else                      go_top_dit<6, 5>(dst0, dst1, stream);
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
        if (consumed) launch_tile_mode<false, true, 0>(nullptr, dst0, dst1, nullptr, nullptr, active, stream);
        else          launch_tile_mode<false, true, FirstMode>(u32_src, dst0, dst1, nullptr, nullptr, active, stream);
    }

    template<bool Square, int FirstMode>
    void convolve(const uint32_t* u32_src, uint32_t* r0, uint32_t* r1,
                  const uint32_t* mul0, const uint32_t* mul1, int active, cudaStream_t stream) const {
        bool consumed = false;
        launch_outer_dif<FirstMode>(u32_src, r0, r1, active, consumed, stream);
        if (consumed) launch_tile_mode<Square, false, 0>(nullptr, r0, r1, mul0, mul1, active, stream);
        else          launch_tile_mode<Square, false, FirstMode>(u32_src, r0, r1, mul0, mul1, active, stream);
        launch_outer_dit(r0, r1, stream);
    }
};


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

// ==================== GENERAL-BASE 2-KERNEL MONTGOMERY-FOLD + SMALL-WITNESS MUL ====================
namespace gprps_fast {
using namespace fast_redc::fast_detail;
using boost::multiprecision::cpp_int;

struct U128 { uint64_t lo, hi; };

__device__ __forceinline__ U128 u128_add_u64(U128 a, uint64_t b) {
    uint64_t lo = a.lo + b;
    return U128{lo, a.hi + static_cast<uint64_t>(lo < a.lo)};
}
__device__ __forceinline__ U128 u128_add_i64(U128 a, int64_t b) {
    if (b >= 0) return u128_add_u64(a, static_cast<uint64_t>(b));
    uint64_t mag = static_cast<uint64_t>(-b);
    uint64_t lo = a.lo - mag;
    return U128{lo, a.hi - static_cast<uint64_t>(a.lo < mag)};
}
__device__ __forceinline__ U128 u128_shl(U128 a, int s) {
    if (s == 0) return a;
    return U128{a.lo << s, (a.hi << s) | (a.lo >> (64 - s))};
}
__device__ __forceinline__ U128 u128_mul_u64(U128 a, uint64_t b) {
    uint64_t lo = a.lo * b;
    uint64_t hi = __umul64hi(a.lo, b) + a.hi * b;
    return U128{lo, hi};
}
__device__ __forceinline__ uint64_t divmod_u64_barrett(uint64_t v, uint64_t rad, uint64_t recip, uint32_t& rem) {
    uint64_t q = __umul64hi(v, recip);
    uint64_t r = v - q * rad;
    if (r >= rad) { r -= rad; ++q; }
    if (r >= rad) { r -= rad; ++q; }
    rem = static_cast<uint32_t>(r);
    return q;
}
__device__ __forceinline__ int64_t divmod_i64_barrett(int64_t v, uint64_t rad, uint64_t recip, uint32_t& rem) {
    if (v >= 0) return static_cast<int64_t>(divmod_u64_barrett(static_cast<uint64_t>(v), rad, recip, rem));
    uint32_t rm = 0;
    uint64_t q = divmod_u64_barrett(static_cast<uint64_t>(-v), rad, recip, rm);
    if (rm == 0) { rem = 0; return -static_cast<int64_t>(q); }
    rem = static_cast<uint32_t>(rad - rm);
    return -static_cast<int64_t>(q) - 1;
}
__device__ __forceinline__ void u128_divmod_u64_barrett(U128 v, uint64_t d, uint64_t recip, uint64_t& q_out, uint64_t& r_out) {
    // v.hi < d always in our fold; 2-step Barrett for U128 / u64!
    if (v.hi == 0) {
        uint64_t q = __umul64hi(v.lo, recip);
        uint64_t r = v.lo - q * d;
        while (r >= d) { r -= d; ++q; }
        q_out = q; r_out = r;
        return;
    }
    // General exact shift-reduce for rare v.hi > 0 (runs in 1 single thread once per squaring!)
    uint64_t r = v.hi % d;
    uint64_t q = 0;
    for (int bit = 63; bit >= 0; --bit) {
        r = (r << 1) | ((v.lo >> bit) & 1ull);
        if (r >= d) { r -= d; q |= (1ull << bit); }
    }
    q_out = q; r_out = r;
}

struct FastCarryMap { int64_t low, t1, t2; };

__host__ __device__ __forceinline__ int64_t eval_fcm(const FastCarryMap& m, int64_t x) {
    return m.low + static_cast<int64_t>(x >= m.t1) + static_cast<int64_t>(x >= m.t2);
}
__host__ __device__ __forceinline__ FastCarryMap compose_fcm(const FastCarryMap& left, const FastCarryMap& right) {
    const int64_t y0 = eval_fcm(right, left.low);
    const int64_t y1 = eval_fcm(right, left.low + 1);
    const int64_t y2 = eval_fcm(right, left.low + 2);
    FastCarryMap out{y0, INT64_MAX, INT64_MAX};
    int cnt = 0;
    for (int64_t i = 0; i < y1 - y0 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t1; else out.t2 = left.t1; }
    for (int64_t i = 0; i < y2 - y1 && cnt < 2; ++i) { if (cnt++ == 0) out.t1 = left.t2; else out.t2 = left.t2; }
    return out;
}
__device__ __forceinline__ FastCarryMap shfl_up_fcm(FastCarryMap v, int d) {
    return FastCarryMap{__shfl_up_sync(0xFFFFFFFFu, v.low, d),
                        __shfl_up_sync(0xFFFFFFFFu, v.t1, d),
                        __shfl_up_sync(0xFFFFFFFFu, v.t2, d)};
}
__device__ __forceinline__ FastCarryMap warp_scan_fcm(FastCarryMap v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        FastCarryMap prev = shfl_up_fcm(v, off);
        if (lane >= off) v = compose_fcm(prev, v);
    }
    return v;
}

static constexpr int kFoldBlockThreads = 128;
static constexpr int kFoldBlockLimbs = 1024;

__host__ __device__ __forceinline__ void fold_block_bounds(
    int b, int num_blocks, int low, int& b_start, int& b_end) {
    const int rem = low - (num_blocks - 1) * kFoldBlockLimbs;
    if (num_blocks >= 2 && rem < 32) {
        const int second_last = (num_blocks - 2) * kFoldBlockLimbs;
        const int mid = second_last + (low - second_last) / 2;
        if (b < num_blocks - 2) { b_start = b * kFoldBlockLimbs; b_end = b_start + kFoldBlockLimbs; }
        else if (b == num_blocks - 2) { b_start = second_last; b_end = mid; }
        else { b_start = mid; b_end = low; }
    } else {
        b_start = b * kFoldBlockLimbs;
        b_end = (b + 1 == num_blocks) ? low : (b_start + kFoldBlockLimbs);
    }
}

template<bool IsPow2Radix>
__device__ __forceinline__ void build_fcm_from_8(
    const uint32_t d[8], int64_t carry, uint64_t rad, uint32_t mask, int g, int exact_pos, FastCarryMap& out) {
    bool high_zero = true, high_max = true;
    #pragma unroll
    for (int m = 3; m < 8; ++m) { high_zero &= (d[m] == 0u); high_max &= (d[m] == mask); }
    uint64_t low_val = 0, r_pow = 0;
    if constexpr (IsPow2Radix) {
        low_val = static_cast<uint64_t>(d[0]) | (static_cast<uint64_t>(d[1]) << g);
        r_pow = 1ull << (2 * g);
        if (exact_pos == 3) { low_val |= (static_cast<uint64_t>(d[2]) << (2 * g)); r_pow <<= g; }
        else { high_zero &= (d[2] == 0u); high_max &= (d[2] == mask); }
    } else {
        low_val = static_cast<uint64_t>(d[0]) + static_cast<uint64_t>(d[1]) * rad;
        r_pow = rad * rad;
        if (exact_pos == 3) { low_val += static_cast<uint64_t>(d[2]) * r_pow; r_pow *= rad; }
        else { high_zero &= (d[2] == 0u); high_max &= (d[2] == mask); }
    }
    const int64_t t_borrow = high_zero ? -static_cast<int64_t>(low_val) : INT64_MIN;
    const int64_t t_carry  = high_max  ? static_cast<int64_t>(r_pow - low_val) : INT64_MAX;
    if (high_zero) {
        out = FastCarryMap{carry - 1, t_borrow, high_max ? t_carry : INT64_MAX};
    } else {
        out = FastCarryMap{carry, t_carry, INT64_MAX};
    }
}

// General-base (and power-of-2 fast path) 2-kernel Montgomery-Fold block kernel with optional fused scale_w!
template<bool IsPow2Radix, bool Scaled = false>
__global__ __launch_bounds__(128, 4) void crt_mont_fold_general_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    uint32_t* __restrict__ digits_u32, FastCarryMap* __restrict__ block_maps,
    U128* __restrict__ w_top_out,
    int low, int active, int coeff_count, int num_blocks,
    int g, uint64_t rad, uint64_t rad_recip, int exact_pos, uint64_t D, int c, uint32_t scale_w = 1u) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = static_cast<uint32_t>(rad - 1ull);
    const int g2 = g << 1, g3 = g2 + g;

    int b_start = 0, b_end = 0;
    fold_block_bounds(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    int active_threads = b_len >> 3;
    if (active_threads == 0) active_threads = 1;
    if ((b_len & 7) >= 4 && active_threads < kFoldBlockThreads) ++active_threads;
    const int t_start = tid << 3;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 8);
    const bool is_full8 = (tid < active_threads) && (t_end - t_start == 8);

    // For Pow2Radix: shc_lo/hi hold raw u64 CRT values (16 KB total).
    // For GeneralRadix: sh_lo/hi hold pre-split base-rad uint4 chunks {a0,a1,a2,a3} (32 KB total)!
    __shared__ uint64_t shc_lo[IsPow2Radix ? (kFoldBlockLimbs + 4) : 1];
    __shared__ uint64_t shc_hi[IsPow2Radix ? (kFoldBlockLimbs + 4) : 1];
    __shared__ uint4 sh_lo[IsPow2Radix ? 1 : (kFoldBlockLimbs + 4)];
    __shared__ uint4 sh_hi[IsPow2Radix ? 1 : (kFoldBlockLimbs + 4)];
    __shared__ uint32_t sh_tail[16];
    __shared__ FastCarryMap warp_agg[4];

    const int total_load = b_len + 4;
    for (int k = tid; k < total_load; k += kFoldBlockThreads) {
        const int gi_lo = b_start - 4 + k;
        const int gi_hi = low + gi_lo;
        const uint64_t clo = (gi_lo >= 0 && gi_lo < coeff_count) ? crt2_shoup_fast(r0[gi_lo], r1[gi_lo]) : 0ull;
        const uint64_t chi = (gi_hi >= 0 && gi_hi < coeff_count) ? crt2_shoup_fast(r0[gi_hi], r1[gi_hi]) : 0ull;
        if constexpr (IsPow2Radix) {
            shc_lo[k] = clo; shc_hi[k] = chi;
        } else {
            uint32_t a0=0, a1=0, a2=0, a3=0;
            uint64_t q = divmod_u64_barrett(clo, rad, rad_recip, a0);
            q = divmod_u64_barrett(q, rad, rad_recip, a1);
            q = divmod_u64_barrett(q, rad, rad_recip, a2);
            a3 = static_cast<uint32_t>(q);
            sh_lo[k] = make_uint4(a0, a1, a2, a3);

            q = divmod_u64_barrett(chi, rad, rad_recip, a0);
            q = divmod_u64_barrett(q, rad, rad_recip, a1);
            q = divmod_u64_barrett(q, rad, rad_recip, a2);
            a3 = static_cast<uint32_t>(q);
            sh_hi[k] = make_uint4(a0, a1, a2, a3);
        }
    }
    __syncthreads();

    uint32_t d_reg[8];
    FastCarryMap mp{0, INT64_MAX, INT64_MAX};
    if (tid < active_threads) {
        const int base0 = 4 + t_start;
        const int seg_len = t_end - t_start;
        int64_t carry = (b == 0 && tid == 0 && c == 1)
            ? (Scaled ? (3ll * static_cast<int64_t>(scale_w)) : 3ll) : 0ll;
        const int64_t mul_lo = (c == 1) ? -static_cast<int64_t>(D) : static_cast<int64_t>(D);
        const int64_t sw64 = static_cast<int64_t>(scale_w);

        const bool has_g3 = (g < 20);
        auto relax_step_pow2 = [&](int idx, uint64_t& c1, uint64_t& c2, uint64_t& c3, uint64_t& s_prev, const uint64_t* shc) -> uint64_t {
            const uint64_t c0 = shc[idx];
            const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (has_g3 ? (c3 >> g3) : 0ull);
            const uint64_t v = (s0 & mask) + (s_prev >> g);
            s_prev = s0; c3 = c2; c2 = c1; c1 = c0;
            return v;
        };
        auto divmod_lt4rad = [rad](uint64_t s0, uint64_t& rem_out) -> uint64_t {
            uint64_t q0 = 0, r = s0;
            const uint64_t two_rad = rad << 1;
            if (r >= two_rad) { r -= two_rad; q0 += 2; }
            if (r >= rad)  { r -= rad;  q0 += 1; }
            rem_out = r;
            return q0;
        };
        auto relax_step_gen = [&](int idx, uint64_t& s_prev_q, const uint4* sh) -> uint64_t {
            const uint64_t s0 = static_cast<uint64_t>(sh[idx].x)
                              + static_cast<uint64_t>(sh[idx - 1].y)
                              + static_cast<uint64_t>(sh[idx - 2].z)
                              + static_cast<uint64_t>(sh[idx - 3].w);
            uint64_t rem0 = 0;
            const uint64_t q0 = divmod_lt4rad(s0, rem0);
            const uint64_t v = rem0 + s_prev_q;
            s_prev_q = q0;
            return v;
        };

        uint64_t lc3=0, lc2=0, lc1=0, ls_prev=0;
        uint64_t hc3=0, hc2=0, hc1=0, hs_prev=0;
        if constexpr (IsPow2Radix) {
            uint64_t lc4 = shc_lo[base0 - 4]; lc3 = shc_lo[base0 - 3]; lc2 = shc_lo[base0 - 2]; lc1 = shc_lo[base0 - 1];
            ls_prev = (lc1 & mask) + ((lc2 >> g) & mask) + ((lc3 >> g2) & mask) + (has_g3 ? (lc4 >> g3) : 0ull);
            uint64_t hc4 = shc_hi[base0 - 4]; hc3 = shc_hi[base0 - 3]; hc2 = shc_hi[base0 - 2]; hc1 = shc_hi[base0 - 1];
            hs_prev = (hc1 & mask) + ((hc2 >> g) & mask) + ((hc3 >> g2) & mask) + (has_g3 ? (hc4 >> g3) : 0ull);
        } else {
            uint64_t dummy = 0;
            const uint64_t ls0 = static_cast<uint64_t>(sh_lo[base0 - 1].x) + sh_lo[base0 - 2].y + sh_lo[base0 - 3].z + sh_lo[base0 - 4].w;
            ls_prev = divmod_lt4rad(ls0, dummy);
            const uint64_t hs0 = static_cast<uint64_t>(sh_hi[base0 - 1].x) + sh_hi[base0 - 2].y + sh_hi[base0 - 3].z + sh_hi[base0 - 4].w;
            hs_prev = divmod_lt4rad(hs0, dummy);
        }

        if (is_full8) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint64_t vlo, vhi;
                if constexpr (IsPow2Radix) {
                    vlo = relax_step_pow2(base0 + m, lc1, lc2, lc3, ls_prev, shc_lo);
                    vhi = relax_step_pow2(base0 + m, hc1, hc2, hc3, hs_prev, shc_hi);
                    const int64_t term = static_cast<int64_t>(vhi) + mul_lo * static_cast<int64_t>(vlo);
                    const int64_t val = (Scaled ? (term * sw64) : term) + carry;
                    d_reg[m] = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                    carry = val >> g;
                } else {
                    vlo = relax_step_gen(base0 + m, ls_prev, sh_lo);
                    vhi = relax_step_gen(base0 + m, hs_prev, sh_hi);
                    const int64_t term = static_cast<int64_t>(vhi) + mul_lo * static_cast<int64_t>(vlo);
                    const int64_t val = (Scaled ? (term * sw64) : term) + carry;
                    uint32_t rem = 0;
                    carry = divmod_i64_barrett(val, rad, rad_recip, rem);
                    d_reg[m] = rem;
                }
            }
            build_fcm_from_8<IsPow2Radix>(d_reg, carry, rad, mask, g, exact_pos, mp);
        } else {
            bool high_zero = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            for (int m = 0; m < seg_len; ++m) {
                uint32_t dm = 0;
                if constexpr (IsPow2Radix) {
                    const uint64_t vlo = relax_step_pow2(base0 + m, lc1, lc2, lc3, ls_prev, shc_lo);
                    const uint64_t vhi = relax_step_pow2(base0 + m, hc1, hc2, hc3, hs_prev, shc_hi);
                    const int64_t term = static_cast<int64_t>(vhi) + mul_lo * static_cast<int64_t>(vlo);
                    const int64_t val = (Scaled ? (term * sw64) : term) + carry;
                    dm = static_cast<uint32_t>(val & static_cast<int64_t>(mask));
                    carry = val >> g;
                } else {
                    const uint64_t vlo = relax_step_gen(base0 + m, ls_prev, sh_lo);
                    const uint64_t vhi = relax_step_gen(base0 + m, hs_prev, sh_hi);
                    const int64_t term = static_cast<int64_t>(vhi) + mul_lo * static_cast<int64_t>(vlo);
                    const int64_t val = (Scaled ? (term * sw64) : term) + carry;
                    carry = divmod_i64_barrett(val, rad, rad_recip, dm);
                }
                sh_tail[m] = dm;
                if (m < exact_pos) { low_val += static_cast<uint64_t>(dm) * r_pow; r_pow *= rad; }
                else { high_zero &= (dm == 0u); high_max &= (dm == mask); }
            }
            const int64_t t_borrow = high_zero ? -static_cast<int64_t>(low_val) : INT64_MIN;
            const int64_t t_carry  = high_max  ? static_cast<int64_t>(r_pow - low_val) : INT64_MAX;
            mp = high_zero ? FastCarryMap{carry - 1, t_borrow, high_max ? t_carry : INT64_MAX}
                           : FastCarryMap{carry, t_carry, INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    if (warp == 0) {
        FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0, INT64_MAX, INT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            FastCarryMap prev = shfl_up_fcm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_fcm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < active_threads) {
        int64_t cin = 0;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0);
        if (is_full8) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint32_t d = d_reg[m];
                if (cin != 0) {
                    const int64_t val = static_cast<int64_t>(d) + cin;
                    if constexpr (IsPow2Radix) { d = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                    else { cin = divmod_i64_barrett(val, rad, rad_recip, d); }
                }
                digits_u32[b_start + t_start + m] = d;
            }
        } else {
            const int seg_len = t_end - t_start;
            for (int m = 0; m < seg_len; ++m) {
                uint32_t d = sh_tail[m];
                if (cin != 0) {
                    const int64_t val = static_cast<int64_t>(d) + cin;
                    if constexpr (IsPow2Radix) { d = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                    else { cin = divmod_i64_barrett(val, rad, rad_recip, d); }
                }
                digits_u32[b_start + t_start + m] = d;
            }
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }

    if (b == num_blocks - 1 && tid == 0) {
        const int top_d = active - low;
        const int tail_len = 2 * top_d + 3;
        U128 w_top{0, 0};
        for (int j = tail_len - 1; j >= 0; --j) {
            const int idx = 2 * low + j;
            uint64_t c0 = (idx >= 0 && idx < coeff_count) ? crt2_shoup_fast(r0[idx], r1[idx]) : 0ull;
            uint64_t c1 = (idx - 1 >= 0 && idx - 1 < coeff_count) ? crt2_shoup_fast(r0[idx - 1], r1[idx - 1]) : 0ull;
            uint64_t c2 = (idx - 2 >= 0 && idx - 2 < coeff_count) ? crt2_shoup_fast(r0[idx - 2], r1[idx - 2]) : 0ull;
            uint64_t c3 = (idx - 3 >= 0 && idx - 3 < coeff_count) ? crt2_shoup_fast(r0[idx - 3], r1[idx - 3]) : 0ull;
            uint64_t c4 = (idx - 4 >= 0 && idx - 4 < coeff_count) ? crt2_shoup_fast(r0[idx - 4], r1[idx - 4]) : 0ull;
            uint64_t vj = 0;
            if constexpr (IsPow2Radix) {
                const uint64_t s0 = (c0 & mask) + ((c1 >> g) & mask) + ((c2 >> g2) & mask) + (c3 >> g3);
                const uint64_t s1 = (c1 & mask) + ((c2 >> g) & mask) + ((c3 >> g2) & mask) + (c4 >> g3);
                vj = (s0 & mask) + (s1 >> g);
                w_top = u128_shl(w_top, g);
            } else {
                auto split_c = [&](uint64_t cv, uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
                    uint64_t q = divmod_u64_barrett(cv, rad, rad_recip, x0);
                    q = divmod_u64_barrett(q, rad, rad_recip, x1);
                    q = divmod_u64_barrett(q, rad, rad_recip, x2);
                    x3 = static_cast<uint32_t>(q);
                };
                uint32_t a0,a1,a2,a3, b0,b1,b2,b3, d0,d1,d2,d3, e0,e1,e2,e3, f0,f1,f2,f3;
                split_c(c0, a0,a1,a2,a3); split_c(c1, b0,b1,b2,b3);
                split_c(c2, d0,d1,d2,d3); split_c(c3, e0,e1,e2,e3); split_c(c4, f0,f1,f2,f3);
                const uint64_t s0 = static_cast<uint64_t>(a0) + b1 + d2 + e3;
                const uint64_t s1 = static_cast<uint64_t>(b0) + d1 + e2 + f3;
                uint32_t r0v = 0, r1v = 0;
                divmod_u64_barrett(s0, rad, rad_recip, r0v);
                const uint64_t q1v = divmod_u64_barrett(s1, rad, rad_recip, r1v);
                vj = static_cast<uint64_t>(r0v) + q1v;
                w_top = u128_mul_u64(w_top, rad);
            }
            w_top = u128_add_u64(w_top, vj);
        }
        if constexpr (Scaled) {
            w_top = u128_mul_u64(w_top, static_cast<uint64_t>(scale_w));
            if (c == 1) w_top = u128_add_u64(w_top, 3ull * static_cast<uint64_t>(scale_w) * D);
        } else {
            if (c == 1) w_top = u128_add_u64(w_top, 3ull * D);
        }
        *w_top_out = w_top;
    }
}

// Fast 1-kernel in-place multiply by small witness w (2..2^30-1) modulo N = D*M + c!
template<bool IsPow2Radix>
__global__ __launch_bounds__(128, 6) void mul_small_block_kernel(
    uint32_t* __restrict__ digits_u32, FastCarryMap* __restrict__ block_maps,
    U128* __restrict__ w_top_out,
    int low, int active, int num_blocks,
    int g, uint64_t rad, uint64_t rad_recip, int exact_pos, uint32_t witness) {
    const int b = blockIdx.x;
    if (b >= num_blocks) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = static_cast<uint32_t>(rad - 1ull);

    int b_start = 0, b_end = 0;
    fold_block_bounds(b, num_blocks, low, b_start, b_end);
    const int b_len = b_end - b_start;
    int active_threads = b_len >> 3;
    if (active_threads == 0) active_threads = 1;
    if ((b_len & 7) >= 4 && active_threads < kFoldBlockThreads) ++active_threads;
    const int t_start = tid << 3;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 8);
    const bool is_full8 = (tid < active_threads) && (t_end - t_start == 8);

    __shared__ uint32_t sh_tail[16];
    __shared__ FastCarryMap warp_agg[4];

    uint32_t d_reg[8];
    FastCarryMap mp{0, INT64_MAX, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0;
        if (is_full8) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint64_t val = static_cast<uint64_t>(digits_u32[b_start + t_start + m]) * witness + static_cast<uint64_t>(carry);
                if constexpr (IsPow2Radix) { d_reg[m] = static_cast<uint32_t>(val & mask); carry = static_cast<int64_t>(val >> g); }
                else { uint32_t rem = 0; carry = static_cast<int64_t>(divmod_u64_barrett(val, rad, rad_recip, rem)); d_reg[m] = rem; }
            }
            build_fcm_from_8<IsPow2Radix>(d_reg, carry, rad, mask, g, exact_pos, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_zero = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            for (int m = 0; m < seg_len; ++m) {
                const uint64_t val = static_cast<uint64_t>(digits_u32[b_start + t_start + m]) * witness + static_cast<uint64_t>(carry);
                uint32_t dm = 0;
                if constexpr (IsPow2Radix) { dm = static_cast<uint32_t>(val & mask); carry = static_cast<int64_t>(val >> g); }
                else { carry = static_cast<int64_t>(divmod_u64_barrett(val, rad, rad_recip, dm)); }
                sh_tail[m] = dm;
                if (m < exact_pos) { low_val += static_cast<uint64_t>(dm) * r_pow; r_pow *= rad; }
                else { high_zero &= (dm == 0u); high_max &= (dm == mask); }
            }
            const int64_t t_borrow = high_zero ? -static_cast<int64_t>(low_val) : INT64_MIN;
            const int64_t t_carry  = high_max  ? static_cast<int64_t>(r_pow - low_val) : INT64_MAX;
            mp = high_zero ? FastCarryMap{carry - 1, t_borrow, high_max ? t_carry : INT64_MAX}
                           : FastCarryMap{carry, t_carry, INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    const int num_warps = (active_threads + 31) >> 5;
    const int last_lane = min(31, active_threads - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();
    if (warp == 0) {
        FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0, INT64_MAX, INT64_MAX};
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            FastCarryMap prev = shfl_up_fcm(wa, off);
            if (lane >= off && lane < num_warps) wa = compose_fcm(prev, wa);
        }
        if (lane < num_warps) warp_agg[lane] = wa;
    }
    __syncthreads();
    FastCarryMap total_incl = (warp > 0 && tid < active_threads) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (tid < active_threads) {
        int64_t cin = 0;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0);
        if (is_full8) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint32_t d = d_reg[m];
                if (cin != 0) {
                    const int64_t val = static_cast<int64_t>(d) + cin;
                    if constexpr (IsPow2Radix) { d = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                    else { cin = divmod_i64_barrett(val, rad, rad_recip, d); }
                }
                digits_u32[b_start + t_start + m] = d;
            }
        } else {
            const int seg_len = t_end - t_start;
            for (int m = 0; m < seg_len; ++m) {
                uint32_t d = sh_tail[m];
                if (cin != 0) {
                    const int64_t val = static_cast<int64_t>(d) + cin;
                    if constexpr (IsPow2Radix) { d = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                    else { cin = divmod_i64_barrett(val, rad, rad_recip, d); }
                }
                digits_u32[b_start + t_start + m] = d;
            }
        }
        if (tid == active_threads - 1) block_maps[b] = total_incl;
    }
    if (b == num_blocks - 1 && tid == 0) {
        U128 w_top{0, 0};
        for (int j = active - low - 1; j >= 0; --j) {
            if constexpr (IsPow2Radix) w_top = u128_shl(w_top, g);
            else w_top = u128_mul_u64(w_top, rad);
            w_top = u128_add_u64(w_top, static_cast<uint64_t>(digits_u32[low + j]) * witness);
        }
        *w_top_out = w_top;
    }
}

template<bool IsPow2Radix>
__global__ void resolve_and_patch_general_kernel(
    uint32_t* __restrict__ digits_u32, FastCarryMap* __restrict__ block_maps,
    const U128* __restrict__ w_top_in,
    int low, int active, int num_blocks,
    int g, uint64_t rad, uint64_t rad_recip, uint64_t D, uint64_t D_recip, int c) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t mask = static_cast<uint32_t>(rad - 1ull);
    __shared__ FastCarryMap warp_agg[32];
    __shared__ int64_t sh_wrap_delta;

    auto finish_top = [&](FastCarryMap total_map) {
        const int64_t carry_end = eval_fcm(total_map, 0);
        const U128 c_out = u128_add_i64(*w_top_in, carry_end);
        uint64_t q_top = 0, r_top = 0;
        int64_t wrap_delta = 0;
        if (c == -1) {
            u128_divmod_u64_barrett(c_out, D, D_recip, q_top, r_top);
            wrap_delta = static_cast<int64_t>(q_top);
        } else {
            if (c_out.hi == 0 && c_out.lo == 0) {
                q_top = 0; r_top = 0; wrap_delta = 0;
            } else {
                const U128 c_minus_1 = u128_add_i64(c_out, -1);
                u128_divmod_u64_barrett(c_minus_1, D, D_recip, q_top, r_top);
                r_top += 1;
                wrap_delta = -static_cast<int64_t>(q_top);
            }
        }
        sh_wrap_delta = wrap_delta;
        const int64_t extra_wrap = eval_fcm(total_map, wrap_delta) - carry_end;
        uint64_t r_final = static_cast<uint64_t>(static_cast<int64_t>(r_top) + extra_wrap);
        for (int j = 0; j < active - low; ++j) {
            if constexpr (IsPow2Radix) {
                digits_u32[low + j] = static_cast<uint32_t>(r_final & mask);
                r_final >>= g;
            } else {
                uint32_t rem = 0;
                r_final = divmod_u64_barrett(r_final, rad, rad_recip, rem);
                digits_u32[low + j] = rem;
            }
        }
    };

    if (num_blocks <= 1024) {
        const int num_warps = (num_blocks + 31) >> 5;
        FastCarryMap v = (tid < num_blocks) ? block_maps[tid] : FastCarryMap{0, INT64_MAX, INT64_MAX};
        FastCarryMap wscan = warp_scan_fcm(v, lane);
        const int last_lane = min(31, num_blocks - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (warp == 0) {
            FastCarryMap wa = (lane < num_warps) ? warp_agg[lane] : FastCarryMap{0, INT64_MAX, INT64_MAX};
            wa = warp_scan_fcm(wa, lane);
            if (lane < num_warps) warp_agg[lane] = wa;
            if (lane == num_warps - 1) finish_top(wa);
        }
        __syncthreads();
        FastCarryMap total_incl = (warp > 0 && tid < num_blocks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
        FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
        if (tid < num_blocks) {
            const int64_t wrap_delta = sh_wrap_delta;
            int64_t cin = wrap_delta;
            if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, wrap_delta);
            if (cin != 0) {
                int b_start = 0, b_end = 0;
                fold_block_bounds(tid, num_blocks, low, b_start, b_end);
                for (int i = b_start; i < b_end && cin != 0; ++i) {
                    const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
                    if constexpr (IsPow2Radix) { digits_u32[i] = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                    else { uint32_t rem = 0; cin = divmod_i64_barrett(val, rad, rad_recip, rem); digits_u32[i] = rem; }
                }
            }
        }
    } else {
        if (tid == 0) {
            for (int i = 1; i < num_blocks; ++i) block_maps[i] = compose_fcm(block_maps[i - 1], block_maps[i]);
            finish_top(block_maps[num_blocks - 1]);
        }
        __syncthreads();
        const int64_t wrap_delta = sh_wrap_delta;
        for (int blk = tid; blk < num_blocks; blk += blockDim.x) {
            int64_t cin = (blk == 0) ? wrap_delta : eval_fcm(block_maps[blk - 1], wrap_delta);
            if (cin == 0) continue;
            int b_start = 0, b_end = 0;
            fold_block_bounds(blk, num_blocks, low, b_start, b_end);
            for (int i = b_start; i < b_end && cin != 0; ++i) {
                const int64_t val = static_cast<int64_t>(digits_u32[i]) + cin;
                if constexpr (IsPow2Radix) { digits_u32[i] = static_cast<uint32_t>(val & static_cast<int64_t>(mask)); cin = val >> g; }
                else { uint32_t rem = 0; cin = divmod_i64_barrett(val, rad, rad_recip, rem); digits_u32[i] = rem; }
            }
        }
    }
}

struct GeneralPlan {
    int g = 0, low = 0, top_d = 0, active = 0, outer_m = 1, pow2_log = 0, len = 0, exact_pos = 3;
    bool is_pow2_radix = false;
    uint64_t radix = 0, D = 0;
};

inline bool select_general_plan(uint64_t k, uint64_t b, uint64_t n, int force_g, GeneralPlan& out) {
    if (k == 0 || b < 2 || n < 128 || b > 900000000ull) return false;
    int best_L = std::numeric_limits<int>::max();
    GeneralPlan best{};
    const bool is_b2 = (b == 2);

    // Enumerate candidate g where radix = b^g is in [16384, 2^25] (or g=1 if b >= 16384)
    uint64_t rad = 1;
    for (int cg = 1; cg <= 32; ++cg) {
        if (rad > (1ull << 25) / b) break;
        rad *= b;
        if (force_g > 0 && cg != force_g) continue;
        if (force_g == 0 && rad < 16384ull && rad <= (1ull << 25) / b) continue;
        if (rad >= (1ull << 25)) break;
        const uint64_t clow = n / static_cast<uint64_t>(cg);
        if (clow < 8 || clow > (1ull << 20)) continue;
        const int crem = static_cast<int>(n % static_cast<uint64_t>(cg));
        uint64_t brem = 1;
        bool ov = false;
        for (int i = 0; i < crem; ++i) {
            if (brem > UINT32_MAX / b) { ov = true; break; }
            brem *= b;
        }
        if (ov || k > UINT32_MAX / brem) continue;
        const uint64_t cD = k * brem;
        if (cD == 0 || cD >= (1ull << 32)) continue;
        int ctop = 1;
        uint64_t tmp = cD;
        while (tmp >= rad) { tmp /= rad; ++ctop; }
        const uint64_t cact = clow + ctop;
        if (cact > (1ull << 20)) continue;
        const uint64_t max_d = rad - 1ull;
        const uint64_t sq_d = max_d * max_d;
        if (cact >= (kP0P1 + sq_d - 1ull) / sq_d) continue;
        if (cact * sq_d >= kP0P1) continue;
        const int ep = (rad >= 131072ull) ? 2 : 3;
        // Check r_pow = rad^ep fits in int64 (> 2^34 and < 2^62)
        if (ep == 3 && rad > 1600000ull) continue;
        const int ms[3] = {1, 3, 5};
        for (int mi = 0; mi < 3; ++mi) {
            int om = ms[mi];
            int s = (2 * cact >= 2048) ? 11 : 7;
            while (static_cast<uint64_t>(om) * (1ull << s) < 2 * cact) ++s;
            if (s > 21) continue;
            const int L = om * (1 << s);
            if (L < best_L || (L == best_L && om < best.outer_m) ||
                (L == best_L && om == best.outer_m && cg > best.g)) {
                best_L = L;
                best.g = cg; best.low = static_cast<int>(clow); best.top_d = ctop;
                best.active = static_cast<int>(cact); best.outer_m = om; best.pow2_log = s;
                best.len = L; best.exact_pos = ep; best.is_pow2_radix = is_b2;
                best.radix = rad; best.D = cD;
            }
        }
    }
    if (best_L == std::numeric_limits<int>::max()) return false;
    out = best;
    return true;
}

inline cpp_int fast_pow_u64(uint64_t b, uint64_t n) {
    cpp_int r = 1, base = b;
    while (n) {
        if (n & 1ull) r = fast_redc::fast_mul_cpu(r, base);
        n >>= 1;
        if (n) base = fast_redc::fast_mul_cpu(base, base);
    }
    return r;
}

// Fast divide-and-conquer base-rad conversion to cpp_int (uses fast_mul_cpu!)
inline cpp_int digits_to_cpp_int(const std::vector<uint32_t>& d, int count, uint64_t rad, bool is_pow2, int g) {
    if (is_pow2) {
        std::vector<uint32_t> sub(d.begin(), d.begin() + count);
        return limbs_to_z(sub, g);
    }
    // Divide and conquer: sum_{i=l}^{r-1} d[i] * rad^(i-l)
    std::vector<cpp_int> pows;
    pows.push_back(cpp_int(rad));
    auto get_pow = [&](size_t span) -> cpp_int {
        cpp_int res = 1;
        size_t bit = 0;
        while (span) {
            while (pows.size() <= bit) pows.push_back(fast_redc::fast_mul_cpu(pows.back(), pows.back()));
            if (span & 1) res = fast_redc::fast_mul_cpu(res, pows[bit]);
            span >>= 1; ++bit;
        }
        return res;
    };
    std::function<cpp_int(int, int)> rec = [&](int l, int r) -> cpp_int {
        if (r - l <= 16) {
            cpp_int v = 0;
            for (int i = r - 1; i >= l; --i) v = v * rad + d[i];
            return v;
        }
        int mid = l + (r - l) / 2;
        cpp_int lo = rec(l, mid), hi = rec(mid, r);
        return hi == 0 ? lo : (lo + fast_redc::fast_mul_cpu(hi, get_pow(static_cast<size_t>(mid - l))));
    };
    return rec(0, count);
}

// Canonicalize redundant base-rad digits (in [0, (D+1)*M)) modulo N = D*M + c in O(active) on host!
inline int canonicalize_general(std::vector<uint32_t>& d, int low, int active, uint64_t rad, uint64_t D, int c) {
    auto cmp_n = [&]() -> int {
        // N has digits: d[low..active-1] = D (for c=+1), or D-1 with low limbs = rad-1 (for c=-1)
        uint64_t top_v = 0;
        for (int i = active - 1; i >= low; --i) top_v = top_v * rad + d[i];
        if (c == 1) {
            if (top_v != D) return (top_v > D) ? 1 : -1;
            // Compare low limbs against 1
            for (int i = low - 1; i >= 1; --i) if (d[i] != 0) return 1;
            return (d[0] > 1) ? 1 : (d[0] == 1 ? 0 : -1);
        } else {
            if (top_v != D - 1) return (top_v > D - 1) ? 1 : -1;
            for (int i = low - 1; i >= 0; --i) if (d[i] != rad - 1) return -1;
            return 0;
        }
    };
    auto sub_n = [&]() {
        int64_t borrow = (c == 1) ? 1 : 0;
        for (int i = 0; i < low; ++i) {
            int64_t ni = (c == 1) ? 0 : static_cast<int64_t>(rad - 1);
            int64_t v = static_cast<int64_t>(d[i]) - ni - borrow;
            if (v < 0) { v += static_cast<int64_t>(rad); borrow = 1; }
            else borrow = 0;
            d[i] = static_cast<uint32_t>(v);
        }
        uint64_t top_v = 0;
        for (int i = active - 1; i >= low; --i) top_v = top_v * rad + d[i];
        uint64_t n_top = (c == 1) ? D : (D - 1);
        uint64_t res = top_v - n_top - static_cast<uint64_t>(borrow);
        for (int i = low; i < active; ++i) { d[i] = static_cast<uint32_t>(res % rad); res /= rad; }
    };
    int subs = 0;
    while (cmp_n() >= 0) { sub_n(); ++subs; }
    return subs;
}

struct FastGeneralEngine {
    GeneralPlan cfg;
    int c = -1;
    int num_blocks = 1;
    uint64_t rad_recip = 0, D_recip = 0;
    NttPlan ntt;
    std::vector<void*> allocs;
    uint32_t *digits_u32 = nullptr, *r0 = nullptr, *r1 = nullptr;
    FastCarryMap* block_maps = nullptr;
    U128* w_top_dev = nullptr;

    template<typename T>
    T* dmalloc(size_t cnt) {
        T* p = nullptr; fast_redc::ck(cudaMalloc(&p, cnt * sizeof(T)), "gprps dmalloc");
        allocs.push_back(p); return p;
    }

    void init(const GeneralPlan& plan, int sign_c) {
        cfg = plan; c = sign_c;
        rad_recip = UINT64_MAX / cfg.radix;
        D_recip = UINT64_MAX / cfg.D;
        num_blocks = std::max(1, (cfg.low + kFoldBlockLimbs - 1) / kFoldBlockLimbs);
        ntt.init(cfg.outer_m, cfg.pow2_log, allocs);
        digits_u32 = dmalloc<uint32_t>(cfg.active);
        r0 = dmalloc<uint32_t>(cfg.len);
        r1 = dmalloc<uint32_t>(cfg.len);
        block_maps = dmalloc<FastCarryMap>(num_blocks);
        w_top_dev = dmalloc<U128>(1);
    }
    ~FastGeneralEngine() { for (void* p : allocs) cudaFree(p); }

    int rth() const { return std::max(32, std::min(1024, ((num_blocks + 31) / 32) * 32)); }

    bool can_fuse_scale_w(uint32_t w32) const {
        if (w32 < 2u) return false;
        using u128_t = boost::multiprecision::uint128_t;
        const uint64_t r_pow = (cfg.exact_pos == 2)
            ? (cfg.radix * cfg.radix)
            : (cfg.radix * cfg.radix * cfg.radix);
        const u128_t max_val = u128_t(w32) * (cfg.D + 2ull) * (cfg.radix + 16ull);
        const u128_t max_carry = u128_t(w32) * (cfg.D + 16ull) * 4ull;
        const u128_t max_wtop = u128_t(w32) * (cfg.D + 2ull) * (cfg.D + 2ull);
        return (max_val < (u128_t(1) << 61)) &&
               (max_carry < u128_t(r_pow)) &&
               (max_wtop < u128_t(cfg.D) * (1ull << 61));
    }

    void launch_square(cudaStream_t stream) const {
        ntt.convolve<true, 1>(digits_u32, r0, r1, nullptr, nullptr, cfg.active, stream);
        if (cfg.is_pow2_radix) {
            crt_mont_fold_general_kernel<true, false><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c, 1u);
            resolve_and_patch_general_kernel<true><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        } else {
            crt_mont_fold_general_kernel<false, false><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c, 1u);
            resolve_and_patch_general_kernel<false><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        }
    }

    void launch_square_scaled(uint32_t scale_w, cudaStream_t stream) const {
        ntt.convolve<true, 1>(digits_u32, r0, r1, nullptr, nullptr, cfg.active, stream);
        if (cfg.is_pow2_radix) {
            crt_mont_fold_general_kernel<true, true><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c, scale_w);
            resolve_and_patch_general_kernel<true><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        } else {
            crt_mont_fold_general_kernel<false, true><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c, scale_w);
            resolve_and_patch_general_kernel<false><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        }
    }

    void launch_mul_cached(const uint32_t* m0, const uint32_t* m1, cudaStream_t stream) const {
        ntt.convolve<false, 1>(digits_u32, r0, r1, m0, m1, cfg.active, stream);
        if (cfg.is_pow2_radix) {
            crt_mont_fold_general_kernel<true><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c);
            resolve_and_patch_general_kernel<true><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        } else {
            crt_mont_fold_general_kernel<false><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                r0, r1, digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, 2 * cfg.active - 1,
                num_blocks, cfg.g, cfg.radix, rad_recip, cfg.exact_pos, cfg.D, c);
            resolve_and_patch_general_kernel<false><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        }
    }

    void launch_mul_small(uint32_t witness, cudaStream_t stream) const {
        if (cfg.is_pow2_radix) {
            mul_small_block_kernel<true><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.exact_pos, witness);
            resolve_and_patch_general_kernel<true><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        } else {
            mul_small_block_kernel<false><<<num_blocks, kFoldBlockThreads, 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.exact_pos, witness);
            resolve_and_patch_general_kernel<false><<<1, rth(), 0, stream>>>(
                digits_u32, block_maps, w_top_dev, cfg.low, cfg.active, num_blocks,
                cfg.g, cfg.radix, rad_recip, cfg.D, D_recip, c);
        }
    }

    // Encode ordinary 1 into Montgomery domain: tilde(1) = M mod N = radix^low mod N
    // Notice D*M + c = N -> M = (N - c) / D? No! Simply put 1 in limb `low`?
    // Wait: M = 1 * radix^low!
    // Check: 0 <= M < (D+1)*M (since D >= 1 -> M <= D*M < (D+1)*M)!!
    // SO ORDINARY 1 IN MONTGOMERY FORM IS LITERALLY digits[low] = 1, ALL OTHER DIGITS = 0!!
    void upload_mont_one(cudaStream_t stream) const {
        std::vector<uint32_t> h(cfg.active, 0u);
        h[cfg.low] = 1u;
        fast_redc::ck(cudaMemcpyAsync(digits_u32, h.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, stream), "up mont1");
    }

    // Decode Montgomery state back to ordinary residue mod N: multiply by ordinary 1 via 1 REDC fold!
    // Wait: REDC(X_mont * 1) = REDC(X_mont)! Simply convolve X_mont with cached NTT(1) (which is all 1s!) ->
    // OR EVEN SIMPLER: cache NTT(d_ord1) once and call launch_mul_cached!
    void decode_to_host(std::vector<uint32_t>& out, cudaStream_t stream) {
        std::vector<uint32_t> ord1(cfg.active, 0u); ord1[0] = 1u;
        uint32_t *d_o1 = nullptr, *c0 = nullptr, *c1 = nullptr;
        fast_redc::ck(cudaMalloc(&d_o1, static_cast<size_t>(cfg.active) * 4), "dec o1");
        fast_redc::ck(cudaMalloc(&c0, static_cast<size_t>(cfg.len) * 4), "dec c0");
        fast_redc::ck(cudaMalloc(&c1, static_cast<size_t>(cfg.len) * 4), "dec c1");
        fast_redc::ck(cudaMemcpyAsync(d_o1, ord1.data(), static_cast<size_t>(cfg.active) * 4, cudaMemcpyHostToDevice, stream), "dec cp");
        ntt.cache<1>(d_o1, c0, c1, cfg.active, stream);
        launch_mul_cached(c0, c1, stream);
        out.resize(cfg.active);
        fast_redc::ck(cudaMemcpyAsync(out.data(), digits_u32, static_cast<size_t>(cfg.active) * 4, cudaMemcpyDeviceToHost, stream), "dec dl");
        fast_redc::ck(cudaStreamSynchronize(stream), "dec sync");
        cudaFree(c1); cudaFree(c0); cudaFree(d_o1);
    }
};

} // namespace gprps_fast
