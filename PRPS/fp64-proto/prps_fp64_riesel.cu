/*
 * PRPS FP64 Riesel Production Engine v3.3 (V100 sm_70 / P100 sm_60 / A100 sm_80 / H100 sm_90)
 * Native IEEE-754 FP64 2-Pass IBDWT for N = k*2^n - 1 (Riesel)
 * Full PRPS 3.0 CLI, SHA-256 Atomic Checkpoints (Single + Heterogeneous Batch + .points),
 * Gerbicz-Li Error Checking & Rollback, Automatic FFT Upshift (max_err >= 0.38),
 * PRPS_POINTS / GPU Shamir PRPS_CERT / 22-file prst-compatible PRPS_PROOFNOTES (Single + Batch),
 * BlockingSync zero-spin host wait & --plan-batch auto batch planner.
 * Copyright (C) 2026 AstralPrisma (A.P.)
 */

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#ifndef CARVEOUT_LOW
#define CARVEOUT_LOW -1
#endif
#ifndef FMA_DFT8
#define FMA_DFT8 0
#endif
#ifndef FMA_MIXED
#define FMA_MIXED 1
#endif
#ifndef REAL_SPLIT_V3
#define REAL_SPLIT_V3 1
#endif
#ifndef TW_MODE
#define TW_MODE 1   // 0=geom7, 1=geom3(reset@k=4), 2=exact 2-lo/4-lo tw_get
#endif
#ifndef FAST_ERR
#define FAST_ERR 1
#endif
#ifndef TILE_2X4
#define TILE_2X4 0
#endif
#ifndef SWZ_COL
#define SWZ_COL 1
#endif
#ifndef D_PAD
#define D_PAD 0
#endif
#ifndef TS256_TP4
#define TS256_TP4 1
#endif

#define CK(x) do { \
    cudaError_t _err = (x); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

static bool prps_use_spin_sync() {
    static bool spin = []() {
        const char* e = std::getenv("PRPS_SPIN_SYNC");
        return (e && std::strcmp(e, "1") == 0);
    }();
    return spin;
}

static unsigned int prps_event_flags() {
    return prps_use_spin_sync() ? cudaEventDisableTiming
                                : (cudaEventDisableTiming | cudaEventBlockingSync);
}

static void init_cuda_blocking_sync() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (prps_use_spin_sync()) return;
        cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        if (err != cudaSuccess && err != cudaErrorSetOnActiveProcess) {
            fprintf(stderr, "warn: cudaSetDeviceFlags(BlockingSync): %s\n", cudaGetErrorString(err));
        }
        (void)cudaGetLastError();
    });
}

using cpx = double2;

__device__ __forceinline__ cpx cadd(cpx a, cpx b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ cpx csub(cpx a, cpx b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ cpx cmul(cpx a, cpx b) {
    return make_double2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ cpx cmul_conj(cpx a, cpx b) {
    return make_double2(fma(a.x, b.x, a.y * b.y), fma(a.y, b.x, -a.x * b.y));
}
__device__ __forceinline__ cpx cconj(cpx a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ cpx mul_neg_i(cpx a) { return make_double2(a.y, -a.x); }
__device__ __forceinline__ cpx mul_pos_i(cpx a) { return make_double2(-a.y, a.x); }

static constexpr double SQRT1_2 = 0.707106781186547524400844362104849039;
static constexpr double C3_RE   = -0.5;
static constexpr double C3_IM   = 0.866025403784438646763723170752936183;
static constexpr double C5_M1   = -0.25;
static constexpr double C5_M2   = 0.559016994374947424102293417182819059;
static constexpr double C5_S1   = 0.951056516295153572116439333379382143;
static constexpr double C5_S2   = 0.587785252292473129168705954639072769;
static constexpr double C5_R    = 0.618033988749894848204586834365638118;
static constexpr double RND_BIG = 6755399441055744.0; // 1.5 * 2^52

template<int BarId>
__device__ __forceinline__ void bar_sync_64_c() {
    asm volatile("bar.sync %0, 64;" :: "n"(BarId) : "memory");
}
__device__ __forceinline__ void bar_sync_64_dyn(uint32_t bar_id) {
    switch (bar_id) {
        case 1: asm volatile("bar.sync 1, 64;" ::: "memory"); break;
        case 2: asm volatile("bar.sync 2, 64;" ::: "memory"); break;
        case 3: asm volatile("bar.sync 3, 64;" ::: "memory"); break;
        default: asm volatile("bar.sync 4, 64;" ::: "memory"); break;
    }
}
__device__ __forceinline__ void bar_sync_128_c1() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void bar_sync_128_c2() { asm volatile("bar.sync 2, 128;" ::: "memory"); }

struct TwiddleTable {
    const cpx* __restrict__ hi;
    const cpx* __restrict__ lo;
};
__device__ __forceinline__ cpx tw_get(const TwiddleTable& tw, uint32_t u) {
    return cmul(__ldg(&tw.hi[u >> 8]), __ldg(&tw.lo[u & 255u]));
}

// ---- Butterflies (Independent FMA_DFT8 & FMA_MIXED toggles!) ----
__device__ __forceinline__ void dft2(cpx& a, cpx& b) { cpx t = cadd(a, b); b = csub(a, b); a = t; }

template<bool Inv>
__device__ __forceinline__ void dft4(cpx& x0, cpx& x1, cpx& x2, cpx& x3) {
    cpx a0 = cadd(x0, x2), a2 = csub(x0, x2);
    cpx a1 = cadd(x1, x3), a3 = csub(x1, x3);
    a3 = Inv ? mul_pos_i(a3) : mul_neg_i(a3);
    x0 = cadd(a0, a1); x2 = csub(a0, a1);
    x1 = cadd(a2, a3); x3 = csub(a2, a3);
}

template<bool Inv>
__device__ __forceinline__ void dft8(cpx x[8]) {
    cpx a0 = cadd(x[0], x[4]), a4 = csub(x[0], x[4]);
    cpx a1 = cadd(x[1], x[5]), a5 = csub(x[1], x[5]);
    cpx a2 = cadd(x[2], x[6]), a6 = csub(x[2], x[6]);
    cpx a3 = cadd(x[3], x[7]), a7 = csub(x[3], x[7]);
    dft4<Inv>(a0, a1, a2, a3);
#if FMA_DFT8
    a6 = Inv ? mul_pos_i(a6) : mul_neg_i(a6);
    cpx t0 = cadd(a4, a6), t2 = csub(a4, a6);
    cpx p = cadd(a5, a7), m = csub(a5, a7);
    if constexpr (!Inv) {
        double u1x = m.x + p.y, u1y = m.y - p.x;
        double u3x = p.y - m.x, u3y = p.x + m.y;
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma( SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
    } else {
        double u1x = m.x - p.y, u1y = p.x + m.y;
        double u3x = m.x + p.y, u3y = p.x - m.y;
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma( SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
    }
    x[0] = a0; x[2] = a1; x[4] = a2; x[6] = a3;
#else
    if constexpr (!Inv) {
        a5 = make_double2((a5.x + a5.y) * SQRT1_2, (a5.y - a5.x) * SQRT1_2);
        a6 = mul_neg_i(a6);
        a7 = make_double2((a7.y - a7.x) * SQRT1_2, (-a7.x - a7.y) * SQRT1_2);
    } else {
        a5 = make_double2((a5.x - a5.y) * SQRT1_2, (a5.x + a5.y) * SQRT1_2);
        a6 = mul_pos_i(a6);
        a7 = make_double2((-a7.x - a7.y) * SQRT1_2, (a7.x - a7.y) * SQRT1_2);
    }
    dft4<Inv>(a4, a5, a6, a7);
    x[0]=a0; x[1]=a4; x[2]=a1; x[3]=a5; x[4]=a2; x[5]=a6; x[6]=a3; x[7]=a7;
#endif
}

template<bool Inv>
__device__ __forceinline__ void dft3(cpx& x0, cpx& x1, cpx& x2) {
    cpx s = cadd(x1, x2), d = csub(x1, x2);
    cpx t0 = cadd(x0, s);
    cpx m1 = make_double2(fma(C3_RE, s.x, x0.x), fma(C3_RE, s.y, x0.y));
    constexpr double im = Inv ? C3_IM : -C3_IM;
    x0 = t0;
#if FMA_MIXED
    x1 = make_double2(fma(-im, d.y, m1.x), fma( im, d.x, m1.y));
    x2 = make_double2(fma( im, d.y, m1.x), fma(-im, d.x, m1.y));
#else
    cpx m2 = make_double2(-im * d.y, im * d.x);
    x1 = cadd(m1, m2); x2 = csub(m1, m2);
#endif
}

template<bool Inv>
__device__ __forceinline__ void dft5(cpx x[5]) {
    cpx s1 = cadd(x[1], x[4]), d1 = csub(x[1], x[4]);
    cpx s2 = cadd(x[2], x[3]), d2 = csub(x[2], x[3]);
    cpx ss = cadd(s1, s2), sd = csub(s1, s2);
    cpx y0 = cadd(x[0], ss);
    cpx m1 = make_double2(fma(C5_M1, ss.x, x[0].x), fma(C5_M1, ss.y, x[0].y));
    constexpr double sa = Inv ? C5_S1 : -C5_S1;
#if FMA_MIXED
    cpx r1 = make_double2(fma( C5_M2, sd.x, m1.x), fma( C5_M2, sd.y, m1.y));
    cpx r2 = make_double2(fma(-C5_M2, sd.x, m1.x), fma(-C5_M2, sd.y, m1.y));
    double t1x = fma(C5_R, d2.x,  d1.x), t1y = fma(C5_R, d2.y,  d1.y);
    double t2x = fma(C5_R, d1.x, -d2.x), t2y = fma(C5_R, d1.y, -d2.y);
    x[0] = y0;
    x[1] = make_double2(fma(-sa, t1y, r1.x), fma( sa, t1x, r1.y));
    x[4] = make_double2(fma( sa, t1y, r1.x), fma(-sa, t1x, r1.y));
    x[2] = make_double2(fma(-sa, t2y, r2.x), fma( sa, t2x, r2.y));
    x[3] = make_double2(fma( sa, t2y, r2.x), fma(-sa, t2x, r2.y));
#else
    cpx m2 = make_double2(C5_M2 * sd.x, C5_M2 * sd.y);
    cpx r1 = cadd(m1, m2), r2 = csub(m1, m2);
    constexpr double sb = Inv ? C5_S2 : -C5_S2;
    cpx i1 = make_double2(-(sa * d1.y + sb * d2.y), (sa * d1.x + sb * d2.x));
    cpx i2 = make_double2(-(sb * d1.y - sa * d2.y), (sb * d1.x - sa * d2.x));
    x[0] = y0; x[1] = cadd(r1, i1); x[4] = csub(r1, i1); x[2] = cadd(r2, i2); x[3] = csub(r2, i2);
#endif
}

template<bool Inv>
__device__ __forceinline__ void dft7(cpx x[7]) {
    static constexpr double C7_1  =  0.623489801858733530525004884004239810;
    static constexpr double C7_2  = -0.222520933956314404288902564496794759;
    static constexpr double C7_3  = -0.900968867902419126236102319507445051;
    static constexpr double S7_2  =  0.974927912181823607018131682993931217;
    static constexpr double R7_12 =  0.801937735804838252472204639014890102;
    static constexpr double R7_32 =  0.445041867912628808577805128993589519;
    cpx s1 = cadd(x[1], x[6]), d1 = csub(x[1], x[6]);
    cpx s2 = cadd(x[2], x[5]), d2 = csub(x[2], x[5]);
    cpx s3 = cadd(x[3], x[4]), d3 = csub(x[3], x[4]);
    cpx y0 = cadd(cadd(x[0], s1), cadd(s2, s3));
    cpx r1 = make_double2(fma(C7_1, s1.x, fma(C7_2, s2.x, fma(C7_3, s3.x, x[0].x))),
                          fma(C7_1, s1.y, fma(C7_2, s2.y, fma(C7_3, s3.y, x[0].y))));
    cpx r2 = make_double2(fma(C7_2, s1.x, fma(C7_3, s2.x, fma(C7_1, s3.x, x[0].x))),
                          fma(C7_2, s1.y, fma(C7_3, s2.y, fma(C7_1, s3.y, x[0].y))));
    cpx r3 = make_double2(fma(C7_3, s1.x, fma(C7_1, s2.x, fma(C7_2, s3.x, x[0].x))),
                          fma(C7_3, s1.y, fma(C7_1, s2.y, fma(C7_2, s3.y, x[0].y))));
    cpx t1 = make_double2(fma(R7_12, d1.x, fma(R7_32, d3.x, d2.x)),
                          fma(R7_12, d1.y, fma(R7_32, d3.y, d2.y)));
    cpx t2 = make_double2(fma(-R7_32, d2.x, fma(-R7_12, d3.x, d1.x)),
                          fma(-R7_32, d2.y, fma(-R7_12, d3.y, d1.y)));
    cpx t3 = make_double2(fma(R7_32, d1.x, fma(-R7_12, d2.x, d3.x)),
                          fma(R7_32, d1.y, fma(-R7_12, d2.y, d3.y)));
    constexpr double im = Inv ? S7_2 : -S7_2;
    x[0] = y0;
    x[1] = make_double2(fma(-im, t1.y, r1.x), fma( im, t1.x, r1.y));
    x[6] = make_double2(fma( im, t1.y, r1.x), fma(-im, t1.x, r1.y));
    x[2] = make_double2(fma(-im, t2.y, r2.x), fma( im, t2.x, r2.y));
    x[5] = make_double2(fma( im, t2.y, r2.x), fma(-im, t2.x, r2.y));
    x[3] = make_double2(fma(-im, t3.y, r3.x), fma( im, t3.x, r3.y));
    x[4] = make_double2(fma( im, t3.y, r3.x), fma(-im, t3.x, r3.y));
}

template<bool Inv>
__device__ __forceinline__ void dft9(cpx x[9]) {
#if FMA_MIXED
    static constexpr double C9_1 =  0.766044443118978013451680908474372700;
    static constexpr double C9_2 =  0.173648177666930414453361208870774135;
    static constexpr double C9_4 = -0.939692620785908316882739654829492792;
    static constexpr double A9_1 =  0.742227198968559043201764779951190576;
    static constexpr double A9_2 =  1.137158042603257479541412067192140967;
    static constexpr double A9_4 =  0.394930843634698602873100981014431454;
    cpx s1 = cadd(x[1], x[8]), d1 = csub(x[1], x[8]);
    cpx s2 = cadd(x[2], x[7]), d2 = csub(x[2], x[7]);
    cpx s3 = cadd(x[3], x[6]), d3 = csub(x[3], x[6]);
    cpx s4 = cadd(x[4], x[5]), d4 = csub(x[4], x[5]);
    cpx u0 = cadd(x[0], s3);
    cpx u1 = cadd(cadd(s1, s2), s4);
    cpx y0 = cadd(u0, u1);
    cpx r3 = make_double2(fma(-0.5, u1.x, u0.x), fma(-0.5, u1.y, u0.y));
    cpx t3 = cadd(csub(d1, d2), d4);
    cpx v0 = make_double2(fma(-0.5, s3.x, x[0].x), fma(-0.5, s3.y, x[0].y));
    cpx r1 = make_double2(fma(C9_1, s1.x, fma(C9_2, s2.x, fma(C9_4, s4.x, v0.x))),
                          fma(C9_1, s1.y, fma(C9_2, s2.y, fma(C9_4, s4.y, v0.y))));
    cpx r2 = make_double2(fma(C9_2, s1.x, fma(C9_4, s2.x, fma(C9_1, s4.x, v0.x))),
                          fma(C9_2, s1.y, fma(C9_4, s2.y, fma(C9_1, s4.y, v0.y))));
    cpx r4 = make_double2(fma(3.0, v0.x, -(r1.x + r2.x)), fma(3.0, v0.y, -(r1.y + r2.y)));
    cpx q1 = make_double2(fma(A9_1, d1.x, fma(A9_2, d2.x, fma(A9_4, d4.x,  d3.x))),
                          fma(A9_1, d1.y, fma(A9_2, d2.y, fma(A9_4, d4.y,  d3.y))));
    cpx q2 = make_double2(fma(A9_2, d1.x, fma(A9_4, d2.x, fma(-A9_1, d4.x, -d3.x))),
                          fma(A9_2, d1.y, fma(A9_4, d2.y, fma(-A9_1, d4.y, -d3.y))));
    cpx q4 = make_double2(fma(3.0, d3.x, q2.x - q1.x), fma(3.0, d3.y, q2.y - q1.y));
    constexpr double im = Inv ? C3_IM : -C3_IM;
    x[0] = y0;
    x[3] = make_double2(fma(-im, t3.y, r3.x), fma( im, t3.x, r3.y));
    x[6] = make_double2(fma( im, t3.y, r3.x), fma(-im, t3.x, r3.y));
    x[1] = make_double2(fma(-im, q1.y, r1.x), fma( im, q1.x, r1.y));
    x[8] = make_double2(fma( im, q1.y, r1.x), fma(-im, q1.x, r1.y));
    x[2] = make_double2(fma(-im, q2.y, r2.x), fma( im, q2.x, r2.y));
    x[7] = make_double2(fma( im, q2.y, r2.x), fma(-im, q2.x, r2.y));
    x[4] = make_double2(fma(-im, q4.y, r4.x), fma( im, q4.x, r4.y));
    x[5] = make_double2(fma( im, q4.y, r4.x), fma(-im, q4.x, r4.y));
#else
    static constexpr double W9_1_RE = 0.766044443118978013451680908474372700;
    static constexpr double W9_1_IM = 0.642787609686539326322643409907263433;
    static constexpr double W9_2_RE = 0.173648177666930414453361208870774135;
    static constexpr double W9_2_IM = 0.984807753012208059366743024589523014;
    static constexpr double W9_4_RE = -0.939692620785908316882739654829492792;
    static constexpr double W9_4_IM = 0.342020143325668733044099614682259581;
    cpx a0 = x[0], a1 = x[3], a2 = x[6];
    cpx b0 = x[1], b1 = x[4], b2 = x[7];
    cpx c0 = x[2], c1 = x[5], c2 = x[8];
    dft3<Inv>(a0, a1, a2); dft3<Inv>(b0, b1, b2); dft3<Inv>(c0, c1, c2);
    constexpr double sgn = Inv ? 1.0 : -1.0;
    b1 = cmul(b1, make_double2(W9_1_RE, sgn * W9_1_IM));
    b2 = cmul(b2, make_double2(W9_2_RE, sgn * W9_2_IM));
    c1 = cmul(c1, make_double2(W9_2_RE, sgn * W9_2_IM));
    c2 = cmul(c2, make_double2(W9_4_RE, sgn * W9_4_IM));
    dft3<Inv>(a0, b0, c0); dft3<Inv>(a1, b1, c1); dft3<Inv>(a2, b2, c2);
    x[0]=a0; x[3]=b0; x[6]=c0; x[1]=a1; x[4]=b1; x[7]=c1; x[2]=a2; x[5]=b2; x[8]=c2;
#endif
}

// ---- Swizzles & Global Layout ----
__device__ __forceinline__ uint32_t swz_pow2(uint32_t i) { return i ^ (i >> 3); }
__device__ __forceinline__ uint32_t swz_col2(uint32_t i, int c2) {
#if SWZ_COL
    return (i ^ (i >> 3)) ^ ((uint32_t)c2 << 3);
#else
    return i ^ (i >> 3);
#endif
}
__device__ __forceinline__ uint32_t swz_col4(uint32_t i, int c4) {
#if SWZ_COL
    return (i ^ (i >> 3)) ^ ((uint32_t)c4 << 2);
#else
    return i ^ (i >> 3);
#endif
}
__device__ __forceinline__ uint32_t swz_col8(uint32_t i, int c8) {
#if SWZ_COL
    return (i ^ (i >> 3)) ^ ((uint32_t)c8 << 1);
#else
    return i ^ (i >> 3);
#endif
}

template<int Rw, int Mw>
__host__ __device__ __forceinline__ uint32_t smem_idx_W(uint32_t i) {
    if constexpr (Rw == 1)        return i ^ (i >> 3);
    else if constexpr (Mw == 8)  { uint32_t q = i >> 3, m = i & 7u; return q * 8u + (m ^ (q & 7u)); }
    else if constexpr (Mw == 16) { uint32_t q = i >> 4, m = i & 15u; return q * 20u + (m ^ ((m >> 2) & 3u)); }
    else if constexpr (Mw == 32) { uint32_t q = i >> 5, m = i & 31u; return q * 40u + ((q & 2u) << 1) + (m ^ (m >> 3) ^ (m >> 4)); }
    else if constexpr (Mw == 64) { uint32_t q = i >> 6, m = i & 63u; return q * 72u + (m ^ ((m >> 3) & 7u) ^ (m >> 4)); }
    else if constexpr (Mw == 128){ uint32_t q = i >> 7, m = i & 127u; return q * 128u + (m ^ (m >> 3) ^ q); }
    else                         { uint32_t q = i >> 8, m = i & 255u; return q * 256u + (m ^ (m >> 3) ^ q); }
}

template<int Rw, int Mw>
__host__ __device__ constexpr int smem_sz_W() {
    if constexpr (Rw == 1) return Mw;
    else if constexpr (Mw == 8) return Rw * 8;
    else if constexpr (Mw == 16) return Rw * 20;
    else if constexpr (Mw == 32) return (Rw - 1) * 40 + (((Rw - 1) & 2) << 1) + 32;
    else if constexpr (Mw == 64) return Rw * 72;
    else return Rw * Mw;
}

__device__ __forceinline__ size_t D_offset(int r, int slot, int W) {
#if TILE_2X4
    return ((size_t)(r >> 1) * (size_t)(W >> 2) + (size_t)(slot >> 2)) * 8ULL + (size_t)((r & 1) * 4 + (slot & 3));
#else
    return (size_t)r * (size_t)W + (size_t)slot;
#endif
}

template<int H>
__device__ __forceinline__ int dif_idx_to_freq(int idx) {
    if constexpr (H == 1024)     return ((idx & 7) << 7) | (((idx >> 3) & 7) << 4) | (((idx >> 6) & 7) << 1) | (idx >> 9);
    else if constexpr (H == 512) return ((idx & 7) << 6) | (idx & 0x38) | (idx >> 6);
    else if constexpr (H == 256) return ((idx & 7) << 5) | (((idx >> 3) & 7) << 2) | (idx >> 6);
    else                         return ((idx & 7) << 3) | (idx >> 3);
}
template<int H>
__device__ __forceinline__ int freq_to_dif_idx(int freq) {
    if constexpr (H == 1024)     return ((freq & 1) << 9) | (((freq >> 1) & 7) << 6) | (((freq >> 4) & 7) << 3) | (freq >> 7);
    else if constexpr (H == 512) return ((freq & 7) << 6) | (freq & 0x38) | (freq >> 6);
    else if constexpr (H == 256) return ((freq & 3) << 6) | (((freq >> 2) & 7) << 3) | (freq >> 5);
    else                         return ((freq & 7) << 3) | (freq >> 3);
}

// ---- DIRECT-GLOBAL SLAB PARAMETERS (100% Native STG.E.128 & LDG.E.128, 0 Generic Pointer Overhead!) ----
struct ShapeParam {
    uint32_t L, W, H, B;
    size_t D_stride, U_stride;
    const int* __restrict__ r_start;
    const int* __restrict__ row_to_blk;
    const uint16_t* __restrict__ slot_to_si;
    const uint16_t* __restrict__ slot_to_kc;
    const uint16_t* __restrict__ p_next;
};

// Per-candidate metadata for heterogeneous Lockstep Batching (read on-demand via __ldg, ZERO 128B struct pin!)
struct CandMeta {
    const double2* Wc_iwc;
    const double2* Wr_iwr;
    const uint32_t* rc_flags;
    uint64_t k;
    double inv_k;
    uint32_t b_lo, top_t, top_m;
    double base_lo, base_hi, inv_base_lo, inv_base_hi;
};

__device__ __forceinline__ void atomicMaxDoublePos(uint64_t* addr, double val) {
    uint64_t bits = __double_as_longlong(val);
    if (bits > *(const volatile uint64_t*)addr) {
        atomicMax(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(bits));
    }
}

__device__ __forceinline__ void real_split_sq_v3(cpx A, cpx B, cpx Cf, cpx& Za_out, cpx& Zb_out) {
    cpx Dd = csub(A, B);
    cpx Dd2 = make_double2(fma(Dd.x, Dd.x, -Dd.y * Dd.y), (Dd.x + Dd.x) * Dd.y);
    cpx Q = cmul(Cf, Dd2);
    double ar = fma(A.x, A.x, fma(-A.y, A.y, Q.x));
    double ai = fma(A.x + A.x, A.y, Q.y);
    double br = fma(B.x, B.x, fma(-B.y, B.y, Q.x));
    double bi = fma(B.x + B.x, B.y, Q.y);
    Za_out = make_double2(ar, ai);
    Zb_out = make_double2(br, -bi);
}

__device__ __forceinline__ void algebraic_real_split_sq(cpx A, cpx B, cpx w, cpx& Za_out, cpx& Zb_out) {
    cpx S = cadd(A, B), Dd = csub(A, B);
    cpx T = cmul(w, Dd);
    double sr  = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
    double im  = fma(S.x, S.y, T.x * T.y);
    double im2 = im + im;
    double dr  = fma(S.x, Dd.x, -S.y * Dd.y);
    double di  = fma(S.x, Dd.y,  S.y * Dd.x);
    Za_out = make_double2(fma( 2.0, dr, sr), fma(2.0, di,  im2));
    Zb_out = make_double2(fma(-2.0, dr, sr), fma(2.0, di, -im2));
}

template<int ColMode>
__device__ __forceinline__ uint32_t swz_256(uint32_t i, int c) {
    if constexpr (ColMode == 0) return swz_pow2(i);
    else if constexpr (ColMode == 4) return swz_col4(i, c);
    else return swz_col8(i, c);
}

template<bool Inv, int ColMode>
__device__ __forceinline__ void fft256_warp_dif(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int lane, int col_id = 0) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int t = lane + p * 32;
        uint32_t i0=swz_256<ColMode>(t,col_id), i1=swz_256<ColMode>(t+64,col_id),
                 i2=swz_256<ColMode>(t+128,col_id), i3=swz_256<ColMode>(t+192,col_id);
        cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
            v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
        dft4<Inv>(v0, v1, v2, v3);
        cpx w1=__ldg(&twH[t]), w2=__ldg(&twH[(2*t)&255]), w3=__ldg(&twH[(3*t)&255]);
        if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
        v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
        sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
    }
    __syncwarp();
    {
        int b = lane >> 3, j = lane & 7, base = b * 64 + j;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k*8, col_id); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(4*k*j) & 255]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k*8, col_id); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    {
        int base = lane * 8;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k, col_id); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k, col_id); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
}

template<bool Inv, int ColMode>
__device__ __forceinline__ void fft256_warp_dit(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int lane, int col_id = 0) {
    {
        int base = lane * 8;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k, col_id); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k, col_id); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    {
        int b = lane >> 3, j = lane & 7, base = b * 64 + j;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_256<ColMode>(base + k*8, col_id); v[k] = make_double2(sx[i], sy[i]);
            if (k > 0) { cpx w = __ldg(&twH[(4*k*j) & 255]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
        }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_256<ColMode>(base + k*8, col_id); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int t = lane + p * 32;
        uint32_t i0=swz_256<ColMode>(t,col_id), i1=swz_256<ColMode>(t+64,col_id),
                 i2=swz_256<ColMode>(t+128,col_id), i3=swz_256<ColMode>(t+192,col_id);
        cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
            v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
        cpx w1=__ldg(&twH[t]), w2=__ldg(&twH[(2*t)&255]), w3=__ldg(&twH[(3*t)&255]);
        if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
        v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
        dft4<Inv>(v0, v1, v2, v3);
        sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
    }
}

// ============================================================================
// KERNEL 2: ZERO-SPILL, DIRECT STG.E.128 tailSquare KERNELS
// ============================================================================
__global__ __launch_bounds__(256, 2) void tailSquare_512_tp2_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    cpx* __restrict__ D = D_slab + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 6;
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col4 >> 1;
    const int side = col4 & 1;
    const int pair_id = blockIdx.x * 2 + pair_in_blk;
    const uint32_t bar_id = (uint32_t)(col4 + 1);

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx  = smem_x + col4 * 512;
    double* sy  = smem_y + col4 * 512;

    // 1. Cooperative 128B (TILE_2X4) / 64B Load + Carry Patch + 4-step Twiddle
    {
        const int c4 = threadIdx.x & 3;
#if TILE_2X4
        const int r_base = ((threadIdx.x >> 3) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int r_base = threadIdx.x >> 2;
#endif
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
#if TW_MODE == 2
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo_e = __ldg(&tw2Nc.lo[u0 & 255u]);
        const cpx lo_o = __ldg(&tw2Nc.lo[(u0 + ((c_kc & 1u) << 7)) & 255u]);
        const uint32_t step_u = 128u * c_kc;
        uint32_t u = u0;
#else
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 128u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
#if TW_MODE == 2
            cpx cur_tw = cmul(__ldg(&tw2Nc.hi[u >> 8]), (k & 1) ? lo_o : lo_e);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_tw = cmul(cur_tw, step);
#endif
        }
    }
    __syncthreads();

    // 2. Forward 512-pt DIF
    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 3. Real-Split Pointwise Squaring
    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc));
#endif
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            uint32_t s0 = swz_col4(freq_to_dif_idx<512>(kr), col4);
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
#else
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
#endif
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A0, cconj(A0), Cf, Za, Zb);
#else
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s256 = swz_col4(freq_to_dif_idx<512>(256), col4);
                cpx A256 = make_double2(sx[s256], sy[s256]);
#if REAL_SPLIT_V3
                cpx wsq256 = cmul(w_col2, __ldg(&twH[256]));
                real_split_sq_v3(A256, cconj(A256), make_double2(wsq256.x - 0.25, wsq256.y), Za, Zb);
#else
                algebraic_real_split_sq(A256, cconj(A256), cmul(w_col, __ldg(&tw2H[256])), Za, Zb);
#endif
                sx[s256] = Za.x; sy[s256] = Za.y;
            } else {
                int kr_m = (side == 0) ? (512 - kr) : (511 - kr);
                uint32_t sm = swz_col4(freq_to_dif_idx<512>(kr_m), col4);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A, B, Cf, Za, Zb);
#else
                algebraic_real_split_sq(A, B, w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[pair_id * 2]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc_a));
#endif
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_col4(idx, pair_in_blk * 2), sm = swz_col4(idx ^ 511, pair_in_blk * 2 + 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_sq_v3(A, B, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
#else
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
#endif
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    // 4. Inverse 512-pt DIT
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col4(base + k * 8, col4); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8 * k * j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col4(tid + k * 64, col4); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k * tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 5. Store
    {
        const int c4 = threadIdx.x & 3;
#if TILE_2X4
        const int r_base = ((threadIdx.x >> 3) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int r_base = threadIdx.x >> 2;
#endif
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
#if TW_MODE == 2
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo_e = __ldg(&tw2Nc.lo[u0 & 255u]);
        const cpx lo_o = __ldg(&tw2Nc.lo[(u0 + ((c_kc & 1u) << 7)) & 255u]);
        const uint32_t step_u = 128u * c_kc;
        uint32_t u = u0;
#else
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 128u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_col4((uint32_t)r, c4);
#if TW_MODE == 2
            cpx cur_inv = cmul(__ldg(&tw2Nc.hi[u >> 8]), (k & 1) ? lo_o : lo_e);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_inv = cmul(cur_inv, step);
#endif
        }
    }
}

__global__ __launch_bounds__(256, 2) void tailSquare_256_tp4_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    cpx* __restrict__ D = D_slab + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 8;
    const int col8 = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = col8 >> 1;
    const int side = col8 & 1;
    const int pair_id = blockIdx.x * 4 + pair_in_blk;

    double* sxa = smem_x + (pair_in_blk * 2) * 256;
    double* sya = smem_y + (pair_in_blk * 2) * 256;
    double* sxb = sxa + 256;
    double* syb = sya + 256;
    double* sx  = smem_x + col8 * 256;
    double* sy  = smem_y + col8 * 256;

    {
#if TILE_2X4
        const int grp = (threadIdx.x >> 3) & 1;
        const int c8 = grp * 4 + (threadIdx.x & 3);
        const int r_base = ((threadIdx.x >> 4) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int c8 = threadIdx.x & 7;
        const int r_base = threadIdx.x >> 3;
#endif
        const int c_slot = base_slot + c8;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c8 * 256;
        double* csy = smem_y + c8 * 256;
#if TW_MODE == 2
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const uint32_t step_u = 64u * c_kc;
        uint32_t u = u0;
#else
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
#if TW_MODE == 2
            cpx cur_tw = tw_get(tw2Nc, u);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            val = cmul(val, cur_tw);
            uint32_t si = swz_col8((uint32_t)r, c8);
            csx[si] = val.x; csy[si] = val.y;
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_tw = cmul(cur_tw, step);
#endif
        }
    }
    __syncthreads();

    fft256_warp_dif<false, 8>(sx, sy, twH, lane, col8);
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc));
#endif
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = lane + e * 32;
            uint32_t s0 = swz_col8(freq_to_dif_idx<256>(kr), col8);
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
#else
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
#endif
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A0, cconj(A0), Cf, Za, Zb);
#else
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s128 = swz_col8(freq_to_dif_idx<256>(128), col8);
                cpx A128 = make_double2(sx[s128], sy[s128]);
#if REAL_SPLIT_V3
                cpx wsq128 = cmul(w_col2, __ldg(&twH[128]));
                real_split_sq_v3(A128, cconj(A128), make_double2(wsq128.x - 0.25, wsq128.y), Za, Zb);
#else
                algebraic_real_split_sq(A128, cconj(A128), cmul(w_col, __ldg(&tw2H[128])), Za, Zb);
#endif
                sx[s128] = Za.x; sy[s128] = Za.y;
            } else {
                int kr_m = (side == 0) ? (256 - kr) : (255 - kr);
                uint32_t sm = swz_col8(freq_to_dif_idx<256>(kr_m), col8);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A, B, Cf, Za, Zb);
#else
                algebraic_real_split_sq(A, B, w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[pair_id * 2]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc_a));
#endif
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = lane + e * 32;
            int kr = dif_idx_to_freq<256>(idx);
            uint32_t s0 = swz_col8(idx, pair_in_blk * 2), sm = swz_col8(idx ^ 255, pair_in_blk * 2 + 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_sq_v3(A, B, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
#else
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
#endif
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    fft256_warp_dit<true, 8>(sx, sy, twH, lane, col8);
    __syncthreads();

    {
#if TILE_2X4
        const int grp = (threadIdx.x >> 3) & 1;
        const int c8 = grp * 4 + (threadIdx.x & 3);
        const int r_base = ((threadIdx.x >> 4) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int c8 = threadIdx.x & 7;
        const int r_base = threadIdx.x >> 3;
#endif
        const int c_slot = base_slot + c8;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c8 * 256;
        double* csy = smem_y + c8 * 256;
#if TW_MODE == 2
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const uint32_t step_u = 64u * c_kc;
        uint32_t u = u0;
#else
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            uint32_t si = swz_col8((uint32_t)r, c8);
#if TW_MODE == 2
            cpx cur_inv = tw_get(tw2Nc, u);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_inv = cmul(cur_inv, step);
#endif
        }
    }
}

__global__ __launch_bounds__(128, 4) void tailSquare_256_tp2_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[1024];
    __shared__ double smem_y[1024];

    cpx* __restrict__ D = D_slab + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = col4 >> 1;
    const int side = col4 & 1;
    const int pair_id = blockIdx.x * 2 + pair_in_blk;

    double* sxa = smem_x + (pair_in_blk * 2) * 256;
    double* sya = smem_y + (pair_in_blk * 2) * 256;
    double* sxb = sxa + 256;
    double* syb = sya + 256;
    double* sx  = smem_x + col4 * 256;
    double* sy  = smem_y + col4 * 256;

    {
        const int c4 = threadIdx.x & 3;
#if TILE_2X4
        const int r_base = ((threadIdx.x >> 3) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int r_base = threadIdx.x >> 2;
#endif
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 256;
        double* csy = smem_y + c4 * 256;
#if TW_MODE == 2
        uint32_t u = 2u * (uint32_t)r_base * c_kc;
        const uint32_t step_u = 64u * c_kc;
#else
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
#if TW_MODE == 2
            cpx cur_tw = tw_get(tw2Nc, u);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_tw = cmul(cur_tw, step);
#endif
        }
    }
    __syncthreads();

    fft256_warp_dif<false, 4>(sx, sy, twH, lane, col4);
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc));
#endif
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = lane + e * 32;
            uint32_t s0 = swz_col4(freq_to_dif_idx<256>(kr), col4);
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
#else
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
#endif
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A0, cconj(A0), Cf, Za, Zb);
#else
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s128 = swz_col4(freq_to_dif_idx<256>(128), col4);
                cpx A128 = make_double2(sx[s128], sy[s128]);
#if REAL_SPLIT_V3
                cpx wsq128 = cmul(w_col2, __ldg(&twH[128]));
                real_split_sq_v3(A128, cconj(A128), make_double2(wsq128.x - 0.25, wsq128.y), Za, Zb);
#else
                algebraic_real_split_sq(A128, cconj(A128), cmul(w_col, __ldg(&tw2H[128])), Za, Zb);
#endif
                sx[s128] = Za.x; sy[s128] = Za.y;
            } else {
                int kr_m = (side == 0) ? (256 - kr) : (255 - kr);
                uint32_t sm = swz_col4(freq_to_dif_idx<256>(kr_m), col4);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A, B, Cf, Za, Zb);
#else
                algebraic_real_split_sq(A, B, w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[pair_id * 2]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc_a));
#endif
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = lane + e * 32;
            int kr = dif_idx_to_freq<256>(idx);
            uint32_t s0 = swz_col4(idx, pair_in_blk * 2), sm = swz_col4(idx ^ 255, pair_in_blk * 2 + 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_sq_v3(A, B, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
#else
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
#endif
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    fft256_warp_dit<true, 4>(sx, sy, twH, lane, col4);
    __syncthreads();

    {
        const int c4 = threadIdx.x & 3;
#if TILE_2X4
        const int r_base = ((threadIdx.x >> 3) << 1) | ((threadIdx.x >> 2) & 1);
#else
        const int r_base = threadIdx.x >> 2;
#endif
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 256;
        double* csy = smem_y + c4 * 256;
#if TW_MODE == 2
        uint32_t u = 2u * (uint32_t)r_base * c_kc;
        const uint32_t step_u = 64u * c_kc;
#else
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
#endif
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            uint32_t si = swz_col4((uint32_t)r, c4);
#if TW_MODE == 2
            cpx cur_inv = tw_get(tw2Nc, u);
            u += step_u;
#elif TW_MODE == 1
            if (k == 4) cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
#endif
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
#if TW_MODE != 2
            if (k < 7 && (TW_MODE == 0 || k != 3)) cur_inv = cmul(cur_inv, step);
#endif
        }
    }
}

__global__ __launch_bounds__(256, 2) void tailSquare_1024_tp1_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    cpx* __restrict__ D = D_slab + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;

    const int W = (int)S.W;
    const int pair_id = blockIdx.x;
    const int side = threadIdx.x >> 7;
    const int tid  = threadIdx.x & 127;
    double* sxa = smem_x; double* sya = smem_y;
    double* sxb = smem_x + 1024; double* syb = smem_y + 1024;
    double* sx  = side ? sxb : sxa;
    double* sy  = side ? syb : sya;

    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo0 = __ldg(&tw2Nc.lo[u0 & 255u]);
        uint32_t hi = u0 >> 8;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 128;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            val = cmul(val, cmul(__ldg(&tw2Nc.hi[hi]), lo0));
            hi += c_kc;
            uint32_t si = swz_col2((uint32_t)r, c_side);
            csx[si] = val.x; csy[si] = val.y;
        }
    }
    __syncthreads();

    auto bsync = [&]() { if (side == 0) bar_sync_128_c1(); else bar_sync_128_c2(); };

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int t = tid + p * 128;
        uint32_t i0 = swz_col2(t, side), i1 = swz_col2(t + 512, side);
        cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
        dft2(a, b);
        b = cmul(b, __ldg(&twH[t]));
        sx[i0] = a.x; sy[i0] = a.y; sx[i1] = b.x; sy[i1] = b.y;
    }
    bsync();
    cpx v[8];
    {
        int h = tid >> 6, j = tid & 63, base = h * 512 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(2 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int blk = tid >> 3, j = tid & 7, base = blk * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(16 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc));
#endif
        #pragma unroll 2
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 128;
            uint32_t s0 = swz_col2(freq_to_dif_idx<1024>(kr), side);
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
#else
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
#endif
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A0, cconj(A0), Cf, Za, Zb);
#else
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s512 = swz_col2(freq_to_dif_idx<1024>(512), side);
                cpx A512 = make_double2(sx[s512], sy[s512]);
#if REAL_SPLIT_V3
                cpx wsq512 = cmul(w_col2, __ldg(&twH[512]));
                real_split_sq_v3(A512, cconj(A512), make_double2(wsq512.x - 0.25, wsq512.y), Za, Zb);
#else
                algebraic_real_split_sq(A512, cconj(A512), cmul(w_col, __ldg(&tw2H[512])), Za, Zb);
#endif
                sx[s512] = Za.x; sy[s512] = Za.y;
            } else {
                int kr_m = (side == 0) ? (1024 - kr) : (1023 - kr);
                uint32_t sm = swz_col2(freq_to_dif_idx<1024>(kr_m), side);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
#if REAL_SPLIT_V3
                real_split_sq_v3(A, B, Cf, Za, Zb);
#else
                algebraic_real_split_sq(A, B, w, Za, Zb);
#endif
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[pair_id * 2]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc_a));
#endif
        #pragma unroll 2
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 128;
            int kr = dif_idx_to_freq<1024>(idx);
            uint32_t s0 = swz_col2(idx, 0), sm = swz_col2(idx ^ 1023, 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
#if REAL_SPLIT_V3
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_sq_v3(A, B, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
#else
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
#endif
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int blk = tid >> 3, j = tid & 7, base = blk * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col2(base + k * 8, side); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(16 * k * j) & 1023]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int h = tid >> 6, j = tid & 63, base = h * 512 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col2(base + k * 64, side); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(2 * k * j) & 1023]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int t = tid + p * 128;
        uint32_t i0 = swz_col2(t, side), i1 = swz_col2(t + 512, side);
        cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
        b = cmul_conj(b, __ldg(&twH[t]));
        dft2(a, b);
        sx[i0] = a.x; sy[i0] = a.y; sx[i1] = b.x; sy[i1] = b.y;
    }
    __syncthreads();

    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo0 = __ldg(&tw2Nc.lo[u0 & 255u]);
        uint32_t hi = u0 >> 8;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 128;
            uint32_t si = swz_col2((uint32_t)r, c_side);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cmul(__ldg(&tw2Nc.hi[hi]), lo0));
            hi += c_kc;
        }
    }
}

__global__ void tailSquare_64_kernel(
    cpx* __restrict__ D_slab, const cpx* __restrict__ U0_slab, const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ twH, const cpx* __restrict__ tw2H, TwiddleTable tw2Nc, ShapeParam S)
{
    __shared__ double smem_x[128], smem_y[128];
    cpx* __restrict__ D = D_slab + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    const int pair_id = blockIdx.x, side = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (int)S.W, slot = pair_id * 2 + side;
    const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[slot]);
    double *sxa = smem_x, *sya = smem_y, *sxb = smem_x + 64, *syb = smem_y + 64;
    double *sx = side ? sxb : sxa, *sy = side ? syb : sya;

    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32;
        cpx val = __ldg(&D[D_offset(r, slot, W)]);
        int tag = __ldg(&S.row_to_blk[r]);
        if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + slot]));
        else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag+1000)-1) * W + slot]));
        val = cmul(val, tw_get(tw2Nc, 2u * (uint32_t)r * kc));
        uint32_t si = swz_pow2(r); sx[si] = val.x; sy[si] = val.y;
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8];
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k*lane)&63]));
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8]; int base = lane * 8;
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncthreads();
    if (pair_id == 0) {
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc));
#endif
        int kr = lane;
        uint32_t s0 = swz_pow2(freq_to_dif_idx<64>(kr));
#if REAL_SPLIT_V3
        cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
        cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
#else
        cpx w = cmul(w_col, __ldg(&tw2H[kr]));
#endif
        if (side == 0 && kr == 0) {
            cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
#if REAL_SPLIT_V3
            real_split_sq_v3(A0, cconj(A0), Cf, Za, Zb);
#else
            algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
#endif
            sx[s0] = Za.x; sy[s0] = Za.y;
            uint32_t s32 = swz_pow2(freq_to_dif_idx<64>(32));
            cpx A32 = make_double2(sx[s32], sy[s32]);
#if REAL_SPLIT_V3
            cpx wsq32 = cmul(w_col2, __ldg(&twH[32]));
            real_split_sq_v3(A32, cconj(A32), make_double2(wsq32.x - 0.25, wsq32.y), Za, Zb);
#else
            algebraic_real_split_sq(A32, cconj(A32), cmul(w_col, __ldg(&tw2H[32])), Za, Zb);
#endif
            sx[s32] = Za.x; sy[s32] = Za.y;
        } else {
            int kr_m = (side == 0) ? (64 - kr) : (63 - kr);
            uint32_t sm = swz_pow2(freq_to_dif_idx<64>(kr_m));
            cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
#if REAL_SPLIT_V3
            real_split_sq_v3(A, B, Cf, Za, Zb);
#else
            algebraic_real_split_sq(A, B, w, Za, Zb);
#endif
            sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
        }
    } else {
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[pair_id * 2]);
#if REAL_SPLIT_V3
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
#else
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, kc_a));
#endif
        int idx = lane + side * 32;
        int kr = dif_idx_to_freq<64>(idx), idx_m = idx ^ 63;
        uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
        cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
#if REAL_SPLIT_V3
        cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
        real_split_sq_v3(A, B, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
#else
        algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
#endif
        sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
    }
    __syncthreads();
    if (lane < 8) {
        cpx v[8]; int base = lane * 8;
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<true>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8];
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(lane + k*8); v[k] = make_double2(sx[i], sy[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k*lane)&63]));
        }
        dft8<true>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32; uint32_t si = swz_pow2(r);
        D[D_offset(r, slot, W)] = cmul_conj(make_double2(sx[si], sy[si]), tw_get(tw2Nc, 2u * (uint32_t)r * kc));
    }
}


// ============================================================================
// KERNEL 2B (Phase 2): MODULAR MULTIPLICATION (tailCacheCol + tailMulCached)
//   Completely separate from tailSquare_* / carryFused_* (ZERO regression / 0-spill!).
//   Exact identity matching real_split_sq_v3:
//     Q  = Cf * (Ax - Bx) * (Ay - By)
//     Za = Ax * Ay + Q,   Zb = conj(Bx * By + Q)
// ============================================================================
__device__ __forceinline__ void real_split_mul_v3(
    cpx Ax, cpx Bx, cpx Ay, cpx By, cpx Cf, cpx& Za_out, cpx& Zb_out)
{
    cpx Dx  = csub(Ax, Bx);
    cpx Dy  = csub(Ay, By);
    cpx Q   = cmul(Cf, cmul(Dx, Dy));
    cpx Axy = cmul(Ax, Ay);
    cpx Bxy = cmul(Bx, By);
#if REAL_SPLIT_V3
    Za_out = make_double2(Axy.x + Q.x, Axy.y + Q.y);
    Zb_out = make_double2(Bxy.x + Q.x, -(Bxy.y + Q.y));
#else
    Za_out = make_double2(4.0 * (Axy.x + Q.x), 4.0 * (Axy.y + Q.y));
    Zb_out = make_double2(4.0 * (Bxy.x + Q.x), -4.0 * (Bxy.y + Q.y));
#endif
}

__global__ __launch_bounds__(256, 2) void tailCacheCol_512_tp2_kernel(
    const cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    cpx* __restrict__ F_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    const cpx* __restrict__ D       = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    cpx* __restrict__ F             = F_slab  + (size_t)blockIdx.y * ((size_t)S.W * 512);

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 6;
    const int tid  = threadIdx.x & 63;
    const uint32_t bar_id = (uint32_t)(col4 + 1);
    double* sx = smem_x + col4 * 512;
    double* sy = smem_y + col4 * 512;

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 128u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7 && k != 3) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    const int c_slot_out = base_slot + col4;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int idx = tid + e * 64;
        uint32_t si = swz_col4((uint32_t)idx, col4);
        F[(size_t)c_slot_out * 512 + idx] = make_double2(sx[si], sy[si]);
    }
}

__global__ __launch_bounds__(256, 2) void tailMulCached_512_tp2_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ FY_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    cpx* __restrict__ D             = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ FY      = FY_slab + (size_t)blockIdx.y * ((size_t)S.W * 512);

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 6;
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col4 >> 1;
    const int side = col4 & 1;
    const int pair_id = blockIdx.x * 2 + pair_in_blk;
    const uint32_t bar_id = (uint32_t)(col4 + 1);

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx  = smem_x + col4 * 512;
    double* sy  = smem_y + col4 * 512;

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 128u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7 && k != 3) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            int idx0 = freq_to_dif_idx<512>(kr);
            uint32_t s0 = swz_col4(idx0, col4);
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
            cpx Ay = __ldg(&FY[(size_t)side * 512 + idx0]);
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
                real_split_mul_v3(A0, cconj(A0), Ay, cconj(Ay), Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                int idx256 = freq_to_dif_idx<512>(256);
                uint32_t s256 = swz_col4(idx256, col4);
                cpx A256 = make_double2(sx[s256], sy[s256]);
                cpx Ay256 = __ldg(&FY[(size_t)0 * 512 + idx256]);
                cpx wsq256 = cmul(w_col2, __ldg(&twH[256]));
                real_split_mul_v3(A256, cconj(A256), Ay256, cconj(Ay256), make_double2(wsq256.x - 0.25, wsq256.y), Za, Zb);
                sx[s256] = Za.x; sy[s256] = Za.y;
            } else {
                int kr_m = (side == 0) ? (512 - kr) : (511 - kr);
                int idxm = freq_to_dif_idx<512>(kr_m);
                uint32_t sm = swz_col4(idxm, col4);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
                cpx By = cconj(__ldg(&FY[(size_t)side * 512 + idxm]));
                real_split_mul_v3(A, B, Ay, By, Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int slot_a = pair_id * 2, slot_b = pair_id * 2 + 1;
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[slot_a]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int idx_m = idx ^ 511;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_col4(idx, pair_in_blk * 2), sm = swz_col4(idx_m, pair_in_blk * 2 + 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
            cpx Ay = __ldg(&FY[(size_t)slot_a * 512 + idx]);
            cpx By = cconj(__ldg(&FY[(size_t)slot_b * 512 + idx_m]));
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_mul_v3(A, B, Ay, By, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col4(base + k * 8, col4); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8 * k * j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(base + k * 8, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64_dyn(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col4(tid + k * 64, col4); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k * tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col4(tid + k * 64, col4); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 128u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_col4((uint32_t)r, c4);
            if (k == 4) cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
            if (k < 7 && k != 3) cur_inv = cmul(cur_inv, step);
        }
    }
}

__global__ __launch_bounds__(128, 4) void tailCacheCol_256_tp2_kernel(
    const cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    cpx* __restrict__ F_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[1024];
    __shared__ double smem_y[1024];

    const cpx* __restrict__ D       = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    cpx* __restrict__ F             = F_slab  + (size_t)blockIdx.y * ((size_t)S.W * 256);

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    double* sx = smem_x + col4 * 256;
    double* sy = smem_y + col4 * 256;

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 256;
        double* csy = smem_y + c4 * 256;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7 && k != 3) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();
    fft256_warp_dif<false, 4>(sx, sy, twH, lane, col4);
    __syncwarp();
    const int c_slot_out = base_slot + col4;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int idx = lane + e * 32;
        uint32_t si = swz_col4((uint32_t)idx, col4);
        F[(size_t)c_slot_out * 256 + idx] = make_double2(sx[si], sy[si]);
    }
}

__global__ __launch_bounds__(128, 4) void tailMulCached_256_tp2_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ FY_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[1024];
    __shared__ double smem_y[1024];

    cpx* __restrict__ D             = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ FY      = FY_slab + (size_t)blockIdx.y * ((size_t)S.W * 256);

    const int W = (int)S.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = col4 >> 1;
    const int side = col4 & 1;
    const int pair_id = blockIdx.x * 2 + pair_in_blk;

    double* sxa = smem_x + (pair_in_blk * 2) * 256;
    double* sya = smem_y + (pair_in_blk * 2) * 256;
    double* sxb = sxa + 256;
    double* syb = sya + 256;
    double* sx  = smem_x + col4 * 256;
    double* sy  = smem_y + col4 * 256;

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 256;
        double* csy = smem_y + c4 * 256;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            if (k == 4) cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            val = cmul(val, cur_tw);
            uint32_t si = swz_col4((uint32_t)r, c4);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7 && k != 3) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();
    fft256_warp_dif<false, 4>(sx, sy, twH, lane, col4);
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = lane + e * 32;
            int idx0 = freq_to_dif_idx<256>(kr);
            uint32_t s0 = swz_col4(idx0, col4);
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
            cpx Ay = __ldg(&FY[(size_t)side * 256 + idx0]);
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
                real_split_mul_v3(A0, cconj(A0), Ay, cconj(Ay), Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                int idx128 = freq_to_dif_idx<256>(128);
                uint32_t s128 = swz_col4(idx128, col4);
                cpx A128 = make_double2(sx[s128], sy[s128]);
                cpx Ay128 = __ldg(&FY[(size_t)0 * 256 + idx128]);
                cpx wsq128 = cmul(w_col2, __ldg(&twH[128]));
                real_split_mul_v3(A128, cconj(A128), Ay128, cconj(Ay128), make_double2(wsq128.x - 0.25, wsq128.y), Za, Zb);
                sx[s128] = Za.x; sy[s128] = Za.y;
            } else {
                int kr_m = (side == 0) ? (256 - kr) : (255 - kr);
                int idxm = freq_to_dif_idx<256>(kr_m);
                uint32_t sm = swz_col4(idxm, col4);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
                cpx By = cconj(__ldg(&FY[(size_t)side * 256 + idxm]));
                real_split_mul_v3(A, B, Ay, By, Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int slot_a = pair_id * 2, slot_b = pair_id * 2 + 1;
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[slot_a]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = lane + e * 32;
            int idx_m = idx ^ 255;
            int kr = dif_idx_to_freq<256>(idx);
            uint32_t s0 = swz_col4(idx, pair_in_blk * 2), sm = swz_col4(idx_m, pair_in_blk * 2 + 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
            cpx Ay = __ldg(&FY[(size_t)slot_a * 256 + idx]);
            cpx By = cconj(__ldg(&FY[(size_t)slot_b * 256 + idx_m]));
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_mul_v3(A, B, Ay, By, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();
    fft256_warp_dit<true, 4>(sx, sy, twH, lane, col4);
    __syncthreads();

    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = smem_x + c4 * 256;
        double* csy = smem_y + c4 * 256;
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * c_kc);
        const cpx step = tw_get(tw2Nc, 64u * c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 32;
            uint32_t si = swz_col4((uint32_t)r, c4);
            if (k == 4) cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r * c_kc);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
            if (k < 7 && k != 3) cur_inv = cmul(cur_inv, step);
        }
    }
}

__global__ __launch_bounds__(256, 2) void tailCacheCol_1024_tp1_kernel(
    const cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    cpx* __restrict__ F_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    const cpx* __restrict__ D       = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    cpx* __restrict__ F             = F_slab  + (size_t)blockIdx.y * ((size_t)S.W * 1024);

    const int W = (int)S.W;
    const int pair_id = blockIdx.x;
    const int side = threadIdx.x >> 7;
    const int tid  = threadIdx.x & 127;
    double* sxa = smem_x; double* sya = smem_y;
    double* sxb = smem_x + 1024; double* syb = smem_y + 1024;
    double* sx  = side ? sxb : sxa;
    double* sy  = side ? syb : sya;

    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo0 = __ldg(&tw2Nc.lo[u0 & 255u]);
        uint32_t hi = u0 >> 8;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 128;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            val = cmul(val, cmul(__ldg(&tw2Nc.hi[hi]), lo0));
            hi += c_kc;
            uint32_t si = swz_col2((uint32_t)r, c_side);
            csx[si] = val.x; csy[si] = val.y;
        }
    }
    __syncthreads();
    auto bsync = [&]() { if (side == 0) bar_sync_128_c1(); else bar_sync_128_c2(); };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int t = tid + p * 128;
        uint32_t i0 = swz_col2(t, side), i1 = swz_col2(t + 512, side);
        cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
        dft2(a, b); b = cmul(b, __ldg(&twH[t]));
        sx[i0] = a.x; sy[i0] = a.y; sx[i1] = b.x; sy[i1] = b.y;
    }
    bsync();
    cpx v[8];
    {
        int h = tid >> 6, j = tid & 63, base = h * 512 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(2 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int blk = tid >> 3, j = tid & 7, base = blk * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(16 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    const int c_slot_out = pair_id * 2 + side;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int idx = tid + e * 128;
        uint32_t si = swz_col2((uint32_t)idx, side);
        F[(size_t)c_slot_out * 1024 + idx] = make_double2(sx[si], sy[si]);
    }
}

__global__ __launch_bounds__(256, 2) void tailMulCached_1024_tp1_kernel(
    cpx* __restrict__ D_slab,
    const cpx* __restrict__ U0_slab,
    const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ FY_slab,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    ShapeParam S)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    cpx* __restrict__ D             = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ FY      = FY_slab + (size_t)blockIdx.y * ((size_t)S.W * 1024);

    const int W = (int)S.W;
    const int pair_id = blockIdx.x;
    const int side = threadIdx.x >> 7;
    const int tid  = threadIdx.x & 127;
    double* sxa = smem_x; double* sya = smem_y;
    double* sxb = smem_x + 1024; double* syb = smem_y + 1024;
    double* sx  = side ? sxb : sxa;
    double* sy  = side ? syb : sya;

    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo0 = __ldg(&tw2Nc.lo[u0 & 255u]);
        uint32_t hi = u0 >> 8;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 128;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&S.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            val = cmul(val, cmul(__ldg(&tw2Nc.hi[hi]), lo0));
            hi += c_kc;
            uint32_t si = swz_col2((uint32_t)r, c_side);
            csx[si] = val.x; csy[si] = val.y;
        }
    }
    __syncthreads();
    auto bsync = [&]() { if (side == 0) bar_sync_128_c1(); else bar_sync_128_c2(); };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int t = tid + p * 128;
        uint32_t i0 = swz_col2(t, side), i1 = swz_col2(t + 512, side);
        cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
        dft2(a, b); b = cmul(b, __ldg(&twH[t]));
        sx[i0] = a.x; sy[i0] = a.y; sx[i1] = b.x; sy[i1] = b.y;
    }
    bsync();
    cpx v[8];
    {
        int h = tid >> 6, j = tid & 63, base = h * 512 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(2 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int blk = tid >> 3, j = tid & 7, base = blk * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(16 * k * j) & 1023]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    if (pair_id == 0) {
        const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[side]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll 2
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 128;
            int idx0 = freq_to_dif_idx<1024>(kr);
            uint32_t s0 = swz_col2(idx0, side);
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
            cpx Ay = __ldg(&FY[(size_t)side * 1024 + idx0]);
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
                real_split_mul_v3(A0, cconj(A0), Ay, cconj(Ay), Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                int idx512 = freq_to_dif_idx<1024>(512);
                uint32_t s512 = swz_col2(idx512, side);
                cpx A512 = make_double2(sx[s512], sy[s512]);
                cpx Ay512 = __ldg(&FY[(size_t)0 * 1024 + idx512]);
                cpx wsq512 = cmul(w_col2, __ldg(&twH[512]));
                real_split_mul_v3(A512, cconj(A512), Ay512, cconj(Ay512), make_double2(wsq512.x - 0.25, wsq512.y), Za, Zb);
                sx[s512] = Za.x; sy[s512] = Za.y;
            } else {
                int kr_m = (side == 0) ? (1024 - kr) : (1023 - kr);
                int idxm = freq_to_dif_idx<1024>(kr_m);
                uint32_t sm = swz_col2(idxm, side);
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
                cpx By = cconj(__ldg(&FY[(size_t)side * 1024 + idxm]));
                real_split_mul_v3(A, B, Ay, By, Cf, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int slot_a = pair_id * 2, slot_b = pair_id * 2 + 1;
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[slot_a]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        #pragma unroll 2
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 128;
            int idx_m = idx ^ 1023;
            int kr = dif_idx_to_freq<1024>(idx);
            uint32_t s0 = swz_col2(idx, 0), sm = swz_col2(idx_m, 1);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
            cpx Ay = __ldg(&FY[(size_t)slot_a * 1024 + idx]);
            cpx By = cconj(__ldg(&FY[(size_t)slot_b * 1024 + idx_m]));
            cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
            real_split_mul_v3(A, B, Ay, By, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int blk = tid >> 3, j = tid & 7, base = blk * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col2(base + k * 8, side); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(16 * k * j) & 1023]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 8, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    {
        int h = tid >> 6, j = tid & 63, base = h * 512 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_col2(base + k * 64, side); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(2 * k * j) & 1023]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_col2(base + k * 64, side); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bsync();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int t = tid + p * 128;
        uint32_t i0 = swz_col2(t, side), i1 = swz_col2(t + 512, side);
        cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
        b = cmul_conj(b, __ldg(&twH[t]));
        dft2(a, b);
        sx[i0] = a.x; sy[i0] = a.y; sx[i1] = b.x; sy[i1] = b.y;
    }
    __syncthreads();

    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const uint32_t c_kc = (uint32_t)__ldg(&S.slot_to_kc[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        const uint32_t u0 = 2u * (uint32_t)r_base * c_kc;
        const cpx lo0 = __ldg(&tw2Nc.lo[u0 & 255u]);
        uint32_t hi = u0 >> 8;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 128;
            uint32_t si = swz_col2((uint32_t)r, c_side);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cmul(__ldg(&tw2Nc.hi[hi]), lo0));
            hi += c_kc;
        }
    }
}

__global__ void tailCacheCol_64_kernel(
    const cpx* __restrict__ D_slab, const cpx* __restrict__ U0_slab, const cpx* __restrict__ U1_slab,
    cpx* __restrict__ F_slab, const cpx* __restrict__ twH, TwiddleTable tw2Nc, ShapeParam S)
{
    __shared__ double smem_x[128], smem_y[128];
    const cpx* __restrict__ D       = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    cpx* __restrict__ F             = F_slab  + (size_t)blockIdx.y * ((size_t)S.W * 64);
    const int pair_id = blockIdx.x, side = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (int)S.W, slot = pair_id * 2 + side;
    const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[slot]);
    double *sx = side ? (smem_x + 64) : smem_x, *sy = side ? (smem_y + 64) : smem_y;

    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32;
        cpx val = __ldg(&D[D_offset(r, slot, W)]);
        int tag = __ldg(&S.row_to_blk[r]);
        if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + slot]));
        else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag+1000)-1) * W + slot]));
        val = cmul(val, tw_get(tw2Nc, 2u * (uint32_t)r * kc));
        uint32_t si = swz_pow2(r); sx[si] = val.x; sy[si] = val.y;
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8];
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k*lane)&63]));
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8]; int base = lane * 8;
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    for (int k = 0; k < 2; ++k) {
        int idx = lane + k * 32;
        uint32_t si = swz_pow2(idx);
        F[(size_t)slot * 64 + idx] = make_double2(sx[si], sy[si]);
    }
}

__global__ void tailMulCached_64_kernel(
    cpx* __restrict__ D_slab, const cpx* __restrict__ U0_slab, const cpx* __restrict__ U1_slab,
    const cpx* __restrict__ FY_slab, const cpx* __restrict__ twH, TwiddleTable tw2Nc, ShapeParam S)
{
    __shared__ double smem_x[128], smem_y[128];
    cpx* __restrict__ D             = D_slab  + (size_t)blockIdx.y * S.D_stride;
    const cpx* __restrict__ DeltaU0 = U0_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ DeltaU1 = U1_slab + (size_t)blockIdx.y * S.U_stride;
    const cpx* __restrict__ FY      = FY_slab + (size_t)blockIdx.y * ((size_t)S.W * 64);
    const int pair_id = blockIdx.x, side = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (int)S.W, slot = pair_id * 2 + side;
    const uint32_t kc = (uint32_t)__ldg(&S.slot_to_kc[slot]);
    double *sxa = smem_x, *sya = smem_y, *sxb = smem_x + 64, *syb = smem_y + 64;
    double *sx = side ? sxb : sxa, *sy = side ? syb : sya;

    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32;
        cpx val = __ldg(&D[D_offset(r, slot, W)]);
        int tag = __ldg(&S.row_to_blk[r]);
        if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + slot]));
        else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag+1000)-1) * W + slot]));
        val = cmul(val, tw_get(tw2Nc, 2u * (uint32_t)r * kc));
        uint32_t si = swz_pow2(r); sx[si] = val.x; sy[si] = val.y;
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8];
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k*lane)&63]));
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8]; int base = lane * 8;
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<false>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncthreads();
    if (pair_id == 0) {
        cpx wc0 = tw_get(tw2Nc, 2u * kc);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        int kr = lane;
        int idx0 = freq_to_dif_idx<64>(kr);
        uint32_t s0 = swz_pow2(idx0);
        cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
        cpx Cf = make_double2(wsq.x - 0.25, wsq.y);
        cpx Ay = __ldg(&FY[(size_t)side * 64 + idx0]);
        if (side == 0 && kr == 0) {
            cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
            real_split_mul_v3(A0, cconj(A0), Ay, cconj(Ay), Cf, Za, Zb);
            sx[s0] = Za.x; sy[s0] = Za.y;
            int idx32 = freq_to_dif_idx<64>(32);
            uint32_t s32 = swz_pow2(idx32);
            cpx A32 = make_double2(sx[s32], sy[s32]);
            cpx Ay32 = __ldg(&FY[(size_t)0 * 64 + idx32]);
            cpx wsq32 = cmul(w_col2, __ldg(&twH[32]));
            real_split_mul_v3(A32, cconj(A32), Ay32, cconj(Ay32), make_double2(wsq32.x - 0.25, wsq32.y), Za, Zb);
            sx[s32] = Za.x; sy[s32] = Za.y;
        } else {
            int kr_m = (side == 0) ? (64 - kr) : (63 - kr);
            int idxm = freq_to_dif_idx<64>(kr_m);
            uint32_t sm = swz_pow2(idxm);
            cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
            cpx By = cconj(__ldg(&FY[(size_t)side * 64 + idxm]));
            real_split_mul_v3(A, B, Ay, By, Cf, Za, Zb);
            sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
        }
    } else {
        const int slot_a = pair_id * 2, slot_b = pair_id * 2 + 1;
        const uint32_t kc_a = (uint32_t)__ldg(&S.slot_to_kc[slot_a]);
        cpx wc0 = tw_get(tw2Nc, 2u * kc_a);
        const cpx w_col2 = make_double2(-0.25 * wc0.x, -0.25 * wc0.y);
        int idx = lane + side * 32;
        int idx_m = idx ^ 63;
        int kr = dif_idx_to_freq<64>(idx);
        uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
        cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
        cpx Ay = __ldg(&FY[(size_t)slot_a * 64 + idx]);
        cpx By = cconj(__ldg(&FY[(size_t)slot_b * 64 + idx_m]));
        cpx wsq = cmul(w_col2, __ldg(&twH[kr]));
        real_split_mul_v3(A, B, Ay, By, make_double2(wsq.x - 0.25, wsq.y), Za, Zb);
        sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
    }
    __syncthreads();
    if (lane < 8) {
        cpx v[8]; int base = lane * 8;
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<true>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    if (lane < 8) {
        cpx v[8];
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(lane + k*8); v[k] = make_double2(sx[i], sy[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k*lane)&63]));
        }
        dft8<true>(v);
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(lane + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32; uint32_t si = swz_pow2(r);
        D[D_offset(r, slot, W)] = cmul_conj(make_double2(sx[si], sy[si]), tw_get(tw2Nc, 2u * (uint32_t)r * kc));
    }
}

// ============================================================================
// KERNEL 1 (Round 2): 0-SPILL, DIRECT STG.E.128 PIPELINED carryFused KERNELS
// ============================================================================
struct TopFoldOut { int64_t d0, d1, q; };

__device__ __noinline__ TopFoldOut fold_top_2digit_slow(int64_t v0, int64_t v1, int b0, uint64_t k_u64, unsigned top_m) {
    unsigned __int128 u0 = (unsigned __int128)(__int128)v0;
    unsigned __int128 u1 = (unsigned __int128)(__int128)v1 << b0;
    __int128 Hv = (__int128)(u1 + u0);
    __int128 mask = ((__int128)1 << top_m) - 1;
    __int128 lo = Hv & mask;
    __int128 hi = Hv >> top_m;
    __int128 kk = (__int128)k_u64;
    __int128 q = (hi >= 0) ? (hi / kk) : -((-hi + kk - 1) / kk);
    __int128 rem = hi - q * kk;
    __int128 top = lo + (__int128)((unsigned __int128)rem << top_m);
    __int128 span = (__int128)((unsigned __int128)k_u64 << top_m);
    if (top >= span - top) { top -= span; q += 1; }
    __int128 qq = (top + ((__int128)1 << (b0 - 1))) >> b0;
    return { (int64_t)(top - (__int128)((unsigned __int128)qq << b0)), (int64_t)qq, (int64_t)q };
}

template<bool Top2>
__device__ __forceinline__ TopFoldOut fold_top_dispatch(
    double last_r0, double last_r1, double last_cin, int b0, uint64_t k_u64, double inv_k, unsigned top_m, bool is_top2_slot = true)
{
    int64_t v0 = llrint(last_r0) + llrint(last_cin);
    int64_t v1 = llrint(last_r1);
    if constexpr (!Top2) {
        int64_t q0 = (v0 + (1LL << (b0 - 1))) >> b0;
        int64_t d0_out = v0 - (int64_t)((uint64_t)q0 << b0);
        int64_t Hv = v1 + q0;
        int64_t lo = Hv & ((1LL << top_m) - 1LL);
        int64_t hi = Hv >> top_m;
        int64_t kk = (int64_t)k_u64;
        int64_t q = llrint((double)hi * inv_k);
        int64_t rem = hi - q * kk;
        if (rem < 0) { rem += kk; q -= 1; }
        else if (rem >= kk) { rem -= kk; q += 1; }
        uint64_t top_u  = (uint64_t)lo + ((uint64_t)rem << top_m);
        uint64_t span_u = k_u64 << top_m;
        int64_t top = (int64_t)top_u;
        if (top_u >= span_u - top_u) { top = (int64_t)(top_u - span_u); q += 1; }
        return { d0_out, top, q };
    } else {
        unsigned eff_m = is_top2_slot ? top_m : (top_m + (unsigned)b0);
        return fold_top_2digit_slow(v0, v1, b0, k_u64, eff_m);
    }
}

template<bool TrackErr>
__device__ __forceinline__ void unweight_round_pair(
    double vx, double vy, double iw0, double iw1,
    double& r_0, double& r_1,
    uint32_t& max_err_hi, uint32_t& bad_mask, double& local_max_err)
{
#if FAST_ERR
    double s0 = __fma_rn(vx, iw0, RND_BIG);
    r_0 = __dadd_rn(s0, -RND_BIG);
    double s1 = __fma_rn(vy, iw1, RND_BIG);
    r_1 = __dadd_rn(s1, -RND_BIG);
    if constexpr (TrackErr) {
        double e0 = __fma_rn(vx, iw0, -r_0);
        double e1 = __fma_rn(vy, iw1, -r_1);
        bad_mask |= ((uint32_t)__double2hiint(s0) ^ 0x43300000u);
        bad_mask |= ((uint32_t)__double2hiint(s1) ^ 0x43300000u);
        uint32_t eh0 = (uint32_t)__double2hiint(e0) & 0x7FFFFFFFu;
        uint32_t eh1 = (uint32_t)__double2hiint(e1) & 0x7FFFFFFFu;
        max_err_hi = max(max_err_hi, max(eh0, eh1));
    }
#else
    if constexpr (TrackErr) {
        double t0 = vx * iw0, t1 = vy * iw1;
        r_0 = __dadd_rn(__dadd_rn(t0, RND_BIG), -RND_BIG);
        r_1 = __dadd_rn(__dadd_rn(t1, RND_BIG), -RND_BIG);
        if (!(fabs(t0) < 2.25e15 && fabs(t1) < 2.25e15)) local_max_err = 1.0;
        else local_max_err = fmax(local_max_err, fmax(fabs(t0 - r_0), fabs(t1 - r_1)));
    } else {
        r_0 = __dadd_rn(__fma_rn(vx, iw0, RND_BIG), -RND_BIG);
        r_1 = __dadd_rn(__fma_rn(vy, iw1, RND_BIG), -RND_BIG);
    }
#endif
}

template<bool TrackErr>
__device__ __forceinline__ void flush_err_warp(
    uint64_t* d_max_err, uint32_t max_err_hi, uint32_t bad_mask, double local_max_err, int lane)
{
    if constexpr (TrackErr) {
#if FAST_ERR
        if (bad_mask & 0xFFF00000u) max_err_hi = 0x3FF00000u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            max_err_hi = max(max_err_hi, __shfl_down_sync(0xFFFFFFFFu, max_err_hi, off));
        if (lane == 0 && max_err_hi != 0u) {
            double err_ub = (max_err_hi >= 0x3FF00000u) ? 1.0
                          : __longlong_as_double(((uint64_t)max_err_hi << 32) | 0xFFFFFFFFULL);
            atomicMaxDoublePos(d_max_err, err_ub);
        }
#else
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            local_max_err = fmax(local_max_err, __shfl_down_sync(0xFFFFFFFFu, local_max_err, off));
        if (lane == 0 && local_max_err > 0.0) atomicMaxDoublePos(d_max_err, local_max_err);
#endif
    }
}

// ============================================================================
// 1A. ZERO-SPILL, NATIVE STG.E.128 carryFused_pipe512_kernel<TrackErr, Top2>
//   Separate prologue / steady-state / epilogue -> 0 bytes stack frame, 0/0 LDL/STL!
// ============================================================================
template<bool TrackErr, bool Top2>
__global__ __launch_bounds__(128, 3) void carryFused_pipe512_kernel(
    cpx* __restrict__ D_slab,
    cpx* __restrict__ U0_slab,
    cpx* __restrict__ U1_slab,
    uint64_t* __restrict__ err_arr,
    const CandMeta* __restrict__ metas,
    const cpx* __restrict__ twW,
    ShapeParam S)
{
    __shared__ double bx[2][512];
    __shared__ double by[2][512];
    __shared__ double s_carry[512];

    const int cid = blockIdx.y;
    cpx* __restrict__ D = D_slab + (size_t)cid * S.D_stride;
    cpx* __restrict__ DeltaU0 = U0_slab + (size_t)cid * S.U_stride;
    cpx* __restrict__ DeltaU1 = U1_slab + (size_t)cid * S.U_stride;
    const CandMeta* __restrict__ M = &metas[cid];

    const int b = blockIdx.x;
    const int side = threadIdx.x >> 6;
    const int tid  = threadIdx.x & 63;
    const int r0 = __ldg(&S.r_start[b]), r1 = __ldg(&S.r_start[b + 1]);
    const int nrows = r1 - r0;
    const int H = (int)S.H, B = (int)S.B;

    uint32_t max_err_hi = 0u, bad_mask = 0u;
    double local_max_err = 0.0;

    auto do_load_inv_carry = [&](int r, int buf, bool first_row) {
        double* sx = bx[buf]; double* sy = by[buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = tid + e * 64;
            cpx dv = __ldg(&D[D_offset(r, slot, 512)]);
            uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
            sx[si] = dv.x; sy[si] = dv.y;
        }
        bar_sync_64_c<1>();
        cpx v[8];
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_sync_64_c<1>();
        {
            int bb = tid >> 3, j = tid & 7, base = bb*64 + j;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(8*k*j) & 511]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_sync_64_c<1>();
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(k*tid) & 511]));
            }
            dft8<true>(v);
            const double2* __restrict__ Wc = M->Wc_iwc;
            const double2* __restrict__ Wr = M->Wr_iwr;
            const uint32_t* __restrict__ rcf = M->rc_flags;
            const double base_lo = M->base_lo, base_hi = M->base_hi;
            const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
            const double2 wr0 = __ldg(&Wr[r * 2]);
            const double2 wr1 = __ldg(&Wr[r * 2 + 1]);
            const int flag_row_base = r * 512;
            double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = tid + k * 64;
                int fpos = flag_row_base + c;
                uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                double2 wc = __ldg(&Wc[c]);
                double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
                if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
                if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
                double cin = first_row ? 0.0 : s_carry[c];
                double r_0, r_1;
                unweight_round_pair<TrackErr>(v[k].x, v[k].y, iw0, iw1, r_0, r_1, max_err_hi, bad_mask, local_max_err);
                if (k == 7) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; }
                double base0 = (nib & 1u) ? base_hi : base_lo, invb0 = (nib & 1u) ? invb_hi : invb_lo;
                double base1 = (nib & 2u) ? base_hi : base_lo, invb1 = (nib & 2u) ? invb_hi : invb_lo;
                double vv0 = r_0 + cin;
                double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
                double d0 = __fma_rn(-q0, base0, vv0);
                double vv1 = r_1 + q0;
                double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
                double d1 = __fma_rn(-q1, base1, vv1);
                s_carry[c] = q1;
                uint32_t si = swz_pow2((uint32_t)c);
                sx[si] = d0 * w0; sy[si] = d1 * w1;
            }
            if (__builtin_expect(r == H - 1 && tid == 63 && M->top_t < S.L, 0)) {
                int fpos = flag_row_base + 511;
                uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                double2 wc = __ldg(&Wc[511]);
                double lw0 = wc.x * wr0.x; if (nib & 4u) lw0 *= 0.5;
                double lw1 = wc.x * wr1.x; if (nib & 8u) lw1 *= 0.5;
                TopFoldOut tf = fold_top_dispatch<Top2>(last_r0, last_r1, last_cin, (int)M->b_lo + (int)(nib & 1u), M->k, M->inv_k, M->top_m, M->top_t == S.L - 2u);
                uint32_t si = swz_pow2(511u);
                sx[si] = (double)tf.d0 * lw0; sy[si] = (double)tf.d1 * lw1;
                s_carry[511] = (double)tf.q;
            }
        }
    };

    auto do_fwd_store = [&](int buf, cpx* __restrict__ dst_ptr, int dst_row, bool is_D, auto bar_fn) {
        double* sx = bx[buf]; double* sy = by[buf];
        cpx v[8];
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twW[(k*tid) & 511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_fn();
        {
            int bb = tid >> 3, j = tid & 7, base = bb*64 + j;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twW[(8*k*j) & 511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_fn();
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_fn();
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = tid + e * 64;
            uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
            if (is_D) dst_ptr[D_offset(dst_row, slot, 512)] = make_double2(sx[si], sy[si]);
            else      dst_ptr[(size_t)dst_row * 512 + slot] = make_double2(sx[si], sy[si]);
        }
    };

    if (side == 0) do_load_inv_carry(r0, 0, true);
    __syncthreads();

    for (int s = 0; s < nrows - 1; ++s) {
        int cur = s & 1, nxt = cur ^ 1;
        if (side == 1) do_fwd_store(cur, D, r0 + s, true, []() { bar_sync_64_c<2>(); });
        else           do_load_inv_carry(r0 + s + 1, nxt, false);
        __syncthreads();
    }

    const int last_buf = (nrows - 1) & 1, ep_buf = last_buf ^ 1;
    const int b_dst = (b + 1 == B) ? 0 : (b + 1);
    const int r_dst = __ldg(&S.r_start[b_dst]);

    if (side == 1) {
        do_fwd_store(last_buf, D, r1 - 1, true, []() { bar_sync_64_c<2>(); });
    } else {
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr0_d = __ldg(&Wr[r_dst * 2]);
        const double2 wr1_d = __ldg(&Wr[r_dst * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = tid + e * 64;
            int c_dst = (b + 1 == B) ? ((c + 1 == 512) ? 0 : (c + 1)) : c;
            double2 wcd = __ldg(&Wc[c_dst]);
            int fpos0 = r_dst * 512 + c_dst;
            uint32_t nib0 = (__ldcs(&rcf[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;
            double Cv = s_carry[c];
            double base0 = (nib0 & 1u) ? base_hi : base_lo, invb0 = (nib0 & 1u) ? invb_hi : invb_lo;
            double base1 = (nib0 & 2u) ? base_hi : base_lo, invb1 = (nib0 & 2u) ? invb_hi : invb_lo;
            double q0 = __dadd_rn(__fma_rn(Cv, invb0, RND_BIG), -RND_BIG);
            double c0 = __fma_rn(-q0, base0, Cv);
            double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
            double c1 = __fma_rn(-q1, base1, q0);
            double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
            double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            sx[si_dst] = c0 * w0; sy[si_dst] = c1 * w1;
            s_carry[c] = q1;
        }
        bar_sync_64_c<1>();
        do_fwd_store(ep_buf, DeltaU0, b_dst, false, []() { bar_sync_64_c<1>(); });
    }
    __syncthreads();

    if (side == 0) {
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr2_d = __ldg(&Wr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&Wr[(r_dst + 1) * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = tid + e * 64;
            int c_dst = (b + 1 == B) ? ((c + 1 == 512) ? 0 : (c + 1)) : c;
            double q1 = s_carry[c];
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            if (q1 != 0.0) {
                double2 wcd = __ldg(&Wc[c_dst]);
                int fpos1 = (r_dst + 1) * 512 + c_dst;
                uint32_t nib1 = (__ldcs(&rcf[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                double base2 = (nib1 & 1u) ? base_hi : base_lo, invb2 = (nib1 & 1u) ? invb_hi : invb_lo;
                double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                double c2 = __fma_rn(-q2, base2, q1);
                double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
            } else { sx[si_dst] = 0.0; sy[si_dst] = 0.0; }
        }
        bar_sync_64_c<1>();
        do_fwd_store(ep_buf, DeltaU1, b_dst, false, []() { bar_sync_64_c<1>(); });
        flush_err_warp<TrackErr>(&err_arr[cid], max_err_hi, bad_mask, local_max_err, tid & 31);
    }
}

// ============================================================================
// 1B. ZERO-SPILL, FUSED-STAGE3, NATIVE STG.E.128 carryFused_pipe256_kernel
// ============================================================================
template<bool TrackErr, bool Top2>
__global__ __launch_bounds__(64, 6) void carryFused_pipe256_kernel(
    cpx* __restrict__ D_slab,
    cpx* __restrict__ U0_slab,
    cpx* __restrict__ U1_slab,
    uint64_t* __restrict__ err_arr,
    const CandMeta* __restrict__ metas,
    const cpx* __restrict__ twW,
    ShapeParam S)
{
    __shared__ double bx[2][256];
    __shared__ double by[2][256];
    __shared__ double s_carry[256];

    const int cid = blockIdx.y;
    cpx* __restrict__ D = D_slab + (size_t)cid * S.D_stride;
    cpx* __restrict__ DeltaU0 = U0_slab + (size_t)cid * S.U_stride;
    cpx* __restrict__ DeltaU1 = U1_slab + (size_t)cid * S.U_stride;
    const CandMeta* __restrict__ M = &metas[cid];

    const int b = blockIdx.x;
    const int side = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = __ldg(&S.r_start[b]), r1 = __ldg(&S.r_start[b + 1]);
    const int nrows = r1 - r0;
    const int H = (int)S.H, B = (int)S.B;

    uint32_t max_err_hi = 0u, bad_mask = 0u;
    double local_max_err = 0.0;

    auto do_load_inv_carry = [&](int r, int buf, bool first_row) {
        double* sx = bx[buf]; double* sy = by[buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = lane + e * 32;
            cpx dv = __ldg(&D[D_offset(r, slot, 256)]);
            uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
            sx[si] = dv.x; sy[si] = dv.y;
        }
        __syncwarp();
        {
            int base = lane * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncwarp();
        {
            int bb = lane >> 3, j = lane & 7, base = bb * 64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(4*k*j) & 255]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncwarp();
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr0 = __ldg(&Wr[r * 2]);
        const double2 wr1 = __ldg(&Wr[r * 2 + 1]);
        const int flag_row_base = r * 256;
        double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int t = lane + p * 32;
            uint32_t idx4[4] = { swz_pow2(t), swz_pow2(t+64), swz_pow2(t+128), swz_pow2(t+192) };
            cpx vv[4] = {
                make_double2(sx[idx4[0]], sy[idx4[0]]),
                cmul_conj(make_double2(sx[idx4[1]], sy[idx4[1]]), __ldg(&twW[t])),
                cmul_conj(make_double2(sx[idx4[2]], sy[idx4[2]]), __ldg(&twW[(2*t)&255])),
                cmul_conj(make_double2(sx[idx4[3]], sy[idx4[3]]), __ldg(&twW[(3*t)&255]))
            };
            dft4<true>(vv[0], vv[1], vv[2], vv[3]);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int c = t + q * 64;
                int fpos = flag_row_base + c;
                uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                double2 wc = __ldg(&Wc[c]);
                double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
                if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
                if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
                double cin = first_row ? 0.0 : s_carry[c];
                double r_0, r_1;
                unweight_round_pair<TrackErr>(vv[q].x, vv[q].y, iw0, iw1, r_0, r_1, max_err_hi, bad_mask, local_max_err);
                if (p == 1 && q == 3) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; }
                double base0 = (nib & 1u) ? base_hi : base_lo, invb0 = (nib & 1u) ? invb_hi : invb_lo;
                double base1 = (nib & 2u) ? base_hi : base_lo, invb1 = (nib & 2u) ? invb_hi : invb_lo;
                double vv0 = r_0 + cin;
                double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
                double d0 = __fma_rn(-q0, base0, vv0);
                double vv1 = r_1 + q0;
                double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
                double d1 = __fma_rn(-q1, base1, vv1);
                s_carry[c] = q1;
                sx[idx4[q]] = d0 * w0; sy[idx4[q]] = d1 * w1;
            }
        }
        if (__builtin_expect(r == H - 1 && lane == 31 && M->top_t < S.L, 0)) {
            int fpos = flag_row_base + 255;
            uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
            double2 wc = __ldg(&Wc[255]);
            double lw0 = wc.x * wr0.x; if (nib & 4u) lw0 *= 0.5;
            double lw1 = wc.x * wr1.x; if (nib & 8u) lw1 *= 0.5;
            TopFoldOut tf = fold_top_dispatch<Top2>(last_r0, last_r1, last_cin, (int)M->b_lo + (int)(nib & 1u), M->k, M->inv_k, M->top_m, M->top_t == S.L - 2u);
            uint32_t si = swz_pow2(255u);
            sx[si] = (double)tf.d0 * lw0; sy[si] = (double)tf.d1 * lw1;
            s_carry[255] = (double)tf.q;
        }
    };

    auto do_fwd_store = [&](int buf, cpx* __restrict__ dst_ptr, int dst_row, bool is_D) {
        double* sx = bx[buf]; double* sy = by[buf];
        fft256_warp_dif<false, 0>(sx, sy, twW, lane);
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = lane + e * 32;
            uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
            if (is_D) dst_ptr[D_offset(dst_row, slot, 256)] = make_double2(sx[si], sy[si]);
            else      dst_ptr[(size_t)dst_row * 256 + slot] = make_double2(sx[si], sy[si]);
        }
    };

    if (side == 0) do_load_inv_carry(r0, 0, true);
    __syncthreads();

    for (int s = 0; s < nrows - 1; ++s) {
        int cur = s & 1, nxt = cur ^ 1;
        if (side == 1) do_fwd_store(cur, D, r0 + s, true);
        else           do_load_inv_carry(r0 + s + 1, nxt, false);
        __syncthreads();
    }

    const int last_buf = (nrows - 1) & 1, ep_buf = last_buf ^ 1;
    const int b_dst = (b + 1 == B) ? 0 : (b + 1);
    const int r_dst = __ldg(&S.r_start[b_dst]);

    if (side == 1) {
        do_fwd_store(last_buf, D, r1 - 1, true);
    } else {
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr0_d = __ldg(&Wr[r_dst * 2]);
        const double2 wr1_d = __ldg(&Wr[r_dst * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = lane + e * 32;
            int c_dst = (b + 1 == B) ? ((c + 1 == 256) ? 0 : (c + 1)) : c;
            double2 wcd = __ldg(&Wc[c_dst]);
            int fpos0 = r_dst * 256 + c_dst;
            uint32_t nib0 = (__ldcs(&rcf[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;
            double Cv = s_carry[c];
            double base0 = (nib0 & 1u) ? base_hi : base_lo, invb0 = (nib0 & 1u) ? invb_hi : invb_lo;
            double base1 = (nib0 & 2u) ? base_hi : base_lo, invb1 = (nib0 & 2u) ? invb_hi : invb_lo;
            double q0 = __dadd_rn(__fma_rn(Cv, invb0, RND_BIG), -RND_BIG);
            double c0 = __fma_rn(-q0, base0, Cv);
            double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
            double c1 = __fma_rn(-q1, base1, q0);
            double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
            double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            sx[si_dst] = c0 * w0; sy[si_dst] = c1 * w1;
            s_carry[c] = q1;
        }
        __syncwarp();
        do_fwd_store(ep_buf, DeltaU0, b_dst, false);
    }
    __syncthreads();

    if (side == 0) {
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr2_d = __ldg(&Wr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&Wr[(r_dst + 1) * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = lane + e * 32;
            int c_dst = (b + 1 == B) ? ((c + 1 == 256) ? 0 : (c + 1)) : c;
            double q1 = s_carry[c];
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            if (q1 != 0.0) {
                double2 wcd = __ldg(&Wc[c_dst]);
                int fpos1 = (r_dst + 1) * 256 + c_dst;
                uint32_t nib1 = (__ldcs(&rcf[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                double base2 = (nib1 & 1u) ? base_hi : base_lo, invb2 = (nib1 & 1u) ? invb_hi : invb_lo;
                double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                double c2 = __fma_rn(-q2, base2, q1);
                double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
            } else { sx[si_dst] = 0.0; sy[si_dst] = 0.0; }
        }
        __syncwarp();
        do_fwd_store(ep_buf, DeltaU1, b_dst, false);
        flush_err_warp<TrackErr>(&err_arr[cid], max_err_hi, bad_mask, local_max_err, lane);
    }
}

// ============================================================================
// 1C. GOOD-THOMAS PFA PRIMITIVES + ZERO-SPILL, DIRECT STG.E.128 pipeMixed
// ============================================================================
template<int Rw, int Mw, int HT, bool Inv, typename SyncFn>
__device__ __forceinline__ void pfa_odd_stage(double* __restrict__ sx, double* __restrict__ sy, int tid, SyncFn sync_fn) {
    if constexpr (Rw == 45 && Mw == 8) {
        if constexpr (!Inv) {
            for (int t = tid; t < 72; t += HT) {
                int q2 = t >> 3, m = t & 7;
                cpx v[5];
                #pragma unroll
                for (int q1 = 0; q1 < 5; ++q1) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); v[q1]=make_double2(sx[i],sy[i]); }
                dft5<false>(v);
                #pragma unroll
                for (int q1 = 0; q1 < 5; ++q1) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); sx[i]=v[q1].x; sy[i]=v[q1].y; }
            }
            sync_fn();
            for (int t = tid; t < 40; t += HT) {
                int q1 = t >> 3, m = t & 7;
                cpx v[9];
                #pragma unroll
                for (int q2 = 0; q2 < 9; ++q2) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); v[q2]=make_double2(sx[i],sy[i]); }
                dft9<false>(v);
                #pragma unroll
                for (int q2 = 0; q2 < 9; ++q2) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); sx[i]=v[q2].x; sy[i]=v[q2].y; }
            }
        } else {
            for (int t = tid; t < 40; t += HT) {
                int q1 = t >> 3, m = t & 7;
                cpx v[9];
                #pragma unroll
                for (int q2 = 0; q2 < 9; ++q2) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); v[q2]=make_double2(sx[i],sy[i]); }
                dft9<true>(v);
                #pragma unroll
                for (int q2 = 0; q2 < 9; ++q2) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); sx[i]=v[q2].x; sy[i]=v[q2].y; }
            }
            sync_fn();
            for (int t = tid; t < 72; t += HT) {
                int q2 = t >> 3, m = t & 7;
                cpx v[5];
                #pragma unroll
                for (int q1 = 0; q1 < 5; ++q1) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); v[q1]=make_double2(sx[i],sy[i]); }
                dft5<true>(v);
                #pragma unroll
                for (int q1 = 0; q1 < 5; ++q1) { uint32_t i = smem_idx_W<45,8>((q1*9+q2)*8+m); sx[i]=v[q1].x; sy[i]=v[q1].y; }
            }
        }
    } else if constexpr (Rw == 15 && Mw == 32) {
        if constexpr (!Inv) {
            for (int t = tid; t < 160; t += HT) {
                int q2 = t >> 5, m = t & 31;
                uint32_t i0=smem_idx_W<15,32>((0*5+q2)*32+m), i1=smem_idx_W<15,32>((1*5+q2)*32+m), i2=smem_idx_W<15,32>((2*5+q2)*32+m);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]), v2=make_double2(sx[i2],sy[i2]);
                dft3<false>(v0, v1, v2);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y;
            }
            sync_fn();
            for (int t = tid; t < 96; t += HT) {
                int q1 = t >> 5, m = t & 31;
                cpx v[5];
                #pragma unroll
                for (int q2 = 0; q2 < 5; ++q2) { uint32_t i = smem_idx_W<15,32>((q1*5+q2)*32+m); v[q2]=make_double2(sx[i],sy[i]); }
                dft5<false>(v);
                #pragma unroll
                for (int q2 = 0; q2 < 5; ++q2) { uint32_t i = smem_idx_W<15,32>((q1*5+q2)*32+m); sx[i]=v[q2].x; sy[i]=v[q2].y; }
            }
        } else {
            for (int t = tid; t < 96; t += HT) {
                int q1 = t >> 5, m = t & 31;
                cpx v[5];
                #pragma unroll
                for (int q2 = 0; q2 < 5; ++q2) { uint32_t i = smem_idx_W<15,32>((q1*5+q2)*32+m); v[q2]=make_double2(sx[i],sy[i]); }
                dft5<true>(v);
                #pragma unroll
                for (int q2 = 0; q2 < 5; ++q2) { uint32_t i = smem_idx_W<15,32>((q1*5+q2)*32+m); sx[i]=v[q2].x; sy[i]=v[q2].y; }
            }
            sync_fn();
            for (int t = tid; t < 160; t += HT) {
                int q2 = t >> 5, m = t & 31;
                uint32_t i0=smem_idx_W<15,32>((0*5+q2)*32+m), i1=smem_idx_W<15,32>((1*5+q2)*32+m), i2=smem_idx_W<15,32>((2*5+q2)*32+m);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]), v2=make_double2(sx[i2],sy[i2]);
                dft3<true>(v0, v1, v2);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y;
            }
        }
    } else {
        for (int m = tid; m < Mw; m += HT) {
            cpx v[Rw];
            #pragma unroll
            for (int q = 0; q < Rw; ++q) { uint32_t i = smem_idx_W<Rw,Mw>((uint32_t)(q * Mw + m)); v[q] = make_double2(sx[i], sy[i]); }
            if constexpr (Rw == 3) dft3<Inv>(v[0], v[1], v[2]);
            else if constexpr (Rw == 5) dft5<Inv>(v);
            else if constexpr (Rw == 7) dft7<Inv>(v);
            else if constexpr (Rw == 9) dft9<Inv>(v);
            #pragma unroll
            for (int q = 0; q < Rw; ++q) { uint32_t i = smem_idx_W<Rw,Mw>((uint32_t)(q * Mw + m)); sx[i] = v[q].x; sy[i] = v[q].y; }
        }
    }
}

template<int Rw, int Mw, int HT, typename SyncFn>
__device__ __forceinline__ void pfa_pow2_fwd_dif(double* __restrict__ sx, double* __restrict__ sy,
                                                 const cpx* __restrict__ twM, int tid, SyncFn sync_fn) {
    if constexpr (Mw == 8) {
        for (int q = tid; q < Rw; q += HT) {
            uint32_t base = (uint32_t)q * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,8>(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,8>(base + k); sx[i] = v[k].x; sy[i] = v[k].y; }
        }
    } else if constexpr (Mw == 16) {
        constexpr int n1 = Rw * 4;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 2, lt = (uint32_t)t & 3u, base = q * 16u;
            uint32_t i0=smem_idx_W<Rw,16>(base+lt), i1=smem_idx_W<Rw,16>(base+lt+4),
                     i2=smem_idx_W<Rw,16>(base+lt+8), i3=smem_idx_W<Rw,16>(base+lt+12);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<false>(v0, v1, v2, v3);
            v1=cmul(v1,__ldg(&twM[lt])); v2=cmul(v2,__ldg(&twM[2*lt])); v3=cmul(v3,__ldg(&twM[3*lt]));
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
        sync_fn();
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 4u;
            uint32_t i0=smem_idx_W<Rw,16>(base), i1=smem_idx_W<Rw,16>(base+1),
                     i2=smem_idx_W<Rw,16>(base+2), i3=smem_idx_W<Rw,16>(base+3);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<false>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
    } else if constexpr (Mw == 32) {
        constexpr int n1 = Rw * 8;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 3, lt = (uint32_t)t & 7u, base = q * 32u;
            uint32_t i0=smem_idx_W<Rw,32>(base+lt), i1=smem_idx_W<Rw,32>(base+lt+8),
                     i2=smem_idx_W<Rw,32>(base+lt+16), i3=smem_idx_W<Rw,32>(base+lt+24);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<false>(v0, v1, v2, v3);
            v1=cmul(v1,__ldg(&twM[lt])); v2=cmul(v2,__ldg(&twM[2*lt])); v3=cmul(v3,__ldg(&twM[3*lt]));
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
        sync_fn();
        constexpr int n2 = Rw * 4;
        for (int g = tid; g < n2; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,32>(base+k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,32>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Mw == 64) {
        constexpr int n1 = Rw * 8;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 3, lt = (uint32_t)t & 7u, base = q * 64u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+lt+k*8); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k]=cmul(v[k], __ldg(&twM[(k*lt)&63]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+lt+k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Mw == 128) {
        constexpr int n0 = Rw * 64;
        for (int t = tid; t < n0; t += HT) {
            uint32_t q = (uint32_t)t >> 6, lt = (uint32_t)t & 63u, base = q * 128u;
            uint32_t i0 = smem_idx_W<Rw,128>(base + lt), i1 = smem_idx_W<Rw,128>(base + lt + 64u);
            cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
            dft2(a, b); b = cmul(b, __ldg(&twM[lt]));
            sx[i0]=a.x; sy[i0]=a.y; sx[i1]=b.x; sy[i1]=b.y;
        }
        sync_fn();
        constexpr int n1 = Rw * 16;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 4, h = ((uint32_t)t >> 3) & 1u, lt = (uint32_t)t & 7u;
            uint32_t base = q * 128u + h * 64u + lt; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k*8); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(2*k*lt) & 127]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Mw == 256) {
        constexpr int n0 = Rw * 64;
        for (int t = tid; t < n0; t += HT) {
            uint32_t q = (uint32_t)t >> 6, lt = (uint32_t)t & 63u, base = q * 256u;
            uint32_t i0=smem_idx_W<Rw,256>(base+lt), i1=smem_idx_W<Rw,256>(base+lt+64),
                     i2=smem_idx_W<Rw,256>(base+lt+128), i3=smem_idx_W<Rw,256>(base+lt+192);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<false>(v0, v1, v2, v3);
            v1=cmul(v1,__ldg(&twM[lt])); v2=cmul(v2,__ldg(&twM[(2*lt)&255])); v3=cmul(v3,__ldg(&twM[(3*lt)&255]));
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
        sync_fn();
        constexpr int n1 = Rw * 32;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 5, b4 = ((uint32_t)t >> 3) & 3u, lt = (uint32_t)t & 7u;
            uint32_t base = q * 256u + b4 * 64u + lt; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k*8); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(4*k*lt) & 255]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    }
}

template<int Rw, int Mw, int HT, typename SyncFn>
__device__ __forceinline__ void pfa_pow2_inv_dit(double* __restrict__ sx, double* __restrict__ sy,
                                                 const cpx* __restrict__ twM, int tid, SyncFn sync_fn) {
    if constexpr (Mw == 8) {
        for (int q = tid; q < Rw; q += HT) {
            uint32_t base = (uint32_t)q * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,8>(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,8>(base + k); sx[i] = v[k].x; sy[i] = v[k].y; }
        }
    } else if constexpr (Mw == 16) {
        constexpr int n1 = Rw * 4;
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 4u;
            uint32_t i0=smem_idx_W<Rw,16>(base), i1=smem_idx_W<Rw,16>(base+1),
                     i2=smem_idx_W<Rw,16>(base+2), i3=smem_idx_W<Rw,16>(base+3);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<true>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
        sync_fn();
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 2, lt = (uint32_t)t & 3u, base = q * 16u;
            uint32_t i0=smem_idx_W<Rw,16>(base+lt), i1=smem_idx_W<Rw,16>(base+lt+4),
                     i2=smem_idx_W<Rw,16>(base+lt+8), i3=smem_idx_W<Rw,16>(base+lt+12);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            v1=cmul_conj(v1,__ldg(&twM[lt])); v2=cmul_conj(v2,__ldg(&twM[2*lt])); v3=cmul_conj(v3,__ldg(&twM[3*lt]));
            dft4<true>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
    } else if constexpr (Mw == 32) {
        constexpr int n2 = Rw * 4;
        for (int g = tid; g < n2; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,32>(base+k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,32>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        constexpr int n1 = Rw * 8;
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 3, lt = (uint32_t)t & 7u, base = q * 32u;
            uint32_t i0=smem_idx_W<Rw,32>(base+lt), i1=smem_idx_W<Rw,32>(base+lt+8),
                     i2=smem_idx_W<Rw,32>(base+lt+16), i3=smem_idx_W<Rw,32>(base+lt+24);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            v1=cmul_conj(v1,__ldg(&twM[lt])); v2=cmul_conj(v2,__ldg(&twM[2*lt])); v3=cmul_conj(v3,__ldg(&twM[3*lt]));
            dft4<true>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
    } else if constexpr (Mw == 64) {
        constexpr int n1 = Rw * 8;
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 3, lt = (uint32_t)t & 7u, base = q * 64u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = smem_idx_W<Rw,64>(base+lt+k*8); v[k]=make_double2(sx[i],sy[i]);
                if (k > 0) v[k]=cmul_conj(v[k], __ldg(&twM[(k*lt)&63]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,64>(base+lt+k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Mw == 128) {
        constexpr int n1 = Rw * 16;
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 4, h = ((uint32_t)t >> 3) & 1u, lt = (uint32_t)t & 7u;
            uint32_t base = q * 128u + h * 64u + lt; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = smem_idx_W<Rw,128>(base + k*8); v[k]=make_double2(sx[i],sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(2*k*lt) & 127]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,128>(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        constexpr int n0 = Rw * 64;
        for (int t = tid; t < n0; t += HT) {
            uint32_t q = (uint32_t)t >> 6, lt = (uint32_t)t & 63u, base = q * 128u;
            uint32_t i0 = smem_idx_W<Rw,128>(base + lt), i1 = smem_idx_W<Rw,128>(base + lt + 64u);
            cpx a = make_double2(sx[i0], sy[i0]), b = make_double2(sx[i1], sy[i1]);
            b = cmul_conj(b, __ldg(&twM[lt])); dft2(a, b);
            sx[i0]=a.x; sy[i0]=a.y; sx[i1]=b.x; sy[i1]=b.y;
        }
    } else if constexpr (Mw == 256) {
        constexpr int n1 = Rw * 32;
        for (int g = tid; g < n1; g += HT) {
            uint32_t base = (uint32_t)g * 8u; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k); v[k]=make_double2(sx[i],sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        for (int t = tid; t < n1; t += HT) {
            uint32_t q = (uint32_t)t >> 5, b4 = ((uint32_t)t >> 3) & 3u, lt = (uint32_t)t & 7u;
            uint32_t base = q * 256u + b4 * 64u + lt; cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = smem_idx_W<Rw,256>(base + k*8); v[k]=make_double2(sx[i],sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(4*k*lt) & 255]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,256>(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        constexpr int n0 = Rw * 64;
        for (int t = tid; t < n0; t += HT) {
            uint32_t q = (uint32_t)t >> 6, lt = (uint32_t)t & 63u, base = q * 256u;
            uint32_t i0=smem_idx_W<Rw,256>(base+lt), i1=smem_idx_W<Rw,256>(base+lt+64),
                     i2=smem_idx_W<Rw,256>(base+lt+128), i3=smem_idx_W<Rw,256>(base+lt+192);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            v1=cmul_conj(v1,__ldg(&twM[lt])); v2=cmul_conj(v2,__ldg(&twM[(2*lt)&255])); v3=cmul_conj(v3,__ldg(&twM[(3*lt)&255]));
            dft4<true>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
    }
}

template<int Rw, int Mw, int HT, typename SyncFn>
__device__ __forceinline__ void fftW_pfa_fwd(double* __restrict__ sx, double* __restrict__ sy,
                                             const cpx* __restrict__ twM, int tid, SyncFn sync_fn) {
    if constexpr (Rw == 1 && Mw == 64) {
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(k*tid)&63]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        if (tid < 8) {
            cpx v[8]; int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Rw == 1 && Mw == 256) {
        if (tid < 32) fft256_warp_dif<false, 0>(sx, sy, twM, tid);
    } else if constexpr (Rw == 1 && Mw == 512) {
        cpx v[8];
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(k*tid)&511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        {
            int bb = tid >> 3, j = tid & 7, base = bb*64 + j;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(8*k*j)&511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else {
        pfa_odd_stage<Rw, Mw, HT, false>(sx, sy, tid, sync_fn);
        sync_fn();
        pfa_pow2_fwd_dif<Rw, Mw, HT>(sx, sy, twM, tid, sync_fn);
    }
}

template<int Rw, int Mw, int HT, typename SyncFn>
__device__ __forceinline__ void fftW_pfa_inv(double* __restrict__ sx, double* __restrict__ sy,
                                             const cpx* __restrict__ twM, int tid, SyncFn sync_fn) {
    if constexpr (Rw == 1 && Mw == 64) {
        if (tid < 8) {
            cpx v[8]; int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(k*tid)&63]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Rw == 1 && Mw == 256) {
        if (tid < 32) fft256_warp_dit<true, 0>(sx, sy, twM, tid);
    } else if constexpr (Rw == 1 && Mw == 512) {
        cpx v[8];
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        {
            int bb = tid >> 3, j = tid & 7, base = bb*64 + j;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(8*k*j)&511]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        sync_fn();
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(k*tid)&511]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else {
        pfa_pow2_inv_dit<Rw, Mw, HT>(sx, sy, twM, tid, sync_fn);
        sync_fn();
        pfa_odd_stage<Rw, Mw, HT, true>(sx, sy, tid, sync_fn);
    }
}

template<int Rw, int Mw, int HT, int MinBlks, bool TrackErr, bool Top2>
__global__ __launch_bounds__(2 * HT, MinBlks) void carryFused_pipeMixed_kernel(
    cpx* __restrict__ D_slab,
    cpx* __restrict__ U0_slab,
    cpx* __restrict__ U1_slab,
    uint64_t* __restrict__ err_arr,
    const CandMeta* __restrict__ metas,
    const cpx* __restrict__ twM,
    ShapeParam S)
{
    constexpr int W = Rw * Mw;
    constexpr int SMEM_SZ = smem_sz_W<Rw, Mw>();
    __shared__ double bx[2][SMEM_SZ];
    __shared__ double by[2][SMEM_SZ];
    __shared__ double s_carry[W];

    const int cid = blockIdx.y;
    cpx* __restrict__ D = D_slab + (size_t)cid * S.D_stride;
    cpx* __restrict__ DeltaU0 = U0_slab + (size_t)cid * S.U_stride;
    cpx* __restrict__ DeltaU1 = U1_slab + (size_t)cid * S.U_stride;
    const CandMeta* __restrict__ M = &metas[cid];

    const int b = blockIdx.x;
    const int side = (HT == 32) ? (threadIdx.x >> 5) : (threadIdx.x >> 6);
    const int tid  = threadIdx.x & (HT - 1);
    const int r0 = __ldg(&S.r_start[b]), r1 = __ldg(&S.r_start[b + 1]);
    const int nrows = r1 - r0;
    const int H = (int)S.H, B = (int)S.B;

    for (int i = threadIdx.x; i < W; i += 2 * HT) s_carry[i] = 0.0;
    __syncthreads();

    uint32_t max_err_hi = 0u, bad_mask = 0u;
    double local_max_err = 0.0;

    auto sync_h0 = []() { if constexpr (HT == 32) __syncwarp(); else bar_sync_64_c<1>(); };
    auto sync_h1 = []() { if constexpr (HT == 32) __syncwarp(); else bar_sync_64_c<2>(); };

    auto do_fwd_store = [&](int buf, cpx* __restrict__ dst_ptr, int dst_row, bool is_D, auto sfn) {
        double* sx = bx[buf]; double* sy = by[buf];
        fftW_pfa_fwd<Rw, Mw, HT>(sx, sy, twM, tid, sfn);
        sfn();
        for (int slot = tid; slot < W; slot += HT) {
            uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
            if (is_D) dst_ptr[D_offset(dst_row, slot, W)] = make_double2(sx[si], sy[si]);
            else      dst_ptr[(size_t)dst_row * W + slot] = make_double2(sx[si], sy[si]);
        }
    };

    const int b_dst = (b + 1 == B) ? 0 : (b + 1);
    const int r_dst = __ldg(&S.r_start[b_dst]);
    constexpr bool FUSE_ODD_CARRY = (Rw <= 9 && Mw == HT);

    for (int s = 0; s <= nrows; ++s) {
        if (side == 0) {
            if (s < nrows) {
                int r = r0 + s;
                double* sx = bx[s & 1]; double* sy = by[s & 1];
                for (int slot = tid; slot < W; slot += HT) {
                    cpx dv = __ldg(&D[D_offset(r, slot, W)]);
                    uint32_t si = (uint32_t)__ldg(&S.slot_to_si[slot]);
                    sx[si] = dv.x; sy[si] = dv.y;
                }
                sync_h0();
                const double2* __restrict__ Wc = M->Wc_iwc;
                const double2* __restrict__ Wr = M->Wr_iwr;
                const uint32_t* __restrict__ rcf = M->rc_flags;
                const double base_lo = M->base_lo, base_hi = M->base_hi;
                const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
                const double2 wr0 = __ldg(&Wr[r * 2]);
                const double2 wr1 = __ldg(&Wr[r * 2 + 1]);
                const int flag_row_base = r * W;
                double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0;

                if constexpr (FUSE_ODD_CARRY) {
                    pfa_pow2_inv_dit<Rw, Mw, HT>(sx, sy, twM, tid, sync_h0);
                    sync_h0();
                    cpx v[Rw];
                    #pragma unroll
                    for (int q = 0; q < Rw; ++q) {
                        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)(q * Mw + tid));
                        v[q] = make_double2(sx[si], sy[si]);
                    }
                    if constexpr (Rw == 3) dft3<true>(v[0], v[1], v[2]);
                    else if constexpr (Rw == 5) dft5<true>(v);
                    else if constexpr (Rw == 7) dft7<true>(v);
                    else if constexpr (Rw == 9) dft9<true>(v);

                    #pragma unroll
                    for (int q = 0; q < Rw; ++q) {
                        int p = q * Mw + tid;
                        int fpos = flag_row_base + p;
                        uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                        double2 wc = __ldg(&Wc[p]);
                        double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
                        if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                        double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
                        if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
                        double cin = s_carry[p];
                        double r_0, r_1;
                        unweight_round_pair<TrackErr>(v[q].x, v[q].y, iw0, iw1, r_0, r_1, max_err_hi, bad_mask, local_max_err);
                        if (q == Rw - 1) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; }
                        double base0 = (nib & 1u) ? base_hi : base_lo, invb0 = (nib & 1u) ? invb_hi : invb_lo;
                        double base1 = (nib & 2u) ? base_hi : base_lo, invb1 = (nib & 2u) ? invb_hi : invb_lo;
                        double vv0 = r_0 + cin;
                        double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
                        double d0 = __fma_rn(-q0, base0, vv0);
                        double vv1 = r_1 + q0;
                        double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
                        double d1 = __fma_rn(-q1, base1, vv1);
                        s_carry[p] = q1;
                        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)p);
                        sx[si] = d0 * w0; sy[si] = d1 * w1;
                    }
                    if (__builtin_expect(r == H - 1 && tid == Mw - 1 && M->top_t < S.L, 0)) {
                        int fpos = flag_row_base + (W - 1);
                        uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                        double2 wc = __ldg(&Wc[W - 1]);
                        double lw0 = wc.x * wr0.x; if (nib & 4u) lw0 *= 0.5;
                        double lw1 = wc.x * wr1.x; if (nib & 8u) lw1 *= 0.5;
                        TopFoldOut tf = fold_top_dispatch<Top2>(last_r0, last_r1, last_cin, (int)M->b_lo + (int)(nib & 1u), M->k, M->inv_k, M->top_m, M->top_t == S.L - 2u);
                        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)(W - 1));
                        sx[si] = (double)tf.d0 * lw0; sy[si] = (double)tf.d1 * lw1;
                        s_carry[W - 1] = (double)tf.q;
                    }
                } else {
                    fftW_pfa_inv<Rw, Mw, HT>(sx, sy, twM, tid, sync_h0);
                    sync_h0();
                    constexpr int last_tid = (W - 1) % HT;
                    for (int p = tid; p < W; p += HT) {
                        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)p);
                        double vx = sx[si], vy = sy[si];
                        int fpos = flag_row_base + p;
                        uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                        double2 wc = __ldg(&Wc[p]);
                        double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
                        if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                        double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
                        if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
                        double cin = s_carry[p];
                        double r_0, r_1;
                        unweight_round_pair<TrackErr>(vx, vy, iw0, iw1, r_0, r_1, max_err_hi, bad_mask, local_max_err);
                        if (p == W - 1) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; }
                        double base0 = (nib & 1u) ? base_hi : base_lo, invb0 = (nib & 1u) ? invb_hi : invb_lo;
                        double base1 = (nib & 2u) ? base_hi : base_lo, invb1 = (nib & 2u) ? invb_hi : invb_lo;
                        double vv0 = r_0 + cin;
                        double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
                        double d0 = __fma_rn(-q0, base0, vv0);
                        double vv1 = r_1 + q0;
                        double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
                        double d1 = __fma_rn(-q1, base1, vv1);
                        s_carry[p] = q1;
                        sx[si] = d0 * w0; sy[si] = d1 * w1;
                    }
                    if (__builtin_expect(r == H - 1 && tid == last_tid && M->top_t < S.L, 0)) {
                        int fpos = flag_row_base + (W - 1);
                        uint32_t nib = (__ldcs(&rcf[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                        double2 wc = __ldg(&Wc[W - 1]);
                        double lw0 = wc.x * wr0.x; if (nib & 4u) lw0 *= 0.5;
                        double lw1 = wc.x * wr1.x; if (nib & 8u) lw1 *= 0.5;
                        TopFoldOut tf = fold_top_dispatch<Top2>(last_r0, last_r1, last_cin, (int)M->b_lo + (int)(nib & 1u), M->k, M->inv_k, M->top_m, M->top_t == S.L - 2u);
                        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)(W - 1));
                        sx[si] = (double)tf.d0 * lw0; sy[si] = (double)tf.d1 * lw1;
                        s_carry[W - 1] = (double)tf.q;
                    }
                }
            } else {
                const double2* __restrict__ Wc = M->Wc_iwc;
                const double2* __restrict__ Wr = M->Wr_iwr;
                const uint32_t* __restrict__ rcf = M->rc_flags;
                const double base_lo = M->base_lo, base_hi = M->base_hi;
                const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
                const double2 wr0_d = __ldg(&Wr[r_dst * 2]);
                const double2 wr1_d = __ldg(&Wr[r_dst * 2 + 1]);
                int ep_buf = nrows & 1;
                double* sx = bx[ep_buf]; double* sy = by[ep_buf];
                for (int p = tid; p < W; p += HT) {
                    int p_dst = (b + 1 == B) ? (int)__ldg(&S.p_next[p]) : p;
                    double2 wcd = __ldg(&Wc[p_dst]);
                    int fpos0 = r_dst * W + p_dst;
                    uint32_t nib0 = (__ldcs(&rcf[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;
                    double Cv = s_carry[p];
                    double base0 = (nib0 & 1u) ? base_hi : base_lo, invb0 = (nib0 & 1u) ? invb_hi : invb_lo;
                    double base1 = (nib0 & 2u) ? base_hi : base_lo, invb1 = (nib0 & 2u) ? invb_hi : invb_lo;
                    double q0 = __dadd_rn(__fma_rn(Cv, invb0, RND_BIG), -RND_BIG);
                    double c0 = __fma_rn(-q0, base0, Cv);
                    double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
                    double c1 = __fma_rn(-q1, base1, q0);
                    double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
                    double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
                    uint32_t si_dst = smem_idx_W<Rw, Mw>((uint32_t)p_dst);
                    sx[si_dst] = c0 * w0; sy[si_dst] = c1 * w1;
                    s_carry[p] = q1;
                }
                sync_h0();
                do_fwd_store(ep_buf, DeltaU0, b_dst, false, sync_h0);
            }
        } else {
            if (s > 0) do_fwd_store((s - 1) & 1, D, r0 + s - 1, true, sync_h1);
        }
        __syncthreads();
    }

    if (side == 0) {
        const double2* __restrict__ Wc = M->Wc_iwc;
        const double2* __restrict__ Wr = M->Wr_iwr;
        const uint32_t* __restrict__ rcf = M->rc_flags;
        const double base_lo = M->base_lo, base_hi = M->base_hi;
        const double invb_lo = M->inv_base_lo, invb_hi = M->inv_base_hi;
        const double2 wr2_d = __ldg(&Wr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&Wr[(r_dst + 1) * 2 + 1]);
        int ep_buf = nrows & 1;
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        for (int p = tid; p < W; p += HT) {
            int p_dst = (b + 1 == B) ? (int)__ldg(&S.p_next[p]) : p;
            double q1 = s_carry[p];
            uint32_t si_dst = smem_idx_W<Rw, Mw>((uint32_t)p_dst);
            if (q1 != 0.0) {
                double2 wcd = __ldg(&Wc[p_dst]);
                int fpos1 = (r_dst + 1) * W + p_dst;
                uint32_t nib1 = (__ldcs(&rcf[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                double base2 = (nib1 & 1u) ? base_hi : base_lo, invb2 = (nib1 & 1u) ? invb_hi : invb_lo;
                double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                double c2 = __fma_rn(-q2, base2, q1);
                double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
            } else { sx[si_dst] = 0.0; sy[si_dst] = 0.0; }
        }
        sync_h0();
        do_fwd_store(ep_buf, DeltaU1, b_dst, false, sync_h0);
        flush_err_warp<TrackErr>(&err_arr[cid], max_err_hi, bad_mask, local_max_err, tid & 31);
    }
}

template<bool TrackErr, bool Top2>
__global__ void carryFused_64_kernel(
    cpx* __restrict__ D_slab, cpx* __restrict__ U0_slab, cpx* __restrict__ U1_slab,
    uint64_t* __restrict__ err_arr, const CandMeta* __restrict__ metas, const cpx* __restrict__ twM, ShapeParam S)
{
    __shared__ double sx[64], sy[64], s_carry[64];
    const int cid = blockIdx.y;
    cpx* __restrict__ D = D_slab + (size_t)cid * S.D_stride;
    cpx* __restrict__ DeltaU0 = U0_slab + (size_t)cid * S.U_stride;
    cpx* __restrict__ DeltaU1 = U1_slab + (size_t)cid * S.U_stride;
    const CandMeta M = metas[cid];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int r0 = S.r_start[b], r1 = S.r_start[b + 1], H = (int)S.H, B = (int)S.B;
    s_carry[tid] = 0.0;
    __syncthreads();
    uint32_t max_err_hi = 0u, bad_mask = 0u;
    double local_max_err = 0.0;
    auto sfn = []() { __syncthreads(); };

    for (int r = r0; r < r1; ++r) {
        cpx dv = D[D_offset(r, tid, 64)];
        uint32_t si_l = S.slot_to_si[tid];
        sx[si_l] = dv.x; sy[si_l] = dv.y;
        __syncthreads();
        fftW_pfa_inv<1, 64, 64>(sx, sy, twM, tid, sfn);
        __syncthreads();
        const double2 wr0 = M.Wr_iwr[r * 2], wr1 = M.Wr_iwr[r * 2 + 1];
        uint32_t si = swz_pow2((uint32_t)tid);
        int fpos = r * 64 + tid;
        uint32_t nib = (M.rc_flags[fpos >> 3] >> ((fpos & 7) << 2)) & 15u;
        double2 wc = M.Wc_iwc[tid];
        double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y; if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
        double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y; if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
        double cin = s_carry[tid], r_0, r_1;
        unweight_round_pair<TrackErr>(sx[si], sy[si], iw0, iw1, r_0, r_1, max_err_hi, bad_mask, local_max_err);
        if (__builtin_expect(r == H - 1 && tid == 63 && M.top_t < S.L, 0)) {
            TopFoldOut tf = fold_top_dispatch<Top2>(r_0, r_1, cin, (int)M.b_lo + (int)(nib & 1u), M.k, M.inv_k, M.top_m, M.top_t == S.L - 2u);
            sx[si] = (double)tf.d0 * w0; sy[si] = (double)tf.d1 * w1;
            s_carry[63] = (double)tf.q;
        } else {
            double base0 = (nib & 1u) ? M.base_hi : M.base_lo, invb0 = (nib & 1u) ? M.inv_base_hi : M.inv_base_lo;
            double base1 = (nib & 2u) ? M.base_hi : M.base_lo, invb1 = (nib & 2u) ? M.inv_base_hi : M.inv_base_lo;
            double vv0 = r_0 + cin;
            double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
            double d0 = __fma_rn(-q0, base0, vv0);
            double vv1 = r_1 + q0;
            double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
            double d1 = __fma_rn(-q1, base1, vv1);
            s_carry[tid] = q1;
            sx[si] = d0 * w0; sy[si] = d1 * w1;
        }
        __syncthreads();
        fftW_pfa_fwd<1, 64, 64>(sx, sy, twM, tid, sfn);
        __syncthreads();
        D[D_offset(r, tid, 64)] = make_double2(sx[si_l], sy[si_l]);
    }
    __syncthreads();
    const int b_dst = (b + 1 == B) ? 0 : (b + 1), r_dst = S.r_start[b_dst];
    const int c_dst = (b + 1 == B) ? ((tid + 1 == 64) ? 0 : (tid + 1)) : tid;
    const double2 wr0_d = M.Wr_iwr[r_dst * 2], wr1_d = M.Wr_iwr[r_dst * 2 + 1];
    double2 wcd = M.Wc_iwc[c_dst];
    int fpos0 = r_dst * 64 + c_dst;
    uint32_t nib0 = (M.rc_flags[fpos0 >> 3] >> ((fpos0 & 7) << 2)) & 15u;
    double Cv = s_carry[tid];
    double base0 = (nib0 & 1u) ? M.base_hi : M.base_lo, invb0 = (nib0 & 1u) ? M.inv_base_hi : M.inv_base_lo;
    double base1 = (nib0 & 2u) ? M.base_hi : M.base_lo, invb1 = (nib0 & 2u) ? M.inv_base_hi : M.inv_base_lo;
    double q0 = __dadd_rn(__fma_rn(Cv, invb0, RND_BIG), -RND_BIG);
    double c0 = __fma_rn(-q0, base0, Cv);
    double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
    double c1 = __fma_rn(-q1, base1, q0);
    double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
    double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
    uint32_t si_dst = swz_pow2((uint32_t)c_dst);
    sx[si_dst] = c0 * w0; sy[si_dst] = c1 * w1;
    s_carry[tid] = q1;
    __syncthreads();
    fftW_pfa_fwd<1, 64, 64>(sx, sy, twM, tid, sfn);
    __syncthreads();
    uint32_t si_l = S.slot_to_si[tid];
    DeltaU0[b_dst * 64 + tid] = make_double2(sx[si_l], sy[si_l]);
    __syncthreads();
    const double2 wr2_d = M.Wr_iwr[(r_dst + 1) * 2], wr3_d = M.Wr_iwr[(r_dst + 1) * 2 + 1];
    double q1_r = s_carry[tid];
    if (q1_r != 0.0) {
        int fpos1 = (r_dst + 1) * 64 + c_dst;
        uint32_t nib1 = (M.rc_flags[fpos1 >> 3] >> ((fpos1 & 7) << 2)) & 15u;
        double base2 = (nib1 & 1u) ? M.base_hi : M.base_lo, invb2 = (nib1 & 1u) ? M.inv_base_hi : M.inv_base_lo;
        double q2 = __dadd_rn(__fma_rn(q1_r, invb2, RND_BIG), -RND_BIG);
        double c2 = __fma_rn(-q2, base2, q1_r);
        double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
        double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
        sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
    } else { sx[si_dst] = 0.0; sy[si_dst] = 0.0; }
    __syncthreads();
    fftW_pfa_fwd<1, 64, 64>(sx, sy, twM, tid, sfn);
    __syncthreads();
    DeltaU1[b_dst * 64 + tid] = make_double2(sx[si_l], sy[si_l]);
    flush_err_warp<TrackErr>(&err_arr[cid], max_err_hi, bad_mask, local_max_err, tid & 31);
}

template<int Rw, int Mw>
__global__ void encode_rows_pfa_kernel(const double* __restrict__ in_digits, const uint16_t* __restrict__ p_to_c,
                                       cpx* __restrict__ D, CandMeta M, const cpx* __restrict__ twM, ShapeParam S) {
    constexpr int W = Rw * Mw;
    __shared__ double sx[smem_sz_W<Rw, Mw>()];
    __shared__ double sy[smem_sz_W<Rw, Mw>()];
    int r = blockIdx.x, tid = threadIdx.x, H = (int)S.H;
    const double2 wr0 = M.Wr_iwr[r * 2], wr1 = M.Wr_iwr[r * 2 + 1];
    for (int p = tid; p < W; p += 64) {
        int c = (Rw == 1) ? p : (int)p_to_c[p];
        uint32_t j0 = 2u * ((uint32_t)c * (uint32_t)H + (uint32_t)r);
        double2 wc = M.Wc_iwc[p];
        int fpos = r * W + p;
        uint32_t nib = (M.rc_flags[fpos >> 3] >> ((fpos & 7) << 2)) & 15u;
        double w0 = wc.x * wr0.x; if (nib & 4u) w0 *= 0.5;
        double w1 = wc.x * wr1.x; if (nib & 8u) w1 *= 0.5;
        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)p);
        sx[si] = in_digits[j0] * w0;
        sy[si] = in_digits[j0 + 1u] * w1;
    }
    __syncthreads();
    fftW_pfa_fwd<Rw, Mw, 64>(sx, sy, twM, tid, []() { __syncthreads(); });
    __syncthreads();
    for (int slot = tid; slot < W; slot += 64) {
        uint32_t si = S.slot_to_si[slot];
        D[D_offset(r, slot, W)] = make_double2(sx[si], sy[si]);
    }
}

template<int Rw, int Mw>
__global__ void decode_rows_pfa_kernel(const cpx* __restrict__ D, const cpx* __restrict__ U0, const cpx* __restrict__ U1,
                                       CandMeta M, const uint16_t* __restrict__ p_to_c,
                                       double* __restrict__ out_digits, const cpx* __restrict__ twM, ShapeParam S) {
    constexpr int W = Rw * Mw;
    __shared__ double sx[smem_sz_W<Rw, Mw>()];
    __shared__ double sy[smem_sz_W<Rw, Mw>()];
    int r = blockIdx.x, tid = threadIdx.x, H = (int)S.H;
    int tag = S.row_to_blk[r];
    for (int slot = tid; slot < W; slot += 64) {
        cpx v = D[D_offset(r, slot, W)];
        if (tag >= 0) v = cadd(v, U0[tag * W + slot]);
        else if (tag <= -1000) v = cadd(v, U1[(-(tag + 1000) - 1) * W + slot]);
        uint32_t si = S.slot_to_si[slot];
        sx[si] = v.x; sy[si] = v.y;
    }
    __syncthreads();
    fftW_pfa_inv<Rw, Mw, 64>(sx, sy, twM, tid, []() { __syncthreads(); });
    __syncthreads();
    double invW = 1.0 / (double)W;
    const double2 wr0 = M.Wr_iwr[r * 2], wr1 = M.Wr_iwr[r * 2 + 1];
    for (int p = tid; p < W; p += 64) {
        int c = (Rw == 1) ? p : (int)p_to_c[p];
        uint32_t j0 = 2u * ((uint32_t)c * (uint32_t)H + (uint32_t)r);
        double2 wc = M.Wc_iwc[p];
        int fpos = r * W + p;
        uint32_t nib = (M.rc_flags[fpos >> 3] >> ((fpos & 7) << 2)) & 15u;
        double w0 = wc.x * wr0.x; if (nib & 4u) w0 *= 0.5;
        double w1 = wc.x * wr1.x; if (nib & 8u) w1 *= 0.5;
        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)p);
        out_digits[j0]      = rint(sx[si] * invW / w0);
        out_digits[j0 + 1u] = rint(sy[si] * invW / w1);
    }
}

// ============================================================================
// HOST: Fast O(L) Setup, Per-Kernel Optimal Carveouts, Shared ShapeTables, BatchEngine
// ============================================================================
static uint64_t log2_frac64(uint64_t k) {
    int e = 63 - __builtin_clzll(k);
    unsigned __int128 y = (unsigned __int128)k << (63 - e);
    uint64_t f = 0;
    for (int i = 0; i < 64; i++) { y = (y * y) >> 63; f <<= 1; if (y >> 64) { f |= 1; y >>= 1; } }
    return f;
}
static double exact_weight(uint64_t k, uint64_t n, uint32_t L, uint64_t lam, uint64_t j, uint64_t sj) {
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(k));
    unsigned __int128 whole = (unsigned __int128)j * (n + ik);
    unsigned __int128 qa = whole / L, ra = whole % L;
    unsigned __int128 num = ((unsigned __int128)(sj - qa) * L << 64) - ((ra << 64) + (unsigned __int128)j * lam);
    return exp2((double)(num / L) / 18446744073709551616.0);
}
static void host_sincospi(double x, double& s, double& c) {
    double q = nearbyint(2.0 * x), r = x - q * 0.5;
    double sr = sin(M_PI * r), cr = cos(M_PI * r);
    if (r == 0.0) { sr = 0.0; cr = 1.0; }
    switch ((int64_t)q & 3) {
        case 0: s = sr; c = cr; break;
        case 1: s = cr; c = -sr; break;
        case 2: s = -sr; c = -cr; break;
        default: s = -cr; c = sr; break;
    }
}
static cpx make_root(uint64_t u, uint64_t order) {
    double s, c; host_sincospi(2.0 * (double)(u % order) / (double)order, s, c);
    return make_double2(c, -s);
}
static uint64_t modinv_u64(uint64_t a, uint64_t m) {
    if (m == 1) return 0;
    int64_t t = 0, newt = 1, r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr, tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}
static uint32_t host_smem_idx_W(int Rw, int Mw, uint32_t i) {
    if (Rw == 1) return i ^ (i >> 3);
    if (Mw == 8)   return smem_idx_W<45, 8>(i);
    if (Mw == 16)  return smem_idx_W<9, 16>(i);
    if (Mw == 32)  return smem_idx_W<9, 32>(i);
    if (Mw == 64)  return smem_idx_W<5, 64>(i);
    if (Mw == 128) return smem_idx_W<3, 128>(i);
    return smem_idx_W<3, 256>(i);
}
static int host_smem_sz_W(int Rw, int Mw) {
    if (Rw == 1) return Mw;
    if (Mw == 8) return Rw * 8;
    if (Mw == 16) return Rw * 20;
    if (Mw == 32) return (Rw - 1) * 40 + (((Rw - 1) & 2) << 1) + 32;
    if (Mw == 64) return Rw * 72;
    return Rw * Mw;
}
static int host_p_of_c(int Rw, int Mw, int c) {
    if (Rw == 1) return c;
    if (Rw == 45 && Mw == 8)  return ((c % 5) * 9 + (c % 9)) * 8 + (c & 7);
    if (Rw == 15 && Mw == 32) return ((c % 3) * 5 + (c % 5)) * 32 + (c & 31);
    return (c % Rw) * Mw + (c & (Mw - 1));
}
static int host_pfa_freq_to_dif_idx(int Rw, int Mw, int kc) {
    if (Rw == 1) {
        if (Mw == 512) return ((kc & 7) << 6) | (kc & 0x38) | (kc >> 6);
        if (Mw == 256) return ((kc & 3) << 6) | (((kc >> 2) & 7) << 3) | (kc >> 5);
        return ((kc & 7) << 3) | (kc >> 3);
    }
    auto drev = [](int M, int mf) -> int {
        if (M == 8)   return mf;
        if (M == 16)  return ((mf & 3) << 2) | (mf >> 2);
        if (M == 32)  return ((mf & 3) << 3) | (mf >> 2);
        if (M == 64)  return ((mf & 7) << 3) | (mf >> 3);
        if (M == 128) return ((mf & 1) << 6) | (((mf >> 1) & 7) << 3) | (mf >> 4);
        return ((mf & 3) << 6) | (((mf >> 2) & 7) << 3) | (mf >> 5);
    };
    if (Rw == 45 && Mw == 8)  return (((3 * kc) % 5) * 9 + ((7 * kc) % 9)) * 8 + ((5 * kc) & 7);
    if (Rw == 15 && Mw == 32) return ((kc % 3) * 5 + (kc % 5)) * 32 + drev(32, (15 * kc) & 31);
    int a = (int)modinv_u64((uint64_t)Mw, (uint64_t)Rw), b = (int)modinv_u64((uint64_t)Rw, (uint64_t)Mw);
    return ((a * kc) % Rw) * Mw + drev(Mw, (b * kc) & (Mw - 1));
}

struct Shape { uint32_t L; int Rw, Mw, H; int W() const { return Rw * Mw; } };
static const Shape kShapes[] = {
    {    8192,  1,  64,   64 },
    {   18432,  9,  16,   64 },
    {   32768,  1, 256,   64 },
    {   49152,  3, 128,   64 },
    {   65536,  1, 512,   64 },
    {   73728,  9,  16,  256 },
    {   81920,  5,  32,  256 },
    {   98304,  3,  64,  256 },
    {  114688,  7,  32,  256 },
    {  131072,  1, 256,  256 },
    {  147456,  9,  32,  256 },
    {  163840,  5,  64,  256 },
    {  196608,  3,  64,  512 },
    {  229376,  7,  32,  512 },
    {  262144,  1, 256,  512 },
    {  294912,  9,  32,  512 },
    {  327680,  5,  64,  512 },
    {  368640, 45,   8,  512 },
    {  393216,  3, 128,  512 },
    {  458752,  7,  64,  512 },
    {  491520, 15,  32,  512 },
    {  524288,  1, 512,  512 },
    {  589824,  9,  64,  512 },
    {  655360,  5, 128,  512 },
    {  786432,  3, 256,  512 },
    { 1048576,  1, 512, 1024 },
};

static double safe_bpw(uint32_t L, uint64_t k) {
    double C = (TW_MODE == 2) ? 24.99 : ((TW_MODE == 1) ? 24.92 : 24.74);
    return C - 0.25 * log2((double)L) - 0.25 * log2(log2((double)L)) - 0.50 * log2((double)k);
}
static bool gpu_shape_valid_for(uint64_t k, uint64_t n, Shape sh) {
    uint32_t L = sh.L;
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(k));
    uint64_t b_lo = (n + ik) / L;
    if (b_lo < 5 || b_lo > 25) return false;
    double need = ceil(log2((double)k * (double)L));
    if ((double)(3 * b_lo) < need + 2.0) return false;
    if (ik + 2 >= 2 * b_lo) return false;
    return true;
}
// V100 26-shape empirical Pareto frontier pruning:
// These 4 heavy-radix shapes (Rw=9 or Rw=15) are strictly slower than the next larger
// lighter-radix shape at every n they cover (still selectable via --force-L for A/B tests):
//   73,728 (9x16x256,  9.32 us/sq) <-- dominated by  81,920 (5x32x256,  7.77 us/sq, +19.9%)
//  147,456 (9x32x256, 14.47 us/sq) <-- dominated by 163,840 (5x64x256, 12.73 us/sq, +13.7%)
//  294,912 (9x32x512, 27.57 us/sq) <-- dominated by 327,680 (5x64x512, 23.89 us/sq, +15.4%)
//  491,520 (15x32x512,41.55 us/sq) <-- dominated by 524,288 (1x512x512,38.67 us/sq, +7.4%..21.3%)
static inline bool is_pareto_dominated_shape(uint32_t L) {
    return (L == 73728u || L == 147456u || L == 294912u || L == 491520u);
}

static Shape select_shape(uint64_t k, uint64_t n, uint32_t force_L = 0, int force_H = 0) {
    double bits_tot = (double)n + log2((double)k);
    for (const auto& s : kShapes) {
        if (force_L != 0) { if (s.L == force_L && (force_H == 0 || s.H == force_H)) return s; }
        else { if (is_pareto_dominated_shape(s.L)) continue; if (gpu_shape_valid_for(k, n, s) && bits_tot / (double)s.L <= safe_bpw(s.L, k)) return s; }
    }
    fprintf(stderr, "No suitable shape for k=%llu n=%llu force_L=%u\n", (unsigned long long)k, (unsigned long long)n, force_L);
    exit(1);
}

// Per-Kernel Optimal Volta Carveout: 64 KB SMEM / 64 KB L1 (carveout=50) for <=21 KB SMEM kernels,
// 96 KB SMEM / 32 KB L1 (carveout=100) for >21 KB SMEM kernels (480K/576K/640K/768K -> +50% to +100% occupancy!)
static void init_volta_carveouts_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto s50  = [](const void* fn) { if (CARVEOUT_LOW >= 0) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, CARVEOUT_LOW); };
        auto s100 = [](const void* fn) { cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
        s50((const void*)tailSquare_512_tp2_kernel);
        s50((const void*)tailSquare_256_tp4_kernel);
        s50((const void*)tailSquare_256_tp2_kernel);
        s50((const void*)tailSquare_1024_tp1_kernel);
        s50((const void*)carryFused_pipe512_kernel<true, false>);
        s50((const void*)carryFused_pipe512_kernel<false, false>);
        s50((const void*)carryFused_pipe512_kernel<true, true>);
        s50((const void*)carryFused_pipe512_kernel<false, true>);
        s50((const void*)carryFused_pipe256_kernel<true, false>);
        s50((const void*)carryFused_pipe256_kernel<false, false>);
        s50((const void*)carryFused_pipe256_kernel<true, true>);
        s50((const void*)carryFused_pipe256_kernel<false, true>);
        // >21 KB SMEM mixed-radix kernels -> 96 KB SMEM carveout!
        s100((const void*)carryFused_pipeMixed_kernel<15,  32, 64, 4, true,  false>);
        s100((const void*)carryFused_pipeMixed_kernel<15,  32, 64, 4, false, false>);
        s100((const void*)carryFused_pipeMixed_kernel<15,  32, 64, 4, true,  true>);
        s100((const void*)carryFused_pipeMixed_kernel<15,  32, 64, 4, false, true>);
        s100((const void*)carryFused_pipeMixed_kernel< 9,  64, 64, 3, true,  false>);
        s100((const void*)carryFused_pipeMixed_kernel< 9,  64, 64, 3, false, false>);
        s100((const void*)carryFused_pipeMixed_kernel< 9,  64, 64, 3, true,  true>);
        s100((const void*)carryFused_pipeMixed_kernel< 9,  64, 64, 3, false, true>);
        s100((const void*)carryFused_pipeMixed_kernel< 5, 128, 64, 3, true,  false>);
        s100((const void*)carryFused_pipeMixed_kernel< 5, 128, 64, 3, false, false>);
        s100((const void*)carryFused_pipeMixed_kernel< 5, 128, 64, 3, true,  true>);
        s100((const void*)carryFused_pipeMixed_kernel< 5, 128, 64, 3, false, true>);
        s100((const void*)carryFused_pipeMixed_kernel< 3, 256, 64, 3, true,  false>);
        s100((const void*)carryFused_pipeMixed_kernel< 3, 256, 64, 3, false, false>);
        s100((const void*)carryFused_pipeMixed_kernel< 3, 256, 64, 3, true,  true>);
        s100((const void*)carryFused_pipeMixed_kernel< 3, 256, 64, 3, false, true>);
        // <=21 KB SMEM mixed-radix kernels -> 64 KB SMEM / 64 KB L1!
        s50((const void*)carryFused_pipeMixed_kernel<45,   8, 64, 3, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 3, 128, 64, 3, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 7,  64, 64, 3, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 5,  64, 64, 3, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 3,  64, 64, 3, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 9,  32, 32, 6, true,  false>);
        s50((const void*)carryFused_pipeMixed_kernel< 9,  16, 32, 6, true,  false>);
    });
}

struct ShapeTables {
    Shape sh;
    int B;
    ShapeParam S;
    TwiddleTable tw2Nc;
    cpx *d_twH = nullptr, *d_tw2H = nullptr, *d_twM = nullptr;
    cpx *d_tw2Nc_hi = nullptr, *d_tw2Nc_lo = nullptr;
    int *d_r_start = nullptr, *d_row_to_blk = nullptr;
    uint16_t *d_slot_to_si = nullptr, *d_slot_to_kc = nullptr, *d_p_next = nullptr, *d_p_to_c = nullptr;
    std::vector<uint16_t> h_p_to_c;

    ShapeTables(Shape s, int force_B = 0) : sh(s) {
        init_volta_carveouts_once();
        int W = sh.W(), H = sh.H;
        if ((W % 4) != 0 || (H % 2) != 0) { fprintf(stderr, "Bad shape %dx%d\n", W, H); exit(1); }
        int sm_count = 80;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        B = force_B;
        if (B <= 0) {
            if (H >= 1024) B = 2 * sm_count;
            else if (H >= 512) B = 2 * sm_count;
            else if (H >= 256) B = sm_count;
            else B = H / 4;
        }
        if (B > H / 2) B = H / 2;
        if (B < 1) B = 1;

        std::vector<int> h_r_start(B + 1);
        int qB = H / B, remB = H % B;
        for (int b = 0; b <= B; ++b) h_r_start[b] = b * qB + std::min(b, remB);
        std::vector<int> h_row_to_blk(H, -1);
        for (int b = 0; b < B; ++b) {
            int rs = h_r_start[b];
            h_row_to_blk[rs] = b;
            h_row_to_blk[rs + 1] = -(b + 1) - 1000;
        }

        h_p_to_c.assign(W, 0);
        std::vector<uint16_t> h_c_to_p(W, 0), h_p_next(W, 0);
        std::vector<uint8_t> seen_p(W, 0);
        for (int c = 0; c < W; ++c) {
            int p = host_p_of_c(sh.Rw, sh.Mw, c);
            if (p < 0 || p >= W || seen_p[p]) { fprintf(stderr, "FATAL PFA p_of_c!\n"); exit(1); }
            seen_p[p] = 1; h_p_to_c[p] = (uint16_t)c; h_c_to_p[c] = (uint16_t)p;
        }
        for (int p = 0; p < W; ++p) h_p_next[p] = h_c_to_p[(h_p_to_c[p] + 1) % W];

        int smem_sz = host_smem_sz_W(sh.Rw, sh.Mw);
        std::vector<uint8_t> seen_si(smem_sz, 0);
        for (int i = 0; i < W; ++i) {
            uint32_t si = host_smem_idx_W(sh.Rw, sh.Mw, (uint32_t)i);
            if ((int)si >= smem_sz || seen_si[si]) { fprintf(stderr, "FATAL smem_idx_W!\n"); exit(1); }
            seen_si[si] = 1;
        }

        std::vector<uint16_t> h_slot_to_kc(W), h_slot_to_si(W);
        h_slot_to_kc[0] = 0; h_slot_to_kc[1] = (uint16_t)(W / 2);
        {
            int np = W / 2;
            std::vector<uint8_t> used(np, 0); used[0] = 1;
            auto bank_of_kc = [&](int kc) -> int {
                int didx = host_pfa_freq_to_dif_idx(sh.Rw, sh.Mw, kc);
                return (int)(host_smem_idx_W(sh.Rw, sh.Mw, (uint32_t)didx) & 15u);
            };
            int out_pair = 1;
            while (out_pair < np) {
                int grp_start_slot = (out_pair * 2) & ~15;
                uint32_t used_mask = 0;
                if (grp_start_slot == 0) used_mask |= (1u << bank_of_kc(0)) | (1u << bank_of_kc(W / 2));
                int grp_end_pair = std::min(np, (grp_start_slot + 16) / 2);
                while (out_pair < grp_end_pair) {
                    int best_p = -1;
                    for (int p = 1; p < np; ++p) {
                        if (used[p]) continue;
                        int ba = bank_of_kc(p), bb = bank_of_kc(W - p);
                        if (ba != bb && !((used_mask >> ba) & 1u) && !((used_mask >> bb) & 1u)) { best_p = p; break; }
                    }
                    if (best_p < 0) {
                        int best_pen = 99;
                        for (int p = 1; p < np; ++p) {
                            if (used[p]) continue;
                            int ba = bank_of_kc(p), bb = bank_of_kc(W - p);
                            int pen = (int)((used_mask >> ba) & 1u) + (int)((used_mask >> bb) & 1u) + (ba == bb);
                            if (pen < best_pen) { best_pen = pen; best_p = p; }
                        }
                    }
                    used[best_p] = 1;
                    used_mask |= (1u << bank_of_kc(best_p)) | (1u << bank_of_kc(W - best_p));
                    h_slot_to_kc[out_pair * 2]     = (uint16_t)best_p;
                    h_slot_to_kc[out_pair * 2 + 1] = (uint16_t)(W - best_p);
                    ++out_pair;
                }
            }
        }
        for (int slot = 0; slot < W; ++slot) {
            int didx = host_pfa_freq_to_dif_idx(sh.Rw, sh.Mw, h_slot_to_kc[slot]);
            h_slot_to_si[slot] = (uint16_t)host_smem_idx_W(sh.Rw, sh.Mw, (uint32_t)didx);
        }

        std::vector<cpx> h_twH(H), h_tw2H(H), h_twM(sh.Mw);
        for (int i = 0; i < H; ++i) { h_twH[i] = make_root(i, H); h_tw2H[i] = make_root(i, 2 * H); }
        for (int i = 0; i < sh.Mw; ++i) h_twM[i] = make_root(i, sh.Mw);
        uint32_t hi_cnt = (sh.L + 255) / 256;
        std::vector<cpx> h_tw2_hi(hi_cnt), h_tw2_lo(256);
        for (uint32_t i = 0; i < hi_cnt; ++i) h_tw2_hi[i] = make_root((uint64_t)i * 256, sh.L);
        for (uint32_t i = 0; i < 256; ++i) h_tw2_lo[i] = make_root(i, sh.L);

        auto up = [](auto** dst, const auto& vec) {
            CK(cudaMalloc(dst, vec.size() * sizeof(vec[0])));
            CK(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        up(&d_twH, h_twH); up(&d_tw2H, h_tw2H); up(&d_twM, h_twM);
        up(&d_tw2Nc_hi, h_tw2_hi); up(&d_tw2Nc_lo, h_tw2_lo);
        up(&d_r_start, h_r_start); up(&d_row_to_blk, h_row_to_blk);
        up(&d_slot_to_si, h_slot_to_si); up(&d_slot_to_kc, h_slot_to_kc);
        up(&d_p_next, h_p_next); up(&d_p_to_c, h_p_to_c);

        size_t Nc = (size_t)W * H;
        tw2Nc = { d_tw2Nc_hi, d_tw2Nc_lo };
        S = { sh.L, (uint32_t)W, (uint32_t)H, (uint32_t)B, Nc + (size_t)D_PAD, (size_t)B * W,
              d_r_start, d_row_to_blk, d_slot_to_si, d_slot_to_kc, d_p_next };
    }

    ~ShapeTables() {
        cudaFree(d_twH); cudaFree(d_tw2H); cudaFree(d_twM);
        cudaFree(d_tw2Nc_hi); cudaFree(d_tw2Nc_lo);
        cudaFree(d_r_start); cudaFree(d_row_to_blk);
        cudaFree(d_slot_to_si); cudaFree(d_slot_to_kc);
        cudaFree(d_p_next); cudaFree(d_p_to_c);
    }

    void launch_tailSquare(cpx* d_D, const cpx* d_U0, const cpx* d_U1, int K, cudaStream_t st) const {
        int W = sh.W(), H = sh.H;
        if (H == 512) {
            tailSquare_512_tp2_kernel<<<dim3(W / 4, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_twH, d_tw2H, tw2Nc, S);
        } else if (H == 256) {
#if TS256_TP4
            if ((W % 8) == 0 && (K * (W / 8) >= 72 || K >= 4))
                tailSquare_256_tp4_kernel<<<dim3(W / 8, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_twH, d_tw2H, tw2Nc, S);
            else
#endif
                tailSquare_256_tp2_kernel<<<dim3(W / 4, K), 128, 0, st>>>(d_D, d_U0, d_U1, d_twH, d_tw2H, tw2Nc, S);
        } else if (H == 1024) {
            tailSquare_1024_tp1_kernel<<<dim3(W / 2, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_twH, d_tw2H, tw2Nc, S);
        } else if (H == 64) {
            tailSquare_64_kernel<<<dim3(W / 2, K), 64, 0, st>>>(d_D, d_U0, d_U1, d_twH, d_tw2H, tw2Nc, S);
        }
    }

    void launch_tailCacheCol(const cpx* d_D, const cpx* d_U0, const cpx* d_U1, cpx* d_F, int K, cudaStream_t st) const {
        int W = sh.W(), H = sh.H;
        if (H == 512)       tailCacheCol_512_tp2_kernel<<<dim3(W / 4, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_F, d_twH, tw2Nc, S);
        else if (H == 256)  tailCacheCol_256_tp2_kernel<<<dim3(W / 4, K), 128, 0, st>>>(d_D, d_U0, d_U1, d_F, d_twH, tw2Nc, S);
        else if (H == 1024) tailCacheCol_1024_tp1_kernel<<<dim3(W / 2, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_F, d_twH, tw2Nc, S);
        else if (H == 64)   tailCacheCol_64_kernel<<<dim3(W / 2, K), 64, 0, st>>>(d_D, d_U0, d_U1, d_F, d_twH, tw2Nc, S);
    }
    void launch_tailMulCached(cpx* d_D, const cpx* d_U0, const cpx* d_U1, const cpx* d_FY, int K, cudaStream_t st) const {
        int W = sh.W(), H = sh.H;
        if (H == 512)       tailMulCached_512_tp2_kernel<<<dim3(W / 4, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_FY, d_twH, tw2Nc, S);
        else if (H == 256)  tailMulCached_256_tp2_kernel<<<dim3(W / 4, K), 128, 0, st>>>(d_D, d_U0, d_U1, d_FY, d_twH, tw2Nc, S);
        else if (H == 1024) tailMulCached_1024_tp1_kernel<<<dim3(W / 2, K), 256, 0, st>>>(d_D, d_U0, d_U1, d_FY, d_twH, tw2Nc, S);
        else if (H == 64)   tailMulCached_64_kernel<<<dim3(W / 2, K), 64, 0, st>>>(d_D, d_U0, d_U1, d_FY, d_twH, tw2Nc, S);
    }

    template<bool TrackErr, bool Top2>
    void launch_cf_t(cpx* d_D, cpx* d_U0, cpx* d_U1, uint64_t* d_err, const CandMeta* d_meta, int K, cudaStream_t st) const {
        int Rw = sh.Rw, Mw = sh.Mw;
        dim3 g(B, K);
        if (Rw == 1 && Mw == 64)       carryFused_64_kernel<TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 1 && Mw == 256) carryFused_pipe256_kernel<TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 1 && Mw == 512) carryFused_pipe512_kernel<TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 9 && Mw == 16)  carryFused_pipeMixed_kernel<9,  16, 32, 6, TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 5 && Mw == 32)  carryFused_pipeMixed_kernel<5,  32, 32, 6, TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 7 && Mw == 32)  carryFused_pipeMixed_kernel<7,  32, 32, 6, TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 9 && Mw == 32)  carryFused_pipeMixed_kernel<9,  32, 32, 6, TrackErr, Top2><<<g, 64, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 3 && Mw == 64)  carryFused_pipeMixed_kernel<3,  64, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 5 && Mw == 64)  carryFused_pipeMixed_kernel<5,  64, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 7 && Mw == 64)  carryFused_pipeMixed_kernel<7,  64, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 9 && Mw == 64)  carryFused_pipeMixed_kernel<9,  64, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 45 && Mw == 8)  carryFused_pipeMixed_kernel<45,  8, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 15 && Mw == 32) carryFused_pipeMixed_kernel<15, 32, 64, 4, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 3 && Mw == 128) carryFused_pipeMixed_kernel<3, 128, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 5 && Mw == 128) carryFused_pipeMixed_kernel<5, 128, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
        else if (Rw == 3 && Mw == 256) carryFused_pipeMixed_kernel<3, 256, 64, 3, TrackErr, Top2><<<g, 128, 0, st>>>(d_D, d_U0, d_U1, d_err, d_meta, d_twM, S);
    }

    void launch_carryFused(cpx* d_D, cpx* d_U0, cpx* d_U1, uint64_t* d_err, const CandMeta* d_meta, int K, bool trk, bool top2, cudaStream_t st) const {
        if (top2) { if (trk) launch_cf_t<true, true>(d_D, d_U0, d_U1, d_err, d_meta, K, st); else launch_cf_t<false, true>(d_D, d_U0, d_U1, d_err, d_meta, K, st); }
        else      { if (trk) launch_cf_t<true, false>(d_D, d_U0, d_U1, d_err, d_meta, K, st); else launch_cf_t<false, false>(d_D, d_U0, d_U1, d_err, d_meta, K, st); }
    }

    void launch_encode(const double* d_in, cpx* d_D, const CandMeta& M, cudaStream_t st) const {
        int Rw = sh.Rw, Mw = sh.Mw, H = sh.H;
        if (Rw == 1 && Mw == 64)       encode_rows_pfa_kernel<1,  64><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 1 && Mw == 256) encode_rows_pfa_kernel<1, 256><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 1 && Mw == 512) encode_rows_pfa_kernel<1, 512><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 9 && Mw == 16)  encode_rows_pfa_kernel<9,  16><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 5 && Mw == 32)  encode_rows_pfa_kernel<5,  32><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 7 && Mw == 32)  encode_rows_pfa_kernel<7,  32><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 9 && Mw == 32)  encode_rows_pfa_kernel<9,  32><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 3 && Mw == 64)  encode_rows_pfa_kernel<3,  64><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 5 && Mw == 64)  encode_rows_pfa_kernel<5,  64><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 7 && Mw == 64)  encode_rows_pfa_kernel<7,  64><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 9 && Mw == 64)  encode_rows_pfa_kernel<9,  64><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 45 && Mw == 8)  encode_rows_pfa_kernel<45,  8><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 15 && Mw == 32) encode_rows_pfa_kernel<15, 32><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 3 && Mw == 128) encode_rows_pfa_kernel<3, 128><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 5 && Mw == 128) encode_rows_pfa_kernel<5, 128><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
        else if (Rw == 3 && Mw == 256) encode_rows_pfa_kernel<3, 256><<<H, 64, 0, st>>>(d_in, d_p_to_c, d_D, M, d_twM, S);
    }

    void launch_decode(const cpx* d_D, const cpx* d_U0, const cpx* d_U1, const CandMeta& M, double* d_out, cudaStream_t st) const {
        int Rw = sh.Rw, Mw = sh.Mw, H = sh.H;
        if (Rw == 1 && Mw == 64)       decode_rows_pfa_kernel<1,  64><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 1 && Mw == 256) decode_rows_pfa_kernel<1, 256><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 1 && Mw == 512) decode_rows_pfa_kernel<1, 512><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 9 && Mw == 16)  decode_rows_pfa_kernel<9,  16><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 5 && Mw == 32)  decode_rows_pfa_kernel<5,  32><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 7 && Mw == 32)  decode_rows_pfa_kernel<7,  32><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 9 && Mw == 32)  decode_rows_pfa_kernel<9,  32><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 3 && Mw == 64)  decode_rows_pfa_kernel<3,  64><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 5 && Mw == 64)  decode_rows_pfa_kernel<5,  64><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 7 && Mw == 64)  decode_rows_pfa_kernel<7,  64><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 9 && Mw == 64)  decode_rows_pfa_kernel<9,  64><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 45 && Mw == 8)  decode_rows_pfa_kernel<45,  8><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 15 && Mw == 32) decode_rows_pfa_kernel<15, 32><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 3 && Mw == 128) decode_rows_pfa_kernel<3, 128><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 5 && Mw == 128) decode_rows_pfa_kernel<5, 128><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
        else if (Rw == 3 && Mw == 256) decode_rows_pfa_kernel<3, 256><<<H, 64, 0, st>>>(d_D, d_U0, d_U1, M, d_p_to_c, d_out, d_twM, S);
    }
};


// ============================================================================
// PHASE 2 PRODUCTION INFRASTRUCTURE:
//   - PRPS 3.0 CLI Options & Signal Handling
//   - SHA-256 (GprpsCheckpoint v1 + Fp64BatchCheckpoint v1) & Durable Atomic I/O
//   - RFC-1321 MD5, prps_calc_points, prps_make_prime, prps_hash_giants
//   - Zero-GMP Pure-Host BigInt & Small-n Exact Riesel Arithmetic
//   - Candidate & BatchEngine (with GPU tailMulCached & DevState Management)
// ============================================================================

struct RuntimeOptions {
    int duty_percent = 100;
    bool verify_cpu = false;
    std::string ckpt_path;
    uint64_t ckpt_every_bits = 100000;
    bool resume_ckpt = false;
    bool ckpt_configured = false;
    uint32_t force_L = 0;
    int force_H = 0;
    int force_B = 0;
    uint64_t gerbicz_L = 0;   // 0 = auto
    uint64_t gerbicz_M = 0;   // 0 = auto
    bool disable_gerbicz = false;
    double err_threshold = 0.38;
    std::string batch_proof_dir;
    int batch_proof_count = 0; // 0 = default (PRPS_COUNT env or 512)
    bool keep_batch_points = false;
};

static RuntimeOptions& rt_opts() {
    static RuntimeOptions o = []() {
        RuntimeOptions cfg;
        if (const char* e = std::getenv("GPRPS_DUTY_PERCENT"); e && *e) {
            long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 100) cfg.duty_percent = (int)v;
        }
        return cfg;
    }();
    return o;
}

class GprpsInterrupted : public std::runtime_error {
public:
    explicit GprpsInterrupted(const std::string& msg) : std::runtime_error(msg) {}
};

static volatile std::sig_atomic_t g_stop_requested = 0;
static void prps_signal_handler(int) { g_stop_requested = 1; }
static void install_signal_handlers() {
    g_stop_requested = 0;
    std::signal(SIGINT, prps_signal_handler);
#ifdef _WIN32
    std::signal(SIGBREAK, prps_signal_handler);
#else
    std::signal(SIGTERM, prps_signal_handler);
#endif
}

static uint64_t parse_u64_strict(const std::string& s, const char* name) {
    if (s.empty() || s[0] == '-') throw std::runtime_error(std::string(name) + " must be a non-negative integer");
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end == s.c_str() || *end != '\0')
        throw std::runtime_error(std::string(name) + " invalid uint64: " + s);
    return (uint64_t)v;
}

static int parse_int_bounded(const std::string& s, const char* name, int lo, int hi) {
    if (s.empty()) throw std::runtime_error(std::string(name) + " requires a value");
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v < lo || v > hi) {
        std::ostringstream oss;
        oss << name << " must be in [" << lo << ", " << hi << "]";
        throw std::runtime_error(oss.str());
    }
    return (int)v;
}

static int read_env_int_bounded(const char* name, int def, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    return parse_int_bounded(s, name, lo, hi);
}

static void throttle_after_batch(std::chrono::steady_clock::time_point t0) {
    const int duty = rt_opts().duty_percent;
    if (duty >= 100) return;
    auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0);
    if (dt.count() <= 0) return;
    auto sleep_ns = std::chrono::nanoseconds(dt.count() * (int64_t)(100 - duty) / (int64_t)duty);
    if (sleep_ns.count() > 0) std::this_thread::sleep_for(sleep_ns);
}

static std::string render_bar(double pct) {
    constexpr int W = 28;
    int f = (int)(pct / 100.0 * W);
    if (f < 0) f = 0;
    if (f > W) f = W;
    return std::string((size_t)f, '#') + std::string((size_t)(W - f), ' ');
}

struct GprpsExpression { uint64_t k, b, n; int c; };
static GprpsExpression parse_gprps_expression(std::string expr) {
    expr.erase(std::remove_if(expr.begin(), expr.end(),
                              [](unsigned char ch) { return std::isspace(ch) != 0; }), expr.end());
    if (expr.size() < 5) throw std::runtime_error("invalid expression: " + expr);
    int c = 0;
    if (expr.size() >= 2 && expr.compare(expr.size() - 2, 2, "+1") == 0) c = 1;
    if (expr.size() >= 2 && expr.compare(expr.size() - 2, 2, "-1") == 0) c = -1;
    if (c == 0) throw std::runtime_error("expression must end in +1 or -1: " + expr);
    expr.resize(expr.size() - 2);
    size_t caret = expr.find('^');
    if (caret == std::string::npos || expr.find('^', caret + 1) != std::string::npos)
        throw std::runtime_error("expression must have form k*b^n+/-1");
    std::string left = expr.substr(0, caret), exp_s = expr.substr(caret + 1);
    size_t star = left.find('*');
    std::string k_s = (star == std::string::npos) ? "1" : left.substr(0, star);
    std::string b_s = (star == std::string::npos) ? left : left.substr(star + 1);
    if (k_s.empty() || b_s.empty() || exp_s.empty() ||
        (star != std::string::npos && left.find('*', star + 1) != std::string::npos))
        throw std::runtime_error("expression must have form k*b^n+/-1");
    return GprpsExpression{parse_u64_strict(k_s, "k"), parse_u64_strict(b_s, "b"), parse_u64_strict(exp_s, "n"), c};
}

// ---- SHA-256 (Frozen PRPS 3.0 wire-compatible) ----
class CheckpointSha256 {
public:
    CheckpointSha256()
        : _state{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}
    void update(const uint8_t* data, size_t size) {
        if (_finalized) throw std::runtime_error("SHA-256 update after final");
        _total_bytes += (uint64_t)size;
        while (size != 0) {
            size_t take = std::min(size, _buffer.size() - _buffer_size);
            std::memcpy(_buffer.data() + _buffer_size, data, take);
            _buffer_size += take; data += take; size -= take;
            if (_buffer_size == 64) { transform(_buffer.data()); _buffer_size = 0; }
        }
    }
    std::array<uint8_t, 32> final() {
        if (_finalized) throw std::runtime_error("SHA-256 finalized twice");
        uint64_t bit_len = _total_bytes * 8;
        _buffer[_buffer_size++] = 0x80;
        if (_buffer_size > 56) {
            std::fill(_buffer.begin() + (std::ptrdiff_t)_buffer_size, _buffer.end(), 0);
            transform(_buffer.data()); _buffer_size = 0;
        }
        std::fill(_buffer.begin() + (std::ptrdiff_t)_buffer_size, _buffer.begin() + 56, 0);
        for (int i = 0; i < 8; ++i) _buffer[63 - i] = (uint8_t)(bit_len >> (8 * i));
        transform(_buffer.data());
        _finalized = true;
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8; ++i) {
            out[4*i]   = (uint8_t)(_state[i] >> 24);
            out[4*i+1] = (uint8_t)(_state[i] >> 16);
            out[4*i+2] = (uint8_t)(_state[i] >> 8);
            out[4*i+3] = (uint8_t)(_state[i]);
        }
        return out;
    }
private:
    static uint32_t rotr(uint32_t v, unsigned c) { return (v >> c) | (v << (32 - c)); }
    void transform(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)blk[4*i]<<24) | ((uint32_t)blk[4*i+1]<<16) | ((uint32_t)blk[4*i+2]<<8) | blk[4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=_state[0], b=_state[1], c=_state[2], d=_state[3], e=_state[4], f=_state[5], g=_state[6], h=_state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + s1 + ch + K[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + mj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        _state[0]+=a; _state[1]+=b; _state[2]+=c; _state[3]+=d;
        _state[4]+=e; _state[5]+=f; _state[6]+=g; _state[7]+=h;
    }
    std::array<uint32_t, 8> _state;
    std::array<uint8_t, 64> _buffer{};
    size_t _buffer_size = 0;
    uint64_t _total_bytes = 0;
    bool _finalized = false;
};

static inline void sha_u32(CheckpointSha256& sha, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v>>8), (uint8_t)(v>>16), (uint8_t)(v>>24)};
    sha.update(b, 4);
}
static inline void sha_u64(CheckpointSha256& sha, uint64_t v) {
    uint8_t b[8]; for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(v >> (8*i));
    sha.update(b, 8);
}

// ---- RFC-1321 MD5 + PRST Proof Helpers (Exact PRPS 3.0) ----
struct PrpsMd5 {
    uint32_t h[4]; uint64_t len; uint8_t b[64]; size_t n;
    void init() { h[0]=0x67452301u; h[1]=0xefcdab89u; h[2]=0x98badcfeu; h[3]=0x10325476u; len=0; n=0; }
    static inline uint32_t rot(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
    void block(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
            0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
            0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
            0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
            0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
            0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
            0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
            0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u,
        };
        uint32_t m[16]; std::memcpy(m, p, 64);
        uint32_t a=h[0], b0=h[1], c=h[2], d=h[3];
        static constexpr int R1[4]={7,12,17,22}, R2[4]={5,9,14,20}, R3[4]={4,11,16,23}, R4[4]={6,10,15,21};
        for (int i=0;i<16;++i) { uint32_t f=(b0&c)|(~b0&d), t=d; d=c; c=b0; b0+=rot(a+f+K[i]+m[i], R1[i&3]); a=t; }
        for (int i=16;i<32;++i){ uint32_t f=(d&b0)|(~d&c), t=d; d=c; c=b0; b0+=rot(a+f+K[i]+m[(5*i+1)&15], R2[i&3]); a=t; }
        for (int i=32;i<48;++i){ uint32_t f=b0^c^d, t=d; d=c; c=b0; b0+=rot(a+f+K[i]+m[(3*i+5)&15], R3[i&3]); a=t; }
        for (int i=48;i<64;++i){ uint32_t f=c^(b0|~d), t=d; d=c; c=b0; b0+=rot(a+f+K[i]+m[(7*i)&15], R4[i&3]); a=t; }
        h[0]+=a; h[1]+=b0; h[2]+=c; h[3]+=d;
    }
    void update(const uint8_t* p, size_t l) {
        len += l;
        if (n > 0) {
            size_t take = std::min(64 - n, l);
            std::memcpy(b + n, p, take); n += take; p += take; l -= take;
            if (n == 64) { block(b); n = 0; }
        }
        while (l >= 64) { block(p); p += 64; l -= 64; }
        if (l > 0) { std::memcpy(b, p, l); n = l; }
    }
    void final(uint8_t out[16]) {
        uint64_t bits = len * 8;
        uint8_t pad[72]; size_t pl = 0;
        pad[pl++] = 0x80;
        while ((len + pl) % 64 != 56) pad[pl++] = 0;
        for (int i = 0; i < 8; ++i) pad[pl++] = (uint8_t)((bits >> (8*i)) & 0xFFu);
        update(pad, pl);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) out[4*i+j] = (uint8_t)((h[i] >> (8*j)) & 0xFFu);
    }
};

static std::vector<uint64_t> prps_calc_points(uint64_t iterations, int count) {
    std::vector<uint64_t> pos;
    pos.reserve((size_t)count + 1);
    pos.push_back(0);
    for (int i = 1; i < count; ++i) {
        uint64_t m = iterations, p = 0;
        for (int j = count / 2; j > 0 && (i & (j * 2 - 1)) != 0; j >>= 1) {
            m /= 2;
            if ((i & j) != 0) p += m;
            if ((iterations & (uint64_t)(count / j / 2)) != 0) ++p;
        }
        pos.push_back(p);
    }
    pos.push_back(iterations);
    return pos;
}

static uint64_t prps_make_prime(uint64_t g, uint64_t limit = 1000) {
    static std::vector<uint32_t> primes;
    static std::once_flag primes_once;
    std::call_once(primes_once, []() {
        for (uint32_t x = 2; x < 1000; ++x) {
            bool ok = true;
            for (uint32_t d = 2; d * d <= x; ++d) if (x % d == 0) { ok = false; break; }
            if (ok) primes.push_back(x);
        }
    });
    g |= 1ull;
    for (;;) {
        bool comp = false;
        for (uint32_t q : primes) {
            if (q >= limit) break;
            if (g % q == 0) { g += 2; comp = true; break; }
        }
        if (!comp) return g;
    }
}

static uint64_t prps_hash_giants(uint32_t fp, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    PrpsMd5 md5; md5.init();
    uint8_t f[4] = {(uint8_t)fp, (uint8_t)(fp>>8), (uint8_t)(fp>>16), (uint8_t)(fp>>24)};
    md5.update(f, 4);
    if (!a.empty()) md5.update(reinterpret_cast<const uint8_t*>(a.data()), a.size() * 4);
    if (!b.empty()) md5.update(reinterpret_cast<const uint8_t*>(b.data()), b.size() * 4);
    uint8_t dg[16]; md5.final(dg);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)dg[i] << (8 * i);
    return v;
}

// ---- Durable Atomic File Write (tmp + fsync + rename + parent dir fsync) ----
static void atomic_write_file(const std::string& path, const std::function<void(std::ostream&)>& writer) {
    const uint64_t nonce = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                           ((uint64_t)std::random_device{}() << 32) ^ (uint64_t)std::random_device{}();
    std::ostringstream suf; suf << ".tmp." << std::hex << nonce;
    const std::string tmp_path = path + suf.str();
    try {
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("cannot open temp file: " + tmp_path);
            writer(out);
            out.flush();
            if (!out) throw std::runtime_error("write failed: " + tmp_path);
        }
#ifdef _WIN32
        std::wstring tw = std::filesystem::path(tmp_path).wstring();
        std::wstring pw = std::filesystem::path(path).wstring();
        HANDLE h = CreateFileW(tw.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("CreateFileW failed for flush: " + tmp_path);
        bool ok = FlushFileBuffers(h) != 0; CloseHandle(h);
        if (!ok) throw std::runtime_error("FlushFileBuffers failed: " + tmp_path);
        if (!MoveFileExW(tw.c_str(), pw.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("MoveFileExW failed: " + path);
#else
        int fd = ::open(tmp_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open(fsync) failed: " + tmp_path);
        int rc = ::fsync(fd); ::close(fd);
        if (rc != 0) throw std::runtime_error("fsync failed: " + tmp_path);
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0)
            throw std::runtime_error("rename failed: " + path + " (errno " + std::to_string(errno) + ")");
        std::filesystem::path parent = std::filesystem::path(path).parent_path();
        if (parent.empty()) parent = ".";
        int dfd = ::open(parent.string().c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }
#endif
    } catch (...) {
        std::error_code ec; std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

static void ckpt_write_u32(std::ostream& o, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v>>8), (uint8_t)(v>>16), (uint8_t)(v>>24)};
    o.write(reinterpret_cast<const char*>(b), 4);
}
static void ckpt_write_u64(std::ostream& o, uint64_t v) {
    uint8_t b[8]; for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(v >> (8*i));
    o.write(reinterpret_cast<const char*>(b), 8);
}
static uint32_t ckpt_read_u32(std::istream& in, const std::string& p) {
    uint8_t b[4]; in.read(reinterpret_cast<char*>(b), 4);
    if (!in) throw std::runtime_error("checkpoint truncated: " + p);
    return (uint32_t)b[0] | ((uint32_t)b[1]<<8) | ((uint32_t)b[2]<<16) | ((uint32_t)b[3]<<24);
}
static uint64_t ckpt_read_u64(std::istream& in, const std::string& p) {
    uint8_t b[8]; in.read(reinterpret_cast<char*>(b), 8);
    if (!in) throw std::runtime_error("checkpoint truncated: " + p);
    uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)b[i] << (8*i);
    return v;
}

// ---- Single-Candidate Checkpoint: PRPS 3.0 GSRPCK1 Wire Format ----
struct GprpsCheckpoint {
    uint64_t k = 0, b = 0, n = 0, witness = 0;
    int c = 0;
    uint32_t group_size = 0, log_len = 0, window_bits = 0;
    uint64_t radix = 0, divisor = 0, total_bits = 0, processed_bits = 0, multiply_count = 0;
    std::vector<uint32_t> digits;
};
static constexpr uint32_t kGprpsCheckpointVersion = 1;
static constexpr uint8_t  kGprpsCheckpointMagic[8] = {'G','S','R','P','C','K','1',0};

static uint32_t ckpt_c_field(int c) {
    if (c == 1) return 1;
    if (c == -1) return UINT32_MAX;
    throw std::runtime_error("checkpoint c must be -1 or +1");
}
static int ckpt_c_value(uint32_t v) {
    if (v == 1) return 1;
    if (v == UINT32_MAX) return -1;
    throw std::runtime_error("checkpoint invalid c field");
}
static void validate_gprps_ckpt(const GprpsCheckpoint& cp) {
    if (cp.k == 0 || cp.b < 2 || cp.n == 0 || cp.witness < 2)
        throw std::runtime_error("checkpoint invalid expression metadata");
    ckpt_c_field(cp.c);
    if (cp.group_size == 0 || cp.group_size > cp.n || cp.log_len == 0 || cp.log_len > 24 ||
        cp.window_bits == 0 || cp.window_bits > 8)
        throw std::runtime_error("checkpoint invalid representation metadata");
    if (cp.radix < 2 || cp.radix > 998244353ull || cp.divisor == 0 || cp.divisor > UINT32_MAX)
        throw std::runtime_error("checkpoint invalid radix or divisor");
    if (cp.total_bits == 0 || cp.processed_bits > cp.total_bits || cp.multiply_count > cp.processed_bits)
        throw std::runtime_error("checkpoint invalid progress metadata");
    uint64_t active = (uint64_t)cp.digits.size();
    if (active == 0 || active > (1ull << 21) + 32 || (1ull << cp.log_len) < 2 * active)
        throw std::runtime_error("checkpoint invalid digit count");
    for (uint32_t d : cp.digits) if ((uint64_t)d >= cp.radix)
        throw std::runtime_error("checkpoint digit out of radix range");
}
static std::array<uint8_t, 32> gprps_ckpt_digest(const GprpsCheckpoint& cp) {
    static constexpr uint8_t domain[] = {
        0x47,0x53,0x52,0x50,0x53,0x20,0x63,0x68,0x65,0x63,0x6b,0x70,0x6f,0x69,0x6e,0x74,0x20,0x76,0x31
    };
    CheckpointSha256 sha;
    sha.update(domain, sizeof(domain));
    sha.update(kGprpsCheckpointMagic, sizeof(kGprpsCheckpointMagic));
    sha_u32(sha, kGprpsCheckpointVersion);
    sha_u32(sha, ckpt_c_field(cp.c));
    sha_u32(sha, cp.group_size); sha_u32(sha, cp.log_len); sha_u32(sha, cp.window_bits);
    sha_u64(sha, cp.k); sha_u64(sha, cp.b); sha_u64(sha, cp.n); sha_u64(sha, cp.witness);
    sha_u64(sha, cp.radix); sha_u64(sha, cp.divisor);
    sha_u64(sha, cp.total_bits); sha_u64(sha, cp.processed_bits); sha_u64(sha, cp.multiply_count);
    sha_u64(sha, (uint64_t)cp.digits.size());
    for (uint32_t d : cp.digits) sha_u32(sha, d);
    return sha.final();
}
static void write_gprps_checkpoint(const std::string& path, const GprpsCheckpoint& cp) {
    validate_gprps_ckpt(cp);
    auto digest = gprps_ckpt_digest(cp);
    atomic_write_file(path, [&](std::ostream& o) {
        o.write(reinterpret_cast<const char*>(kGprpsCheckpointMagic), 8);
        ckpt_write_u32(o, kGprpsCheckpointVersion);
        ckpt_write_u32(o, ckpt_c_field(cp.c));
        ckpt_write_u32(o, cp.group_size); ckpt_write_u32(o, cp.log_len); ckpt_write_u32(o, cp.window_bits);
        ckpt_write_u64(o, cp.k); ckpt_write_u64(o, cp.b); ckpt_write_u64(o, cp.n); ckpt_write_u64(o, cp.witness);
        ckpt_write_u64(o, cp.radix); ckpt_write_u64(o, cp.divisor);
        ckpt_write_u64(o, cp.total_bits); ckpt_write_u64(o, cp.processed_bits); ckpt_write_u64(o, cp.multiply_count);
        ckpt_write_u64(o, (uint64_t)cp.digits.size());
        o.write(reinterpret_cast<const char*>(digest.data()), 32);
        for (uint32_t d : cp.digits) ckpt_write_u32(o, d);
    });
}
static GprpsCheckpoint read_gprps_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open checkpoint file: " + path);
    uint8_t magic[8]; in.read(reinterpret_cast<char*>(magic), 8);
    if (!in || std::memcmp(magic, kGprpsCheckpointMagic, 8) != 0)
        throw std::runtime_error("unsupported GPRPS checkpoint format: " + path);
    if (ckpt_read_u32(in, path) != kGprpsCheckpointVersion)
        throw std::runtime_error("unsupported GPRPS checkpoint version: " + path);
    GprpsCheckpoint cp;
    cp.c = ckpt_c_value(ckpt_read_u32(in, path));
    cp.group_size = ckpt_read_u32(in, path); cp.log_len = ckpt_read_u32(in, path); cp.window_bits = ckpt_read_u32(in, path);
    cp.k = ckpt_read_u64(in, path); cp.b = ckpt_read_u64(in, path); cp.n = ckpt_read_u64(in, path); cp.witness = ckpt_read_u64(in, path);
    cp.radix = ckpt_read_u64(in, path); cp.divisor = ckpt_read_u64(in, path);
    cp.total_bits = ckpt_read_u64(in, path); cp.processed_bits = ckpt_read_u64(in, path); cp.multiply_count = ckpt_read_u64(in, path);
    uint64_t dcnt = ckpt_read_u64(in, path);
    if (dcnt == 0 || dcnt > (1ull << 21) + 32) throw std::runtime_error("checkpoint digit count out of range: " + path);
    std::array<uint8_t, 32> expected{};
    in.read(reinterpret_cast<char*>(expected.data()), 32);
    if (!in) throw std::runtime_error("checkpoint digest truncated: " + path);
    cp.digits.resize((size_t)dcnt);
    for (uint32_t& d : cp.digits) d = ckpt_read_u32(in, path);
    char extra = 0;
    if (in.read(&extra, 1)) throw std::runtime_error("checkpoint has trailing data: " + path);
    validate_gprps_ckpt(cp);
    if (gprps_ckpt_digest(cp) != expected) throw std::runtime_error("checkpoint SHA-256 mismatch: " + path);
    return cp;
}
static std::pair<uint64_t, uint64_t> gprps_ckpt_checksum(const GprpsCheckpoint& cp) {
    auto red = [&](uint64_t mod) {
        uint64_t v = 0;
        for (auto it = cp.digits.rbegin(); it != cp.digits.rend(); ++it)
            v = (uint64_t)(((unsigned __int128)v * (cp.radix % mod) + *it) % mod);
        return v;
    };
    return {red(1000000007ull), red(1000000009ull)};
}

// ---- Heterogeneous Batch Checkpoint: FP64BCK1 SHA-256 Atomic Format ----
struct Fp64BatchSlotCkpt {
    uint64_t k = 0, b = 2, n = 0, witness = 3, done_sq = 0, total_bits = 0;
    int32_t c = -1;
    uint32_t status = 0; // 0=running, 1=composite, 2=prp
    uint64_t res64 = 0, checksum0 = 0, checksum1 = 0;
    std::vector<uint32_t> limbs;
};
struct Fp64BatchCheckpoint {
    uint32_t fft_L = 0, flags = 0;
    std::vector<Fp64BatchSlotCkpt> slots;
};
static constexpr uint32_t kBatchCkptVersion = 1;
static constexpr uint8_t  kBatchCkptMagic[8] = {'F','P','6','4','B','C','K','1'};

static std::array<uint8_t, 32> batch_ckpt_digest(const Fp64BatchCheckpoint& bc) {
    static const char domain[] = "PRPS FP64 batch checkpoint v1";
    CheckpointSha256 sha;
    sha.update(reinterpret_cast<const uint8_t*>(domain), sizeof(domain) - 1);
    sha.update(kBatchCkptMagic, 8);
    sha_u32(sha, kBatchCkptVersion);
    sha_u32(sha, (uint32_t)bc.slots.size());
    sha_u32(sha, bc.fft_L);
    sha_u32(sha, bc.flags);
    for (const auto& s : bc.slots) {
        sha_u64(sha, s.k); sha_u64(sha, s.b); sha_u64(sha, s.n); sha_u64(sha, s.witness);
        sha_u64(sha, s.done_sq); sha_u64(sha, s.total_bits);
        sha_u32(sha, (uint32_t)s.c); sha_u32(sha, s.status);
        sha_u64(sha, s.res64); sha_u64(sha, s.checksum0); sha_u64(sha, s.checksum1);
        sha_u32(sha, (uint32_t)s.limbs.size());
        for (uint32_t w : s.limbs) sha_u32(sha, w);
    }
    return sha.final();
}
static void write_batch_checkpoint(const std::string& path, const Fp64BatchCheckpoint& bc) {
    if (bc.slots.empty()) throw std::runtime_error("cannot write empty batch checkpoint");
    auto digest = batch_ckpt_digest(bc);
    atomic_write_file(path, [&](std::ostream& o) {
        o.write(reinterpret_cast<const char*>(kBatchCkptMagic), 8);
        ckpt_write_u32(o, kBatchCkptVersion);
        ckpt_write_u32(o, (uint32_t)bc.slots.size());
        ckpt_write_u32(o, bc.fft_L);
        ckpt_write_u32(o, bc.flags);
        o.write(reinterpret_cast<const char*>(digest.data()), 32);
        for (const auto& s : bc.slots) {
            ckpt_write_u64(o, s.k); ckpt_write_u64(o, s.b); ckpt_write_u64(o, s.n); ckpt_write_u64(o, s.witness);
            ckpt_write_u64(o, s.done_sq); ckpt_write_u64(o, s.total_bits);
            ckpt_write_u32(o, (uint32_t)s.c); ckpt_write_u32(o, s.status);
            ckpt_write_u64(o, s.res64); ckpt_write_u64(o, s.checksum0); ckpt_write_u64(o, s.checksum1);
            ckpt_write_u32(o, (uint32_t)s.limbs.size());
            for (uint32_t w : s.limbs) ckpt_write_u32(o, w);
        }
    });
}
static Fp64BatchCheckpoint read_batch_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open batch checkpoint: " + path);
    uint8_t magic[8]; in.read(reinterpret_cast<char*>(magic), 8);
    if (!in || std::memcmp(magic, kBatchCkptMagic, 8) != 0)
        throw std::runtime_error("unsupported batch checkpoint format: " + path);
    if (ckpt_read_u32(in, path) != kBatchCkptVersion)
        throw std::runtime_error("unsupported batch checkpoint version: " + path);
    Fp64BatchCheckpoint bc;
    uint32_t nslots = ckpt_read_u32(in, path);
    if (nslots == 0 || nslots > 4096) throw std::runtime_error("batch checkpoint invalid slot count");
    bc.fft_L = ckpt_read_u32(in, path);
    bc.flags = ckpt_read_u32(in, path);
    std::array<uint8_t, 32> expected{};
    in.read(reinterpret_cast<char*>(expected.data()), 32);
    if (!in) throw std::runtime_error("batch checkpoint digest truncated: " + path);
    bc.slots.resize(nslots);
    for (auto& s : bc.slots) {
        s.k = ckpt_read_u64(in, path); s.b = ckpt_read_u64(in, path);
        s.n = ckpt_read_u64(in, path); s.witness = ckpt_read_u64(in, path);
        s.done_sq = ckpt_read_u64(in, path); s.total_bits = ckpt_read_u64(in, path);
        s.c = (int32_t)ckpt_read_u32(in, path); s.status = ckpt_read_u32(in, path);
        s.res64 = ckpt_read_u64(in, path); s.checksum0 = ckpt_read_u64(in, path); s.checksum1 = ckpt_read_u64(in, path);
        uint32_t nl = ckpt_read_u32(in, path);
        if (nl > (1u << 21)) throw std::runtime_error("batch checkpoint limb count out of range");
        s.limbs.resize(nl);
        for (uint32_t& w : s.limbs) w = ckpt_read_u32(in, path);
        if (s.k == 0 || s.b != 2 || s.n == 0 || s.c != -1 || s.witness < 2 || s.done_sq > s.n)
            throw std::runtime_error("batch checkpoint invalid slot metadata");
    }
    char extra = 0;
    if (in.read(&extra, 1)) throw std::runtime_error("batch checkpoint trailing data: " + path);
    if (batch_ckpt_digest(bc) != expected) throw std::runtime_error("batch checkpoint SHA-256 mismatch: " + path);
    return bc;
}

static void run_checkpoint_info(const std::string& path) {
    uint8_t magic[8] = {};
    {
        std::ifstream in(path, std::ios::binary);
        if (!in || !in.read(reinterpret_cast<char*>(magic), 8))
            throw std::runtime_error("cannot read checkpoint header: " + path);
    }
    if (std::memcmp(magic, kGprpsCheckpointMagic, 8) == 0) {
        GprpsCheckpoint cp = read_gprps_checkpoint(path);
        auto cs = gprps_ckpt_checksum(cp);
        std::cout << "checkpoint-info: path=" << path
                  << ", N=" << cp.k << "*" << cp.b << "^" << cp.n << (cp.c == 1 ? "+1" : "-1")
                  << ", witness=" << cp.witness
                  << ", processed_bits=" << cp.processed_bits << "/" << cp.total_bits
                  << ", multiplies=" << cp.multiply_count
                  << ", g=" << cp.group_size << ", radix=" << cp.radix
                  << ", fold_divisor=" << cp.divisor
                  << ", active_limbs=" << cp.digits.size()
                  << ", ntt_length=" << (1ull << cp.log_len)
                  << ", window_bits=" << cp.window_bits
                  << ", checksum=" << cs.first << ":" << cs.second << "\n";
    } else if (std::memcmp(magic, kBatchCkptMagic, 8) == 0) {
        Fp64BatchCheckpoint bc = read_batch_checkpoint(path);
        std::cout << "batch-checkpoint-info: path=" << path
                  << ", slots=" << bc.slots.size() << ", fft_L=" << bc.fft_L << "\n";
        for (size_t i = 0; i < bc.slots.size(); ++i) {
            const auto& s = bc.slots[i];
            std::cout << "  slot[" << i << "]: N=" << s.k << "*2^" << s.n << "-1"
                      << ", witness=" << s.witness
                      << ", done_sq=" << s.done_sq << "/" << s.n
                      << ", status=" << (s.status == 0 ? "running" : (s.status == 2 ? "PRP" : "COMPOSITE"));
            if (s.status != 0) {
                std::cout << ", res64=" << std::uppercase << std::hex << std::setw(16)
                          << std::setfill('0') << s.res64 << std::dec << std::setfill(' ');
            }
            std::cout << "\n";
        }
    } else {
        throw std::runtime_error("unrecognized checkpoint magic: " + path);
    }
}

// ---- Pure-Host BigInt & Riesel Helpers (ZERO GMP / Boost Dependencies) ----
static uint64_t powmod_u64(uint64_t a, uint64_t e, uint64_t m) {
    unsigned __int128 r = 1, x = a % m;
    while (e) {
        if (e & 1ull) r = (r * x) % m;
        x = (x * x) % m;
        e >>= 1;
    }
    return (uint64_t)r;
}
static uint32_t riesel_cert_fp(uint64_t k, uint64_t n) {
    constexpr uint64_t M = 3417905339ull;
    uint64_t p2 = powmod_u64(2ull, n, M);
    uint64_t v = (uint64_t)(((unsigned __int128)(k % M) * p2) % M);
    return (uint32_t)((v + M - 1ull) % M);
}
static uint64_t riesel_bitlen_Nm1(uint64_t k, uint64_t n) {
    if (k == 1 && n <= 2) return (n == 2) ? 2ull : 1ull;
    bool k_pow2 = (k & (k - 1ull)) == 0ull;
    return n + (uint64_t)(64 - __builtin_clzll(k)) - (k_pow2 ? 1ull : 0ull);
}
static uint64_t limbs_mod_u64(const std::vector<uint64_t>& a, uint64_t m) {
    unsigned __int128 r = 0;
    for (size_t i = a.size(); i-- > 0;) r = ((r << 64) | a[i]) % m;
    return (uint64_t)r;
}
static std::vector<uint32_t> u64_to_u32_limbs(const std::vector<uint64_t>& a) {
    std::vector<uint32_t> out;
    out.reserve(a.size() * 2);
    for (uint64_t w : a) {
        out.push_back((uint32_t)(w & 0xFFFFFFFFull));
        out.push_back((uint32_t)(w >> 32));
    }
    while (out.size() > 1 && out.back() == 0u) out.pop_back();
    if (out.empty()) out.push_back(0u);
    return out;
}
static std::vector<uint64_t> u32_to_u64_limbs(const std::vector<uint32_t>& a, size_t nlimbs) {
    std::vector<uint64_t> out(nlimbs, 0ull);
    for (size_t i = 0; i < a.size(); ++i) {
        size_t w = i >> 1;
        if (w < nlimbs) out[w] |= (uint64_t)a[i] << ((i & 1) ? 32 : 0);
    }
    return out;
}
static void u64_to_base2g(const std::vector<uint64_t>& limbs, int g, int count, uint32_t* out) {
    const uint64_t mask = (1ull << g) - 1ull;
    for (int i = 0; i < count; ++i) {
        uint64_t pos = (uint64_t)i * (uint64_t)g;
        size_t w = (size_t)(pos >> 6);
        unsigned sh = (unsigned)(pos & 63u);
        uint64_t v = (w < limbs.size()) ? (limbs[w] >> sh) : 0ull;
        if (sh && w + 1 < limbs.size()) v |= limbs[w + 1] << (64u - sh);
        out[i] = (uint32_t)(v & mask);
    }
}
static std::vector<uint64_t> base2g_to_u64(const uint32_t* digits, size_t count, int g, size_t nlimbs) {
    std::vector<uint64_t> out(nlimbs, 0ull);
    for (size_t i = 0; i < count; ++i) {
        if (!digits[i]) continue;
        uint64_t pos = (uint64_t)i * (uint64_t)g;
        size_t w = (size_t)(pos >> 6);
        unsigned sh = (unsigned)(pos & 63u);
        unsigned __int128 t = (unsigned __int128)digits[i] << sh;
        if (w < nlimbs) out[w] |= (uint64_t)t;
        if (w + 1 < nlimbs) out[w + 1] |= (uint64_t)(t >> 64);
    }
    return out;
}
static std::vector<uint64_t> radix_digits_to_u64(const std::vector<uint32_t>& digits, uint64_t radix, size_t nlimbs) {
    if (radix >= 2 && (radix & (radix - 1ull)) == 0ull) {
        int g = __builtin_ctzll(radix);
        return base2g_to_u64(digits.data(), digits.size(), g, nlimbs);
    }
    std::vector<uint64_t> out(nlimbs, 0ull);
    for (size_t i = digits.size(); i-- > 0;) {
        unsigned __int128 c = digits[i];
        for (size_t w = 0; w < nlimbs; ++w) {
            c += (unsigned __int128)out[w] * radix;
            out[w] = (uint64_t)c; c >>= 64;
        }
    }
    return out;
}
static void host_limbs_add_bits(std::vector<uint64_t>& a, uint64_t pos, uint64_t v) {
    size_t w = (size_t)(pos >> 6); unsigned sh = (unsigned)(pos & 63u);
    if (w >= a.size()) return;
    unsigned __int128 t = (unsigned __int128)v << sh;
    uint64_t lo = (uint64_t)t, hi = (uint64_t)(t >> 64);
    unsigned __int128 s = (unsigned __int128)a[w] + lo;
    a[w] = (uint64_t)s; uint64_t c = (uint64_t)(s >> 64) + hi;
    for (size_t i = w + 1; c && i < a.size(); ++i) {
        s = (unsigned __int128)a[i] + c; a[i] = (uint64_t)s; c = (uint64_t)(s >> 64);
    }
}
static int host_limbs_cmp(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b, size_t n) {
    for (size_t i = n; i-- > 0;) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
static void host_limbs_sub(std::vector<uint64_t>& a, const std::vector<uint64_t>& b, size_t n) {
    uint64_t borrow = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned __int128 d = (unsigned __int128)a[i] - b[i] - borrow;
        a[i] = (uint64_t)d; borrow = (uint64_t)(d >> 64) & 1ull;
    }
}
static std::vector<uint64_t> make_riesel_Nlimbs(uint64_t k, uint64_t n) {
    size_t nl = (size_t)((n + 64 + 63) / 64);
    std::vector<uint64_t> N(nl, 0ull);
    unsigned sh = (unsigned)(n % 64); size_t lw = (size_t)(n / 64);
    N[lw] = k << sh;
    if (sh && lw + 1 < nl) N[lw + 1] = k >> (64 - sh);
    for (size_t i = 0; i < nl; ++i) if (N[i]--) break;
    return N;
}
static void host_reduce_mod_riesel(std::vector<uint64_t>& a, uint64_t k, uint64_t n, const std::vector<uint64_t>& N) {
    size_t na = a.size(), nl = N.size();
    for (size_t pass = 0; pass < na + 4; ++pass) {
        size_t w = (size_t)(n / 64); unsigned sh = (unsigned)(n % 64);
        bool nz = false;
        for (size_t i = w; i < na; ++i) if (i > w ? a[i] != 0 : (a[i] >> sh) != 0) { nz = true; break; }
        if (!nz) break;
        std::vector<uint64_t> hv(na - w, 0), qv(na - w, 0);
        for (size_t i = w; i < na; ++i)
            hv[i - w] = (a[i] >> sh) | ((sh && i + 1 < na) ? (a[i + 1] << (64 - sh)) : 0);
        if (sh) a[w] &= (1ull << sh) - 1ull; else a[w] = 0;
        for (size_t i = w + 1; i < na; ++i) a[i] = 0;
        unsigned __int128 r = 0;
        for (size_t i = hv.size(); i-- > 0;) { r = (r << 64) | hv[i]; qv[i] = (uint64_t)(r / k); r %= k; }
        host_limbs_add_bits(a, n, (uint64_t)r);
        for (size_t i = 0; i < qv.size(); ++i) if (qv[i]) host_limbs_add_bits(a, i * 64, qv[i]);
    }
    while (host_limbs_cmp(a, N, nl) >= 0) host_limbs_sub(a, N, nl);
}
static std::vector<uint64_t> host_riesel_pow_base_k(uint64_t base, uint64_t k, uint64_t n, const std::vector<uint64_t>& N) {
    size_t nl = N.size();
    std::vector<uint64_t> val(nl, 0ull); val[0] = 1ull;
    size_t act = 1; uint64_t rem_k = k;
    while (rem_k > 0) {
        uint64_t mul = 1;
        while (rem_k > 0 && mul <= UINT64_MAX / base) { mul *= base; --rem_k; }
        unsigned __int128 c = 0;
        for (size_t w = 0; w < act; ++w) { c += (unsigned __int128)val[w] * mul; val[w] = (uint64_t)c; c >>= 64; }
        if (c) {
            if (act < nl) val[act++] = (uint64_t)c;
            else {
                std::vector<uint64_t> tmp(nl + 2, 0ull);
                std::copy_n(val.data(), nl, tmp.data()); tmp[nl] = (uint64_t)c;
                host_reduce_mod_riesel(tmp, k, n, N); std::copy_n(tmp.data(), nl, val.data());
            }
        }
    }
    std::vector<uint64_t> a(nl + 2, 0ull);
    std::copy_n(val.data(), nl, a.data());
    host_reduce_mod_riesel(a, k, n, N);
    a.resize(nl);
    return a;
}
static std::vector<uint64_t> host_riesel_mul_mod(
    const std::vector<uint64_t>& a, const std::vector<uint64_t>& b,
    uint64_t k, uint64_t n, const std::vector<uint64_t>& N)
{
    size_t nl = N.size();
    size_t la = nl; while (la > 0 && a[la - 1] == 0) --la;
    size_t lb = nl; while (lb > 0 && b[lb - 1] == 0) --lb;
    std::vector<uint64_t> prod(std::max(nl + 2, la + lb + 2), 0ull);
    for (size_t i = 0; i < la; ++i) {
        if (!a[i]) continue;
        unsigned __int128 c = 0;
        for (size_t j = 0; j < lb; ++j) {
            c += (unsigned __int128)a[i] * b[j] + prod[i + j];
            prod[i + j] = (uint64_t)c; c >>= 64;
        }
        size_t pos = i + lb;
        while (c) { c += prod[pos]; prod[pos++] = (uint64_t)c; c >>= 64; }
    }
    host_reduce_mod_riesel(prod, k, n, N);
    prod.resize(nl);
    return prod;
}
static std::vector<uint64_t> host_riesel_powmod_u64(
    const std::vector<uint64_t>& base_v, uint64_t e, int extra_sq,
    uint64_t k, uint64_t n, const std::vector<uint64_t>& N)
{
    size_t nl = N.size();
    std::vector<uint64_t> acc(nl, 0ull); acc[0] = 1ull;
    if (e > 0) {
        int bit = 63; while (bit > 0 && ((e >> bit) & 1ull) == 0) --bit;
        acc = base_v;
        for (--bit; bit >= 0; --bit) {
            acc = host_riesel_mul_mod(acc, acc, k, n, N);
            if ((e >> bit) & 1ull) acc = host_riesel_mul_mod(acc, base_v, k, n, N);
        }
    }
    for (int s = 0; s < extra_sq; ++s) acc = host_riesel_mul_mod(acc, acc, k, n, N);
    return acc;
}
static std::vector<uint64_t> host_riesel_fermat_reduce(
    std::vector<uint64_t> y, uint64_t base, uint64_t k, uint64_t n,
    const std::vector<uint64_t>& N, bool& is_prp)
{
    size_t nl = N.size();
    auto lmod = [](const std::vector<uint64_t>& a, size_t cnt, uint64_t m) -> uint64_t {
        unsigned __int128 r = 0; for (size_t i = cnt; i-- > 0;) r = ((r << 64) | a[i]) % m; return (uint64_t)r;
    };
    auto div_small = [&](std::vector<uint64_t>& a, const std::vector<uint64_t>& M, size_t cnt, uint64_t d) {
        uint64_t am = lmod(a, cnt, d), nm = lmod(M, cnt, d);
        uint64_t t = (uint64_t)(((unsigned __int128)((d - am) % d) * modinv_u64(nm, d)) % d);
        unsigned __int128 c = 0;
        for (size_t i = 0; i < cnt; ++i) { c += (unsigned __int128)a[i] + (unsigned __int128)M[i] * t; a[i] = (uint64_t)c; c >>= 64; }
        unsigned __int128 r = c;
        for (size_t i = cnt; i-- > 0;) { r = (r << 64) | a[i]; a[i] = (uint64_t)(r / d); r %= d; }
    };
    uint64_t Q = 1, b = base;
    std::vector<uint64_t> M(nl + 1, 0), t(nl + 2, 0);
    std::copy_n(N.data(), nl, M.data());
    for (uint64_t p = 2; p * p <= b || b > 1; ++p) {
        if (p * p > b) p = b;
        if (b % p) continue;
        while (b % p == 0) b /= p;
        while (lmod(M, nl, p) == 0) {
            if (Q > UINT64_MAX / p) throw std::runtime_error("Q overflow in fermat reduce");
            Q *= p; unsigned __int128 r = 0;
            for (size_t i = nl; i-- > 0;) { r = (r << 64) | M[i]; M[i] = (uint64_t)(r / p); r %= p; }
        }
    }
    if (Q == 1) { div_small(y, N, nl, base); div_small(y, N, nl, base); }
    else {
        unsigned __int128 c = 0;
        for (size_t i = 0; i < nl; ++i) { c += (unsigned __int128)y[i] * Q; t[i] = (uint64_t)c; c >>= 64; }
        t[nl] = (uint64_t)c;
        host_reduce_mod_riesel(t, k, n, N);
        unsigned __int128 r = 0;
        for (size_t i = nl + 1; i-- > 0;) { r = (r << 64) | t[i]; t[i] = (uint64_t)(r / Q); r %= Q; }
        div_small(t, M, nl, base); div_small(t, M, nl, base);
        uint64_t rm = lmod(t, nl, Q), mm = lmod(M, nl, Q);
        uint64_t u = (uint64_t)(((unsigned __int128)((Q - rm) % Q) * modinv_u64(mm, Q)) % Q);
        c = 0;
        for (size_t i = 0; i < nl; ++i) { c += (unsigned __int128)t[i] + (unsigned __int128)M[i] * u; y[i] = (uint64_t)c; c >>= 64; }
    }
    is_prp = (y[0] == 1ull);
    for (size_t i = 1; i < nl; ++i) if (y[i] != 0ull) is_prp = false;
    return y;
}

static bool can_use_gpu_for(uint64_t k, uint64_t n) {
    double bits_tot = (double)n + std::log2((double)k);
    for (const auto& s : kShapes) {
        if (is_pareto_dominated_shape(s.L)) continue;
        if (gpu_shape_valid_for(k, n, s) && bits_tot / (double)s.L <= safe_bpw(s.L, k)) return true;
    }
    return false;
}

static bool next_larger_shape(Shape cur, uint64_t k, uint64_t n, Shape& out) {
    for (const auto& s : kShapes) {
        if (is_pareto_dominated_shape(s.L)) continue;
        if (s.L > cur.L && gpu_shape_valid_for(k, n, s)) { out = s; return true; }
    }
    return false;
}

static bool next_larger_shape_batch(Shape cur, const std::vector<std::pair<uint64_t, uint64_t>>& kn_list, Shape& out) {
    for (const auto& s : kShapes) {
        if (is_pareto_dominated_shape(s.L)) continue;
        if (s.L <= cur.L) continue;
        bool ok = true;
        for (const auto& kn : kn_list) if (!gpu_shape_valid_for(kn.first, kn.second, s)) { ok = false; break; }
        if (ok) { out = s; return true; }
    }
    return false;
}

static Shape select_shape_for_batch(const std::vector<std::pair<uint64_t, uint64_t>>& kn_list,
                                    uint32_t force_L = 0, int force_H = 0) {
    if (force_L != 0) {
        for (const auto& s : kShapes)
            if (s.L == force_L && (force_H == 0 || s.H == force_H)) return s;
        throw std::runtime_error("forced shape L=" + std::to_string(force_L) + " not found in kShapes");
    }
    for (const auto& s : kShapes) {
        if (is_pareto_dominated_shape(s.L)) continue;
        bool all_ok = true;
        for (const auto& kn : kn_list) {
            double bits_tot = (double)kn.second + std::log2((double)kn.first);
            if (!gpu_shape_valid_for(kn.first, kn.second, s) || bits_tot / (double)s.L > safe_bpw(s.L, kn.first)) {
                all_ok = false; break;
            }
        }
        if (all_ok) return s;
    }
    throw std::runtime_error("no suitable GPU FFT shape for batch candidates");
}

// ---- Candidate & BatchEngine (Phase 2 Production Grade) ----
struct Candidate {
    uint64_t k_, n_;
    const ShapeTables* shp_;
    uint64_t lam_, sL_, top_st_;
    uint32_t top_t_, top_m_, b_lo_;
    bool top2_;
    std::vector<uint8_t> bits_;
    size_t nlimbs_;
    std::vector<uint64_t> Nlimbs_;

    cpx *d_D_, *d_U0_, *d_U1_;
    uint64_t* d_err_;
    CandMeta meta_{};
    double2 *d_Wc_iwc_ = nullptr, *d_Wr_iwr_ = nullptr;
    uint32_t *d_rc_flags_ = nullptr;

    Candidate(uint64_t k, uint64_t n, const ShapeTables* shp,
              cpx* d_D, cpx* d_U0, cpx* d_U1, uint64_t* d_err)
        : k_(k), n_(n), shp_(shp), d_D_(d_D), d_U0_(d_U0), d_U1_(d_U1), d_err_(d_err)
    {
        uint32_t L = shp_->sh.L;
        int W = shp_->sh.W(), H = shp_->sh.H;
        lam_ = log2_frac64(k_);
        uint64_t ik = (uint64_t)(63 - __builtin_clzll(k_));

        bits_.resize(L);
        std::vector<uint64_t> s_arr(L + 1);
        s_arr[0] = 0; top_t_ = L;
        uint32_t b_lo = 1000, b_hi = 0;
        uint64_t step_whole = n_ + ik;
        uint64_t q_step = step_whole / L, r_step = step_whole % L;
        unsigned __int128 acc_rem = 0, L_sh64 = (unsigned __int128)L << 64;
        unsigned __int128 step_rem = ((unsigned __int128)r_step << 64) + lam_;
        uint64_t acc_q = 0;
        for (uint32_t j = 0; j < L; ++j) {
            acc_q += q_step; acc_rem += step_rem;
            if (acc_rem >= L_sh64) { acc_rem -= L_sh64; acc_q += 1; }
            uint64_t sj1 = acc_q + (acc_rem != 0 ? 1ULL : 0ULL);
            s_arr[j + 1] = sj1;
            uint64_t diff = sj1 - s_arr[j];
            if (diff < 1 || diff > 26)
                throw std::runtime_error("IBDWT bit width out of [1,26]: " + std::to_string(diff));
            bits_[j] = (uint8_t)diff;
            if (diff < b_lo) b_lo = (uint32_t)diff;
            if (diff > b_hi) b_hi = (uint32_t)diff;
            if (sj1 > n_ && top_t_ == L) { top_t_ = j; top_st_ = s_arr[j]; }
        }
        sL_ = s_arr[L];
        if (top_t_ == L) top_st_ = sL_;
        top_m_ = (uint32_t)(n_ - top_st_);
        if (L - top_t_ > 2)
            throw std::runtime_error("top_t=" + std::to_string(top_t_) + " too far from L=" + std::to_string(L));
        top2_ = (top_t_ == L - 2);
        b_lo_ = b_lo;

        Nlimbs_ = make_riesel_Nlimbs(k_, n_);
        nlimbs_ = Nlimbs_.size();

#if REAL_SPLIT_V3
        double inv_scale = 2.0 * (double)k_ / (double)L;
#else
        double inv_scale = (double)k_ / (2.0 * (double)L);
#endif
        std::vector<double2> h_Wc_iwc(W), h_Wr_iwr(2 * H);
        std::vector<uint64_t> s_col(W);
        for (int p = 0; p < W; ++p) {
            int c = (shp_->sh.Rw == 1) ? p : (int)shp_->h_p_to_c[p];
            uint32_t jc = (uint32_t)(2 * c * H);
            s_col[p] = s_arr[jc];
            double wc = exact_weight(k_, n_, L, lam_, jc, s_arr[jc]);
            h_Wc_iwc[p] = make_double2(wc, inv_scale / wc);
        }
        for (int rp = 0; rp < 2 * H; ++rp) {
            double wr = exact_weight(k_, n_, L, lam_, (uint64_t)rp, s_arr[rp]);
            h_Wr_iwr[rp] = make_double2(wr, 1.0 / wr);
        }
        std::vector<uint32_t> h_rc_flags(((size_t)H * W + 7) / 8, 0);
        for (int r = 0; r < H; ++r) {
            uint64_t sr0 = s_arr[2 * r], sr1 = s_arr[2 * r + 1];
            for (int p = 0; p < W; ++p) {
                int c = (shp_->sh.Rw == 1) ? p : (int)shp_->h_p_to_c[p];
                uint32_t j0 = (uint32_t)(2 * c * H + 2 * r), j1 = j0 + 1u;
                uint32_t nib = 0;
                if (bits_[j0] == b_lo + 1) nib |= 1u;
                if (bits_[j1] == b_lo + 1) nib |= 2u;
                if (s_col[p] + sr0 > s_arr[j0]) nib |= 4u;
                if (s_col[p] + sr1 > s_arr[j1]) nib |= 8u;
                size_t fpos = (size_t)r * W + p;
                h_rc_flags[fpos >> 3] |= (nib << ((fpos & 7) << 2));
            }
        }
        auto up = [](auto** dst, const auto& vec) {
            CK(cudaMalloc(dst, vec.size() * sizeof(vec[0])));
            CK(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        up(&d_Wc_iwc_, h_Wc_iwc); up(&d_Wr_iwr_, h_Wr_iwr); up(&d_rc_flags_, h_rc_flags);

        meta_.Wc_iwc = d_Wc_iwc_; meta_.Wr_iwr = d_Wr_iwr_; meta_.rc_flags = d_rc_flags_;
        meta_.k = k_; meta_.inv_k = 1.0 / (double)k_;
        meta_.b_lo = b_lo; meta_.top_t = top_t_; meta_.top_m = top_m_;
        meta_.base_lo = ldexp(1.0, (int)b_lo); meta_.base_hi = 2.0 * meta_.base_lo;
        meta_.inv_base_lo = ldexp(1.0, -(int)b_lo); meta_.inv_base_hi = 0.5 * meta_.inv_base_lo;
    }
    ~Candidate() { cudaFree(d_Wc_iwc_); cudaFree(d_Wr_iwr_); cudaFree(d_rc_flags_); }

    uint64_t limbs_get_bits(const std::vector<uint64_t>& a, uint64_t pos, unsigned cnt) const {
        size_t w = (size_t)(pos >> 6); unsigned sh = (unsigned)(pos & 63u);
        if (w >= a.size()) return 0;
        uint64_t v = a[w] >> sh;
        if (sh && w + 1 < a.size()) v |= a[w + 1] << (64u - sh);
        return cnt >= 64 ? v : (v & ((1ull << cnt) - 1ull));
    }
    void host_carry_digits(std::vector<int64_t>& dig) const {
        uint32_t L = shp_->sh.L; int64_t carry = 0;
        for (uint32_t j = 0; j < L; ++j) {
            unsigned b = bits_[j]; int64_t v = dig[j] + carry, q = (v + (1LL << (b - 1))) >> b;
            dig[j] = v - (int64_t)((uint64_t)q << b); carry = q;
        }
        for (int pass = 0; pass < 64; ++pass) {
            __int128 H = (__int128)((unsigned __int128)(__int128)carry << (sL_ - top_st_));
            uint64_t pos = 0;
            for (uint32_t j = top_t_; j < L; ++j) { H += (__int128)((unsigned __int128)(__int128)dig[j] << pos); pos += bits_[j]; }
            unsigned m = top_m_;
            __int128 lo = H & (((__int128)1 << m) - 1), hi = H >> m, kk = (__int128)k_;
            __int128 q = (hi >= 0) ? (hi / kk) : -((-hi + kk - 1) / kk);
            __int128 top = lo + (__int128)((unsigned __int128)(hi - q * kk) << m);
            __int128 span = (__int128)((unsigned __int128)k_ << m);
            if (top >= span - top) { top -= span; q += 1; }
            for (uint32_t j = top_t_; j < L - 1; ++j) {
                unsigned b = bits_[j]; __int128 qq = (top + ((__int128)1 << (b - 1))) >> b;
                dig[j] = (int64_t)(top - (__int128)((unsigned __int128)qq << b)); top = qq;
            }
            if (top_t_ < L) dig[L - 1] = (int64_t)top;
            carry = (int64_t)q;
            for (uint32_t j = 0; j < top_t_ && carry; ++j) {
                unsigned b = bits_[j]; int64_t v = dig[j] + carry, qq = (v + (1LL << (b - 1))) >> b;
                dig[j] = v - (int64_t)((uint64_t)qq << b); carry = qq;
            }
            if (!carry) return;
            if (top_t_ < L) { dig[top_t_] += carry; carry = 0; }
        }
    }
    void limbs_to_balanced_dig(const std::vector<uint64_t>& canon_limbs, std::vector<int64_t>& dig) const {
        std::vector<uint64_t> a(nlimbs_ + 2, 0ull);
        std::copy_n(canon_limbs.data(), std::min(canon_limbs.size(), nlimbs_), a.data());
        host_reduce_mod_riesel(a, k_, n_, Nlimbs_);
        size_t nl = nlimbs_ + 1; a.resize(nl, 0ull);
        unsigned __int128 r = 0;
        for (size_t i = nl; i-- > 0;) { r = (r << 64) | a[i]; a[i] = (uint64_t)(r / k_); r %= k_; }
        host_limbs_add_bits(a, n_, (uint64_t)r);
        if (host_limbs_cmp(a, Nlimbs_, nlimbs_) >= 0 && !a[nl - 1]) host_limbs_sub(a, Nlimbs_, nlimbs_);
        uint32_t L = shp_->sh.L;
        dig.assign(L, 0);
        uint64_t s = 0;
        for (uint32_t j = 0; j + 1 < L; ++j) { dig[j] = (int64_t)limbs_get_bits(a, s, bits_[j]); s += bits_[j]; }
        dig[L - 1] = (int64_t)limbs_get_bits(a, s, 64);
        host_carry_digits(dig);
    }
    void encode_dig_into(const int32_t* dig, double* d_io, cudaStream_t st,
                         cpx* dst_D, cpx* dst_U0, cpx* dst_U1) const {
        uint32_t L = shp_->sh.L;
        std::vector<double> h_in(L);
        for (uint32_t j = 0; j < L; ++j) h_in[j] = (double)dig[j];
        CK(cudaMemcpyAsync(d_io, h_in.data(), L * sizeof(double), cudaMemcpyHostToDevice, st));
        shp_->launch_encode(d_io, dst_D, meta_, st);
        size_t ubytes = (size_t)shp_->B * shp_->sh.W() * sizeof(cpx);
        CK(cudaMemsetAsync(dst_U0, 0, ubytes, st));
        CK(cudaMemsetAsync(dst_U1, 0, ubytes, st));
        CK(cudaStreamSynchronize(st));
    }
    std::vector<uint64_t> dig_i32_to_limbs(const int32_t* dig) const {
        uint32_t L = shp_->sh.L;
        size_t na = (size_t)((sL_ + 64) / 64 + 2);
        auto signed_part = [&](int sign) {
            std::vector<uint64_t> a(na, 0); uint64_t s = 0;
            for (uint32_t j = 0; j < L; ++j) {
                int64_t d = dig[j];
                if (sign > 0 && d > 0) host_limbs_add_bits(a, s, (uint64_t)d);
                if (sign < 0 && d < 0) host_limbs_add_bits(a, s, (uint64_t)(-d));
                s += bits_[j];
            }
            unsigned __int128 c = 0;
            for (size_t i = 0; i < na; ++i) { c += (unsigned __int128)a[i] * k_; a[i] = (uint64_t)c; c >>= 64; }
            host_reduce_mod_riesel(a, k_, n_, Nlimbs_);
            return a;
        };
        auto p = signed_part(1), m = signed_part(-1);
        if (host_limbs_cmp(p, m, nlimbs_) < 0) {
            uint64_t carry = 0;
            for (size_t i = 0; i < nlimbs_; ++i) {
                unsigned __int128 t = (unsigned __int128)p[i] + Nlimbs_[i] + carry;
                p[i] = (uint64_t)t; carry = (uint64_t)(t >> 64);
            }
        }
        host_limbs_sub(p, m, nlimbs_); p.resize(nlimbs_);
        return p;
    }
    void encode_limbs_into(const std::vector<uint64_t>& canon_limbs, double* d_io, cudaStream_t st,
                           cpx* dst_D, cpx* dst_U0, cpx* dst_U1, bool reset_err = true) const {
        std::vector<int64_t> dig;
        limbs_to_balanced_dig(canon_limbs, dig);
        uint32_t L = shp_->sh.L;
        std::vector<double> h_in(L);
        for (uint32_t j = 0; j < L; ++j) h_in[j] = (double)dig[j];
        CK(cudaMemcpyAsync(d_io, h_in.data(), L * sizeof(double), cudaMemcpyHostToDevice, st));
        shp_->launch_encode(d_io, dst_D, meta_, st);
        size_t ubytes = (size_t)shp_->B * shp_->sh.W() * sizeof(cpx);
        CK(cudaMemsetAsync(dst_U0, 0, ubytes, st));
        CK(cudaMemsetAsync(dst_U1, 0, ubytes, st));
        if (reset_err && dst_D == d_D_) CK(cudaMemsetAsync(d_err_, 0, sizeof(uint64_t), st));
        CK(cudaStreamSynchronize(st));
    }
    void encode_limbs(const std::vector<uint64_t>& canon_limbs, double* d_io, cudaStream_t st) {
        encode_limbs_into(canon_limbs, d_io, st, d_D_, d_U0_, d_U1_, true);
    }
    void encode_base_pow_k(uint64_t base, double* d_io, cudaStream_t st) {
        auto x0 = host_riesel_pow_base_k(base, k_, n_, Nlimbs_);
        encode_limbs(x0, d_io, st);
    }
    std::vector<uint64_t> raw_double_to_limbs(const double* h_dig, std::vector<int32_t>* out_dig_i32 = nullptr) const {
        uint32_t L = shp_->sh.L;
        std::vector<int64_t> dig(L);
        for (uint32_t j = 0; j < L; ++j) dig[j] = llrint(h_dig[j]);
        host_carry_digits(dig);
        if (out_dig_i32) {
            out_dig_i32->resize(L);
            for (uint32_t j = 0; j < L; ++j) (*out_dig_i32)[j] = (int32_t)dig[j];
        }
        size_t na = (size_t)((sL_ + 64) / 64 + 2);
        auto signed_part = [&](int sign) {
            std::vector<uint64_t> a(na, 0); uint64_t s = 0;
            for (uint32_t j = 0; j < L; ++j) {
                int64_t d = dig[j];
                if (sign > 0 && d > 0) host_limbs_add_bits(a, s, (uint64_t)d);
                if (sign < 0 && d < 0) host_limbs_add_bits(a, s, (uint64_t)(-d));
                s += bits_[j];
            }
            unsigned __int128 c = 0;
            for (size_t i = 0; i < na; ++i) { c += (unsigned __int128)a[i] * k_; a[i] = (uint64_t)c; c >>= 64; }
            host_reduce_mod_riesel(a, k_, n_, Nlimbs_);
            return a;
        };
        auto p = signed_part(1), m = signed_part(-1);
        if (host_limbs_cmp(p, m, nlimbs_) < 0) {
            uint64_t carry = 0;
            for (size_t i = 0; i < nlimbs_; ++i) {
                unsigned __int128 t = (unsigned __int128)p[i] + Nlimbs_[i] + carry;
                p[i] = (uint64_t)t; carry = (uint64_t)(t >> 64);
            }
        }
        host_limbs_sub(p, m, nlimbs_); p.resize(nlimbs_);
        return p;
    }
    std::vector<uint64_t> decode_limbs_from(const cpx* src_D, const cpx* src_U0, const cpx* src_U1,
                                            double* d_io, cudaStream_t st) const {
        uint32_t L = shp_->sh.L;
        shp_->launch_decode(src_D, src_U0, src_U1, meta_, d_io, st);
        std::vector<double> h_dig(L);
        CK(cudaMemcpyAsync(h_dig.data(), d_io, L * sizeof(double), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return raw_double_to_limbs(h_dig.data());
    }
    std::vector<uint64_t> decode_limbs(double* d_io, cudaStream_t st) const {
        return decode_limbs_from(d_D_, d_U0_, d_U1_, d_io, st);
    }
    uint64_t finish_fermat_res64(uint64_t base, double* d_io, cudaStream_t st, bool& is_prp) const {
        auto y = decode_limbs(d_io, st);
        auto r = host_riesel_fermat_reduce(std::move(y), base, k_, n_, Nlimbs_, is_prp);
        return r[0];
    }
    double read_max_err(cudaStream_t st) const {
        uint64_t bits = 0;
        CK(cudaMemcpyAsync(&bits, d_err_, 8, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        double v; std::memcpy(&v, &bits, 8); return v;
    }
};

static int auto_batch_B(Shape sh, int K) {
    if (K <= 1) return 0;
    int sm_count = 80;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    int blks_per_sm = (sh.H <= 256) ? 6 : ((sh.Rw == 1 && sh.Mw == 256) ? 6 : ((sh.Rw == 15 && sh.Mw == 32) ? 4 : 3));
    int wave = sm_count * blks_per_sm;
    int b_raw = (wave + K - 1) / K;
    if (b_raw < 6) b_raw = 6;
    if (b_raw > sh.H / 2) b_raw = sh.H / 2;
    return b_raw;
}

struct DevStateSlab {
    cpx *d_D = nullptr, *d_U0 = nullptr, *d_U1 = nullptr;
};

class BatchEngine {
public:
    ShapeTables shp_;
    int K_;
    bool any_top2_ = false;
    cudaStream_t stream_;
    cpx *d_D_slab_ = nullptr, *d_U0_slab_ = nullptr, *d_U1_slab_ = nullptr;
    uint64_t *d_err_arr_ = nullptr;
    double *d_host_io_ = nullptr;
    CandMeta *d_metas_ = nullptr;
    std::vector<Candidate*> cands_;

    static constexpr int kNumLadder = 10; // 1..512
    cudaGraph_t graphs_[kNumLadder]{};
    cudaGraphExec_t execs_[kNumLadder]{};
    bool graphs_ready_ = false;

    BatchEngine(Shape sh, int force_B, const std::vector<std::pair<uint64_t, uint64_t>>& kn_list)
        : shp_(sh, (force_B > 0) ? force_B : auto_batch_B(sh, (int)kn_list.size())), K_((int)kn_list.size())
    {
        CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CK(cudaMalloc(&d_D_slab_, (size_t)K_ * shp_.S.D_stride * sizeof(cpx)));
        CK(cudaMalloc(&d_U0_slab_, (size_t)K_ * shp_.S.U_stride * sizeof(cpx)));
        CK(cudaMalloc(&d_U1_slab_, (size_t)K_ * shp_.S.U_stride * sizeof(cpx)));
        CK(cudaMalloc(&d_err_arr_, (size_t)K_ * sizeof(uint64_t)));
        CK(cudaMalloc(&d_host_io_, (size_t)sh.L * sizeof(double)));
        CK(cudaMalloc(&d_metas_, (size_t)K_ * sizeof(CandMeta)));

        std::vector<CandMeta> h_metas(K_);
        for (int i = 0; i < K_; ++i) {
            auto* c = new Candidate(kn_list[i].first, kn_list[i].second, &shp_,
                                    d_D_slab_  + (size_t)i * shp_.S.D_stride,
                                    d_U0_slab_ + (size_t)i * shp_.S.U_stride,
                                    d_U1_slab_ + (size_t)i * shp_.S.U_stride,
                                    d_err_arr_ + i);
            if (c->top2_) any_top2_ = true;
            h_metas[i] = c->meta_;
            cands_.push_back(c);
        }
        CK(cudaMemcpy(d_metas_, h_metas.data(), (size_t)K_ * sizeof(CandMeta), cudaMemcpyHostToDevice));
    }
    ~BatchEngine() {
        for (int i = 0; i < kNumLadder; ++i) {
            if (execs_[i]) cudaGraphExecDestroy(execs_[i]);
            if (graphs_[i]) cudaGraphDestroy(graphs_[i]);
        }
        for (auto* c : cands_) delete c;
        cudaFree(d_metas_); cudaFree(d_host_io_); cudaFree(d_err_arr_);
        cudaFree(d_D_slab_); cudaFree(d_U0_slab_); cudaFree(d_U1_slab_);
        cudaStreamDestroy(stream_);
    }

    size_t slab_D_bytes() const { return (size_t)K_ * shp_.S.D_stride * sizeof(cpx); }
    size_t slab_U_bytes() const { return (size_t)K_ * shp_.S.U_stride * sizeof(cpx); }
    size_t slab_F_bytes() const { return (size_t)K_ * (size_t)shp_.sh.W() * shp_.sh.H * sizeof(cpx); }

    DevStateSlab alloc_slab() const {
        DevStateSlab s;
        CK(cudaMalloc(&s.d_D, slab_D_bytes()));
        CK(cudaMalloc(&s.d_U0, slab_U_bytes()));
        CK(cudaMalloc(&s.d_U1, slab_U_bytes()));
        return s;
    }
    void free_slab(DevStateSlab& s) const {
        if (s.d_D) cudaFree(s.d_D);
        if (s.d_U0) cudaFree(s.d_U0);
        if (s.d_U1) cudaFree(s.d_U1);
        s = {};
    }
    void copy_slab(const DevStateSlab& src, const DevStateSlab& dst) const {
        CK(cudaMemcpyAsync(dst.d_D, src.d_D, slab_D_bytes(), cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemcpyAsync(dst.d_U0, src.d_U0, slab_U_bytes(), cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemcpyAsync(dst.d_U1, src.d_U1, slab_U_bytes(), cudaMemcpyDeviceToDevice, stream_));
    }
    DevStateSlab active_slab() const { return {d_D_slab_, d_U0_slab_, d_U1_slab_}; }

    void init_all(uint64_t base = 3) {
        for (int i = 0; i < K_; ++i) cands_[i]->encode_base_pow_k(base, d_host_io_, stream_);
    }
    void init_clone_bench(uint64_t base = 3) {
        cands_[0]->encode_base_pow_k(base, d_host_io_, stream_);
        size_t Nc_bytes = (size_t)shp_.sh.W() * shp_.sh.H * sizeof(cpx);
        size_t U_bytes  = (size_t)shp_.B * shp_.sh.W() * sizeof(cpx);
        for (int i = 1; i < K_; ++i) {
            CK(cudaMemcpyAsync(cands_[i]->d_D_, cands_[0]->d_D_, Nc_bytes, cudaMemcpyDeviceToDevice, stream_));
            CK(cudaMemsetAsync(cands_[i]->d_U0_, 0, U_bytes, stream_));
            CK(cudaMemsetAsync(cands_[i]->d_U1_, 0, U_bytes, stream_));
            CK(cudaMemsetAsync(cands_[i]->d_err_, 0, sizeof(uint64_t), stream_));
        }
        CK(cudaStreamSynchronize(stream_));
    }
    void step_direct(bool track_err) {
        shp_.launch_tailSquare(d_D_slab_, d_U0_slab_, d_U1_slab_, K_, stream_);
        shp_.launch_carryFused(d_D_slab_, d_U0_slab_, d_U1_slab_, d_err_arr_, d_metas_, K_, track_err, any_top2_, stream_);
    }
    void step_direct_on(const DevStateSlab& st, bool track_err) {
        shp_.launch_tailSquare(st.d_D, st.d_U0, st.d_U1, K_, stream_);
        shp_.launch_carryFused(st.d_D, st.d_U0, st.d_U1, d_err_arr_, d_metas_, K_, track_err, any_top2_, stream_);
    }
    void cache_col(const DevStateSlab& src, cpx* d_F_slab) const {
        shp_.launch_tailCacheCol(src.d_D, src.d_U0, src.d_U1, d_F_slab, K_, stream_);
    }
    void mul_cached_on(const DevStateSlab& dst, const cpx* d_F_slab, bool track_err = true) const {
        shp_.launch_tailMulCached(dst.d_D, dst.d_U0, dst.d_U1, d_F_slab, K_, stream_);
        shp_.launch_carryFused(dst.d_D, dst.d_U0, dst.d_U1, d_err_arr_, d_metas_, K_, track_err, any_top2_, stream_);
    }
    void build_graphs(bool track_all = true) {
        if (graphs_ready_) return;
        for (int lv = 0; lv < kNumLadder; ++lv) {
            int steps = 1 << lv;
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            for (int s = 0; s < steps; ++s) step_direct(track_all || s == steps - 1);
            CK(cudaStreamEndCapture(stream_, &graphs_[lv]));
            CK(cudaGraphInstantiate(&execs_[lv], graphs_[lv], nullptr, nullptr, 0));
        }
        graphs_ready_ = true;
    }
    void square_n(uint64_t count, bool use_graphs = true) {
        if (!use_graphs) { for (uint64_t i = 0; i < count; ++i) step_direct(true); return; }
        build_graphs(true);
        while (count > 0) {
            int lv = kNumLadder - 1;
            while (lv > 0 && ((uint64_t)1 << lv) > count) --lv;
            CK(cudaGraphLaunch(execs_[lv], stream_));
            count -= ((uint64_t)1 << lv);
        }
    }
    void reset_max_err() { CK(cudaMemsetAsync(d_err_arr_, 0, (size_t)K_ * sizeof(uint64_t), stream_)); }
    std::vector<double> read_all_max_err() const {
        std::vector<uint64_t> bits(K_, 0);
        CK(cudaMemcpyAsync(bits.data(), d_err_arr_, (size_t)K_ * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));
        std::vector<double> out(K_);
        for (int i = 0; i < K_; ++i) std::memcpy(&out[i], &bits[i], 8);
        return out;
    }
    double read_max_err_all() const {
        auto v = read_all_max_err();
        double mx = 0.0; for (double x : v) if (x > mx) mx = x;
        return mx;
    }
};


// ============================================================================
// PHASE 2 SINGLE-CANDIDATE CHECK RUNNER:
//   - Small-n exact CPU fallback + Full GPU FP64 IBDWT engine
//   - Gerbicz-Li error checking + rollback + fault-injection hook
//   - Automatic FFT upshift safety net (max_err >= err_threshold, default 0.38)
//   - SHA-256 atomic checkpoints (PRPS 3.0 GSRPCK1 + .points companion)
//   - Async PRPS_POINTS + GPU Shamir k<=4 PRPS_CERT + 22-file PRPS_PROOFNOTES
// ============================================================================

struct CheckResult {
    bool is_prp = false;
    uint64_t res64 = 0;
    uint64_t checksum0 = 0, checksum1 = 0;
    double max_err = 0.0;
    uint32_t final_L = 0;
    int gerbicz_rollbacks = 0;
    int fft_upshifts = 0;
};

struct CheckTestHooks {
    uint64_t inject_gl_fault_at_step = 0; // if > 0, corrupt d_D once at this step
    bool quiet = false;
};

static void write_cert_and_proofnotes_files(
    const std::string& cert_path, const std::string& notes_dir,
    uint32_t cert_fp, uint64_t witness, uint64_t n, int proof_count, int pc_depth,
    const std::vector<uint32_t>& xl,
    const std::vector<uint32_t>& p0_limbs,
    const std::vector<uint32_t>& pn_limbs,
    const std::vector<std::vector<uint32_t>>& D_limbs,
    double compress_sec,
    bool quiet = false,
    std::mutex* stdout_mtx = nullptr)
{
    const uint32_t m_final = (uint32_t)(n >> pc_depth);
    std::vector<uint8_t> cert(28 + xl.size() * 4, 0u);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(cert.data() + off, &v, 4); };
    put32(0,  0x9F2B3CD4u);
    put32(4,  4u | (4u << 16));
    put32(8,  cert_fp);
    put32(12, m_final);
    put32(16, (uint32_t)xl.size());
    if (!xl.empty()) std::memcpy(cert.data() + 20, xl.data(), xl.size() * 4);
    put32(20 + xl.size() * 4, 0u);
    put32(24 + xl.size() * 4, 0u);
    if (!cert_path.empty()) {
        std::ofstream co(cert_path, std::ios::binary | std::ios::trunc);
        if (!co) throw std::runtime_error("PRPS_CERT: cannot write " + cert_path);
        co.write(reinterpret_cast<const char*>(cert.data()), (std::streamsize)cert.size());
        if (!co) throw std::runtime_error("PRPS_CERT: write failed " + cert_path);
    }
    if (!notes_dir.empty()) {
        std::string nd = notes_dir;
        while (!nd.empty() && (nd.back() == '/' || nd.back() == '\\')) nd.pop_back();
        std::error_code ec; std::filesystem::create_directories(nd, ec);
        const std::string tag = nd + "/prst_" + std::to_string(cert_fp);
        std::string note_id = std::to_string(witness) + "." + std::to_string(n);
        uint8_t fpb[4] = {(uint8_t)cert_fp, (uint8_t)(cert_fp>>8), (uint8_t)(cert_fp>>16), (uint8_t)(cert_fp>>24)};
        PrpsMd5 nm; nm.init(); nm.update(fpb, 4);
        nm.update(reinterpret_cast<const uint8_t*>(note_id.data()), note_id.size());
        uint8_t ndg[16]; nm.final(ndg);
        const uint32_t note_fp = (uint32_t)ndg[0] | ((uint32_t)ndg[1]<<8) | ((uint32_t)ndg[2]<<16) | ((uint32_t)ndg[3]<<24);
        auto write_giant = [&](const std::string& p, uint32_t type, uint32_t idx, const std::vector<uint32_t>& limbs) {
            std::vector<uint8_t> buf(20 + limbs.size() * 4);
            uint32_t hdr[5] = {0x9F2B3CD4u, 4u | (type << 16), note_fp, idx, (uint32_t)limbs.size()};
            std::memcpy(buf.data(), hdr, 20);
            if (!limbs.empty()) std::memcpy(buf.data() + 20, limbs.data(), limbs.size() * 4);
            {
                std::ofstream out(p, std::ios::binary | std::ios::trunc);
                if (!out) throw std::runtime_error("PRPS_PROOFNOTES: cannot write " + p);
                out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
            }
            PrpsMd5 md; md.init(); md.update(buf.data(), buf.size());
            uint8_t dg[16]; md.final(dg);
            char hex[33] = {};
            for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 2, 3, "%02x", dg[i]);
            std::ofstream side(p + ".md5", std::ios::binary | std::ios::trunc);
            if (side) side.write(hex, 32);
        };
        write_giant(tag + ".proof.0", 1u, 0u, p0_limbs);
        write_giant(tag + ".proof." + std::to_string(proof_count), 1u, (uint32_t)n, pn_limbs);
        for (int lv = 0; lv < pc_depth; ++lv)
            write_giant(tag + ".prod." + std::to_string(lv), 3u, (uint32_t)lv, D_limbs[(size_t)lv]);
        if (!quiet) {
            std::unique_lock<std::mutex> lk;
            if (stdout_mtx) lk = std::unique_lock<std::mutex>(*stdout_mtx);
            std::cout << "prps-proof: dir=" << nd << ", files=" << (2 + pc_depth)
                      << ", tag=prst_" << cert_fp << "\n" << std::flush;
        }
    }
    if (!cert_path.empty() && !quiet) {
        std::unique_lock<std::mutex> lk;
        if (stdout_mtx) lk = std::unique_lock<std::mutex>(*stdout_mtx);
        std::cout << "prps-cert: path=" << cert_path << ", bytes=" << cert.size()
                  << ", fingerprint=" << cert_fp << ", M=" << m_final
                  << ", seconds=" << std::fixed << std::setprecision(1) << compress_sec << "\n" << std::flush;
    }
}

static void print_prps_check_result(
    uint64_t k, uint64_t n, uint64_t witness, uint64_t total_bits, uint64_t done_sq,
    double exp_sec, double tot_sec, bool raw_one, uint64_t cs0, uint64_t cs1,
    bool is_prp, uint64_t res64, double max_err, uint32_t L_used, const char* verify_tag = "not-requested")
{
    std::cout << "prps-check: N=" << k << "*2^" << n << "-1"
              << ", witness=" << witness
              << ", exponent_bits=" << total_bits
              << ", squares=" << done_sq
              << ", cached_multiplies=0, window_bits=1"
              << ", exponentiation_seconds=" << std::fixed << std::setprecision(3) << exp_sec
              << ", total_seconds=" << tot_sec
              << ", host_canonical_subtractions=0"
              << ", raw_one=" << (raw_one ? "yes" : "no")
              << ", checksum=" << cs0 << ":" << cs1
              << ", verification=" << verify_tag
              << ", max_err=" << std::setprecision(5) << max_err
              << ", fft_L=" << L_used
              << ", result=" << (is_prp ? "PRP" : "COMPOSITE")
              << ", res64=" << std::uppercase << std::hex << std::setw(16)
              << std::setfill('0') << res64 << std::dec << std::setfill(' ') << "\n";
    std::cout << "prps-res64: " << std::uppercase << std::hex << std::setw(16)
              << std::setfill('0') << res64 << std::dec << std::setfill(' ') << "\n" << std::flush;
}

// Small-n exact host Riesel fallback (when n is too small for GPU L=8192 carry width)
static CheckResult run_single_check_small_n(uint64_t k, uint64_t n, uint64_t witness, bool quiet) {
    auto t0 = std::chrono::steady_clock::now();
    auto N = make_riesel_Nlimbs(k, n);
    if (N.size() == 1 && N[0] <= witness) throw std::runtime_error("witness must be < N");
    uint64_t total_bits = riesel_bitlen_Nm1(k, n);

    const char* pts_env = std::getenv("PRPS_POINTS");
    const char* cert_env = std::getenv("PRPS_CERT");
    const char* notes_env = std::getenv("PRPS_PROOFNOTES");
    std::string pts_path = pts_env ? pts_env : "";
    std::string cert_path = cert_env ? cert_env : "";
    std::string notes_dir = notes_env ? notes_env : "";
    bool want_proof = !pts_path.empty() || !cert_path.empty() || !notes_dir.empty();
    int proof_count = want_proof ? read_env_int_bounded("PRPS_COUNT", 512, 2, 65536) : 0;
    std::vector<uint64_t> cap_pos = want_proof ? prps_calc_points(n, proof_count) : std::vector<uint64_t>{};
    std::vector<std::vector<uint64_t>> cap_pts;
    if (want_proof) cap_pts.resize((size_t)proof_count + 1);

    auto x = host_riesel_pow_base_k(witness, k, n, N);
    size_t cap_i = 0;
    while (cap_i < cap_pos.size() && cap_pos[cap_i] == 0) { cap_pts[cap_i] = x; ++cap_i; }
    for (uint64_t sq = 1; sq <= n; ++sq) {
        x = host_riesel_mul_mod(x, x, k, n, N);
        while (cap_i < cap_pos.size() && cap_pos[cap_i] == sq) { cap_pts[cap_i] = x; ++cap_i; }
    }

    if (!pts_path.empty()) {
        int g = 24; uint64_t radix = 1ull << g;
        int canon_cnt = (int)((n + 64 + g - 1) / g) + 1;
        std::ofstream po(pts_path, std::ios::binary | std::ios::trunc);
        if (!po) throw std::runtime_error("PRPS_POINTS: cannot open " + pts_path);
        const char magic[8] = {'P','R','P','S','P','T','S','1'};
        uint32_t hdr[2] = {(uint32_t)(proof_count + 1), (uint32_t)canon_cnt};
        po.write(magic, 8); po.write(reinterpret_cast<const char*>(hdr), 8);
        po.write(reinterpret_cast<const char*>(&radix), 8);
        std::vector<uint32_t> tmp((size_t)canon_cnt, 0u);
        for (int i = 0; i <= proof_count; ++i) {
            uint32_t pos = (uint32_t)cap_pos[(size_t)i];
            u64_to_base2g(cap_pts[(size_t)i], g, canon_cnt, tmp.data());
            po.write(reinterpret_cast<const char*>(&pos), 4);
            po.write(reinterpret_cast<const char*>(tmp.data()), (std::streamsize)canon_cnt * 4);
        }
    }
    if (!cert_path.empty() || !notes_dir.empty()) {
        auto ct0 = std::chrono::steady_clock::now();
        int pc_depth = 0; while ((1 << pc_depth) < proof_count) ++pc_depth;
        if ((1 << pc_depth) != proof_count) throw std::runtime_error("PRPS_COUNT must be power of two");
        uint32_t cert_fp = riesel_cert_fp(k, n);
        std::vector<std::vector<uint64_t>> tree((size_t)pc_depth), D_val((size_t)pc_depth);
        std::vector<std::vector<uint32_t>> D_limbs((size_t)pc_depth);
        std::vector<uint64_t> hval((size_t)pc_depth, 0);
        auto Y = cap_pts[(size_t)proof_count];
        for (int i = 0; i < pc_depth; ++i) {
            std::vector<uint64_t> dv;
            if (i == 0) dv = cap_pts[(size_t)(proof_count / 2)];
            else {
                for (int j = 0; j < (1 << i); ++j) {
                    int pidx = (1 + j * 2) << (pc_depth - i - 1);
                    dv = cap_pts[(size_t)pidx];
                    int tz = 0; while (tz < i && ((j >> tz) & 1) != 0) ++tz;
                    for (int t = 0; t < tz; ++t) {
                        int lv = i - 1 - t;
                        auto pw = host_riesel_powmod_u64(tree[(size_t)lv], hval[(size_t)lv], 0, k, n, N);
                        dv = host_riesel_mul_mod(dv, pw, k, n, N);
                    }
                    if (tz < i) tree[(size_t)(i - tz - 1)] = dv;
                }
            }
            D_val[(size_t)i] = dv;
            auto yl = u64_to_u32_limbs(Y);
            D_limbs[(size_t)i] = u64_to_u32_limbs(dv);
            hval[(size_t)i] = prps_make_prime(prps_hash_giants(cert_fp, yl, D_limbs[(size_t)i]));
            auto dvh = host_riesel_powmod_u64(dv, hval[(size_t)i], 0, k, n, N);
            Y = host_riesel_mul_mod(Y, dvh, k, n, N);
        }
        auto X = cap_pts[0];
        for (int i = 0; i < pc_depth; ++i) {
            uint64_t mi = n >> i;
            X = host_riesel_powmod_u64(X, hval[(size_t)i], (mi & 1ull) ? 1 : 0, k, n, N);
            X = host_riesel_mul_mod(X, D_val[(size_t)i], k, n, N);
        }
        double ct = std::chrono::duration<double>(std::chrono::steady_clock::now() - ct0).count();
        write_cert_and_proofnotes_files(cert_path, notes_dir, cert_fp, witness, n, proof_count, pc_depth,
                                        u64_to_u32_limbs(X), u64_to_u32_limbs(cap_pts[0]),
                                        u64_to_u32_limbs(cap_pts[(size_t)proof_count]), D_limbs, ct);
    }

    bool raw_one = (x[0] == 1ull); for (size_t i = 1; i < x.size(); ++i) if (x[i]) raw_one = false;
    bool is_prp = false;
    auto r = host_riesel_fermat_reduce(x, witness, k, n, N, is_prp);
    uint64_t cs0 = limbs_mod_u64(r, 1000000007ull), cs1 = limbs_mod_u64(r, 1000000009ull);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!quiet) print_prps_check_result(k, n, witness, total_bits, n, sec, sec, raw_one, cs0, cs1, is_prp, r[0], 0.0, 0, "cpu-exact");
    return {is_prp, r[0], cs0, cs1, 0.0, 0, 0, 0};
}

static CheckResult run_single_check(uint64_t k, uint64_t n, uint64_t witness, CheckTestHooks hooks = {}) {
    if (k == 0 || n == 0) throw std::runtime_error("requires k >= 1 and n >= 1");
    if (witness < 2) throw std::runtime_error("Fermat witness must be >= 2");
    const RuntimeOptions& opt = rt_opts();
    if (opt.ckpt_configured && opt.ckpt_path.empty())
        throw std::runtime_error("--checkpoint-every-bits/--resume-checkpoint requires --checkpoint");

    if (!can_use_gpu_for(k, n) && opt.force_L == 0) {
        return run_single_check_small_n(k, n, witness, hooks.quiet);
    }

    install_signal_handlers();
    auto complete_t0 = std::chrono::steady_clock::now();
    auto Nlimbs = make_riesel_Nlimbs(k, n);
    size_t nlimbs = Nlimbs.size();
    uint64_t total_bits = riesel_bitlen_Nm1(k, n);
    uint64_t chain_bits = n;

    // 1. Optional checkpoint resume
    bool has_resumed = false;
    uint64_t done_sq = 0;
    std::vector<uint64_t> cur_init_limbs;
    if (opt.resume_ckpt) {
        GprpsCheckpoint cp = read_gprps_checkpoint(opt.ckpt_path);
        if (cp.k != k || cp.b != 2 || cp.n != n || cp.c != -1 || cp.witness != witness)
            throw std::runtime_error("checkpoint expression/witness does not match --check");
        if (cp.total_bits != total_bits)
            throw std::runtime_error("checkpoint total_bits does not match --check");
        if (cp.processed_bits > chain_bits)
            throw std::runtime_error("checkpoint processed_bits > n");
        cur_init_limbs = radix_digits_to_u64(cp.digits, cp.radix, nlimbs);
        if (host_limbs_cmp(cur_init_limbs, Nlimbs, nlimbs) >= 0)
            throw std::runtime_error("checkpoint residue is not canonical mod N");
        done_sq = cp.processed_bits;
        has_resumed = true;
    } else {
        cur_init_limbs = host_riesel_pow_base_k(witness, k, n, Nlimbs);
    }

    // 2. Proof configuration (PRPS_POINTS, PRPS_COUNT, PRPS_CERT, PRPS_PROOFNOTES)
    const char* pts_env   = std::getenv("PRPS_POINTS");
    const char* cert_env  = std::getenv("PRPS_CERT");
    const char* notes_env = std::getenv("PRPS_PROOFNOTES");
    std::string points_path = pts_env ? pts_env : "";
    std::string cert_path   = cert_env ? cert_env : "";
    std::string notes_dir   = notes_env ? notes_env : "";
    bool want_cert = !cert_path.empty() || !notes_dir.empty();
    bool want_points = !points_path.empty() || want_cert;
    int proof_count = want_points ? read_env_int_bounded("PRPS_COUNT", 512, 2, 65536) : 0;
    std::vector<uint64_t> capture_pos = want_points ? prps_calc_points(chain_bits, proof_count) : std::vector<uint64_t>{};

    int pts_g = 24;
    uint64_t pts_radix = 1ull << pts_g;
    int pts_canon_cnt = (int)((n + 64 + pts_g - 1) / pts_g) + 1;
    size_t cap_i = 0;
    bool resuming_points = false;
    uint64_t resumed_pts_bytes = 0;
    if (has_resumed && !points_path.empty()) {
        std::ifstream cin((opt.ckpt_path + ".points").c_str());
        if (cin) {
            std::string rpath; uint64_t sc = 0, sb = 0;
            std::getline(cin, rpath); cin >> sc >> sb;
            if (cin && rpath == points_path) {
                std::ifstream pchk(points_path, std::ios::binary);
                char pm[8] = {}; uint32_t ph[2] = {}; uint64_t pr = 0;
                if (pchk.read(pm, 8) && pchk.read(reinterpret_cast<char*>(ph), 8) &&
                    pchk.read(reinterpret_cast<char*>(&pr), 8) &&
                    std::memcmp(pm, "PRPSPTS1", 8) == 0 && pr >= 2 && (pr & (pr - 1)) == 0 &&
                    (int)ph[0] == proof_count + 1) {
                    pts_g = __builtin_ctzll(pr);
                    pts_radix = pr;
                    pts_canon_cnt = (int)ph[1];
                    resuming_points = true;
                    cap_i = (size_t)sc;
                    resumed_pts_bytes = sb;
                }
            }
        }
    }
    auto pts_bytes_for = [&](size_t cnt) -> uint64_t {
        return 24ull + (uint64_t)cnt * (4ull + 4ull * (uint64_t)pts_canon_cnt);
    };

    std::ofstream points_out;
    std::vector<char> io_buf;
    if (!points_path.empty()) {
        io_buf.resize(4u << 20);
        points_out.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
        if (resuming_points) {
            std::error_code ec;
            std::filesystem::resize_file(points_path, resumed_pts_bytes, ec);
            if (ec) throw std::runtime_error("PRPS checkpoint: cannot truncate points file: " + ec.message());
            points_out.open(points_path, std::ios::binary | std::ios::app);
        } else {
            points_out.open(points_path, std::ios::binary | std::ios::trunc);
        }
        if (!points_out) throw std::runtime_error("PRPS_POINTS: cannot open " + points_path);
        if (!resuming_points) {
            const char pmagic[8] = {'P','R','P','S','P','T','S','1'};
            uint32_t hdr[2] = {(uint32_t)(proof_count + 1), (uint32_t)pts_canon_cnt};
            points_out.write(pmagic, 8);
            points_out.write(reinterpret_cast<const char*>(hdr), 8);
            points_out.write(reinterpret_cast<const char*>(&pts_radix), 8);
        }
    }

    // 3. Initial FFT Shape + Engine + Gerbicz-Li parameters
    Shape sh = select_shape(k, n, opt.force_L, opt.force_H);
    bool gl_enabled = !opt.disable_gerbicz && (chain_bits >= 200);
    uint64_t gl_L = opt.gerbicz_L;
    uint64_t gl_M = opt.gerbicz_M;
    if (gl_enabled) {
        if (gl_L == 0) {
            if (chain_bits >= 2000000) gl_L = 2000;
            else if (chain_bits >= 200000) gl_L = 1000;
            else if (chain_bits >= 20000) gl_L = 250;
            else gl_L = 100;
        }
        if (gl_M == 0) {
            if (chain_bits >= 200000) gl_M = 200;
            else gl_M = 100;
        }
        if (gl_L > chain_bits) gl_L = std::max<uint64_t>(1, chain_bits / 4);
    }

    // RAM point storage for PRPS_CERT
    bool use_dig_ram = want_cert && !resuming_points && !points_path.empty() &&
                       ((uint64_t)(proof_count + 1) * (uint64_t)sh.L * 4ull <= (1536ull << 20));
    bool use_canon_ram = want_cert && points_path.empty();
    if (use_canon_ram) use_dig_ram = false;
    std::vector<int32_t> pts_dig_flat;
    std::vector<std::vector<uint64_t>> pts_canon_ram;
    if (use_dig_ram)   pts_dig_flat.resize((size_t)(proof_count + 1) * (size_t)sh.L, 0);
    if (use_canon_ram) pts_canon_ram.resize((size_t)(proof_count + 1));
    std::vector<uint32_t> p0_u32_limbs, pn_u32_limbs;
    if (!has_resumed) p0_u32_limbs = u64_to_u32_limbs(cur_init_limbs);

    // Engine & Gerbicz GPU state bundle (rebuilt cleanly on FFT upshift!)
    struct GpuCtx {
        std::unique_ptr<BatchEngine> eng;
        DevStateSlab st_base{}, st_blk{}, st_d{}, st_work{};
        cpx* d_F_tmp = nullptr;
        double* d_io_slot[2] = {nullptr, nullptr};
        double* pin_buf[2] = {nullptr, nullptr};
        cudaEvent_t pin_ev[2] = {nullptr, nullptr};
        bool want_pts = false;

        void init(Shape s, int fB, uint64_t k_, uint64_t n_, bool gl_on, bool wp) {
            destroy();
            want_pts = wp;
            eng = std::make_unique<BatchEngine>(s, fB, std::vector<std::pair<uint64_t,uint64_t>>{{k_, n_}});
            eng->build_graphs(true);
            if (gl_on) {
                st_base = eng->alloc_slab();
                st_blk  = eng->alloc_slab();
                st_d    = eng->alloc_slab();
                st_work = eng->alloc_slab();
                CK(cudaMalloc(&d_F_tmp, eng->slab_F_bytes()));
            }
            if (wp) {
                for (int i = 0; i < 2; ++i) {
                    CK(cudaMalloc(&d_io_slot[i], (size_t)s.L * sizeof(double)));
                    CK(cudaHostAlloc(&pin_buf[i], (size_t)s.L * sizeof(double), cudaHostAllocDefault));
                    CK(cudaEventCreateWithFlags(&pin_ev[i], prps_event_flags()));
                }
            }
        }
        void destroy() {
            for (int i = 0; i < 2; ++i) {
                if (pin_ev[i]) { cudaEventDestroy(pin_ev[i]); pin_ev[i] = nullptr; }
                if (pin_buf[i]) { cudaFreeHost(pin_buf[i]); pin_buf[i] = nullptr; }
                if (d_io_slot[i]) { cudaFree(d_io_slot[i]); d_io_slot[i] = nullptr; }
            }
            if (d_F_tmp) { cudaFree(d_F_tmp); d_F_tmp = nullptr; }
            if (eng) {
                eng->free_slab(st_work); eng->free_slab(st_d);
                eng->free_slab(st_blk);  eng->free_slab(st_base);
                eng.reset();
            }
        }
        ~GpuCtx() { destroy(); }
    } ctx;

    ctx.init(sh, opt.force_B, k, n, gl_enabled, want_points);
    ctx.eng->cands_[0]->encode_limbs(cur_init_limbs, ctx.eng->d_host_io_, ctx.eng->stream_);

    // Safe verified snapshot (host canonical limbs -> 100% shape-independent across upshifts!)
    uint64_t safe_sq = done_sq;
    size_t safe_cap_i = cap_i;
    uint64_t safe_pts_bytes = resuming_points ? resumed_pts_bytes : pts_bytes_for(safe_cap_i);
    std::vector<uint64_t> safe_limbs = cur_init_limbs;

    // Gerbicz-Li state
    uint64_t t_base = done_sq;
    uint64_t gl_j = 0;
    bool d_is_one = true;
    auto reset_gl_from_active = [&]() {
        t_base = done_sq;
        gl_j = 0;
        d_is_one = true;
        if (gl_enabled) {
            ctx.eng->copy_slab(ctx.eng->active_slab(), ctx.st_base);
            ctx.eng->copy_slab(ctx.eng->active_slab(), ctx.st_blk);
        }
    };
    reset_gl_from_active();

    // Async point-emit worker (stopped & restarted cleanly if FFT upshift occurs!)
    struct EmitTask { int slot; uint32_t pos; size_t idx; };
    std::mutex emit_mtx;
    std::condition_variable emit_cv;
    std::array<bool, 2> slot_busy = {false, false};
    std::vector<EmitTask> emit_q;
    bool emit_stop = false;
    std::exception_ptr emit_err = nullptr;
    std::thread emit_thr;
    int next_emit_slot = 0;

    auto start_emit_worker = [&]() {
        if (!want_points) return;
        emit_stop = false; emit_err = nullptr; slot_busy = {false, false}; emit_q.clear(); next_emit_slot = 0;
        emit_thr = std::thread([&]() {
            std::vector<uint32_t> canon_tmp((size_t)pts_canon_cnt, 0u);
            std::vector<int32_t> dig_tmp;
            for (;;) {
                EmitTask tk{};
                {
                    std::unique_lock<std::mutex> lk(emit_mtx);
                    emit_cv.wait(lk, [&]() { return !emit_q.empty() || emit_stop; });
                    if (emit_q.empty() && emit_stop) break;
                    tk = emit_q.front(); emit_q.erase(emit_q.begin());
                }
                try {
                    cudaError_t ce = cudaEventSynchronize(ctx.pin_ev[tk.slot]);
                    if (ce != cudaSuccess) throw std::runtime_error(std::string("emit sync: ") + cudaGetErrorString(ce));
                    auto* cand = ctx.eng->cands_[0];
                    auto limbs = cand->raw_double_to_limbs(ctx.pin_buf[tk.slot], use_dig_ram ? &dig_tmp : nullptr);
                    if (use_dig_ram && tk.idx <= (size_t)proof_count) {
                        std::memcpy(pts_dig_flat.data() + tk.idx * (size_t)sh.L, dig_tmp.data(), (size_t)sh.L * 4);
                    }
                    if (use_canon_ram && tk.idx <= (size_t)proof_count) {
                        pts_canon_ram[tk.idx] = limbs;
                    }
                    if (tk.idx == 0) p0_u32_limbs = u64_to_u32_limbs(limbs);
                    if (tk.idx == (size_t)proof_count) pn_u32_limbs = u64_to_u32_limbs(limbs);
                    if (points_out.is_open()) {
                        u64_to_base2g(limbs, pts_g, pts_canon_cnt, canon_tmp.data());
                        points_out.write(reinterpret_cast<const char*>(&tk.pos), 4);
                        points_out.write(reinterpret_cast<const char*>(canon_tmp.data()), (std::streamsize)pts_canon_cnt * 4);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emit_mtx);
                    if (!emit_err) emit_err = std::current_exception();
                }
                { std::lock_guard<std::mutex> lk(emit_mtx); slot_busy[tk.slot] = false; }
                emit_cv.notify_all();
            }
        });
    };
    auto flush_emit_worker = [&]() {
        if (!want_points || !emit_thr.joinable()) return;
        std::unique_lock<std::mutex> lk(emit_mtx);
        emit_cv.wait(lk, [&]() { return emit_q.empty() && !slot_busy[0] && !slot_busy[1]; });
        if (emit_err) std::rethrow_exception(emit_err);
    };
    auto stop_emit_worker = [&]() noexcept {
        if (emit_thr.joinable()) {
            { std::lock_guard<std::mutex> lk(emit_mtx); emit_stop = true; }
            emit_cv.notify_all();
            emit_thr.join();
        }
    };
    auto emit_point = [&](uint64_t pos, size_t idx) {
        if (!want_points) return;
        int sl = next_emit_slot; next_emit_slot ^= 1;
        {
            std::unique_lock<std::mutex> lk(emit_mtx);
            emit_cv.wait(lk, [&]() { return !slot_busy[sl]; });
            if (emit_err) std::rethrow_exception(emit_err);
            slot_busy[sl] = true;
        }
        auto* cand = ctx.eng->cands_[0];
        ctx.eng->shp_.launch_decode(cand->d_D_, cand->d_U0_, cand->d_U1_, cand->meta_, ctx.d_io_slot[sl], ctx.eng->stream_);
        CK(cudaMemcpyAsync(ctx.pin_buf[sl], ctx.d_io_slot[sl], (size_t)sh.L * sizeof(double), cudaMemcpyDeviceToHost, ctx.eng->stream_));
        CK(cudaEventRecord(ctx.pin_ev[sl], ctx.eng->stream_));
        { std::lock_guard<std::mutex> lk(emit_mtx); emit_q.push_back({sl, (uint32_t)pos, idx}); }
        emit_cv.notify_all();
    };

    auto save_checkpoint_verified = [&]() {
        if (opt.ckpt_path.empty()) return;
        flush_emit_worker();
        GprpsCheckpoint cp;
        cp.k = k; cp.b = 2; cp.n = n; cp.witness = witness; cp.c = -1;
        cp.group_size = 24u;
        cp.radix = 1ull << 24;
        cp.divisor = (k <= UINT32_MAX) ? k : 1ull;
        cp.window_bits = 1u;
        cp.total_bits = total_bits;
        cp.processed_bits = safe_sq;
        cp.multiply_count = 0;
        size_t active = (size_t)((n + 64 + 23) / 24);
        uint32_t ll = 1; while ((1ull << ll) < 2 * active) ++ll;
        cp.log_len = ll;
        cp.digits.assign(active, 0u);
        u64_to_base2g(safe_limbs, 24, (int)active, cp.digits.data());
        write_gprps_checkpoint(opt.ckpt_path, cp);
        if (points_out.is_open()) {
            points_out.flush();
            std::string comp_path = opt.ckpt_path + ".points";
            atomic_write_file(comp_path, [&](std::ostream& o) {
                o << points_path << "\n" << (uint64_t)safe_cap_i << "\n" << safe_pts_bytes << "\n";
            });
        }
    };

    auto truncate_points_to_safe = [&]() {
        flush_emit_worker();
        if (points_out.is_open()) {
            points_out.flush(); points_out.close();
            std::error_code ec;
            std::filesystem::resize_file(points_path, safe_pts_bytes, ec);
            if (ec) throw std::runtime_error("rollback: cannot truncate points file: " + ec.message());
            points_out.clear();
            points_out.open(points_path, std::ios::binary | std::ios::app);
            if (!points_out) throw std::runtime_error("rollback: cannot reopen points file");
        }
        cap_i = safe_cap_i;
    };

    int gl_rollbacks = 0, fft_upshifts = 0;
    int consec_err_trips = 0;
    double peak_max_err = 0.0;
    bool fault_injected = false;

    auto perform_gl_rollback = [&]() {
        ++gl_rollbacks;
        if (gl_rollbacks > 4)
            throw std::runtime_error("Gerbicz-Li verification failed 5 times; aborting due to hardware instability");
        if (!hooks.quiet) {
            std::cout << "prps-gerbicz: mismatch between bits " << safe_sq << ".." << done_sq
                      << "; rolling back to verified bit " << safe_sq << " (retry " << gl_rollbacks << "/4)\n" << std::flush;
        }
        truncate_points_to_safe();
        ctx.eng->cands_[0]->encode_limbs(safe_limbs, ctx.eng->d_host_io_, ctx.eng->stream_);
        done_sq = safe_sq;
        reset_gl_from_active();
    };

    auto perform_fft_upshift = [&](double observed_err) {
        Shape nxt{};
        // If this is the first roundoff spike and we're well within safe_bpw, retry once at current L
        // to distinguish a transient GPU bit-flip from deterministic FFT roundoff overflow!
        double bits_tot = (double)n + std::log2((double)k);
        if (consec_err_trips == 0 && gl_enabled && bits_tot / (double)sh.L <= safe_bpw(sh.L, k)) {
            ++consec_err_trips;
            perform_gl_rollback();
            return;
        }
        if (!next_larger_shape(sh, k, n, nxt))
            throw std::runtime_error("roundoff max_err=" + std::to_string(observed_err) +
                                     " >= threshold and no larger valid FFT shape above L=" + std::to_string(sh.L));
        if (!hooks.quiet) {
            std::cout << "prps-upshift: max_err=" << std::fixed << std::setprecision(5) << observed_err
                      << " >= " << opt.err_threshold << " between bits " << safe_sq << ".." << done_sq
                      << "; rolling back to bit " << safe_sq << " and upshifting L=" << sh.L
                      << " -> " << nxt.L << "\n" << std::flush;
        }
        stop_emit_worker();
        truncate_points_to_safe();
        // Preserve any already-captured RAM points before changing FFT length L!
        if (use_dig_ram) {
            pts_canon_ram.resize((size_t)(proof_count + 1));
            for (size_t i = 0; i < safe_cap_i; ++i)
                pts_canon_ram[i] = ctx.eng->cands_[0]->dig_i32_to_limbs(pts_dig_flat.data() + i * (size_t)sh.L);
            pts_dig_flat.clear(); pts_dig_flat.shrink_to_fit();
            use_dig_ram = false;
            use_canon_ram = true;
        }
        sh = nxt;
        ++fft_upshifts;
        consec_err_trips = 0;
        ctx.init(sh, opt.force_B, k, n, gl_enabled, want_points);
        ctx.eng->cands_[0]->encode_limbs(safe_limbs, ctx.eng->d_host_io_, ctx.eng->stream_);
        done_sq = safe_sq;
        reset_gl_from_active();
        start_emit_worker();
    };

    // Verify [t_base .. done_sq] using Gerbicz-Li + tail check + max_err check.
    // Returns 0 = verified & committed; 1 = rolled back or upshifted (caller must recompute targets & continue).
    auto verify_and_commit = [&]() -> int {
        double cur_err = ctx.eng->read_max_err_all();
        if (cur_err > peak_max_err) peak_max_err = cur_err;
        if (cur_err >= opt.err_threshold) {
            perform_fft_upshift(cur_err);
            return 1;
        }
        if (gl_enabled && done_sq > t_base) {
            uint64_t r_tail = done_sq - (t_base + gl_j * gl_L);
            bool ok = true;
            if (gl_j > 0) {
                // Verify: d^{2^gl_L} * x_base == x_blk * d
                ctx.eng->copy_slab(ctx.st_d, ctx.st_work);
                // Temporarily swap active -> work? No, use step_direct_on or copy!
                // Using active_slab for graph speed: save active_slab? No, save x_cur into st_work?
                // Even cleaner: copy st_d -> st_work, save active_slab into st_work? Wait:
                // Let's save x_cur by decoding it ONLY if needed, or copy active -> host? No, we have 1 spare slab or run step_direct_on!
                // Wait: st_work is dedicated scratch! Square st_work gl_L times via step_direct_on (gl_L <= 2000 -> ~60 ms).
                for (uint64_t s = 0; s < gl_L; ++s) ctx.eng->step_direct_on(ctx.st_work, true);
                ctx.eng->cache_col(ctx.st_base, ctx.d_F_tmp);
                ctx.eng->mul_cached_on(ctx.st_work, ctx.d_F_tmp, true);
                auto lhs = ctx.eng->cands_[0]->decode_limbs_from(ctx.st_work.d_D, ctx.st_work.d_U0, ctx.st_work.d_U1,
                                                                 ctx.eng->d_host_io_, ctx.eng->stream_);
                ctx.eng->copy_slab(ctx.st_blk, ctx.st_work);
                ctx.eng->cache_col(ctx.st_d, ctx.d_F_tmp);
                ctx.eng->mul_cached_on(ctx.st_work, ctx.d_F_tmp, true);
                auto rhs = ctx.eng->cands_[0]->decode_limbs_from(ctx.st_work.d_D, ctx.st_work.d_U0, ctx.st_work.d_U1,
                                                                 ctx.eng->d_host_io_, ctx.eng->stream_);
                double chk_err = ctx.eng->read_max_err_all();
                if (chk_err > peak_max_err) peak_max_err = chk_err;
                if (chk_err >= opt.err_threshold) { perform_fft_upshift(chk_err); return 1; }
                if (lhs != rhs) ok = false;
            }
            if (ok && r_tail > 0) {
                ctx.eng->copy_slab(ctx.st_blk, ctx.st_work);
                for (uint64_t s = 0; s < r_tail; ++s) ctx.eng->step_direct_on(ctx.st_work, true);
                auto ref_tail = ctx.eng->cands_[0]->decode_limbs_from(ctx.st_work.d_D, ctx.st_work.d_U0, ctx.st_work.d_U1,
                                                                      ctx.eng->d_host_io_, ctx.eng->stream_);
                auto cur_tail = ctx.eng->cands_[0]->decode_limbs(ctx.eng->d_host_io_, ctx.eng->stream_);
                double chk_err = ctx.eng->read_max_err_all();
                if (chk_err > peak_max_err) peak_max_err = chk_err;
                if (chk_err >= opt.err_threshold) { perform_fft_upshift(chk_err); return 1; }
                if (ref_tail != cur_tail) ok = false;
            }
            if (!ok) {
                perform_gl_rollback();
                return 1;
            }
        }
        // Commit verified snapshot!
        safe_limbs = ctx.eng->cands_[0]->decode_limbs(ctx.eng->d_host_io_, ctx.eng->stream_);
        safe_sq = done_sq;
        safe_cap_i = cap_i;
        safe_pts_bytes = pts_bytes_for(safe_cap_i);
        consec_err_trips = 0;
        reset_gl_from_active();
        return 0;
    };

    auto run_squares = [&](uint64_t cnt) {
        int duty = opt.duty_percent;
        while (cnt > 0) {
            auto bt0 = (duty < 100) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            uint64_t step = (duty < 100) ? std::min<uint64_t>(cnt, 64) : cnt;
            ctx.eng->square_n(step, true);
            done_sq += step;
            cnt -= step;
            if (duty < 100) {
                CK(cudaStreamSynchronize(ctx.eng->stream_));
                throttle_after_batch(bt0);
            }
        }
    };

    auto wall_t0 = std::chrono::steady_clock::now();
    try {
        start_emit_worker();
        if (!hooks.quiet) {
            std::cout << "prps-fp64: N=" << k << "*2^" << n << "-1, L=" << sh.L
                      << " (W=" << sh.W() << "xH=" << sh.H << ", B=" << ctx.eng->shp_.B
                      << "), gerbicz=" << (gl_enabled ? (std::to_string(gl_L) + "x" + std::to_string(gl_M)) : "off")
                      << ", err_thresh=" << std::fixed << std::setprecision(2) << opt.err_threshold << "\n";
            if (has_resumed)
                std::cout << "checkpoint: resumed path=" << opt.ckpt_path << ", processed_bits=" << done_sq << "/" << total_bits << "\n";
            else if (!opt.ckpt_path.empty())
                std::cout << "checkpoint: fresh path=" << opt.ckpt_path << ", every_bits=" << opt.ckpt_every_bits << "\n";
            std::cout << "prps-chain: start=a^k, squarings=" << chain_bits << ", witness=" << witness
                      << (proof_count ? (", proof_points=" + std::to_string(proof_count + 1)) : "") << "\n" << std::flush;
        }
        if (g_stop_requested != 0) {
            save_checkpoint_verified();
            stop_emit_worker();
            throw GprpsInterrupted("interrupted before starting squarings");
        }
        if (!has_resumed && want_points) {
            while (cap_i < capture_pos.size() && capture_pos[cap_i] == 0) {
                emit_point(0, cap_i); ++cap_i;
            }
            safe_cap_i = cap_i;
            safe_pts_bytes = pts_bytes_for(safe_cap_i);
        }

        auto chain_t0 = std::chrono::steady_clock::now();
        uint64_t report_step = std::max<uint64_t>(1, chain_bits / 20);
        uint64_t next_report = done_sq + report_step;
        uint64_t ckpt_step = opt.ckpt_every_bits;
        uint64_t next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
        uint64_t early_probe = std::min<uint64_t>(chain_bits, done_sq + 256);

        bool final_verified = false;
        while (done_sq < chain_bits || !final_verified) {
            if (done_sq == chain_bits) {
                if (verify_and_commit() != 0) {
                    next_report = done_sq + report_step;
                    next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    early_probe = std::min<uint64_t>(chain_bits, done_sq + 256);
                    continue;
                }
                final_verified = true;
                break;
            }
            uint64_t gl_next_step = (gl_enabled && t_base + (gl_j + 1) * gl_L <= chain_bits)
                                    ? (t_base + (gl_j + 1) * gl_L) : UINT64_MAX;
            uint64_t target = chain_bits;
            if (cap_i < capture_pos.size() && capture_pos[cap_i] > done_sq)
                target = std::min(target, capture_pos[cap_i]);
            if (gl_next_step > done_sq) target = std::min(target, gl_next_step);
            if (!opt.ckpt_path.empty() && next_ckpt > done_sq) target = std::min(target, next_ckpt);
            if (next_report > done_sq) target = std::min(target, next_report);
            if (early_probe > done_sq) target = std::min(target, early_probe);
            if (!fault_injected && hooks.inject_gl_fault_at_step > done_sq)
                target = std::min(target, hooks.inject_gl_fault_at_step);

            run_squares(target - done_sq);

            // Selftest Gerbicz fault injection (silent integer-preserving bit-flip so max_err stays tiny!)
            if (!fault_injected && hooks.inject_gl_fault_at_step > 0 && done_sq == hooks.inject_gl_fault_at_step) {
                fault_injected = true;
                auto bad = ctx.eng->cands_[0]->decode_limbs(ctx.eng->d_host_io_, ctx.eng->stream_);
                bad[0] ^= 1ull;
                ctx.eng->cands_[0]->encode_limbs_into(bad, ctx.eng->d_host_io_, ctx.eng->stream_,
                                                      ctx.eng->d_D_slab_, ctx.eng->d_U0_slab_, ctx.eng->d_U1_slab_, false);
            }

            while (cap_i < capture_pos.size() && capture_pos[cap_i] == done_sq) {
                emit_point(done_sq, cap_i); ++cap_i;
            }

            // Early roundoff probe (catches under-sized L within ~256 squarings!)
            if (done_sq == early_probe) {
                early_probe = UINT64_MAX;
                double e = ctx.eng->read_max_err_all();
                if (e > peak_max_err) peak_max_err = e;
                if (e >= opt.err_threshold) {
                    perform_fft_upshift(e);
                    next_report = done_sq + report_step;
                    next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    early_probe = std::min<uint64_t>(chain_bits, done_sq + 256);
                    continue;
                }
            }

            // Gerbicz-Li block boundary (invariant: d = prod_{i=0}^{gl_j-1} x_{t_base + i*L}, x_blk = x_{t_base + gl_j*L})
            if (gl_enabled && done_sq == gl_next_step) {
                if (d_is_one) {
                    ctx.eng->copy_slab(ctx.st_blk, ctx.st_d);
                    d_is_one = false;
                } else {
                    ctx.eng->cache_col(ctx.st_blk, ctx.d_F_tmp);
                    ctx.eng->mul_cached_on(ctx.st_d, ctx.d_F_tmp, true);
                }
                ctx.eng->copy_slab(ctx.eng->active_slab(), ctx.st_blk);
                ++gl_j;
                if (gl_j >= gl_M || done_sq + gl_L > chain_bits) {
                    if (verify_and_commit() != 0) {
                        next_report = done_sq + report_step;
                        next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                        early_probe = std::min<uint64_t>(chain_bits, done_sq + 256);
                        continue;
                    }
                }
            }

            if (g_stop_requested != 0) {
                verify_and_commit();
                save_checkpoint_verified();
                stop_emit_worker();
                throw GprpsInterrupted("interrupted at verified bit " + std::to_string(safe_sq));
            }

            if (done_sq >= next_report || done_sq == chain_bits) {
                double e = ctx.eng->read_max_err_all();
                if (e > peak_max_err) peak_max_err = e;
                if (e >= opt.err_threshold) {
                    perform_fft_upshift(e);
                    next_report = done_sq + report_step;
                    next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    early_probe = std::min<uint64_t>(chain_bits, done_sq + 256);
                    continue;
                }
                if (!hooks.quiet) {
                    double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - chain_t0).count();
                    double pct = 100.0 * (double)done_sq / (double)chain_bits;
                    double eta = (done_sq > 0) ? elap * (double)(chain_bits - done_sq) / (double)done_sq : 0.0;
                    std::cout << "progress: [" << render_bar(pct) << "] " << std::fixed << std::setprecision(2) << pct
                              << "%, bits=" << done_sq << "/" << chain_bits
                              << ", elapsed_s=" << std::setprecision(1) << elap
                              << ", eta_s=" << eta
                              << ", max_err=" << std::setprecision(4) << peak_max_err << "\n" << std::flush;
                }
                next_report = done_sq + report_step;
            }

            if (!opt.ckpt_path.empty() && done_sq >= next_ckpt && done_sq < chain_bits) {
                if (verify_and_commit() != 0) {
                    next_report = done_sq + report_step;
                    next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
                    continue;
                }
                save_checkpoint_verified();
                next_ckpt = done_sq + (ckpt_step ? ckpt_step : chain_bits);
            }
        }

        CK(cudaStreamSynchronize(ctx.eng->stream_));
        flush_emit_worker();
        stop_emit_worker();
        if (points_out.is_open()) {
            points_out.close();
            if (!points_out) throw std::runtime_error("PRPS_POINTS: close failed");
        }
    } catch (...) {
        stop_emit_worker();
        throw;
    }

    auto x_n_limbs = safe_limbs;

    // 4. GPU-RESIDENT k<=4 SHAMIR MULTI-EXP CERTIFICATE COMPRESSION (PRPS_CERT / PRPS_PROOFNOTES)
    if (want_cert) {
        auto comp_t0 = std::chrono::steady_clock::now();
        int pc_depth = 0; while ((1 << pc_depth) < proof_count) ++pc_depth;
        if ((1 << pc_depth) != proof_count) throw std::runtime_error("PRPS_COUNT must be power of two");
        uint32_t cert_fp = riesel_cert_fp(k, n);

        // If neither dig_ram nor canon_ram has points (e.g. resumed from disk), reload PRPS_POINTS file
        if (!use_dig_ram && !use_canon_ram) {
            std::ifstream pin(points_path, std::ios::binary);
            if (!pin) throw std::runtime_error("PRPS_CERT: cannot reopen " + points_path);
            char pm[8]; uint32_t ph[2] = {}; uint64_t pr = 0;
            if (!pin.read(pm, 8) || !pin.read(reinterpret_cast<char*>(ph), 8) || !pin.read(reinterpret_cast<char*>(&pr), 8) ||
                std::memcmp(pm, "PRPSPTS1", 8) != 0 || (int)ph[0] != proof_count + 1)
                throw std::runtime_error("PRPS_CERT: invalid points dump header");
            int pg = __builtin_ctzll(pr);
            int pcc = (int)ph[1];
            pts_canon_ram.resize((size_t)(proof_count + 1));
            std::vector<uint32_t> row((size_t)pcc);
            for (int t = 0; t <= proof_count; ++t) {
                uint32_t pos = 0;
                if (!pin.read(reinterpret_cast<char*>(&pos), 4) ||
                    !pin.read(reinterpret_cast<char*>(row.data()), (std::streamsize)pcc * 4))
                    throw std::runtime_error("PRPS_CERT: truncated points dump");
                pts_canon_ram[(size_t)t] = base2g_to_u64(row.data(), (size_t)pcc, pg, nlimbs);
            }
            p0_u32_limbs = u64_to_u32_limbs(pts_canon_ram[0]);
            pn_u32_limbs = u64_to_u32_limbs(pts_canon_ram[(size_t)proof_count]);
            use_canon_ram = true;
        }
        if (p0_u32_limbs.empty()) {
            if (use_canon_ram) p0_u32_limbs = u64_to_u32_limbs(pts_canon_ram[0]);
            else p0_u32_limbs = u64_to_u32_limbs(ctx.eng->cands_[0]->dig_i32_to_limbs(pts_dig_flat.data()));
        }
        if (pn_u32_limbs.empty()) pn_u32_limbs = u64_to_u32_limbs(x_n_limbs);

        std::vector<std::vector<uint32_t>> D_limbs((size_t)pc_depth);
        std::vector<uint32_t> xl;

        for (int pass = 0; pass < 3; ++pass) {
            auto& eng = *ctx.eng;
            cudaStream_t st = eng.stream_;
            eng.reset_max_err();

            size_t free_vram = 0, tot_vram = 0;
            cudaMemGetInfo(&free_vram, &tot_vram);
            size_t f_bytes = eng.slab_F_bytes();
            size_t s_bytes = eng.slab_D_bytes() + 2 * eng.slab_U_bytes();
            int k_max = (free_vram > (f_bytes + s_bytes) * 18 + (256ull << 20)) ? 4 : 3;
            int num_slots = (1 << k_max) - 1;

            DevStateSlab d_dv = eng.alloc_slab(), d_Y = eng.alloc_slab(), d_X = eng.alloc_slab();
            std::vector<DevStateSlab> d_tree((size_t)pc_depth), d_D((size_t)pc_depth), d_comb((size_t)num_slots);
            std::vector<cpx*> d_tabF((size_t)num_slots, nullptr);
            std::vector<cudaGraph_t> g_muls((size_t)num_slots, nullptr);
            std::vector<cudaGraphExec_t> e_muls((size_t)num_slots, nullptr);
            for (int i = 0; i < pc_depth; ++i) { d_tree[i] = eng.alloc_slab(); d_D[i] = eng.alloc_slab(); }
            for (int s = 0; s < num_slots; ++s) {
                d_comb[s] = eng.alloc_slab();
                CK(cudaMalloc(&d_tabF[s], f_bytes));
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                eng.mul_cached_on(eng.active_slab(), d_tabF[s], true);
                CK(cudaStreamEndCapture(st, &g_muls[s]));
                CK(cudaGraphInstantiate(&e_muls[s], g_muls[s], nullptr, nullptr, 0));
            }

            auto cleanup_cert_gpu = [&]() {
                for (int s = 0; s < num_slots; ++s) {
                    if (e_muls[s]) cudaGraphExecDestroy(e_muls[s]);
                    if (g_muls[s]) cudaGraphDestroy(g_muls[s]);
                    if (d_tabF[s]) cudaFree(d_tabF[s]);
                    eng.free_slab(d_comb[s]);
                }
                for (int i = 0; i < pc_depth; ++i) { eng.free_slab(d_tree[i]); eng.free_slab(d_D[i]); }
                eng.free_slab(d_X); eng.free_slab(d_Y); eng.free_slab(d_dv);
            };

            try {
                auto do_sq_n = [&](int cnt) { eng.square_n((uint64_t)cnt, true); };
                auto do_mul_slot = [&](int slot) { CK(cudaGraphLaunch(e_muls[(size_t)slot], st)); };
                auto cache_into = [&](const DevStateSlab& src, int slot) { eng.cache_col(src, d_tabF[(size_t)slot]); };
                auto load_pt = [&](int pt_idx, const DevStateSlab& dst) {
                    if (use_dig_ram) {
                        eng.cands_[0]->encode_dig_into(pts_dig_flat.data() + (size_t)pt_idx * (size_t)sh.L,
                                                       eng.d_host_io_, st, dst.d_D, dst.d_U0, dst.d_U1);
                    } else {
                        eng.cands_[0]->encode_limbs_into(pts_canon_ram[(size_t)pt_idx],
                                                         eng.d_host_io_, st, dst.d_D, dst.d_U0, dst.d_U1, false);
                    }
                };
                auto mul_into = [&](const DevStateSlab& A, const DevStateSlab& B) {
                    cache_into(A, 0);
                    eng.copy_slab(B, eng.active_slab());
                    do_mul_slot(0);
                    eng.copy_slab(eng.active_slab(), B);
                };
                auto powmod_w3 = [&](const DevStateSlab& reg, uint64_t e, int extra_sq = 0) {
                    cache_into(reg, 0); // x^1 -> slot 0
                    eng.copy_slab(reg, eng.active_slab());
                    do_sq_n(1); cache_into(eng.active_slab(), 4); // x^2 -> slot 4
                    eng.copy_slab(reg, eng.active_slab());
                    do_mul_slot(4); cache_into(eng.active_slab(), 1); // x^3 -> slot 1
                    do_mul_slot(4); cache_into(eng.active_slab(), 2); // x^5 -> slot 2
                    do_mul_slot(4); cache_into(eng.active_slab(), 3); // x^7 -> slot 3
                    int bit = 63; while (bit > 0 && ((e >> bit) & 1ull) == 0) --bit;
                    eng.copy_slab(reg, eng.active_slab());
                    --bit;
                    while (bit >= 0) {
                        if (((e >> bit) & 1ull) == 0) {
                            int z = 1; while (bit - z >= 0 && ((e >> (bit - z)) & 1ull) == 0) ++z;
                            do_sq_n(z); bit -= z;
                        } else {
                            int wl = 1; uint64_t wv = 1ull;
                            if (bit >= 2 && ((e >> (bit - 2)) & 1ull)) { wl = 3; wv = (e >> (bit - 2)) & 7ull; }
                            else if (bit >= 1 && ((e >> (bit - 1)) & 1ull)) { wl = 2; wv = (e >> (bit - 1)) & 3ull; }
                            do_sq_n(wl); do_mul_slot((int)(wv >> 1)); bit -= wl;
                        }
                    }
                    if (extra_sq > 0) do_sq_n(extra_sq);
                    eng.copy_slab(eng.active_slab(), reg);
                };
                auto shamir_mul_into = [&](const DevStateSlab* bases, const uint64_t* exps, int nb, const DevStateSlab& acc) {
                    int ncomb = (1 << nb) - 1;
                    for (int m = 1; m <= ncomb; ++m) {
                        int lsb = m & -m;
                        int bi = __builtin_ctz(lsb);
                        int prev = m ^ lsb;
                        if (prev == 0) {
                            eng.copy_slab(bases[bi], d_comb[(size_t)(m - 1)]);
                            cache_into(d_comb[(size_t)(m - 1)], m - 1);
                        } else {
                            eng.copy_slab(d_comb[(size_t)(prev - 1)], eng.active_slab());
                            do_mul_slot(lsb - 1);
                            eng.copy_slab(eng.active_slab(), d_comb[(size_t)(m - 1)]);
                            cache_into(d_comb[(size_t)(m - 1)], m - 1);
                        }
                    }
                    uint64_t any_e = 0; for (int r = 0; r < nb; ++r) any_e |= exps[r];
                    int top = 63; while (top > 0 && ((any_e >> top) & 1ull) == 0) --top;
                    int top_m = 0; for (int r = 0; r < nb; ++r) if ((exps[r] >> top) & 1ull) top_m |= (1 << r);
                    eng.copy_slab(d_comb[(size_t)(top_m - 1)], eng.active_slab());
                    for (int bit = top - 1; bit >= 0; --bit) {
                        do_sq_n(1);
                        int mm = 0; for (int r = 0; r < nb; ++r) if ((exps[r] >> bit) & 1ull) mm |= (1 << r);
                        if (mm != 0) do_mul_slot(mm - 1);
                    }
                    cache_into(acc, 0);
                    do_mul_slot(0);
                    eng.copy_slab(eng.active_slab(), acc);
                };

                D_limbs.assign((size_t)pc_depth, {});
                std::vector<uint64_t> hval((size_t)pc_depth, 0);
                load_pt(proof_count, d_Y);
                for (int i = 0; i < pc_depth; ++i) {
                    if (i == 0) {
                        load_pt(proof_count / 2, d_dv);
                    } else {
                        for (int j = 0; j < (1 << i); ++j) {
                            int pidx = (1 + j * 2) << (pc_depth - i - 1);
                            load_pt(pidx, d_dv);
                            int tz = 0; while (tz < i && ((j >> tz) & 1) != 0) ++tz;
                            int done_k = 0;
                            while (done_k < tz) {
                                int rem = tz - done_k;
                                if (rem == 1) {
                                    int lv = i - (done_k + 1);
                                    powmod_w3(d_tree[(size_t)lv], hval[(size_t)lv]);
                                    mul_into(d_tree[(size_t)lv], d_dv);
                                    done_k += 1;
                                } else {
                                    int nb = std::min(rem, k_max);
                                    DevStateSlab bs[4]; uint64_t es[4];
                                    for (int r = 0; r < nb; ++r) {
                                        int lv = i - (done_k + 1 + r);
                                        bs[r] = d_tree[(size_t)lv]; es[r] = hval[(size_t)lv];
                                    }
                                    shamir_mul_into(bs, es, nb, d_dv);
                                    done_k += nb;
                                }
                            }
                            if (tz < i) eng.copy_slab(d_dv, d_tree[(size_t)(i - tz - 1)]);
                        }
                    }
                    eng.copy_slab(d_dv, d_D[(size_t)i]);
                    auto yl_u64 = eng.cands_[0]->decode_limbs_from(d_Y.d_D, d_Y.d_U0, d_Y.d_U1, eng.d_host_io_, st);
                    auto dl_u64 = eng.cands_[0]->decode_limbs_from(d_dv.d_D, d_dv.d_U0, d_dv.d_U1, eng.d_host_io_, st);
                    auto yl = u64_to_u32_limbs(yl_u64);
                    D_limbs[(size_t)i] = u64_to_u32_limbs(dl_u64);
                    hval[(size_t)i] = prps_make_prime(prps_hash_giants(cert_fp, yl, D_limbs[(size_t)i]));
                    powmod_w3(d_dv, hval[(size_t)i]);
                    mul_into(d_dv, d_Y);
                    if (!hooks.quiet) std::cout << "prps-cert: level " << i << "/" << (pc_depth - 1) << " done\n" << std::flush;
                }
                load_pt(0, d_X);
                for (int i = 0; i < pc_depth; ++i) {
                    uint64_t mi = n >> i;
                    powmod_w3(d_X, hval[(size_t)i], (mi & 1ull) ? 1 : 0);
                    mul_into(d_D[(size_t)i], d_X);
                }
                double cerr = eng.read_max_err_all();
                if (cerr > peak_max_err) peak_max_err = cerr;
                if (cerr >= opt.err_threshold) {
                    cleanup_cert_gpu();
                    Shape nxt{};
                    if (!next_larger_shape(sh, k, n, nxt))
                        throw std::runtime_error("PRPS_CERT roundoff exceeded threshold at max valid L");
                    if (use_dig_ram) {
                        pts_canon_ram.resize((size_t)(proof_count + 1));
                        for (int t = 0; t <= proof_count; ++t)
                            pts_canon_ram[(size_t)t] = ctx.eng->cands_[0]->dig_i32_to_limbs(pts_dig_flat.data() + (size_t)t * (size_t)sh.L);
                        pts_dig_flat.clear(); use_dig_ram = false; use_canon_ram = true;
                    }
                    sh = nxt; ++fft_upshifts;
                    ctx.init(sh, opt.force_B, k, n, false, false);
                    continue;
                }
                auto X_u64 = eng.cands_[0]->decode_limbs_from(d_X.d_D, d_X.d_U0, d_X.d_U1, eng.d_host_io_, st);
                xl = u64_to_u32_limbs(X_u64);
                cleanup_cert_gpu();
                break;
            } catch (...) {
                cleanup_cert_gpu();
                throw;
            }
        }
        double ct = std::chrono::duration<double>(std::chrono::steady_clock::now() - comp_t0).count();
        write_cert_and_proofnotes_files(cert_path, notes_dir, cert_fp, witness, n, proof_count, pc_depth,
                                        xl, p0_u32_limbs, pn_u32_limbs, D_limbs, ct);
    }

    // 5. Final Fermat residue = x_n * a^{-2} mod N + Cleanup Checkpoints
    bool raw_one = (x_n_limbs[0] == 1ull);
    for (size_t i = 1; i < nlimbs; ++i) if (x_n_limbs[i]) raw_one = false;
    bool is_prp = false;
    auto r = host_riesel_fermat_reduce(x_n_limbs, witness, k, n, Nlimbs, is_prp);
    uint64_t cs0 = limbs_mod_u64(r, 1000000007ull), cs1 = limbs_mod_u64(r, 1000000009ull);
    auto done_t = std::chrono::steady_clock::now();
    double exp_sec = std::chrono::duration<double>(done_t - wall_t0).count();
    double tot_sec = std::chrono::duration<double>(done_t - complete_t0).count();

    if (!opt.ckpt_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(opt.ckpt_path, ec);
        std::filesystem::remove(opt.ckpt_path + ".points", ec);
    }
    if (!hooks.quiet) {
        print_prps_check_result(k, n, witness, total_bits, done_sq, exp_sec, tot_sec, raw_one,
                                cs0, cs1, is_prp, r[0], peak_max_err, sh.L,
                                gl_enabled ? "gerbicz-li-PASS" : "not-requested");
    }
    return {is_prp, r[0], cs0, cs1, peak_max_err, sh.L, gl_rollbacks, fft_upshifts};
}


// ============================================================================
// PHASE 3 (--plan-batch, BATCH GPU SHAMIR PROOF COMPRESSION,
//          HETEROGENEOUS LOCKSTEP BATCH RUNNER --batch-check),
// BENCH CLI (--bench-square / --bench-mul), SELFTEST (--selftest), & MAIN
// ============================================================================

struct BatchJobSpec {
    uint64_t k = 0, n = 0, witness = 3;
    std::string proof_dir;
};

struct BatchTestHooks {
    bool quiet = false;
    uint64_t stop_after_lockstep_sq = 0; // selftest hook: simulate SIGINT at lockstep_sq >= value
};

static uint32_t try_select_shape_L(uint64_t k, uint64_t n, uint32_t force_L = 0, int force_H = 0) {
    double bits_tot = (double)n + std::log2((double)k);
    for (const auto& s : kShapes) {
        if (force_L != 0) {
            if (s.L == force_L && (force_H == 0 || s.H == force_H)) return s.L;
        } else {
            if (is_pareto_dominated_shape(s.L)) continue;
            if (gpu_shape_valid_for(k, n, s) && bits_tot / (double)s.L <= safe_bpw(s.L, k)) return s.L;
        }
    }
    return 0;
}

struct BatchPlanInfo {
    uint64_t k = 0, n = 0;
    Shape sh{};
    int recommended_K = 1;
    int auto_B = 0;
    uint64_t min_n_same_L = 0;
    uint64_t max_n_same_L = 0;
    size_t est_vram_mib = 0;
    std::string gpu_name;
    int sm_count = 80;
    size_t total_vram_mib = 12288;
};

static BatchPlanInfo compute_batch_plan(uint64_t k, uint64_t n) {
    const RuntimeOptions& opt = rt_opts();
    BatchPlanInfo info;
    info.k = k; info.n = n;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        info.gpu_name = prop.name;
        info.sm_count = prop.multiProcessorCount;
        info.total_vram_mib = (size_t)(prop.totalGlobalMem >> 20);
    } else {
        info.gpu_name = "unknown";
        (void)cudaGetLastError();
    }

    if (!can_use_gpu_for(k, n) && opt.force_L == 0) {
        info.sh = {0, 0, 0, 0};
        info.recommended_K = 1;
        info.auto_B = 0;
        info.min_n_same_L = 1;
        info.max_n_same_L = n;
        return info;
    }

    Shape sh = select_shape(k, n, opt.force_L, opt.force_H);
    info.sh = sh;

    // Exact [min_n_same_L, max_n_same_L] via binary search on identical select_shape logic
    if (opt.force_L != 0) {
        info.min_n_same_L = 1;
        info.max_n_same_L = 25000000ull;
    } else {
        uint64_t lo = 1, hi = n;
        while (lo < hi) {
            uint64_t mid = lo + (hi - lo) / 2;
            if (try_select_shape_L(k, mid, 0, opt.force_H) == sh.L) hi = mid;
            else lo = mid + 1;
        }
        info.min_n_same_L = lo;

        lo = n; hi = 25000000ull;
        while (lo < hi) {
            uint64_t mid = lo + (hi - lo + 1) / 2;
            if (try_select_shape_L(k, mid, 0, opt.force_H) == sh.L) lo = mid;
            else hi = mid - 1;
        }
        info.max_n_same_L = lo;
    }

    // Calibrated K* for V100 12GB (empirically swept across all 26 shapes 8K..1024K on Tesla V100-PCIE-12GB:
    // SM-wave aligned for 0 tail wave, true peak throughput, avoids H=512 K=32/B=8 cliff)
    // Scaled gracefully by VRAM & SM count for other GPUs.
    int K_rec = 32;
    if (sh.L <= 65536)       K_rec = 40; // 8K..64K (H=64): 40*12=480 blks, +5.9%..+8.5% faster than K=32
    else if (sh.L <= 163840) K_rec = 32; // 80K..160K (H=256): 32*15=480 blks (6.0 waves), #1 fastest on 80K/112K/160K (12.73 us/sq)
    else if (sh.L <= 229376) K_rec = 40; // 192K..224K (H=512): 40*6=240 blks (3.0 waves), #1 fastest (15.31 / 20.31 us/sq)
    else if (sh.L <= 262144) K_rec = 32; // 256K: 32*15=480 blks (6.0 waves), #1 fastest (23.68 us/sq)
    else if (sh.L <= 524288) K_rec = 40; // 320K..512K (H=512): 40*6=240 blks (3.0 waves), +1.7%..+3.6% faster than K=24 (avoids K=32 cliff)
    else if (sh.L <= 786432) K_rec = 24; // 576K..768K (H=512): 24*10=240 blks (3.0 waves), +2.5%..+3.0% faster than K=16
    else                     K_rec = 16; // 1024K (H=1024): 16*15=240 blks (3.0 waves), +5.9% faster than K=12 (88.46 us/sq)

    if (info.sm_count > 0 && info.sm_count < 60) {
        K_rec = std::max(8, (K_rec * info.sm_count + 79) / 80);
    }

    // Enforce safe GPU VRAM ceiling (48*K*L slabs + U-slabs + 512 MiB overhead <= 80% of total VRAM)
    size_t vram_budget_bytes = (size_t)((double)info.total_vram_mib * 0.80) << 20;
    auto est_bytes = [&](int K_try) -> size_t {
        int B_try = (opt.force_B > 0) ? opt.force_B : auto_batch_B(sh, K_try);
        if (B_try <= 0) B_try = std::min(sh.H / 2, std::max(1, info.sm_count));
        size_t slab_bytes = 48ull * (size_t)K_try * (size_t)sh.L;
        size_t u_bytes = 5ull * 32ull * (size_t)K_try * (size_t)B_try * (size_t)sh.W();
        size_t pin_bytes = 16ull * (size_t)sh.L * sizeof(double);
        return slab_bytes + u_bytes + pin_bytes + (512ull << 20);
    };
    while (K_rec > 1 && est_bytes(K_rec) > vram_budget_bytes) --K_rec;

    info.recommended_K = K_rec;
    info.auto_B = (opt.force_B > 0) ? opt.force_B : auto_batch_B(sh, K_rec);
    info.est_vram_mib = (est_bytes(K_rec) + (1ull << 20) - 1) >> 20;
    return info;
}

static void run_plan_batch(uint64_t k, uint64_t n) {
    auto info = compute_batch_plan(k, n);
    auto json_esc = [](const std::string& s) {
        std::string out;
        for (char ch : s) {
            if (ch == '"' || ch == '\\') out.push_back('\\');
            out.push_back(ch);
        }
        return out;
    };
    std::cout << "{\"k\":" << info.k
              << ",\"n\":" << info.n
              << ",\"L\":" << info.sh.L
              << ",\"W\":" << info.sh.W()
              << ",\"H\":" << info.sh.H
              << ",\"Rw\":" << info.sh.Rw
              << ",\"Mw\":" << info.sh.Mw
              << ",\"recommended_K\":" << info.recommended_K
              << ",\"auto_B\":" << info.auto_B
              << ",\"min_n_same_L\":" << info.min_n_same_L
              << ",\"max_n_same_L\":" << info.max_n_same_L
              << ",\"est_vram_mib\":" << info.est_vram_mib
              << ",\"gpu_name\":\"" << json_esc(info.gpu_name) << "\""
              << ",\"sm_count\":" << info.sm_count
              << ",\"total_vram_mib\":" << info.total_vram_mib
              << "}\n" << std::flush;
}

// Reusable GPU-resident k<=4 Shamir + 3-bit sliding-window proof compressor (byte-identical to single-slot & prst)
struct ProofCompressResult {
    uint32_t cert_fp = 0;
    uint64_t cert_res64 = 0;
    double compress_sec = 0.0;
    double peak_err = 0.0;
    uint32_t final_L = 0;
    int fft_upshifts = 0;
};

static ProofCompressResult compress_points_file_gpu(
    uint64_t k, uint64_t n, uint64_t witness,
    Shape init_sh, double err_threshold, int proof_count,
    const std::string& points_path,
    const std::string& cert_path,
    const std::string& notes_dir,
    bool quiet,
    std::mutex* graph_capture_mtx = nullptr,
    std::mutex* stdout_mtx = nullptr)
{
    auto comp_t0 = std::chrono::steady_clock::now();
    int pc_depth = 0; while ((1 << pc_depth) < proof_count) ++pc_depth;
    if ((1 << pc_depth) != proof_count) throw std::runtime_error("proof_count must be power of two");

    auto Nlimbs = make_riesel_Nlimbs(k, n);
    size_t nlimbs = Nlimbs.size();
    uint32_t cert_fp = riesel_cert_fp(k, n);

    std::vector<std::vector<uint64_t>> pts_canon_ram((size_t)(proof_count + 1));
    {
        std::ifstream pin(points_path, std::ios::binary);
        if (!pin) throw std::runtime_error("batch PRPS_CERT: cannot open " + points_path);
        char pm[8]; uint32_t ph[2] = {}; uint64_t pr = 0;
        if (!pin.read(pm, 8) || !pin.read(reinterpret_cast<char*>(ph), 8) || !pin.read(reinterpret_cast<char*>(&pr), 8) ||
            std::memcmp(pm, "PRPSPTS1", 8) != 0 || (int)ph[0] != proof_count + 1 || pr < 2 || (pr & (pr - 1)) != 0)
            throw std::runtime_error("batch PRPS_CERT: invalid points dump header in " + points_path);
        int pg = __builtin_ctzll(pr);
        int pcc = (int)ph[1];
        std::vector<uint32_t> row((size_t)pcc);
        for (int t = 0; t <= proof_count; ++t) {
            uint32_t pos = 0;
            if (!pin.read(reinterpret_cast<char*>(&pos), 4) ||
                !pin.read(reinterpret_cast<char*>(row.data()), (std::streamsize)pcc * 4))
                throw std::runtime_error("batch PRPS_CERT: truncated points dump in " + points_path);
            pts_canon_ram[(size_t)t] = base2g_to_u64(row.data(), (size_t)pcc, pg, nlimbs);
        }
    }
    auto p0_u32_limbs = u64_to_u32_limbs(pts_canon_ram[0]);
    auto pn_u32_limbs = u64_to_u32_limbs(pts_canon_ram[(size_t)proof_count]);

    Shape sh = init_sh;
    ProofCompressResult res;
    res.cert_fp = cert_fp;
    res.final_L = sh.L;

    std::vector<std::vector<uint32_t>> D_limbs((size_t)pc_depth);
    std::vector<uint32_t> xl;

    for (int pass = 0; pass < 3; ++pass) {
        BatchEngine eng(sh, 0, {{k, n}});
        {
            std::unique_lock<std::mutex> lk;
            if (graph_capture_mtx) lk = std::unique_lock<std::mutex>(*graph_capture_mtx);
            eng.build_graphs(true);
        }
        cudaStream_t st = eng.stream_;
        eng.reset_max_err();

        size_t free_vram = 0, tot_vram = 0;
        cudaMemGetInfo(&free_vram, &tot_vram);
        size_t f_bytes = eng.slab_F_bytes();
        size_t s_bytes = eng.slab_D_bytes() + 2 * eng.slab_U_bytes();
        int k_max = (free_vram > (f_bytes + s_bytes) * 18 + (256ull << 20)) ? 4 : 3;
        int num_slots = (1 << k_max) - 1;

        double* h_pin_io = nullptr;
        cudaEvent_t ev_h2d = nullptr;
        CK(cudaHostAlloc(&h_pin_io, (size_t)sh.L * sizeof(double), cudaHostAllocDefault));
        CK(cudaEventCreateWithFlags(&ev_h2d, prps_event_flags()));
        bool h2d_pending = false;

        DevStateSlab d_dv = eng.alloc_slab(), d_Y = eng.alloc_slab(), d_X = eng.alloc_slab();
        std::vector<DevStateSlab> d_tree((size_t)pc_depth), d_D((size_t)pc_depth), d_comb((size_t)num_slots);
        std::vector<cpx*> d_tabF((size_t)num_slots, nullptr);
        std::vector<cudaGraph_t> g_muls((size_t)num_slots, nullptr);
        std::vector<cudaGraphExec_t> e_muls((size_t)num_slots, nullptr);
        for (int i = 0; i < pc_depth; ++i) { d_tree[i] = eng.alloc_slab(); d_D[i] = eng.alloc_slab(); }
        for (int s = 0; s < num_slots; ++s) {
            d_comb[s] = eng.alloc_slab();
            CK(cudaMalloc(&d_tabF[s], f_bytes));
            std::unique_lock<std::mutex> lk;
            if (graph_capture_mtx) lk = std::unique_lock<std::mutex>(*graph_capture_mtx);
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            eng.mul_cached_on(eng.active_slab(), d_tabF[s], true);
            CK(cudaStreamEndCapture(st, &g_muls[s]));
            CK(cudaGraphInstantiate(&e_muls[s], g_muls[s], nullptr, nullptr, 0));
        }

        auto cleanup_cert_gpu = [&]() {
            if (h2d_pending) { (void)cudaEventSynchronize(ev_h2d); h2d_pending = false; }
            if (ev_h2d) { cudaEventDestroy(ev_h2d); ev_h2d = nullptr; }
            if (h_pin_io) { cudaFreeHost(h_pin_io); h_pin_io = nullptr; }
            for (int s = 0; s < num_slots; ++s) {
                if (e_muls[s]) cudaGraphExecDestroy(e_muls[s]);
                if (g_muls[s]) cudaGraphDestroy(g_muls[s]);
                if (d_tabF[s]) cudaFree(d_tabF[s]);
                eng.free_slab(d_comb[s]);
            }
            for (int i = 0; i < pc_depth; ++i) { eng.free_slab(d_tree[i]); eng.free_slab(d_D[i]); }
            eng.free_slab(d_X); eng.free_slab(d_Y); eng.free_slab(d_dv);
        };

        try {
            auto do_sq_n = [&](int cnt) { eng.square_n((uint64_t)cnt, true); };
            auto do_mul_slot = [&](int slot) { CK(cudaGraphLaunch(e_muls[(size_t)slot], st)); };
            auto cache_into = [&](const DevStateSlab& src, int slot) { eng.cache_col(src, d_tabF[(size_t)slot]); };
            std::vector<int64_t> dig_tmp;
            auto load_pt = [&](int pt_idx, const DevStateSlab& dst) {
                eng.cands_[0]->limbs_to_balanced_dig(pts_canon_ram[(size_t)pt_idx], dig_tmp);
                if (h2d_pending) { CK(cudaEventSynchronize(ev_h2d)); h2d_pending = false; }
                for (uint32_t j = 0; j < sh.L; ++j) h_pin_io[j] = (double)dig_tmp[j];
                CK(cudaMemcpyAsync(eng.d_host_io_, h_pin_io, (size_t)sh.L * sizeof(double), cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev_h2d, st));
                h2d_pending = true;
                eng.shp_.launch_encode(eng.d_host_io_, dst.d_D, eng.cands_[0]->meta_, st);
                size_t ubytes = (size_t)eng.shp_.B * eng.shp_.sh.W() * sizeof(cpx);
                CK(cudaMemsetAsync(dst.d_U0, 0, ubytes, st));
                CK(cudaMemsetAsync(dst.d_U1, 0, ubytes, st));
            };
            auto mul_into = [&](const DevStateSlab& A, const DevStateSlab& B) {
                cache_into(A, 0);
                eng.copy_slab(B, eng.active_slab());
                do_mul_slot(0);
                eng.copy_slab(eng.active_slab(), B);
            };
            auto powmod_w3 = [&](const DevStateSlab& reg, uint64_t e, int extra_sq = 0) {
                cache_into(reg, 0); // x^1 -> slot 0
                eng.copy_slab(reg, eng.active_slab());
                do_sq_n(1); cache_into(eng.active_slab(), 4); // x^2 -> slot 4
                eng.copy_slab(reg, eng.active_slab());
                do_mul_slot(4); cache_into(eng.active_slab(), 1); // x^3 -> slot 1
                do_mul_slot(4); cache_into(eng.active_slab(), 2); // x^5 -> slot 2
                do_mul_slot(4); cache_into(eng.active_slab(), 3); // x^7 -> slot 3
                int bit = 63; while (bit > 0 && ((e >> bit) & 1ull) == 0) --bit;
                eng.copy_slab(reg, eng.active_slab());
                --bit;
                while (bit >= 0) {
                    if (((e >> bit) & 1ull) == 0) {
                        int z = 1; while (bit - z >= 0 && ((e >> (bit - z)) & 1ull) == 0) ++z;
                        do_sq_n(z); bit -= z;
                    } else {
                        int wl = 1; uint64_t wv = 1ull;
                        if (bit >= 2 && ((e >> (bit - 2)) & 1ull)) { wl = 3; wv = (e >> (bit - 2)) & 7ull; }
                        else if (bit >= 1 && ((e >> (bit - 1)) & 1ull)) { wl = 2; wv = (e >> (bit - 1)) & 3ull; }
                        do_sq_n(wl); do_mul_slot((int)(wv >> 1)); bit -= wl;
                    }
                }
                if (extra_sq > 0) do_sq_n(extra_sq);
                eng.copy_slab(eng.active_slab(), reg);
            };
            auto shamir_mul_into = [&](const DevStateSlab* bases, const uint64_t* exps, int nb, const DevStateSlab& acc) {
                int ncomb = (1 << nb) - 1;
                for (int m = 1; m <= ncomb; ++m) {
                    int lsb = m & -m;
                    int bi = __builtin_ctz(lsb);
                    int prev = m ^ lsb;
                    if (prev == 0) {
                        eng.copy_slab(bases[bi], d_comb[(size_t)(m - 1)]);
                        cache_into(d_comb[(size_t)(m - 1)], m - 1);
                    } else {
                        eng.copy_slab(d_comb[(size_t)(prev - 1)], eng.active_slab());
                        do_mul_slot(lsb - 1);
                        eng.copy_slab(eng.active_slab(), d_comb[(size_t)(m - 1)]);
                        cache_into(d_comb[(size_t)(m - 1)], m - 1);
                    }
                }
                uint64_t any_e = 0; for (int r = 0; r < nb; ++r) any_e |= exps[r];
                int top = 63; while (top > 0 && ((any_e >> top) & 1ull) == 0) --top;
                int top_m = 0; for (int r = 0; r < nb; ++r) if ((exps[r] >> top) & 1ull) top_m |= (1 << r);
                eng.copy_slab(d_comb[(size_t)(top_m - 1)], eng.active_slab());
                for (int bit = top - 1; bit >= 0; --bit) {
                    do_sq_n(1);
                    int mm = 0; for (int r = 0; r < nb; ++r) if ((exps[r] >> bit) & 1ull) mm |= (1 << r);
                    if (mm != 0) do_mul_slot(mm - 1);
                }
                cache_into(acc, 0);
                do_mul_slot(0);
                eng.copy_slab(eng.active_slab(), acc);
            };

            D_limbs.assign((size_t)pc_depth, {});
            std::vector<uint64_t> hval((size_t)pc_depth, 0);
            load_pt(proof_count, d_Y);
            for (int i = 0; i < pc_depth; ++i) {
                if (i == 0) {
                    load_pt(proof_count / 2, d_dv);
                } else {
                    for (int j = 0; j < (1 << i); ++j) {
                        int pidx = (1 + j * 2) << (pc_depth - i - 1);
                        load_pt(pidx, d_dv);
                        int tz = 0; while (tz < i && ((j >> tz) & 1) != 0) ++tz;
                        int done_k = 0;
                        while (done_k < tz) {
                            int rem = tz - done_k;
                            if (rem == 1) {
                                int lv = i - (done_k + 1);
                                powmod_w3(d_tree[(size_t)lv], hval[(size_t)lv]);
                                mul_into(d_tree[(size_t)lv], d_dv);
                                done_k += 1;
                            } else {
                                int nb = std::min(rem, k_max);
                                DevStateSlab bs[4]; uint64_t es[4];
                                for (int r = 0; r < nb; ++r) {
                                    int lv = i - (done_k + 1 + r);
                                    bs[r] = d_tree[(size_t)lv]; es[r] = hval[(size_t)lv];
                                }
                                shamir_mul_into(bs, es, nb, d_dv);
                                done_k += nb;
                            }
                        }
                        if (tz < i) eng.copy_slab(d_dv, d_tree[(size_t)(i - tz - 1)]);
                    }
                }
                eng.copy_slab(d_dv, d_D[(size_t)i]);
                auto yl_u64 = eng.cands_[0]->decode_limbs_from(d_Y.d_D, d_Y.d_U0, d_Y.d_U1, eng.d_host_io_, st);
                auto dl_u64 = eng.cands_[0]->decode_limbs_from(d_dv.d_D, d_dv.d_U0, d_dv.d_U1, eng.d_host_io_, st);
                auto yl = u64_to_u32_limbs(yl_u64);
                D_limbs[(size_t)i] = u64_to_u32_limbs(dl_u64);
                hval[(size_t)i] = prps_make_prime(prps_hash_giants(cert_fp, yl, D_limbs[(size_t)i]));
                powmod_w3(d_dv, hval[(size_t)i]);
                mul_into(d_dv, d_Y);
            }
            load_pt(0, d_X);
            for (int i = 0; i < pc_depth; ++i) {
                uint64_t mi = n >> i;
                powmod_w3(d_X, hval[(size_t)i], (mi & 1ull) ? 1 : 0);
                mul_into(d_D[(size_t)i], d_X);
            }
            double cerr = eng.read_max_err_all();
            if (cerr > res.peak_err) res.peak_err = cerr;
            if (cerr >= err_threshold) {
                cleanup_cert_gpu();
                Shape nxt{};
                if (!next_larger_shape(sh, k, n, nxt))
                    throw std::runtime_error("batch PRPS_CERT roundoff exceeded threshold at max valid L");
                sh = nxt;
                res.final_L = sh.L;
                ++res.fft_upshifts;
                continue;
            }
            auto X_u64 = eng.cands_[0]->decode_limbs_from(d_X.d_D, d_X.d_U0, d_X.d_U1, eng.d_host_io_, st);
            res.cert_res64 = X_u64.empty() ? 0ull : X_u64[0];
            xl = u64_to_u32_limbs(X_u64);
            cleanup_cert_gpu();
            break;
        } catch (...) {
            cleanup_cert_gpu();
            throw;
        }
    }
    res.compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - comp_t0).count();
    write_cert_and_proofnotes_files(cert_path, notes_dir, cert_fp, witness, n, proof_count, pc_depth,
                                    xl, p0_u32_limbs, pn_u32_limbs, D_limbs, res.compress_sec, quiet, stdout_mtx);
    return res;
}

static std::vector<BatchJobSpec> parse_batch_spec(const std::string& arg) {
    std::vector<BatchJobSpec> jobs;
    auto push_line = [&](std::string line) {
        size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream iss(line);
        std::string expr; uint64_t w = 3; std::string pdir;
        if (!(iss >> expr)) return;
        if (iss >> w) {
            std::getline(iss >> std::ws, pdir);
            while (!pdir.empty() && std::isspace((unsigned char)pdir.back())) pdir.pop_back();
        }
        auto e = parse_gprps_expression(expr);
        if (e.b != 2 || e.c != -1)
            throw std::runtime_error("PRPS-FP64 batch supports Riesel k*2^n-1 only: " + expr);
        if (w < 2) throw std::runtime_error("witness must be >= 2");
        jobs.push_back({e.k, e.n, w, pdir});
    };
    if (!arg.empty() && arg[0] == '@') {
        std::ifstream f(arg.substr(1));
        if (!f) throw std::runtime_error("cannot open batch list file: " + arg.substr(1));
        std::string line;
        while (std::getline(f, line)) push_line(line);
    } else {
        std::stringstream ss(arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) push_line(tok);
    }
    if (jobs.empty()) throw std::runtime_error("empty batch candidate list");
    return jobs;
}

static std::vector<CheckResult> run_batch_check(const std::vector<BatchJobSpec>& input_jobs, BatchTestHooks hooks = {}) {
    install_signal_handlers();
    const RuntimeOptions& opt = rt_opts();
    const bool quiet = hooks.quiet;
    if (opt.ckpt_configured && opt.ckpt_path.empty())
        throw std::runtime_error("--checkpoint-every-bits/--resume-checkpoint requires --checkpoint");

    std::vector<Fp64BatchSlotCkpt> slots;
    uint32_t resumed_L = 0;
    bool has_resumed = false;

    if (opt.resume_ckpt) {
        Fp64BatchCheckpoint bc = read_batch_checkpoint(opt.ckpt_path);
        slots = std::move(bc.slots);
        resumed_L = bc.fft_L;
        has_resumed = true;
        if (!input_jobs.empty()) {
            if (input_jobs.size() != slots.size())
                throw std::runtime_error("batch checkpoint slot count does not match --batch-check list");
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].k != input_jobs[i].k || slots[i].n != input_jobs[i].n || slots[i].witness != input_jobs[i].witness)
                    throw std::runtime_error("batch checkpoint slot " + std::to_string(i) + " mismatch");
            }
        }
    } else {
        if (input_jobs.empty()) throw std::runtime_error("--batch-check requires expressions or --resume-checkpoint");
        slots.resize(input_jobs.size());
        for (size_t i = 0; i < input_jobs.size(); ++i) {
            auto& s = slots[i];
            s.k = input_jobs[i].k; s.b = 2; s.n = input_jobs[i].n; s.c = -1;
            s.witness = input_jobs[i].witness;
            s.total_bits = riesel_bitlen_Nm1(s.k, s.n);
            s.done_sq = 0; s.status = 0;
        }
    }

    int K = (int)slots.size();

    // ---- Per-slot Proof Configuration & Companion .points Resume ----
    struct ResumedPtsInfo {
        bool valid = false;
        uint64_t sc = 0, sb = 0;
        int pg = 24, pcc = 0;
        std::string pts_path;
    };
    std::vector<ResumedPtsInfo> resumed_pts(K);
    int resumed_proof_count = 0;
    bool has_resumed_pts_comp = false;
    if (has_resumed && !opt.ckpt_path.empty()) {
        std::ifstream cin((opt.ckpt_path + ".points").c_str());
        if (cin) {
            std::string magic; int k_file = 0, pc_file = 0;
            if ((cin >> magic >> k_file >> pc_file) && magic == "PRPSBPTS1" && k_file == K && pc_file >= 2) {
                std::string dummy; std::getline(cin, dummy);
                bool all_parsed = true;
                for (int i = 0; i < K; ++i) {
                    int idx = -1, pg = 24, pcc = 0; uint64_t sc = 0, sb = 0;
                    if (!(cin >> idx >> sc >> sb >> pg >> pcc) || idx != i) { all_parsed = false; break; }
                    std::getline(cin, dummy);
                    std::string ppath;
                    if (!std::getline(cin, ppath)) { all_parsed = false; break; }
                    while (!ppath.empty() && (ppath.back() == '\r' || ppath.back() == '\n')) ppath.pop_back();
                    if (!ppath.empty() && ppath != "-") {
                        resumed_pts[i] = {true, sc, sb, pg, pcc, ppath};
                    }
                }
                if (all_parsed) {
                    resumed_proof_count = pc_file;
                    has_resumed_pts_comp = true;
                }
            }
        }
    }

    std::vector<std::string> slot_proof_dir(K), slot_pts_path(K), slot_cert_path(K), slot_notes_dir(K);
    bool want_batch_proof = false;
    for (int i = 0; i < K; ++i) {
        if (!input_jobs.empty() && !input_jobs[i].proof_dir.empty()) {
            slot_proof_dir[i] = input_jobs[i].proof_dir;
        } else if (!opt.batch_proof_dir.empty()) {
            std::string root = opt.batch_proof_dir;
            while (!root.empty() && (root.back() == '/' || root.back() == '\\')) root.pop_back();
            slot_proof_dir[i] = root + "/slot" + std::to_string(i) + "_k" + std::to_string(slots[i].k) + "_n" + std::to_string(slots[i].n);
        } else if (has_resumed_pts_comp && resumed_pts[i].valid) {
            slot_proof_dir[i] = std::filesystem::path(resumed_pts[i].pts_path).parent_path().string();
        }
        if (!slot_proof_dir[i].empty()) {
            while (!slot_proof_dir[i].empty() && (slot_proof_dir[i].back() == '/' || slot_proof_dir[i].back() == '\\'))
                slot_proof_dir[i].pop_back();
            slot_pts_path[i]  = slot_proof_dir[i] + "/pts.bin";
            slot_cert_path[i] = slot_proof_dir[i] + "/prst_" + std::to_string(slots[i].n) + ".cert";
            slot_notes_dir[i] = slot_proof_dir[i] + "/notes";
            want_batch_proof = true;
        }
    }

    int proof_count = 0;
    if (want_batch_proof) {
        if (opt.batch_proof_count > 0) proof_count = opt.batch_proof_count;
        else if (has_resumed_pts_comp && resumed_proof_count > 0) proof_count = resumed_proof_count;
        else proof_count = read_env_int_bounded("PRPS_COUNT", 512, 2, 65536);
        if (proof_count < 2 || (proof_count & (proof_count - 1)) != 0)
            throw std::runtime_error("--batch-proof-count must be a power of two in [2, 65536]");
        if (has_resumed && (!has_resumed_pts_comp || resumed_proof_count != proof_count))
            throw std::runtime_error("batch resume with proofs requires matching " + opt.ckpt_path + ".points companion");
    }

    std::vector<std::pair<uint64_t, uint64_t>> kn_list;
    std::vector<std::vector<uint64_t>> Nlimbs_all(K);
    std::vector<std::vector<uint64_t>> safe_limbs(K);
    std::vector<uint64_t> safe_done(K, 0);
    for (int i = 0; i < K; ++i) {
        kn_list.push_back({slots[i].k, slots[i].n});
        Nlimbs_all[i] = make_riesel_Nlimbs(slots[i].k, slots[i].n);
        if (slots[i].status == 0) {
            if (has_resumed) {
                safe_limbs[i] = u32_to_u64_limbs(slots[i].limbs, Nlimbs_all[i].size());
            } else {
                safe_limbs[i] = host_riesel_pow_base_k(slots[i].witness, slots[i].k, slots[i].n, Nlimbs_all[i]);
            }
        } else {
            safe_limbs[i].assign(Nlimbs_all[i].size(), 0ull);
            safe_limbs[i][0] = 1ull;
        }
        safe_done[i] = slots[i].done_sq;
    }

    // Per-slot points stream state
    std::vector<std::vector<uint64_t>> capture_pos(K);
    std::vector<int> pts_g(K, 24), pts_canon_cnt(K, 0);
    std::vector<uint64_t> pts_radix(K, 1ull << 24);
    std::vector<size_t> cap_i(K, 0), safe_cap_i(K, 0);
    std::vector<uint64_t> safe_pts_bytes(K, 0);
    std::vector<std::ofstream> pts_out(K);
    std::vector<std::vector<char>> pts_io_buf(K);

    auto pts_bytes_for = [&](int i, size_t cnt) -> uint64_t {
        return 24ull + (uint64_t)cnt * (4ull + 4ull * (uint64_t)pts_canon_cnt[i]);
    };

    if (want_batch_proof) {
        for (int i = 0; i < K; ++i) {
            if (slot_proof_dir[i].empty()) continue;
            std::error_code ec;
            std::filesystem::create_directories(slot_notes_dir[i], ec);
            capture_pos[i] = prps_calc_points(slots[i].n, proof_count);
            pts_g[i] = 24;
            pts_radix[i] = 1ull << 24;
            pts_canon_cnt[i] = (int)((slots[i].n + 64 + 23) / 24) + 1;
            pts_io_buf[i].resize(256u << 10);
            pts_out[i].rdbuf()->pubsetbuf(pts_io_buf[i].data(), (std::streamsize)pts_io_buf[i].size());

            if (has_resumed) {
                if (!resumed_pts[i].valid || resumed_pts[i].pts_path != slot_pts_path[i])
                    throw std::runtime_error("batch resume points mismatch for slot " + std::to_string(i));
                std::ifstream pchk(slot_pts_path[i], std::ios::binary);
                char pm[8] = {}; uint32_t ph[2] = {}; uint64_t pr = 0;
                if (!pchk.read(pm, 8) || !pchk.read(reinterpret_cast<char*>(ph), 8) || !pchk.read(reinterpret_cast<char*>(&pr), 8) ||
                    std::memcmp(pm, "PRPSPTS1", 8) != 0 || (int)ph[0] != proof_count + 1 ||
                    pr != (1ull << resumed_pts[i].pg) || (int)ph[1] != resumed_pts[i].pcc)
                    throw std::runtime_error("batch resume invalid pts.bin header for slot " + std::to_string(i));
                pchk.close();
                pts_g[i] = resumed_pts[i].pg;
                pts_radix[i] = 1ull << pts_g[i];
                pts_canon_cnt[i] = resumed_pts[i].pcc;
                cap_i[i] = safe_cap_i[i] = (size_t)resumed_pts[i].sc;
                safe_pts_bytes[i] = resumed_pts[i].sb;
                std::filesystem::resize_file(slot_pts_path[i], safe_pts_bytes[i], ec);
                if (ec) throw std::runtime_error("batch resume truncate failed: " + ec.message());
                if (slots[i].status == 0 || cap_i[i] < capture_pos[i].size()) {
                    pts_out[i].open(slot_pts_path[i], std::ios::binary | std::ios::app);
                    if (!pts_out[i]) throw std::runtime_error("batch resume cannot reopen " + slot_pts_path[i]);
                }
            } else {
                pts_out[i].open(slot_pts_path[i], std::ios::binary | std::ios::trunc);
                if (!pts_out[i]) throw std::runtime_error("batch PRPS_POINTS cannot open " + slot_pts_path[i]);
                const char pmagic[8] = {'P','R','P','S','P','T','S','1'};
                uint32_t hdr[2] = {(uint32_t)(proof_count + 1), (uint32_t)pts_canon_cnt[i]};
                pts_out[i].write(pmagic, 8);
                pts_out[i].write(reinterpret_cast<const char*>(hdr), 8);
                pts_out[i].write(reinterpret_cast<const char*>(&pts_radix[i]), 8);
                // Emit pos == 0 directly from exact canonical a^k mod N (bit-exact & zero GPU round-trip)
                std::vector<uint32_t> tmp((size_t)pts_canon_cnt[i], 0u);
                while (cap_i[i] < capture_pos[i].size() && capture_pos[i][cap_i[i]] == 0) {
                    uint32_t pos0 = 0;
                    u64_to_base2g(safe_limbs[i], pts_g[i], pts_canon_cnt[i], tmp.data());
                    pts_out[i].write(reinterpret_cast<const char*>(&pos0), 4);
                    pts_out[i].write(reinterpret_cast<const char*>(tmp.data()), (std::streamsize)pts_canon_cnt[i] * 4);
                    ++cap_i[i];
                }
                safe_cap_i[i] = cap_i[i];
                safe_pts_bytes[i] = pts_bytes_for(i, safe_cap_i[i]);
            }
        }
    }

    uint32_t init_fL = opt.force_L ? opt.force_L : resumed_L;
    Shape sh = select_shape_for_batch(kn_list, init_fL, opt.force_H);
    uint64_t max_rem = 0;
    for (int i = 0; i < K; ++i) if (slots[i].status == 0) max_rem = std::max(max_rem, slots[i].n - slots[i].done_sq);
    bool gl_enabled = !opt.disable_gerbicz && (max_rem >= 200);
    uint64_t gl_L = opt.gerbicz_L ? opt.gerbicz_L : (max_rem >= 2000000 ? 2000 : (max_rem >= 200000 ? 1000 : 250));
    uint64_t gl_M = opt.gerbicz_M ? opt.gerbicz_M : (max_rem >= 200000 ? 200 : 100);
    if (gl_enabled && gl_L > max_rem) gl_L = std::max<uint64_t>(1, max_rem / 4);

    struct BatchGpuCtx {
        std::unique_ptr<BatchEngine> eng;
        DevStateSlab st_base{}, st_blk{}, st_d{}, st_work{};
        cpx* d_F_tmp = nullptr;
        int n_pin = 0;
        std::vector<double*> d_io_slot;
        std::vector<double*> pin_buf;
        std::vector<cudaEvent_t> pin_ev;
        void init(Shape s, int fB, const std::vector<std::pair<uint64_t,uint64_t>>& kn, bool gl, bool wp) {
            destroy();
            eng = std::make_unique<BatchEngine>(s, fB, kn);
            eng->build_graphs(true);
            if (gl) {
                st_base = eng->alloc_slab(); st_blk = eng->alloc_slab();
                st_d = eng->alloc_slab(); st_work = eng->alloc_slab();
                CK(cudaMalloc(&d_F_tmp, eng->slab_F_bytes()));
            }
            if (wp) {
                int max_pins = (s.L <= 262144) ? 16 : 8;
                n_pin = std::min<int>(std::max<int>(2, (int)kn.size()), max_pins);
                d_io_slot.assign((size_t)n_pin, nullptr);
                pin_buf.assign((size_t)n_pin, nullptr);
                pin_ev.assign((size_t)n_pin, nullptr);
                for (int p = 0; p < n_pin; ++p) {
                    CK(cudaMalloc(&d_io_slot[p], (size_t)s.L * sizeof(double)));
                    CK(cudaHostAlloc(&pin_buf[p], (size_t)s.L * sizeof(double), cudaHostAllocDefault));
                    CK(cudaEventCreateWithFlags(&pin_ev[p], prps_event_flags()));
                }
            }
        }
        void destroy() {
            for (int p = 0; p < n_pin; ++p) {
                if (pin_ev[p]) { cudaEventDestroy(pin_ev[p]); pin_ev[p] = nullptr; }
                if (pin_buf[p]) { cudaFreeHost(pin_buf[p]); pin_buf[p] = nullptr; }
                if (d_io_slot[p]) { cudaFree(d_io_slot[p]); d_io_slot[p] = nullptr; }
            }
            d_io_slot.clear(); pin_buf.clear(); pin_ev.clear(); n_pin = 0;
            if (d_F_tmp) { cudaFree(d_F_tmp); d_F_tmp = nullptr; }
            if (eng) {
                eng->free_slab(st_work); eng->free_slab(st_d);
                eng->free_slab(st_blk);  eng->free_slab(st_base);
                eng.reset();
            }
        }
        ~BatchGpuCtx() { destroy(); }
    } bctx;

    auto upload_all_safe = [&]() {
        for (int i = 0; i < K; ++i)
            bctx.eng->cands_[i]->encode_limbs(safe_limbs[i], bctx.eng->d_host_io_, bctx.eng->stream_);
    };

    // ---- Sharded Multi-Thread Async Pinned D2H Proof Emit Pool ----
    // Slot i is always handled by worker (i % num_emit) -> strict per-slot FIFO write ordering, zero lock contention!
    struct BatchEmitTask { int pin_idx; int slot_idx; uint32_t pos; size_t cidx; };
    const int num_emit = want_batch_proof ? std::min<int>(4, std::max<int>(1, K)) : 0;
    std::mutex pin_mtx;
    std::condition_variable pin_cv;
    std::vector<int> free_pins;
    int emit_in_flight = 0;
    std::exception_ptr emit_err = nullptr;
    struct EmitShard {
        std::mutex mtx;
        std::condition_variable cv;
        std::vector<BatchEmitTask> q;
        bool stop = false;
        std::thread thr;
    };
    std::vector<std::unique_ptr<EmitShard>> emit_shards;
    for (int w = 0; w < num_emit; ++w) emit_shards.push_back(std::make_unique<EmitShard>());

    auto start_emit_workers = [&]() {
        if (!want_batch_proof || bctx.n_pin <= 0) return;
        {
            std::lock_guard<std::mutex> lk(pin_mtx);
            free_pins.clear();
            for (int p = bctx.n_pin - 1; p >= 0; --p) free_pins.push_back(p);
            emit_in_flight = 0;
            emit_err = nullptr;
        }
        for (int w = 0; w < num_emit; ++w) {
            auto* shd = emit_shards[w].get();
            shd->q.clear(); shd->stop = false;
            shd->thr = std::thread([&, shd]() {
                std::vector<uint32_t> canon_tmp;
                for (;;) {
                    BatchEmitTask tk{};
                    {
                        std::unique_lock<std::mutex> lk(shd->mtx);
                        shd->cv.wait(lk, [&]() { return !shd->q.empty() || shd->stop; });
                        if (shd->q.empty() && shd->stop) break;
                        tk = shd->q.front(); shd->q.erase(shd->q.begin());
                    }
                    try {
                        cudaError_t ce = cudaEventSynchronize(bctx.pin_ev[tk.pin_idx]);
                        if (ce != cudaSuccess)
                            throw std::runtime_error(std::string("batch emit sync: ") + cudaGetErrorString(ce));
                        auto* cand = bctx.eng->cands_[tk.slot_idx];
                        auto limbs = cand->raw_double_to_limbs(bctx.pin_buf[tk.pin_idx]);
                        int pcc = pts_canon_cnt[tk.slot_idx];
                        if ((int)canon_tmp.size() < pcc) canon_tmp.resize((size_t)pcc);
                        u64_to_base2g(limbs, pts_g[tk.slot_idx], pcc, canon_tmp.data());
                        pts_out[tk.slot_idx].write(reinterpret_cast<const char*>(&tk.pos), 4);
                        pts_out[tk.slot_idx].write(reinterpret_cast<const char*>(canon_tmp.data()), (std::streamsize)pcc * 4);
                        if (!pts_out[tk.slot_idx])
                            throw std::runtime_error("batch pts write failed for slot " + std::to_string(tk.slot_idx));
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(pin_mtx);
                        if (!emit_err) emit_err = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(pin_mtx);
                        free_pins.push_back(tk.pin_idx);
                        --emit_in_flight;
                    }
                    pin_cv.notify_all();
                }
            });
        }
    };
    auto flush_emit_workers = [&]() {
        if (!want_batch_proof) return;
        std::unique_lock<std::mutex> lk(pin_mtx);
        pin_cv.wait(lk, [&]() { return emit_in_flight == 0; });
        if (emit_err) std::rethrow_exception(emit_err);
    };
    auto stop_emit_workers = [&]() noexcept {
        for (int w = 0; w < num_emit; ++w) {
            auto* shd = emit_shards[w].get();
            if (shd->thr.joinable()) {
                { std::lock_guard<std::mutex> lk(shd->mtx); shd->stop = true; }
                shd->cv.notify_all();
                shd->thr.join();
            }
        }
    };
    auto emit_batch_point = [&](int slot_idx, uint64_t pos, size_t cidx) {
        if (!want_batch_proof || slot_proof_dir[slot_idx].empty()) return;
        int pin_idx = -1;
        {
            std::unique_lock<std::mutex> lk(pin_mtx);
            pin_cv.wait(lk, [&]() { return !free_pins.empty() || emit_err != nullptr; });
            if (emit_err) std::rethrow_exception(emit_err);
            pin_idx = free_pins.back(); free_pins.pop_back();
            ++emit_in_flight;
        }
        auto* cand = bctx.eng->cands_[slot_idx];
        bctx.eng->shp_.launch_decode(cand->d_D_, cand->d_U0_, cand->d_U1_, cand->meta_, bctx.d_io_slot[pin_idx], bctx.eng->stream_);
        CK(cudaMemcpyAsync(bctx.pin_buf[pin_idx], bctx.d_io_slot[pin_idx], (size_t)sh.L * sizeof(double), cudaMemcpyDeviceToHost, bctx.eng->stream_));
        CK(cudaEventRecord(bctx.pin_ev[pin_idx], bctx.eng->stream_));
        auto* shd = emit_shards[slot_idx % num_emit].get();
        { std::lock_guard<std::mutex> lk(shd->mtx); shd->q.push_back({pin_idx, slot_idx, (uint32_t)pos, cidx}); }
        shd->cv.notify_one();
    };

    auto truncate_batch_points_to_safe = [&]() {
        if (!want_batch_proof) return;
        flush_emit_workers();
        for (int i = 0; i < K; ++i) {
            if (slot_proof_dir[i].empty()) continue;
            if (pts_out[i].is_open()) {
                pts_out[i].flush();
                pts_out[i].close();
            }
            std::error_code ec;
            std::filesystem::resize_file(slot_pts_path[i], safe_pts_bytes[i], ec);
            if (ec) throw std::runtime_error("batch rollback: cannot truncate points file: " + ec.message());
            if (slots[i].status == 0 || safe_cap_i[i] < capture_pos[i].size()) {
                pts_out[i].clear();
                pts_out[i].open(slot_pts_path[i], std::ios::binary | std::ios::app);
                if (!pts_out[i]) throw std::runtime_error("batch rollback: cannot reopen points file");
            }
            cap_i[i] = safe_cap_i[i];
        }
    };

    auto save_batch_ckpt = [&]() {
        if (opt.ckpt_path.empty()) return;
        flush_emit_workers();
        if (want_batch_proof) {
            for (int i = 0; i < K; ++i) {
                if (pts_out[i].is_open()) {
                    pts_out[i].flush();
                    if (!pts_out[i]) throw std::runtime_error("batch ckpt: pts flush failed for slot " + std::to_string(i));
                }
            }
        }
        Fp64BatchCheckpoint bc;
        bc.fft_L = sh.L; bc.flags = 0;
        bc.slots = slots;
        for (int i = 0; i < K; ++i) {
            bc.slots[i].done_sq = safe_done[i];
            if (bc.slots[i].status == 0) bc.slots[i].limbs = u64_to_u32_limbs(safe_limbs[i]);
            else bc.slots[i].limbs.clear();
        }
        write_batch_checkpoint(opt.ckpt_path, bc);
        if (want_batch_proof) {
            std::string comp_path = opt.ckpt_path + ".points";
            atomic_write_file(comp_path, [&](std::ostream& o) {
                o << "PRPSBPTS1 " << K << " " << proof_count << "\n";
                for (int i = 0; i < K; ++i) {
                    o << i << " " << (uint64_t)safe_cap_i[i] << " " << safe_pts_bytes[i]
                      << " " << pts_g[i] << " " << pts_canon_cnt[i] << "\n";
                    o << (slot_pts_path[i].empty() ? "-" : slot_pts_path[i]) << "\n";
                }
            });
        }
    };

    int gl_rollbacks = 0, fft_upshifts = 0;
    double peak_err = 0.0;
    std::vector<double> slot_peak_err(K, 0.0);
    auto wall_t0 = std::chrono::steady_clock::now();

    uint64_t lockstep_sq = 0, t_base = 0, gl_j = 0;
    bool d_is_one = true;
    auto reset_gl = [&]() {
        t_base = lockstep_sq; gl_j = 0; d_is_one = true;
        if (gl_enabled) {
            bctx.eng->copy_slab(bctx.eng->active_slab(), bctx.st_base);
            bctx.eng->copy_slab(bctx.eng->active_slab(), bctx.st_blk);
        }
    };

    auto read_active_max_err = [&]() -> double {
        auto v = bctx.eng->read_all_max_err();
        double mx = 0.0;
        for (int i = 0; i < K; ++i) {
            if (slots[i].status != 0) continue;
            if (v[i] > slot_peak_err[i]) slot_peak_err[i] = v[i];
            if (v[i] > mx) mx = v[i];
        }
        if (mx > peak_err) peak_err = mx;
        return mx;
    };

    auto upshift_batch = [&](double obs) {
        Shape nxt{};
        if (!next_larger_shape_batch(sh, kn_list, nxt))
            throw std::runtime_error("batch roundoff max_err >= threshold and no larger valid shape");
        if (!quiet) {
            std::cout << "prps-batch-upshift: max_err=" << std::fixed << std::setprecision(5) << obs
                      << " >= " << opt.err_threshold << "; rolling back to safe checkpoint and upshifting L="
                      << sh.L << " -> " << nxt.L << "\n" << std::flush;
        }
        stop_emit_workers();
        truncate_batch_points_to_safe();
        sh = nxt; ++fft_upshifts;
        bctx.init(sh, opt.force_B, kn_list, gl_enabled, want_batch_proof);
        for (int i = 0; i < K; ++i) if (slots[i].status == 0) slots[i].done_sq = safe_done[i];
        upload_all_safe();
        reset_gl();
        start_emit_workers();
    };

    auto rollback_batch = [&]() {
        ++gl_rollbacks;
        if (gl_rollbacks > 4) throw std::runtime_error("batch Gerbicz-Li failed 5 times");
        if (!quiet) std::cout << "prps-batch-gerbicz: mismatch; rolling back batch (retry " << gl_rollbacks << "/4)\n" << std::flush;
        truncate_batch_points_to_safe();
        for (int i = 0; i < K; ++i) if (slots[i].status == 0) slots[i].done_sq = safe_done[i];
        upload_all_safe();
        reset_gl();
    };

    auto verify_commit_batch = [&]() -> int {
        double ce = read_active_max_err();
        if (ce >= opt.err_threshold) { upshift_batch(ce); return 1; }
        std::vector<std::vector<uint64_t>> decoded_cur(K);
        bool have_decoded_cur = false;
        if (gl_enabled && lockstep_sq > t_base) {
            uint64_t r_tail = lockstep_sq - (t_base + gl_j * gl_L);
            bool all_ok = true;
            if (gl_j > 0) {
                bctx.eng->copy_slab(bctx.st_d, bctx.st_work);
                for (uint64_t s = 0; s < gl_L; ++s) bctx.eng->step_direct_on(bctx.st_work, true);
                bctx.eng->cache_col(bctx.st_base, bctx.d_F_tmp);
                bctx.eng->mul_cached_on(bctx.st_work, bctx.d_F_tmp, true);
                std::vector<std::vector<uint64_t>> lhs_v(K);
                for (int i = 0; i < K; ++i) if (slots[i].status == 0) {
                    lhs_v[i] = bctx.eng->cands_[i]->decode_limbs_from(
                        bctx.st_work.d_D + (size_t)i * bctx.eng->shp_.S.D_stride,
                        bctx.st_work.d_U0 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.st_work.d_U1 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.eng->d_host_io_, bctx.eng->stream_);
                }
                bctx.eng->copy_slab(bctx.st_blk, bctx.st_work);
                bctx.eng->cache_col(bctx.st_d, bctx.d_F_tmp);
                bctx.eng->mul_cached_on(bctx.st_work, bctx.d_F_tmp, true);
                double e2 = read_active_max_err();
                if (e2 >= opt.err_threshold) { upshift_batch(e2); return 1; }
                for (int i = 0; i < K; ++i) if (slots[i].status == 0) {
                    auto rhs = bctx.eng->cands_[i]->decode_limbs_from(
                        bctx.st_work.d_D + (size_t)i * bctx.eng->shp_.S.D_stride,
                        bctx.st_work.d_U0 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.st_work.d_U1 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.eng->d_host_io_, bctx.eng->stream_);
                    if (lhs_v[i] != rhs) { all_ok = false; break; }
                }
            }
            if (all_ok && r_tail > 0) {
                bctx.eng->copy_slab(bctx.st_blk, bctx.st_work);
                for (uint64_t s = 0; s < r_tail; ++s) bctx.eng->step_direct_on(bctx.st_work, true);
                double e2 = read_active_max_err();
                if (e2 >= opt.err_threshold) { upshift_batch(e2); return 1; }
                have_decoded_cur = true;
                for (int i = 0; i < K; ++i) if (slots[i].status == 0) {
                    auto ref = bctx.eng->cands_[i]->decode_limbs_from(
                        bctx.st_work.d_D + (size_t)i * bctx.eng->shp_.S.D_stride,
                        bctx.st_work.d_U0 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.st_work.d_U1 + (size_t)i * bctx.eng->shp_.S.U_stride,
                        bctx.eng->d_host_io_, bctx.eng->stream_);
                    decoded_cur[i] = bctx.eng->cands_[i]->decode_limbs(bctx.eng->d_host_io_, bctx.eng->stream_);
                    if (ref != decoded_cur[i]) { all_ok = false; break; }
                }
            }
            if (!all_ok) { rollback_batch(); return 1; }
        }
        // Commit all active slots + finalize any slot that reached done_sq == n!
        for (int i = 0; i < K; ++i) {
            if (slots[i].status != 0) continue;
            safe_limbs[i] = have_decoded_cur ? std::move(decoded_cur[i])
                                             : bctx.eng->cands_[i]->decode_limbs(bctx.eng->d_host_io_, bctx.eng->stream_);
            safe_done[i] = slots[i].done_sq;
            if (want_batch_proof && !slot_proof_dir[i].empty()) {
                safe_cap_i[i] = cap_i[i];
                safe_pts_bytes[i] = pts_bytes_for(i, safe_cap_i[i]);
            }
            if (slots[i].done_sq == slots[i].n) {
                bool is_prp = false;
                auto r = host_riesel_fermat_reduce(safe_limbs[i], slots[i].witness, slots[i].k, slots[i].n, Nlimbs_all[i], is_prp);
                slots[i].status = is_prp ? 2u : 1u;
                slots[i].res64 = r[0];
                slots[i].checksum0 = limbs_mod_u64(r, 1000000007ull);
                slots[i].checksum1 = limbs_mod_u64(r, 1000000009ull);
                if (!quiet) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
                    bool raw_one = (safe_limbs[i][0] == 1ull);
                    for (size_t w = 1; w < safe_limbs[i].size(); ++w) if (safe_limbs[i][w]) raw_one = false;
                    print_prps_check_result(slots[i].k, slots[i].n, slots[i].witness, slots[i].total_bits,
                                            slots[i].done_sq, sec, sec, raw_one, slots[i].checksum0, slots[i].checksum1,
                                            is_prp, slots[i].res64, slot_peak_err[i], sh.L,
                                            gl_enabled ? "gerbicz-li-PASS" : "not-requested");
                }
            }
        }
        reset_gl();
        return 0;
    };

    if (max_rem > 0) {
        bctx.init(sh, opt.force_B, kn_list, gl_enabled, want_batch_proof);
        upload_all_safe();
        reset_gl();

        if (!quiet) {
            std::cout << "prps-batch: slots=" << K << ", L=" << sh.L
                      << " (W=" << sh.W() << "xH=" << sh.H << ", B=" << bctx.eng->shp_.B
                      << "), gerbicz=" << (gl_enabled ? (std::to_string(gl_L) + "x" + std::to_string(gl_M)) : "off")
                      << (want_batch_proof ? (", proof_count=" + std::to_string(proof_count)) : "")
                      << (has_resumed ? ", resumed=yes" : "") << "\n" << std::flush;
        }

        uint64_t ckpt_step = opt.ckpt_every_bits;
        uint64_t next_ckpt_sq = ckpt_step ? ckpt_step : UINT64_MAX;
        uint64_t early_probe = 256;
        uint64_t report_step = std::max<uint64_t>(1, max_rem / 20);
        uint64_t next_report = report_step;
        auto sq_t0 = std::chrono::steady_clock::now();

        try {
            start_emit_workers();
            for (;;) {
                uint64_t min_rem = UINT64_MAX;
                for (int i = 0; i < K; ++i)
                    if (slots[i].status == 0) min_rem = std::min(min_rem, slots[i].n - slots[i].done_sq);
                if (min_rem == UINT64_MAX) break;

                uint64_t step = min_rem;
                if (want_batch_proof) {
                    for (int i = 0; i < K; ++i) {
                        if (slots[i].status != 0 || slot_proof_dir[i].empty()) continue;
                        if (cap_i[i] < capture_pos[i].size() && capture_pos[i][cap_i[i]] > slots[i].done_sq) {
                            step = std::min(step, capture_pos[i][cap_i[i]] - slots[i].done_sq);
                        }
                    }
                }
                if (gl_enabled) {
                    uint64_t to_gl = (t_base + (gl_j + 1) * gl_L) - lockstep_sq;
                    step = std::min(step, to_gl);
                }
                if (!opt.ckpt_path.empty() && next_ckpt_sq > lockstep_sq)
                    step = std::min(step, next_ckpt_sq - lockstep_sq);
                if (early_probe > lockstep_sq) step = std::min(step, early_probe - lockstep_sq);
                if (next_report > lockstep_sq) step = std::min(step, next_report - lockstep_sq);
                if (hooks.stop_after_lockstep_sq > 0 && hooks.stop_after_lockstep_sq > lockstep_sq)
                    step = std::min(step, hooks.stop_after_lockstep_sq - lockstep_sq);

                int duty = opt.duty_percent;
                uint64_t rem_s = step;
                while (rem_s > 0) {
                    auto bt0 = (duty < 100) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    uint64_t chunk = (duty < 100) ? std::min<uint64_t>(rem_s, 64) : rem_s;
                    bctx.eng->square_n(chunk, true);
                    lockstep_sq += chunk;
                    for (int i = 0; i < K; ++i) if (slots[i].status == 0) slots[i].done_sq += chunk;
                    rem_s -= chunk;
                    if (duty < 100) { CK(cudaStreamSynchronize(bctx.eng->stream_)); throttle_after_batch(bt0); }
                }

                // Queue async proof point D2H for any active slot hitting a capture position!
                if (want_batch_proof) {
                    for (int i = 0; i < K; ++i) {
                        if (slots[i].status != 0 || slot_proof_dir[i].empty()) continue;
                        while (cap_i[i] < capture_pos[i].size() && capture_pos[i][cap_i[i]] == slots[i].done_sq) {
                            emit_batch_point(i, slots[i].done_sq, cap_i[i]);
                            ++cap_i[i];
                        }
                    }
                }

                if (lockstep_sq == early_probe) {
                    early_probe = UINT64_MAX;
                    double e = read_active_max_err();
                    if (e >= opt.err_threshold) { upshift_batch(e); early_probe = lockstep_sq + 256; continue; }
                }

                bool any_hit_end = false;
                for (int i = 0; i < K; ++i) if (slots[i].status == 0 && slots[i].done_sq == slots[i].n) any_hit_end = true;

                if (gl_enabled && lockstep_sq == t_base + (gl_j + 1) * gl_L) {
                    if (d_is_one) { bctx.eng->copy_slab(bctx.st_blk, bctx.st_d); d_is_one = false; }
                    else { bctx.eng->cache_col(bctx.st_blk, bctx.d_F_tmp); bctx.eng->mul_cached_on(bctx.st_d, bctx.d_F_tmp, true); }
                    bctx.eng->copy_slab(bctx.eng->active_slab(), bctx.st_blk);
                    ++gl_j;
                    if (gl_j >= gl_M) { if (verify_commit_batch() != 0) continue; }
                }

                if (any_hit_end) {
                    if (verify_commit_batch() != 0) continue;
                }

                if (hooks.stop_after_lockstep_sq > 0 && lockstep_sq >= hooks.stop_after_lockstep_sq) {
                    g_stop_requested = 1;
                }
                if (g_stop_requested != 0) {
                    verify_commit_batch();
                    save_batch_ckpt();
                    stop_emit_workers();
                    for (int i = 0; i < K; ++i) if (pts_out[i].is_open()) pts_out[i].close();
                    throw GprpsInterrupted("batch interrupted and saved atomically");
                }
                if (!opt.ckpt_path.empty() && lockstep_sq >= next_ckpt_sq) {
                    if (verify_commit_batch() != 0) continue;
                    save_batch_ckpt();
                    next_ckpt_sq = lockstep_sq + ckpt_step;
                }
                if (lockstep_sq >= next_report) {
                    double e = read_active_max_err();
                    if (e >= opt.err_threshold) { upshift_batch(e); continue; }
                    if (!quiet) {
                        double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - sq_t0).count();
                        double pct = std::min(100.0, 100.0 * (double)lockstep_sq / (double)max_rem);
                        double eta = (lockstep_sq > 0 && max_rem > lockstep_sq)
                                     ? elap * (double)(max_rem - lockstep_sq) / (double)lockstep_sq : 0.0;
                        int active_cnt = 0; for (int i = 0; i < K; ++i) if (slots[i].status == 0) ++active_cnt;
                        std::cout << "batch-progress: [" << render_bar(pct) << "] " << std::fixed << std::setprecision(1) << pct
                                  << "%, step=" << lockstep_sq << "/" << max_rem
                                  << ", active=" << active_cnt << "/" << K
                                  << ", elapsed_s=" << elap << ", eta_s=" << eta
                                  << ", max_err=" << std::setprecision(4) << peak_err << "\n" << std::flush;
                    }
                    next_report = lockstep_sq + report_step;
                }
            }

            CK(cudaStreamSynchronize(bctx.eng->stream_));
            flush_emit_workers();
            stop_emit_workers();
        } catch (...) {
            stop_emit_workers();
            for (int i = 0; i < K; ++i) if (pts_out[i].is_open()) pts_out[i].close();
            throw;
        }
        for (int i = 0; i < K; ++i) {
            if (pts_out[i].is_open()) {
                pts_out[i].flush();
                pts_out[i].close();
                if (!pts_out[i]) throw std::runtime_error("batch PRPS_POINTS close failed for slot " + std::to_string(i));
            }
        }
        // Free batch GPU slabs before Shamir proof compression so full 12 GB VRAM is available!
        bctx.destroy();
    } else {
        for (int i = 0; i < K; ++i) if (pts_out[i].is_open()) pts_out[i].close();
    }

    // ---- Post-Batch Per-Slot GPU-Resident k<=4 Shamir Certificate & 22 Proofnotes Generation ----
    std::vector<uint64_t> slot_cert_res64(K, 0);
    std::vector<uint32_t> slot_cert_fp(K, 0);
    double cert_wall_sec = 0.0;
    if (want_batch_proof) {
        auto ct0 = std::chrono::steady_clock::now();
        // Ensure prime table is initialized before concurrent worker threads start
        (void)prps_make_prime(3);
        size_t free_vram = 0, tot_vram = 0;
        cudaMemGetInfo(&free_vram, &tot_vram);
        // Each K=1 k<=4 Shamir thread uses ~420*L bytes VRAM
        size_t per_thr_vram = 460ull * (size_t)sh.L + (128ull << 20);
        int max_by_vram = (free_vram > (512ull << 20)) ? (int)((free_vram - (512ull << 20)) / per_thr_vram) : 1;
        int proof_slots_cnt = 0;
        for (int i = 0; i < K; ++i) if (!slot_proof_dir[i].empty()) ++proof_slots_cnt;
        int cert_threads = std::max(1, std::min({4, proof_slots_cnt, max_by_vram}));

        std::atomic<int> next_slot{0};
        std::mutex graph_mtx, out_mtx, err_mtx;
        std::exception_ptr cert_err = nullptr;

        auto cert_worker = [&]() {
            for (;;) {
                if (g_stop_requested != 0) break;
                int i = next_slot.fetch_add(1);
                if (i >= K) break;
                if (slot_proof_dir[i].empty()) continue;
                try {
                    auto cres = compress_points_file_gpu(
                        slots[i].k, slots[i].n, slots[i].witness,
                        sh, opt.err_threshold, proof_count,
                        slot_pts_path[i], slot_cert_path[i], slot_notes_dir[i],
                        quiet, &graph_mtx, &out_mtx);
                    slot_cert_res64[i] = cres.cert_res64;
                    slot_cert_fp[i] = cres.cert_fp;
                    if (cres.peak_err > slot_peak_err[i]) slot_peak_err[i] = cres.peak_err;
                    if (!opt.keep_batch_points) {
                        std::error_code ec;
                        std::filesystem::remove(slot_pts_path[i], ec);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!cert_err) cert_err = std::current_exception();
                    break;
                }
            }
        };

        if (cert_threads == 1) {
            cert_worker();
        } else {
            std::vector<std::thread> thrs;
            thrs.reserve((size_t)cert_threads);
            for (int t = 0; t < cert_threads; ++t) thrs.emplace_back(cert_worker);
            for (auto& t : thrs) t.join();
        }
        if (cert_err) std::rethrow_exception(cert_err);
        if (g_stop_requested != 0) throw GprpsInterrupted("batch interrupted during proof compression");
        cert_wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ct0).count();
    }

    // Remove checkpoint + .points companion ONLY AFTER all slots & proofs are complete!
    if (!opt.ckpt_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(opt.ckpt_path, ec);
        std::filesystem::remove(opt.ckpt_path + ".points", ec);
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    const char* gl_tag = gl_enabled ? "gerbicz-li-PASS" : "not-requested";

    if (!quiet) {
        for (int i = 0; i < K; ++i) {
            bool has_pf = !slot_proof_dir[i].empty();
            std::cout << "prps-batch-slot: slot=" << i
                      << ", k=" << slots[i].k
                      << ", n=" << slots[i].n
                      << ", witness=" << slots[i].witness
                      << ", res64=" << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << slots[i].res64
                      << std::dec << std::setfill(' ')
                      << ", result=" << (slots[i].status == 2u ? "PRP" : "COMPOSITE")
                      << ", cert_res64=";
            if (has_pf) {
                std::cout << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << slot_cert_res64[i]
                          << std::dec << std::setfill(' ');
            } else {
                std::cout << "none";
            }
            std::cout << ", fingerprint=" << (has_pf ? slot_cert_fp[i] : 0u)
                      << ", max_err=" << std::fixed << std::setprecision(5) << slot_peak_err[i]
                      << ", elapsed=" << std::setprecision(3) << total_wall
                      << ", amortized_sec=" << std::setprecision(3) << (total_wall / (double)K)
                      << ", gerbicz_status=" << gl_tag
                      << ", fft_L=" << sh.L
                      << ", proof_dir=" << (has_pf ? slot_proof_dir[i] : "none")
                      << ", cert_path=" << (has_pf ? slot_cert_path[i] : "none")
                      << ", notes_dir=" << (has_pf ? slot_notes_dir[i] : "none")
                      << "\n";
        }
        std::cout << "prps-batch-summary: slots=" << K
                  << ", fft_L=" << sh.L
                  << ", total_seconds=" << std::fixed << std::setprecision(3) << total_wall
                  << ", sec_per_candidate=" << std::setprecision(3) << (total_wall / (double)K)
                  << ", cert_seconds=" << std::setprecision(3) << cert_wall_sec
                  << ", gerbicz_rollbacks=" << gl_rollbacks
                  << ", fft_upshifts=" << fft_upshifts
                  << "\n" << std::flush;
    }

    std::vector<CheckResult> results(K);
    for (int i = 0; i < K; ++i) {
        double e = std::max(peak_err, slot_peak_err[i]);
        results[i] = {slots[i].status == 2u, slots[i].res64, slots[i].checksum0, slots[i].checksum1,
                      e, sh.L, gl_rollbacks, fft_upshifts};
    }
    return results;
}

static void run_bench_cli(uint64_t k, uint64_t b, uint64_t n, int c, int iters, bool mul_mode) {
    if (b != 2 || c != -1) throw std::runtime_error("PRPS-FP64 supports Riesel k*2^n-1 only (b=2, c=-1)");
    if (iters < 1 || iters > 100000) throw std::runtime_error("iterations must be in [1, 100000]");
    const RuntimeOptions& opt = rt_opts();
    Shape sh = select_shape(k, n, opt.force_L, opt.force_H);
    BatchEngine eng(sh, opt.force_B, {{k, n}});
    eng.init_all(3);
    cpx* d_F = nullptr;
    if (mul_mode) {
        CK(cudaMalloc(&d_F, eng.slab_F_bytes()));
        auto y_limbs = host_riesel_pow_base_k(5, k, n, eng.cands_[0]->Nlimbs_);
        DevStateSlab st_y = eng.alloc_slab();
        eng.cands_[0]->encode_limbs_into(y_limbs, eng.d_host_io_, eng.stream_, st_y.d_D, st_y.d_U0, st_y.d_U1, false);
        eng.cache_col(st_y, d_F);
        CK(cudaStreamSynchronize(eng.stream_));
        eng.free_slab(st_y);
    }
    if (!mul_mode) { eng.build_graphs(true); eng.square_n(64, true); }
    else { for (int i = 0; i < 16; ++i) eng.mul_cached_on(eng.active_slab(), d_F, true); }
    CK(cudaStreamSynchronize(eng.stream_));
    eng.reset_max_err();

    cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0, eng.stream_));
    if (!mul_mode) eng.square_n((uint64_t)iters, true);
    else { for (int i = 0; i < iters; ++i) eng.mul_cached_on(eng.active_slab(), d_F, true); }
    CK(cudaEventRecord(ev1, eng.stream_)); CK(cudaEventSynchronize(ev1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
    double max_err = eng.read_max_err_all();
    double ms_per = (double)ms / (double)iters;
    double us_per = ms_per * 1000.0;
    std::cout << "gprps-full-bench: operation=" << (mul_mode ? "mul-cached" : "square")
              << ", k=" << k << ", b=2, n=" << n << ", c=-1"
              << ", engine=fp64-ibdwt, fft_L=" << sh.L << ", W=" << sh.W() << ", H=" << sh.H << ", B=" << eng.shp_.B
              << ", iterations=" << iters
              << ", total_ms_per_square=" << std::fixed << std::setprecision(6) << ms_per
              << ", us_per_op=" << std::setprecision(2) << us_per
              << ", projected_seconds=" << std::setprecision(3) << (ms_per * (double)n / 1000.0)
              << ", max_err=" << std::setprecision(5) << max_err << "\n";
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_F) cudaFree(d_F);
}

// ============================================================================
// COMPREHENSIVE --selftest (Phase 2 Production Gate)
// ============================================================================
static void run_selftest() {
    std::cout << "=== PRPS FP64 Riesel Production Selftest ===\n" << std::flush;
    // 1. Test GPU tailCacheCol + tailMulCached across all 4 column heights (H=64, 256, 512, 1024) + mixed-radix!
    {
        struct MulCase { uint64_t k, n; uint32_t fL; int fH; const char* tag; };
        const MulCase cases[] = {
            { 2393,   90001,    8192,   64, "H=64 (8K)" },
            { 2393,  900001,   73728,  256, "H=256 mixed 9x16 (72K)" },
            { 2393, 1000001,  131072,  256, "H=256 pow2 (128K)" },
            { 1225, 3500000,  262144,  512, "H=512 pow2 (256K)" },
            { 1225, 4900000,  368640,  512, "H=512 3-PFA 45x8 (360K)" },
            { 2393, 6644000,  524288,  512, "H=512 pow2 (512K)" },
            { 2393, 8000000, 1048576, 1024, "H=1024 pow2 (1024K)" },
        };
        for (const auto& tc : cases) {
            Shape sh = select_shape(tc.k, tc.n, tc.fL, tc.fH);
            BatchEngine eng(sh, 0, {{tc.k, tc.n}});
            auto st_y = eng.alloc_slab();
            cpx* d_F = nullptr; CK(cudaMalloc(&d_F, eng.slab_F_bytes()));
            // Identity test: x = 3^k, squaring 5 times => 3^(32k);
            // compute A = x^8, B = x^24 via mul_cached: A * B MUST bit-exact equal x^32!
            eng.init_all(3);
            eng.square_n(5, true); // x^32
            auto ref_x32 = eng.cands_[0]->decode_limbs(eng.d_host_io_, eng.stream_);
            // Now compute x^16 * x^16 via mul_cached AND x^8 * (x^8 * x^16) via mul_cached
            eng.init_all(3);
            eng.square_n(3, true); // x^8
            eng.copy_slab(eng.active_slab(), st_y); // st_y = x^8
            eng.cache_col(st_y, d_F);               // F = x^8
            eng.square_n(1, true);                  // active = x^16
            eng.mul_cached_on(eng.active_slab(), d_F, true); // active = x^24
            eng.mul_cached_on(eng.active_slab(), d_F, true); // active = x^32
            auto got_x32 = eng.cands_[0]->decode_limbs(eng.d_host_io_, eng.stream_);
            double err = eng.read_max_err_all();
            cudaFree(d_F); eng.free_slab(st_y);
            if (got_x32 != ref_x32 || err >= 0.38)
                throw std::runtime_error(std::string("tailMulCached mismatch on ") + tc.tag);
            std::cout << "  [PASS] tailMulCached " << tc.tag << " (L=" << sh.L << ", max_err=" << std::fixed << std::setprecision(4) << err << ")\n";
        }
    }

    // 2. Small-n exact CPU Riesel primes & composites
    {
        auto r1 = run_single_check(1, 5, 2, {0, true});
        if (!r1.is_prp || r1.res64 != 1ull) throw std::runtime_error("M31 failed");
        auto r2 = run_single_check(1889, 1024, 3, {0, true});
        if (!r2.is_prp || r2.res64 != 1ull) throw std::runtime_error("1889*2^1024-1 failed");
        auto r3 = run_single_check(1, 11213, 3, {0, true});
        if (!r3.is_prp || r3.res64 != 1ull) throw std::runtime_error("M11213 failed");
        std::cout << "  [PASS] Small-n exact CPU Riesel primes (M31, 1889*2^1024-1, M11213)\n";
    }

    // 3. GPU real Riesel prime M110503 + known composite 2393*2^90001-1 with Gerbicz-Li
    {
        RuntimeOptions saved = rt_opts();
        rt_opts() = RuntimeOptions{};
        auto rp = run_single_check(1, 110503, 3, {0, true});
        if (!rp.is_prp || rp.res64 != 1ull) throw std::runtime_error("M110503 GPU failed");
        auto rc = run_single_check(2393, 90001, 3, {0, true});
        if (rc.is_prp) throw std::runtime_error("2393*2^90001-1 expected composite");

        // 4. Gerbicz-Li fault injection & automatic rollback verification!
        rt_opts().gerbicz_L = 500; rt_opts().gerbicz_M = 40;
        auto rf = run_single_check(2393, 90001, 3, {45123, true});
        if (rf.res64 != rc.res64 || rf.gerbicz_rollbacks < 1)
            throw std::runtime_error("Gerbicz-Li rollback test failed!");
        std::cout << "  [PASS] GPU M110503 (PRP) + 2393*2^90001-1 + Gerbicz-Li fault-injection rollback (rollbacks=" << rf.gerbicz_rollbacks << ")\n";

        // 5. Automatic FFT upshift safety net (max_err >= 0.38): force under-sized L=18432 on 2393*2^350000-1 -> must upshift to L=32768!
        rt_opts() = RuntimeOptions{};
        rt_opts().force_L = 32768;
        auto ref_up = run_single_check(2393, 350000, 3, {0, true});
        rt_opts().force_L = 18432; // 18.99 bpw at L=18432 -> guaranteed max_err >= 0.38 -> must auto-upshift to L=32768!
        auto got_up = run_single_check(2393, 350000, 3, {0, true});
        if (got_up.res64 != ref_up.res64 || got_up.fft_upshifts < 1 || got_up.final_L <= 18432)
            throw std::runtime_error("Automatic FFT upshift test failed!");
        std::cout << "  [PASS] Automatic FFT upshift (max_err>=0.38): L=18432 -> L=" << got_up.final_L
                  << " (upshifts=" << got_up.fft_upshifts << ", RES64=" << std::uppercase << std::hex << std::setw(16)
                  << std::setfill('0') << got_up.res64 << std::dec << std::setfill(' ') << ")\n";

        // 6. SHA-256 atomic single-candidate checkpoint save + tamper detection + resume!
        std::string tmp_ck = "/tmp/prps_fp64_selftest_single.ckpt";
        {
            GprpsCheckpoint cp;
            auto N = make_riesel_Nlimbs(2393, 90001);
            // Compute exact 3^(2393 * 2^40000) via GPU prefix
            Shape sh = select_shape(2393, 90001);
            BatchEngine eng(sh, 0, {{2393, 90001}});
            eng.init_all(3); eng.square_n(40000, true); CK(cudaStreamSynchronize(eng.stream_));
            auto mid = eng.cands_[0]->decode_limbs(eng.d_host_io_, eng.stream_);
            cp.k = 2393; cp.b = 2; cp.n = 90001; cp.c = -1; cp.witness = 3;
            cp.group_size = 24; cp.radix = 1ull << 24; cp.divisor = 2393; cp.window_bits = 1;
            cp.total_bits = riesel_bitlen_Nm1(2393, 90001); cp.processed_bits = 40000; cp.multiply_count = 0;
            size_t act = (size_t)((90001 + 64 + 23) / 24);
            uint32_t ll = 1; while ((1ull << ll) < 2 * act) ++ll;
            cp.log_len = ll; cp.digits.assign(act, 0u);
            u64_to_base2g(mid, 24, (int)act, cp.digits.data());
            write_gprps_checkpoint(tmp_ck, cp);

            // Tamper check on a copy
            std::string tmp_bad = tmp_ck + ".bad";
            std::filesystem::copy_file(tmp_ck, tmp_bad, std::filesystem::copy_options::overwrite_existing);
            {
                std::fstream bf(tmp_bad, std::ios::binary | std::ios::in | std::ios::out);
                bf.seekp(130); char ch = 0; bf.read(&ch, 1); ch ^= 0x5A; bf.seekp(130); bf.write(&ch, 1);
            }
            bool caught_tamper = false;
            try { (void)read_gprps_checkpoint(tmp_bad); } catch (...) { caught_tamper = true; }
            std::error_code ec; std::filesystem::remove(tmp_bad, ec);
            if (!caught_tamper) throw std::runtime_error("SHA-256 tamper detection failed!");

            // Resume & match exact full run!
            rt_opts() = RuntimeOptions{};
            rt_opts().ckpt_path = tmp_ck; rt_opts().resume_ckpt = true; rt_opts().ckpt_configured = true;
            auto r_res = run_single_check(2393, 90001, 3, {0, true});
            if (r_res.res64 != rc.res64) throw std::runtime_error("Single checkpoint resume RES64 mismatch!");
        }
        std::cout << "  [PASS] SHA-256 atomic single checkpoint save, tamper-rejection & bit-exact resume\n";

        // 7. Heterogeneous Batch --batch-check + per-slot proof export + SHA-256 FP64BCK1 + .points SIGINT resume!
        {
            auto read_file_bytes = [](const std::string& p) -> std::string {
                std::ifstream f(p, std::ios::binary);
                if (!f) throw std::runtime_error("selftest cannot read file: " + p);
                return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            };
            auto compare_proof_dirs = [&](const std::string& dirA, const std::string& dirB, uint64_t n) {
                std::string cA = dirA + "/prst_" + std::to_string(n) + ".cert";
                std::string cB = dirB + "/prst_" + std::to_string(n) + ".cert";
                if (read_file_bytes(cA) != read_file_bytes(cB))
                    throw std::runtime_error("selftest cert byte mismatch: " + cA + " vs " + cB);
                std::vector<std::string> filesA, filesB;
                for (const auto& de : std::filesystem::directory_iterator(dirA + "/notes"))
                    filesA.push_back(de.path().filename().string());
                for (const auto& de : std::filesystem::directory_iterator(dirB + "/notes"))
                    filesB.push_back(de.path().filename().string());
                std::sort(filesA.begin(), filesA.end());
                std::sort(filesB.begin(), filesB.end());
                if (filesA.size() < 6 || filesA != filesB)
                    throw std::runtime_error("selftest notes file list mismatch: " + dirA + " vs " + dirB);
                for (const auto& fn : filesA) {
                    if (read_file_bytes(dirA + "/notes/" + fn) != read_file_bytes(dirB + "/notes/" + fn))
                        throw std::runtime_error("selftest notes byte mismatch on " + fn);
                }
            };
            auto set_env_var = [](const char* name, const char* val) {
#ifdef _WIN32
                _putenv_s(name, val ? val : "");
#else
                if (val) setenv(name, val, 1); else unsetenv(name);
#endif
            };

            std::string tmp_root = "/tmp/prps_fp64_selftest_bproof";
            std::error_code ec;
            std::filesystem::remove_all(tmp_root, ec);
            std::filesystem::create_directories(tmp_root, ec);

            std::vector<BatchJobSpec> jobs = {{1, 110503, 3, ""}, {2393, 90001, 3, ""}, {1225, 90005, 3, ""}};
            // Generate single-slot reference proofs (proof_count=16 for fast full Shamir tree verification)
            std::vector<CheckResult> s_refs(3);
            for (int i = 0; i < 3; ++i) {
                std::string sdir = tmp_root + "/single_s" + std::to_string(i);
                std::filesystem::create_directories(sdir + "/notes", ec);
                std::string cp = sdir + "/prst_" + std::to_string(jobs[i].n) + ".cert";
                std::string nd = sdir + "/notes";
                rt_opts() = RuntimeOptions{};
                set_env_var("PRPS_POINTS", nullptr);
                set_env_var("PRPS_COUNT", "16");
                set_env_var("PRPS_CERT", cp.c_str());
                set_env_var("PRPS_PROOFNOTES", nd.c_str());
                s_refs[i] = run_single_check(jobs[i].k, jobs[i].n, jobs[i].witness, {0, true});
            }
            set_env_var("PRPS_POINTS", nullptr);
            set_env_var("PRPS_COUNT", nullptr);
            set_env_var("PRPS_CERT", nullptr);
            set_env_var("PRPS_PROOFNOTES", nullptr);

            // Uninterrupted batch with per-slot proofs
            rt_opts() = RuntimeOptions{};
            rt_opts().batch_proof_dir = tmp_root + "/batch_full";
            rt_opts().batch_proof_count = 16;
            auto b_res = run_batch_check(jobs, BatchTestHooks{true, 0});
            for (int i = 0; i < 3; ++i) {
                if (b_res[i].is_prp != s_refs[i].is_prp || b_res[i].res64 != s_refs[i].res64)
                    throw std::runtime_error("Heterogeneous batch check RES64 mismatch on slot " + std::to_string(i));
                std::string bdir = tmp_root + "/batch_full/slot" + std::to_string(i) + "_k" + std::to_string(jobs[i].k) + "_n" + std::to_string(jobs[i].n);
                compare_proof_dirs(tmp_root + "/single_s" + std::to_string(i), bdir, jobs[i].n);
            }

            // Simulated SIGINT mid-batch -> FP64BCK1 + .points save -> resume -> byte-identical certs & notes!
            std::string tmp_bck = tmp_root + "/batch_int.ckpt";
            rt_opts() = RuntimeOptions{};
            rt_opts().ckpt_path = tmp_bck;
            rt_opts().ckpt_every_bits = 0;
            rt_opts().ckpt_configured = true;
            rt_opts().batch_proof_dir = tmp_root + "/batch_int";
            rt_opts().batch_proof_count = 16;
            bool caught_int = false;
            try {
                (void)run_batch_check(jobs, BatchTestHooks{true, 45000});
            } catch (const GprpsInterrupted&) {
                caught_int = true;
            }
            if (!caught_int || !std::filesystem::exists(tmp_bck) || !std::filesystem::exists(tmp_bck + ".points"))
                throw std::runtime_error("Batch SIGINT checkpoint + .points companion save failed!");

            // Resume without re-passing jobs list (must recover proof dirs from .points companion!)
            rt_opts() = RuntimeOptions{};
            rt_opts().ckpt_path = tmp_bck;
            rt_opts().resume_ckpt = true;
            rt_opts().ckpt_configured = true;
            auto b_res2 = run_batch_check({}, BatchTestHooks{true, 0});
            if (std::filesystem::exists(tmp_bck) || std::filesystem::exists(tmp_bck + ".points"))
                throw std::runtime_error("Batch checkpoint cleanup after completion failed!");
            for (int i = 0; i < 3; ++i) {
                if (b_res2[i].is_prp != s_refs[i].is_prp || b_res2[i].res64 != s_refs[i].res64)
                    throw std::runtime_error("Batch SIGINT resume RES64 mismatch on slot " + std::to_string(i));
                std::string bdir = tmp_root + "/batch_int/slot" + std::to_string(i) + "_k" + std::to_string(jobs[i].k) + "_n" + std::to_string(jobs[i].n);
                compare_proof_dirs(tmp_root + "/single_s" + std::to_string(i), bdir, jobs[i].n);
            }
            std::filesystem::remove_all(tmp_root, ec);
        }
        std::cout << "  [PASS] Heterogeneous --batch-check + per-slot GPU Shamir proofs + SIGINT FP64BCK1/.points byte-exact resume\n";

        // 8. --plan-batch boundary exactness & Pareto frontier pruning check
        {
            rt_opts() = RuntimeOptions{};
            auto p0 = compute_batch_plan(1111, 1050001); // must skip 73728 -> 81920
            auto p1 = compute_batch_plan(1111, 2014607); // must skip 147456 -> 163840
            auto p2 = compute_batch_plan(1225, 3500000);
            auto p3 = compute_batch_plan(1111, 4000001); // must skip 294912 -> 327680
            auto p4 = compute_batch_plan(1111, 6700001); // must skip 491520 -> 524288
            if (p0.sh.L != 81920 || p1.sh.L != 163840 || p3.sh.L != 327680 || p4.sh.L != 524288 ||
                p1.recommended_K < 1 ||
                try_select_shape_L(1111, p1.min_n_same_L) != p1.sh.L ||
                try_select_shape_L(1111, p1.max_n_same_L) != p1.sh.L ||
                try_select_shape_L(1111, p1.max_n_same_L + 1) == p1.sh.L ||
                p2.sh.L == 0 || p2.recommended_K < 1 ||
                try_select_shape_L(1225, p2.max_n_same_L) != p2.sh.L ||
                try_select_shape_L(1225, p2.max_n_same_L + 1) == p2.sh.L) {
                throw std::runtime_error("--plan-batch boundary/Pareto verification failed!");
            }
            std::cout << "  [PASS] --plan-batch Pareto planner (73K->80K, 144K->160K, 288K->320K, 480K->512K; k=1111 n=2014607 -> L="
                      << p1.sh.L << ", K*=" << p1.recommended_K << ", n<=" << p1.max_n_same_L << ")\n";
        }
        rt_opts() = saved;
    }
    std::cout << "PRPS-FP64 selftest: PASS\n" << std::flush;
}

static std::vector<char*> consume_global_args(int argc, char** argv) {
    std::vector<char*> out;
    out.reserve((size_t)argc);
    out.push_back(argv[0]);
    auto req = [&](int& i, const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string(name) + " requires a value");
        return argv[++i];
    };
    auto& o = rt_opts();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--duty-percent") o.duty_percent = parse_int_bounded(req(i, "--duty-percent"), "--duty-percent", 1, 100);
        else if (a.rfind("--duty-percent=", 0) == 0) o.duty_percent = parse_int_bounded(a.substr(15), "--duty-percent", 1, 100);
        else if (a == "--checkpoint") { o.ckpt_path = req(i, "--checkpoint"); o.ckpt_configured = true; }
        else if (a.rfind("--checkpoint=", 0) == 0) { o.ckpt_path = a.substr(13); o.ckpt_configured = true; }
        else if (a == "--checkpoint-every-bits") { o.ckpt_every_bits = parse_u64_strict(req(i, "--checkpoint-every-bits"), "--checkpoint-every-bits"); o.ckpt_configured = true; }
        else if (a.rfind("--checkpoint-every-bits=", 0) == 0) { o.ckpt_every_bits = parse_u64_strict(a.substr(24), "--checkpoint-every-bits"); o.ckpt_configured = true; }
        else if (a == "--resume-checkpoint") { o.resume_ckpt = true; o.ckpt_configured = true; }
        else if (a == "--batch-proof-dir") o.batch_proof_dir = req(i, "--batch-proof-dir");
        else if (a.rfind("--batch-proof-dir=", 0) == 0) o.batch_proof_dir = a.substr(18);
        else if (a == "--batch-proof-count") o.batch_proof_count = parse_int_bounded(req(i, "--batch-proof-count"), "--batch-proof-count", 2, 65536);
        else if (a.rfind("--batch-proof-count=", 0) == 0) o.batch_proof_count = parse_int_bounded(a.substr(20), "--batch-proof-count", 2, 65536);
        else if (a == "--keep-batch-points") o.keep_batch_points = true;
        else if (a == "--force-L") o.force_L = (uint32_t)parse_u64_strict(req(i, "--force-L"), "--force-L");
        else if (a.rfind("--force-L=", 0) == 0) o.force_L = (uint32_t)parse_u64_strict(a.substr(10), "--force-L");
        else if (a == "--force-H") o.force_H = parse_int_bounded(req(i, "--force-H"), "--force-H", 0, 4096);
        else if (a.rfind("--force-H=", 0) == 0) o.force_H = parse_int_bounded(a.substr(10), "--force-H", 0, 4096);
        else if (a == "--force-B") o.force_B = parse_int_bounded(req(i, "--force-B"), "--force-B", 0, 2048);
        else if (a.rfind("--force-B=", 0) == 0) o.force_B = parse_int_bounded(a.substr(10), "--force-B", 0, 2048);
        else if (a == "--gerbicz-L") o.gerbicz_L = parse_u64_strict(req(i, "--gerbicz-L"), "--gerbicz-L");
        else if (a.rfind("--gerbicz-L=", 0) == 0) o.gerbicz_L = parse_u64_strict(a.substr(12), "--gerbicz-L");
        else if (a == "--gerbicz-M") o.gerbicz_M = parse_u64_strict(req(i, "--gerbicz-M"), "--gerbicz-M");
        else if (a.rfind("--gerbicz-M=", 0) == 0) o.gerbicz_M = parse_u64_strict(a.substr(12), "--gerbicz-M");
        else if (a == "--no-gerbicz") o.disable_gerbicz = true;
        else if (a == "--err-threshold") o.err_threshold = std::stod(req(i, "--err-threshold"));
        else if (a.rfind("--err-threshold=", 0) == 0) o.err_threshold = std::stod(a.substr(16));
        else if (a == "--verify-cpp-int") o.verify_cpu = true;
        // PRPS 3.0 CLI drop-in compatibility options (accepted cleanly)
        else if (a == "--force-ntt-blocks" || a == "--force-window-bits" || a == "--tuning-cache-dir" || a == "--tuning-cache-max-age-hours") { (void)req(i, a.c_str()); }
        else if (a.rfind("--force-ntt-blocks=", 0) == 0 || a.rfind("--force-window-bits=", 0) == 0 ||
                 a.rfind("--tuning-cache-dir=", 0) == 0 || a.rfind("--tuning-cache-max-age-hours=", 0) == 0 ||
                 a == "--no-tuning-cache") { /* no-op for FP64 engine */ }
        else out.push_back(argv[i]);
    }
    return out;
}

static void print_usage(const char* argv0) {
    std::cout
        << "PRPS FP64 Riesel Engine v3.3 (N = k*2^n - 1)\n"
        << "PRPS 3.0 compatible commands:\n"
        << "  " << argv0 << " --check <k*2^n-1> [witness, default 3]\n"
        << "  " << argv0 << " --check <k> 2 <n> -1 [witness, default 3]\n"
        << "  " << argv0 << " --batch-check <expr1,expr2,...|@listfile>\n"
        << "  " << argv0 << " --plan-batch <k> <n>  |  --plan-batch <k*2^n-1>\n"
        << "  " << argv0 << " --checkpoint-info <checkpoint-file>\n"
        << "  " << argv0 << " --selftest\n"
        << "  " << argv0 << " --bench-square <k> 2 <n> -1 <iterations>\n"
        << "  " << argv0 << " --bench-mul <k> 2 <n> -1 <iterations>\n"
        << "  " << argv0 << " --engine-info\n"
        << "Global options:\n"
        << "  --checkpoint <path>           SHA-256 atomic checkpoint (GSRPCK1 single / FP64BCK1 batch + .points)\n"
        << "  --checkpoint-every-bits <N>   periodic save interval (default 100000; 0=end/interrupt only)\n"
        << "  --resume-checkpoint           resume from SHA-256 checkpoint\n"
        << "  --batch-proof-dir <dir>       per-slot prst cert + 22 proofnotes root dir for --batch-check\n"
        << "  --batch-proof-count <N>       proof point count per slot (power of two, default 512)\n"
        << "  --keep-batch-points           keep per-slot pts.bin after cert compression\n"
        << "  --duty-percent <1..100>       GPU duty cycle throttling (default 100)\n"
        << "  --gerbicz-L <N> --gerbicz-M <M> --no-gerbicz\n"
        << "  --force-L <L> --force-H <H> --force-B <B> --err-threshold <0.38>\n"
        << "Environment variables: PRPS_POINTS, PRPS_COUNT (default 512), PRPS_CERT, PRPS_PROOFNOTES, PRPS_SPIN_SYNC\n"
        << "Benchmark/proto modes: prp | bench | split | batch | mps | prefix | batch_het <k> <n> ...\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--engine-info") {
        std::cout << "{\"format\":\"prime-seeker-engine-v1\",\"engine\":\"PRPS\",\"version\":\"3.3\",\"backend\":\"fp64-riesel\"}\n";
        return 0;
    }
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    try {
        auto filtered = consume_global_args(argc, argv);
        argc = (int)filtered.size();
        argv = filtered.data();
        if (argc < 2) { print_usage(argv[0]); return 1; }
        std::string mode = argv[1];

        if (mode == "--checkpoint-info" && argc == 3) {
            run_checkpoint_info(argv[2]);
            return 0;
        }
        // Enable BlockingSync BEFORE first CUDA context creation to eliminate host CPU spin-wait!
        init_cuda_blocking_sync();

        if (mode == "--plan-batch" && argc == 3) {
            auto e = parse_gprps_expression(argv[2]);
            if (e.b != 2 || e.c != -1)
                throw std::runtime_error("PRPS-FP64 supports Riesel candidates k*2^n-1 only (b=2, c=-1)");
            run_plan_batch(e.k, e.n);
            return 0;
        }
        if (mode == "--plan-batch" && argc == 4) {
            run_plan_batch(parse_u64_strict(argv[2], "k"), parse_u64_strict(argv[3], "n"));
            return 0;
        }
        if (mode == "--selftest" && argc == 2) {
            run_selftest();
            return 0;
        }
        if (mode == "--check" && (argc == 3 || argc == 4)) {
            auto e = parse_gprps_expression(argv[2]);
            if (e.b != 2 || e.c != -1)
                throw std::runtime_error("PRPS-FP64 supports Riesel candidates k*2^n-1 only (b=2, c=-1)");
            uint64_t w = (argc == 4) ? parse_u64_strict(argv[3], "witness") : 3ull;
            run_single_check(e.k, e.n, w);
            return 0;
        }
        if (mode == "--check" && (argc == 6 || argc == 7)) {
            uint64_t k = parse_u64_strict(argv[2], "k");
            uint64_t b = parse_u64_strict(argv[3], "b");
            uint64_t n = parse_u64_strict(argv[4], "n");
            int c = std::stoi(argv[5]);
            if (b != 2 || c != -1)
                throw std::runtime_error("PRPS-FP64 supports Riesel candidates k*2^n-1 only (b=2, c=-1)");
            uint64_t w = (argc == 7) ? parse_u64_strict(argv[6], "witness") : 3ull;
            run_single_check(k, n, w);
            return 0;
        }
        if (mode == "--batch-check" && (argc == 2 || argc == 3)) {
            std::vector<BatchJobSpec> jobs;
            if (argc == 3) jobs = parse_batch_spec(argv[2]);
            run_batch_check(jobs);
            return 0;
        }
        if (mode == "--bench-square" && argc == 7) {
            run_bench_cli(parse_u64_strict(argv[2], "k"), parse_u64_strict(argv[3], "b"),
                          parse_u64_strict(argv[4], "n"), std::stoi(argv[5]), std::stoi(argv[6]), false);
            return 0;
        }
        if (mode == "--bench-mul" && argc == 7) {
            run_bench_cli(parse_u64_strict(argv[2], "k"), parse_u64_strict(argv[3], "b"),
                          parse_u64_strict(argv[4], "n"), std::stoi(argv[5]), std::stoi(argv[6]), true);
            return 0;
        }

        // ---- Backward-compatible Phase 1 prototype benchmark modes ----
        if (argc < 4) { print_usage(argv[0]); return 1; }
        uint64_t k = strtoull(argv[2], nullptr, 10);
        uint64_t n = strtoull(argv[3], nullptr, 10);

        if (mode == "prp") {
            uint32_t fL = (argc > 4) ? (uint32_t)atoi(argv[4]) : 0;
            int fH = (argc > 5) ? atoi(argv[5]) : 0;
            int fB = (argc > 6) ? atoi(argv[6]) : 0;
            Shape sh = select_shape(k, n, fL, fH);
            BatchEngine eng(sh, fB, {{k, n}});
            printf("Engine1-v3 PRP: %llu*2^%llu-1 | L=%u (W=%d [Rw=%d,Mw=%d] x H=%d, B=%d, top2=%d) | %.2f bpw\n",
                   (unsigned long long)k, (unsigned long long)n, sh.L, sh.W(), sh.Rw, sh.Mw, sh.H, eng.shp_.B,
                   (int)eng.any_top2_, (double)n / sh.L);
            eng.init_all(3); eng.build_graphs(true); CK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            eng.square_n(n, true); CK(cudaStreamSynchronize(eng.stream_));
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double max_err = eng.cands_[0]->read_max_err(eng.stream_);
            if (max_err >= 0.45) {
                printf("RESULT: %llu*2^%llu-1 is INVALID (roundoff max_err=%.5f) | %.3f s\n",
                       (unsigned long long)k, (unsigned long long)n, max_err, sec);
                return 2;
            }
            bool is_prp = false;
            uint64_t res64 = eng.cands_[0]->finish_fermat_res64(3, eng.d_host_io_, eng.stream_, is_prp);
            printf("RESULT: %llu*2^%llu-1 is %s | RES64=%016llX | max_err=%.5f | %.3f s (%.2f us/sq, %.0f sq/s)\n",
                   (unsigned long long)k, (unsigned long long)n, is_prp ? "PRP" : "composite",
                   (unsigned long long)res64, max_err, sec, sec * 1e6 / (double)n, (double)n / sec);
            return 0;
        } else if (mode == "bench") {
            int iters = (argc > 4) ? atoi(argv[4]) : 1500;
            uint32_t fL = (argc > 5) ? (uint32_t)atoi(argv[5]) : 0;
            int fH = (argc > 6) ? atoi(argv[6]) : 0;
            int fB = (argc > 7) ? atoi(argv[7]) : 0;
            int trk = (argc > 8) ? atoi(argv[8]) : 1;
            Shape sh = select_shape(k, n, fL, fH);
            BatchEngine eng(sh, fB, {{k, n}});
            eng.init_all(3); eng.build_graphs(trk != 0); eng.square_n(256, true);
            CK(cudaStreamSynchronize(eng.stream_)); eng.reset_max_err();
            cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            CK(cudaEventRecord(ev0, eng.stream_)); eng.square_n(iters, true);
            CK(cudaEventRecord(ev1, eng.stream_)); CK(cudaEventSynchronize(ev1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            double max_err = eng.cands_[0]->read_max_err(eng.stream_);
            double us = (ms * 1000.0) / iters, bw_eff = (32.0 * sh.L) / (us * 1e3);
            printf("BENCH-v3: %llu*2^%llu-1 | L=%u (W=%dxH=%d B=%d err=%d top2=%d) | %.2f us/sq (%.0f sq/s) | effBW=%.1f GB/s | max_err=%.5f\n",
                   (unsigned long long)k, (unsigned long long)n, sh.L, sh.W(), sh.H, eng.shp_.B, trk, (int)eng.any_top2_,
                   us, 1e6 / us, bw_eff, max_err);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            return 0;
        } else if (mode == "split") {
            int iters = (argc > 4) ? atoi(argv[4]) : 1000;
            uint32_t fL = (argc > 5) ? (uint32_t)atoi(argv[5]) : 0;
            int fH = (argc > 6) ? atoi(argv[6]) : 0;
            int fB = (argc > 7) ? atoi(argv[7]) : 0;
            int bk = (argc > 8) ? atoi(argv[8]) : 1;
            Shape sh = select_shape(k, n, fL, fH);
            BatchEngine eng(sh, fB, std::vector<std::pair<uint64_t,uint64_t>>(bk, {k, n}));
            eng.init_clone_bench(3); eng.build_graphs(true); eng.square_n(128, true);
            CK(cudaStreamSynchronize(eng.stream_));
            cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            float ms_g = 0;
            CK(cudaEventRecord(ev0, eng.stream_)); eng.square_n(iters, true);
            CK(cudaEventRecord(ev1, eng.stream_)); CK(cudaEventSynchronize(ev1));
            CK(cudaEventElapsedTime(&ms_g, ev0, ev1));
            auto meas = [&](auto fn) -> float {
                cudaGraph_t g; cudaGraphExec_t e;
                CK(cudaStreamBeginCapture(eng.stream_, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < 64; ++i) fn();
                CK(cudaStreamEndCapture(eng.stream_, &g)); CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
                int reps = std::max(1, iters / 64);
                CK(cudaGraphLaunch(e, eng.stream_)); CK(cudaStreamSynchronize(eng.stream_));
                CK(cudaEventRecord(ev0, eng.stream_));
                for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(e, eng.stream_));
                CK(cudaEventRecord(ev1, eng.stream_)); CK(cudaEventSynchronize(ev1));
                float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
                cudaGraphExecDestroy(e); cudaGraphDestroy(g);
                return ms / (float)(reps * 64);
            };
            float ms_t  = meas([&]{ eng.shp_.launch_tailSquare(eng.d_D_slab_, eng.d_U0_slab_, eng.d_U1_slab_, bk, eng.stream_); });
            float ms_c  = meas([&]{ eng.shp_.launch_carryFused(eng.d_D_slab_, eng.d_U0_slab_, eng.d_U1_slab_, eng.d_err_arr_, eng.d_metas_, bk, true, eng.any_top2_, eng.stream_); });
            float ms_c0 = meas([&]{ eng.shp_.launch_carryFused(eng.d_D_slab_, eng.d_U0_slab_, eng.d_U1_slab_, eng.d_err_arr_, eng.d_metas_, bk, false, eng.any_top2_, eng.stream_); });
            double us_g = (ms_g * 1000.0) / ((double)bk * iters);
            double us_t = (ms_t * 1000.0) / bk, us_c = (ms_c * 1000.0) / bk, us_c0 = (ms_c0 * 1000.0) / bk;
            printf("SPLIT-%dx: L=%u (W=%dxH=%d B=%d) | Graph=%.2f us | tailSq=%.2f us (%.1f%%) | cf(err=1)=%.2f us (%.1f%%) | cf(err=0)=%.2f us | sum=%.2f us\n",
                   bk, sh.L, sh.W(), sh.H, eng.shp_.B, us_g, us_t, 100.0*us_t/(us_t+us_c), us_c, 100.0*us_c/(us_t+us_c), us_c0, us_t+us_c);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            return 0;
        } else if (mode == "batch") {
            int bk = (argc > 4) ? atoi(argv[4]) : 24;
            int iters = (argc > 5) ? atoi(argv[5]) : 1000;
            uint32_t fL = (argc > 6) ? (uint32_t)atoi(argv[6]) : 0;
            int fH = (argc > 7) ? atoi(argv[7]) : 0;
            int fB = (argc > 8) ? atoi(argv[8]) : 0;
            int trk = (argc > 9) ? atoi(argv[9]) : 1;
            Shape sh = select_shape(k, n, fL, fH);
            BatchEngine eng(sh, fB, std::vector<std::pair<uint64_t,uint64_t>>(bk, {k, n}));
            eng.init_clone_bench(3); eng.build_graphs(trk != 0); eng.square_n(128, true);
            CK(cudaStreamSynchronize(eng.stream_)); eng.reset_max_err();
            cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            CK(cudaEventRecord(ev0, eng.stream_)); eng.square_n(iters, true);
            CK(cudaEventRecord(ev1, eng.stream_)); CK(cudaEventSynchronize(ev1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            double total_sq = (double)bk * iters, eff_us = (ms * 1000.0) / total_sq, agg_rate = 1e6 / eff_us;
            double eff_bw = (32.0 * sh.L) * agg_rate / 1e9;
            double max_err = eng.cands_[0]->read_max_err(eng.stream_);
            printf("BATCH-%dx: %llu*2^%llu-1 | L=%u (W=%dxH=%d B=%d err=%d) | eff %.2f us/sq (agg %.0f sq/s) | effBW=%.1f GB/s | max_err=%.5f\n",
                   bk, (unsigned long long)k, (unsigned long long)n, sh.L, sh.W(), sh.H, eng.shp_.B, trk, eff_us, agg_rate, eff_bw, max_err);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            return 0;
        } else if (mode == "mps") {
            int nst = (argc > 4) ? atoi(argv[4]) : 6;
            int iters = (argc > 5) ? atoi(argv[5]) : 1500;
            uint32_t fL = (argc > 6) ? (uint32_t)atoi(argv[6]) : 0;
            int fH = (argc > 7) ? atoi(argv[7]) : 0;
            int fB = (argc > 8) ? atoi(argv[8]) : 0;
            int trk = (argc > 9) ? atoi(argv[9]) : 1;
            Shape sh = select_shape(k, n, fL, fH);
            ShapeTables shared_shp(sh, fB);
            size_t Ds = shared_shp.S.D_stride, Us = shared_shp.S.U_stride, Nc = (size_t)sh.W() * sh.H;
            cpx *d_D, *d_U0, *d_U1; uint64_t* d_err; double* d_io; CandMeta* d_metas;
            CK(cudaMalloc(&d_D, (size_t)nst * Ds * sizeof(cpx)));
            CK(cudaMalloc(&d_U0, (size_t)nst * Us * sizeof(cpx)));
            CK(cudaMalloc(&d_U1, (size_t)nst * Us * sizeof(cpx)));
            CK(cudaMalloc(&d_err, (size_t)nst * sizeof(uint64_t)));
            CK(cudaMalloc(&d_io, (size_t)sh.L * sizeof(double)));
            CK(cudaMalloc(&d_metas, (size_t)nst * sizeof(CandMeta)));
            std::vector<cudaStream_t> streams(nst);
            std::vector<Candidate*> cands(nst);
            std::vector<CandMeta> h_metas(nst);
            std::vector<cudaGraph_t> gr(nst); std::vector<cudaGraphExec_t> ex(nst);
            for (int s = 0; s < nst; ++s) {
                CK(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
                cands[s] = new Candidate(k, n, &shared_shp, d_D + (size_t)s * Ds, d_U0 + (size_t)s * Us, d_U1 + (size_t)s * Us, d_err + s);
                h_metas[s] = cands[s]->meta_;
            }
            CK(cudaMemcpy(d_metas, h_metas.data(), (size_t)nst * sizeof(CandMeta), cudaMemcpyHostToDevice));
            cands[0]->encode_base_pow_k(3, d_io, streams[0]);
            for (int s = 1; s < nst; ++s) {
                CK(cudaMemcpy(cands[s]->d_D_, cands[0]->d_D_, Nc * sizeof(cpx), cudaMemcpyDeviceToDevice));
                CK(cudaMemset(cands[s]->d_U0_, 0, Us * sizeof(cpx)));
                CK(cudaMemset(cands[s]->d_U1_, 0, Us * sizeof(cpx)));
                CK(cudaMemset(cands[s]->d_err_, 0, sizeof(uint64_t)));
            }
            int chunk = 128;
            for (int s = 0; s < nst; ++s) {
                CK(cudaStreamBeginCapture(streams[s], cudaStreamCaptureModeThreadLocal));
                for (int step = 0; step < chunk; ++step) {
                    shared_shp.launch_tailSquare(cands[s]->d_D_, cands[s]->d_U0_, cands[s]->d_U1_, 1, streams[s]);
                    shared_shp.launch_carryFused(cands[s]->d_D_, cands[s]->d_U0_, cands[s]->d_U1_, cands[s]->d_err_, d_metas + s, 1, (trk != 0) || step == chunk - 1, cands[s]->top2_, streams[s]);
                }
                CK(cudaStreamEndCapture(streams[s], &gr[s]));
                CK(cudaGraphInstantiate(&ex[s], gr[s], nullptr, nullptr, 0));
                CK(cudaGraphLaunch(ex[s], streams[s]));
            }
            CK(cudaDeviceSynchronize());
            int nchunks = (iters + chunk - 1) / chunk;
            auto t0 = std::chrono::steady_clock::now();
            for (int ch = 0; ch < nchunks; ++ch) for (int s = 0; s < nst; ++s) CK(cudaGraphLaunch(ex[s], streams[s]));
            CK(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double total_sq = (double)nst * nchunks * chunk, agg_rate = total_sq / sec, eff_us = 1e6 / agg_rate;
            printf("MPS-SHARED-%dx: %llu*2^%llu-1 | L=%u (W=%dxH=%d B=%d err=%d) | eff %.2f us/sq (agg %.0f sq/s) | effBW=%.1f GB/s\n",
                   nst, (unsigned long long)k, (unsigned long long)n, sh.L, sh.W(), sh.H, shared_shp.B, trk, eff_us, agg_rate, (32.0 * sh.L) * agg_rate / 1e9);
            for (int s = 0; s < nst; ++s) { cudaGraphExecDestroy(ex[s]); cudaGraphDestroy(gr[s]); cudaStreamDestroy(streams[s]); delete cands[s]; }
            cudaFree(d_metas); cudaFree(d_io); cudaFree(d_err); cudaFree(d_U1); cudaFree(d_U0); cudaFree(d_D);
            return 0;
        } else if (mode == "prefix") {
            uint64_t steps = (argc > 4) ? strtoull(argv[4], nullptr, 10) : 5000;
            uint32_t fL = (argc > 5) ? (uint32_t)atoi(argv[5]) : 0;
            int fH = (argc > 6) ? atoi(argv[6]) : 0;
            int fB = (argc > 7) ? atoi(argv[7]) : 0;
            Shape sh = select_shape(k, n, fL, fH);
            BatchEngine eng(sh, fB, {{k, n}});
            eng.init_all(3); eng.build_graphs(true); eng.square_n(steps, true);
            CK(cudaStreamSynchronize(eng.stream_));
            auto limbs = eng.cands_[0]->decode_limbs(eng.d_host_io_, eng.stream_);
            printf("PREFIX: %llu*2^%llu-1 steps=%llu L=%u (W=%dxH=%d B=%d top2=%d) | RAW_RES64=%016llX | max_err=%.5f\n",
                   (unsigned long long)k, (unsigned long long)n, (unsigned long long)steps, sh.L, sh.W(), sh.H,
                   eng.shp_.B, (int)eng.any_top2_, (unsigned long long)limbs[0], eng.cands_[0]->read_max_err(eng.stream_));
            return 0;
        } else if (mode == "batch_het") {
            int bk = (argc > 4) ? atoi(argv[4]) : 4;
            uint64_t steps = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 2000;
            uint32_t fL = (argc > 6) ? (uint32_t)atoi(argv[6]) : 0;
            int fH = (argc > 7) ? atoi(argv[7]) : 0;
            int fB = (argc > 8) ? atoi(argv[8]) : 0;
            Shape sh = select_shape(k, n, fL, fH);
            std::vector<std::pair<uint64_t, uint64_t>> kn;
            for (int i = 0; i < bk; ++i) kn.push_back({k, n + (uint64_t)(2 * i)});
            BatchEngine eng(sh, fB, kn);
            eng.init_all(3); eng.build_graphs(true); eng.square_n(steps, true);
            CK(cudaStreamSynchronize(eng.stream_));
            for (int i = 0; i < bk; ++i) {
                auto limbs = eng.cands_[i]->decode_limbs(eng.d_host_io_, eng.stream_);
                printf("HET[%d]: %llu*2^%llu-1 steps=%llu L=%u | RAW_RES64=%016llX | max_err=%.5f\n",
                       i, (unsigned long long)kn[i].first, (unsigned long long)kn[i].second, (unsigned long long)steps,
                       sh.L, (unsigned long long)limbs[0], eng.cands_[i]->read_max_err(eng.stream_));
            }
            return 0;
        }
        print_usage(argv[0]);
        return 1;
    } catch (const GprpsInterrupted& e) {
        std::cerr << "interrupted: " << e.what() << "\n";
        return 130;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
