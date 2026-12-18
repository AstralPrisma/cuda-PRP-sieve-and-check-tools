/*
 * PRPS FP64 Riesel Prototype - Native IEEE-754 FP64 2-Pass IBDWT for N = k*2^n - 1
 * Copyright (C) 2026 AstralPrisma (A.P.)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */

// Engine 1 v2: Highly-Optimized True 2-Kernel Native IEEE-754 FP64 IBDWT for N = k*2^n - 1
// Target: NVIDIA Tesla P100-SXM2-16GB (sm_60, 56 SM, 64KB smem/SM, 4MB L2, 732 GB/s HBM2, 4.76-5.30 TFLOPS FP64)
//
// Round-2 Architectural Upgrades (synthesized from 6-perspective parallel audit + SASS/PTXAS/Roofline):
//   1. TRUE 2-KERNEL LOOP (ZERO fftCarry kernel, ZERO d_carryOut_ HBM2 traffic, ZERO grid.sync!):
//      carryFused fuses boundary-carry FFT epilogue directly into block b -> writes DeltaU0[b_dst], DeltaU1[b_dst].
//   2. ZERO-SPILL, 2x-OCCUPANCY tailSquare:
//      - H=512: 128 threads/blk (col a || col b in parallel, 16KB smem -> 4 blks/SM = 16 warps/SM!)
//               PTX bar.sync 1/2 independent half-block barriers + fused load/st1 & st3/store -> BAR: 13 -> 6!
//      - H=256: 64 threads/blk (Tp=1, 1 warp/col, 100% 32/32 lane utilization, __syncwarp() inside FFT -> BAR: 13 -> 4!)
//      - Algebraic Real-Split Squaring Identity: eliminates cmul_conj & tw2Nc from Step 3 (-28% FP64 ops, 52% DFMA!)
//      - Geometric step 4-step twiddles + 8KB tw2H factored real-split twiddles -> 0 %L (0 MUFU), ~80 regs, 0 STK spill!
//      - In-place pair_id==0 self-mirror (eliminates 64-reg out_a/out_b arrays!).
//   3. ULTRA-COMPACT, 0-MUFU, PURE-FP64 carryFused:
//      - Hoisted fold_top out of unrolled e-loop with exact FP64 reciprocal (0 MUFU, 0 CALL, 0 STK, -80% binary size!)
//      - Pure FP64 magic-number rounding + balanced carry (RND_BIG = 1.5*2^52 -> 0 F2I/I2F, 0 64-bit shifts in hot loop!)
//      - Row-major 4-bit-per-(r,c) mask (b0, b1, adj0, adj1): 32x less L2 traffic (8MB -> 256KB) & 100% exact for all k>=1!
//      - Hoisted double2 Wc_iwc[c] + row-uniform double2 Wr_iwr[2r..2r+1], 1 DSETP -> 0 DSETP (exact adj bit!)
//      - Prefix-balanced r_start (eliminates mod-7 SM imbalance resonance on 56 SMs!)
//      - Compile-time toggles for Leave-One-Out Ablation:
//          TILE_4X2 (1: 4x2 128B coalesced tiles for D; 0: row-major D)
//          FMA_DFT  (1: FMA-optimal dft8/dft3/dft5; 0: plain)
//          FP64_CARRY (1: pure FP64 magic rounding/carry; 0: int64 llrint carry)
//          OPT_SWZ  (1: sm_60 4B-bank conflict-free mixed-radix 2D slab swizzles + pair-perm; 0: v1 pad32)
//   4. Full Correctness & Safety: k>=1 (incl. Mersenne k=1), NaN/Inf/>=2^52 roundoff trap, dirty-read guarded atomicMax,
//      (c2, c3) split in DeltaU1 for large-k safety, fast O(nlimbs) host init/finish, and Gerbicz check support!

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#ifndef TILE_4X2
#define TILE_4X2 0
#endif
#ifndef FMA_DFT
#define FMA_DFT 0
#endif
#ifndef FP64_CARRY
#define FP64_CARRY 1
#endif
#ifndef OPT_SWZ
#define OPT_SWZ 1
#endif
#ifndef TAIL512_TP
#define TAIL512_TP 2
#endif
#ifndef PIPE_CF512
#define PIPE_CF512 1
#endif
#ifndef CF512_MINBLKS
#define CF512_MINBLKS 3
#endif
#ifndef SMEM_CARVEOUT
#define SMEM_CARVEOUT 100
#endif
#ifndef INPLACE_CARRY_PATCH
#define INPLACE_CARRY_PATCH 0
#endif

#define CK(x) do { \
    cudaError_t _err = (x); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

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
static constexpr double C5_R    = 0.618033988749894848204586834365638118; // S2/S1 = (sqrt5-1)/2
static constexpr double RND_BIG = 6755399441055744.0; // 1.5 * 2^52

// PTX named 64-thread barrier (supports up to 8 independent 64-thread groups per 512-thread Tp=4 block on sm_70!)
__device__ __forceinline__ void bar_sync_64(int bar_id) {
    switch (bar_id) {
        case 1: asm volatile("bar.sync 1, 64;" ::: "memory"); break;
        case 2: asm volatile("bar.sync 2, 64;" ::: "memory"); break;
        case 3: asm volatile("bar.sync 3, 64;" ::: "memory"); break;
        case 4: asm volatile("bar.sync 4, 64;" ::: "memory"); break;
        case 5: asm volatile("bar.sync 5, 64;" ::: "memory"); break;
        case 6: asm volatile("bar.sync 6, 64;" ::: "memory"); break;
        case 7: asm volatile("bar.sync 7, 64;" ::: "memory"); break;
        default: asm volatile("bar.sync 8, 64;" ::: "memory"); break;
    }
}

// ---- 2-Level Factored Twiddle Table (16 KB for order Nc <= 262144: 512 + 512) ----
struct TwiddleTable {
    const cpx* __restrict__ hi; // step 256
    const cpx* __restrict__ lo; // 0..255
};
__device__ __forceinline__ cpx tw_get(const TwiddleTable& tw, uint32_t u) {
    return cmul(__ldg(&tw.hi[u >> 8]), __ldg(&tw.lo[u & 255u]));
}

// ---- FMA-Optimal Register Butterflies ----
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
#if FMA_DFT
    // FMA-optimal odd half: defer SQRT1_2 past (a5 +/- a7) -> 8 DFMA, 0 DMUL (-2 FP64 insns!)
    a6 = Inv ? mul_pos_i(a6) : mul_neg_i(a6);
    cpx t0 = cadd(a4, a6), t2 = csub(a4, a6);
    // For !Inv: w8^1=(1-i)s, w8^3=(-1-i)s -> a5*w1 + a7*w3 = s*((a5.x+a5.y - a7.x+a7.y), (a5.y-a5.x - a7.x-a7.y))
    //           w4*(a5*w1 - a7*w3) = -i*s*((a5.x+a5.y + a7.x-a7.y), (a5.y-a5.x + a7.x+a7.y))
    // Cleanest: p = a5 + a7, m = a5 - a7
    cpx p = cadd(a5, a7), m = csub(a5, a7);
    if constexpr (!Inv) {
        // u1 = a5*w1 + a7*w3 = s*( (m.x + p.y), (m.y - p.x) )
        // u3 = -i*(a5*w1 - a7*w3) = s*( (p.y - m.x), -(p.x + m.y) )? Let's verify exact signs:
        // a5*w1 = s*((a5.x+a5.y) + i*(a5.y-a5.x)), a7*w3 = s*((-a7.x+a7.y) + i*(-a7.x-a7.y))
        // sum  = s*( (a5.x-a7.x + a5.y+a7.y) + i*(a5.y-a7.y - (a5.x+a7.x)) ) = s*( (m.x + p.y) + i*(m.y - p.x) )
        // diff = s*( (a5.x+a7.x + a5.y-a7.y) + i*(a5.y+a7.y - (a5.x-a7.x)) ) = s*( (p.x + m.y) + i*(p.y - m.x) )
        // -i * diff = s*( (p.y - m.x) + i*(-p.x - m.y) )
        double u1x = m.x + p.y, u1y = m.y - p.x;
        double u3x = p.y - m.x, u3y = -(p.x + m.y);
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma( SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
    } else {
        // Inv: a5*w1i = s*((a5.x-a5.y) + i*(a5.x+a5.y)), a7*w3i = s*((-a7.x-a7.y) + i*(a7.x-a7.y))
        // sum  = s*( (m.x - p.y) + i*(p.x + m.y) )
        // diff = s*( (p.x - m.y) + i*(m.x + p.y) )
        // +i * diff = s*( -(m.x + p.y) + i*(p.x - m.y) )
        double u1x = m.x - p.y, u1y = p.x + m.y;
        double u3x = -(m.x + p.y), u3y = p.x - m.y;
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma( SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
    }
    x[0] = a0; x[2] = a1; x[4] = a2; x[6] = a3;
#else
    if (!Inv) {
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
#if FMA_DFT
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
#if FMA_DFT
    cpx r1 = make_double2(fma( C5_M2, sd.x, m1.x), fma( C5_M2, sd.y, m1.y));
    cpx r2 = make_double2(fma(-C5_M2, sd.x, m1.x), fma(-C5_M2, sd.y, m1.y));
    double t1x = fma(C5_R, d2.x, d1.x), t1y = fma(C5_R, d2.y, d1.y);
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
__device__ __forceinline__ void dft9(cpx x[9]) {
    static constexpr double W9_1_RE = 0.766044443118978035202392650555416674;
    static constexpr double W9_1_IM = 0.642787609686539326322643409907263433;
    static constexpr double W9_2_RE = 0.173648177666930348851716626769314796;
    static constexpr double W9_2_IM = 0.984807753012208059366743024589523014;
    static constexpr double W9_4_RE = -0.939692620785908384054109277324731470;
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
}

// ---- Bank-Conflict-Free Shared Memory Indexing on sm_60 (4-byte x 32 banks, 16-double half-warp!) ----
__device__ __forceinline__ uint32_t swz_pow2(uint32_t i) {
    return i ^ (i >> 3); // Exact bijection on <= 512, 0 bank conflicts on sm_60 4B banks!
}

// Proven 100% 1-way (0-conflict) mixed-radix 2D slab swizzles on sm_60!
template<int Rw, int Mw>
__device__ __forceinline__ uint32_t smem_idx_W(uint32_t i) {
    if constexpr (Rw == 1) {
        return swz_pow2(i);
    }
#if OPT_SWZ
    else if constexpr (Rw == 3 && Mw == 64) {
        uint32_t q = i >> 6, m = i & 63u;
        return q * 72u + (m ^ ((m >> 3) & 7u));
    } else if constexpr (Rw == 5 && Mw == 64) {
        uint32_t q = i >> 6, m = i & 63u;
        return q * 72u + (m ^ ((m >> 3) & 7u) ^ (m >> 4));
    } else if constexpr (Rw == 9 && Mw == 16) {
        uint32_t q = i >> 4, m = i & 15u;
        return q * 20u + (m ^ ((m >> 2) & 3u));
    } else if constexpr ((Rw == 5 || Rw == 9) && Mw == 32) {
        uint32_t q = i >> 5, m = i & 31u;
        constexpr uint32_t off4[4] = {0u, 40u, 84u, 124u};
        return (q >> 2) * 160u + off4[q & 3u] + (m ^ (m >> 3));
    }
#endif
    else {
        return i + (i >> 5);
    }
}

template<int Rw, int Mw>
__host__ __device__ constexpr int smem_sz_W() {
    if constexpr (Rw == 1) return Mw;
#if OPT_SWZ
    else if constexpr (Rw == 3 && Mw == 64) return 3 * 72;
    else if constexpr (Rw == 5 && Mw == 64) return 5 * 72;
    else if constexpr (Rw == 9 && Mw == 16) return 9 * 20;
    else if constexpr (Rw == 5 && Mw == 32) return 160 + 40;
    else if constexpr (Rw == 9 && Mw == 32) return 2 * 160 + 40;
#endif
    else return Rw * Mw + ((Rw * Mw) >> 5) + 4;
}

// ---- Global Memory Layout for D: 2D 4x2 Tile (128B/tile) vs Row-Major ----
__device__ __forceinline__ size_t D_offset(int r, int slot, int W) {
#if TILE_4X2
    // Each 4 rows x 2 adjacent slots = 8 double2 = 128 bytes (1 full cache line, 4 sectors!)
    // r in [0, H), slot in [0, W)
    return ((size_t)(r >> 2) * (size_t)(W >> 1) + (size_t)(slot >> 1)) * 8ULL + (size_t)((r & 3) * 2 + (slot & 1));
#else
    return (size_t)r * (size_t)W + (size_t)slot;
#endif
}

// ---- Digit-Reversal Helpers ----
template<int H>
__device__ __forceinline__ int dif_idx_to_freq(int idx) {
    if constexpr (H == 512) return ((idx & 7) << 6) | (idx & 0x38) | (idx >> 6);
    else if constexpr (H == 256) return ((idx & 7) << 5) | (((idx >> 3) & 7) << 2) | (idx >> 6);
    else if constexpr (H == 128) return ((idx & 7) << 4) | (((idx >> 3) & 7) << 1) | (idx >> 6);
    else return ((idx & 7) << 3) | (idx >> 3);
}
template<int H>
__device__ __forceinline__ int freq_to_dif_idx(int freq) {
    if constexpr (H == 512) return ((freq & 7) << 6) | (freq & 0x38) | (freq >> 6);
    else if constexpr (H == 256) return ((freq & 3) << 6) | (((freq >> 2) & 7) << 3) | (freq >> 5);
    else if constexpr (H == 128) return ((freq & 1) << 6) | (((freq >> 1) & 7) << 3) | (freq >> 4);
    else return ((freq & 7) << 3) | (freq >> 3);
}

template<int Rw, int Mw>
__device__ __forceinline__ int fftW_freq_to_dif_idx(uint32_t kc) {
    if constexpr (Rw == 1) return freq_to_dif_idx<Mw>(kc);
    else {
        uint32_t q = kc % (uint32_t)Rw;
        uint32_t mf = kc / (uint32_t)Rw;
        uint32_t m;
        if constexpr (Mw == 16) m = ((mf & 3u) << 2) | (mf >> 2);
        else if constexpr (Mw == 32) m = ((mf & 3u) << 3) | (mf >> 2);
        else m = ((mf & 7u) << 3) | (mf >> 3);
        return (int)(q * (uint32_t)Mw + m);
    }
}

__device__ __forceinline__ int slot_to_kc(int slot, int W) {
    if (slot == 0) return 0;
    if (slot == 1) return W >> 1;
    int p = slot >> 1;
    return (slot & 1) ? (W - p) : p;
}

// ---- Power-of-2 Smem FFT for H=256 (1-WARP / 32 THREADS, 100% LANE UTILIZATION, 0 BAR.SYNC!) ----
template<bool Inv>
__device__ __forceinline__ void fft256_warp_dif(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int lane) {
    // 4 x 8 x 8 using 32 lanes (100% active on ALL 3 stages, __syncwarp() only!)
    // Stage 1: radix-4 stride 64 (each lane handles t=lane and t=lane+32 -> 2 dft4s!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int t = lane + p * 32;
        uint32_t i0=swz_pow2(t), i1=swz_pow2(t+64), i2=swz_pow2(t+128), i3=swz_pow2(t+192);
        cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
            v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
        dft4<Inv>(v0, v1, v2, v3);
        cpx w1=__ldg(&twH[t]), w2=__ldg(&twH[(2*t)&255]), w3=__ldg(&twH[(3*t)&255]);
        if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
        v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
        sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
    }
    __syncwarp();
    // Stage 2: 4 x radix-8 stride 8 (32 lanes = 100% active!)
    {
        int b = lane >> 3, j = lane & 7, base = b * 64 + j;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(4*k*j) & 255]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    // Stage 3: 32 x radix-8 stride 1 (32 lanes = 100% active!)
    {
        int base = lane * 8;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
}

template<bool Inv>
__device__ __forceinline__ void fft256_warp_dit(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int lane) {
    {
        int base = lane * 8;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    {
        int b = lane >> 3, j = lane & 7, base = b * 64 + j;
        cpx v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
            if (k > 0) { cpx w = __ldg(&twH[(4*k*j) & 255]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
        }
        dft8<Inv>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
    }
    __syncwarp();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int t = lane + p * 32;
        uint32_t i0=swz_pow2(t), i1=swz_pow2(t+64), i2=swz_pow2(t+128), i3=swz_pow2(t+192);
        cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
            v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
        cpx w1=__ldg(&twH[t]), w2=__ldg(&twH[(2*t)&255]), w3=__ldg(&twH[(3*t)&255]);
        if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
        v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
        dft4<Inv>(v0, v1, v2, v3);
        sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
    }
}

// ---- Mixed-Radix fftW (64 threads, ZERO %W, 0-bank-conflict smem_idx_W!) ----
template<int Rw, int Mw>
__device__ __forceinline__ void fftW_fwd_dif(double* __restrict__ sx, double* __restrict__ sy,
                                             const cpx* __restrict__ twW, const cpx* __restrict__ twM, int tid) {
    if constexpr (Rw == 1 && Mw == 512) {
        {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twW[(k*tid) & 511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twW[(8*k*j) & 511]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Rw == 1 && Mw == 256) {
        if (tid < 32) fft256_warp_dif<false>(sx, sy, twW, tid);
    } else if constexpr (Rw == 1 && Mw == 64) {
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twW[(k*tid) & 63]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncwarp();
        if (tid < 8) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else {
        // Mixed radix: Rw in {3, 5, 9}, Mw in {16, 32, 64} -> q*j < Rw*Mw = W (ZERO %W!)
        if (tid < Mw) {
            cpx v[Rw];
            #pragma unroll
            for (int q = 0; q < Rw; ++q) { uint32_t i = smem_idx_W<Rw, Mw>(q * Mw + tid); v[q] = make_double2(sx[i], sy[i]); }
            if constexpr (Rw == 3) dft3<false>(v[0], v[1], v[2]);
            else if constexpr (Rw == 5) dft5<false>(v);
            else if constexpr (Rw == 9) dft9<false>(v);
            #pragma unroll
            for (int q = 1; q < Rw; ++q) v[q] = cmul(v[q], __ldg(&twW[q * tid]));
            #pragma unroll
            for (int q = 0; q < Rw; ++q) { uint32_t i = smem_idx_W<Rw, Mw>(q * Mw + tid); sx[i]=v[q].x; sy[i]=v[q].y; }
        }
        __syncthreads();
        constexpr int s1_per_q = (Mw == 16) ? 4 : 8;
        constexpr int n_tasks = Rw * s1_per_q;
        for (int task = tid; task < n_tasks; task += 64) {
            uint32_t q = (uint32_t)task / (uint32_t)s1_per_q;
            uint32_t lt = (uint32_t)task - q * (uint32_t)s1_per_q;
            uint32_t base = q * (uint32_t)Mw;
            if constexpr (Mw == 16) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base+lt), i1=smem_idx_W<Rw,Mw>(base+lt+4),
                         i2=smem_idx_W<Rw,Mw>(base+lt+8), i3=smem_idx_W<Rw,Mw>(base+lt+12);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                dft4<false>(v0, v1, v2, v3);
                v1=cmul(v1,__ldg(&twM[lt])); v2=cmul(v2,__ldg(&twM[2*lt])); v3=cmul(v3,__ldg(&twM[3*lt]));
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else if constexpr (Mw == 32) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base+lt), i1=smem_idx_W<Rw,Mw>(base+lt+8),
                         i2=smem_idx_W<Rw,Mw>(base+lt+16), i3=smem_idx_W<Rw,Mw>(base+lt+24);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                dft4<false>(v0, v1, v2, v3);
                v1=cmul(v1,__ldg(&twM[lt])); v2=cmul(v2,__ldg(&twM[2*lt])); v3=cmul(v3,__ldg(&twM[3*lt]));
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else { // Mw == 64
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+lt+k*8); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(k*lt)&63]));
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+lt+k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        }
        __syncthreads();
        constexpr int r2 = (Mw == 16) ? 4 : 8;
        constexpr int n_grp = (Rw * Mw) / r2;
        for (int g = tid; g < n_grp; g += 64) {
            uint32_t base = (uint32_t)g * (uint32_t)r2;
            if constexpr (r2 == 4) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base), i1=smem_idx_W<Rw,Mw>(base+1),
                         i2=smem_idx_W<Rw,Mw>(base+2), i3=smem_idx_W<Rw,Mw>(base+3);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                dft4<false>(v0, v1, v2, v3);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else {
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        }
    }
}

template<int Rw, int Mw>
__device__ __forceinline__ void fftW_inv_dit(double* __restrict__ sx, double* __restrict__ sy,
                                             const cpx* __restrict__ twW, const cpx* __restrict__ twM, int tid) {
    if constexpr (Rw == 1 && Mw == 512) {
        {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(8*k*j) & 511]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(k*tid) & 511]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (Rw == 1 && Mw == 256) {
        if (tid < 32) fft256_warp_dit<true>(sx, sy, twW, tid);
    } else if constexpr (Rw == 1 && Mw == 64) {
        if (tid < 8) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncwarp();
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(k*tid) & 63]));
            }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else {
        constexpr int r2 = (Mw == 16) ? 4 : 8;
        constexpr int n_grp = (Rw * Mw) / r2;
        for (int g = tid; g < n_grp; g += 64) {
            uint32_t base = (uint32_t)g * (uint32_t)r2;
            if constexpr (r2 == 4) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base), i1=smem_idx_W<Rw,Mw>(base+1),
                         i2=smem_idx_W<Rw,Mw>(base+2), i3=smem_idx_W<Rw,Mw>(base+3);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                dft4<true>(v0, v1, v2, v3);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else {
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        }
        __syncthreads();
        constexpr int s1_per_q = (Mw == 16) ? 4 : 8;
        constexpr int n_tasks = Rw * s1_per_q;
        for (int task = tid; task < n_tasks; task += 64) {
            uint32_t q = (uint32_t)task / (uint32_t)s1_per_q;
            uint32_t lt = (uint32_t)task - q * (uint32_t)s1_per_q;
            uint32_t base = q * (uint32_t)Mw;
            if constexpr (Mw == 16) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base+lt), i1=smem_idx_W<Rw,Mw>(base+lt+4),
                         i2=smem_idx_W<Rw,Mw>(base+lt+8), i3=smem_idx_W<Rw,Mw>(base+lt+12);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                v1=cmul_conj(v1,__ldg(&twM[lt])); v2=cmul_conj(v2,__ldg(&twM[2*lt])); v3=cmul_conj(v3,__ldg(&twM[3*lt]));
                dft4<true>(v0, v1, v2, v3);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else if constexpr (Mw == 32) {
                uint32_t i0=smem_idx_W<Rw,Mw>(base+lt), i1=smem_idx_W<Rw,Mw>(base+lt+8),
                         i2=smem_idx_W<Rw,Mw>(base+lt+16), i3=smem_idx_W<Rw,Mw>(base+lt+24);
                cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                    v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
                v1=cmul_conj(v1,__ldg(&twM[lt])); v2=cmul_conj(v2,__ldg(&twM[2*lt])); v3=cmul_conj(v3,__ldg(&twM[3*lt]));
                dft4<true>(v0, v1, v2, v3);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
            } else {
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t i = smem_idx_W<Rw,Mw>(base+lt+k*8); v[k] = make_double2(sx[i], sy[i]);
                    if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twM[(k*lt)&63]));
                }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = smem_idx_W<Rw,Mw>(base+lt+k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        }
        __syncthreads();
        if (tid < Mw) {
            cpx v[Rw];
            #pragma unroll
            for (int q = 0; q < Rw; ++q) {
                uint32_t i = smem_idx_W<Rw,Mw>(q * Mw + tid); v[q] = make_double2(sx[i], sy[i]);
                if (q > 0) v[q] = cmul_conj(v[q], __ldg(&twW[q * tid]));
            }
            if constexpr (Rw == 3) dft3<true>(v[0], v[1], v[2]);
            else if constexpr (Rw == 5) dft5<true>(v);
            else if constexpr (Rw == 9) dft9<true>(v);
            #pragma unroll
            for (int q = 0; q < Rw; ++q) { uint32_t i = smem_idx_W<Rw,Mw>(q * Mw + tid); sx[i]=v[q].x; sy[i]=v[q].y; }
        }
    }
}

// ---- Parameters (Compact, L1-Pinned) ----
struct IbdwtParams {
    uint64_t k;
    double inv_k;        // 1.0 / (double)k for exact 0-MUFU top-fold!
    uint32_t L, W, H, B;
    uint32_t b_lo;
    double base_lo, base_hi, inv_base_lo, inv_base_hi;
    uint32_t top_t, top_m;
    const double2* __restrict__ Wc_iwc; // [W]:   (w_{2cH} in [1,2), inv_scale / w_{2cH})
    const double2* __restrict__ Wr_iwr; // [2*H]: (w_{rp}  in [1,2), 1.0 / w_{rp})
    // Row-major packed 4-bit-per-(r,c) mask:
    //   nibble = (r*W + c) -> bit 0: big(j0), bit 1: big(j1), bit 2: adj_half(j0), bit 3: adj_half(j1)
    //   100% coalesced (1 sector/warp -> 256 KB/sq vs 8 MB/sq in v1!) & 100% exact for ALL k>=1!
    const uint32_t* __restrict__ rc_flags;
    const int* __restrict__ r_start;     // [B+1] prefix-balanced!
    const int* __restrict__ row_to_blk;  // [H]
    const uint16_t* __restrict__ slot_to_si; // [W] precomputed slot -> smem_idx!
    const uint16_t* __restrict__ slot_to_kc_tbl; // [W] (supports conflict-free pair permutation!)
};

__device__ __forceinline__ void atomicMaxDoublePos(uint64_t* addr, double val) {
    uint64_t bits = __double_as_longlong(val);
    if (bits > *(const volatile uint64_t*)addr) {
        atomicMax(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(bits));
    }
}

// ============================================================================
// KERNEL 2 (v2): ZERO-SPILL, 2x-OCCUPANCY, ALGEBRAIC REAL-SPLIT tailSquare
//   - H == 512: 128 threads/blk (64t col a || 64t col b), BAR=6, 0 STK spill, 4 blks/SM = 16 warps/SM!
//   - H == 256: 64 threads/blk (32t col a || 32t col b), BAR=4, 100% 32/32 lane util, 8 blks/SM!
//   - Uses algebraic identity:
//       U^2 + V^2 = 2*(S^2 + T^2), (U^2 - V^2)*conj(w) = 4*S*Dd (cmul_conj CANCELS OUT!)
//     -> -28% Step-3 FP64 insns, 52% DFMA, and inv_scale = k / (2.0 * L)!
// ============================================================================
__device__ __forceinline__ void algebraic_real_split_sq(cpx A, cpx B, cpx w, cpx& Za_out, cpx& Zb_out) {
    cpx S = cadd(A, B), Dd = csub(A, B);
    cpx T = cmul(w, Dd);
    double sr  = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
    double im  = fma(S.x, S.y, T.x * T.y);
    double im2 = im + im;
    double dr  = fma(S.x, Dd.x, -S.y * Dd.y);
    double di  = fma(S.x, Dd.y,  S.y * Dd.x);
    Za_out = make_double2(fma( 2.0, dr, sr), fma(2.0, di,  im2));
    Zb_out = make_double2(fma(-2.0, dr, sr), fma(2.0, di, -im2)); // already conjugated!
}

// Volta sm_70 EXCLUSIVE: H == 512 Tp=4 512-thread Col-128B tailSquare using 64 KB Opt-In Dynamic Smem!
// 8 contiguous slots/row = 128B EXACT FULL CACHE LINE BURSTS (729.1 GB/s HBM2 vs 678.8 GB/s Tp=2!)
// 8 independent 64-thread columns via PTX bar.sync 1..8 -> 1 blk/SM = 16 warps/SM (4 warps/sub-partition), 128 regs, 0 spill!
__global__ __launch_bounds__(512, 1) void tailSquare_512_tp4_kernel(
    cpx* __restrict__ D,
    const cpx* __restrict__ DeltaU0,
    const cpx* __restrict__ DeltaU1,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    IbdwtParams P)
{
    extern __shared__ double smem[]; // 65536 bytes: smem_x[4096] + smem_y[4096]
    double* smem_x = smem;
    double* smem_y = smem + 4096;

    const int W = (int)P.W;
    const int base_slot = blockIdx.x * 8;
    const int col8 = threadIdx.x >> 6; // 0..7
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col8 >> 1; // 0..3
    const int side = col8 & 1;         // 0..1
    const int pair_id = blockIdx.x * 4 + pair_in_blk;
    const int bar_id = col8 + 1;       // 1..8

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx  = smem_x + col8 * 512;
    double* sy  = smem_y + col8 * 512;

    // 1. COOPERATIVE 128B-COALESCED Load (8 adjacent lanes read 8 contiguous slots = 128B = 1 EXACT CACHE LINE!)
    // 512 threads = 64 rows x 8 cols per iter -> 8 iters covers all 512 rows!
    {
        const int c8 = threadIdx.x & 7;      // 0..7 (8 contiguous slots = 128B burst!)
        const int r_base = threadIdx.x >> 3; // 0..63
        const int c_slot = base_slot + c8;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = smem_x + c8 * 512;
        double* csy = smem_y + c8 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&P.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            val = cmul(val, cur_tw);
            uint32_t si = swz_pow2(r);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    // 2. Parallel Forward 512-pt DIF on all 8 columns (independent bar.sync 1..8!)
    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 3. Algebraic Real-Split Pointwise Squaring (all 512 threads across all 4 pairs!)
    if (pair_id == 0) {
        const int kc = (int)__ldg(&P.slot_to_kc_tbl[side]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            uint32_t s0 = swz_pow2(freq_to_dif_idx<512>(kr));
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s256 = swz_pow2(freq_to_dif_idx<512>(256));
                cpx A256 = make_double2(sx[s256], sy[s256]);
                algebraic_real_split_sq(A256, cconj(A256), cmul(w_col, __ldg(&tw2H[256])), Za, Zb);
                sx[s256] = Za.x; sy[s256] = Za.y;
            } else {
                int kr_m = (side == 0) ? (512 - kr) : (511 - kr);
                uint32_t sm = swz_pow2(freq_to_dif_idx<512>(kr_m));
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
                algebraic_real_split_sq(A, B, w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int kc_a = (int)__ldg(&P.slot_to_kc_tbl[pair_id * 2]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx ^ 511);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    // 4. Parallel Inverse 512-pt DIT on all 8 columns (bar.sync 1..8!)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8 * k * j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k * tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 5. COOPERATIVE 128B-COALESCED Inverse Twiddle + Store!
    {
        const int c8 = threadIdx.x & 7;
        const int r_base = threadIdx.x >> 3;
        const int c_slot = base_slot + c8;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = smem_x + c8 * 512;
        double* csy = smem_y + c8 * 512;
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_pow2(r);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
            if (k < 7) cur_inv = cmul(cur_inv, step);
        }
    }
}

// H == 512 Tp=2 256-thread Col-64B tailSquare: 4 contiguous slots/row = 64B HBM2 bursts (442 GB/s vs 263 GB/s!)
// 32 KB smem (2 blks/SM = 16 warps/SM!), 4 independent 64-thread columns via PTX bar.sync 1..4!
__global__ __launch_bounds__(256, 2) void tailSquare_512_tp2_kernel(
    cpx* __restrict__ D,
    const cpx* __restrict__ DeltaU0,
    const cpx* __restrict__ DeltaU1,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H,
    TwiddleTable tw2Nc,
    IbdwtParams P)
{
    __shared__ double smem_x[2048]; // 4 columns x 512 = 16 KB
    __shared__ double smem_y[2048]; // 4 columns x 512 = 16 KB -> 32 KB total (2 blks/SM = 16 warps/SM!)

    const int W = (int)P.W;
    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 6; // 0..3 (which of the 4 columns this 64-thread group FFTs)
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col4 >> 1; // 0 or 1
    const int side = col4 & 1;         // 0 or 1
    const int pair_id = blockIdx.x * 2 + pair_in_blk;
    const int bar_id = col4 + 1;       // 1..4

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx  = smem_x + col4 * 512;
    double* sy  = smem_y + col4 * 512;

    // 1. COOPERATIVE 64B-COALESCED Load (4 adjacent lanes read 4 contiguous slots = 64B = 2 full HBM2 sectors!)
    // 256 threads = 64 rows x 4 cols per loop iter -> 8 iters covers all 512 rows!
    {
        const int c4 = threadIdx.x & 3;     // 0..3 (4 contiguous slots -> 64B burst!)
        const int r_base = threadIdx.x >> 2; // 0..63
        const int c_slot = base_slot + c4;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
            int tag = __ldg(&P.row_to_blk[r]);
            if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag + 1000) - 1) * W + c_slot]));
            val = cmul(val, cur_tw);
            uint32_t si = swz_pow2(r);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    // 2. Parallel Forward 512-pt DIF on all 4 columns (independent bar.sync 1..4!)
    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 3. Algebraic Real-Split Pointwise Squaring (all 256 threads across both pairs!)
    if (pair_id == 0) {
        const int kc = (int)__ldg(&P.slot_to_kc_tbl[side]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            uint32_t s0 = swz_pow2(freq_to_dif_idx<512>(kr));
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                uint32_t s256 = swz_pow2(freq_to_dif_idx<512>(256));
                cpx A256 = make_double2(sx[s256], sy[s256]);
                algebraic_real_split_sq(A256, cconj(A256), cmul(w_col, __ldg(&tw2H[256])), Za, Zb);
                sx[s256] = Za.x; sy[s256] = Za.y;
            } else {
                int kr_m = (side == 0) ? (512 - kr) : (511 - kr);
                uint32_t sm = swz_pow2(freq_to_dif_idx<512>(kr_m));
                cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
                algebraic_real_split_sq(A, B, w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int kc_a = (int)__ldg(&P.slot_to_kc_tbl[pair_id * 2]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx ^ 511);
            cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
            algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y; sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads();

    // 4. Parallel Inverse 512-pt DIT on all 4 columns (independent bar.sync 1..4!)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8 * k * j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k * tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();

    // 5. COOPERATIVE 64B-COALESCED Inverse Twiddle + Store!
    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_pow2(r);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
            if (k < 7) cur_inv = cmul(cur_inv, step);
        }
    }
}

// H == 512 specialized 128-thread parallel tailSquare (0 STK spill, cooperative 128B TILE_4X2 loads/stores!)
__global__ __launch_bounds__(128, 3) void tailSquare_512_kernel(
    cpx* __restrict__ D,
    const cpx* __restrict__ DeltaU0,
    const cpx* __restrict__ DeltaU1,
    const cpx* __restrict__ twH,    // [512] order 512
    const cpx* __restrict__ tw2H,   // [512] order 1024 (8 KB, 100% L1!)
    TwiddleTable tw2Nc,             // order L = 2*Nc
    IbdwtParams P)
{
    __shared__ double smem_x[1024];
    __shared__ double smem_y[1024];

    const int pair_id = blockIdx.x;
    const int side = threadIdx.x >> 6; // 0 = col a, 1 = col b
    const int tid = threadIdx.x & 63;
    const int W = (int)P.W;
    const int slot = pair_id * 2 + side;
    const int kc = (int)__ldg(&P.slot_to_kc_tbl[slot]);
    const int bar_id = side + 1;

    double* sxa = smem_x;
    double* sya = smem_y;
    double* sxb = smem_x + 512;
    double* syb = smem_y + 512;
    double* sx = side ? sxb : sxa;
    double* sy = side ? syb : sya;

    // 1. COOPERATIVE 128B-COALESCED Load + Carry Patch + 4-step Geometric Twiddle!
    // Adjacent lanes (2t, 2t+1) read (r=t, slot_a) & (r=t, slot_b) -> 4 FULL 128B cache lines/warp in TILE_4X2!
    {
        const int c_side = threadIdx.x & 1;       // 0 = slot_a, 1 = slot_b
        const int r_base = threadIdx.x >> 1;      // 0 .. 63 (adjacent pairs share r_base -> 32B/128B coalesced!)
        const int c_slot = pair_id * 2 + c_side;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx val = __ldg(&D[D_offset(r, c_slot, W)]);
#if !INPLACE_CARRY_PATCH
            int tag = __ldg(&P.row_to_blk[r]);
            if (tag >= 0) {
                val = cadd(val, __ldg(&DeltaU0[tag * W + c_slot]));
            } else if (tag <= -1000) {
                int b = -(tag + 1000) - 1;
                val = cadd(val, __ldg(&DeltaU1[b * W + c_slot]));
            }
#endif
            val = cmul(val, cur_tw);
            uint32_t si = swz_pow2(r);
            csx[si] = val.x; csy[si] = val.y;
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads(); // Sync before column-split FFT

    // 2. Forward Stage 1 (radix-8 stride 64)
    cpx v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]); }
    dft8<false>(v);
    #pragma unroll
    for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k * tid) & 511]));
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t si = swz_pow2(tid + k * 64);
        sx[si] = v[k].x; sy[si] = v[k].y;
    }
    bar_sync_64(bar_id); // Half-block barrier 1

    // 2. Forward Stage 2 (radix-8 stride 8)
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8 * k * j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id); // Half-block barrier 2

    // 3. Forward Stage 3 (radix-8 stride 1)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads(); // Full barrier 1 (exchange between col a & col b)

    // 4. Algebraic Real-Split Pointwise Squaring (all 128 threads, factored tw2H -> 0 tw2Nc loads inside loop!)
    if (pair_id == 0) {
        // Self-mirrored columns: side=0 -> kc=0 (kr <-> (512-kr)&511), side=1 -> kc=W/2 (kr <-> 511-kr)
        // Process each mirror pair ONCE in-place (kr < 256 -> 4 pairs/thread, ZERO out_a/out_b arrays!)
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc)); // -i * omega_{2Nc}^{kc}
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64; // 0 .. 255
            int idx = freq_to_dif_idx<512>(kr);
            uint32_t s0 = swz_pow2(idx);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            if (side == 0 && kr == 0) {
                // Handle both kr=0 (self-paired) and kr=256 (self-paired) here!
                cpx A0 = make_double2(sx[s0], sy[s0]);
                cpx Za, Zb;
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;

                int idx256 = freq_to_dif_idx<512>(256);
                uint32_t s256 = swz_pow2(idx256);
                cpx A256 = make_double2(sx[s256], sy[s256]);
                cpx w256 = cmul(w_col, __ldg(&tw2H[256]));
                algebraic_real_split_sq(A256, cconj(A256), w256, Za, Zb);
                sx[s256] = Za.x; sy[s256] = Za.y;
            } else {
                int kr_m = (side == 0) ? (512 - kr) : (511 - kr);
                int idx_m = freq_to_dif_idx<512>(kr_m);
                uint32_t sm = swz_pow2(idx_m);
                cpx A = make_double2(sx[s0], sy[s0]);
                cpx B = make_double2(sx[sm], -sy[sm]);
                cpx Za, Zb;
                algebraic_real_split_sq(A, B, w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        // General pair: kc_a = p, kc_b = W - p (all 128 threads: side=0 handles e=0,2,4,6; side=1 handles e=1,3,5,7!)
        const int kc_a = (int)__ldg(&P.slot_to_kc_tbl[pair_id * 2]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            int idx_m = idx ^ 511; // EXACT identity for H=512: freq_to_dif_idx(511 - kr) == idx ^ 511!
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
            cpx A = make_double2(sxa[s0], sya[s0]);
            cpx B = make_double2(sxb[sm], -syb[sm]);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            cpx Za, Zb;
            algebraic_real_split_sq(A, B, w, Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y;
            sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads(); // Full barrier 2

    // 5. Inverse Stage 1 (radix-8 stride 1)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); v[k] = make_double2(sx[si], sy[si]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id); // Half-block barrier 3

    // 6. Inverse Stage 2 (radix-8 stride 8)
    {
        int b = tid >> 3, j = tid & 7, base = b * 64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(base + k * 8); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8 * k * j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(base + k * 8); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    bar_sync_64(bar_id); // Half-block barrier 4

    // 7. Inverse Stage 3 -> COOPERATIVE 128B-COALESCED Inverse Twiddle + Store!
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t si = swz_pow2(tid + k * 64); v[k] = make_double2(sx[si], sy[si]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k * tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t si = swz_pow2(tid + k * 64); sx[si] = v[k].x; sy[si] = v[k].y; }
    }
    __syncthreads();
    {
        const int c_side = threadIdx.x & 1;
        const int r_base = threadIdx.x >> 1;
        const int c_slot = pair_id * 2 + c_side;
        const int c_kc = (int)__ldg(&P.slot_to_kc_tbl[c_slot]);
        double* csx = c_side ? sxb : sxa;
        double* csy = c_side ? syb : sya;
        cpx cur_inv = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_pow2(r);
            D[D_offset(r, c_slot, W)] = cmul_conj(make_double2(csx[si], csy[si]), cur_inv);
            if (k < 7) cur_inv = cmul(cur_inv, step);
        }
    }
}

// H == 256 specialized 64-thread 1-warp/column tailSquare (Tp=1, BAR = 2 FULL BARRIERS TOTAL, 0 FFT BAR, 0 SPILL!)
__global__ __launch_bounds__(64, 6) void tailSquare_256_kernel(
    cpx* __restrict__ D,
    const cpx* __restrict__ DeltaU0,
    const cpx* __restrict__ DeltaU1,
    const cpx* __restrict__ twH,    // [256]
    const cpx* __restrict__ tw2H,   // [256] (4 KB, 100% L1!)
    TwiddleTable tw2Nc,
    IbdwtParams P)
{
    __shared__ double smem_x[512];
    __shared__ double smem_y[512];

    const int pair_id = blockIdx.x;
    const int side = threadIdx.x >> 5; // 0 = warp 0 (col a), 1 = warp 1 (col b)
    const int lane = threadIdx.x & 31;
    const int W = (int)P.W;
    const int slot = pair_id * 2 + side;
    const int kc = (int)__ldg(&P.slot_to_kc_tbl[slot]);

    double* sxa = smem_x;
    double* sya = smem_y;
    double* sxb = smem_x + 256;
    double* syb = smem_y + 256;
    double* sx = side ? sxb : sxa;
    double* sy = side ? syb : sya;

    // 1. Load + Carry Patch + 4-step Geometric Twiddle (each warp loads its column, 8 rows/lane -> 0 BAR!)
    const cpx t0   = tw_get(tw2Nc, 2u * (uint32_t)lane * (uint32_t)kc);
    const cpx step = tw_get(tw2Nc, 64u * (uint32_t)kc);
    cpx cur_tw = t0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = lane + k * 32;
        cpx val = __ldg(&D[D_offset(r, slot, W)]);
#if !INPLACE_CARRY_PATCH
        int tag = __ldg(&P.row_to_blk[r]);
        if (tag >= 0) {
            val = cadd(val, __ldg(&DeltaU0[tag * W + slot]));
        } else if (tag <= -1000) {
            int b = -(tag + 1000) - 1;
            val = cadd(val, __ldg(&DeltaU1[b * W + slot]));
        }
#endif
        val = cmul(val, cur_tw);
        uint32_t si = swz_pow2(r);
        sx[si] = val.x; sy[si] = val.y;
        if (k < 7) cur_tw = cmul(cur_tw, step);
    }
    __syncwarp();

    // 2. 1-warp Forward 256-pt DIF (100% 32/32 lanes active, 0 BAR.SYNC!)
    fft256_warp_dif<false>(sx, sy, twH, lane);
    __syncthreads(); // Full barrier 1

    // 3. Algebraic Real-Split Pointwise Squaring (all 64 threads)
    if (pair_id == 0) {
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = lane + e * 32; // 0 .. 127
            int idx = freq_to_dif_idx<256>(kr);
            uint32_t s0 = swz_pow2(idx);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            if (side == 0 && kr == 0) {
                cpx A0 = make_double2(sx[s0], sy[s0]);
                cpx Za, Zb;
                algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;

                int idx128 = freq_to_dif_idx<256>(128);
                uint32_t s128 = swz_pow2(idx128);
                cpx A128 = make_double2(sx[s128], sy[s128]);
                cpx w128 = cmul(w_col, __ldg(&tw2H[128]));
                algebraic_real_split_sq(A128, cconj(A128), w128, Za, Zb);
                sx[s128] = Za.x; sy[s128] = Za.y;
            } else {
                int kr_m = (side == 0) ? (256 - kr) : (255 - kr);
                int idx_m = freq_to_dif_idx<256>(kr_m);
                uint32_t sm = swz_pow2(idx_m);
                cpx A = make_double2(sx[s0], sy[s0]);
                cpx B = make_double2(sx[sm], -sy[sm]);
                cpx Za, Zb;
                algebraic_real_split_sq(A, B, w, Za, Zb);
                sx[s0] = Za.x; sy[s0] = Za.y;
                sx[sm] = Zb.x; sy[sm] = Zb.y;
            }
        }
    } else {
        const int kc_a = (int)__ldg(&P.slot_to_kc_tbl[pair_id * 2]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = side; e < 8; e += 2) {
            int idx = lane + e * 32;
            int kr = dif_idx_to_freq<256>(idx);
            int idx_m = idx ^ 255; // EXACT identity for H=256!
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
            cpx A = make_double2(sxa[s0], sya[s0]);
            cpx B = make_double2(sxb[sm], -syb[sm]);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            cpx Za, Zb;
            algebraic_real_split_sq(A, B, w, Za, Zb);
            sxa[s0] = Za.x; sya[s0] = Za.y;
            sxb[sm] = Zb.x; syb[sm] = Zb.y;
        }
    }
    __syncthreads(); // Full barrier 2

    // 4. 1-warp Inverse 256-pt DIT (0 BAR.SYNC!)
    fft256_warp_dit<true>(sx, sy, twH, lane);
    __syncwarp();

    // 5. Inverse 4-step Geometric Twiddle + Store!
    cpx cur_inv = t0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = lane + k * 32;
        uint32_t si = swz_pow2(r);
        D[D_offset(r, slot, W)] = cmul_conj(make_double2(sx[si], sy[si]), cur_inv);
        if (k < 7) cur_inv = cmul(cur_inv, step);
    }
}

// Small H == 64 tailSquare (for n=90001 verification)
__global__ void tailSquare_64_kernel(
    cpx* __restrict__ D, const cpx* __restrict__ DeltaU0, const cpx* __restrict__ DeltaU1,
    const cpx* __restrict__ twH, const cpx* __restrict__ tw2H, TwiddleTable tw2Nc, IbdwtParams P)
{
    __shared__ double smem_x[128];
    __shared__ double smem_y[128];
    const int pair_id = blockIdx.x, side = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (int)P.W, slot = pair_id * 2 + side;
    const int kc = (int)__ldg(&P.slot_to_kc_tbl[slot]);
    double *sxa = smem_x, *sya = smem_y, *sxb = smem_x + 64, *syb = smem_y + 64;
    double *sx = side ? sxb : sxa, *sy = side ? syb : sya;

    for (int k = 0; k < 2; ++k) {
        int r = lane + k * 32;
        cpx val = __ldg(&D[D_offset(r, slot, W)]);
#if !INPLACE_CARRY_PATCH
        int tag = __ldg(&P.row_to_blk[r]);
        if (tag >= 0) val = cadd(val, __ldg(&DeltaU0[tag * W + slot]));
        else if (tag <= -1000) val = cadd(val, __ldg(&DeltaU1[(-(tag+1000)-1) * W + slot]));
#endif
        val = cmul(val, tw_get(tw2Nc, 2u * (uint32_t)r * (uint32_t)kc));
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
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        int kr = lane;
        int idx = freq_to_dif_idx<64>(kr); uint32_t s0 = swz_pow2(idx);
        cpx w = cmul(w_col, __ldg(&tw2H[kr]));
        if (side == 0 && kr == 0) {
            cpx A0 = make_double2(sx[s0], sy[s0]), Za, Zb;
            algebraic_real_split_sq(A0, cconj(A0), w, Za, Zb);
            sx[s0] = Za.x; sy[s0] = Za.y;
            uint32_t s32 = swz_pow2(freq_to_dif_idx<64>(32));
            cpx A32 = make_double2(sx[s32], sy[s32]);
            algebraic_real_split_sq(A32, cconj(A32), cmul(w_col, __ldg(&tw2H[32])), Za, Zb);
            sx[s32] = Za.x; sy[s32] = Za.y;
        } else {
            int kr_m = (side == 0) ? (64 - kr) : (63 - kr);
            uint32_t sm = swz_pow2(freq_to_dif_idx<64>(kr_m));
            cpx A = make_double2(sx[s0], sy[s0]), B = make_double2(sx[sm], -sy[sm]), Za, Zb;
            algebraic_real_split_sq(A, B, w, Za, Zb);
            sx[s0] = Za.x; sy[s0] = Za.y; sx[sm] = Zb.x; sy[sm] = Zb.y;
        }
    } else {
        const int kc_a = (int)__ldg(&P.slot_to_kc_tbl[pair_id * 2]);
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        int idx = lane + side * 32;
        int kr = dif_idx_to_freq<64>(idx), idx_m = idx ^ 63;
        uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
        cpx A = make_double2(sxa[s0], sya[s0]), B = make_double2(sxb[sm], -syb[sm]), Za, Zb;
        algebraic_real_split_sq(A, B, cmul(w_col, __ldg(&tw2H[kr])), Za, Zb);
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
        D[D_offset(r, slot, W)] = cmul_conj(make_double2(sx[si], sy[si]), tw_get(tw2Nc, 2u * (uint32_t)r * (uint32_t)kc));
    }
}

// ============================================================================
// KERNEL 1 (v2): TRUE 2-KERNEL carryFused (with Fused Boundary Carry FFT Epilogue!)
//   - ZERO fftCarry kernel launch! ZERO d_carryOut_ traffic!
//   - Hoisted 0-MUFU exact FP64-reciprocal top-fold (Top2=false for all production sizes -> ~1000 insns!)
//   - Pure FP64 magic-number rounding + carry (0 F2I/I2F, 0 64-bit shifts in hot loop!)
//   - Row-major 4-bit rc_flags (32x less L2 traffic!) & hoisted double2 Wc_iwc[c]!
// ============================================================================
__device__ __noinline__ void fold_top_2digit_slow(int64_t v0, int64_t v1, int b0, uint64_t k_u64, unsigned top_m,
                                                  int64_t& d0_out, int64_t& d1_out, int64_t& carry_out) {
    __int128 Hv = ((__int128)v1 << b0) + (__int128)v0;
    __int128 lo = Hv & (((__int128)1 << top_m) - 1);
    __int128 hi = Hv >> top_m;
    __int128 kk = (__int128)k_u64;
    __int128 q = (hi >= 0) ? (hi / kk) : -((-hi + kk - 1) / kk);
    __int128 top = lo + ((hi - q * kk) << top_m);
    __int128 span = kk << top_m;
    if (2 * top >= span) { top -= span; q += 1; }
    __int128 qq = (top + ((__int128)1 << (b0 - 1))) >> b0;
    d0_out = (int64_t)(top - (qq << b0));
    d1_out = (int64_t)qq;
    carry_out = (int64_t)q;
}

// 2-Row Software-Pipelined 128-thread carryFused for W=512 (Rw=1, Mw=512, Top2=false):
//   H0 (threads 0..63):   Load(D[r]) + Inv_DIT(512) + Unweight/Round/Carry/Reweight(r) [bar.sync 1, 64]
//   H1 (threads 64..127): Fwd_DIF(512) + Store(D[r-1])                                 [bar.sync 2, 64]
// Overlaps HBM2 loads with HBM2 stores AND doubles active warps/SM at B=56..112!
// Double-buffered smem: 2 x 8KB + 4KB s_carry = 20 KB -> 3 blks/SM = 12 warps/SM!
template<bool TrackErr>
__global__ __launch_bounds__(128, CF512_MINBLKS) void carryFused_pipe512_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ DeltaU0,
    cpx* __restrict__ DeltaU1,
    uint64_t* __restrict__ d_max_err,
    const cpx* __restrict__ twW,
    IbdwtParams P)
{
    __shared__ double bx[2][512];
    __shared__ double by[2][512];
    __shared__ double s_carry[512];

    const int b = blockIdx.x;
    const int side = threadIdx.x >> 6; // 0 = H0 (Inv+Carry), 1 = H1 (Fwd+Store)
    const int tid  = threadIdx.x & 63;
    const int r0 = P.r_start[b], r1 = P.r_start[b + 1];
    const int nrows = r1 - r0;
    const int H = (int)P.H, B = (int)P.B;
    double local_max_err = 0.0;

    auto do_load_inv_carry = [&](int r, int buf, bool first_row) {
        double* sx = bx[buf]; double* sy = by[buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = tid + e * 64;
            cpx v = __ldg(&D[D_offset(r, slot, 512)]);
            uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
            sx[si] = v.x; sy[si] = v.y;
        }
        bar_sync_64(1);
        // Inv 512-pt DIT with bar_sync_64(1)
        cpx v[8];
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<true>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_sync_64(1);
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
        bar_sync_64(1);
        // Fused Inv Stage 3 + Unweight/Round/Carry/Reweight! (ZERO smem round-trip between Stage 3 and Carry!)
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twW[(k*tid) & 511]));
            }
            dft8<true>(v);
            const double2 wr0 = __ldg(&P.Wr_iwr[r * 2]);
            const double2 wr1 = __ldg(&P.Wr_iwr[r * 2 + 1]);
            const int flag_row_base = r * 512;
            double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0, last_w0 = 0.0, last_w1 = 0.0;
            uint32_t last_nib = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = tid + k * 64;
                int fpos = flag_row_base + c;
                uint32_t nib = (__ldg(&P.rc_flags[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                double2 wc = __ldg(&P.Wc_iwc[c]);
                double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
                if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
                if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
                double cin = first_row ? 0.0 : s_carry[c];
                double r_0, r_1;
                if constexpr (TrackErr) {
                    double t0 = v[k].x * iw0, t1 = v[k].y * iw1;
                    r_0 = __dadd_rn(__dadd_rn(t0, RND_BIG), -RND_BIG);
                    r_1 = __dadd_rn(__dadd_rn(t1, RND_BIG), -RND_BIG);
                    if (!(fabs(t0) < 2.25e15 && fabs(t1) < 2.25e15)) local_max_err = 1.0;
                    else local_max_err = fmax(local_max_err, fmax(fabs(t0 - r_0), fabs(t1 - r_1)));
                } else {
                    r_0 = __dadd_rn(__fma_rn(v[k].x, iw0, RND_BIG), -RND_BIG);
                    r_1 = __dadd_rn(__fma_rn(v[k].y, iw1, RND_BIG), -RND_BIG);
                }
                if (k == 7) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; last_w0 = w0; last_w1 = w1; last_nib = nib; }
                double base0 = (nib & 1u) ? P.base_hi : P.base_lo, invb0 = (nib & 1u) ? P.inv_base_hi : P.inv_base_lo;
                double base1 = (nib & 2u) ? P.base_hi : P.base_lo, invb1 = (nib & 2u) ? P.inv_base_hi : P.inv_base_lo;
                double vv0 = r_0 + cin;
                double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
                double d0 = __fma_rn(-q0, base0, vv0);
                double vv1 = r_1 + q0;
                double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
                double d1 = __fma_rn(-q1, base1, vv1);
                s_carry[c] = q1;
                uint32_t si = swz_pow2(c);
                sx[si] = d0 * w0; sy[si] = d1 * w1;
            }
            if (__builtin_expect(r == H - 1 && tid == 63 && P.top_t < P.L, 0)) {
                int b0 = (int)P.b_lo + (int)(last_nib & 1u);
                int64_t v0 = llrint(last_r0) + llrint(last_cin), v1 = llrint(last_r1);
                int64_t q0 = (v0 + (1LL << (b0 - 1))) >> b0;
                int64_t d0_out = v0 - (int64_t)((uint64_t)q0 << b0);
                int64_t Hv = v1 + q0;
                unsigned m = P.top_m;
                int64_t lo = Hv & ((1LL << m) - 1LL), hi = Hv >> m, kk = (int64_t)P.k;
                int64_t q = llrint((double)hi * P.inv_k);
                int64_t rem = hi - q * kk;
                if (rem < 0) { rem += kk; q -= 1; } else if (rem >= kk) { rem -= kk; q += 1; }
                int64_t top = lo + (int64_t)((uint64_t)rem << m), span = (int64_t)((uint64_t)kk << m);
                if (2 * top >= span) { top -= span; q += 1; }
                uint32_t si = swz_pow2(511);
                sx[si] = (double)d0_out * last_w0; sy[si] = (double)top * last_w1;
                s_carry[511] = (double)q;
            }
        }
    };

    auto do_fwd_store = [&](int buf, cpx* dst_ptr, int dst_row, bool is_D, int bar_id) {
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
        bar_sync_64(bar_id);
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
        bar_sync_64(bar_id);
        {
            int base = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<false>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        bar_sync_64(bar_id);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = tid + e * 64;
            uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
            if (is_D) dst_ptr[D_offset(dst_row, slot, 512)] = make_double2(sx[si], sy[si]);
            else      dst_ptr[(size_t)dst_row * 512 + slot] = make_double2(sx[si], sy[si]);
        }
    };

    // Prologue: H0 runs row r0 -> buf 0
    if (side == 0) do_load_inv_carry(r0, 0, true);
    __syncthreads();

    // Pipelined steady-state: H1 finishes row r0+s in buf (s&1) WHILE H0 processes row r0+s+1 in buf ((s+1)&1)!
    for (int s = 0; s < nrows - 1; ++s) {
        int cur = s & 1, nxt = cur ^ 1;
        if (side == 1) do_fwd_store(cur, D, r0 + s, true, 2);
        else           do_load_inv_carry(r0 + s + 1, nxt, false);
        __syncthreads();
    }

    // Epilogue Stage 1: H1 finishes last row r1-1 WHILE H0 prepares & runs DeltaU0[b_dst] IN PARALLEL!!
    const int last_buf = (nrows - 1) & 1;
    const int ep_buf   = last_buf ^ 1;
    const int b_dst = (b + 1 == B) ? 0 : (b + 1);
    const int r_dst = P.r_start[b_dst];

    if (side == 1) {
        do_fwd_store(last_buf, D, r1 - 1, true, 2);
    } else {
        const double2 wr0_d = __ldg(&P.Wr_iwr[r_dst * 2]);
        const double2 wr1_d = __ldg(&P.Wr_iwr[r_dst * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = tid + e * 64;
            int c_dst = (b + 1 == B) ? ((c + 1 == 512) ? 0 : (c + 1)) : c;
            double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
            int fpos0 = r_dst * 512 + c_dst;
            uint32_t nib0 = (__ldg(&P.rc_flags[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;
            double C = s_carry[c];
            double base0 = (nib0 & 1u) ? P.base_hi : P.base_lo, invb0 = (nib0 & 1u) ? P.inv_base_hi : P.inv_base_lo;
            double base1 = (nib0 & 2u) ? P.base_hi : P.base_lo, invb1 = (nib0 & 2u) ? P.inv_base_hi : P.inv_base_lo;
            double q0 = __dadd_rn(__fma_rn(C,  invb0, RND_BIG), -RND_BIG);
            double c0 = __fma_rn(-q0, base0, C);
            double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
            double c1 = __fma_rn(-q1, base1, q0);
            double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
            double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            sx[si_dst] = c0 * w0; sy[si_dst] = c1 * w1;
            s_carry[c] = q1;
        }
        bar_sync_64(1);
        do_fwd_store(ep_buf, DeltaU0, b_dst, false, 1);
    }
    __syncthreads();

    // Epilogue Stage 2: H0 runs DeltaU1[b_dst]
    if (side == 0) {
        const double2 wr2_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = tid + e * 64;
            int c_dst = (b + 1 == B) ? ((c + 1 == 512) ? 0 : (c + 1)) : c;
            double q1 = s_carry[c];
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            if (q1 != 0.0) {
                double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
                int fpos1 = (r_dst + 1) * 512 + c_dst;
                uint32_t nib1 = (__ldg(&P.rc_flags[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                double base2 = (nib1 & 1u) ? P.base_hi : P.base_lo, invb2 = (nib1 & 1u) ? P.inv_base_hi : P.inv_base_lo;
                double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                double c2 = __fma_rn(-q2, base2, q1);
                double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
            } else {
                sx[si_dst] = 0.0; sy[si_dst] = 0.0;
            }
        }
        bar_sync_64(1);
        do_fwd_store(ep_buf, DeltaU1, b_dst, false, 1);

        if constexpr (TrackErr) {
            for (int off = 16; off > 0; off >>= 1) local_max_err = fmax(local_max_err, __shfl_down_sync(0xFFFFFFFFu, local_max_err, off));
            if ((tid & 31) == 0 && local_max_err > 0.0) atomicMaxDoublePos(d_max_err, local_max_err);
        }
    }
}

// 2-Row Warp-Pipelined 64-thread carryFused for W=256 (Rw=1, Mw=256, Top2=false):
//   Warp 0 (threads 0..31):  Load(D[r]) + fft256_warp_dit + Carry(r)   [0 BAR, __syncwarp() only!]
//   Warp 1 (threads 32..63): fft256_warp_dif + Store(D[r-1])           [0 BAR, __syncwarp() only!]
//   ONLY 1 __syncthreads() PER ROW! 10 KB smem -> 6 blks/SM = 12 warps/SM!
template<bool TrackErr>
__global__ __launch_bounds__(64, 4) void carryFused_pipe256_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ DeltaU0,
    cpx* __restrict__ DeltaU1,
    uint64_t* __restrict__ d_max_err,
    const cpx* __restrict__ twW,
    IbdwtParams P)
{
    __shared__ double bx[2][256];
    __shared__ double by[2][256];
    __shared__ double s_carry[256];

    const int b = blockIdx.x;
    const int side = threadIdx.x >> 5; // 0 = Warp 0 (Inv+Carry), 1 = Warp 1 (Fwd+Store)
    const int lane = threadIdx.x & 31;
    const int r0 = P.r_start[b], r1 = P.r_start[b + 1];
    const int nrows = r1 - r0;
    const int H = (int)P.H, B = (int)P.B;
    double local_max_err = 0.0;

    auto do_load_inv_carry = [&](int r, int buf, bool first_row) {
        double* sx = bx[buf]; double* sy = by[buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = lane + e * 32;
            cpx v = __ldg(&D[D_offset(r, slot, 256)]);
            uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
            sx[si] = v.x; sy[si] = v.y;
        }
        __syncwarp();
        fft256_warp_dit<true>(sx, sy, twW, lane);
        __syncwarp();
        const double2 wr0 = __ldg(&P.Wr_iwr[r * 2]);
        const double2 wr1 = __ldg(&P.Wr_iwr[r * 2 + 1]);
        const int flag_row_base = r * 256;
        double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0, last_w0 = 0.0, last_w1 = 0.0;
        uint32_t last_nib = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = lane + e * 32;
            uint32_t si = swz_pow2((uint32_t)c);
            double vx = sx[si], vy = sy[si];
            int fpos = flag_row_base + c;
            uint32_t nib = (__ldg(&P.rc_flags[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
            double2 wc = __ldg(&P.Wc_iwc[c]);
            double w0 = wc.x * wr0.x, iw0 = wc.y * wr0.y;
            if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
            double w1 = wc.x * wr1.x, iw1 = wc.y * wr1.y;
            if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }
            double cin = first_row ? 0.0 : s_carry[c];
            double r_0, r_1;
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
            if (e == 7) { last_r0 = r_0; last_r1 = r_1; last_cin = cin; last_w0 = w0; last_w1 = w1; last_nib = nib; }
            double base0 = (nib & 1u) ? P.base_hi : P.base_lo, invb0 = (nib & 1u) ? P.inv_base_hi : P.inv_base_lo;
            double base1 = (nib & 2u) ? P.base_hi : P.base_lo, invb1 = (nib & 2u) ? P.inv_base_hi : P.inv_base_lo;
            double vv0 = r_0 + cin;
            double q0 = __dadd_rn(__fma_rn(vv0, invb0, RND_BIG), -RND_BIG);
            double d0 = __fma_rn(-q0, base0, vv0);
            double vv1 = r_1 + q0;
            double q1 = __dadd_rn(__fma_rn(vv1, invb1, RND_BIG), -RND_BIG);
            double d1 = __fma_rn(-q1, base1, vv1);
            s_carry[c] = q1;
            sx[si] = d0 * w0; sy[si] = d1 * w1;
        }
        if (__builtin_expect(r == H - 1 && lane == 31 && P.top_t < P.L, 0)) {
            int b0 = (int)P.b_lo + (int)(last_nib & 1u);
            int64_t v0 = llrint(last_r0) + llrint(last_cin), v1 = llrint(last_r1);
            int64_t q0 = (v0 + (1LL << (b0 - 1))) >> b0;
            int64_t d0_out = v0 - (int64_t)((uint64_t)q0 << b0);
            int64_t Hv = v1 + q0;
            unsigned m = P.top_m;
            int64_t lo = Hv & ((1LL << m) - 1LL), hi = Hv >> m, kk = (int64_t)P.k;
            int64_t q = llrint((double)hi * P.inv_k);
            int64_t rem = hi - q * kk;
            if (rem < 0) { rem += kk; q -= 1; } else if (rem >= kk) { rem -= kk; q += 1; }
            int64_t top = lo + (int64_t)((uint64_t)rem << m), span = (int64_t)((uint64_t)kk << m);
            if (2 * top >= span) { top -= span; q += 1; }
            uint32_t si = swz_pow2(255);
            sx[si] = (double)d0_out * last_w0; sy[si] = (double)top * last_w1;
            s_carry[255] = (double)q;
        }
    };

    auto do_fwd_store = [&](int buf, cpx* dst_ptr, int dst_row, bool is_D) {
        double* sx = bx[buf]; double* sy = by[buf];
        fft256_warp_dif<false>(sx, sy, twW, lane);
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int slot = lane + e * 32;
            uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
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
    const int r_dst = P.r_start[b_dst];

    if (side == 1) {
        do_fwd_store(last_buf, D, r1 - 1, true);
    } else {
        const double2 wr0_d = __ldg(&P.Wr_iwr[r_dst * 2]);
        const double2 wr1_d = __ldg(&P.Wr_iwr[r_dst * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = lane + e * 32;
            int c_dst = (b + 1 == B) ? ((c + 1 == 256) ? 0 : (c + 1)) : c;
            double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
            int fpos0 = r_dst * 256 + c_dst;
            uint32_t nib0 = (__ldg(&P.rc_flags[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;
            double C = s_carry[c];
            double base0 = (nib0 & 1u) ? P.base_hi : P.base_lo, invb0 = (nib0 & 1u) ? P.inv_base_hi : P.inv_base_lo;
            double base1 = (nib0 & 2u) ? P.base_hi : P.base_lo, invb1 = (nib0 & 2u) ? P.inv_base_hi : P.inv_base_lo;
            double q0 = __dadd_rn(__fma_rn(C,  invb0, RND_BIG), -RND_BIG);
            double c0 = __fma_rn(-q0, base0, C);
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
        const double2 wr2_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2 + 1]);
        double* sx = bx[ep_buf]; double* sy = by[ep_buf];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int c = lane + e * 32;
            int c_dst = (b + 1 == B) ? ((c + 1 == 256) ? 0 : (c + 1)) : c;
            double q1 = s_carry[c];
            uint32_t si_dst = swz_pow2((uint32_t)c_dst);
            if (q1 != 0.0) {
                double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
                int fpos1 = (r_dst + 1) * 256 + c_dst;
                uint32_t nib1 = (__ldg(&P.rc_flags[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                double base2 = (nib1 & 1u) ? P.base_hi : P.base_lo, invb2 = (nib1 & 1u) ? P.inv_base_hi : P.inv_base_lo;
                double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                double c2 = __fma_rn(-q2, base2, q1);
                double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                sx[si_dst] = c2 * w2; sy[si_dst] = q2 * w3;
            } else {
                sx[si_dst] = 0.0; sy[si_dst] = 0.0;
            }
        }
        __syncwarp();
        do_fwd_store(ep_buf, DeltaU1, b_dst, false);
        if constexpr (TrackErr) {
            for (int off = 16; off > 0; off >>= 1) local_max_err = fmax(local_max_err, __shfl_down_sync(0xFFFFFFFFu, local_max_err, off));
            if (lane == 0 && local_max_err > 0.0) atomicMaxDoublePos(d_max_err, local_max_err);
        }
    }
}

template<int Rw, int Mw, bool TrackErr, bool Top2>
__global__ __launch_bounds__(64, 4) void carryFused_v2_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ DeltaU0,
    cpx* __restrict__ DeltaU1,
    uint64_t* __restrict__ d_max_err,
    const cpx* __restrict__ twW,
    const cpx* __restrict__ twM,
    IbdwtParams P)
{
    constexpr int W = Rw * Mw;
    constexpr int SMEM_SZ = smem_sz_W<Rw, Mw>();
    __shared__ double sx[SMEM_SZ];
    __shared__ double sy[SMEM_SZ];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int r0 = P.r_start[b];
    const int r1 = P.r_start[b + 1];
    const int H = (int)P.H;
    const int B = (int)P.B;

    constexpr int MAX_E = (W + 63) / 64;
    // Keep carry_reg in shared memory (4 KB for W=512 -> 12 KB total smem, still 5 blks/SM!)
    // Eliminates ALL 376 bytes of stack spill (136 LDL + 97 STL -> 0 LDL, 0 STL, ~72 regs!)
    __shared__ double s_carry[W];
    for (int c = tid; c < W; c += 64) s_carry[c] = 0.0;
    __syncthreads();

    double local_max_err = 0.0;

    for (int r = r0; r < r1; ++r) {
        // 1. Load D[r][0..W-1] -> smem via L1-cached conflict-free slot_to_si!
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int slot = tid + e * 64;
            if (slot < W) {
                cpx v = __ldg(&D[D_offset(r, slot, W)]);
                uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
                sx[si] = v.x; sy[si] = v.y;
            }
        }
        __syncthreads();

        // 2. Inverse length-W DIT
        fftW_inv_dit<Rw, Mw>(sx, sy, twW, twM, tid);
        __syncthreads();

        // 3. Unweight + Round + Balanced Carry + Reweight (ZERO top-fold inside loop, ZERO spills!)
        const double2 wr0 = __ldg(&P.Wr_iwr[r * 2]);
        const double2 wr1 = __ldg(&P.Wr_iwr[r * 2 + 1]);
        const int flag_row_base = r * W;

        double last_r0 = 0.0, last_r1 = 0.0, last_cin = 0.0, last_w0 = 0.0, last_w1 = 0.0;
        uint32_t last_nib = 0;

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int c = tid + e * 64;
            if (c < W) {
                uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)c);
                double vx = sx[si], vy = sy[si];
                int fpos = flag_row_base + c;
                uint32_t nib = (__ldg(&P.rc_flags[fpos >> 3]) >> ((fpos & 7) << 2)) & 15u;
                double2 wc = __ldg(&P.Wc_iwc[c]);

                double w0 = wc.x * wr0.x;
                double iw0 = wc.y * wr0.y;
                if (nib & 4u) { w0 *= 0.5; iw0 *= 2.0; }
                double w1 = wc.x * wr1.x;
                double iw1 = wc.y * wr1.y;
                if (nib & 8u) { w1 *= 0.5; iw1 *= 2.0; }

                double cin = s_carry[c];
#if FP64_CARRY
                double r_0, r_1;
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
                if (e == MAX_E - 1) {
                    last_r0 = r_0; last_r1 = r_1; last_cin = cin;
                    last_w0 = w0; last_w1 = w1; last_nib = nib;
                }
                double base0 = (nib & 1u) ? P.base_hi : P.base_lo;
                double invb0 = (nib & 1u) ? P.inv_base_hi : P.inv_base_lo;
                double base1 = (nib & 2u) ? P.base_hi : P.base_lo;
                double invb1 = (nib & 2u) ? P.inv_base_hi : P.inv_base_lo;

                double v0 = r_0 + cin;
                double q0 = __dadd_rn(__fma_rn(v0, invb0, RND_BIG), -RND_BIG);
                double d0 = __fma_rn(-q0, base0, v0);
                double v1 = r_1 + q0;
                double q1 = __dadd_rn(__fma_rn(v1, invb1, RND_BIG), -RND_BIG);
                double d1 = __fma_rn(-q1, base1, v1);
                s_carry[c] = q1;
                sx[si] = d0 * w0;
                sy[si] = d1 * w1;
#else
                double t0 = vx * iw0, t1 = vy * iw1;
                double r_0 = rint(t0), r_1 = rint(t1);
                if constexpr (TrackErr) {
                    if (!(fabs(t0) < 2.25e15 && fabs(t1) < 2.25e15)) local_max_err = 1.0;
                    else local_max_err = fmax(local_max_err, fmax(fabs(t0 - r_0), fabs(t1 - r_1)));
                }
                if (e == MAX_E - 1) {
                    last_r0 = r_0; last_r1 = r_1; last_cin = cin;
                    last_w0 = w0; last_w1 = w1; last_nib = nib;
                }
                int b0 = (int)P.b_lo + (int)(nib & 1u);
                int b1 = (int)P.b_lo + (int)((nib >> 1) & 1u);
                int64_t v0 = llrint(r_0) + llrint(cin);
                int64_t q0 = (v0 + (1LL << (b0 - 1))) >> b0;
                int64_t d0 = v0 - (int64_t)((uint64_t)q0 << b0);
                int64_t v1 = llrint(r_1) + q0;
                int64_t q1 = (v1 + (1LL << (b1 - 1))) >> b1;
                int64_t d1 = v1 - (int64_t)((uint64_t)q1 << b1);
                s_carry[c] = (double)q1;
                sx[si] = (double)d0 * w0;
                sy[si] = (double)d1 * w1;
#endif
            }
        }

        // HOISTED SINGLE-COPY Exact Percival Top-Fold (ONLY 1 thread on 1 row, 0 MUFU!)
        constexpr int last_tid = (W - 1) - (MAX_E - 1) * 64;
        if (__builtin_expect(r == H - 1 && tid == last_tid && P.top_t < P.L, 0)) {
            int b0 = (int)P.b_lo + (int)(last_nib & 1u);
            int64_t v0 = llrint(last_r0) + llrint(last_cin);
            int64_t v1 = llrint(last_r1);
            int64_t d0_out, d1_out, q_out;
            if constexpr (!Top2) {
                int64_t q0 = (v0 + (1LL << (b0 - 1))) >> b0;
                d0_out = v0 - (int64_t)((uint64_t)q0 << b0);
                int64_t Hv = v1 + q0;
                unsigned m = P.top_m;
                int64_t mask = (1LL << m) - 1LL;
                int64_t lo = Hv & mask;
                int64_t hi = Hv >> m;
                int64_t kk = (int64_t)P.k;
                int64_t q = llrint((double)hi * P.inv_k);
                int64_t rem = hi - q * kk;
                if (rem < 0) { rem += kk; q -= 1; }
                else if (rem >= kk) { rem -= kk; q += 1; }
                int64_t top = lo + (int64_t)((uint64_t)rem << m);
                int64_t span = (int64_t)((uint64_t)kk << m);
                if (2 * top >= span) { top -= span; q += 1; }
                d1_out = top;
                q_out = q;
            } else {
                fold_top_2digit_slow(v0, v1, b0, P.k, P.top_m, d0_out, d1_out, q_out);
            }
            uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)(W - 1));
            sx[si] = (double)d0_out * last_w0;
            sy[si] = (double)d1_out * last_w1;
            s_carry[W - 1] = (double)q_out;
        }
        __syncthreads();

        // 4. Forward length-W DIF
        fftW_fwd_dif<Rw, Mw>(sx, sy, twW, twM, tid);
        __syncthreads();

        // 5. Store back to D[r][0..W-1]
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int slot = tid + e * 64;
            if (slot < W) {
                uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
                D[D_offset(r, slot, W)] = make_double2(sx[si], sy[si]);
            }
        }
    }

    // ========================================================================
    // FUSED EPILOGUE: Transform boundary carry directly into DeltaU0[b_dst], DeltaU1[b_dst]!
    // Reads carry from s_carry[] -> ZERO c2_w_reg/c3_w_reg register arrays -> 0 SPILL!
    // ========================================================================
    __syncthreads();
    const int b_dst = (b + 1 == B) ? 0 : (b + 1);
    const int r_dst = P.r_start[b_dst];
    const double2 wr0_d = __ldg(&P.Wr_iwr[r_dst * 2]);
    const double2 wr1_d = __ldg(&P.Wr_iwr[r_dst * 2 + 1]);

    int any_u1 = 0;
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        int c = tid + e * 64;
        if (c < W) {
            int c_dst = (b + 1 == B) ? ((c + 1 == W) ? 0 : (c + 1)) : c;
            double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
            int fpos0 = r_dst * W + c_dst;
            uint32_t nib0 = (__ldg(&P.rc_flags[fpos0 >> 3]) >> ((fpos0 & 7) << 2)) & 15u;

            double C = s_carry[c];
            double base0 = (nib0 & 1u) ? P.base_hi : P.base_lo;
            double invb0 = (nib0 & 1u) ? P.inv_base_hi : P.inv_base_lo;
            double base1 = (nib0 & 2u) ? P.base_hi : P.base_lo;
            double invb1 = (nib0 & 2u) ? P.inv_base_hi : P.inv_base_lo;

            double q0 = __dadd_rn(__fma_rn(C,  invb0, RND_BIG), -RND_BIG);
            double c0 = __fma_rn(-q0, base0, C);
            double q1 = __dadd_rn(__fma_rn(q0, invb1, RND_BIG), -RND_BIG);
            double c1 = __fma_rn(-q1, base1, q0);

            double w0 = wcd.x * wr0_d.x; if (nib0 & 4u) w0 *= 0.5;
            double w1 = wcd.x * wr1_d.x; if (nib0 & 8u) w1 *= 0.5;
            uint32_t si_dst = smem_idx_W<Rw, Mw>((uint32_t)c_dst);
            sx[si_dst] = c0 * w0;
            sy[si_dst] = c1 * w1;
            s_carry[c] = q1; // Overwrite s_carry[c] with q1 for Pass 2 -> ZERO extra registers!
            if (q1 != 0.0) any_u1 = 1;
        }
    }
    __syncthreads();

    fftW_fwd_dif<Rw, Mw>(sx, sy, twW, twM, tid);
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        int slot = tid + e * 64;
        if (slot < W) {
            uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
            DeltaU0[b_dst * W + slot] = make_double2(sx[si], sy[si]);
        }
    }

    int has_u1 = __syncthreads_or(any_u1);
    if (!has_u1) {
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int slot = tid + e * 64;
            if (slot < W) DeltaU1[b_dst * W + slot] = make_double2(0.0, 0.0);
        }
    } else {
        const double2 wr2_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2]);
        const double2 wr3_d = __ldg(&P.Wr_iwr[(r_dst + 1) * 2 + 1]);
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int c = tid + e * 64;
            if (c < W) {
                int c_dst = (b + 1 == B) ? ((c + 1 == W) ? 0 : (c + 1)) : c;
                double q1 = s_carry[c];
                uint32_t si_dst = smem_idx_W<Rw, Mw>((uint32_t)c_dst);
                if (q1 != 0.0) {
                    double2 wcd = __ldg(&P.Wc_iwc[c_dst]);
                    int fpos1 = (r_dst + 1) * W + c_dst;
                    uint32_t nib1 = (__ldg(&P.rc_flags[fpos1 >> 3]) >> ((fpos1 & 7) << 2)) & 15u;
                    double base2 = (nib1 & 1u) ? P.base_hi : P.base_lo;
                    double invb2 = (nib1 & 1u) ? P.inv_base_hi : P.inv_base_lo;
                    double q2 = __dadd_rn(__fma_rn(q1, invb2, RND_BIG), -RND_BIG);
                    double c2 = __fma_rn(-q2, base2, q1);
                    double w2 = wcd.x * wr2_d.x; if (nib1 & 4u) w2 *= 0.5;
                    double w3 = wcd.x * wr3_d.x; if (nib1 & 8u) w3 *= 0.5;
                    sx[si_dst] = c2 * w2;
                    sy[si_dst] = q2 * w3;
                } else {
                    sx[si_dst] = 0.0;
                    sy[si_dst] = 0.0;
                }
            }
        }
        __syncthreads();
        fftW_fwd_dif<Rw, Mw>(sx, sy, twW, twM, tid);
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int slot = tid + e * 64;
            if (slot < W) {
                uint32_t si = (uint32_t)__ldg(&P.slot_to_si[slot]);
                DeltaU1[b_dst * W + slot] = make_double2(sx[si], sy[si]);
            }
        }
    }

    if constexpr (TrackErr) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max_err = fmax(local_max_err, __shfl_down_sync(0xFFFFFFFFu, local_max_err, offset));
        }
        if ((tid & 31) == 0 && local_max_err > 0.0) atomicMaxDoublePos(d_max_err, local_max_err);
    }
}

// Encode / Decode helpers (one-time host boundary; decode patches DeltaU0/1 into D on the fly!)
template<int Rw, int Mw>
__global__ void encode_rows_v2_kernel(const double* __restrict__ in_digits, cpx* __restrict__ D,
                                      const cpx* __restrict__ twW, const cpx* __restrict__ twM, IbdwtParams P) {
    constexpr int W = Rw * Mw;
    __shared__ double sx[smem_sz_W<Rw, Mw>()];
    __shared__ double sy[smem_sz_W<Rw, Mw>()];
    int r = blockIdx.x, tid = threadIdx.x, H = (int)P.H;
    const double2 wr0 = P.Wr_iwr[r * 2], wr1 = P.Wr_iwr[r * 2 + 1];
    for (int c = tid; c < W; c += 64) {
        uint32_t j0 = 2u * ((uint32_t)c * (uint32_t)H + (uint32_t)r);
        double2 wc = P.Wc_iwc[c];
        int fpos = r * W + c;
        uint32_t nib = (P.rc_flags[fpos >> 3] >> ((fpos & 7) << 2)) & 15u;
        double w0 = wc.x * wr0.x; if (nib & 4u) w0 *= 0.5;
        double w1 = wc.x * wr1.x; if (nib & 8u) w1 *= 0.5;
        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)c);
        sx[si] = in_digits[j0] * w0;
        sy[si] = in_digits[j0 + 1u] * w1;
    }
    __syncthreads();
    fftW_fwd_dif<Rw, Mw>(sx, sy, twW, twM, tid);
    __syncthreads();
    for (int slot = tid; slot < W; slot += 64) {
        uint32_t si = P.slot_to_si[slot];
        D[D_offset(r, slot, W)] = make_double2(sx[si], sy[si]);
    }
}

template<int Rw, int Mw>
__global__ void decode_rows_v2_kernel(const cpx* __restrict__ D, const cpx* __restrict__ DeltaU0,
                                      const cpx* __restrict__ DeltaU1, double* __restrict__ out_digits,
                                      const cpx* __restrict__ twW, const cpx* __restrict__ twM, IbdwtParams P) {
    constexpr int W = Rw * Mw;
    __shared__ double sx[smem_sz_W<Rw, Mw>()];
    __shared__ double sy[smem_sz_W<Rw, Mw>()];
    int r = blockIdx.x, tid = threadIdx.x, H = (int)P.H;
    int tag = P.row_to_blk[r];
    for (int slot = tid; slot < W; slot += 64) {
        cpx v = D[D_offset(r, slot, W)];
        if (tag >= 0) v = cadd(v, DeltaU0[tag * W + slot]);
        else if (tag <= -1000) v = cadd(v, DeltaU1[(-(tag + 1000) - 1) * W + slot]);
        uint32_t si = P.slot_to_si[slot];
        sx[si] = v.x; sy[si] = v.y;
    }
    __syncthreads();
    fftW_inv_dit<Rw, Mw>(sx, sy, twW, twM, tid);
    __syncthreads();
    double invW = 1.0 / (double)W;
    const double2 wr0 = P.Wr_iwr[r * 2], wr1 = P.Wr_iwr[r * 2 + 1];
    for (int c = tid; c < W; c += 64) {
        uint32_t j0 = 2u * ((uint32_t)c * (uint32_t)H + (uint32_t)r);
        double2 wc = P.Wc_iwc[c];
        int fpos = r * W + c;
        uint32_t nib = (P.rc_flags[fpos >> 3] >> ((fpos & 7) << 2)) & 15u;
        double w0 = wc.x * wr0.x; if (nib & 4u) w0 *= 0.5;
        double w1 = wc.x * wr1.x; if (nib & 8u) w1 *= 0.5;
        uint32_t si = smem_idx_W<Rw, Mw>((uint32_t)c);
        out_digits[j0]      = rint(sx[si] * invW / w0);
        out_digits[j0 + 1u] = rint(sy[si] * invW / w1);
    }
}

// ============================================================================
// HOST: Exact Percival Layout, Conflict-Free Pair Perm, Fast Host Init/Finish
// ============================================================================
static uint64_t log2_frac64(uint64_t k) {
    int e = 63 - __builtin_clzll(k);
    unsigned __int128 y = (unsigned __int128)k << (63 - e); // Q1.63: safe for all 64-bit k >= 1!
    uint64_t f = 0;
    for (int i = 0; i < 64; i++) {
        y = (y * y) >> 63;
        f <<= 1;
        if (y >> 64) { f |= 1; y >>= 1; }
    }
    return f;
}

static uint64_t exact_s_at(uint64_t k, uint64_t n, uint32_t L, uint64_t lam, uint64_t j) {
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(k));
    unsigned __int128 num = (unsigned __int128)j * lam;
    unsigned __int128 den = (unsigned __int128)L << 64;
    unsigned __int128 whole = (unsigned __int128)j * (n + ik);
    unsigned __int128 qa = whole / L, ra = whole % L;
    unsigned __int128 top = (ra << 64) + num;
    return (uint64_t)(qa + (top + den - 1) / den);
}

static double exact_weight(uint64_t k, uint64_t n, uint32_t L, uint64_t lam, uint64_t j, uint64_t sj) {
    uint64_t ik = (uint64_t)(63 - __builtin_clzll(k));
    unsigned __int128 whole = (unsigned __int128)j * (n + ik);
    unsigned __int128 qa = whole / L, ra = whole % L;
    unsigned __int128 num = ((unsigned __int128)(sj - qa) * L << 64) -
                            ((ra << 64) + (unsigned __int128)j * lam);
    double frac = (double)(num / L) / 18446744073709551616.0;
    return exp2(frac);
}

static void host_sincospi(double x, double& s, double& c) {
    double q = nearbyint(2.0 * x), r = x - q * 0.5;
    double sr = sin(M_PI * r), cr = cos(M_PI * r);
    if (r == 0.0) { sr = 0.0; cr = 1.0; }
    switch ((int64_t)q & 3) {
        case 0: s = sr;  c = cr;  break;
        case 1: s = cr;  c = -sr; break;
        case 2: s = -sr; c = -cr; break;
        default: s = -cr; c = sr; break;
    }
}
static cpx make_root(uint64_t u, uint64_t order) {
    double s, c;
    host_sincospi(2.0 * (double)(u % order) / (double)order, s, c);
    return make_double2(c, -s);
}

static uint32_t host_smem_idx_W(int Rw, int Mw, uint32_t i) {
    if (Rw == 1) return i ^ (i >> 3);
#if OPT_SWZ
    if (Rw == 3 && Mw == 64) { uint32_t q = i >> 6, m = i & 63u; return q * 72u + (m ^ ((m >> 3) & 7u)); }
    if (Rw == 5 && Mw == 64) { uint32_t q = i >> 6, m = i & 63u; return q * 72u + (m ^ ((m >> 3) & 7u) ^ (m >> 4)); }
    if (Rw == 9 && Mw == 16) { uint32_t q = i >> 4, m = i & 15u; return q * 20u + (m ^ ((m >> 2) & 3u)); }
    if ((Rw == 5 || Rw == 9) && Mw == 32) {
        uint32_t q = i >> 5, m = i & 31u;
        const uint32_t off4[4] = {0u, 40u, 84u, 124u};
        return (q >> 2) * 160u + off4[q & 3u] + (m ^ (m >> 3));
    }
#endif
    return i + (i >> 5);
}

static int host_freq_to_dif_idx(int Rw, int Mw, int kc) {
    if (Rw == 1) {
        if (Mw == 512) return ((kc & 7) << 6) | (kc & 0x38) | (kc >> 6);
        if (Mw == 256) return ((kc & 3) << 6) | (((kc >> 2) & 7) << 3) | (kc >> 5);
        return ((kc & 7) << 3) | (kc >> 3);
    }
    int q = kc % Rw, mf = kc / Rw, m;
    if (Mw == 16) m = ((mf & 3) << 2) | (mf >> 2);
    else if (Mw == 32) m = ((mf & 3) << 3) | (mf >> 2);
    else m = ((mf & 7) << 3) | (mf >> 3);
    return q * Mw + m;
}

struct Shape {
    uint32_t L;
    int Rw, Mw, H;
    int W() const { return Rw * Mw; }
};

static const Shape kShapes[] = {
    {   8192,  1,  64,  64 },
    {  73728,  9,  16, 256 },
    {  81920,  5,  32, 256 },
    {  98304,  3,  64, 256 },
    { 131072,  1, 256, 256 },
    { 147456,  9,  32, 256 },
    { 147456,  9,  16, 512 }, // alt H=512!
    { 163840,  5,  64, 256 },
    { 163840,  5,  32, 512 }, // alt H=512!
    { 196608,  3,  64, 512 },
    { 262144,  1, 256, 512 },
    { 262144,  1, 512, 256 },
    { 327680,  5,  64, 512 },
    { 524288,  1, 512, 512 },
};

static double safe_bpw(uint32_t L, uint64_t k) {
    return 21.44 - 0.305 * (log2((double)L) - 12.0) - 0.50 * log2((double)k) - 0.35;
}

class Engine1v2 {
public:
    uint64_t k_, n_;
    Shape sh_;
    uint64_t lam_;
    std::vector<uint8_t> bits_;
    uint64_t sL_, top_st_;
    uint32_t top_t_, top_m_;
    bool top2_;
    size_t nlimbs_;
    std::vector<uint64_t> Nlimbs_;

    IbdwtParams P_;
    cudaStream_t stream_;

    cpx *d_D_ = nullptr, *d_DeltaU0_ = nullptr, *d_DeltaU1_ = nullptr;
    uint64_t *d_max_err_ = nullptr;
    cpx *d_twH_ = nullptr, *d_tw2H_ = nullptr, *d_twW_ = nullptr, *d_twM_ = nullptr;
    cpx *d_tw2Nc_hi_ = nullptr, *d_tw2Nc_lo_ = nullptr;
    TwiddleTable tw2Nc_;

    double2 *d_Wc_iwc_ = nullptr, *d_Wr_iwr_ = nullptr;
    uint32_t *d_rc_flags_ = nullptr;
    int *d_r_start_ = nullptr, *d_row_to_blk_ = nullptr;
    uint16_t *d_slot_to_si_ = nullptr, *d_slot_to_kc_ = nullptr;
    double *d_host_io_ = nullptr;

    static constexpr int kNumLadder = 8; // 1, 2, 4, ..., 128
    cudaGraph_t graphs_[kNumLadder]{};
    cudaGraphExec_t execs_[kNumLadder]{};
    bool graphs_ready_ = false;

    Engine1v2(const Engine1v2&) = delete;
    Engine1v2& operator=(const Engine1v2&) = delete;

    Engine1v2(uint64_t k, uint64_t n, uint32_t force_L = 0, int force_H = 0, int force_B = 0)
        : k_(k), n_(n)
    {
        if (k == 0 || n < 8) { fprintf(stderr, "Invalid k=%llu n=%llu\n", (unsigned long long)k, (unsigned long long)n); exit(1); }
        CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

        bool found = false;
        for (const auto& s : kShapes) {
            if (force_L != 0) {
                if (s.L == force_L && (force_H == 0 || s.H == force_H)) { sh_ = s; found = true; break; }
            } else {
                if ((double)n / (double)s.L <= safe_bpw(s.L, k)) { sh_ = s; found = true; break; }
            }
        }
        if (!found) { fprintf(stderr, "No suitable shape\n"); exit(1); }

        uint32_t L = sh_.L;
        int W = sh_.W(), H = sh_.H;
        lam_ = log2_frac64(k_);

        bits_.resize(L);
        std::vector<uint64_t> s_arr(L + 1);
        std::vector<double> exact_w(L);
        s_arr[0] = 0;
        top_t_ = L;
        uint32_t b_lo = 1000, b_hi = 0;
        for (uint32_t j = 0; j < L; ++j) {
            s_arr[j + 1] = exact_s_at(k_, n_, L, lam_, j + 1);
            uint64_t diff = s_arr[j + 1] - s_arr[j];
            if (diff < 1 || diff > 26) { fprintf(stderr, "Bit width %llu out of safe [1,26]\n", (unsigned long long)diff); exit(1); }
            bits_[j] = (uint8_t)diff;
            if (diff < b_lo) b_lo = (uint32_t)diff;
            if (diff > b_hi) b_hi = (uint32_t)diff;
            if (s_arr[j + 1] > n_ && top_t_ == L) { top_t_ = j; top_st_ = s_arr[j]; }
            exact_w[j] = exact_weight(k_, n_, L, lam_, j, s_arr[j]);
        }
        sL_ = s_arr[L];
        if (top_t_ == L) top_st_ = sL_;
        top_m_ = (uint32_t)(n_ - top_st_);
        if (L - top_t_ > 2) { fprintf(stderr, "top_t=%u too far from L=%u\n", top_t_, L); exit(1); }
        top2_ = (top_t_ == L - 2);

        nlimbs_ = (n_ + 64 + 63) / 64;
        Nlimbs_.assign(nlimbs_, 0);
        uint64_t sh = n_ % 64, lw = n_ / 64;
        Nlimbs_[lw] = k_ << sh;
        if (sh && lw + 1 < nlimbs_) Nlimbs_[lw + 1] = k_ >> (64 - sh);
        for (size_t i = 0; i < nlimbs_; ++i) if (Nlimbs_[i]--) break;

        // Auto-adapt B to actual GPU sm_count (56 on P100, 80 on V100!) + opt-in 64KB smem for Tp=4 on sm_70+
        int sm_count = 56, max_optin = 49152;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        if (max_optin >= 65536) {
            CK(cudaFuncSetAttribute(tailSquare_512_tp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
#if SMEM_CARVEOUT >= 0
            CK(cudaFuncSetAttribute(tailSquare_512_tp4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, SMEM_CARVEOUT));
#endif
        }
        int B = force_B;
        if (B <= 0) {
            if (H >= 512) B = 2 * sm_count;      // 160 on V100 (2 waves), 112 on P100
            else if (H >= 256) B = sm_count;     // 80 on V100 (1 wave, 3-4 rows/blk), 56 on P100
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

        // Exact factored weights: Wc[c] = exact_w[2*c*H] in [1,2), Wr[rp] = exact_w[rp] in [1,2)
        // Because exact_w[j] = 2^{s_j - j*T/L}, exact_w[2cH] * exact_w[rp] / exact_w[2cH+rp] is EXACTLY 1 or 2!
        // Note algebraic real-split absorbs factor 2 -> inv_scale = k / (2.0 * L)!
        double inv_scale = (double)k_ / (2.0 * (double)L);
        std::vector<double2> h_Wc_iwc(W), h_Wr_iwr(2 * H);
        for (int c = 0; c < W; ++c) {
            double wc = exact_w[2 * c * H];
            h_Wc_iwc[c] = make_double2(wc, inv_scale / wc);
        }
        for (int rp = 0; rp < 2 * H; ++rp) {
            double wr = exact_w[rp];
            h_Wr_iwr[rp] = make_double2(wr, 1.0 / wr);
        }

        // Pack row-major 4-bit rc_flags: (b0_big, b1_big, adj0_half, adj1_half)
        std::vector<uint32_t> h_rc_flags(((size_t)H * W + 7) / 8, 0);
        double max_w_rel = 0.0;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                uint32_t j0 = (uint32_t)(2 * c * H + 2 * r);
                uint32_t j1 = j0 + 1u;
                uint32_t nib = 0;
                if (bits_[j0] == b_lo + 1) nib |= 1u;
                if (bits_[j1] == b_lo + 1) nib |= 2u;
                double p0 = h_Wc_iwc[c].x * h_Wr_iwr[2 * r].x;
                double p1 = h_Wc_iwc[c].x * h_Wr_iwr[2 * r + 1].x;
                // Exact integer-free check against exact_w[j]: is exact_w closer to p or p*0.5?
                if (fabs(p0 * 0.5 - exact_w[j0]) < fabs(p0 - exact_w[j0])) { nib |= 4u; p0 *= 0.5; }
                if (fabs(p1 * 0.5 - exact_w[j1]) < fabs(p1 - exact_w[j1])) { nib |= 8u; p1 *= 0.5; }
                max_w_rel = std::max(max_w_rel, fabs(p0 - exact_w[j0]) / exact_w[j0]);
                max_w_rel = std::max(max_w_rel, fabs(p1 - exact_w[j1]) / exact_w[j1]);
                size_t fpos = (size_t)r * W + c;
                h_rc_flags[fpos >> 3] |= (nib << ((fpos & 7) << 2));
            }
        }
        if (max_w_rel > 1e-13) { fprintf(stderr, "FATAL weight err %.3e\n", max_w_rel); exit(1); }

        // Build conflict-free pair-ordered slot_to_kc & slot_to_si tables!
        // Pair 0 is ALWAYS (kc=0, kc=W/2). Remaining W/2-1 pairs (p, W-p) can be permuted freely!
        std::vector<uint16_t> h_slot_to_kc(W), h_slot_to_si(W);
        h_slot_to_kc[0] = 0; h_slot_to_kc[1] = (uint16_t)(W / 2);
#if OPT_SWZ
        // Greedy 16-bank conflict-free ordering of conjugate pairs for sm_60 4B banks (1-way!)
        {
            int np = W / 2;
            std::vector<int> pairs_rem;
            pairs_rem.reserve(np - 1);
            for (int p = 1; p < np; ++p) pairs_rem.push_back(p);
            std::vector<uint8_t> used(np, 0);
            used[0] = 1;
            int out_pair = 1;
            // For each 8-pair (16-slot = 1 half-warp) group, pick pairs whose smem banks don't collide mod 16!
            // Pair 0 already occupies slots 0,1 of group 0.
            auto bank_of_kc = [&](int kc) -> int {
                int didx = host_freq_to_dif_idx(sh_.Rw, sh_.Mw, kc);
                return (int)(host_smem_idx_W(sh_.Rw, sh_.Mw, (uint32_t)didx) & 15u);
            };
            while (out_pair < np) {
                int grp_start_slot = (out_pair * 2) & ~15;
                uint32_t used_mask = 0;
                if (grp_start_slot == 0) {
                    used_mask |= (1u << bank_of_kc(0)) | (1u << bank_of_kc(W / 2));
                }
                int grp_end_pair = std::min(np, (grp_start_slot + 16) / 2);
                while (out_pair < grp_end_pair) {
                    int best_p = -1;
                    // Pass 1: find pair with both banks free in this half-warp
                    for (int p : pairs_rem) {
                        if (used[p]) continue;
                        int ba = bank_of_kc(p), bb = bank_of_kc(W - p);
                        if (ba != bb && ((used_mask >> ba) & 1u) == 0 && ((used_mask >> bb) & 1u) == 0) {
                            best_p = p; break;
                        }
                    }
                    // Pass 2: fallback pick min-overlap pair
                    if (best_p < 0) {
                        int best_pen = 99;
                        for (int p : pairs_rem) {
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
#else
        for (int p = 1; p < W / 2; ++p) {
            h_slot_to_kc[p * 2] = (uint16_t)p;
            h_slot_to_kc[p * 2 + 1] = (uint16_t)(W - p);
        }
#endif
        for (int slot = 0; slot < W; ++slot) {
            int didx = host_freq_to_dif_idx(sh_.Rw, sh_.Mw, h_slot_to_kc[slot]);
            h_slot_to_si[slot] = (uint16_t)host_smem_idx_W(sh_.Rw, sh_.Mw, (uint32_t)didx);
        }

        // Twiddle tables
        std::vector<cpx> h_twH(H), h_tw2H(H), h_twW(W), h_twM(sh_.Mw);
        for (int i = 0; i < H; ++i) { h_twH[i] = make_root(i, H); h_tw2H[i] = make_root(i, 2 * H); }
        for (int i = 0; i < W; ++i) h_twW[i] = make_root(i, W);
        for (int i = 0; i < sh_.Mw; ++i) h_twM[i] = make_root(i, sh_.Mw);
        uint32_t hi_cnt = (L + 255) / 256;
        std::vector<cpx> h_tw2_hi(hi_cnt), h_tw2_lo(256);
        for (uint32_t i = 0; i < hi_cnt; ++i) h_tw2_hi[i] = make_root((uint64_t)i * 256, L);
        for (uint32_t i = 0; i < 256; ++i) h_tw2_lo[i] = make_root(i, L);

        // Allocate GPU buffers (ZERO d_carryOut_!)
        size_t Nc = (size_t)W * H;
        CK(cudaMalloc(&d_D_, Nc * sizeof(cpx)));
        CK(cudaMalloc(&d_DeltaU0_, (size_t)B * W * sizeof(cpx)));
        CK(cudaMalloc(&d_DeltaU1_, (size_t)B * W * sizeof(cpx)));
        CK(cudaMalloc(&d_max_err_, sizeof(uint64_t)));
        CK(cudaMemset(d_max_err_, 0, sizeof(uint64_t)));
        CK(cudaMalloc(&d_host_io_, (size_t)L * sizeof(double)));

        auto up = [&](auto** dst, const auto& vec) {
            CK(cudaMalloc(dst, vec.size() * sizeof(vec[0])));
            CK(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        up(&d_twH_, h_twH); up(&d_tw2H_, h_tw2H); up(&d_twW_, h_twW); up(&d_twM_, h_twM);
        up(&d_tw2Nc_hi_, h_tw2_hi); up(&d_tw2Nc_lo_, h_tw2_lo);
        up(&d_Wc_iwc_, h_Wc_iwc); up(&d_Wr_iwr_, h_Wr_iwr);
        up(&d_rc_flags_, h_rc_flags);
        up(&d_r_start_, h_r_start); up(&d_row_to_blk_, h_row_to_blk);
        up(&d_slot_to_si_, h_slot_to_si); up(&d_slot_to_kc_, h_slot_to_kc);

        tw2Nc_ = {d_tw2Nc_hi_, d_tw2Nc_lo_};
        P_ = {};
        P_.k = k_; P_.inv_k = 1.0 / (double)k_;
        P_.L = L; P_.W = W; P_.H = H; P_.B = B; P_.b_lo = b_lo;
        P_.base_lo = ldexp(1.0, (int)b_lo); P_.base_hi = 2.0 * P_.base_lo;
        P_.inv_base_lo = ldexp(1.0, -(int)b_lo); P_.inv_base_hi = 0.5 * P_.inv_base_lo;
        P_.top_t = top_t_; P_.top_m = top_m_;
        P_.Wc_iwc = d_Wc_iwc_; P_.Wr_iwr = d_Wr_iwr_;
        P_.rc_flags = d_rc_flags_;
        P_.r_start = d_r_start_; P_.row_to_blk = d_row_to_blk_;
        P_.slot_to_si = d_slot_to_si_; P_.slot_to_kc_tbl = d_slot_to_kc_;
    }

    ~Engine1v2() {
        for (int i = 0; i < kNumLadder; ++i) {
            if (execs_[i]) cudaGraphExecDestroy(execs_[i]);
            if (graphs_[i]) cudaGraphDestroy(graphs_[i]);
        }
        cudaFree(d_D_); cudaFree(d_DeltaU0_); cudaFree(d_DeltaU1_);
        cudaFree(d_max_err_); cudaFree(d_host_io_);
        cudaFree(d_twH_); cudaFree(d_tw2H_); cudaFree(d_twW_); cudaFree(d_twM_);
        cudaFree(d_tw2Nc_hi_); cudaFree(d_tw2Nc_lo_);
        cudaFree(d_Wc_iwc_); cudaFree(d_Wr_iwr_); cudaFree(d_rc_flags_);
        cudaFree(d_r_start_); cudaFree(d_row_to_blk_);
        cudaFree(d_slot_to_si_); cudaFree(d_slot_to_kc_);
        cudaStreamDestroy(stream_);
    }

    void launch_tailSquare() {
        int W = sh_.W(), H = sh_.H;
        if (H == 512) {
#if TAIL512_TP == 4
            if ((W % 8) == 0 && W >= 256)
                tailSquare_512_tp4_kernel<<<W / 8, 512, 65536, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
            else if ((W % 4) == 0 && W >= 256)
                tailSquare_512_tp2_kernel<<<W / 4, 256, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
            else
                tailSquare_512_kernel<<<W / 2, 128, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
#elif TAIL512_TP == 2
            if ((W % 4) == 0 && W >= 256)
                tailSquare_512_tp2_kernel<<<W / 4, 256, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
            else
                tailSquare_512_kernel<<<W / 2, 128, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
#else
            tailSquare_512_kernel<<<W / 2, 128, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
#endif
        }
        else if (H == 256) tailSquare_256_kernel<<<W / 2,  64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
        else if (H == 64)  tailSquare_64_kernel <<<W / 2,  64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_twH_, d_tw2H_, tw2Nc_, P_);
        else { fprintf(stderr, "Bad H=%d\n", H); exit(1); }
    }

    template<bool TrackErr, bool Top2>
    void launch_cf_dispatch() {
        int Rw = sh_.Rw, Mw = sh_.Mw;
        if (Rw == 1 && Mw == 64)       carryFused_v2_kernel<1,  64, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else if (Rw == 1 && Mw == 256) {
#if PIPE_CF512
            if constexpr (!Top2) {
                carryFused_pipe256_kernel<TrackErr><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, P_);
            } else
#endif
            carryFused_v2_kernel<1, 256, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        }
        else if (Rw == 1 && Mw == 512) {
#if PIPE_CF512
            if constexpr (!Top2) {
                carryFused_pipe512_kernel<TrackErr><<<P_.B, 128, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, P_);
            } else
#endif
            carryFused_v2_kernel<1, 512, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        }
        else if (Rw == 3 && Mw == 64)  carryFused_v2_kernel<3,  64, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 32)  carryFused_v2_kernel<5,  32, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 64)  carryFused_v2_kernel<5,  64, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 16)  carryFused_v2_kernel<9,  16, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 32)  carryFused_v2_kernel<9,  32, TrackErr, Top2><<<P_.B, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_max_err_, d_twW_, d_twM_, P_);
        else { fprintf(stderr, "Bad Rw=%d Mw=%d\n", Rw, Mw); exit(1); }
    }

    void launch_carryFused(bool track_err) {
        if (top2_) {
            if (track_err) launch_cf_dispatch<true, true>();
            else           launch_cf_dispatch<false, true>();
        } else {
            if (track_err) launch_cf_dispatch<true, false>();
            else           launch_cf_dispatch<false, false>();
        }
    }

    void launch_encode(const double* d_in) {
        int Rw = sh_.Rw, Mw = sh_.Mw, H = sh_.H;
        if (Rw == 1 && Mw == 64)       encode_rows_v2_kernel<1,  64><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 1 && Mw == 256) encode_rows_v2_kernel<1, 256><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 1 && Mw == 512) encode_rows_v2_kernel<1, 512><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 3 && Mw == 64)  encode_rows_v2_kernel<3,  64><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 32)  encode_rows_v2_kernel<5,  32><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 64)  encode_rows_v2_kernel<5,  64><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 16)  encode_rows_v2_kernel<9,  16><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 32)  encode_rows_v2_kernel<9,  32><<<H, 64, 0, stream_>>>(d_in, d_D_, d_twW_, d_twM_, P_);
        else { fprintf(stderr, "Bad encode\n"); exit(1); }
    }

    void launch_decode(double* d_out) {
        int Rw = sh_.Rw, Mw = sh_.Mw, H = sh_.H;
        if (Rw == 1 && Mw == 64)       decode_rows_v2_kernel<1,  64><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 1 && Mw == 256) decode_rows_v2_kernel<1, 256><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 1 && Mw == 512) decode_rows_v2_kernel<1, 512><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 3 && Mw == 64)  decode_rows_v2_kernel<3,  64><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 32)  decode_rows_v2_kernel<5,  32><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 5 && Mw == 64)  decode_rows_v2_kernel<5,  64><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 16)  decode_rows_v2_kernel<9,  16><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else if (Rw == 9 && Mw == 32)  decode_rows_v2_kernel<9,  32><<<H, 64, 0, stream_>>>(d_D_, d_DeltaU0_, d_DeltaU1_, d_out, d_twW_, d_twM_, P_);
        else { fprintf(stderr, "Bad decode\n"); exit(1); }
    }

    void step_direct(bool track_err) {
        launch_tailSquare();
        launch_carryFused(track_err);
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

    double get_max_err() {
        uint64_t bits = 0;
        CK(cudaMemcpyAsync(&bits, d_max_err_, 8, cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));
        double v; memcpy(&v, &bits, 8);
        return v;
    }
    void reset_max_err() { CK(cudaMemsetAsync(d_max_err_, 0, 8, stream_)); }

    // ---- Fast Host BigInt Helpers ----
    void limbs_add_bits(std::vector<uint64_t>& a, uint64_t pos, uint64_t v) const {
        size_t w = pos / 64; unsigned sh = pos % 64;
        unsigned __int128 t = (unsigned __int128)v << sh;
        uint64_t lo = (uint64_t)t, hi = (uint64_t)(t >> 64);
        unsigned __int128 s = (unsigned __int128)a[w] + lo;
        a[w] = (uint64_t)s;
        uint64_t c = (uint64_t)(s >> 64) + hi;
        for (size_t i = w + 1; c && i < a.size(); ++i) { s = (unsigned __int128)a[i] + c; a[i] = (uint64_t)s; c = (uint64_t)(s >> 64); }
    }
    int limbs_cmp(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b, size_t n) const {
        for (size_t i = n; i-- > 0;) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        return 0;
    }
    void limbs_sub(std::vector<uint64_t>& a, const std::vector<uint64_t>& b, size_t n) const {
        uint64_t borrow = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned __int128 d = (unsigned __int128)a[i] - b[i] - borrow;
            a[i] = (uint64_t)d; borrow = (uint64_t)(d >> 64) & 1;
        }
    }
    uint64_t limbs_get_bits(const std::vector<uint64_t>& a, uint64_t pos, unsigned cnt) const {
        size_t w = pos / 64; unsigned sh = pos % 64;
        if (w >= a.size()) return 0;
        unsigned __int128 v = a[w] >> sh;
        if (sh && w + 1 < a.size()) v |= (unsigned __int128)a[w + 1] << (64 - sh);
        if (!sh && w + 1 < a.size()) v |= (unsigned __int128)a[w + 1] << 64;
        return cnt >= 64 ? (uint64_t)v : ((uint64_t)v & ((1ull << cnt) - 1));
    }
    void reduce_mod_N(std::vector<uint64_t>& a) const {
        size_t na = a.size();
        for (int pass = 0; pass < 4; ++pass) {
            size_t w = n_ / 64; unsigned sh = n_ % 64;
            // Exact multi-limb division of a>>n_ by k_ (no 128-bit truncation!)
            bool nonzero = false;
            for (size_t i = w; i < na; ++i) if (i > w ? a[i] != 0 : (a[i] >> sh) != 0) { nonzero = true; break; }
            if (!nonzero) break;
            std::vector<uint64_t> qv(na - w, 0);
            unsigned __int128 r = 0;
            for (size_t i = na; i-- > w;) {
                uint64_t limb = (i == w) ? (a[w] >> sh) : a[i];
                if (sh && i > w) {
                    // Build shifted high part cleanly: handle via shift into temp
                }
                (void)limb;
            }
            // Extract exact shifted high limbs h[0..na-w-1] = a >> n_
            std::vector<uint64_t> hv(na - w, 0);
            for (size_t i = w; i < na; ++i) {
                uint64_t lo = a[i] >> sh;
                uint64_t hi = (sh && i + 1 < na) ? (a[i + 1] << (64 - sh)) : 0;
                hv[i - w] = lo | hi;
            }
            if (sh) a[w] &= (1ull << sh) - 1; else a[w] = 0;
            for (size_t i = w + 1; i < na; ++i) a[i] = 0;
            r = 0;
            for (size_t i = hv.size(); i-- > 0;) {
                r = (r << 64) | hv[i];
                qv[i] = (uint64_t)(r / k_);
                r %= k_;
            }
            limbs_add_bits(a, n_, (uint64_t)r);
            for (size_t i = 0; i < qv.size(); ++i) if (qv[i]) limbs_add_bits(a, i * 64, qv[i]);
        }
        while (limbs_cmp(a, Nlimbs_, nlimbs_) >= 0) limbs_sub(a, Nlimbs_, nlimbs_);
    }
    void host_carry_digits(std::vector<int64_t>& dig) const {
        uint32_t L = sh_.L;
        int64_t carry = 0;
        for (uint32_t j = 0; j < L; ++j) {
            unsigned b = bits_[j];
            int64_t v = dig[j] + carry;
            int64_t q = (v + (1LL << (b - 1))) >> b;
            dig[j] = v - (int64_t)((uint64_t)q << b);
            carry = q;
        }
        for (int pass = 0; pass < 64; ++pass) {
            __int128 H = (__int128)carry << (sL_ - top_st_);
            uint64_t pos = 0;
            for (uint32_t j = top_t_; j < L; ++j) { H += (__int128)dig[j] << pos; pos += bits_[j]; }
            unsigned m = top_m_;
            __int128 lo = H & (((__int128)1 << m) - 1);
            __int128 hi = H >> m;
            __int128 kk = (__int128)k_;
            __int128 q = (hi >= 0) ? (hi / kk) : -((-hi + kk - 1) / kk);
            __int128 top = lo + ((hi - q * kk) << m);
            __int128 span = kk << m;
            if (2 * top >= span) { top -= span; q += 1; }
            for (uint32_t j = top_t_; j < L - 1; ++j) {
                unsigned b = bits_[j];
                __int128 qq = (top + ((__int128)1 << (b - 1))) >> b;
                dig[j] = (int64_t)(top - (qq << b));
                top = qq;
            }
            if (top_t_ < L) dig[L - 1] = (int64_t)top;
            carry = (int64_t)q;
            uint32_t j;
            for (j = 0; j < top_t_ && carry; ++j) {
                unsigned b = bits_[j];
                int64_t v = dig[j] + carry;
                int64_t qq = (v + (1LL << (b - 1))) >> b;
                dig[j] = v - (int64_t)((uint64_t)qq << b);
                carry = qq;
            }
            if (!carry) return;
            if (top_t_ < L) { dig[top_t_] += carry; carry = 0; }
        }
    }

    void set_limbs(const std::vector<uint64_t>& limbs) {
        size_t nl = nlimbs_ + 1;
        std::vector<uint64_t> a(nl, 0);
        size_t cnt = std::min(limbs.size(), nlimbs_);
        std::copy_n(limbs.data(), cnt, a.data());
        unsigned __int128 r = 0;
        for (size_t i = nl; i-- > 0;) { r = (r << 64) | a[i]; a[i] = (uint64_t)(r / k_); r %= k_; }
        limbs_add_bits(a, n_, (uint64_t)r);
        if (limbs_cmp(a, Nlimbs_, nlimbs_) >= 0 && !a[nl - 1]) limbs_sub(a, Nlimbs_, nlimbs_);

        std::vector<int64_t> dig(sh_.L, 0);
        uint64_t s = 0;
        for (uint32_t j = 0; j + 1 < sh_.L; ++j) { dig[j] = (int64_t)limbs_get_bits(a, s, bits_[j]); s += bits_[j]; }
        dig[sh_.L - 1] = (int64_t)limbs_get_bits(a, s, 64);
        host_carry_digits(dig);

        std::vector<double> h_in(sh_.L);
        for (uint32_t j = 0; j < sh_.L; ++j) h_in[j] = (double)dig[j];
        CK(cudaMemcpyAsync(d_host_io_, h_in.data(), sh_.L * sizeof(double), cudaMemcpyHostToDevice, stream_));
        launch_encode(d_host_io_);
        CK(cudaMemsetAsync(d_DeltaU0_, 0, (size_t)P_.B * sh_.W() * sizeof(cpx), stream_));
        CK(cudaMemsetAsync(d_DeltaU1_, 0, (size_t)P_.B * sh_.W() * sizeof(cpx), stream_));
        CK(cudaStreamSynchronize(stream_));
    }

    // Fast batched base^k mod N (tracks active limbs + batches 3^40!)
    void set_base_pow_k(uint64_t base) {
        std::vector<uint64_t> val(nlimbs_, 0);
        val[0] = 1;
        size_t act = 1;
        uint64_t rem_k = k_;
        while (rem_k > 0) {
            uint64_t mul = 1;
            while (rem_k > 0 && mul <= UINT64_MAX / base) { mul *= base; --rem_k; }
            unsigned __int128 c = 0;
            for (size_t w = 0; w < act; ++w) {
                c += (unsigned __int128)val[w] * mul;
                val[w] = (uint64_t)c; c >>= 64;
            }
            if (c) {
                if (act < nlimbs_) val[act++] = (uint64_t)c;
                else {
                    std::vector<uint64_t> tmp(nlimbs_ + 2, 0);
                    std::copy_n(val.data(), nlimbs_, tmp.data());
                    tmp[nlimbs_] = (uint64_t)c;
                    reduce_mod_N(tmp);
                    std::copy_n(tmp.data(), nlimbs_, val.data());
                }
            }
        }
        std::vector<uint64_t> tmp(nlimbs_ + 2, 0);
        std::copy_n(val.data(), nlimbs_, tmp.data());
        reduce_mod_N(tmp);
        std::copy_n(tmp.data(), nlimbs_, val.data());
        set_limbs(val);
    }

    std::vector<uint64_t> get_limbs() {
        launch_decode(d_host_io_);
        std::vector<double> h_dig(sh_.L);
        CK(cudaMemcpyAsync(h_dig.data(), d_host_io_, sh_.L * sizeof(double), cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));
        std::vector<int64_t> dig(sh_.L);
        for (uint32_t j = 0; j < sh_.L; ++j) dig[j] = llrint(h_dig[j]);
        host_carry_digits(dig);

        size_t na = (sL_ + 64) / 64 + 2;
        auto signed_part = [&](int sign) {
            std::vector<uint64_t> a(na, 0);
            uint64_t s = 0;
            for (uint32_t j = 0; j < sh_.L; ++j) {
                int64_t d = dig[j];
                if (sign > 0 && d > 0) limbs_add_bits(a, s, (uint64_t)d);
                if (sign < 0 && d < 0) limbs_add_bits(a, s, (uint64_t)(-d));
                s += bits_[j];
            }
            unsigned __int128 c = 0;
            for (size_t i = 0; i < na; ++i) { c += (unsigned __int128)a[i] * k_; a[i] = (uint64_t)c; c >>= 64; }
            reduce_mod_N(a);
            return a;
        };
        auto p = signed_part(1), m = signed_part(-1);
        if (limbs_cmp(p, m, nlimbs_) < 0) {
            uint64_t carry = 0;
            for (size_t i = 0; i < nlimbs_; ++i) {
                unsigned __int128 t = (unsigned __int128)p[i] + Nlimbs_[i] + carry;
                p[i] = (uint64_t)t; carry = (uint64_t)(t >> 64);
            }
        }
        limbs_sub(p, m, nlimbs_);
        p.resize(nlimbs_);
        return p;
    }

    uint64_t finish_fermat_res64(uint64_t base, bool& is_prp) {
        auto y = get_limbs();
        auto limbs_mod = [](const std::vector<uint64_t>& a, size_t n, uint64_t m) -> uint64_t {
            unsigned __int128 r = 0;
            for (size_t i = n; i-- > 0;) r = ((r << 64) | a[i]) % m;
            return (uint64_t)r;
        };
        auto div_small = [&](std::vector<uint64_t>& a, const std::vector<uint64_t>& M, size_t n, uint64_t d) {
            uint64_t am = limbs_mod(a, n, d), nm = limbs_mod(M, n, d);
            uint64_t t = 0;
            while ((am + (unsigned __int128)t * nm) % d) t++;
            unsigned __int128 c = 0;
            for (size_t i = 0; i < n; ++i) { c += (unsigned __int128)a[i] + (unsigned __int128)M[i] * t; a[i] = (uint64_t)c; c >>= 64; }
            unsigned __int128 r = c;
            for (size_t i = n; i-- > 0;) { r = (r << 64) | a[i]; a[i] = (uint64_t)(r / d); r %= d; }
        };
        uint64_t Q = 1, b = base;
        std::vector<uint64_t> M(nlimbs_ + 1, 0), t(nlimbs_ + 1, 0);
        std::copy_n(Nlimbs_.data(), nlimbs_, M.data());
        for (uint64_t p = 2; p * p <= b || b > 1; ++p) {
            if (p * p > b) p = b;
            if (b % p) continue;
            while (b % p == 0) b /= p;
            while (limbs_mod(M, nlimbs_, p) == 0) {
                Q *= p;
                unsigned __int128 r = 0;
                for (size_t i = nlimbs_; i-- > 0;) { r = (r << 64) | M[i]; M[i] = (uint64_t)(r / p); r %= p; }
            }
        }
        if (Q == 1) {
            div_small(y, Nlimbs_, nlimbs_, base);
            div_small(y, Nlimbs_, nlimbs_, base);
        } else {
            unsigned __int128 c = 0;
            for (size_t i = 0; i < nlimbs_; ++i) { c += (unsigned __int128)y[i] * Q; t[i] = (uint64_t)c; c >>= 64; }
            t[nlimbs_] = (uint64_t)c;
            for (;;) {
                int ge = t[nlimbs_] != 0;
                if (!ge) { ge = 1; for (size_t i = nlimbs_; i-- > 0;) if (t[i] != Nlimbs_[i]) { ge = t[i] > Nlimbs_[i]; break; } }
                if (!ge) break;
                uint64_t borrow = 0;
                for (size_t i = 0; i <= nlimbs_; ++i) {
                    unsigned __int128 d = (unsigned __int128)t[i] - (i < nlimbs_ ? Nlimbs_[i] : 0) - borrow;
                    t[i] = (uint64_t)d; borrow = (uint64_t)(d >> 64) & 1;
                }
            }
            unsigned __int128 r = 0;
            for (size_t i = nlimbs_ + 1; i-- > 0;) { r = (r << 64) | t[i]; t[i] = (uint64_t)(r / Q); r %= Q; }
            div_small(t, M, nlimbs_, base);
            div_small(t, M, nlimbs_, base);
            uint64_t rm = limbs_mod(t, nlimbs_, Q), mm = limbs_mod(M, nlimbs_, Q), u = 0;
            while ((rm + (unsigned __int128)mm * u) % Q) u++;
            c = 0;
            for (size_t i = 0; i < nlimbs_; ++i) { c += (unsigned __int128)t[i] + (unsigned __int128)M[i] * u; y[i] = (uint64_t)c; c >>= 64; }
        }
        is_prp = (y[0] == 1);
        for (size_t i = 1; i < nlimbs_; ++i) if (y[i] != 0) is_prp = false;
        return y[0];
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        printf("Usage:\n"
               "  %s prp   <k> <n> [force_L] [force_H] [force_B]\n"
               "  %s bench <k> <n> [iters=2000] [force_L] [force_H] [force_B] [use_graphs=1]\n"
               "  %s mps   <k> <n> <streams> [iters=2000] [force_L] [force_H] [force_B]\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    uint64_t k = strtoull(argv[2], nullptr, 10);
    uint64_t n = strtoull(argv[3], nullptr, 10);

    if (mode == "prp") {
        uint32_t fL = (argc > 4) ? (uint32_t)atoi(argv[4]) : 0;
        int fH = (argc > 5) ? atoi(argv[5]) : 0;
        int fB = (argc > 6) ? atoi(argv[6]) : 0;
        Engine1v2 eng(k, n, fL, fH, fB);
        printf("Engine1-v2 PRP: %llu*2^%llu-1 | L=%u (W=%d [Rw=%d,Mw=%d] x H=%d, B=%d) | %.2f bpw | ws=%.2f MB\n",
               (unsigned long long)k, (unsigned long long)n, eng.sh_.L, eng.sh_.W(), eng.sh_.Rw, eng.sh_.Mw,
               eng.sh_.H, eng.P_.B, (double)n / eng.sh_.L, (double)eng.sh_.L * 8.0 / (1024.0 * 1024.0));
        eng.reset_max_err();
        eng.set_base_pow_k(3);
        eng.build_graphs(true);
        CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        eng.square_n(n, true);
        CK(cudaStreamSynchronize(eng.stream_));
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double max_err = eng.get_max_err();
        bool is_prp = false;
        uint64_t res64 = eng.finish_fermat_res64(3, is_prp);
        printf("RESULT: %llu*2^%llu-1 is %s | RES64=%016llX | max_err=%.5f | %.3f s (%.2f us/sq, %.0f sq/s)\n",
               (unsigned long long)k, (unsigned long long)n, is_prp ? "PRP" : "composite",
               (unsigned long long)res64, max_err, sec, sec * 1e6 / (double)n, (double)n / sec);
        return (max_err < 0.45) ? 0 : 2;
    } else if (mode == "bench") {
        int iters = (argc > 4) ? atoi(argv[4]) : 2000;
        uint32_t fL = (argc > 5) ? (uint32_t)atoi(argv[5]) : 0;
        int fH = (argc > 6) ? atoi(argv[6]) : 0;
        int fB = (argc > 7) ? atoi(argv[7]) : 0;
        bool use_g = (argc > 8) ? (atoi(argv[8]) != 0) : true;
        Engine1v2 eng(k, n, fL, fH, fB);
        eng.set_base_pow_k(3);
        eng.reset_max_err();
        if (use_g) eng.build_graphs(true);
        eng.square_n(256, use_g);
        CK(cudaStreamSynchronize(eng.stream_));
        eng.reset_max_err();
        cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        CK(cudaEventRecord(ev0, eng.stream_));
        eng.square_n(iters, use_g);
        CK(cudaEventRecord(ev1, eng.stream_));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        double max_err = eng.get_max_err();
        double us = (ms * 1000.0) / iters;
        double bw_eff = (32.0 * eng.sh_.L) / (us * 1e3);
        printf("BENCH-v2: %llu*2^%llu-1 | L=%u (W=%dxH=%d B=%d g=%d) | %.2f us/sq (%.0f sq/s) | effBW=%.1f GB/s | max_err=%.5f\n",
               (unsigned long long)k, (unsigned long long)n, eng.sh_.L, eng.sh_.W(), eng.sh_.H, eng.P_.B, (int)use_g,
               us, 1e6 / us, bw_eff, max_err);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        return 0;
    } else if (mode == "mps") {
        int nst = (argc > 4) ? atoi(argv[4]) : 2;
        int iters = (argc > 5) ? atoi(argv[5]) : 2000;
        uint32_t fL = (argc > 6) ? (uint32_t)atoi(argv[6]) : 0;
        int fH = (argc > 7) ? atoi(argv[7]) : 0;
        int fB = (argc > 8) ? atoi(argv[8]) : 0;
        std::vector<Engine1v2*> engs;
        for (int s = 0; s < nst; ++s) {
            auto* e = new Engine1v2(k, n, fL, fH, fB);
            e->set_base_pow_k(3);
            e->build_graphs(true);
            e->square_n(128, true);
            engs.push_back(e);
        }
        CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        // Launch 128-step chunks round-robin across all streams for smooth GPU overlap!
        int rem = iters;
        while (rem > 0) {
            int chunk = std::min(rem, 128);
            for (auto* e : engs) e->square_n(chunk, true);
            rem -= chunk;
        }
        CK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double total_sq = (double)nst * iters;
        double agg_rate = total_sq / sec;
        double eff_us = 1e6 / agg_rate;
        double eff_bw = (32.0 * engs[0]->sh_.L) * agg_rate / 1e9;
        printf("MULTI-%dx: %llu*2^%llu-1 | L=%u (W=%dxH=%d B=%d) | eff %.2f us/sq (agg %.0f sq/s) | effBW=%.1f GB/s\n",
               nst, (unsigned long long)k, (unsigned long long)n, engs[0]->sh_.L, engs[0]->sh_.W(), engs[0]->sh_.H,
               engs[0]->P_.B, eff_us, agg_rate, eff_bw);
        for (auto* e : engs) delete e;
        return 0;
    } else if (mode == "prefix") {
        // Exact prefix verification: compute 3^(k * 2^steps) mod N -> print low 64 bits (RES64 of raw state!)
        uint64_t steps = (argc > 4) ? strtoull(argv[4], nullptr, 10) : 10000;
        uint32_t fL = (argc > 5) ? (uint32_t)atoi(argv[5]) : 0;
        int fH = (argc > 6) ? atoi(argv[6]) : 0;
        int fB = (argc > 7) ? atoi(argv[7]) : 0;
        Engine1v2 eng(k, n, fL, fH, fB);
        eng.reset_max_err();
        eng.set_base_pow_k(3);
        eng.build_graphs(true);
        eng.square_n(steps, true);
        CK(cudaStreamSynchronize(eng.stream_));
        auto limbs = eng.get_limbs();
        printf("PREFIX: %llu*2^%llu-1 steps=%llu L=%u (W=%dxH=%d B=%d) | RAW_RES64=%016llX | max_err=%.5f\n",
               (unsigned long long)k, (unsigned long long)n, (unsigned long long)steps, eng.sh_.L,
               eng.sh_.W(), eng.sh_.H, eng.P_.B, (unsigned long long)limbs[0], eng.get_max_err());
        return 0;
    }
    return 1;
}
