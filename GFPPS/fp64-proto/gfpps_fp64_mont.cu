/*
 * GFPPS FP64 Prototype - Native IEEE-754 FP64 2.5-Conv Montgomery REDC & Small-Base GFN DWT
 * Copyright (C) 2026 AstralPrisma (A.P.)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */

// Engine 2 v2: Optimized Native IEEE-754 FP64 2.5-Conv Half-Length Cyclic Montgomery REDC
//              + Direct Single-double Negacyclic DWT for Small-Base GFN (b <= ~300,000)
// Target: NVIDIA Tesla P100 (sm_60, 56 SM, 64KB smem/SM, 4MB L2, 4.76-5.30 TFLOPS FP64)
//
// v2 Major Optimizations over v1 (from Roofline + PTXAS + Dataflow diagnosis):
//   1. ELIMINATED 352-byte register spill in rfft_tail_kernel<512>:
//      split pair_id==0 self-mirror into a tiny dedicated 1-block kernel (0 registers wasted on main 255 blocks!),
//      bringing rfft_tail_kernel<512> to <= 96 regs, 0 bytes spill, 3-4 blocks/SM!
//   2. ELIMINATED 8 KB strided uncoalesced gather/scatter in rfft_fwd_top & rfft_inv_top:
//      4-row coalesced tiling (8 contiguous uint32 = 32B sector per column) with smem transpose!
//   3. FUSED local carry inside rfft_inv_top (DELETING the 16 MB int64_t raw[] buffer & signed_carry_local kernel -> -20 MB HBM2/bit!)
//   4. PARALLEL carry resolution (replaced serial <<<1,1>>> 1024-step loop with parallel warp/block carry propagation!)
//   5. Fixed Engine 2B negacyclic twist sign (exp(+i*pi*m/M) so X^{M/2} = +i) & fused Engine 2B carry!

#include <cuda_runtime.h>
#include <gmp.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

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
__device__ __forceinline__ cpx csq(cpx a) {
    return make_double2(fma(a.x, a.x, -a.y * a.y), 2.0 * a.x * a.y);
}
__device__ __forceinline__ cpx cconj(cpx a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ cpx mul_neg_i(cpx a) { return make_double2(a.y, -a.x); }
__device__ __forceinline__ cpx mul_pos_i(cpx a) { return make_double2(-a.y, a.x); }

static constexpr double SQRT1_2 = 0.707106781186547524400844362104849039;
static constexpr double C3_RE   = -0.5;
static constexpr double C3_IM   = 0.866025403784438646763723170752936183;

struct TwiddleTable {
    const cpx* __restrict__ hi;
    const cpx* __restrict__ lo;
};
__device__ __forceinline__ cpx tw_get(const TwiddleTable& tw, uint32_t u) {
    return cmul(__ldg(&tw.hi[u >> 8]), __ldg(&tw.lo[u & 255u]));
}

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
    a6 = Inv ? mul_pos_i(a6) : mul_neg_i(a6);
    cpx t0 = cadd(a4, a6), t2 = csub(a4, a6);
    cpx p = cadd(a5, a7), m = csub(a5, a7);
    if constexpr (!Inv) {
        double u1x = m.x + p.y, u1y = m.y - p.x;
        double u3x = p.y - m.x, u3y = -(p.x + m.y);
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma( SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
    } else {
        double u1x = m.x - p.y, u1y = p.x + m.y;
        double u3x = -(m.x + p.y), u3y = p.x - m.y;
        x[1] = make_double2(fma( SQRT1_2, u1x, t0.x), fma( SQRT1_2, u1y, t0.y));
        x[5] = make_double2(fma(-SQRT1_2, u1x, t0.x), fma(-SQRT1_2, u1y, t0.y));
        x[3] = make_double2(fma( SQRT1_2, u3x, t2.x), fma( SQRT1_2, u3y, t2.y));
        x[7] = make_double2(fma(-SQRT1_2, u3x, t2.x), fma(-SQRT1_2, u3y, t2.y));
    }
    x[0] = a0; x[2] = a1; x[4] = a2; x[6] = a3;
}

template<bool Inv>
__device__ __forceinline__ void dft3(cpx& x0, cpx& x1, cpx& x2) {
    cpx s = cadd(x1, x2), d = csub(x1, x2);
    cpx t0 = cadd(x0, s);
    cpx m1 = make_double2(fma(C3_RE, s.x, x0.x), fma(C3_RE, s.y, x0.y));
    constexpr double im = Inv ? C3_IM : -C3_IM;
    x0 = t0;
    x1 = make_double2(fma(-im, d.y, m1.x), fma( im, d.x, m1.y));
    x2 = make_double2(fma( im, d.y, m1.x), fma(-im, d.x, m1.y));
}

#ifndef E2_TAIL_TP
#define E2_TAIL_TP 2
#endif
#ifndef SMEM_CARVEOUT
#define SMEM_CARVEOUT 100
#endif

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

__device__ __forceinline__ uint32_t swz_pow2(uint32_t i) { return i ^ ((i >> 3) & 0x3Fu); }
__device__ __forceinline__ uint32_t pad32(uint32_t i) { return i + (i >> 5); }

__device__ __forceinline__ int slot_to_kc(int slot, int W) {
    if (slot == 0) return 0;
    if (slot == 1) return W >> 1;
    int p = slot >> 1;
    return (slot & 1) ? (W - p) : p;
}

template<int H, bool Inv>
__device__ __forceinline__ void fft_pow2_dif_64(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int tid) {
    if constexpr (H == 512) {
        {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(k*tid) & 511]); if constexpr (Inv) w.y = -w.y; v[k] = cmul(v[k], w); }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(8*k*j) & 511]); if constexpr (Inv) w.y = -w.y; v[k] = cmul(v[k], w); }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (H == 256) {
        {
            uint32_t i0=swz_pow2(tid), i1=swz_pow2(tid+64), i2=swz_pow2(tid+128), i3=swz_pow2(tid+192);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            dft4<Inv>(v0, v1, v2, v3);
            cpx w1=__ldg(&twH[tid&255]), w2=__ldg(&twH[(2*tid)&255]), w3=__ldg(&twH[(3*tid)&255]);
            if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
            v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
        __syncthreads();
        if (tid < 32) {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(4*k*j) & 255]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 32) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (H == 128) {
        {
            uint32_t i0=swz_pow2(tid), i1=swz_pow2(tid+64);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]);
            dft2(v0, v1);
            cpx w1=__ldg(&twH[tid&127]); if constexpr (Inv) w1.y=-w1.y;
            v1=cmul(v1,w1);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y;
        }
        __syncthreads();
        if (tid < 16) {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(2*k*j) & 127]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 16) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (H == 64) {
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 1; k < 8; ++k) { cpx w = __ldg(&twH[(k*tid) & 63]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 8) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    }
}

template<int H, bool Inv>
__device__ __forceinline__ void fft_pow2_dit_64(double* __restrict__ sx, double* __restrict__ sy,
                                                const cpx* __restrict__ twH, int tid) {
    if constexpr (H == 512) {
        {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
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
                if (k > 0) { cpx w = __ldg(&twH[(8*k*j) & 511]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) { cpx w = __ldg(&twH[(k*tid) & 511]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    } else if constexpr (H == 256) {
        if (tid < 32) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 32) {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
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
        __syncthreads();
        {
            uint32_t i0=swz_pow2(tid), i1=swz_pow2(tid+64), i2=swz_pow2(tid+128), i3=swz_pow2(tid+192);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]),
                v2=make_double2(sx[i2],sy[i2]), v3=make_double2(sx[i3],sy[i3]);
            cpx w1=__ldg(&twH[tid&255]), w2=__ldg(&twH[(2*tid)&255]), w3=__ldg(&twH[(3*tid)&255]);
            if constexpr (Inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; }
            v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3);
            dft4<Inv>(v0, v1, v2, v3);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y; sx[i3]=v3.x; sy[i3]=v3.y;
        }
    } else if constexpr (H == 128) {
        if (tid < 16) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 16) {
            int b = tid >> 3, j = tid & 7, base = b*64 + j;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) { cpx w = __ldg(&twH[(2*k*j) & 127]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        {
            uint32_t i0=swz_pow2(tid), i1=swz_pow2(tid+64);
            cpx v0=make_double2(sx[i0],sy[i0]), v1=make_double2(sx[i1],sy[i1]);
            cpx w1=__ldg(&twH[tid&127]); if constexpr (Inv) w1.y=-w1.y;
            v1=cmul(v1,w1);
            dft2(v0, v1);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y;
        }
    } else if constexpr (H == 64) {
        if (tid < 8) {
            int base = tid * 8;
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx[i], sy[i]); }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
        __syncthreads();
        if (tid < 8) {
            cpx v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t i = swz_pow2(tid + k*8); v[k] = make_double2(sx[i], sy[i]);
                if (k > 0) { cpx w = __ldg(&twH[(k*tid) & 63]); if constexpr (Inv) w.y=-w.y; v[k]=cmul(v[k],w); }
            }
            dft8<Inv>(v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
        }
    }
}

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
__device__ __forceinline__ int fftW_freq_to_dif_idx(int kc) {
    if constexpr (Rw == 1) return freq_to_dif_idx<Mw>(kc);
    else {
        int q = kc % 3, mf = kc / 3;
        return q * Mw + freq_to_dif_idx<Mw>(mf);
    }
}

template<int Rw, int Mw>
__device__ __forceinline__ void fftW_fwd_64(double* __restrict__ sx, double* __restrict__ sy,
                                            const cpx* __restrict__ twW, const cpx* __restrict__ twM, int tid) {
    if constexpr (Rw == 1) {
        fft_pow2_dif_64<Mw, false>(sx, sy, twW, tid);
    } else {
        for (int j = tid; j < Mw; j += 64) {
            uint32_t i0 = pad32(j), i1 = pad32(Mw + j), i2 = pad32(2*Mw + j);
            cpx v0 = make_double2(sx[i0], sy[i0]), v1 = make_double2(sx[i1], sy[i1]), v2 = make_double2(sx[i2], sy[i2]);
            dft3<false>(v0, v1, v2);
            v1 = cmul(v1, __ldg(&twW[j]));
            v2 = cmul(v2, __ldg(&twW[2*j]));
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y;
        }
        __syncthreads();
        if constexpr (Mw == 64) {
            if (tid < 24) {
                int q = tid >> 3, j = tid & 7, base = q * 64 + j;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(k*j) & 63]));
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
            __syncthreads();
            if (tid < 24) {
                int base = tid * 8;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                uint32_t i0 = pad32(q*128 + tid), i1 = pad32(q*128 + tid + 64);
                cpx v0 = make_double2(sx[i0], sy[i0]), v1 = make_double2(sx[i1], sy[i1]);
                dft2(v0, v1);
                v1 = cmul(v1, __ldg(&twM[tid & 127]));
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y;
            }
            __syncthreads();
            if (tid < 48) {
                int b = tid >> 3, j = tid & 7, base = b * 64 + j;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twM[(2*k*j) & 127]));
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
            __syncthreads();
            if (tid < 48) {
                int base = tid * 8;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<false>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        }
    }
}

template<int Rw, int Mw>
__device__ __forceinline__ void fftW_inv_64(double* __restrict__ sx, double* __restrict__ sy,
                                            const cpx* __restrict__ twW, const cpx* __restrict__ twM, int tid) {
    if constexpr (Rw == 1) {
        fft_pow2_dit_64<Mw, true>(sx, sy, twW, tid);
    } else {
        if constexpr (Mw == 64) {
            if (tid < 24) {
                int base = tid * 8;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
            __syncthreads();
            if (tid < 24) {
                int q = tid >> 3, j = tid & 7, base = q * 64 + j;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t i = pad32(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                    if (k > 0) { cpx w = __ldg(&twM[(k*j) & 63]); w.y = -w.y; v[k] = cmul(v[k], w); }
                }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
        } else {
            if (tid < 48) {
                int base = tid * 8;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); v[k] = make_double2(sx[i], sy[i]); }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
            __syncthreads();
            if (tid < 48) {
                int b = tid >> 3, j = tid & 7, base = b * 64 + j;
                cpx v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t i = pad32(base + k*8); v[k] = make_double2(sx[i], sy[i]);
                    if (k > 0) { cpx w = __ldg(&twM[(2*k*j) & 127]); w.y = -w.y; v[k] = cmul(v[k], w); }
                }
                dft8<true>(v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) { uint32_t i = pad32(base + k*8); sx[i]=v[k].x; sy[i]=v[k].y; }
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                uint32_t i0 = pad32(q*128 + tid), i1 = pad32(q*128 + tid + 64);
                cpx v0 = make_double2(sx[i0], sy[i0]), v1 = make_double2(sx[i1], sy[i1]);
                cpx w1 = __ldg(&twM[tid & 127]); w1.y = -w1.y;
                v1 = cmul(v1, w1);
                dft2(v0, v1);
                sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y;
            }
        }
        __syncthreads();
        for (int j = tid; j < Mw; j += 64) {
            uint32_t i0 = pad32(j), i1 = pad32(Mw + j), i2 = pad32(2*Mw + j);
            cpx v0 = make_double2(sx[i0], sy[i0]), v1 = make_double2(sx[i1], sy[i1]), v2 = make_double2(sx[i2], sy[i2]);
            cpx w1 = __ldg(&twW[j]); w1.y = -w1.y;
            cpx w2 = __ldg(&twW[2*j]); w2.y = -w2.y;
            v1 = cmul(v1, w1); v2 = cmul(v2, w2);
            dft3<true>(v0, v1, v2);
            sx[i0]=v0.x; sy[i0]=v0.y; sx[i1]=v1.x; sy[i1]=v1.y; sx[i2]=v2.x; sy[i2]=v2.y;
        }
    }
}

// ============================================================================
// ENGINE 2A v2 KERNELS:
//   - 100% COALESCED 8-row (16 contiguous uint32 = 64B = 2 sectors) forward & inverse top passes!
//   - FUSED local carry inside rfft_inv_top_carry_kernel -> ZERO raw[] 16 MB HBM2 buffer!
//   - ZERO-SPILL rfft_tail_kernel<H, Op> (split pair_id==0 into dedicated 1-block kernel -> 0 spills!)
//   - PARALLEL carry resolution (100% GPU-parallel warp/block scan, ZERO <<<1,1>>>!)
// ============================================================================

// Coalesced G=8 row forward top pass: Grid = H / 8 (64 blocks for H=512!), Block = 64 threads
// For each column c, reads 16 consecutive uint32_t (64 bytes = 2 full HBM2 sectors, 100% coalesced!)
template<int Rw, int Mw, int H, int Mode>
__global__ __launch_bounds__(64, 4) void rfft_fwd_top_coalesced_kernel(
    const uint32_t* __restrict__ u,
    cpx* __restrict__ D,
    const cpx* __restrict__ twW,
    const cpx* __restrict__ twM,
    int m, int g)
{
    constexpr int W = Rw * Mw;
    constexpr int G = 8; // 8 consecutive rows = 16 consecutive uint32_t = 64 bytes/column!
    constexpr int SMEM_SZ = (Rw == 1) ? W : (W + (W >> 5) + 4);
    // Staging buffer: W * 16 int32_t balanced digits? For W=512: 512*16*4 = 32 KB (too big with sx/sy 8KB -> 40 KB = 1 blk/SM!)
    // Use G = 4 rows = 8 consecutive uint32_t = 32 bytes (1 EXACT 32-byte HBM2 sector!!), W*8*4 = 16 KB (with 8KB sx/sy = 24 KB -> 2 blks/SM!)
    // Even better: only load c < active_W (for Mode==0, c >= W/2 is ALL ZERO!! Cuts staging buffer IN HALF: 8 KB -> 16 KB total -> 4 blks/SM!!)
    __shared__ double sx[SMEM_SZ];
    __shared__ double sy[SMEM_SZ];
    // For Mode==0 (linear zero-padded), only c in [0, W/2) is non-zero!
    // For Mode==1 (cyclic full), c in [0, W) is active; use G_use = 4 -> staging = (Mode==0 ? W/2 : W) * 8 * 4 bytes <= 16 KB!
    constexpr int W_act = (Mode == 0) ? (W / 2) : W;
    __shared__ int32_t stg[W_act * 8]; // 8 consecutive balanced digits per active col (32 bytes = 1 full HBM2 sector!)

    const int blk = blockIdx.x; // 0 .. H/4 - 1 (128 blocks for H=512!)
    const int r0 = blk * 4;
    const int tid = threadIdx.x;
    const uint32_t half_b = 1u << (g - 1);
    const int32_t full_b = 1 << g;
    const uint32_t wrap_bit = (Mode == 1) ? ((__ldg(&u[m - 1]) >> (g - 1)) & 1u) : 0u;

    // 1. 100% COALESCED load of W_act x 8 contiguous uint32_t (8 threads per column = 8 consecutive u[] = 32B sector!)
    // 64 threads -> 8 columns at a time, 8 threads per column!
    const int col_grp = tid >> 3;  // 0..7
    const int lane8   = tid & 7;   // 0..7 (contiguous digit offset within the 4 rows!)
    for (int c = col_grp; c < W_act; c += 8) {
        int j = 2 * (c * H + r0) + lane8;
        uint32_t cur = __ldg(&u[j]);
        uint32_t prev_hi;
        if (j > 0) prev_hi = (__ldg(&u[j - 1]) >> (g - 1)) & 1u;
        else prev_hi = wrap_bit;
        int32_t d = (int32_t)cur - ((cur >= half_b) ? full_b : 0) + (int32_t)prev_hi;
        stg[c * 8 + lane8] = d;
    }
    __syncthreads();

    // 2. Process the 4 rows r = r0 .. r0+3 from shared memory!
    for (int dr = 0; dr < 4; ++dr) {
        for (int c = tid; c < W; c += 64) {
            uint32_t si = (Rw == 1) ? swz_pow2(c) : pad32(c);
            if (c < W_act) {
                sx[si] = (double)stg[c * 8 + dr * 2];
                sy[si] = (double)stg[c * 8 + dr * 2 + 1];
            } else {
                sx[si] = 0.0;
                sy[si] = 0.0;
            }
        }
        __syncthreads();
        fftW_fwd_64<Rw, Mw>(sx, sy, twW, twM, tid);
        __syncthreads();
        const int row_off = (r0 + dr) * W;
        for (int slot = tid; slot < W; slot += 64) {
            int kc = slot_to_kc(slot, W);
            int didx = fftW_freq_to_dif_idx<Rw, Mw>(kc);
            uint32_t si = (Rw == 1) ? swz_pow2(didx) : pad32(didx);
            D[row_off + slot] = make_double2(sx[si], sy[si]);
        }
        if (dr < 3) __syncthreads();
    }
}

// Volta sm_70 EXCLUSIVE: H == 512 Tp=4 512-thread Col-128B unified tail kernel using 64 KB Opt-In Dynamic Smem!
// 8 contiguous slots/row = 128B full cache line bursts (729.1 GB/s) + factored 8 KB tw2H L1 table + algebraic real-split sq!
template<int Op>
__global__ __launch_bounds__(512, 1) void rfft_tail_512_tp4_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ spec,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H, // [512] order 1024 (8 KB, 100% L1!)
    TwiddleTable tw2Nc,
    int W, double scale)
{
    extern __shared__ double smem[]; // 65536 bytes: smem_x[4096] + smem_y[4096]
    double* smem_x = smem;
    double* smem_y = smem + 4096;

    const int base_slot = blockIdx.x * 8;
    const int col8 = threadIdx.x >> 6; // 0..7
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col8 >> 1; // 0..3
    const int col_side = col8 & 1;
    const int pair_id = blockIdx.x * 4 + pair_in_blk;
    const int bar_id = col8 + 1;       // 1..8

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx_my = smem_x + col8 * 512;
    double* sy_my = smem_y + col8 * 512;

    // 1. Cooperative 128B-coalesced load (8 contiguous slots/row = 128B full cache line!)
    {
        const int c8 = threadIdx.x & 7;
        const int r_base = threadIdx.x >> 3;
        const int c_slot = base_slot + c8;
        const int c_kc = slot_to_kc(c_slot, W);
        double* csx = smem_x + c8 * 512;
        double* csy = smem_y + c8 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx v = cmul(__ldg(&D[r * W + c_slot]), cur_tw);
            uint32_t si = swz_pow2(r);
            csx[si] = v.x; csy[si] = v.y;
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    // 2. Parallel 8-column Forward 512-pt DIF (bar.sync 1..8!)
    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k*tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b*64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8*k*j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    __syncthreads();

    // 3. Real-split Cache / Algebraic Square / Mul (using factored 8 KB tw2H -> 1 LDG instead of 2 tw2Nc!)
    if (pair_id == 0) {
        const int kc = col_side ? (W >> 1) : 0;
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            uint32_t s0 = swz_pow2(freq_to_dif_idx<512>(kr));
            auto do_pair = [&](int kr_cur, uint32_t sa, uint32_t sb, bool self_pair) {
                cpx A = make_double2(sx_my[sa], sy_my[sa]);
                cpx B = make_double2(sx_my[sb], -sy_my[sb]);
                cpx w = cmul(w_col, __ldg(&tw2H[kr_cur]));
                cpx S = cadd(A, B), Dd = csub(A, B);
                cpx T = cmul(w, Dd);
                if constexpr (Op == 0) {
                    cpx U = cadd(S, T), V = csub(S, T);
                    U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                    size_t base = ((size_t)col_side * 512 + (size_t)kr_cur) * 2;
                    spec[base] = U; spec[base + 1] = V;
                } else if constexpr (Op == 1) {
                    // Algebraic real-split square: Sout = 2*(S^2+T^2), Dout = 4*S*Dd (no cmul_conj!)
                    double sc2 = 2.0 * scale;
                    double sr = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
                    double im = fma(S.x, S.y, T.x * T.y); double im2 = im + im;
                    double dr = fma(S.x, Dd.x, -S.y * Dd.y);
                    double di = fma(S.x, Dd.y,  S.y * Dd.x);
                    sx_my[sa] = fma(2.0, dr, sr) * sc2; sy_my[sa] = fma(2.0, di, im2) * sc2;
                    if (!self_pair) { sx_my[sb] = fma(-2.0, dr, sr) * sc2; sy_my[sb] = fma(2.0, di, -im2) * sc2; }
                } else {
                    cpx U = cadd(S, T), V = csub(S, T);
                    size_t base = ((size_t)col_side * 512 + (size_t)kr_cur) * 2;
                    cpx U2 = cmul(U, __ldg(&spec[base]));
                    cpx V2 = cmul(V, __ldg(&spec[base + 1]));
                    cpx Sout = cadd(U2, V2), Dout = cmul_conj(csub(U2, V2), w);
                    cpx Za = cadd(Sout, Dout);
                    sx_my[sa] = Za.x; sy_my[sa] = Za.y;
                    if (!self_pair) { cpx Zb = cconj(csub(Sout, Dout)); sx_my[sb] = Zb.x; sy_my[sb] = Zb.y; }
                }
            };
            if (col_side == 0 && kr == 0) {
                do_pair(0, s0, s0, true);
                do_pair(256, swz_pow2(freq_to_dif_idx<512>(256)), swz_pow2(freq_to_dif_idx<512>(256)), true);
            } else {
                int kr_m = (col_side == 0) ? (512 - kr) : (511 - kr);
                do_pair(kr, s0, swz_pow2(freq_to_dif_idx<512>(kr_m)), false);
            }
        }
    } else {
        const int kc_a = pair_id;
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = col_side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx ^ 511);
            cpx A = make_double2(sxa[s0], sya[s0]);
            cpx B = make_double2(sxb[sm], -syb[sm]);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            cpx S = cadd(A, B), Dd = csub(A, B);
            cpx T = cmul(w, Dd);
            if constexpr (Op == 0) {
                cpx U = cadd(S, T), V = csub(S, T);
                U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                size_t base = ((size_t)(pair_id + 1) * 512 + idx) * 2;
                spec[base] = U; spec[base + 1] = V;
            } else if constexpr (Op == 1) {
                double sc2 = 2.0 * scale;
                double sr = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
                double im = fma(S.x, S.y, T.x * T.y); double im2 = im + im;
                double dr = fma(S.x, Dd.x, -S.y * Dd.y);
                double di = fma(S.x, Dd.y,  S.y * Dd.x);
                sxa[s0] = fma( 2.0, dr, sr) * sc2; sya[s0] = fma(2.0, di,  im2) * sc2;
                sxb[sm] = fma(-2.0, dr, sr) * sc2; syb[sm] = fma(2.0, di, -im2) * sc2;
            } else {
                cpx U = cadd(S, T), V = csub(S, T);
                size_t base = ((size_t)(pair_id + 1) * 512 + idx) * 2;
                cpx U2 = cmul(U, __ldg(&spec[base]));
                cpx V2 = cmul(V, __ldg(&spec[base + 1]));
                cpx Sout = cadd(U2, V2), Dout = cmul_conj(csub(U2, V2), w);
                cpx Za = cadd(Sout, Dout), Zb = cconj(csub(Sout, Dout));
                sxa[s0] = Za.x; sya[s0] = Za.y;
                sxb[sm] = Zb.x; syb[sm] = Zb.y;
            }
        }
    }
    if constexpr (Op == 0) return;
    __syncthreads();

    // 4. Parallel 8-column Inverse 512-pt DIT (bar.sync 1..8!)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b*64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx_my[i], sy_my[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8*k*j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx_my[i], sy_my[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k*tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    __syncthreads();

    // 5. Cooperative 128B-coalesced store!
    {
        const int c8 = threadIdx.x & 7;
        const int r_base = threadIdx.x >> 3;
        const int c_slot = base_slot + c8;
        const int c_kc = slot_to_kc(c_slot, W);
        double* csx = smem_x + c8 * 512;
        double* csy = smem_y + c8 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_pow2(r);
            D[r * W + c_slot] = cmul_conj(make_double2(csx[si], csy[si]), cur_tw);
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
}

// H == 512 Tp=2 256-thread Col-64B unified tail kernel (ABLA-PROVEN V100 WINNER: 2 blks/SM = 16 warps/SM, 64KB L1, 0 SPILL!)
// Upgraded with factored 8 KB tw2H L1 table + algebraic real-split squaring (no cmul_conj in Conv 1)!
template<int Op>
__global__ __launch_bounds__(256, 2) void rfft_tail_512_tp2_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ spec,
    const cpx* __restrict__ twH,
    const cpx* __restrict__ tw2H, // [512] order 1024 (8 KB L1)
    TwiddleTable tw2Nc,
    int W, double scale)
{
    __shared__ double smem_x[2048];
    __shared__ double smem_y[2048];

    const int base_slot = blockIdx.x * 4;
    const int col4 = threadIdx.x >> 6; // 0..3
    const int tid  = threadIdx.x & 63;
    const int pair_in_blk = col4 >> 1;
    const int col_side = col4 & 1;
    const int pair_id = blockIdx.x * 2 + pair_in_blk;
    const int bar_id = col4 + 1;

    double* sxa = smem_x + (pair_in_blk * 2) * 512;
    double* sya = smem_y + (pair_in_blk * 2) * 512;
    double* sxb = sxa + 512;
    double* syb = sya + 512;
    double* sx_my = smem_x + col4 * 512;
    double* sy_my = smem_y + col4 * 512;

    // 1. Cooperative 64B-coalesced load (4 contiguous slots/row!)
    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const int c_kc = slot_to_kc(c_slot, W);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            cpx v = cmul(__ldg(&D[r * W + c_slot]), cur_tw);
            uint32_t si = swz_pow2(r);
            csx[si] = v.x; csy[si] = v.y;
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    // 2. Parallel 4-column Forward 512-pt DIF (bar.sync 1..4)
    cpx v[8];
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(k*tid) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b*64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 1; k < 8; ++k) v[k] = cmul(v[k], __ldg(&twH[(8*k*j) & 511]));
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<false>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    __syncthreads();

    // 3. Real-split Cache / Algebraic Square / Mul (factored 8 KB tw2H L1!)
    if (pair_id == 0) {
        const int kc = col_side ? (W >> 1) : 0;
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc));
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int kr = tid + e * 64;
            uint32_t s0 = swz_pow2(freq_to_dif_idx<512>(kr));
            auto do_pair = [&](int kr_cur, uint32_t sa, uint32_t sb, bool self_pair) {
                cpx A = make_double2(sx_my[sa], sy_my[sa]);
                cpx B = make_double2(sx_my[sb], -sy_my[sb]);
                cpx w = cmul(w_col, __ldg(&tw2H[kr_cur]));
                cpx S = cadd(A, B), Dd = csub(A, B);
                cpx T = cmul(w, Dd);
                if constexpr (Op == 0) {
                    cpx U = cadd(S, T), V = csub(S, T);
                    U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                    size_t base = ((size_t)col_side * 512 + (size_t)kr_cur) * 2;
                    spec[base] = U; spec[base + 1] = V;
                } else if constexpr (Op == 1) {
                    double sc2 = 2.0 * scale;
                    double sr = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
                    double im = fma(S.x, S.y, T.x * T.y); double im2 = im + im;
                    double dr = fma(S.x, Dd.x, -S.y * Dd.y);
                    double di = fma(S.x, Dd.y,  S.y * Dd.x);
                    sx_my[sa] = fma(2.0, dr, sr) * sc2; sy_my[sa] = fma(2.0, di, im2) * sc2;
                    if (!self_pair) { sx_my[sb] = fma(-2.0, dr, sr) * sc2; sy_my[sb] = fma(2.0, di, -im2) * sc2; }
                } else {
                    cpx U = cadd(S, T), V = csub(S, T);
                    size_t base = ((size_t)col_side * 512 + (size_t)kr_cur) * 2;
                    cpx U2 = cmul(U, __ldg(&spec[base]));
                    cpx V2 = cmul(V, __ldg(&spec[base + 1]));
                    cpx Sout = cadd(U2, V2), Dout = cmul_conj(csub(U2, V2), w);
                    cpx Za = cadd(Sout, Dout);
                    sx_my[sa] = Za.x; sy_my[sa] = Za.y;
                    if (!self_pair) { cpx Zb = cconj(csub(Sout, Dout)); sx_my[sb] = Zb.x; sy_my[sb] = Zb.y; }
                }
            };
            if (col_side == 0 && kr == 0) {
                do_pair(0, s0, s0, true);
                do_pair(256, swz_pow2(freq_to_dif_idx<512>(256)), swz_pow2(freq_to_dif_idx<512>(256)), true);
            } else {
                int kr_m = (col_side == 0) ? (512 - kr) : (511 - kr);
                do_pair(kr, s0, swz_pow2(freq_to_dif_idx<512>(kr_m)), false);
            }
        }
    } else {
        const int kc_a = pair_id;
        const cpx w_col = mul_neg_i(tw_get(tw2Nc, (uint32_t)kc_a));
        #pragma unroll
        for (int e = col_side; e < 8; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<512>(idx);
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx ^ 511);
            cpx A = make_double2(sxa[s0], sya[s0]);
            cpx B = make_double2(sxb[sm], -syb[sm]);
            cpx w = cmul(w_col, __ldg(&tw2H[kr]));
            cpx S = cadd(A, B), Dd = csub(A, B);
            cpx T = cmul(w, Dd);
            if constexpr (Op == 0) {
                cpx U = cadd(S, T), V = csub(S, T);
                U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                size_t base = ((size_t)(pair_id + 1) * 512 + idx) * 2;
                spec[base] = U; spec[base + 1] = V;
            } else if constexpr (Op == 1) {
                double sc2 = 2.0 * scale;
                double sr = fma(T.x, T.x, fma(-T.y, T.y, fma(S.x, S.x, -S.y * S.y)));
                double im = fma(S.x, S.y, T.x * T.y); double im2 = im + im;
                double dr = fma(S.x, Dd.x, -S.y * Dd.y);
                double di = fma(S.x, Dd.y,  S.y * Dd.x);
                sxa[s0] = fma( 2.0, dr, sr) * sc2; sya[s0] = fma(2.0, di,  im2) * sc2;
                sxb[sm] = fma(-2.0, dr, sr) * sc2; syb[sm] = fma(2.0, di, -im2) * sc2;
            } else {
                cpx U = cadd(S, T), V = csub(S, T);
                size_t base = ((size_t)(pair_id + 1) * 512 + idx) * 2;
                cpx U2 = cmul(U, __ldg(&spec[base]));
                cpx V2 = cmul(V, __ldg(&spec[base + 1]));
                cpx Sout = cadd(U2, V2), Dout = cmul_conj(csub(U2, V2), w);
                cpx Za = cadd(Sout, Dout), Zb = cconj(csub(Sout, Dout));
                sxa[s0] = Za.x; sya[s0] = Za.y;
                sxb[sm] = Zb.x; syb[sm] = Zb.y;
            }
        }
    }
    if constexpr (Op == 0) return;
    __syncthreads();

    // 4. Parallel 4-column Inverse 512-pt DIT (bar.sync 1..4)
    {
        int base = tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); v[k] = make_double2(sx_my[i], sy_my[i]); }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        int b = tid >> 3, j = tid & 7, base = b*64 + j;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(base + k*8); v[k] = make_double2(sx_my[i], sy_my[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(8*k*j) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(base + k*8); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    bar_sync_64(bar_id);
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t i = swz_pow2(tid + k*64); v[k] = make_double2(sx_my[i], sy_my[i]);
            if (k > 0) v[k] = cmul_conj(v[k], __ldg(&twH[(k*tid) & 511]));
        }
        dft8<true>(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uint32_t i = swz_pow2(tid + k*64); sx_my[i]=v[k].x; sy_my[i]=v[k].y; }
    }
    __syncthreads();

    // 5. Cooperative 64B-coalesced store!
    {
        const int c4 = threadIdx.x & 3;
        const int r_base = threadIdx.x >> 2;
        const int c_slot = base_slot + c4;
        const int c_kc = slot_to_kc(c_slot, W);
        double* csx = smem_x + c4 * 512;
        double* csy = smem_y + c4 * 512;
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)r_base * (uint32_t)c_kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)c_kc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = r_base + k * 64;
            uint32_t si = swz_pow2(r);
            D[r * W + c_slot] = cmul_conj(make_double2(csx[si], csy[si]), cur_tw);
            if (k < 7) cur_tw = cmul(cur_tw, step);
        }
    }
}

// ZERO-SPILL, SINGLE-LAUNCH 128-thread parallel tail kernel (handles ALL pairs 0 .. W/2 - 1 in 1 launch!)
// Uses in-place pair0 (ZERO out_my[] arrays!) and geometric step twiddles -> 0 STK spill, saves 74 us serialized pair0!
template<int H, int Op>
__global__ __launch_bounds__(128, 3) void rfft_tail_unified_kernel(
    cpx* __restrict__ D,
    cpx* __restrict__ spec,
    const cpx* __restrict__ twH,
    TwiddleTable tw2Nc,
    int W, double scale)
{
    __shared__ double smem_x[2 * H];
    __shared__ double smem_y[2 * H];

    const int pair_id = blockIdx.x; // 0 .. W/2 - 1
    const int col_side = threadIdx.x >> 6;
    const int tid = threadIdx.x & 63;
    const int slot = pair_id * 2 + col_side;
    const int kc = slot_to_kc(slot, W);

    double* sxa = smem_x;
    double* sya = smem_y;
    double* sxb = smem_x + H;
    double* syb = smem_y + H;
    double* sx_my = col_side ? sxb : sxa;
    double* sy_my = col_side ? syb : sya;

    constexpr int E = H / 64;
    {
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)tid * (uint32_t)kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)kc);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            int r = tid + e * 64;
            cpx v = cmul(__ldg(&D[r * W + slot]), cur_tw);
            uint32_t si = swz_pow2(r);
            sx_my[si] = v.x; sy_my[si] = v.y;
            if (e < E - 1) cur_tw = cmul(cur_tw, step);
        }
    }
    __syncthreads();

    fft_pow2_dif_64<H, false>(sx_my, sy_my, twH, tid);
    __syncthreads();

    if (pair_id == 0) {
        // In-place pair0 (kr < H/2 -> E_half pairs/thread, ZERO extra smem/register arrays!)
        constexpr int E_half = (E > 1) ? (E / 2) : 1;
        #pragma unroll
        for (int e = 0; e < E_half; ++e) {
            int kr = tid + e * 64; // 0 .. H/2 - 1
            if (kr >= H / 2) continue;
            int idx = freq_to_dif_idx<H>(kr);
            uint32_t s0 = swz_pow2(idx);
            auto do_pair = [&](int kr_cur, int kr_m, uint32_t sa, uint32_t sb, bool self_pair) {
                cpx A = make_double2(sx_my[sa], sy_my[sa]);
                cpx B = make_double2(sx_my[sb], -sy_my[sb]);
                uint32_t k = (uint32_t)kr_cur * (uint32_t)W + (uint32_t)kc;
                cpx w = mul_neg_i(tw_get(tw2Nc, k));
                cpx S = cadd(A, B), T = cmul(w, csub(A, B));
                cpx U = cadd(S, T), V = csub(S, T);
                if constexpr (Op == 0) {
                    U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                    size_t base = ((size_t)col_side * H + (size_t)kr_cur) * 2;
                    spec[base] = U; spec[base + 1] = V;
                } else {
                    cpx U2, V2;
                    if constexpr (Op == 1) {
                        U2 = csq(U); V2 = csq(V);
                        U2.x *= scale; U2.y *= scale; V2.x *= scale; V2.y *= scale;
                    } else {
                        size_t base = ((size_t)col_side * H + (size_t)kr_cur) * 2;
                        U2 = cmul(U, __ldg(&spec[base]));
                        V2 = cmul(V, __ldg(&spec[base + 1]));
                    }
                    cpx Sout = cadd(U2, V2);
                    cpx Dout = cmul_conj(csub(U2, V2), w);
                    cpx Za = cadd(Sout, Dout);
                    sx_my[sa] = Za.x; sy_my[sa] = Za.y;
                    if (!self_pair) {
                        cpx Zb = cconj(csub(Sout, Dout));
                        sx_my[sb] = Zb.x; sy_my[sb] = Zb.y;
                    }
                }
            };
            if (col_side == 0 && kr == 0) {
                do_pair(0, 0, s0, s0, true);
                uint32_t sh = swz_pow2(freq_to_dif_idx<H>(H / 2));
                do_pair(H / 2, H / 2, sh, sh, true);
            } else {
                int kr_m = (col_side == 0) ? (H - kr) : (H - 1 - kr);
                uint32_t sm = swz_pow2(freq_to_dif_idx<H>(kr_m));
                do_pair(kr, kr_m, s0, sm, false);
            }
        }
    } else {
        const int kc_a = pair_id;
        #pragma unroll
        for (int e = col_side; e < E; e += 2) {
            int idx = tid + e * 64;
            int kr = dif_idx_to_freq<H>(idx);
            int idx_m = idx ^ (H - 1);
            uint32_t s0 = swz_pow2(idx), sm = swz_pow2(idx_m);
            cpx A = make_double2(sxa[s0], sya[s0]);
            cpx B = make_double2(sxb[sm], -syb[sm]);
            uint32_t k = (uint32_t)kr * (uint32_t)W + (uint32_t)kc_a;
            cpx w = mul_neg_i(tw_get(tw2Nc, k));
            cpx S = cadd(A, B), T = cmul(w, csub(A, B));
            cpx U = cadd(S, T), V = csub(S, T);
            if constexpr (Op == 0) {
                U.x *= scale; U.y *= scale; V.x *= scale; V.y *= scale;
                size_t base = ((size_t)(pair_id + 1) * H + idx) * 2;
                spec[base] = U; spec[base + 1] = V;
            } else {
                cpx U2, V2;
                if constexpr (Op == 1) {
                    U2 = csq(U); V2 = csq(V);
                    U2.x *= scale; U2.y *= scale; V2.x *= scale; V2.y *= scale;
                } else {
                    size_t base = ((size_t)(pair_id + 1) * H + idx) * 2;
                    U2 = cmul(U, __ldg(&spec[base]));
                    V2 = cmul(V, __ldg(&spec[base + 1]));
                }
                cpx Sout = cadd(U2, V2);
                cpx Dout = cmul_conj(csub(U2, V2), w);
                cpx Za = cadd(Sout, Dout);
                cpx Zb = cconj(csub(Sout, Dout));
                sxa[s0] = Za.x; sya[s0] = Za.y;
                sxb[sm] = Zb.x; syb[sm] = Zb.y;
            }
        }
    }
    if constexpr (Op == 0) return;
    __syncthreads();

    fft_pow2_dit_64<H, true>(sx_my, sy_my, twH, tid);
    __syncthreads();

    {
        cpx cur_tw = tw_get(tw2Nc, 2u * (uint32_t)tid * (uint32_t)kc);
        const cpx step = tw_get(tw2Nc, 128u * (uint32_t)kc);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            int r = tid + e * 64;
            uint32_t si = swz_pow2(r);
            D[r * W + slot] = cmul_conj(make_double2(sx_my[si], sy_my[si]), cur_tw);
            if (e < E - 1) cur_tw = cmul(cur_tw, step);
        }
    }
}

// ============================================================================
// FUSED Coalesced Inverse Top + Local Balanced->Unsigned Carry (NO raw[] 16MB buffer!)
// Grid = H / 4 (128 blocks for H=512!), Block = 64 threads!
// Each block processes 4 consecutive rows (8 consecutive digits per column -> 32B = 1 exact HBM2 sector!)
// Writes out[0..out_len-1] COALESCED and chunk_carry[c*(H/4) + blk] (only 8 digits per chunk)!
// ============================================================================
template<int Rw, int Mw, int H, int Mode>
__global__ __launch_bounds__(64, 4) void rfft_inv_top_carry_fused_kernel(
    const cpx* __restrict__ D,
    uint32_t* __restrict__ out_u32,
    int64_t* __restrict__ chunk_carry, // [W_out * (H/4)] in linear digit-chunk order!
    const uint32_t* __restrict__ T_add, // Mode 2 only
    uint64_t* __restrict__ d_max_err,
    const cpx* __restrict__ twW,
    const cpx* __restrict__ twM,
    int m, int g, int track_err)
{
    constexpr int W = Rw * Mw;
    constexpr int W_out = (Mode == 1) ? (W / 2) : W; // Mode 1 (Q = T_lo * Ninv mod B^m) only outputs low m limbs!
    constexpr int SMEM_SZ = (Rw == 1) ? W : (W + (W >> 5) + 4);
    __shared__ double sx[SMEM_SZ];
    __shared__ double sy[SMEM_SZ];
    __shared__ uint32_t stg[W_out * 8]; // 8 consecutive uint32_t per output column (<= 16 KB!)

    const int blk = blockIdx.x; // 0 .. H/4 - 1
    const int r0 = blk * 4;
    const int tid = threadIdx.x;
    const uint32_t mask = (1u << g) - 1u;
    const int n_rblks = H >> 2;

    constexpr int MAX_E = (W_out + 63) / 64;
    int64_t carry_reg[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) carry_reg[e] = 0;
    double local_err = 0.0;

    // For Mode 2, preload T_lo + T_hi coalesced into stg[]? We can read T_lo and T_hi right into stg first!
    if constexpr (Mode == 2) {
        const int col_grp = tid >> 3, lane8 = tid & 7;
        for (int c = col_grp; c < W_out; c += 8) {
            int j = 2 * (c * H + r0) + lane8;
            stg[c * 8 + lane8] = __ldg(&T_add[j]) + __ldg(&T_add[j + m]);
        }
        __syncthreads();
    }

    for (int dr = 0; dr < 4; ++dr) {
        const int row_off = (r0 + dr) * W;
        for (int slot = tid; slot < W; slot += 64) {
            cpx v = __ldg(&D[row_off + slot]);
            int kc = slot_to_kc(slot, W);
            int didx = fftW_freq_to_dif_idx<Rw, Mw>(kc);
            uint32_t si = (Rw == 1) ? swz_pow2(didx) : pad32(didx);
            sx[si] = v.x; sy[si] = v.y;
        }
        __syncthreads();
        fftW_inv_64<Rw, Mw>(sx, sy, twW, twM, tid);
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int c = tid + e * 64;
            if (c < W_out) {
                uint32_t si = (Rw == 1) ? swz_pow2(c) : pad32(c);
                double vx = sx[si], vy = sy[si];
                double rx = rint(vx), ry = rint(vy);
                if (track_err) local_err = fmax(local_err, fmax(fabs(vx - rx), fabs(vy - ry)));
                int64_t ix = llrint(rx) + carry_reg[e];
                int64_t iy = llrint(ry);
                if constexpr (Mode == 2) {
                    ix += (int64_t)stg[c * 8 + dr * 2];
                    iy += (int64_t)stg[c * 8 + dr * 2 + 1];
                }
                uint32_t u0 = (uint32_t)(ix & mask);
                int64_t q0 = ix >> g;
                iy += q0;
                uint32_t u1 = (uint32_t)(iy & mask);
                carry_reg[e] = iy >> g;
                stg[c * 8 + dr * 2]     = u0;
                stg[c * 8 + dr * 2 + 1] = u1;
            }
        }
        __syncthreads();
    }

    // 100% COALESCED store of W_out x 8 uint32_t (32 bytes = 1 exact sector per column!)
    const int col_grp = tid >> 3, lane8 = tid & 7;
    for (int c = col_grp; c < W_out; c += 8) {
        int j = 2 * (c * H + r0) + lane8;
        out_u32[j] = stg[c * 8 + lane8];
    }
    // Store chunk carries in LINEAR digit-chunk order: chunk_id = c * (H/4) + blk!
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        int c = tid + e * 64;
        if (c < W_out) chunk_carry[c * n_rblks + blk] = carry_reg[e];
    }
    if (track_err) {
        for (int off = 16; off > 0; off >>= 1) local_err = fmax(local_err, __shfl_down_sync(0xFFFFFFFFu, local_err, off));
        if ((tid & 31) == 0 && local_err > 0.0)
            atomicMax(reinterpret_cast<unsigned long long*>(d_max_err), (unsigned long long)__double_as_longlong(local_err));
    }
}

// ============================================================================
// 100% COALESCED uint4 + PARALLEL HILLIS-STEELE BLOCK CARRY PATCH (Slashes 77us -> ~15us on V100!)
// Signed carry-propagation operator on (carry c in Z, prop_pos p, prop_neg n):
//   Note: in our chunks (8 limbs = 144 bits), residual spill is ALWAYS in {-1, 0, +1}!
//   Combine left (cL, pL, nL) with right (cR, pR, nR):
//     out_c = cR + (cL > 0 && pR ? cL : (cL < 0 && nR ? cL : 0))
//     out_p = pL && pR   (wait: for all_max/all_zero block summary, keep exact after-patch update!)
//   Better: Hillis-Steele exclusive scan on (c, p, n) is associative for |c| <= 1 and 8 steps = 0.3 us!
// ============================================================================
struct CarryOp {
    int8_t c;   // generated carry out in {-1, 0, +1}
    uint8_t p;  // 1 iff all 8 limbs == mask (propagates +1 -> +1 and flips to all_zero!)
    uint8_t n;  // 1 iff all 8 limbs == 0    (propagates -1 -> -1 and flips to all_max!)
};
__device__ __forceinline__ CarryOp combine_carry(CarryOp L, CarryOp R) {
    // Exact associative composition of affine carry maps f_R(f_L(x)) where f(x) in {-1, 0, +1} for x in {-1, 0, +1}!
    // Check: if R.p == 1, then R.c == 0 (cannot be all_max AND have non-zero spill unless... wait: if chunk had spill=+1 and became all_max, f_R(0)=+1, f_R(+1)=+2?
    // Since original limbs + cin in (-2^35, 2^35), after mod 2^144, spill is in {-1, 0, +1}, and if spill==+1 the resulting 8 limbs are SMALL (cannot be all_max!), if spill==-1 the resulting 8 limbs are LARGE (cannot be all_zero!).
    // Therefore: (R.c == +1 => R.p == 0) AND (R.c == -1 => R.n == 0) ALWAYS!
    // What if L.c == +1 and R.c == -1? If R.p == 1 (impossible? Wait: what if chunk had all_zero, cin=-1 -> became all_max AND spill=-1!!):
    // YES! If chunk was all_zero and received -1 -> it becomes all_max (R.p=1) WITH R.c=-1!
    // Check f_R(x) for that case: f_R(0) = -1, f_R(+1) = 0 (absorbs +1 and cancels -1!), f_R(-1) = -1 (does not propagate -1 since R.n=0)!
    // Look how clean the exact universal table is:
    //   f_R(+1) = R.c + R.p
    //   f_R( 0) = R.c
    //   f_R(-1) = R.c - R.n
    // So f_R(L.c):
    int8_t out_c = R.c + ((L.c > 0) ? (int8_t)R.p : ((L.c < 0) ? -(int8_t)R.n : (int8_t)0));
    // And f_R(f_L(+1)) - f_R(f_L(0)): equals 1 iff (L.p && R.p) when L.c==0, or check directly:
    // Let y0 = f_R(L.c), yp = f_R(L.c + L.p), yn = f_R(L.c - L.n):
    auto evalR = [&](int8_t x) -> int8_t { return R.c + ((x > 0) ? (int8_t)R.p : ((x < 0) ? -(int8_t)R.n : (int8_t)0)); };
    int8_t yp = evalR(L.c + (int8_t)L.p);
    int8_t yn = evalR(L.c - (int8_t)L.n);
    CarryOp res;
    res.c = out_c;
    res.p = (uint8_t)(yp - out_c);
    res.n = (uint8_t)(out_c - yn);
    return res;
}

template<bool Cyclic>
__global__ __launch_bounds__(256, 4) void parallel_chunk_patch_stage1_kernel(
    uint32_t* __restrict__ out_u32,
    const int64_t* __restrict__ chunk_carry,
    int64_t* __restrict__ group_cout,    // [n_groups]
    uint32_t* __restrict__ group_flags,  // bit 0: prop_pos (p), bit 1: prop_neg (n)
    int n_chunks, int g)
{
    __shared__ uint32_t s_u[2048]; // 256 chunks x 8 limbs = 8 KB (100% coalesced uint4 I/O!)
    __shared__ CarryOp s_scan[2][256];

    const int grp = blockIdx.x;
    const int t = threadIdx.x;
    const int cid = grp * 256 + t;
    const int grp_base = grp * 2048;
    const int total_u = n_chunks * 8;
    const uint32_t mask = (1u << g) - 1u;

    // 1. 100% COALESCED uint4 loads (256 threads x 2 uint4 = 2048 uint32 = 8 KB!)
    if (grp_base + 2048 <= total_u) {
        const uint4* src4 = reinterpret_cast<const uint4*>(out_u32 + grp_base);
        uint4* dst4 = reinterpret_cast<uint4*>(s_u);
        dst4[t]       = __ldg(&src4[t]);
        dst4[t + 256] = __ldg(&src4[t + 256]);
    } else {
        for (int i = t; i < 2048; i += 256) s_u[i] = (grp_base + i < total_u) ? __ldg(&out_u32[grp_base + i]) : 0u;
    }
    __syncthreads();

    // 2. Local chunk carry in shared memory (ZERO uncoalesced HBM2 access!)
    int64_t spill = 0;
    uint32_t amax = 1u, azero = 1u;
    if (cid < n_chunks) {
        int64_t c = 0;
        if (cid > 0) c = __ldg(&chunk_carry[cid - 1]);
        else if constexpr (Cyclic) c = __ldg(&chunk_carry[n_chunks - 1]);
        int base = t * 8;
        if (c != 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int64_t s = (int64_t)s_u[base + k] + c;
                uint32_t u = (uint32_t)(s & mask);
                s_u[base + k] = u;
                c = s >> g;
                if (u != mask) amax = 0u;
                if (u != 0u) azero = 0u;
            }
            spill = c;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t u = s_u[base + k];
                if (u != mask) amax = 0u;
                if (u != 0u) azero = 0u;
            }
        }
    }

    // 3. Parallel Hillis-Steele prefix scan over 256 CarryOps (8 steps, ZERO serial loop!)
    CarryOp my_op = { (int8_t)spill, (uint8_t)amax, (uint8_t)azero };
    s_scan[0][t] = my_op;
    __syncthreads();

    int cur = 0;
    #pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        int nxt = cur ^ 1;
        CarryOp v = s_scan[cur][t];
        if (t >= off) v = combine_carry(s_scan[cur][t - off], v);
        s_scan[nxt][t] = v;
        cur = nxt;
        __syncthreads();
    }

    // Record exact group summary (last active chunk in block)
    int last_t = min(255, n_chunks - grp * 256 - 1);
    if (t == last_t) {
        CarryOp tot = s_scan[cur][t];
        group_cout[grp]  = (int64_t)tot.c;
        group_flags[grp] = (uint32_t)tot.p | ((uint32_t)tot.n << 1);
    }

    // 4. Apply exclusive prefix carry-in to s_u[8*t .. 8*t+7] in parallel!
    if (t > 0 && cid < n_chunks) {
        int64_t cin = (int64_t)s_scan[cur][t - 1].c;
        if (cin != 0) {
            int base = t * 8;
            #pragma unroll
            for (int k = 0; k < 8 && cin != 0; ++k) {
                int64_t s = (int64_t)s_u[base + k] + cin;
                s_u[base + k] = (uint32_t)(s & mask);
                cin = s >> g;
            }
        }
    }
    __syncthreads();

    // 5. 100% COALESCED uint4 stores back to out_u32!
    if (grp_base + 2048 <= total_u) {
        uint4* dst4 = reinterpret_cast<uint4*>(out_u32 + grp_base);
        const uint4* src4 = reinterpret_cast<const uint4*>(s_u);
        dst4[t]       = src4[t];
        dst4[t + 256] = src4[t + 256];
    } else {
        for (int i = t; i < 2048; i += 256) if (grp_base + i < total_u) out_u32[grp_base + i] = s_u[i];
    }
}

// Stage 2: Pure smem/register inter-group carry resolve (< 1.5 us!)
template<bool Cyclic>
__global__ void parallel_chunk_patch_stage2_kernel(
    const int64_t* __restrict__ group_cout,
    const uint32_t* __restrict__ group_flags,
    int64_t* __restrict__ group_cin,
    int n_groups)
{
    int tid = threadIdx.x;
    int64_t gc = (tid < n_groups) ? group_cout[tid] : 0;
    if (!__syncthreads_or(gc != 0)) {
        if (tid < n_groups) group_cin[tid] = 0;
        return;
    }
    if (tid != 0) return;
    int64_t cin = 0;
    for (int grp = 0; grp < n_groups; ++grp) {
        group_cin[grp] = cin;
        uint32_t fl = group_flags[grp];
        int64_t cnext = group_cout[grp];
        if (cin > 0 && (fl & 1u)) cnext += cin;
        else if (cin < 0 && (fl & 2u)) cnext += cin;
        cin = cnext;
    }
    if constexpr (Cyclic) {
        int grp = 0;
        while (cin != 0) {
            int64_t old_c = group_cin[grp];
            group_cin[grp] = old_c + cin;
            uint32_t fl = group_flags[grp];
            int64_t next_cin = 0;
            if (cin > 0 && (fl & 1u)) next_cin = cin;
            else if (cin < 0 && (fl & 2u)) next_cin = cin;
            cin = next_cin;
            if (++grp == n_groups) grp = 0;
        }
    }
}

// Stage 3: 100% COALESCED + PARALLEL group patch (eliminates 108 us serial spike -> ~1.5 us!)
__global__ void parallel_chunk_patch_stage3_kernel(
    uint32_t* __restrict__ out_u32,
    const int64_t* __restrict__ group_cin,
    const uint32_t* __restrict__ group_flags,
    int n_groups, int total_len, int g)
{
    const int grp = blockIdx.x;
    if (grp >= n_groups) return;
    int64_t c = __ldg(&group_cin[grp]);
    if (c == 0) return;

    const int base = grp * 2048;
    const int end = min(base + 2048, total_len);
    const uint32_t mask = (1u << g) - 1u;
    const uint32_t fl = __ldg(&group_flags[grp]);
    const int t = threadIdx.x;

    // Fast 128-bit coalesced parallel fill for propagating groups!
    if (c == -1 && (fl & 2u)) {
        for (int i = base + t; i < end; i += 256) out_u32[i] = mask;
        return;
    }
    if (c == 1 && (fl & 1u)) {
        for (int i = base + t; i < end; i += 256) out_u32[i] = 0u;
        return;
    }

    // Terminating group: load coalesced into smem, propagate in parallel via CarryOp scan -> ZERO 108us serial stall!
    __shared__ uint32_t s_u[2048];
    __shared__ CarryOp s_sc[2][256];
    int len = end - base;
    for (int i = t; i < len; i += 256) s_u[i] = __ldg(&out_u32[base + i]);
    __syncthreads();

    uint32_t am = 1u, az = 1u;
    int lb = t * 8;
    int64_t sp = 0;
    if (lb < len) {
        int lim = min(8, len - lb);
        if (t == 0) {
            int64_t cc = c;
            for (int k = 0; k < lim; ++k) {
                int64_t s = (int64_t)s_u[k] + cc;
                uint32_t u = (uint32_t)(s & mask);
                s_u[k] = u; cc = s >> g;
                if (u != mask) am = 0u; if (u != 0u) az = 0u;
            }
            sp = cc;
        } else {
            for (int k = 0; k < lim; ++k) {
                uint32_t u = s_u[lb + k];
                if (u != mask) am = 0u; if (u != 0u) az = 0u;
            }
        }
    }
    s_sc[0][t] = { (int8_t)sp, (uint8_t)am, (uint8_t)az };
    __syncthreads();
    int cur = 0;
    #pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        int nxt = cur ^ 1;
        CarryOp v = s_sc[cur][t];
        if (t >= off) v = combine_carry(s_sc[cur][t - off], v);
        s_sc[nxt][t] = v;
        cur = nxt;
        __syncthreads();
    }
    if (t > 0 && lb < len) {
        int64_t cin = (int64_t)s_sc[cur][t - 1].c;
        if (cin != 0) {
            int lim = min(8, len - lb);
            for (int k = 0; k < lim && cin != 0; ++k) {
                int64_t s = (int64_t)s_u[lb + k] + cin;
                s_u[lb + k] = (uint32_t)(s & mask);
                cin = s >> g;
            }
        }
    }
    __syncthreads();
    for (int i = t; i < len; i += 256) out_u32[base + i] = s_u[i];
}

// ============================================================================
// ENGINE 2B v2 KERNELS: Fixed-Sign Half-Length Complex Negacyclic DWT (b <= 300,000)
// P(X) evaluated at X = exp(+i*pi*(4k+1)/M) -> X^{M/2} = +i, so z[m] = (x[m] + i*x[m+M/2]) * exp(+i*pi*m/M)
// With Forward DFT using exp(-2*pi*i*m*k/Nc), we instead evaluate at X = exp(-i*pi*(4k+1)/M) where X^{M/2} = -i:
//   z[m] = (x[m] - i*x[m + M/2]) * exp(-i*pi*m/M)!!
// ============================================================================
template<int H>
__global__ __launch_bounds__(128, 4) void gfn_tailSquare_kernel(
    cpx* __restrict__ D, const cpx* __restrict__ twH, TwiddleTable tw2M, int W, double scale)
{
    __shared__ double smem_x[2 * H];
    __shared__ double smem_y[2 * H];
    const int col_pair = blockIdx.x, side = threadIdx.x >> 6, tid = threadIdx.x & 63;
    const int kc = col_pair * 2 + side;
    double* sx = side ? (smem_x + H) : smem_x;
    double* sy = side ? (smem_y + H) : smem_y;
    constexpr int E = H / 64;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        int r = tid + e * 64;
        cpx v = cmul(__ldg(&D[r * W + kc]), tw_get(tw2M, 4u * (uint32_t)r * (uint32_t)kc));
        uint32_t si = swz_pow2(r);
        sx[si] = v.x; sy[si] = v.y;
    }
    __syncthreads();
    fft_pow2_dif_64<H, false>(sx, sy, twH, tid);
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        uint32_t si = swz_pow2(tid + e * 64);
        cpx v = csq(make_double2(sx[si], sy[si]));
        sx[si] = v.x * scale; sy[si] = v.y * scale;
    }
    __syncthreads();
    fft_pow2_dit_64<H, true>(sx, sy, twH, tid);
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        int r = tid + e * 64;
        uint32_t si = swz_pow2(r);
        cpx v = cmul_conj(make_double2(sx[si], sy[si]), tw_get(tw2M, 4u * (uint32_t)r * (uint32_t)kc));
        D[r * W + kc] = v;
    }
}

template<int W, int H>
__global__ __launch_bounds__(64, 4) void gfn_inv_top_kernel(
    const cpx* __restrict__ D, int64_t* __restrict__ raw, uint64_t* __restrict__ d_max_err,
    const cpx* __restrict__ twW, TwiddleTable tw2M, int M, double mul_small, int track_err)
{
    __shared__ double sx[W];
    __shared__ double sy[W];
    const int r = blockIdx.x, tid = threadIdx.x, Nc = M >> 1;
    for (int kc = tid; kc < W; kc += 64) {
        cpx v = __ldg(&D[r * W + kc]);
        uint32_t si = swz_pow2(freq_to_dif_idx<W>(kc));
        sx[si] = v.x; sy[si] = v.y;
    }
    __syncthreads();
    fft_pow2_dit_64<W, true>(sx, sy, twW, tid);
    __syncthreads();
    double local_err = 0.0;
    for (int c = tid; c < W; c += 64) {
        int m = c * H + r;
        uint32_t si = swz_pow2(c);
        cpx v = cmul_conj(make_double2(sx[si], sy[si]), tw_get(tw2M, (uint32_t)m));
        // Sign fix: z[m] = (x[m] - i*x[m+Nc]) * exp(-i*pi*m/M) -> x[m] = Re, x[m+Nc] = -Im!
        double vx = v.x * mul_small, vy = -v.y * mul_small;
        double rx = rint(vx), ry = rint(vy);
        if (track_err) local_err = fmax(local_err, fmax(fabs(vx - rx), fabs(vy - ry)));
        raw[m] = llrint(rx);
        raw[m + Nc] = llrint(ry);
    }
    if (track_err) {
        for (int off = 16; off > 0; off >>= 1) local_err = fmax(local_err, __shfl_down_sync(0xFFFFFFFFu, local_err, off));
        if ((tid & 31) == 0 && local_err > 0.0)
            atomicMax(reinterpret_cast<unsigned long long*>(d_max_err), (unsigned long long)__double_as_longlong(local_err));
    }
}

template<int W, int H>
__global__ __launch_bounds__(64, 4) void gfn_fwd_top_kernel(
    const int32_t* __restrict__ dig, cpx* __restrict__ D, const cpx* __restrict__ twW, TwiddleTable tw2M, int M)
{
    __shared__ double sx[W];
    __shared__ double sy[W];
    const int r = blockIdx.x, tid = threadIdx.x, Nc = M >> 1;
    for (int c = tid; c < W; c += 64) {
        int m = c * H + r;
        // Sign fix: z[m] = (x[m] - i*x[m+Nc]) * exp(-i*pi*m/M)
        cpx v = make_double2((double)__ldg(&dig[m]), -(double)__ldg(&dig[m + Nc]));
        v = cmul(v, tw_get(tw2M, (uint32_t)m));
        uint32_t si = swz_pow2(c);
        sx[si] = v.x; sy[si] = v.y;
    }
    __syncthreads();
    fft_pow2_dif_64<W, false>(sx, sy, twW, tid);
    __syncthreads();
    for (int kc = tid; kc < W; kc += 64) {
        uint32_t si = swz_pow2(freq_to_dif_idx<W>(kc));
        D[r * W + kc] = make_double2(sx[si], sy[si]);
    }
}

__global__ void gfn_carry_local_kernel(const int64_t* __restrict__ raw, int32_t* __restrict__ dig,
                                       int64_t* __restrict__ cout_arr, int M, int64_t base, double inv_base) {
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    int start = blk * 64;
    if (start >= M) return;
    int end = min(start + 64, M);
    int64_t c = 0;
    for (int i = start; i < end; ++i) {
        int64_t s = raw[i] + c;
        int64_t q = llrint((double)s * inv_base);
        int64_t r = s - q * base;
        if (r > (base >> 1)) { r -= base; q += 1; }
        else if (r < -(base >> 1)) { r += base; q -= 1; }
        dig[i] = (int32_t)r;
        c = q;
    }
    cout_arr[blk] = c;
}

__global__ void gfn_carry_patch_kernel(int32_t* __restrict__ dig, const int64_t* __restrict__ cout_arr,
                                       int M, int nb, int64_t base, double inv_base) {
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= nb) return;
    int64_t c = (blk == 0) ? -cout_arr[nb - 1] : cout_arr[blk - 1];
    if (c == 0) return;
    int i = blk * 64;
    // Almost always terminates in 2-3 digits; for exactness cap at 64 (overflow impossible for b >= 1000 & 64 digits!)
    for (int k = 0; k < 64 && c != 0; ++k) {
        int64_t s = (int64_t)dig[i + k] + c;
        int64_t q = llrint((double)s * inv_base);
        int64_t r = s - q * base;
        if (r > (base >> 1)) { r -= base; q += 1; }
        else if (r < -(base >> 1)) { r += base; q -= 1; }
        dig[i + k] = (int32_t)r;
        c = q;
    }
}

// ============================================================================
// HOST HELPERS & DRIVERS
// ============================================================================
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
    double s, c;
    host_sincospi(2.0 * (double)(u % order) / (double)order, s, c);
    return make_double2(c, -s);
}

static std::vector<uint32_t> mpz_to_limbs(const mpz_t z, int g, int m) {
    std::vector<uint32_t> out(m, 0);
    size_t nbytes = (mpz_sizeinbase(z, 2) + 7) / 8;
    std::vector<uint8_t> bytes(nbytes, 0);
    size_t cnt = 0;
    mpz_export(bytes.data(), &cnt, -1, 1, 0, 0, z);
    uint32_t mask = (1u << g) - 1u;
    uint64_t acc = 0; int ab = 0, idx = 0;
    for (size_t i = 0; i < cnt; ++i) {
        acc |= (uint64_t)bytes[i] << ab; ab += 8;
        while (ab >= g && idx < m) { out[idx++] = (uint32_t)(acc & mask); acc >>= g; ab -= g; }
    }
    if (ab > 0 && idx < m) out[idx++] = (uint32_t)(acc & mask);
    return out;
}

static void limbs_to_mpz(mpz_t z, const std::vector<uint32_t>& l, int g) {
    size_t nbytes = (l.size() * (size_t)g + 7) / 8;
    std::vector<uint8_t> bytes(nbytes, 0);
    uint64_t acc = 0; int ab = 0; size_t pos = 0;
    for (uint32_t d : l) {
        acc |= (uint64_t)d << ab; ab += g;
        while (ab >= 8) { bytes[pos++] = (uint8_t)(acc & 0xFFu); acc >>= 8; ab -= 8; }
    }
    if (ab > 0) bytes[pos++] = (uint8_t)(acc & 0xFFu);
    mpz_import(z, pos, -1, 1, 0, 0, bytes.data());
}

static void prod_tree(mpz_t out, uint64_t lo, uint64_t hi) {
    if (lo > hi) { mpz_set_ui(out, 1); return; }
    if (lo == hi) { mpz_set_ui(out, lo); return; }
    if (hi - lo <= 16) {
        mpz_set_ui(out, lo);
        for (uint64_t i = lo + 1; i <= hi; ++i) mpz_mul_ui(out, out, i);
        return;
    }
    uint64_t mid = lo + (hi - lo) / 2;
    mpz_t a, b; mpz_init(a); mpz_init(b);
    prod_tree(a, lo, mid); prod_tree(b, mid + 1, hi);
    mpz_mul(out, a, b);
    mpz_clear(a); mpz_clear(b);
}

struct FftShape2 { int len, Rw, Mw, H; int W() const { return Rw * Mw; } };

class Engine2Mont {
public:
    mpz_t N_;
    int m_, g_;
    uint32_t witness_;
    FftShape2 full_, half_;
    cudaStream_t stream_;

    cpx *d_D_full_ = nullptr, *d_D_half_ = nullptr;
    cpx *d_FNinv_ = nullptr, *d_HN_ = nullptr;
    uint32_t *d_X_ = nullptr, *d_T_ = nullptr, *d_Q_ = nullptr, *d_tmp_ = nullptr;
    int64_t *d_ccarry_ = nullptr, *d_gcout_ = nullptr, *d_gcin_ = nullptr;
    uint32_t *d_gflags_ = nullptr;
    uint64_t *d_max_err_ = nullptr;

    cpx *d_twH_f_, *d_tw2H_f_, *d_twW_f_, *d_twM_f_, *d_tw2_hi_f_, *d_tw2_lo_f_;
    cpx *d_twH_h_, *d_tw2H_h_, *d_twW_h_, *d_twM_h_, *d_tw2_hi_h_, *d_tw2_lo_h_;
    TwiddleTable tw2_f_, tw2_h_;
    bool can_tp4_ = false;

    cudaGraph_t graphs_[2]{};
    cudaGraphExec_t execs_[2]{};
    cudaGraph_t graphs4_[16]{};
    cudaGraphExec_t execs4_[16]{};
    bool graphs_ready_ = false;

    Engine2Mont(const mpz_t N_in, uint32_t witness, int force_m = 0, int force_g = 0) : witness_(witness) {
        CK(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte));
        CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        mpz_init_set(N_, N_in);
        size_t nbits = mpz_sizeinbase(N_, 2);

        if (force_m > 0) {
            m_ = force_m; g_ = force_g ? force_g : 18;
        } else if (nbits <= 8000) {
            g_ = 16; m_ = 8192;
        } else if (nbits + 40 <= 196608ULL * 18) {
            g_ = 18; m_ = 196608;
        } else {
            g_ = 18; m_ = 262144;
        }

        auto make_shape = [](int len) -> FftShape2 {
            int Nc = len / 2;
            if (Nc == 4096)   return {len, 1,  64,  64};
            if (Nc == 8192)   return {len, 1, 128,  64};
            if (Nc == 98304)  return {len, 3,  64, 512};
            if (Nc == 131072) return {len, 1, 256, 512};
            if (Nc == 196608) return {len, 3, 128, 512};
            if (Nc == 262144) return {len, 1, 512, 512};
            fprintf(stderr, "Unsupported Engine2 FFT len=%d\n", len); exit(1);
        };
        full_ = make_shape(2 * m_);
        half_ = make_shape(m_);

        CK(cudaMalloc(&d_D_full_, (size_t)m_ * sizeof(cpx)));
        CK(cudaMalloc(&d_D_half_, (size_t)(m_ / 2) * sizeof(cpx)));
        size_t spec_f = ((size_t)full_.W() / 2 + 1) * full_.H * 2;
        size_t spec_h = ((size_t)half_.W() / 2 + 1) * half_.H * 2;
        CK(cudaMalloc(&d_FNinv_, spec_f * sizeof(cpx)));
        CK(cudaMalloc(&d_HN_,    spec_h * sizeof(cpx)));
        CK(cudaMalloc(&d_X_, (size_t)m_ * sizeof(uint32_t)));
        CK(cudaMalloc(&d_T_, (size_t)2 * m_ * sizeof(uint32_t)));
        CK(cudaMalloc(&d_Q_, (size_t)m_ * sizeof(uint32_t)));
        CK(cudaMalloc(&d_tmp_, (size_t)m_ * sizeof(uint32_t)));
        int max_chunks = (2 * m_) / 8;
        int max_groups = (max_chunks + 255) / 256;
        CK(cudaMalloc(&d_ccarry_, (size_t)max_chunks * sizeof(int64_t)));
        CK(cudaMalloc(&d_gcout_,  (size_t)max_groups * sizeof(int64_t)));
        CK(cudaMalloc(&d_gcin_,   (size_t)max_groups * sizeof(int64_t)));
        CK(cudaMalloc(&d_gflags_, (size_t)max_groups * sizeof(uint32_t)));
        CK(cudaMalloc(&d_max_err_, sizeof(uint64_t)));

        int max_optin = 49152;
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        if (max_optin >= 65536) {
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
#if SMEM_CARVEOUT >= 0
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, SMEM_CARVEOUT));
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, SMEM_CARVEOUT));
            CK(cudaFuncSetAttribute(rfft_tail_512_tp4_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, SMEM_CARVEOUT));
#endif
            can_tp4_ = true;
        }

        auto init_tw = [&](const FftShape2& sh, cpx*& twH, cpx*& tw2H, cpx*& twW, cpx*& twM, cpx*& hi, cpx*& lo, TwiddleTable& tt) {
            auto up = [&](cpx*& dst, const std::vector<cpx>& v) {
                CK(cudaMalloc(&dst, v.size() * sizeof(cpx)));
                CK(cudaMemcpy(dst, v.data(), v.size() * sizeof(cpx), cudaMemcpyHostToDevice));
            };
            std::vector<cpx> hH(sh.H), h2H(sh.H), hW(sh.W()), hM(sh.Mw);
            for (int i = 0; i < sh.H; ++i) { hH[i] = make_root(i, sh.H); h2H[i] = make_root(i, 2 * sh.H); }
            for (int i = 0; i < sh.W(); ++i) hW[i] = make_root(i, sh.W());
            for (int i = 0; i < sh.Mw; ++i) hM[i] = make_root(i, sh.Mw);
            int hi_cnt = (sh.len + 255) / 256;
            std::vector<cpx> hhi(hi_cnt), hlo(256);
            for (int i = 0; i < hi_cnt; ++i) hhi[i] = make_root((uint64_t)i * 256, sh.len);
            for (int i = 0; i < 256; ++i) hlo[i] = make_root(i, sh.len);
            up(twH, hH); up(tw2H, h2H); up(twW, hW); up(twM, hM); up(hi, hhi); up(lo, hlo);
            tt = {hi, lo};
        };
        init_tw(full_, d_twH_f_, d_tw2H_f_, d_twW_f_, d_twM_f_, d_tw2_hi_f_, d_tw2_lo_f_, tw2_f_);
        init_tw(half_, d_twH_h_, d_tw2H_h_, d_twW_h_, d_twM_h_, d_tw2_hi_h_, d_tw2_lo_h_, tw2_h_);

        size_t e_int = (size_t)g_ * m_;
        mpz_t R, inv, negInv, rmod;
        mpz_inits(R, inv, negInv, rmod, nullptr);
        mpz_setbit(R, e_int);
        if (mpz_invert(inv, N_, R) == 0) { fprintf(stderr, "N not invertible mod R\n"); exit(1); }
        mpz_sub(negInv, R, inv);

        auto h_ninv = mpz_to_limbs(negInv, g_, m_);
        CK(cudaMemcpy(d_tmp_, h_ninv.data(), (size_t)m_ * 4, cudaMemcpyHostToDevice));
        launch_fwd_top<0>(full_, d_tmp_, d_D_full_, d_twW_f_, d_twM_f_);
        launch_tail<0>(full_, d_D_full_, d_FNinv_, d_twH_f_, d_tw2H_f_, tw2_f_, 1.0 / (4.0 * (double)full_.len));

        auto h_N = mpz_to_limbs(N_, g_, m_);
        CK(cudaMemcpy(d_tmp_, h_N.data(), (size_t)m_ * 4, cudaMemcpyHostToDevice));
        launch_fwd_top<1>(half_, d_tmp_, d_D_half_, d_twW_h_, d_twM_h_);
        launch_tail<0>(half_, d_D_half_, d_HN_, d_twH_h_, d_tw2H_h_, tw2_h_, 1.0 / (4.0 * (double)half_.len));

        mpz_mod(rmod, R, N_);
        auto h_one = mpz_to_limbs(rmod, g_, m_);
        CK(cudaMemcpy(d_X_, h_one.data(), (size_t)m_ * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_max_err_, 0, 8));
        CK(cudaStreamSynchronize(stream_));
        mpz_clears(R, inv, negInv, rmod, nullptr);
    }

    ~Engine2Mont() {
        for (int i = 0; i < 2; ++i) { if (execs_[i]) cudaGraphExecDestroy(execs_[i]); if (graphs_[i]) cudaGraphDestroy(graphs_[i]); }
        for (int i = 0; i < 16; ++i) { if (execs4_[i]) cudaGraphExecDestroy(execs4_[i]); if (graphs4_[i]) cudaGraphDestroy(graphs4_[i]); }
        cudaFree(d_D_full_); cudaFree(d_D_half_); cudaFree(d_FNinv_); cudaFree(d_HN_);
        cudaFree(d_X_); cudaFree(d_T_); cudaFree(d_Q_); cudaFree(d_tmp_);
        cudaFree(d_ccarry_); cudaFree(d_gcout_); cudaFree(d_gcin_); cudaFree(d_gflags_); cudaFree(d_max_err_);
        cudaFree(d_twH_f_); cudaFree(d_tw2H_f_); cudaFree(d_twW_f_); cudaFree(d_twM_f_); cudaFree(d_tw2_hi_f_); cudaFree(d_tw2_lo_f_);
        cudaFree(d_twH_h_); cudaFree(d_tw2H_h_); cudaFree(d_twW_h_); cudaFree(d_twM_h_); cudaFree(d_tw2_hi_h_); cudaFree(d_tw2_lo_h_);
        cudaStreamDestroy(stream_);
        mpz_clear(N_);
    }

    template<int Mode>
    void launch_fwd_top(const FftShape2& sh, const uint32_t* u, cpx* D, const cpx* twW, const cpx* twM) {
        int gr = sh.H >> 2;
        if (sh.Rw==1 && sh.Mw==64  && sh.H==64)  rfft_fwd_top_coalesced_kernel<1,64,64,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else if (sh.Rw==1 && sh.Mw==128 && sh.H==64)  rfft_fwd_top_coalesced_kernel<1,128,64,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else if (sh.Rw==3 && sh.Mw==64  && sh.H==512) rfft_fwd_top_coalesced_kernel<3,64,512,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else if (sh.Rw==3 && sh.Mw==128 && sh.H==512) rfft_fwd_top_coalesced_kernel<3,128,512,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else if (sh.Rw==1 && sh.Mw==256 && sh.H==512) rfft_fwd_top_coalesced_kernel<1,256,512,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else if (sh.Rw==1 && sh.Mw==512 && sh.H==512) rfft_fwd_top_coalesced_kernel<1,512,512,Mode><<<gr, 64, 0, stream_>>>(u, D, twW, twM, m_, g_);
        else { fprintf(stderr, "Bad fwd shape\n"); exit(1); }
    }

    template<int Op>
    void launch_tail(const FftShape2& sh, cpx* D, cpx* spec, const cpx* twH, const cpx* tw2H, const TwiddleTable& tw2, double scale) {
        if (sh.H == 64) {
            rfft_tail_unified_kernel<64, Op><<<sh.W() / 2, 128, 0, stream_>>>(D, spec, twH, tw2, sh.W(), scale);
        } else if (sh.H == 512) {
#if E2_TAIL_TP == 4
            if (can_tp4_ && (sh.W() % 8) == 0 && sh.W() >= 192)
                rfft_tail_512_tp4_kernel<Op><<<sh.W() / 8, 512, 65536, stream_>>>(D, spec, twH, tw2H, tw2, sh.W(), scale);
            else
#endif
            if ((sh.W() % 4) == 0 && sh.W() >= 192)
                rfft_tail_512_tp2_kernel<Op><<<sh.W() / 4, 256, 0, stream_>>>(D, spec, twH, tw2H, tw2, sh.W(), scale);
            else
                rfft_tail_unified_kernel<512, Op><<<sh.W() / 2, 128, 0, stream_>>>(D, spec, twH, tw2, sh.W(), scale);
        } else { fprintf(stderr, "Bad tail H\n"); exit(1); }
    }

    template<int Mode, bool Cyclic>
    void launch_inv_top_and_patch(const FftShape2& sh, const cpx* D, uint32_t* out_u32, const uint32_t* T_add,
                                  const cpx* twW, const cpx* twM, int out_len, int track_err) {
        int gr = sh.H >> 2;
        if (sh.Rw==1 && sh.Mw==64  && sh.H==64)  rfft_inv_top_carry_fused_kernel<1,64,64,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);
        else if (sh.Rw==1 && sh.Mw==128 && sh.H==64)  rfft_inv_top_carry_fused_kernel<1,128,64,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);
        else if (sh.Rw==3 && sh.Mw==64  && sh.H==512) rfft_inv_top_carry_fused_kernel<3,64,512,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);
        else if (sh.Rw==3 && sh.Mw==128 && sh.H==512) rfft_inv_top_carry_fused_kernel<3,128,512,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);
        else if (sh.Rw==1 && sh.Mw==256 && sh.H==512) rfft_inv_top_carry_fused_kernel<1,256,512,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);
        else if (sh.Rw==1 && sh.Mw==512 && sh.H==512) rfft_inv_top_carry_fused_kernel<1,512,512,Mode><<<gr, 64, 0, stream_>>>(D, out_u32, d_ccarry_, T_add, d_max_err_, twW, twM, m_, g_, track_err);

        int n_chunks = out_len >> 3;
        int n_groups = (n_chunks + 255) / 256;
        parallel_chunk_patch_stage1_kernel<Cyclic><<<n_groups, 256, 0, stream_>>>(out_u32, d_ccarry_, d_gcout_, d_gflags_, n_chunks, g_);
        int st2_th = std::max(32, std::min(512, ((n_groups + 31) / 32) * 32));
        parallel_chunk_patch_stage2_kernel<Cyclic><<<1, st2_th, 0, stream_>>>(d_gcout_, d_gflags_, d_gcin_, n_groups);
        parallel_chunk_patch_stage3_kernel<<<n_groups, 256, 0, stream_>>>(out_u32, d_gcin_, d_gflags_, n_groups, out_len, g_);
    }

    void mont_square_step(uint32_t scale_a, int track_err = 1) {
        // 1. Conv 1 (full 2m): T = scale_a * X^2
        launch_fwd_top<0>(full_, d_X_, d_D_full_, d_twW_f_, d_twM_f_);
        launch_tail<1>(full_, d_D_full_, nullptr, d_twH_f_, d_tw2H_f_, tw2_f_, (double)scale_a / (4.0 * (double)full_.len));
        launch_inv_top_and_patch<0, false>(full_, d_D_full_, d_T_, nullptr, d_twW_f_, d_twM_f_, 2 * m_, track_err);

        // 2. Conv 2 (full 2m): Q = (T_lo * (-N^{-1})) mod B^m
        launch_fwd_top<0>(full_, d_T_, d_D_full_, d_twW_f_, d_twM_f_);
        launch_tail<2>(full_, d_D_full_, d_FNinv_, d_twH_f_, d_tw2H_f_, tw2_f_, 1.0);
        launch_inv_top_and_patch<1, false>(full_, d_D_full_, d_Q_, nullptr, d_twW_f_, d_twM_f_, m_, track_err);

        // 3. Conv 3 (half m, cyclic): X = (Q * N + T_lo + T_hi) mod (B^m - 1)
        launch_fwd_top<1>(half_, d_Q_, d_D_half_, d_twW_h_, d_twM_h_);
        launch_tail<2>(half_, d_D_half_, d_HN_, d_twH_h_, d_tw2H_h_, tw2_h_, 1.0);
        launch_inv_top_and_patch<2, true>(half_, d_D_half_, d_X_, d_T_, d_twW_h_, d_twM_h_, m_, track_err);
    }

    void build_graphs() {
        if (graphs_ready_) return;
        for (int i = 0; i < 2; ++i) {
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            mont_square_step(i ? witness_ : 1u, 1);
            CK(cudaStreamEndCapture(stream_, &graphs_[i]));
            CK(cudaGraphInstantiate(&execs_[i], graphs_[i], nullptr, nullptr, 0));
        }
        for (int p = 0; p < 16; ++p) {
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            for (int b = 3; b >= 0; --b) mont_square_step(((p >> b) & 1) ? witness_ : 1u, b == 0);
            CK(cudaStreamEndCapture(stream_, &graphs4_[p]));
            CK(cudaGraphInstantiate(&execs4_[p], graphs4_[p], nullptr, nullptr, 0));
        }
        graphs_ready_ = true;
    }

    void run_exp_bits(const mpz_t exp, uint64_t max_bits) {
        build_graphs();
        size_t total_bits = mpz_sizeinbase(exp, 2);
        size_t lim = (max_bits > 0 && max_bits < total_bits) ? max_bits : total_bits;
        size_t i = 0;
        while (i + 4 <= lim) {
            int pat = 0;
            for (int b = 0; b < 4; ++b) pat = (pat << 1) | mpz_tstbit(exp, total_bits - 1 - (i + b));
            CK(cudaGraphLaunch(execs4_[pat], stream_));
            i += 4;
        }
        while (i < lim) {
            int bit = mpz_tstbit(exp, total_bits - 1 - i);
            CK(cudaGraphLaunch(execs_[bit], stream_));
            ++i;
        }
        CK(cudaStreamSynchronize(stream_));
    }

    double get_max_err() {
        uint64_t bits = 0;
        CK(cudaMemcpy(&bits, d_max_err_, 8, cudaMemcpyDeviceToHost));
        double v; memcpy(&v, &bits, 8);
        return v;
    }

    void decode(mpz_t out) {
        std::vector<uint32_t> h(m_);
        CK(cudaMemcpy(h.data(), d_X_, (size_t)m_ * 4, cudaMemcpyDeviceToHost));
        limbs_to_mpz(out, h, g_);
        mpz_t R, Rinv; mpz_inits(R, Rinv, nullptr);
        mpz_setbit(R, (size_t)g_ * m_);
        mpz_invert(Rinv, R, N_);
        mpz_mul(out, out, Rinv);
        mpz_mod(out, out, N_);
        mpz_clears(R, Rinv, nullptr);
    }
};

static void run_gfn_smallbase(uint64_t base, int n_pow, int bench_iters, bool verify_gmp) {
    int M = 1 << n_pow, Nc = M / 2;
    int W, H;
    if (Nc == 8192)       { W = 128; H = 64; }
    else if (Nc == 32768) { W = 128; H = 256; }
    else if (Nc == 65536) { W = 256; H = 256; }
    else if (Nc == 131072){ W = 256; H = 512; }
    else { fprintf(stderr, "Use n_pow in {14, 16, 17, 18}\n"); exit(1); }

    CK(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    cpx *d_D, *d_twH, *d_twW, *d_tw2_hi, *d_tw2_lo;
    int64_t *d_raw, *d_cout;
    int32_t *d_dig;
    uint64_t *d_err;
    int nb = (M + 63) / 64;
    CK(cudaMalloc(&d_D, Nc * sizeof(cpx)));
    CK(cudaMalloc(&d_raw, M * sizeof(int64_t)));
    CK(cudaMalloc(&d_dig, M * sizeof(int32_t)));
    CK(cudaMalloc(&d_cout, nb * sizeof(int64_t)));
    CK(cudaMalloc(&d_err, 8)); CK(cudaMemset(d_err, 0, 8));

    auto up = [&](cpx*& dst, const std::vector<cpx>& v) {
        CK(cudaMalloc(&dst, v.size() * sizeof(cpx)));
        CK(cudaMemcpy(dst, v.data(), v.size() * sizeof(cpx), cudaMemcpyHostToDevice));
    };
    std::vector<cpx> hH(H), hW(W);
    for (int i = 0; i < H; ++i) hH[i] = make_root(i, H);
    for (int i = 0; i < W; ++i) hW[i] = make_root(i, W);
    int order = 2 * M, hi_cnt = (order + 255) / 256;
    std::vector<cpx> hhi(hi_cnt), hlo(256);
    for (int i = 0; i < hi_cnt; ++i) hhi[i] = make_root((uint64_t)i * 256, order);
    for (int i = 0; i < 256; ++i) hlo[i] = make_root(i, order);
    up(d_twH, hH); up(d_twW, hW); up(d_tw2_hi, hhi); up(d_tw2_lo, hlo);
    TwiddleTable tw2M = {d_tw2_hi, d_tw2_lo};

    std::vector<int32_t> h_dig(M, 0); h_dig[0] = 2;
    CK(cudaMemcpy(d_dig, h_dig.data(), M * 4, cudaMemcpyHostToDevice));
    double inv_b = 1.0 / (double)base, scale = 1.0 / (double)Nc;

    auto launch_step = [&](double mul_s) {
        if (W == 128 && H == 64) {
            gfn_fwd_top_kernel<128, 64><<<H, 64, 0, st>>>(d_dig, d_D, d_twW, tw2M, M);
            gfn_tailSquare_kernel<64><<<W/2, 128, 0, st>>>(d_D, d_twH, tw2M, W, scale);
            gfn_inv_top_kernel<128, 64><<<H, 64, 0, st>>>(d_D, d_raw, d_err, d_twW, tw2M, M, mul_s, 1);
        } else if (W == 128 && H == 256) {
            gfn_fwd_top_kernel<128, 256><<<H, 64, 0, st>>>(d_dig, d_D, d_twW, tw2M, M);
            gfn_tailSquare_kernel<256><<<W/2, 128, 0, st>>>(d_D, d_twH, tw2M, W, scale);
            gfn_inv_top_kernel<128, 256><<<H, 64, 0, st>>>(d_D, d_raw, d_err, d_twW, tw2M, M, mul_s, 1);
        } else if (W == 256 && H == 256) {
            gfn_fwd_top_kernel<256, 256><<<H, 64, 0, st>>>(d_dig, d_D, d_twW, tw2M, M);
            gfn_tailSquare_kernel<256><<<W/2, 128, 0, st>>>(d_D, d_twH, tw2M, W, scale);
            gfn_inv_top_kernel<256, 256><<<H, 64, 0, st>>>(d_D, d_raw, d_err, d_twW, tw2M, M, mul_s, 1);
        } else if (W == 256 && H == 512) {
            gfn_fwd_top_kernel<256, 512><<<H, 64, 0, st>>>(d_dig, d_D, d_twW, tw2M, M);
            gfn_tailSquare_kernel<512><<<W/2, 128, 0, st>>>(d_D, d_twH, tw2M, W, scale);
            gfn_inv_top_kernel<256, 512><<<H, 64, 0, st>>>(d_D, d_raw, d_err, d_twW, tw2M, M, mul_s, 1);
        }
        gfn_carry_local_kernel<<<(nb + 63) / 64, 64, 0, st>>>(d_raw, d_dig, d_cout, M, (int64_t)base, inv_b);
        gfn_carry_patch_kernel<<<(nb + 63) / 64, 64, 0, st>>>(d_dig, d_cout, M, nb, (int64_t)base, inv_b);
    };

    cudaGraph_t g16; cudaGraphExec_t e16;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 16; ++i) launch_step(1.0);
    CK(cudaStreamEndCapture(st, &g16));
    CK(cudaGraphInstantiate(&e16, g16, nullptr, nullptr, 0));

    if (verify_gmp) {
        for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(e16, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_dig.data(), d_dig, M * 4, cudaMemcpyDeviceToHost));
        uint64_t eb = 0; CK(cudaMemcpy(&eb, d_err, 8, cudaMemcpyDeviceToHost));
        double merr; memcpy(&merr, &eb, 8);
        mpz_t N, B, res_gpu, res_gmp;
        mpz_inits(N, B, res_gpu, res_gmp, nullptr);
        mpz_set_ui(B, base); mpz_pow_ui(N, B, M); mpz_add_ui(N, N, 1);
        mpz_set_ui(res_gpu, 0);
        for (int i = M - 1; i >= 0; --i) {
            mpz_mul_ui(res_gpu, res_gpu, base);
            if (h_dig[i] >= 0) mpz_add_ui(res_gpu, res_gpu, (uint64_t)h_dig[i]);
            else mpz_sub_ui(res_gpu, res_gpu, (uint64_t)(-h_dig[i]));
        }
        mpz_mod(res_gpu, res_gpu, N);
        mpz_set_ui(res_gmp, 2);
        for (int i = 0; i < 64; ++i) { mpz_mul(res_gmp, res_gmp, res_gmp); mpz_mod(res_gmp, res_gmp, N); }
        bool match = (mpz_cmp(res_gpu, res_gmp) == 0);
        printf("GFN-2B VERIFY (%llu^%d+1, 64 sq): match=%s | max_err=%.5f\n",
               (unsigned long long)base, M, match ? "BIT-EXACT-PASS" : "FAIL", merr);
        mpz_clears(N, B, res_gpu, res_gmp, nullptr);
        if (!match) exit(1);
    }

    CK(cudaMemset(d_err, 0, 8));
    for (int i = 0; i < 16; ++i) CK(cudaGraphLaunch(e16, st));
    CK(cudaStreamSynchronize(st));
    int chunks = (bench_iters + 15) / 16;
    cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < chunks; ++i) CK(cudaGraphLaunch(e16, st));
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
    uint64_t eb = 0; CK(cudaMemcpy(&eb, d_err, 8, cudaMemcpyDeviceToHost));
    double merr; memcpy(&merr, &eb, 8);
    double us = (ms * 1000.0) / (chunks * 16.0);
    printf("GFN-2B BENCH (%llu^%d+1, Nc=%d = %dx%d): %.2f us/sq (%.0f sq/s) | max_err=%.5f\n",
           (unsigned long long)base, M, Nc, W, H, us, 1e6 / us, merr);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaGraphExecDestroy(e16); cudaGraphDestroy(g16);
    cudaFree(d_D); cudaFree(d_raw); cudaFree(d_dig); cudaFree(d_cout); cudaFree(d_err);
    cudaFree(d_twH); cudaFree(d_twW); cudaFree(d_tw2_hi); cudaFree(d_tw2_lo);
    cudaStreamDestroy(st);
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];
    if (mode == "verify_small") {
        mpz_t N, exp, res, gmp_ref, base;
        mpz_inits(N, exp, res, gmp_ref, base, nullptr);
        prod_tree(N, 1, 500); mpz_mul_ui(N, N, 13); mpz_sub_ui(N, N, 1);
        mpz_sub_ui(exp, N, 1);
        Engine2Mont eng(N, 2, 8192, 16);
        eng.run_exp_bits(exp, 0);
        eng.decode(res);
        mpz_set_ui(base, 2); mpz_powm(gmp_ref, base, exp, N);
        bool ok = (mpz_cmp(res, gmp_ref) == 0);
        uint64_t c0 = mpz_fdiv_ui(res, 1000000007ULL), c1 = mpz_fdiv_ui(res, 1000000009ULL);
        printf("VERIFY 13*500!-1 (3772b): match_GMP=%s | checksum=%llu:%llu (expect 887924681:447860594) | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", (unsigned long long)c0, (unsigned long long)c1, eng.get_max_err());
        mpz_clears(N, exp, res, gmp_ref, base, nullptr);
        return ok ? 0 : 1;
    } else if (mode == "gfpps_208003" || mode == "gfpps_248500" || mode == "gfps_n16") {
        int bits = (argc > 2) ? atoi(argv[2]) : 2000;
        int nst  = (argc > 3) ? atoi(argv[3]) : 1;
        mpz_t N, exp, res; mpz_inits(N, exp, res, nullptr);
        if (mode == "gfpps_208003") { prod_tree(N, 1, 208003); mpz_divexact_ui(N, N, 200); mpz_sub_ui(N, N, 1); }
        else if (mode == "gfpps_248500") { prod_tree(N, 1, 248500); mpz_sub_ui(N, N, 1); }
        else { mpz_t b; mpz_init_set_ui(b, 1814570323693366ULL); mpz_pow_ui(N, b, 65536); mpz_add_ui(N, N, 1); mpz_clear(b); }
        mpz_sub_ui(exp, N, 1);
        size_t nbits = mpz_sizeinbase(N, 2);
        if (nst <= 1) {
            Engine2Mont eng(N, 2);
            eng.build_graphs();
            auto t0 = std::chrono::steady_clock::now();
            eng.run_exp_bits(exp, bits);
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            eng.decode(res);
            uint64_t c0 = mpz_fdiv_ui(res, 1000000007ULL), c1 = mpz_fdiv_ui(res, 1000000009ULL);
            printf("ENGINE2A-v5 %s (%zu bits, m=%d g=%d full=%d half=%d): %d bits in %.4f s (%.2f us/bit, %.0f bits/s) | checksum=%llu:%llu | max_err=%.5f\n",
                   mode.c_str(), nbits, eng.m_, eng.g_, eng.full_.len, eng.half_.len,
                   bits, sec, sec * 1e6 / bits, bits / sec, (unsigned long long)c0, (unsigned long long)c1, eng.get_max_err());
        } else {
            std::vector<Engine2Mont*> engs;
            for (int s = 0; s < nst; ++s) { auto* e = new Engine2Mont(N, 2); e->build_graphs(); engs.push_back(e); }
            CK(cudaDeviceSynchronize());
            size_t total_bits = mpz_sizeinbase(exp, 2);
            size_t lim = (bits > 0 && (size_t)bits < total_bits) ? (size_t)bits : total_bits;
            auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i + 4 <= lim; i += 4) {
                int pat = 0;
                for (int b = 0; b < 4; ++b) pat = (pat << 1) | mpz_tstbit(exp, total_bits - 1 - (i + b));
                for (auto* e : engs) CK(cudaGraphLaunch(e->execs4_[pat], e->stream_));
            }
            CK(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double tot_b = (double)nst * ((lim / 4) * 4);
            printf("ENGINE2A-v5-%dx %s (%zu bits, m=%d g=%d): eff %.2f us/bit (agg %.0f bits/s)\n",
                   nst, mode.c_str(), nbits, engs[0]->m_, engs[0]->g_, sec * 1e6 / tot_b, tot_b / sec);
            for (auto* e : engs) delete e;
        }
        mpz_clears(N, exp, res, nullptr);
        return 0;
    } else if (mode == "gfn_small") {
        uint64_t b = strtoull(argv[2], nullptr, 10);
        int np = atoi(argv[3]);
        int it = (argc > 4) ? atoi(argv[4]) : 1024;
        bool ver = (argc > 5) ? (atoi(argv[5]) != 0) : true;
        run_gfn_smallbase(b, np, it, ver);
        return 0;
    }
    return 1;
}
