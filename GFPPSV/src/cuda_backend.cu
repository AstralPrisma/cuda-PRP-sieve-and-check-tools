// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed GFPDIVSV / GFPPSV-div GPU Backend v2:
//  - Deferred-R^{C_tot} Reverse-Horner (Tier 0: 32-bit PTX REDC, Tier 1: 64-bit PTX REDC)
//  - Step-major ulonglong2 (LDG.128) + __constant__ limbs (<= 7936 limbs) + 65536-limb fused cutoff
//  - On-GPU d_mask hit filtering (4B D2H vs 4.96 GB) + 2-stream pinned async overlap
//  - Deterministic 64-bit GPU BPSW prime generator (0 spills, 0 CALL, exact for all p < 2^62)
#include "cuda_backend.hpp"
#include "gfp_bpsw_gpu.cuh"
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef GFP_OPT_CONST_LIMBS
#define GFP_OPT_CONST_LIMBS 1
#endif
#ifndef GFP_OPT_VEC128
#define GFP_OPT_VEC128 1
#endif
#ifndef GFP_OPT_UNROLL2
#define GFP_OPT_UNROLL2 1
#endif
#ifndef GFP_OPT_TIER32
#define GFP_OPT_TIER32 1
#endif
#ifndef GFP_OPT_DEFERRED_R
#define GFP_OPT_DEFERRED_R 1
#endif
#ifndef GFP_OPT_BLOCK_DIM
#define GFP_OPT_BLOCK_DIM 128
#endif

namespace gfpdiv_cuda {
using u64 = uint64_t;
using namespace gfp_gpu;
constexpr u64 max_modulus = (u64(1) << 62) - 1;
constexpr uint32_t CONST_LIMB_CAP = 7424u;
constexpr uint32_t CONST_META_CAP = 256u;
constexpr uint32_t HIT_BUFFER_CAP = 65536u;

struct RhGroupMeta {
    uint32_t offset;
    uint32_t seg_len;
    uint32_t chains;
    uint32_t kind;
};

static __constant__ u64 c_rh_limbs[CONST_LIMB_CAP];
static __constant__ RhGroupMeta c_rh_metas[CONST_META_CAP];
static std::mutex g_const_mu;
static std::atomic<uint64_t> g_const_owner{0};
static std::atomic<uint64_t> g_next_id{1};

static void check(cudaError_t e, const char* operation) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(e));
}

template<class T> struct Buffer {
    T* p = nullptr;
    size_t capacity = 0;
    ~Buffer() { if (p) cudaFree(p); }
    void reserve(size_t count) {
        if (capacity >= count) return;
        if (p) { check(cudaFree(p), "free previous CUDA buffer"); p = nullptr; capacity = 0; }
        check(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "allocate CUDA buffer");
        capacity = count;
    }
};

template<class T> struct PinnedBuf {
    T* p = nullptr;
    size_t capacity = 0;
    ~PinnedBuf() { if (p) cudaFreeHost(p); }
    void reserve(size_t count) {
        if (capacity >= count) return;
        if (p) { check(cudaFreeHost(p), "free pinned CUDA buffer"); p = nullptr; capacity = 0; }
        check(cudaHostAlloc(reinterpret_cast<void**>(&p), count * sizeof(T), cudaHostAllocDefault),
              "allocate pinned CUDA buffer");
        capacity = count;
    }
};

struct Mont { u64 p, negative_inverse, one, r2; };

__device__ __forceinline__ u64 add_mod(u64 a, u64 b, u64 p) { return d_madd(a, b, p); }

__device__ __forceinline__ u64 d_mul_tier1(u64 a, u64 b, u64 p, uint32_t ni32, u64 ni64) {
    return d_mont_mul_62(a, b, p, ni32, ni64);
}

__device__ __forceinline__ u64 d_pow_mont64(u64 x, u64 e, u64 one, u64 p, uint32_t ni32, u64 ni64) {
    u64 y = one;
    while (e) {
        if (e & 1ULL) y = d_mul_tier1(y, x, p, ni32, ni64);
        e >>= 1;
        if (e) x = d_mul_tier1(x, x, p, ni32, ni64);
    }
    return y;
}

__device__ __forceinline__ uint32_t d_pow_mont32(uint32_t x, u64 e, uint32_t one, uint32_t p, uint32_t ni32) {
    uint32_t y = one;
    while (e) {
        if (e & 1ULL) y = d_mont32_mul(y, x, p, ni32);
        e >>= 1;
        if (e) x = d_mont32_mul(x, x, p, ni32);
    }
    return y;
}

__device__ __forceinline__ u64 compute_mont64_one_any(u64 p) {
    if (p <= UINT32_MAX) {
        const uint32_t p32 = static_cast<uint32_t>(p);
        const uint32_t ni32 = d_mont32_ninv(p32);
        const uint32_t o32 = compute_mont32_one(p32);
        return static_cast<u64>(compute_mont32_r2(o32, p32, ni32));
    }
    return compute_mont_one_gt32(p);
}

__device__ __forceinline__ Mont make_mont(u64 p) {
    const uint32_t ni32 = d_mont32_ninv(static_cast<uint32_t>(p));
    const u64 ni64 = d_mont64_ninv(p);
    const u64 one = compute_mont64_one_any(p);
    const u64 r2 = compute_mont64_r2(one, p, ni32, ni64);
    return {p, ni64, one, r2};
}

__device__ __forceinline__ void emit_gpu_hit(
    u64 p, u64 minus, uint32_t low, uint32_t high,
    const uint8_t* __restrict__ d_mask,
    GpuHit* __restrict__ d_hits, uint32_t hit_cap,
    uint32_t* __restrict__ d_hit_count, uint32_t* __restrict__ d_hit_overflow) {
    if (minus >= low && minus <= high) {
        if (__ldg(d_mask + minus) & 1u) {
            const uint32_t slot = atomicAdd(d_hit_count, 1u);
            if (slot < hit_cap) d_hits[slot] = {static_cast<uint32_t>(minus), -1, p};
            else atomicOr(d_hit_overflow, 1u);
        }
    }
    const u64 plus = minus ? (p - minus) : 0ULL;
    if (plus >= low && plus <= high) {
        if (__ldg(d_mask + plus) & 2u) {
            const uint32_t slot = atomicAdd(d_hit_count, 1u);
            if (slot < hit_cap) d_hits[slot] = {static_cast<uint32_t>(plus), 1, p};
            else atomicOr(d_hit_overflow, 1u);
        }
    }
}

// =============================================================================
// Legacy Packed-Product Kernels (retained for --gpu-product raw / legacy tests)
// =============================================================================
__global__ void initialize(const u64* primes, size_t count, Mont* contexts, u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { const Mont c = make_mont(primes[i]); contexts[i] = c; totals[i] = c.one; }
}
template<int Chains>
__global__ void initialize_group(const Mont* contexts, size_t count, uint32_t chunks, u64* accumulators) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);
    const uint32_t q = chunks / Chains, r = chunks % Chains;
    const u64 seed = d_pow_mont64(c.r2, q, c.one, c.p, ni32, c.negative_inverse);
    const u64 extra = d_mul_tier1(seed, c.r2, c.p, ni32, c.negative_inverse);
    #pragma unroll
    for (int k = 0; k < Chains; ++k) accumulators[size_t(k) * count + i] = (k < int(r)) ? extra : seed;
}
template<int Chains, int MulMode>
__global__ void product_tile(const Mont* contexts, size_t count, const u64* chunks,
                             uint32_t begin, uint32_t end, uint32_t total, u64* accumulators) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);
    u64 values[Chains];
    #pragma unroll
    for (int k = 0; k < Chains; ++k) values[k] = accumulators[size_t(k) * count + i];
    for (uint32_t j = begin; j < end; j += Chains) {
        #pragma unroll
        for (int k = 0; k < Chains; ++k) {
            if (j + k < total && j + k < end) {
                const u64 w = chunks[j + k];
                if constexpr (MulMode == 2) {
                    const u64 lo = values[k] * w;
                    const u64 m = lo * c.negative_inverse;
                    u64 v = __umul64hi(values[k], w) + __umul64hi(m, c.p) + u64(lo != 0);
                    if (v >= c.p) v -= c.p;
                    values[k] = v;
                } else {
                    values[k] = d_mul_tier1(values[k], w, c.p, ni32, c.negative_inverse);
                }
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < Chains; ++k) accumulators[size_t(k) * count + i] = values[k];
}
template<int Chains>
__global__ void finish_group(const Mont* contexts, size_t count, const u64* accumulators, u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);
    u64 group = accumulators[i];
    #pragma unroll
    for (int k = 1; k < Chains; ++k) group = d_mul_tier1(group, accumulators[size_t(k) * count + i], c.p, ni32, c.negative_inverse);
    const u64 t = totals[i];
    totals[i] = d_mul_tier1(d_mul_tier1(t, t, c.p, ni32, c.negative_inverse), group, c.p, ni32, c.negative_inverse);
}
__global__ void decode(const Mont* contexts, size_t count, u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const Mont c = contexts[i];
        totals[i] = d_mont_red_62(totals[i], c.p, static_cast<uint32_t>(c.negative_inverse), c.negative_inverse);
    }
}

// =============================================================================
// V2 Fused Deferred-R^{C_tot} Reverse-Horner Kernel (Tier 0: 32b, Tier 1: 64b)
// =============================================================================
template<int Chains, bool UseConst, bool FilterHits>
__global__ __launch_bounds__(GFP_OPT_BLOCK_DIM, 4)
void rh_fused_tier1_kernel(const u64* __restrict__ primes, size_t count,
                           const u64* __restrict__ g_limbs,
                           const RhGroupMeta* __restrict__ g_metas,
                           uint32_t num_groups, u64 deferred_e64,
                           u64* __restrict__ totals,
                           uint32_t low, uint32_t high,
                           const uint8_t* __restrict__ d_mask,
                           GpuHit* __restrict__ d_hits, uint32_t hit_cap,
                           uint32_t* __restrict__ d_hit_count,
                           uint32_t* __restrict__ d_hit_overflow) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 p = primes[i];
    const uint32_t n0 = static_cast<uint32_t>(p);
    const uint32_t n1 = static_cast<uint32_t>(p >> 32);
    const uint32_t ni32 = d_mont32_ninv(n0);
    const u64 ni64 = d_mont64_ninv_from32(p, ni32);
    const u64 one = compute_mont64_one_any(p);
    const u64 r2 = compute_mont64_r2(one, p, ni32, ni64);

    const u64* limbs = UseConst ? c_rh_limbs : g_limbs;
    const RhGroupMeta* metas = UseConst ? c_rh_metas : g_metas;

    u64 total = one, run_S = one, run_A = one;
    bool has_mult = false;
    uint32_t prev_sl = 0u;
    u64 prev_Ps = one;

    for (uint32_t gi = 0u; gi < num_groups; ++gi) {
        const RhGroupMeta gm = metas[gi];
        u64 val = one;
        if (gm.seg_len > 0u) {
            const u64* base = limbs + gm.offset;
            const uint32_t sl = gm.seg_len;
            if (gm.chains == Chains && Chains > 1) {
                u64 acc[Chains];
                #pragma unroll
                for (int k = 0; k < Chains; ++k) acc[k] = 0ULL;
                uint32_t t = 0u;
#if GFP_OPT_UNROLL2
                for (; t + 1u < sl; t += 2u) {
                    const u64* row0 = base + static_cast<size_t>(t) * Chains;
                    const u64* row1 = row0 + Chains;
#if GFP_OPT_VEC128
                    if constexpr (Chains >= 2 && (Chains % 2 == 0)) {
                        #pragma unroll
                        for (int k = 0; k < Chains; k += 2) {
                            const ulonglong2 w = UseConst
                                ? *reinterpret_cast<const ulonglong2*>(row0 + k)
                                : __ldg(reinterpret_cast<const ulonglong2*>(row0 + k));
                            acc[k]     = redc_add_u64(acc[k],     w.x, n0, n1, ni32);
                            acc[k + 1] = redc_add_u64(acc[k + 1], w.y, n0, n1, ni32);
                        }
                        #pragma unroll
                        for (int k = 0; k < Chains; k += 2) {
                            const ulonglong2 w = UseConst
                                ? *reinterpret_cast<const ulonglong2*>(row1 + k)
                                : __ldg(reinterpret_cast<const ulonglong2*>(row1 + k));
                            acc[k]     = redc_add_u64(acc[k],     w.x, n0, n1, ni32);
                            acc[k + 1] = redc_add_u64(acc[k + 1], w.y, n0, n1, ni32);
                        }
                    } else
#endif
                    {
                        #pragma unroll
                        for (int k = 0; k < Chains; ++k)
                            acc[k] = redc_add_u64(acc[k], UseConst ? row0[k] : __ldg(row0 + k), n0, n1, ni32);
                        #pragma unroll
                        for (int k = 0; k < Chains; ++k)
                            acc[k] = redc_add_u64(acc[k], UseConst ? row1[k] : __ldg(row1 + k), n0, n1, ni32);
                    }
                }
#endif
                for (; t < sl; ++t) {
                    const u64* row = base + static_cast<size_t>(t) * Chains;
#if GFP_OPT_VEC128
                    if constexpr (Chains >= 2 && (Chains % 2 == 0)) {
                        #pragma unroll
                        for (int k = 0; k < Chains; k += 2) {
                            const ulonglong2 w = UseConst
                                ? *reinterpret_cast<const ulonglong2*>(row + k)
                                : __ldg(reinterpret_cast<const ulonglong2*>(row + k));
                            acc[k]     = redc_add_u64(acc[k],     w.x, n0, n1, ni32);
                            acc[k + 1] = redc_add_u64(acc[k + 1], w.y, n0, n1, ni32);
                        }
                    } else
#endif
                    {
                        #pragma unroll
                        for (int k = 0; k < Chains; ++k)
                            acc[k] = redc_add_u64(acc[k], UseConst ? row[k] : __ldg(row + k), n0, n1, ni32);
                    }
                }
                #pragma unroll
                for (int k = 0; k < Chains; ++k) if (acc[k] >= p) acc[k] -= p;
                u64 Ps;
                if (sl == prev_sl) Ps = prev_Ps;
                else { Ps = d_pow_mont64(r2, sl, one, p, ni32, ni64); prev_sl = sl; prev_Ps = Ps; }
                val = acc[Chains - 1];
                #pragma unroll
                for (int k = Chains - 2; k >= 0; --k)
                    val = d_madd(d_mul_tier1(val, Ps, p, ni32, ni64), acc[k], p);
#if !GFP_OPT_DEFERRED_R
                const u64 Ps2 = d_mul_tier1(Ps, r2, p, ni32, ni64);
                val = d_mul_tier1(val, Ps2, p, ni32, ni64);
#endif
            } else {
                u64 acc0 = 0ULL;
                for (uint32_t t = 0u; t < sl; ++t)
                    acc0 = redc_add_u64(acc0, UseConst ? base[t] : __ldg(base + t), n0, n1, ni32);
                if (acc0 >= p) acc0 -= p;
#if GFP_OPT_DEFERRED_R
                val = acc0;
#else
                const u64 Ps = d_pow_mont64(r2, sl, one, p, ni32, ni64);
                const u64 Ps2 = d_mul_tier1(Ps, r2, p, ni32, ni64);
                val = d_mul_tier1(acc0, Ps2, p, ni32, ni64);
#endif
            }
        }
        if (gm.kind == 0u) {
            const u64 t2 = d_mul_tier1(total, total, p, ni32, ni64);
            total = (gm.seg_len > 0u) ? d_mul_tier1(t2, val, p, ni32, ni64) : t2;
        } else {
            has_mult = true;
            if (gm.seg_len > 0u) run_S = d_mul_tier1(run_S, val, p, ni32, ni64);
            run_A = d_mul_tier1(run_A, run_S, p, ni32, ni64);
        }
    }
    if (has_mult) total = d_mul_tier1(total, run_A, p, ni32, ni64);
    u64 res;
#if GFP_OPT_DEFERRED_R
    if (deferred_e64 == 0ULL) {
        res = d_mont_red_62(total, p, ni32, ni64);
    } else {
        const u64 corr = d_pow_mont64(r2, deferred_e64 - 1ULL, one, p, ni32, ni64);
        res = d_mul_tier1(total, corr, p, ni32, ni64);
    }
#else
    res = d_mont_red_62(total, p, ni32, ni64);
#endif
    if constexpr (FilterHits) {
        emit_gpu_hit(p, res, low, high, d_mask, d_hits, hit_cap, d_hit_count, d_hit_overflow);
    } else {
        totals[i] = res;
    }
}

template<int Chains, bool UseConst, bool FilterHits>
__global__ __launch_bounds__(GFP_OPT_BLOCK_DIM, 4)
void rh_fused_tier0_kernel(const u64* __restrict__ primes, size_t count,
                           const u64* __restrict__ g_limbs,
                           const RhGroupMeta* __restrict__ g_metas,
                           uint32_t num_groups, u64 deferred_e32,
                           u64* __restrict__ totals,
                           uint32_t low, uint32_t high,
                           const uint8_t* __restrict__ d_mask,
                           GpuHit* __restrict__ d_hits, uint32_t hit_cap,
                           uint32_t* __restrict__ d_hit_count,
                           uint32_t* __restrict__ d_hit_overflow) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t p = static_cast<uint32_t>(primes[i]);
    const uint32_t ni32 = d_mont32_ninv(p);
    const uint32_t one = compute_mont32_one(p);
    const uint32_t r2 = compute_mont32_r2(one, p, ni32);

    const u64* limbs = UseConst ? c_rh_limbs : g_limbs;
    const RhGroupMeta* metas = UseConst ? c_rh_metas : g_metas;

    uint32_t total = one, run_S = one, run_A = one;
    bool has_mult = false;
    uint32_t prev_sl = 0u, prev_Ps = one;

    for (uint32_t gi = 0u; gi < num_groups; ++gi) {
        const RhGroupMeta gm = metas[gi];
        uint32_t val = one;
        if (gm.seg_len > 0u) {
            const u64* base = limbs + gm.offset;
            const uint32_t sl = gm.seg_len;
            if (gm.chains == Chains && Chains > 1) {
                uint32_t acc[Chains];
                #pragma unroll
                for (int k = 0; k < Chains; ++k) acc[k] = 0u;
                for (uint32_t t = 0u; t < sl; ++t) {
                    const u64* row = base + static_cast<size_t>(t) * Chains;
#if GFP_OPT_VEC128
                    if constexpr (Chains >= 2 && (Chains % 2 == 0)) {
                        #pragma unroll
                        for (int k = 0; k < Chains; k += 2) {
                            const ulonglong2 w = UseConst
                                ? *reinterpret_cast<const ulonglong2*>(row + k)
                                : __ldg(reinterpret_cast<const ulonglong2*>(row + k));
                            acc[k]     = redc_add_u64_p32(acc[k],     w.x, p, ni32);
                            acc[k + 1] = redc_add_u64_p32(acc[k + 1], w.y, p, ni32);
                        }
                    } else
#endif
                    {
                        #pragma unroll
                        for (int k = 0; k < Chains; ++k)
                            acc[k] = redc_add_u64_p32(acc[k], UseConst ? row[k] : __ldg(row + k), p, ni32);
                    }
                }
                #pragma unroll
                for (int k = 0; k < Chains; ++k) if (acc[k] >= p) acc[k] -= p;
                uint32_t Ps;
                if (sl == prev_sl) Ps = prev_Ps;
                else { Ps = d_pow_mont32(r2, static_cast<u64>(sl) * 2ULL, one, p, ni32); prev_sl = sl; prev_Ps = Ps; }
                val = acc[Chains - 1];
                #pragma unroll
                for (int k = Chains - 2; k >= 0; --k)
                    val = d_madd32(d_mont32_mul(val, Ps, p, ni32), acc[k], p);
            } else {
                uint32_t acc0 = 0u;
                for (uint32_t t = 0u; t < sl; ++t)
                    acc0 = redc_add_u64_p32(acc0, UseConst ? base[t] : __ldg(base + t), p, ni32);
                if (acc0 >= p) acc0 -= p;
                val = acc0;
            }
        }
        if (gm.kind == 0u) {
            const uint32_t t2 = d_mont32_mul(total, total, p, ni32);
            total = (gm.seg_len > 0u) ? d_mont32_mul(t2, val, p, ni32) : t2;
        } else {
            has_mult = true;
            if (gm.seg_len > 0u) run_S = d_mont32_mul(run_S, val, p, ni32);
            run_A = d_mont32_mul(run_A, run_S, p, ni32);
        }
    }
    if (has_mult) total = d_mont32_mul(total, run_A, p, ni32);
    uint32_t res;
    if (deferred_e32 == 0ULL) {
        res = d_mont32_mul(total, 1u, p, ni32);
    } else {
        const uint32_t corr = d_pow_mont32(r2, deferred_e32 - 1ULL, one, p, ni32);
        res = d_mont32_mul(total, corr, p, ni32);
    }
    if constexpr (FilterHits) {
        emit_gpu_hit(static_cast<u64>(p), static_cast<u64>(res), low, high,
                     d_mask, d_hits, hit_cap, d_hit_count, d_hit_overflow);
    } else {
        totals[i] = static_cast<u64>(res);
    }
}

// =============================================================================
// Tiled Reverse-Horner Kernels (for huge plans > 65536 limbs)
// =============================================================================
__global__ void rh_initialize_soa(const u64* __restrict__ primes, size_t count,
                                  uint32_t* __restrict__ ninv32_out,
                                  Mont* __restrict__ contexts,
                                  u64* __restrict__ totals,
                                  u64* __restrict__ run_S,
                                  u64* __restrict__ run_A) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 p = primes[i];
    const Mont c = make_mont(p);
    ninv32_out[i] = static_cast<uint32_t>(c.negative_inverse);
    contexts[i] = c;
    totals[i] = c.one;
    run_S[i] = c.one;
    run_A[i] = c.one;
}

template<int Chains>
__global__ __launch_bounds__(GFP_OPT_BLOCK_DIM, 4)
void rh_tile_kernel(const u64* __restrict__ primes,
                    const uint32_t* __restrict__ ninv32_arr,
                    size_t count, const u64* __restrict__ limbs,
                    uint32_t begin, uint32_t end, bool first_tile,
                    u64* __restrict__ accumulators) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 p = primes[i];
    const uint32_t n0 = static_cast<uint32_t>(p);
    const uint32_t n1 = static_cast<uint32_t>(p >> 32);
    const uint32_t ni32 = ninv32_arr[i];

    u64 acc[Chains];
    if (first_tile) {
        #pragma unroll
        for (int k = 0; k < Chains; ++k) acc[k] = 0ULL;
    } else {
        #pragma unroll
        for (int k = 0; k < Chains; ++k) acc[k] = accumulators[static_cast<size_t>(k) * count + i];
    }
    for (uint32_t t = begin; t < end; ++t) {
        const u64* row = limbs + static_cast<size_t>(t) * Chains;
#if GFP_OPT_VEC128
        if constexpr (Chains >= 2 && (Chains % 2 == 0)) {
            #pragma unroll
            for (int k = 0; k < Chains; k += 2) {
                const ulonglong2 w = __ldg(reinterpret_cast<const ulonglong2*>(row + k));
                acc[k]     = redc_add_u64(acc[k],     w.x, n0, n1, ni32);
                acc[k + 1] = redc_add_u64(acc[k + 1], w.y, n0, n1, ni32);
            }
        } else
#endif
        {
            #pragma unroll
            for (int k = 0; k < Chains; ++k)
                acc[k] = redc_add_u64(acc[k], __ldg(row + k), n0, n1, ni32);
        }
    }
    #pragma unroll
    for (int k = 0; k < Chains; ++k) accumulators[static_cast<size_t>(k) * count + i] = acc[k];
}

template<int Chains>
__global__ void rh_finish_group_kernel(const Mont* __restrict__ contexts, size_t count,
                                       uint32_t seg_len, uint32_t kind,
                                       const u64* __restrict__ accumulators,
                                       u64* __restrict__ totals,
                                       u64* __restrict__ run_S,
                                       u64* __restrict__ run_A) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);
    u64 val = c.one;
    if (seg_len > 0u) {
        u64 acc[Chains];
        #pragma unroll
        for (int k = 0; k < Chains; ++k) {
            u64 v = accumulators[static_cast<size_t>(k) * count + i];
            if (v >= c.p) v -= c.p;
            acc[k] = v;
        }
        if constexpr (Chains > 1) {
            const u64 Ps = d_pow_mont64(c.r2, seg_len, c.one, c.p, ni32, c.negative_inverse);
            val = acc[Chains - 1];
            #pragma unroll
            for (int k = Chains - 2; k >= 0; --k)
                val = d_madd(d_mul_tier1(val, Ps, c.p, ni32, c.negative_inverse), acc[k], c.p);
        } else {
            val = acc[0];
        }
    }
    if (kind == 0u) {
        const u64 t = totals[i];
        const u64 t2 = d_mul_tier1(t, t, c.p, ni32, c.negative_inverse);
        totals[i] = (seg_len > 0u) ? d_mul_tier1(t2, val, c.p, ni32, c.negative_inverse) : t2;
    } else {
        u64 s = run_S[i];
        if (seg_len > 0u) { s = d_mul_tier1(s, val, c.p, ni32, c.negative_inverse); run_S[i] = s; }
        run_A[i] = d_mul_tier1(run_A[i], s, c.p, ni32, c.negative_inverse);
    }
}

template<bool FilterHits>
__global__ void rh_finalize_decode_kernel(const Mont* __restrict__ contexts, size_t count,
                                          bool has_mult, u64 deferred_e64,
                                          const u64* __restrict__ run_A,
                                          u64* __restrict__ totals,
                                          uint32_t low, uint32_t high,
                                          const uint8_t* __restrict__ d_mask,
                                          GpuHit* __restrict__ d_hits, uint32_t hit_cap,
                                          uint32_t* __restrict__ d_hit_count,
                                          uint32_t* __restrict__ d_hit_overflow) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);
    u64 t = totals[i];
    if (has_mult) t = d_mul_tier1(t, run_A[i], c.p, ni32, c.negative_inverse);
    u64 res;
    if (deferred_e64 == 0ULL) {
        res = d_mont_red_62(t, c.p, ni32, c.negative_inverse);
    } else {
        const u64 corr = d_pow_mont64(c.r2, deferred_e64 - 1ULL, c.one, c.p, ni32, c.negative_inverse);
        res = d_mul_tier1(t, corr, c.p, ni32, c.negative_inverse);
    }
    if constexpr (FilterHits) {
        emit_gpu_hit(c.p, res, low, high, d_mask, d_hits, hit_cap, d_hit_count, d_hit_overflow);
    } else {
        totals[i] = res;
    }
}

// =============================================================================
// 3-Stage Deterministic 64-bit GPU BPSW Prime Generator Kernels (0 spills!)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void bpsw_stage0_wheel_sieve_kernel(u64 seg_lo_odd, u64 seg_hi, uint32_t num_tiles,
                                    const uint32_t* __restrict__ wheel1155,
                                    const GpuSmallPrime* __restrict__ small_primes,
                                    uint32_t num_small_primes,
                                    u64* __restrict__ out_cands,
                                    uint32_t* __restrict__ out_count,
                                    uint32_t out_cap) {
    __shared__ uint32_t smem_bits[GPU_STAGE0_TILE_ODDS / 32u];
    const uint32_t tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const u64 tile_lo = seg_lo_odd + static_cast<u64>(tile_id) * (2ULL * GPU_STAGE0_TILE_ODDS);
    if (tile_lo > seg_hi) return;
    const u64 rem_odds = ((seg_hi - tile_lo) >> 1) + 1ULL;
    const uint32_t valid_odds = (rem_odds < GPU_STAGE0_TILE_ODDS) ? static_cast<uint32_t>(rem_odds) : GPU_STAGE0_TILE_ODDS;

    // Pre-fill 2 KB shared bitmap from 1155-wheel (marks multiples of 3, 5, 7, 11)
    const uint32_t base_r = static_cast<uint32_t>(tile_lo % GPU_WHEEL_PERIOD);
    for (uint32_t w = threadIdx.x; w < (GPU_STAGE0_TILE_ODDS / 32u); w += blockDim.x) {
        const uint32_t r = (base_r + (w << 6)) % GPU_WHEEL_PERIOD;
        smem_bits[w] = wheel1155[r];
    }
    __syncthreads();

    // Mark odd multiples of small primes 13 <= q <= 8191 (skipping q*q > tile_hi)
    const u64 tile_hi = tile_lo + 2ULL * (valid_odds - 1u);
    for (uint32_t idx = threadIdx.x; idx < num_small_primes; idx += blockDim.x) {
        const GpuSmallPrime sp = small_primes[idx];
        const uint32_t q = sp.q;
        if (q < 13u) continue;
        const u64 qq = static_cast<u64>(q) * static_cast<u64>(q);
        if (qq > tile_hi) continue;
        u64 start;
        if (tile_lo <= qq) {
            start = qq;
        } else {
            const uint32_t rem = d_mod64_u32_fast(tile_lo, q, sp.m32, sp.r2_32);
            uint32_t add = (rem == 0u) ? 0u : (q - rem);
            if (add & 1u) add += q; // ensure odd multiple
            start = tile_lo + add;
        }
        uint32_t pos = static_cast<uint32_t>((start - tile_lo) >> 1);
        for (; pos < valid_odds; pos += q) {
            atomicOr(&smem_bits[pos >> 5], 1u << (pos & 31u));
        }
    }
    __syncthreads();

    // Emit surviving odd candidates using warp-aggregated atomicAdd
    const uint32_t full_words = (valid_odds + 31u) >> 5;
    for (uint32_t w = threadIdx.x; w < full_words; w += blockDim.x) {
        uint32_t surv = ~smem_bits[w];
        const uint32_t bit_base = w << 5;
        if (bit_base + 32u > valid_odds) {
            const uint32_t rem = valid_odds - bit_base;
            surv &= (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        }
        const uint32_t cnt = static_cast<uint32_t>(__popc(surv));
        if (cnt) {
            const uint32_t base_slot = atomicAdd(out_count, cnt);
            uint32_t off = 0u;
            while (surv) {
                const uint32_t b = static_cast<uint32_t>(__ffs(static_cast<int>(surv)) - 1);
                surv &= surv - 1u;
                const uint32_t dst = base_slot + off++;
                if (dst < out_cap) out_cands[dst] = tile_lo + 2ULL * static_cast<u64>(bit_base + b);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage1_sprp2_kernel(const u64* __restrict__ in_cands, const uint32_t* __restrict__ d_in_count,
                              uint32_t in_cap,
                              u64* __restrict__ out_d5, uint32_t* __restrict__ cnt_d5,
                              u64* __restrict__ out_gen, uint32_t* __restrict__ cnt_gen,
                              uint32_t out_cap) {
    const uint32_t raw_n = *d_in_count;
    const uint32_t in_count = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < in_count; i += stride) {
        const u64 p = in_cands[i];
        const bool pass = d_base2_sprp_62(p);
        const bool is_d5 = pass && (p > UINT32_MAX) &&
                           ((p % 5ULL) == 2ULL || (p % 5ULL) == 3ULL);
        const bool is_gen = pass && !is_d5;
#if GFP_OPT_D5_LADDER
        const unsigned m_d5 = __ballot_sync(0xFFFFFFFFu, is_d5);
        const unsigned m_gen = __ballot_sync(0xFFFFFFFFu, is_gen);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base_d5 = 0u, base_gen = 0u;
        if (lane == 0u) {
            if (m_d5) base_d5 = atomicAdd(cnt_d5, static_cast<uint32_t>(__popc(m_d5)));
            if (m_gen) base_gen = atomicAdd(cnt_gen, static_cast<uint32_t>(__popc(m_gen)));
        }
        base_d5 = __shfl_sync(0xFFFFFFFFu, base_d5, 0);
        base_gen = __shfl_sync(0xFFFFFFFFu, base_gen, 0);
        if (is_d5) {
            const uint32_t dst = base_d5 + static_cast<uint32_t>(__popc(m_d5 & ((1u << lane) - 1u)));
            if (dst < out_cap) out_d5[dst] = p;
        } else if (is_gen) {
            const uint32_t dst = base_gen + static_cast<uint32_t>(__popc(m_gen & ((1u << lane) - 1u)));
            if (dst < out_cap) out_gen[dst] = p;
        }
#else
        const unsigned m_all = __ballot_sync(0xFFFFFFFFu, pass);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base_gen = 0u;
        if (lane == 0u && m_all) base_gen = atomicAdd(cnt_gen, static_cast<uint32_t>(__popc(m_all)));
        base_gen = __shfl_sync(0xFFFFFFFFu, base_gen, 0);
        if (pass) {
            const uint32_t dst = base_gen + static_cast<uint32_t>(__popc(m_all & ((1u << lane) - 1u)));
            if (dst < out_cap) out_gen[dst] = p;
        }
#endif
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage2_d5_kernel(const u64* __restrict__ in_d5, const uint32_t* __restrict__ d_count_d5,
                           uint32_t in_cap,
                           u64* __restrict__ out_primes, uint32_t* __restrict__ out_count,
                           uint32_t out_cap) {
    const uint32_t raw_n = *d_count_d5;
    const uint32_t count_d5 = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < count_d5; i += stride) {
        const u64 p = in_d5[i];
        const bool ok = d_strong_lucas_d5_ladder(p);
        const unsigned m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base = 0u;
        if (lane == 0u && m) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (ok) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (dst < out_cap) out_primes[dst] = p;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bpsw_stage2_gen_kernel(const u64* __restrict__ in_gen, const uint32_t* __restrict__ d_count_gen,
                            uint32_t in_cap,
                            u64* __restrict__ out_primes, uint32_t* __restrict__ out_count,
                            uint32_t out_cap) {
    const uint32_t raw_n = *d_count_gen;
    const uint32_t count_gen = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < count_gen; i += stride) {
        const u64 p = in_gen[i];
        const bool ok = d_strong_lucas_gen_62(p);
        const unsigned m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t base = 0u;
        if (lane == 0u && m) base = atomicAdd(out_count, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (ok) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (dst < out_cap) out_primes[dst] = p;
        }
    }
}

// =============================================================================
// Backend::Impl (2-Stream Pinned Async Pipeline + GPU BPSW + RH Tier 0/1)
// =============================================================================
struct Backend::Impl {
    static constexpr size_t NUM_SLOTS = 2;

    struct Slot {
        cudaStream_t stream = nullptr;
        cudaEvent_t ev_start = nullptr, ev_end = nullptr;
        PinnedBuf<u64> h_primes;
        PinnedBuf<u64> h_totals;
        PinnedBuf<GpuHit> h_hits;
        PinnedBuf<uint32_t> h_hit_meta; // [0]=count, [1]=overflow
        Buffer<u64> d_primes, d_totals, d_accum, d_run_S, d_run_A;
        Buffer<uint32_t> d_ninv32;
        Buffer<Mont> d_contexts;
        Buffer<GpuHit> d_hits;
        Buffer<uint32_t> d_hit_meta;
        size_t active_count = 0;
        u64 active_last_prime = 0;
        bool in_flight = false;
    };

    Slot slots[NUM_SLOTS];
    Buffer<u64> d_chunks;
    Buffer<RhGroupMeta> d_metas;
    Buffer<uint8_t> d_mask;
    uint32_t mask_low = 0, mask_high = 0;
    bool mask_ready = false;

    // GPU BPSW buffers (lazily allocated on first GPU primegen call)
    bool bpsw_ready = false;
    Buffer<uint32_t> d_wheel1155;
    Buffer<GpuSmallPrime> d_small_primes;
    uint32_t num_small_primes = 0;
    Buffer<u64> d_bpsw_s0, d_bpsw_d5, d_bpsw_gen, d_bpsw_primes;
    Buffer<uint32_t> d_bpsw_cnts; // [0]=s0, [1]=d5, [2]=gen, [3]=primes
    PinnedBuf<uint32_t> h_bpsw_cnts;
    cudaEvent_t ev_pg_start = nullptr, ev_pg_end = nullptr;
    double gpu_pg_elapsed = 0.0;

    std::vector<u64> h_all_limbs;
    std::vector<std::pair<uint32_t, uint32_t>> groups;
    std::vector<RhGroupMeta> h_metas;
    int device_id = 0;
    int sm_cnt = 1;
    int chains;
    uint32_t tile;
    uint64_t instance_id = 0;
    bool all_chunks_lt62 = true;
    bool use_rh = false;
    bool rh_fused = false;
    bool rh_has_mult = false;
    bool rh_fits_const = false;
    u64 deferred_e64 = 0;
    u64 deferred_e32 = 0;
    double elapsed = 0.0;
    std::string identity;

    void init_device(int device, const char* tag) {
        if ((chains != 1 && chains != 2 && chains != 4 && chains != 8) || tile < 8 || tile % 8)
            throw std::runtime_error("CUDA chains must be 1/2/4/8; tile must be a positive multiple of 8");
        device_id = device;
        instance_id = g_next_id.fetch_add(1, std::memory_order_relaxed);
        check(cudaSetDevice(device), "select CUDA device");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device), "query CUDA device");
        sm_cnt = std::max(1, prop.multiProcessorCount);
        int driver = 0, runtime = 0;
        check(cudaDriverGetVersion(&driver), "query CUDA driver version");
        check(cudaRuntimeGetVersion(&runtime), "query CUDA runtime version");
        std::ostringstream key;
        key << tag << ':' << prop.major << '.' << prop.minor << ':' << prop.multiProcessorCount
            << ':' << driver << ':' << runtime << ':' << chains << ':' << tile << ':';
        key << std::hex << std::setfill('0');
        for (unsigned char byte : prop.uuid.bytes) key << std::setw(2) << unsigned(byte);
        identity = key.str();
        std::cout << "CUDA device=" << prop.name << ", SMs=" << prop.multiProcessorCount
                  << ", engine=" << tag << ", independent_chains=" << chains << ", tile_chunks=" << tile << "\n";
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            check(cudaStreamCreateWithFlags(&slots[s].stream, cudaStreamNonBlocking), "create CUDA stream");
            check(cudaEventCreate(&slots[s].ev_start), "create CUDA start event");
            check(cudaEventCreate(&slots[s].ev_end), "create CUDA end event");
            slots[s].d_hit_meta.reserve(2);
            slots[s].h_hit_meta.reserve(2);
            slots[s].d_hits.reserve(HIT_BUFFER_CAP);
            slots[s].h_hits.reserve(HIT_BUFFER_CAP);
        }
        check(cudaEventCreate(&ev_pg_start), "create BPSW start event");
        check(cudaEventCreate(&ev_pg_end), "create BPSW end event");
    }

    void ensure_const_uploaded(cudaStream_t st) {
        if (!rh_fits_const) return;
        if (g_const_owner.load(std::memory_order_acquire) == instance_id) return;
        std::lock_guard<std::mutex> lk(g_const_mu);
        if (g_const_owner.load(std::memory_order_relaxed) == instance_id) return;
        if (!h_all_limbs.empty())
            check(cudaMemcpyToSymbolAsync(c_rh_limbs, h_all_limbs.data(),
                                          h_all_limbs.size() * sizeof(u64), 0, cudaMemcpyHostToDevice, st),
                  "upload c_rh_limbs");
        if (!h_metas.empty())
            check(cudaMemcpyToSymbolAsync(c_rh_metas, h_metas.data(),
                                          h_metas.size() * sizeof(RhGroupMeta), 0, cudaMemcpyHostToDevice, st),
                  "upload c_rh_metas");
        check(cudaStreamSynchronize(st), "sync const upload");
        g_const_owner.store(instance_id, std::memory_order_release);
    }

    void ensure_bpsw_init() {
        if (bpsw_ready) return;
        auto wheel = build_wheel1155_host();
        auto sp = build_small_primes_host();
        num_small_primes = static_cast<uint32_t>(sp.size());
        d_wheel1155.reserve(wheel.size());
        d_small_primes.reserve(sp.size());
        check(cudaMemcpyAsync(d_wheel1155.p, wheel.data(), wheel.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, slots[0].stream), "upload wheel1155");
        check(cudaMemcpyAsync(d_small_primes.p, sp.data(), sp.size() * sizeof(GpuSmallPrime),
                              cudaMemcpyHostToDevice, slots[0].stream), "upload small primes");
        d_bpsw_cnts.reserve(4);
        h_bpsw_cnts.reserve(4);
        check(cudaStreamSynchronize(slots[0].stream), "sync BPSW init");
        bpsw_ready = true;
    }

    Impl(const Groups& input, int device, int c, uint32_t t) : chains(c), tile(t), use_rh(false) {
        init_device(device, "mont-packed-v2");
        std::vector<u64> all;
        for (const auto& group : input) {
            if (all.size() + group.size() > UINT32_MAX) throw std::runtime_error("CUDA product representation too large");
            groups.push_back({uint32_t(all.size()), uint32_t(group.size())});
            for (u64 w : group) if (w >= (1ULL << 62)) all_chunks_lt62 = false;
            all.insert(all.end(), group.begin(), group.end());
        }
        d_chunks.reserve(std::max<size_t>(1, all.size()));
        if (!all.empty()) check(cudaMemcpyAsync(d_chunks.p, all.data(), all.size() * sizeof(u64),
                                                cudaMemcpyHostToDevice, slots[0].stream), "upload product chunks");
        check(cudaStreamSynchronize(slots[0].stream), "commit product upload");
    }

    Impl(const ReverseHornerPlan& plan, int device, int c, uint32_t t) : chains(c), tile(t), use_rh(true) {
        init_device(device, "reverse-horner-64-v2");
        size_t total_raw_limbs = 0;
        auto append_group = [&](const std::vector<u64>& raw, uint32_t kind) {
            if (raw.empty()) {
                h_metas.push_back({uint32_t(h_all_limbs.size()), 0u, 1u, kind});
                return;
            }
            const uint32_t L = uint32_t(raw.size());
            total_raw_limbs += L;
            const uint32_t gc = (L >= uint32_t(chains) * 4u) ? uint32_t(chains) : 1u;
            const uint32_t sl = (L + gc - 1u) / gc;
            if (gc >= 2u && (h_all_limbs.size() & 1u)) h_all_limbs.push_back(0ULL); // 16B align for ulonglong2!
            if (h_all_limbs.size() + size_t(sl) * gc > UINT32_MAX)
                throw std::runtime_error("CUDA Reverse-Horner plan too large");
            const size_t base = h_all_limbs.size();
            h_metas.push_back({uint32_t(base), sl, gc, kind});
            h_all_limbs.resize(base + size_t(sl) * gc, 0ULL);
            // Step-major layout: limbs[base + step * gc + chain] = raw[chain * sl + step]
            for (uint32_t k = 0; k < gc; ++k) {
                for (uint32_t step = 0; step < sl; ++step) {
                    const uint32_t src_idx = k * sl + step;
                    h_all_limbs[base + static_cast<size_t>(step) * gc + k] = (src_idx < L) ? raw[src_idx] : 0ULL;
                }
            }
        };
        for (const auto& g : plan.binary_groups) append_group(g, 0u);
        if (!plan.mult_groups.empty()) {
            rh_has_mult = true;
            for (const auto& g : plan.mult_groups) append_group(g, 1u);
        }

        // Exact deferred-R exponents for Tier 1 (R = 2^64) and Tier 0 (R = 2^32)
        u64 e64_bin = 0, e64_S = 0, e64_A = 0;
        u64 e32_bin = 0, e32_S = 0, e32_A = 0;
        bool has_m = false;
        for (const auto& gm : h_metas) {
            if (gm.kind == 0u) {
                e64_bin = e64_bin * 2ULL + (gm.seg_len ? (static_cast<u64>(gm.seg_len) + 1ULL) : 0ULL);
                e32_bin = e32_bin * 2ULL + (gm.seg_len ? (static_cast<u64>(gm.seg_len) * 2ULL + 1ULL) : 0ULL);
            } else {
                has_m = true;
                if (gm.seg_len) {
                    e64_S += static_cast<u64>(gm.seg_len) + 1ULL;
                    e32_S += static_cast<u64>(gm.seg_len) * 2ULL + 1ULL;
                }
                e64_A += e64_S;
                e32_A += e32_S;
            }
        }
        deferred_e64 = e64_bin + (has_m ? e64_A : 0ULL);
        deferred_e32 = e32_bin + (has_m ? e32_A : 0ULL);

        rh_fused = (total_raw_limbs <= 65536u && h_metas.size() <= CONST_META_CAP);
        rh_fits_const = (GFP_OPT_CONST_LIMBS != 0) && rh_fused &&
                        (h_all_limbs.size() <= CONST_LIMB_CAP) && (h_metas.size() <= CONST_META_CAP);
        d_chunks.reserve(std::max<size_t>(1, h_all_limbs.size()));
        if (!h_all_limbs.empty())
            check(cudaMemcpyAsync(d_chunks.p, h_all_limbs.data(), h_all_limbs.size() * sizeof(u64),
                                  cudaMemcpyHostToDevice, slots[0].stream), "upload RH limbs");
        d_metas.reserve(std::max<size_t>(1, h_metas.size()));
        if (!h_metas.empty())
            check(cudaMemcpyAsync(d_metas.p, h_metas.data(), h_metas.size() * sizeof(RhGroupMeta),
                                  cudaMemcpyHostToDevice, slots[0].stream), "upload RH metas");
        check(cudaStreamSynchronize(slots[0].stream), "commit RH upload");
        if (rh_fits_const) ensure_const_uploaded(slots[0].stream);
    }

    ~Impl() {
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            if (slots[s].stream) cudaStreamSynchronize(slots[s].stream);
            if (slots[s].ev_start) cudaEventDestroy(slots[s].ev_start);
            if (slots[s].ev_end) cudaEventDestroy(slots[s].ev_end);
            if (slots[s].stream) cudaStreamDestroy(slots[s].stream);
        }
        if (ev_pg_start) cudaEventDestroy(ev_pg_start);
        if (ev_pg_end) cudaEventDestroy(ev_pg_end);
    }

    template<int C, int MulMode>
    bool run_groups_legacy(Slot& sl, size_t n, const std::function<bool()>& stop) {
        const unsigned blocks = unsigned((n + 127) / 128);
        for (auto [offset, size] : groups) {
            if (stop()) return false;
            initialize_group<C><<<blocks, 128, 0, sl.stream>>>(sl.d_contexts.p, n, size, sl.d_accum.p);
            check(cudaGetLastError(), "initialize product group");
            for (uint32_t begin = 0; begin < size;) {
                if (stop()) return false;
                const uint32_t end = uint32_t(std::min<uint64_t>(size, uint64_t(begin) + tile));
                product_tile<C, MulMode><<<blocks, 128, 0, sl.stream>>>(
                    sl.d_contexts.p, n, d_chunks.p + offset, begin, end, size, sl.d_accum.p);
                check(cudaGetLastError(), "CUDA product tile");
                begin = end;
            }
            finish_group<C><<<blocks, 128, 0, sl.stream>>>(sl.d_contexts.p, n, sl.d_accum.p, sl.d_totals.p);
            check(cudaGetLastError(), "reduce product group");
        }
        return !stop();
    }

    template<int C, bool FilterHits>
    bool launch_rh_on_device_primes(Slot& sl, const u64* d_p, size_t n, bool use_tier0,
                                    const std::function<bool()>& stop) {
        constexpr unsigned BD = GFP_OPT_BLOCK_DIM;
        const unsigned blocks = unsigned((n + BD - 1) / BD);
        if (rh_fused) {
            if (stop()) return false;
            if (rh_fits_const) ensure_const_uploaded(sl.stream);
            if (use_tier0) {
                if (rh_fits_const) {
                    rh_fused_tier0_kernel<C, true, FilterHits><<<blocks, BD, 0, sl.stream>>>(
                        d_p, n, d_chunks.p, d_metas.p, uint32_t(h_metas.size()), deferred_e32,
                        sl.d_totals.p, mask_low, mask_high, d_mask.p,
                        sl.d_hits.p, HIT_BUFFER_CAP, sl.d_hit_meta.p, sl.d_hit_meta.p + 1);
                } else {
                    rh_fused_tier0_kernel<C, false, FilterHits><<<blocks, BD, 0, sl.stream>>>(
                        d_p, n, d_chunks.p, d_metas.p, uint32_t(h_metas.size()), deferred_e32,
                        sl.d_totals.p, mask_low, mask_high, d_mask.p,
                        sl.d_hits.p, HIT_BUFFER_CAP, sl.d_hit_meta.p, sl.d_hit_meta.p + 1);
                }
                check(cudaGetLastError(), "rh_fused_tier0_kernel");
            } else {
                if (rh_fits_const) {
                    rh_fused_tier1_kernel<C, true, FilterHits><<<blocks, BD, 0, sl.stream>>>(
                        d_p, n, d_chunks.p, d_metas.p, uint32_t(h_metas.size()), deferred_e64,
                        sl.d_totals.p, mask_low, mask_high, d_mask.p,
                        sl.d_hits.p, HIT_BUFFER_CAP, sl.d_hit_meta.p, sl.d_hit_meta.p + 1);
                } else {
                    rh_fused_tier1_kernel<C, false, FilterHits><<<blocks, BD, 0, sl.stream>>>(
                        d_p, n, d_chunks.p, d_metas.p, uint32_t(h_metas.size()), deferred_e64,
                        sl.d_totals.p, mask_low, mask_high, d_mask.p,
                        sl.d_hits.p, HIT_BUFFER_CAP, sl.d_hit_meta.p, sl.d_hit_meta.p + 1);
                }
                check(cudaGetLastError(), "rh_fused_tier1_kernel");
            }
            return !stop();
        }
        sl.d_ninv32.reserve(n);
        sl.d_contexts.reserve(n);
        sl.d_accum.reserve(n * C);
        sl.d_run_S.reserve(n);
        sl.d_run_A.reserve(n);
        sl.d_totals.reserve(n);
        rh_initialize_soa<<<blocks, BD, 0, sl.stream>>>(
            d_p, n, sl.d_ninv32.p, sl.d_contexts.p, sl.d_totals.p, sl.d_run_S.p, sl.d_run_A.p);
        check(cudaGetLastError(), "rh_initialize_soa");
        const uint32_t tile_sl = std::max<uint32_t>(1u, tile / uint32_t(C));
        for (const auto& gm : h_metas) {
            if (stop()) return false;
            if (gm.seg_len > 0u) {
                const bool use_c = (gm.chains == uint32_t(C));
                for (uint32_t begin = 0u; begin < gm.seg_len;) {
                    if (stop()) return false;
                    const uint32_t end = uint32_t(std::min<uint64_t>(gm.seg_len, uint64_t(begin) + tile_sl));
                    if (use_c) {
                        rh_tile_kernel<C><<<blocks, BD, 0, sl.stream>>>(
                            d_p, sl.d_ninv32.p, n, d_chunks.p + gm.offset, begin, end, begin == 0u, sl.d_accum.p);
                    } else {
                        rh_tile_kernel<1><<<blocks, BD, 0, sl.stream>>>(
                            d_p, sl.d_ninv32.p, n, d_chunks.p + gm.offset, begin, end, begin == 0u, sl.d_accum.p);
                    }
                    check(cudaGetLastError(), "rh_tile_kernel");
                    begin = end;
                }
                if (use_c) {
                    rh_finish_group_kernel<C><<<blocks, BD, 0, sl.stream>>>(
                        sl.d_contexts.p, n, gm.seg_len, gm.kind, sl.d_accum.p, sl.d_totals.p, sl.d_run_S.p, sl.d_run_A.p);
                } else {
                    rh_finish_group_kernel<1><<<blocks, BD, 0, sl.stream>>>(
                        sl.d_contexts.p, n, gm.seg_len, gm.kind, sl.d_accum.p, sl.d_totals.p, sl.d_run_S.p, sl.d_run_A.p);
                }
                check(cudaGetLastError(), "rh_finish_group_kernel");
            } else {
                rh_finish_group_kernel<1><<<blocks, BD, 0, sl.stream>>>(
                    sl.d_contexts.p, n, 0u, gm.kind, sl.d_accum.p, sl.d_totals.p, sl.d_run_S.p, sl.d_run_A.p);
                check(cudaGetLastError(), "rh_finish_group_kernel_empty");
            }
        }
        rh_finalize_decode_kernel<FilterHits><<<blocks, BD, 0, sl.stream>>>(
            sl.d_contexts.p, n, rh_has_mult, deferred_e64, sl.d_run_A.p, sl.d_totals.p,
            mask_low, mask_high, d_mask.p, sl.d_hits.p, HIT_BUFFER_CAP,
            sl.d_hit_meta.p, sl.d_hit_meta.p + 1);
        check(cudaGetLastError(), "rh_finalize_decode_kernel");
        return !stop();
    }

    template<bool FilterHits>
    bool dispatch_rh(Slot& sl, const u64* d_p, size_t n, bool use_tier0, const std::function<bool()>& stop) {
        switch (chains) {
            case 1: return launch_rh_on_device_primes<1, FilterHits>(sl, d_p, n, use_tier0, stop);
            case 2: return launch_rh_on_device_primes<2, FilterHits>(sl, d_p, n, use_tier0, stop);
            case 4: return launch_rh_on_device_primes<4, FilterHits>(sl, d_p, n, use_tier0, stop);
            case 8: return launch_rh_on_device_primes<8, FilterHits>(sl, d_p, n, use_tier0, stop);
        }
        return false;
    }

    void upload_mask(const std::vector<uint8_t>& mask, uint32_t low, uint32_t high) {
        d_mask.reserve(std::max<size_t>(1, mask.size()));
        if (!mask.empty())
            check(cudaMemcpyAsync(d_mask.p, mask.data(), mask.size(), cudaMemcpyHostToDevice, slots[0].stream),
                  "upload divisor mask");
        check(cudaStreamSynchronize(slots[0].stream), "sync divisor mask");
        mask_low = low;
        mask_high = high;
        mask_ready = true;
    }

    u64* acquire_pinned_primes(size_t slot_idx, size_t count) {
        Slot& sl = slots[slot_idx % NUM_SLOTS];
        if (sl.in_flight) throw std::runtime_error("CUDA slot already in flight");
        sl.h_primes.reserve(std::max<size_t>(1, count));
        return sl.h_primes.p;
    }

    bool submit_hits(size_t slot_idx, size_t n, const std::function<bool()>& stop) {
        if (!mask_ready || !use_rh) throw std::runtime_error("on-GPU hit filtering requires RH plan + uploaded mask");
        Slot& sl = slots[slot_idx % NUM_SLOTS];
        if (sl.in_flight) throw std::runtime_error("CUDA slot already in flight");
        if (!n) return true;
        if (n > 1048576) throw std::runtime_error("CUDA batch exceeds 1048576 primes");
        // Validate boundary (monotone ordered batches only need endpoints + spot check? Keep O(1) endpoint + parity!)
        const u64 p_first = sl.h_primes.p[0], p_last = sl.h_primes.p[n - 1];
        if (p_first < 3 || p_last > max_modulus || !(p_first & 1) || !(p_last & 1))
            throw std::runtime_error("CUDA requires odd modulus 3..2^62-1");
        const bool use_tier0 = (GFP_OPT_TIER32 != 0) && (p_last <= UINT32_MAX);
        sl.d_primes.reserve(n);
        check(cudaMemcpyAsync(sl.d_primes.p, sl.h_primes.p, n * sizeof(u64), cudaMemcpyHostToDevice, sl.stream),
              "upload sieve primes");
        check(cudaMemsetAsync(sl.d_hit_meta.p, 0, 2 * sizeof(uint32_t), sl.stream), "reset hit counters");
        check(cudaEventRecord(sl.ev_start, sl.stream), "start CUDA timing");
        if (!dispatch_rh<true>(sl, sl.d_primes.p, n, use_tier0, stop)) {
            check(cudaStreamSynchronize(sl.stream), "discard interrupted CUDA batch");
            return false;
        }
        check(cudaEventRecord(sl.ev_end, sl.stream), "finish CUDA timing");
        check(cudaMemcpyAsync(sl.h_hit_meta.p, sl.d_hit_meta.p, 2 * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, sl.stream), "download hit count");
        sl.active_count = n;
        sl.active_last_prime = p_last;
        sl.in_flight = true;
        return true;
    }

    bool retire_hits(size_t slot_idx, std::vector<GpuHit>& hits, u64& last_prime,
                     bool& overflowed, const std::function<bool()>& /*stop*/) {
        Slot& sl = slots[slot_idx % NUM_SLOTS];
        if (!sl.in_flight) { hits.clear(); overflowed = false; return true; }
        check(cudaStreamSynchronize(sl.stream), "retire CUDA hit batch");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, sl.ev_start, sl.ev_end), "read CUDA hit timing");
        elapsed += ms / 1000.0;
        const uint32_t cnt = sl.h_hit_meta.p[0];
        overflowed = (sl.h_hit_meta.p[1] != 0u) || (cnt > HIT_BUFFER_CAP);
        hits.clear();
        if (!overflowed && cnt > 0u) {
            check(cudaMemcpyAsync(sl.h_hits.p, sl.d_hits.p, cnt * sizeof(GpuHit),
                                  cudaMemcpyDeviceToHost, sl.stream), "download GPU hits");
            check(cudaStreamSynchronize(sl.stream), "sync GPU hits");
            hits.assign(sl.h_hits.p, sl.h_hits.p + cnt);
        }
        last_prime = sl.active_last_prime;
        sl.in_flight = false;
        sl.active_count = 0;
        return true;
    }

    // Generate odd primes in [range_lo, range_hi] (odd, >= 3, <= 2^62-1) into d_bpsw_primes; returns count on device!
    bool generate_primes_to_device(u64 range_lo, u64 range_hi, uint32_t& out_dev_count,
                                   std::vector<u64>& tiny_le11, const std::function<bool()>& stop) {
        ensure_bpsw_init();
        tiny_le11.clear();
        out_dev_count = 0;
        if (range_lo > range_hi) return true;
        if (range_hi > max_modulus) throw std::runtime_error("GPU BPSW range exceeds 2^62-1");
        static constexpr u64 tiny_p[4] = {3ULL, 5ULL, 7ULL, 11ULL};
        for (u64 q : tiny_p) if (q >= range_lo && q <= range_hi) tiny_le11.push_back(q);
        u64 lo = std::max<u64>(range_lo, 13ULL);
        if ((lo & 1ULL) == 0ULL) ++lo;
        u64 hi = range_hi;
        if ((hi & 1ULL) == 0ULL) --hi;
        if (lo > hi) return true;
        if (stop()) return false;

        const u64 num_odds = ((hi - lo) >> 1) + 1ULL;
        const uint32_t num_tiles = static_cast<uint32_t>((num_odds + GPU_STAGE0_TILE_ODDS - 1ULL) / GPU_STAGE0_TILE_ODDS);
        // After 13..8191 wheel+small-prime sieve, ~12.3% of odd numbers survive; reserve 22% + 65536 safety
        const uint32_t s0_cap = static_cast<uint32_t>(std::min<u64>(num_odds + 1024ULL, num_odds / 4ULL + 131072ULL));
        const uint32_t p_cap = s0_cap;
        if (d_bpsw_s0.capacity < s0_cap) {
            const size_t grow_cap = static_cast<size_t>(s0_cap) + static_cast<size_t>(s0_cap) / 4u + 262144u;
            d_bpsw_s0.reserve(grow_cap);
            d_bpsw_d5.reserve(grow_cap);
            d_bpsw_gen.reserve(grow_cap);
            d_bpsw_primes.reserve(grow_cap);
        }

        cudaStream_t st = slots[0].stream;
        check(cudaMemsetAsync(d_bpsw_cnts.p, 0, 4 * sizeof(uint32_t), st), "clear BPSW cnts");
        check(cudaEventRecord(ev_pg_start, st), "BPSW start");
        bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256, 0, st>>>(
            lo, hi, num_tiles, d_wheel1155.p, d_small_primes.p, num_small_primes,
            d_bpsw_s0.p, d_bpsw_cnts.p, s0_cap);
        check(cudaGetLastError(), "bpsw_stage0_wheel_sieve_kernel");
        const unsigned grid_p = static_cast<unsigned>(sm_cnt) * 16u;
        bpsw_stage1_sprp2_kernel<<<grid_p, 256, 0, st>>>(
            d_bpsw_s0.p, d_bpsw_cnts.p, s0_cap,
            d_bpsw_d5.p, d_bpsw_cnts.p + 1, d_bpsw_gen.p, d_bpsw_cnts.p + 2, p_cap);
        check(cudaGetLastError(), "bpsw_stage1_sprp2_kernel");
        bpsw_stage2_d5_kernel<<<grid_p, 256, 0, st>>>(
            d_bpsw_d5.p, d_bpsw_cnts.p + 1, p_cap, d_bpsw_primes.p, d_bpsw_cnts.p + 3, p_cap);
        check(cudaGetLastError(), "bpsw_stage2_d5_kernel");
        bpsw_stage2_gen_kernel<<<grid_p, 256, 0, st>>>(
            d_bpsw_gen.p, d_bpsw_cnts.p + 2, p_cap, d_bpsw_primes.p, d_bpsw_cnts.p + 3, p_cap);
        check(cudaGetLastError(), "bpsw_stage2_gen_kernel");
        check(cudaEventRecord(ev_pg_end, st), "BPSW end");
        check(cudaMemcpyAsync(h_bpsw_cnts.p, d_bpsw_cnts.p, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
              "read BPSW cnts");
        check(cudaStreamSynchronize(st), "sync BPSW pipeline");
        float pg_ms = 0.0f;
        check(cudaEventElapsedTime(&pg_ms, ev_pg_start, ev_pg_end), "BPSW time");
        gpu_pg_elapsed += pg_ms / 1000.0;
        if (h_bpsw_cnts.p[0] > s0_cap || h_bpsw_cnts.p[1] > p_cap || h_bpsw_cnts.p[2] > p_cap || h_bpsw_cnts.p[3] > p_cap)
            throw std::runtime_error("GPU BPSW candidate/prime buffer overflow");
        out_dev_count = h_bpsw_cnts.p[3];
        return !stop();
    }

    bool sieve_gpu_range(u64 range_lo, u64 range_hi, std::vector<GpuHit>& hits, u64& primes_tested,
                         bool& overflowed, const std::function<bool()>& stop) {
        hits.clear();
        primes_tested = 0;
        overflowed = false;
        if (!mask_ready || !use_rh) throw std::runtime_error("sieve_gpu_range requires RH plan + uploaded mask");
        uint32_t dev_n = 0;
        std::vector<u64> tiny;
        if (!generate_primes_to_device(range_lo, range_hi, dev_n, tiny, stop)) return false;

        // Handle tiny primes {3,5,7,11} if present via standard remainders()
        if (!tiny.empty()) {
            std::vector<u64> rems;
            if (!calculate(tiny, rems, stop)) return false;
            for (size_t i = 0; i < tiny.size(); ++i) {
                const u64 p = tiny[i], minus = rems[i], plus = minus ? (p - minus) : 0ULL;
                if (minus >= mask_low && minus <= mask_high) hits.push_back({uint32_t(minus), -1, p});
                if (plus >= mask_low && plus <= mask_high) hits.push_back({uint32_t(plus), 1, p});
            }
            primes_tested += tiny.size();
        }
        if (dev_n == 0u) return true;

        Slot& sl = slots[0];
        const bool use_tier0 = (GFP_OPT_TIER32 != 0) && (range_hi <= UINT32_MAX);
        check(cudaMemsetAsync(sl.d_hit_meta.p, 0, 2 * sizeof(uint32_t), sl.stream), "reset GPU range hits");
        check(cudaEventRecord(sl.ev_start, sl.stream), "start GPU range RH");
        if (!dispatch_rh<true>(sl, d_bpsw_primes.p, dev_n, use_tier0, stop)) {
            check(cudaStreamSynchronize(sl.stream), "discard interrupted GPU range");
            return false;
        }
        check(cudaEventRecord(sl.ev_end, sl.stream), "end GPU range RH");
        check(cudaMemcpyAsync(sl.h_hit_meta.p, sl.d_hit_meta.p, 2 * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, sl.stream), "read GPU range hit count");
        check(cudaStreamSynchronize(sl.stream), "sync GPU range RH");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, sl.ev_start, sl.ev_end), "read GPU range RH time");
        elapsed += ms / 1000.0;
        const uint32_t cnt = sl.h_hit_meta.p[0];
        overflowed = (sl.h_hit_meta.p[1] != 0u) || (cnt > HIT_BUFFER_CAP);
        if (!overflowed && cnt > 0u) {
            check(cudaMemcpyAsync(sl.h_hits.p, sl.d_hits.p, cnt * sizeof(GpuHit),
                                  cudaMemcpyDeviceToHost, sl.stream), "download GPU range hits");
            check(cudaStreamSynchronize(sl.stream), "sync GPU range hits");
            hits.insert(hits.end(), sl.h_hits.p, sl.h_hits.p + cnt);
        }
        // Sort hits deterministically (factor, sign, divisor) so -1 precedes +1 identically to baseline!
        std::sort(hits.begin(), hits.end(), [](const GpuHit& a, const GpuHit& b) {
            if (a.factor != b.factor) return a.factor < b.factor;
            if (a.sign != b.sign) return a.sign < b.sign;
            return a.divisor < b.divisor;
        });
        primes_tested += dev_n;
        return true;
    }

    bool generate_gpu_primes(u64 range_lo, u64 range_hi, std::vector<u64>& out,
                             const std::function<bool()>& stop) {
        out.clear();
        uint32_t dev_n = 0;
        std::vector<u64> tiny;
        if (!generate_primes_to_device(range_lo, range_hi, dev_n, tiny, stop)) return false;
        out.insert(out.end(), tiny.begin(), tiny.end());
        if (dev_n > 0u) {
            const size_t base = out.size();
            out.resize(base + dev_n);
            check(cudaMemcpyAsync(out.data() + base, d_bpsw_primes.p, dev_n * sizeof(u64),
                                  cudaMemcpyDeviceToHost, slots[0].stream), "download GPU primes");
            check(cudaStreamSynchronize(slots[0].stream), "sync GPU primes");
        }
        std::sort(out.begin(), out.end());
        return true;
    }

    bool calculate(const std::vector<u64>& input, std::vector<u64>& output,
                   const std::function<bool()>& stop) {
        const size_t n = input.size();
        if (!n) { output.clear(); return true; }
        if (n > 1048576) throw std::runtime_error("CUDA batch exceeds 1048576 primes");
        u64 max_p = 0;
        for (u64 p : input) {
            if (p < 3 || p > max_modulus || !(p & 1)) throw std::runtime_error("CUDA requires odd modulus 3..2^62-1");
            if (p > max_p) max_p = p;
        }
        Slot& sl = slots[0];
        sl.h_primes.reserve(n);
        sl.h_totals.reserve(n);
        sl.d_primes.reserve(n);
        sl.d_totals.reserve(n);
        std::memcpy(sl.h_primes.p, input.data(), n * sizeof(u64));
        check(cudaMemcpyAsync(sl.d_primes.p, sl.h_primes.p, n * sizeof(u64), cudaMemcpyHostToDevice, sl.stream),
              "upload sieve primes");
        check(cudaEventRecord(sl.ev_start, sl.stream), "start CUDA timing");
        bool complete = false;
        if (use_rh) {
            const bool use_tier0 = (GFP_OPT_TIER32 != 0) && (max_p <= UINT32_MAX);
            complete = dispatch_rh<false>(sl, sl.d_primes.p, n, use_tier0, stop);
        } else {
            sl.d_contexts.reserve(n);
            sl.d_accum.reserve(n * chains);
            initialize<<<unsigned((n + 127) / 128), 128, 0, sl.stream>>>(sl.d_primes.p, n, sl.d_contexts.p, sl.d_totals.p);
            check(cudaGetLastError(), "initialize modular contexts");
            const int mul_mode = !all_chunks_lt62 ? 2 : 0;
            auto dispatch_mode = [&](auto c_tag) -> bool {
                constexpr int C = decltype(c_tag)::value;
                return (mul_mode == 2) ? run_groups_legacy<C, 2>(sl, n, stop)
                                       : run_groups_legacy<C, 0>(sl, n, stop);
            };
            switch (chains) {
                case 1: complete = dispatch_mode(std::integral_constant<int, 1>{}); break;
                case 2: complete = dispatch_mode(std::integral_constant<int, 2>{}); break;
                case 4: complete = dispatch_mode(std::integral_constant<int, 4>{}); break;
                case 8: complete = dispatch_mode(std::integral_constant<int, 8>{}); break;
            }
            if (complete) {
                decode<<<unsigned((n + 127) / 128), 128, 0, sl.stream>>>(sl.d_contexts.p, n, sl.d_totals.p);
                check(cudaGetLastError(), "decode modular residues");
            }
        }
        if (!complete) { check(cudaStreamSynchronize(sl.stream), "discard interrupted CUDA batch"); output.clear(); return false; }
        check(cudaEventRecord(sl.ev_end, sl.stream), "finish CUDA timing");
        check(cudaMemcpyAsync(sl.h_totals.p, sl.d_totals.p, n * sizeof(u64), cudaMemcpyDeviceToHost, sl.stream),
              "download modular residues");
        check(cudaStreamSynchronize(sl.stream), "complete CUDA batch");
        output.assign(sl.h_totals.p, sl.h_totals.p + n);
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, sl.ev_start, sl.ev_end), "read CUDA timing");
        elapsed += ms / 1000.0;
        return true;
    }
};

Backend::Backend(const Groups& groups, int device, int chains, uint32_t tile)
    : impl_(std::make_unique<Impl>(groups, device, chains, tile)) {}
Backend::Backend(const ReverseHornerPlan& plan, int device, int chains, uint32_t tile)
    : impl_(std::make_unique<Impl>(plan, device, chains, tile)) {}
Backend::~Backend() = default;
bool Backend::remainders(const std::vector<u64>& p, std::vector<u64>& r, const std::function<bool()>& stop) {
    return impl_->calculate(p, r, stop);
}
void Backend::upload_mask(const std::vector<uint8_t>& mask, uint32_t low, uint32_t high) {
    impl_->upload_mask(mask, low, high);
}
size_t Backend::pipeline_slots() const { return Impl::NUM_SLOTS; }
uint64_t* Backend::acquire_pinned_primes(size_t slot, size_t count) { return impl_->acquire_pinned_primes(slot, count); }
bool Backend::submit_hits(size_t slot, size_t count, const std::function<bool()>& stop) {
    return impl_->submit_hits(slot, count, stop);
}
bool Backend::retire_hits(size_t slot, std::vector<GpuHit>& hits, uint64_t& last_prime,
                          bool& overflowed, const std::function<bool()>& stop) {
    return impl_->retire_hits(slot, hits, last_prime, overflowed, stop);
}
bool Backend::sieve_gpu_range(uint64_t range_lo, uint64_t range_hi, std::vector<GpuHit>& hits,
                              uint64_t& primes_tested, bool& overflowed, const std::function<bool()>& stop) {
    return impl_->sieve_gpu_range(range_lo, range_hi, hits, primes_tested, overflowed, stop);
}
bool Backend::generate_gpu_primes(uint64_t range_lo, uint64_t range_hi, std::vector<uint64_t>& out,
                                  const std::function<bool()>& stop) {
    return impl_->generate_gpu_primes(range_lo, range_hi, out, stop);
}
double Backend::stream_seconds() const { return impl_->elapsed; }
double Backend::gpu_primegen_seconds() const { return impl_->gpu_pg_elapsed; }
int Backend::sm_count() const { return impl_->sm_cnt; }
std::string Backend::tuning_identity() const { return impl_->identity; }
void Backend::reset_timing() { impl_->elapsed = 0.0; impl_->gpu_pg_elapsed = 0.0; }

// =============================================================================
// Comprehensive CUDA Selftest (Tier 0 & Tier 1, Fused & Tiled, Hit Filter, BPSW)
// =============================================================================
static bool host_is_prime_det(u64 n) {
    if (n < 2) return false;
    static constexpr uint32_t sp[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (uint32_t p : sp) { if (n == p) return true; if (n % p == 0) return false; }
    using boost::multiprecision::uint128_t;
    auto mulm = [](u64 a, u64 b, u64 m) -> u64 { return static_cast<u64>((uint128_t(a) * b) % m); };
    auto powm = [&](u64 a, u64 e, u64 m) -> u64 {
        u64 r = 1 % m; a %= m;
        while (e) { if (e & 1) r = mulm(r, a, m); e >>= 1; if (e) a = mulm(a, a, m); }
        return r;
    };
    u64 d = n - 1; unsigned s = 0; while ((d & 1) == 0) { d >>= 1; ++s; }
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powm(a % n, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (unsigned r = 1; r < s; ++r) { x = mulm(x, x, n); if (x == n - 1) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}

int selftest() {
    using boost::multiprecision::uint128_t;
    using boost::multiprecision::cpp_int;
    u64 random = 0xf3a85c1e2d640b79ULL;
    auto next = [&]() { random ^= random << 13; random ^= random >> 7; random ^= random << 17; return random; };

    std::vector<u64> moduli_t0 = {3, 5, 7, 17, 31, 65537, 4294967291ULL, 4294967295ULL};
    for (int i = 0; i < 20; ++i) moduli_t0.push_back((next() & 0xFFFFFFFFULL) | 3ULL);
    std::vector<u64> moduli_t1 = {4294967311ULL, (u64(1) << 44) - 17, (u64(1) << 44) + 1,
                                  (u64(1) << 61) - 1, max_modulus, max_modulus - 2};
    for (int i = 0; i < 32; ++i) moduli_t1.push_back(((next() & max_modulus) | (u64(1) << 33)) | 3ULL);
    std::vector<u64> moduli_all = moduli_t0;
    moduli_all.insert(moduli_all.end(), moduli_t1.begin(), moduli_t1.end());
    size_t comparisons = 0;

    // 1. Legacy MulMode 0/2 tests
    for (int mode_pass = 0; mode_pass < 2; ++mode_pass) {
        const u64 wmask = (mode_pass == 0) ? ((u64(1) << 62) - 1) : UINT64_MAX;
        for (unsigned length : {0u, 1u, 2u, 7u, 31u, 1025u}) {
            Groups groups(3);
            for (unsigned i = 0; i < length; ++i) {
                u64 w = (mode_pass == 1 && i == 0) ? UINT64_MAX : (mode_pass == 1 && i == 1) ? (u64(1) << 63) : (next() & wmask);
                if (w == 0) w = 1;
                groups[0].push_back(w);
            }
            groups[1] = {UINT64_MAX & wmask, ((u64(1) << 61) - 1) & wmask, 3};
            std::vector<u64> expected;
            for (u64 p : moduli_all) {
                u64 value = 1;
                for (const auto& group : groups) {
                    value = uint64_t(uint128_t(value) * value % p);
                    for (u64 word : group) value = uint64_t(uint128_t(value) * word % p);
                }
                expected.push_back(value);
            }
            for (int chains : {1, 2, 4, 8}) {
                Backend engine(groups, 0, chains, 256); std::vector<u64> actual;
                if (!engine.remainders(moduli_all, actual, [] { return false; }) || actual != expected)
                    throw std::runtime_error("CUDA legacy MulMode selftest failed");
                comparisons += actual.size();
            }
        }
    }

    // 2. Deferred-R Reverse-Horner tests: Tier 0 ONLY, Tier 1 ONLY, Mixed, Fused (<=65536) & Tiled (>65536) + Hit Filter!
    auto limbs_to_cpp = [](const std::vector<u64>& v) -> cpp_int {
        if (v.empty()) return cpp_int(1);
        cpp_int x = 0;
        boost::multiprecision::import_bits(x, v.begin(), v.end(), 64, false);
        return x;
    };
    for (unsigned length : {0u, 1u, 3u, 17u, 129u, 9000u}) {
        ReverseHornerPlan plan;
        plan.binary_groups.resize(3);
        for (unsigned i = 0; i < length; ++i)
            plan.binary_groups[0].push_back(i == 0 ? UINT64_MAX : (i == 1 ? (u64(1) << 63) : next()));
        plan.binary_groups[1] = {UINT64_MAX, 0x8000000000000000ULL, 0ULL, 3ULL};
        plan.mult_groups = {{UINT64_MAX, 5ULL}, {}, {next(), next(), UINT64_MAX}};
        cpp_int exact_total = 1;
        for (const auto& g : plan.binary_groups) {
            exact_total *= exact_total;
            if (!g.empty()) exact_total *= limbs_to_cpp(g);
        }
        cpp_int S = 1, A = 1;
        for (const auto& g : plan.mult_groups) {
            if (!g.empty()) S *= limbs_to_cpp(g);
            A *= S;
        }
        exact_total *= A;

        for (int tier_case = 0; tier_case < 2; ++tier_case) {
            const auto& mods = (tier_case == 0) ? moduli_t0 : moduli_all;
            std::vector<u64> expected;
            for (u64 p : mods) expected.push_back(uint64_t(exact_total % p));
            for (int chains : {1, 2, 4, 8}) {
                Backend engine(plan, 0, chains, 256); std::vector<u64> actual;
                if (!engine.remainders(mods, actual, [] { return false; }) || actual != expected)
                    throw std::runtime_error("CUDA Reverse-Horner v2 selftest failed at length=" + std::to_string(length));
                comparisons += actual.size();
                if (engine.remainders(mods, actual, [] { return true; }))
                    throw std::runtime_error("CUDA Reverse-Horner cancellation selftest failed");
            }
        }
    }

    // 3. Test On-GPU Hit Filter + 2-stream async submit/retire + GPU BPSW Prime Generator exactness!
    {
        ReverseHornerPlan plan;
        plan.binary_groups = {{120ULL}}; // 5! = 120
        Backend engine(plan, 0, 4, 256);
        std::vector<uint8_t> mask(256, 3u);
        engine.upload_mask(mask, 2u, 200u);
        std::vector<u64> test_p = {7, 11, 13, 17, 19, 23, 29, 31, 101, 103, 127, 4294967291ULL, 4294967311ULL};
        u64* dst = engine.acquire_pinned_primes(0, test_p.size());
        std::memcpy(dst, test_p.data(), test_p.size() * sizeof(u64));
        if (!engine.submit_hits(0, test_p.size(), [] { return false; }))
            throw std::runtime_error("submit_hits failed");
        std::vector<GpuHit> hits;
        u64 last_p = 0; bool ovf = false;
        engine.retire_hits(0, hits, last_p, ovf, [] { return false; });
        if (ovf || last_p != test_p.back()) throw std::runtime_error("retire_hits metadata mismatch");
        std::vector<GpuHit> want;
        for (u64 p : test_p) {
            u64 m = 120ULL % p, pl = m ? (p - m) : 0ULL;
            if (m >= 2 && m <= 200) want.push_back({uint32_t(m), -1, p});
            if (pl >= 2 && pl <= 200) want.push_back({uint32_t(pl), 1, p});
        }
        auto cmp = [](const GpuHit& a, const GpuHit& b) {
            return std::tie(a.factor, a.divisor, a.sign) < std::tie(b.factor, b.divisor, b.sign);
        };
        std::sort(hits.begin(), hits.end(), cmp);
        std::sort(want.begin(), want.end(), cmp);
        if (hits.size() != want.size()) throw std::runtime_error("on-GPU hit filter count mismatch");
        for (size_t i = 0; i < hits.size(); ++i)
            if (hits[i].factor != want[i].factor || hits[i].divisor != want[i].divisor || hits[i].sign != want[i].sign)
                throw std::runtime_error("on-GPU hit filter entry mismatch");
        comparisons += hits.size();

        // GPU BPSW prime generator verification across small, 2^32 boundary, 10^14, and near 2^62!
        const std::vector<std::pair<u64, u64>> ranges = {
            {3ULL, 50000ULL},
            {4294950000ULL, 4294980000ULL},
            {100000000000000ULL, 100000000040000ULL},
            {max_modulus - 40000ULL, max_modulus}
        };
        for (auto [lo, hi] : ranges) {
            std::vector<u64> got, exp_p;
            if (!engine.generate_gpu_primes(lo, hi, got, [] { return false; }))
                throw std::runtime_error("GPU BPSW selftest interrupted");
            u64 x = (lo < 3) ? 3 : (lo | 1ULL);
            for (; x <= hi; x += 2ULL) if (host_is_prime_det(x)) exp_p.push_back(x);
            if (got != exp_p)
                throw std::runtime_error("GPU BPSW prime set mismatch on [" + std::to_string(lo) + "," + std::to_string(hi) + "]");
            comparisons += got.size();
        }
    }

    std::cout << "CUDA_SELFTEST_PASS comparisons=" << comparisons
              << " (Deferred-R RH Tier0/Tier1 fused/tiled + on-GPU hit filter + GPU BPSW 3..2^62-1)\n";
    return 0;
}
} // namespace gfpdiv_cuda
