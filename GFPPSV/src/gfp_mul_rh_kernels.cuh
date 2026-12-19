// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed GFPPSV --op mul CUDA Engine v2:
//  - Exact-Multiplicity Deferred-R^{C_tot} Reverse-Horner (Tier 0: 32b PTX REDC, Tier 1: 64b PTX REDC)
//  - Multi-bit Stein Binary-XGCD modular inverse (0 CALL, 0 MUFU, ~3.1x faster than Fermat p-2)
//  - Zero-div __umul64hi d_term_equals_prime, FastP specialization, read-before-atomicAnd bitmap guard
//  - Integrated Deterministic 64-bit GPU BPSW prime generator in VRAM (0 H2D, 0 CPU wait!)
#pragma once
#include "gfp_bpsw_gpu.cuh"
#include "gfp_fast_mul_cpu.hpp"
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#if defined(GFPDIVSV_USE_GMP) || defined(GFPPSV_USE_GMP)
#include <boost/multiprecision/gmp.hpp>
#define GFPMUL_HAS_GMP 1
#else
#define GFPMUL_HAS_GMP 0
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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
#ifndef GFP_OPT_MUL_BLOCK_DIM
#define GFP_OPT_MUL_BLOCK_DIM 128
#endif

namespace gfp_mul_rh {
using namespace gfp_gpu;
using u64 = uint64_t;
constexpr uint32_t MUL_CONST_LIMB_CAP = 7424u;
constexpr uint32_t MUL_CONST_META_CAP = 256u;
constexpr u64 MUL_SIGN_BIT = UINT64_C(1) << 63;

struct MulRhGroupMeta {
    uint32_t offset;
    uint32_t seg_len;
    uint32_t chains;
    uint32_t kind; // 0 = binary square-mul, 1 = exact-multiplicity prefix (S *= M, A *= S)
};

static __constant__ u64 c_mul_limbs[MUL_CONST_LIMB_CAP];
static __constant__ MulRhGroupMeta c_mul_metas[MUL_CONST_META_CAP];

struct MulRhPlanHost {
    std::vector<u64> all_limbs;
    std::vector<MulRhGroupMeta> metas;
    u64 deferred_e64 = 0;
    u64 deferred_e32 = 0;
    int chains = 4;
    size_t total_raw_limbs = 0;
    size_t chosen_vmax = 0;
    bool fits_const = false;
    bool has_mult = false;
};

#if GFPMUL_HAS_GMP
using MulInt = boost::multiprecision::mpz_int;
#else
using MulInt = boost::multiprecision::cpp_int;
#endif

inline MulInt mul_int_fast(const MulInt& a, const MulInt& b) {
#if GFPMUL_HAS_GMP
    return a * b;
#else
    return gfp_cpu::fast_mul_cpu(a, b);
#endif
}

inline std::vector<u64> export_mul_limbs64(const MulInt& x) {
    if (x <= 1) return {};
    std::vector<u64> out;
#if GFPMUL_HAS_GMP
    size_t nw = (mpz_sizeinbase(x.backend().data(), 2) + 63) / 64;
    out.resize(nw, 0ULL);
    size_t cnt = 0;
    mpz_export(out.data(), &cnt, -1, sizeof(u64), 0, 0, x.backend().data());
    out.resize(cnt);
#else
    boost::multiprecision::export_bits(x, std::back_inserter(out), 64, false);
#endif
    return out;
}

inline MulRhPlanHost build_mul_rh_plan(bool is_factorial, uint32_t n, int chains = 4) {
    MulRhPlanHost out;
    out.chains = chains;
    std::vector<std::vector<u64>> binary_groups, mult_groups;

    if (n <= 1u) {
        binary_groups.push_back({1ULL});
    } else if (!is_factorial) {
        // Primorial n#: single exact full-64b group
        MulInt exact = 1;
#if GFPMUL_HAS_GMP
        mpz_primorial_ui(exact.backend().data(), n);
#else
        std::vector<uint8_t> comp(size_t(n) + 1, 0);
        std::vector<u64> packed;
        u64 cur = 1;
        for (uint32_t i = 2; i <= n; ++i) {
            if (!comp[i]) {
                if (u64(i) * i <= n) for (u64 j = u64(i) * i; j <= n; j += i) comp[size_t(j)] = 1;
                if (cur > UINT64_MAX / i) { packed.push_back(cur); cur = 1; }
                cur *= i;
            }
        }
        if (cur != 1) packed.push_back(cur);
        std::function<MulInt(size_t, size_t)> ptree = [&](size_t lo, size_t hi) -> MulInt {
            if (hi - lo < 16) { MulInt p = 1; for (size_t i = lo; i < hi; ++i) p *= packed[i]; return p; }
            size_t mid = lo + (hi - lo) / 2;
            return mul_int_fast(ptree(lo, mid), ptree(mid, hi));
        };
        if (!packed.empty()) exact = ptree(0, packed.size());
#endif
        binary_groups.push_back(export_mul_limbs64(exact));
    } else {
        // Factorial n!: exact-multiplicity dynamic V_opt(n) + high-valuation binary groups!
        std::vector<uint8_t> comp(size_t(n) + 1, 0);
        std::vector<uint32_t> primes;
        for (uint32_t i = 2; i <= n; ++i) {
            if (!comp[i]) {
                primes.push_back(i);
                if (u64(i) * i <= n) for (u64 j = u64(i) * i; j <= n; j += i) comp[size_t(j)] = 1;
            }
        }
        std::vector<u64> vals(primes.size());
        std::vector<double> bits(primes.size());
        for (size_t i = 0; i < primes.size(); ++i) {
            u64 v = 0;
            for (u64 q = n / primes[i]; q; q /= primes[i]) v += q;
            vals[i] = v;
            bits[i] = std::log2(double(primes[i]));
        }
        double best_cost = 1e300;
        size_t chosen_vmax = 0;
        for (size_t cand_v : {size_t(0), size_t(7), size_t(15), size_t(31), size_t(63), size_t(127)}) {
            std::vector<double> mb(cand_v + 1, 0.0), bb;
            for (size_t i = 0; i < primes.size(); ++i) {
                u64 v = vals[i];
                if (v <= cand_v) mb[v] += bits[i];
                else {
                    for (size_t b = 0; v; ++b, v >>= 1) {
                        if (v & 1) { if (bb.size() <= b) bb.resize(b + 1, 0.0); bb[b] += bits[i]; }
                    }
                }
            }
            double cost = 0.0;
            auto add_c = [&](double bsum, bool is_m) {
                u64 L = (bsum > 0.0) ? u64(std::ceil(bsum / 64.0)) : 0;
                u64 gc = (L >= u64(chains) * 4u) ? u64(chains) : 1u;
                u64 sl = L ? ((L + gc - 1) / gc) : 0;
                cost += double(sl * gc) * 6.0;
                if (gc > 1) cost += (double(gc - 1) + 1.5 * std::log2(double(std::max<u64>(2, sl)))) * 10.0;
                cost += is_m ? 16.0 : 14.0;
            };
            for (double b : bb) add_c(b, false);
            size_t tv = cand_v;
            while (tv > 0 && mb[tv] == 0.0) --tv;
            for (size_t v = tv; v >= 1; --v) add_c(mb[v], true);
            if (cost < best_cost) { best_cost = cost; chosen_vmax = cand_v; }
        }
        out.chosen_vmax = chosen_vmax;
        auto prod_tree = [&](const std::vector<u64>& factors) -> MulInt {
            if (factors.empty()) return MulInt(1);
            std::vector<u64> packed;
            u64 cur = 1;
            for (u64 f : factors) {
                if (cur > UINT64_MAX / f) { packed.push_back(cur); cur = 1; }
                cur *= f;
            }
            if (cur != 1) packed.push_back(cur);
            std::function<MulInt(size_t, size_t)> mul = [&](size_t lo, size_t hi) -> MulInt {
                if (hi - lo < 16) { MulInt p = 1; for (size_t i = lo; i < hi; ++i) p *= packed[i]; return p; }
                size_t mid = lo + (hi - lo) / 2;
                return mul_int_fast(mul(lo, mid), mul(mid, hi));
            };
            return mul(0, packed.size());
        };
        std::vector<std::vector<u64>> by_mult(chosen_vmax + 1), bin_lo_hi;
        for (size_t i = 0; i < primes.size(); ++i) {
            u64 v = vals[i];
            if (v <= chosen_vmax) by_mult[v].push_back(primes[i]);
            else {
                for (size_t b = 0; v; ++b, v >>= 1) {
                    if (v & 1) { if (bin_lo_hi.size() <= b) bin_lo_hi.resize(b + 1); bin_lo_hi[b].push_back(primes[i]); }
                }
            }
        }
        for (size_t b = bin_lo_hi.size(); b > 0; --b)
            binary_groups.push_back(export_mul_limbs64(prod_tree(bin_lo_hi[b - 1])));
        size_t tv = chosen_vmax;
        while (tv > 0 && by_mult[tv].empty()) --tv;
        for (size_t v = tv; v >= 1; --v)
            mult_groups.push_back(export_mul_limbs64(prod_tree(by_mult[v])));
    }

    auto append_group = [&](const std::vector<u64>& raw, uint32_t kind) {
        if (raw.empty()) {
            out.metas.push_back({uint32_t(out.all_limbs.size()), 0u, 1u, kind});
            return;
        }
        const uint32_t L = uint32_t(raw.size());
        out.total_raw_limbs += L;
        const uint32_t gc = (L >= uint32_t(chains) * 4u) ? uint32_t(chains) : 1u;
        const uint32_t sl = (L + gc - 1u) / gc;
        if (gc >= 2u && (out.all_limbs.size() & 1u)) out.all_limbs.push_back(0ULL);
        const size_t base = out.all_limbs.size();
        out.metas.push_back({uint32_t(base), sl, gc, kind});
        out.all_limbs.resize(base + size_t(sl) * gc, 0ULL);
        for (uint32_t k = 0; k < gc; ++k) {
            for (uint32_t step = 0; step < sl; ++step) {
                const uint32_t src_idx = k * sl + step;
                out.all_limbs[base + size_t(step) * gc + k] = (src_idx < L) ? raw[src_idx] : 0ULL;
            }
        }
    };
    for (const auto& g : binary_groups) append_group(g, 0u);
    if (!mult_groups.empty()) {
        out.has_mult = true;
        for (const auto& g : mult_groups) append_group(g, 1u);
    }
    u64 e64_b = 0, e64_S = 0, e64_A = 0, e32_b = 0, e32_S = 0, e32_A = 0;
    for (const auto& gm : out.metas) {
        if (gm.kind == 0u) {
            e64_b = e64_b * 2ULL + (gm.seg_len ? (u64(gm.seg_len) + 1ULL) : 0ULL);
            e32_b = e32_b * 2ULL + (gm.seg_len ? (u64(gm.seg_len) * 2ULL + 1ULL) : 0ULL);
        } else {
            if (gm.seg_len) { e64_S += u64(gm.seg_len) + 1ULL; e32_S += u64(gm.seg_len) * 2ULL + 1ULL; }
            e64_A += e64_S; e32_A += e32_S;
        }
    }
    out.deferred_e64 = e64_b + (out.has_mult ? e64_A : 0ULL);
    out.deferred_e32 = e32_b + (out.has_mult ? e32_A : 0ULL);
    out.fits_const = (GFP_OPT_CONST_LIMBS != 0) &&
                     (out.all_limbs.size() <= MUL_CONST_LIMB_CAP) &&
                     (out.metas.size() <= MUL_CONST_META_CAP);
    return out;
}

__device__ __forceinline__ u64 d_pow64_m(u64 x, u64 e, u64 one, u64 p, uint32_t ni32, u64 ni64) {
    u64 y = one;
    while (e) {
        if (e & 1ULL) y = d_mont_mul_62(y, x, p, ni32, ni64);
        e >>= 1;
        if (e) x = d_mont_mul_62(x, x, p, ni32, ni64);
    }
    return y;
}
__device__ __forceinline__ uint32_t d_pow32_m(uint32_t x, u64 e, uint32_t one, uint32_t p, uint32_t ni32) {
    uint32_t y = one;
    while (e) {
        if (e & 1ULL) y = d_mont32_mul(y, x, p, ni32);
        e >>= 1;
        if (e) x = d_mont32_mul(x, x, p, ni32);
    }
    return y;
}

__device__ __forceinline__ u64 d_eval_rh_tier1(
    u64 p, const u64* __restrict__ limbs, const MulRhGroupMeta* __restrict__ metas,
    uint32_t num_groups, u64 deferred_e64, uint32_t& out_ni32, u64& out_ni64, bool use_const) {
    const uint32_t n0 = static_cast<uint32_t>(p), n1 = static_cast<uint32_t>(p >> 32);
    const uint32_t ni32 = d_mont32_ninv(n0);
    const u64 ni64 = d_mont64_ninv_from32(p, ni32);
    out_ni32 = ni32; out_ni64 = ni64;
    u64 one;
    if (p <= UINT32_MAX) {
        const uint32_t p32 = static_cast<uint32_t>(p);
        const uint32_t o32 = compute_mont32_one(p32);
        one = static_cast<u64>(compute_mont32_r2(o32, p32, ni32));
    } else {
        one = compute_mont_one_gt32(p);
    }
    const u64 r2 = compute_mont64_r2(one, p, ni32, ni64);
    u64 total = one, run_S = one, run_A = one;
    bool has_mult = false;
    uint32_t prev_sl = 0u;
    u64 prev_Ps = one;

    for (uint32_t gi = 0u; gi < num_groups; ++gi) {
        const MulRhGroupMeta gm = metas[gi];
        u64 val = one;
        if (gm.seg_len > 0u) {
            const u64* base = limbs + gm.offset;
            const uint32_t sl = gm.seg_len;
            if (gm.chains == 4u) {
                u64 acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                for (uint32_t t = 0u; t < sl; ++t) {
                    const u64* row = base + static_cast<size_t>(t) * 4u;
#if GFP_OPT_VEC128
                    const ulonglong2 w01 = use_const ? *reinterpret_cast<const ulonglong2*>(row)
                                                     : __ldg(reinterpret_cast<const ulonglong2*>(row));
                    const ulonglong2 w23 = use_const ? *reinterpret_cast<const ulonglong2*>(row + 2)
                                                     : __ldg(reinterpret_cast<const ulonglong2*>(row + 2));
                    acc[0] = redc_add_u64(acc[0], w01.x, n0, n1, ni32);
                    acc[1] = redc_add_u64(acc[1], w01.y, n0, n1, ni32);
                    acc[2] = redc_add_u64(acc[2], w23.x, n0, n1, ni32);
                    acc[3] = redc_add_u64(acc[3], w23.y, n0, n1, ni32);
#else
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[k] = redc_add_u64(acc[k], use_const ? row[k] : __ldg(row + k), n0, n1, ni32);
#endif
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (acc[k] >= p) acc[k] -= p;
                u64 Ps;
                if (sl == prev_sl) Ps = prev_Ps;
                else { Ps = d_pow64_m(r2, sl, one, p, ni32, ni64); prev_sl = sl; prev_Ps = Ps; }
                val = acc[3];
                #pragma unroll
                for (int k = 2; k >= 0; --k)
                    val = d_madd(d_mont_mul_62(val, Ps, p, ni32, ni64), acc[k], p);
            } else {
                u64 acc0 = 0ULL;
                for (uint32_t t = 0u; t < sl; ++t)
                    acc0 = redc_add_u64(acc0, use_const ? base[t] : __ldg(base + t), n0, n1, ni32);
                if (acc0 >= p) acc0 -= p;
                val = acc0;
            }
        }
        if (gm.kind == 0u) {
            const u64 t2 = d_mont_mul_62(total, total, p, ni32, ni64);
            total = (gm.seg_len > 0u) ? d_mont_mul_62(t2, val, p, ni32, ni64) : t2;
        } else {
            has_mult = true;
            if (gm.seg_len > 0u) run_S = d_mont_mul_62(run_S, val, p, ni32, ni64);
            run_A = d_mont_mul_62(run_A, run_S, p, ni32, ni64);
        }
    }
    if (has_mult) total = d_mont_mul_62(total, run_A, p, ni32, ni64);
    if (deferred_e64 == 0ULL) return d_mont_red_62(total, p, ni32, ni64);
    const u64 corr = d_pow64_m(r2, deferred_e64 - 1ULL, one, p, ni32, ni64);
    return d_mont_mul_62(total, corr, p, ni32, ni64);
}

__device__ __forceinline__ uint32_t d_eval_rh_tier0(
    uint32_t p, const u64* __restrict__ limbs, const MulRhGroupMeta* __restrict__ metas,
    uint32_t num_groups, u64 deferred_e32, uint32_t& out_ni32, bool use_const) {
    const uint32_t ni32 = d_mont32_ninv(p);
    out_ni32 = ni32;
    const uint32_t one = compute_mont32_one(p);
    const uint32_t r2 = compute_mont32_r2(one, p, ni32);
    uint32_t total = one, run_S = one, run_A = one;
    bool has_mult = false;
    uint32_t prev_sl = 0u, prev_Ps = one;

    for (uint32_t gi = 0u; gi < num_groups; ++gi) {
        const MulRhGroupMeta gm = metas[gi];
        uint32_t val = one;
        if (gm.seg_len > 0u) {
            const u64* base = limbs + gm.offset;
            const uint32_t sl = gm.seg_len;
            if (gm.chains == 4u) {
                uint32_t acc[4] = {0u, 0u, 0u, 0u};
                for (uint32_t t = 0u; t < sl; ++t) {
                    const u64* row = base + static_cast<size_t>(t) * 4u;
#if GFP_OPT_VEC128
                    const ulonglong2 w01 = use_const ? *reinterpret_cast<const ulonglong2*>(row)
                                                     : __ldg(reinterpret_cast<const ulonglong2*>(row));
                    const ulonglong2 w23 = use_const ? *reinterpret_cast<const ulonglong2*>(row + 2)
                                                     : __ldg(reinterpret_cast<const ulonglong2*>(row + 2));
                    acc[0] = redc_add_u64_p32(acc[0], w01.x, p, ni32);
                    acc[1] = redc_add_u64_p32(acc[1], w01.y, p, ni32);
                    acc[2] = redc_add_u64_p32(acc[2], w23.x, p, ni32);
                    acc[3] = redc_add_u64_p32(acc[3], w23.y, p, ni32);
#else
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[k] = redc_add_u64_p32(acc[k], use_const ? row[k] : __ldg(row + k), p, ni32);
#endif
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (acc[k] >= p) acc[k] -= p;
                uint32_t Ps;
                if (sl == prev_sl) Ps = prev_Ps;
                else { Ps = d_pow32_m(r2, u64(sl) * 2ULL, one, p, ni32); prev_sl = sl; prev_Ps = Ps; }
                val = acc[3];
                #pragma unroll
                for (int k = 2; k >= 0; --k)
                    val = d_madd32(d_mont32_mul(val, Ps, p, ni32), acc[k], p);
            } else {
                uint32_t acc0 = 0u;
                for (uint32_t t = 0u; t < sl; ++t)
                    acc0 = redc_add_u64_p32(acc0, use_const ? base[t] : __ldg(base + t), p, ni32);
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
    if (deferred_e32 == 0ULL) return d_mont32_mul(total, 1u, p, ni32);
    const uint32_t corr = d_pow32_m(r2, deferred_e32 - 1ULL, one, p, ni32);
    return d_mont32_mul(total, corr, p, ni32);
}

// Zero-div exact equality check: k * B == p - c (with p, k < 2^62, B = exact_B)
__device__ __forceinline__ bool d_term_equals_prime_fast(u64 p, u64 k, int c, u64 B) {
    if (B == 0ULL) return false;
    const u64 target = (c > 0) ? (p - 1ULL) : (p + 1ULL);
    return (__umul64hi(k, B) == 0ULL) && (k * B == target);
}

__device__ __noinline__ void d_mark_residue_slow(
    u64 p, u64 residue, int c, u64 min_k, u64 max_k, u64 exact_B,
    uint32_t* __restrict__ bits, u64* __restrict__ factors, bool encode_sign,
    unsigned long long* __restrict__ removed_count) {
    u64 k = residue;
    if (k < min_k) {
        const u64 d = min_k - k;
        k += (d / p + static_cast<u64>((d % p) != 0ULL)) * p;
    }
    if (k < min_k || k > max_k) return;
    for (;;) {
        if (!d_term_equals_prime_fast(p, k, c, exact_B)) {
            const u64 idx = k - min_k;
            const u64 wi = idx >> 5;
            const uint32_t mask = UINT32_C(1) << (idx & 31u);
            if (bits[wi] & mask) {
                const uint32_t old = atomicAnd(bits + wi, ~mask);
                if (old & mask) {
                    if (removed_count) atomicAdd(removed_count, 1ULL);
                    if (factors) {
                        u64 enc = p;
                        if (encode_sign && c > 0) enc |= MUL_SIGN_BIT;
                        factors[idx] = enc;
                    }
                }
            }
        }
        if (p > max_k - k) break;
        k += p;
    }
}

template<bool FastP>
__device__ __forceinline__ void d_mark_residue_v2(
    u64 p, u64 residue, int c, u64 min_k, u64 max_k, u64 exact_B,
    uint32_t* __restrict__ bits, u64* __restrict__ factors, bool encode_sign,
    unsigned long long* __restrict__ removed_count) {
    if constexpr (FastP) {
        if (residue < min_k || residue > max_k) return;
        if (!d_term_equals_prime_fast(p, residue, c, exact_B)) {
            const u64 idx = residue - min_k;
            const u64 wi = idx >> 5;
            const uint32_t mask = UINT32_C(1) << (idx & 31u);
            if (bits[wi] & mask) {
                const uint32_t old = atomicAnd(bits + wi, ~mask);
                if (old & mask) {
                    if (removed_count) atomicAdd(removed_count, 1ULL);
                    if (factors) {
                        u64 enc = p;
                        if (encode_sign && c > 0) enc |= MUL_SIGN_BIT;
                        factors[idx] = enc;
                    }
                }
            }
        }
    } else {
        if (p > max_k) {
            if (residue < min_k || residue > max_k) return;
            if (!d_term_equals_prime_fast(p, residue, c, exact_B)) {
                const u64 idx = residue - min_k;
                const u64 wi = idx >> 5;
                const uint32_t mask = UINT32_C(1) << (idx & 31u);
                if (bits[wi] & mask) {
                    const uint32_t old = atomicAnd(bits + wi, ~mask);
                    if (old & mask) {
                        if (removed_count) atomicAdd(removed_count, 1ULL);
                        if (factors) {
                            u64 enc = p;
                            if (encode_sign && c > 0) enc |= MUL_SIGN_BIT;
                            factors[idx] = enc;
                        }
                    }
                }
            }
            return;
        }
        d_mark_residue_slow(p, residue, c, min_k, max_k, exact_B, bits, factors, encode_sign, removed_count);
    }
}

template<bool UseConst, bool FastP>
__global__ __launch_bounds__(GFP_OPT_MUL_BLOCK_DIM, 4)
void mul_sieve_rh_tier1_kernel(
    const u64* __restrict__ primes, u64 prime_count, const uint32_t* __restrict__ d_prime_count, uint32_t dev_cap,
    const u64* __restrict__ g_limbs, const MulRhGroupMeta* __restrict__ g_metas,
    uint32_t num_groups, u64 deferred_e64,
    u64 min_k, u64 max_k, u64 exact_B, int only_twins,
    uint32_t* __restrict__ twin_bits, uint32_t* __restrict__ minus_bits, uint32_t* __restrict__ plus_bits,
    u64* __restrict__ twin_factor, u64* __restrict__ minus_factor, u64* __restrict__ plus_factor,
    unsigned long long* __restrict__ removed_count) {
    const u64 eff_n = d_prime_count ? static_cast<u64>((*d_prime_count < dev_cap) ? *d_prime_count : dev_cap) : prime_count;
    const u64* limbs = UseConst ? c_mul_limbs : g_limbs;
    const MulRhGroupMeta* metas = UseConst ? c_mul_metas : g_metas;
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 step = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 i = tid; i < eff_n; i += step) {
        const u64 p = primes[i];
        if (p < 3ULL) continue;
        uint32_t ni32 = 0u; u64 ni64 = 0ULL;
        const u64 bmod = d_eval_rh_tier1(p, limbs, metas, num_groups, deferred_e64, ni32, ni64, UseConst);
        if (bmod == 0ULL) continue;
        const u64 inv = d_inv_mod_62(bmod, p, ni32, ni64);
        if (inv == 0ULL) continue;
        const u64 plus_res = p - inv;
        if (only_twins) {
            d_mark_residue_v2<FastP>(p, inv, -1, min_k, max_k, exact_B, twin_bits, twin_factor, true, removed_count);
            d_mark_residue_v2<FastP>(p, plus_res, +1, min_k, max_k, exact_B, twin_bits, twin_factor, true, removed_count);
        } else {
            d_mark_residue_v2<FastP>(p, inv, -1, min_k, max_k, exact_B, minus_bits, minus_factor, false, removed_count);
            d_mark_residue_v2<FastP>(p, plus_res, +1, min_k, max_k, exact_B, plus_bits, plus_factor, false, removed_count);
        }
    }
}

template<bool UseConst, bool FastP>
__global__ __launch_bounds__(GFP_OPT_MUL_BLOCK_DIM, 4)
void mul_sieve_rh_tier0_kernel(
    const u64* __restrict__ primes, u64 prime_count, const uint32_t* __restrict__ d_prime_count, uint32_t dev_cap,
    const u64* __restrict__ g_limbs, const MulRhGroupMeta* __restrict__ g_metas,
    uint32_t num_groups, u64 deferred_e32,
    u64 min_k, u64 max_k, u64 exact_B, int only_twins,
    uint32_t* __restrict__ twin_bits, uint32_t* __restrict__ minus_bits, uint32_t* __restrict__ plus_bits,
    u64* __restrict__ twin_factor, u64* __restrict__ minus_factor, u64* __restrict__ plus_factor,
    unsigned long long* __restrict__ removed_count) {
    const u64 eff_n = d_prime_count ? static_cast<u64>((*d_prime_count < dev_cap) ? *d_prime_count : dev_cap) : prime_count;
    const u64* limbs = UseConst ? c_mul_limbs : g_limbs;
    const MulRhGroupMeta* metas = UseConst ? c_mul_metas : g_metas;
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 step = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 i = tid; i < eff_n; i += step) {
        const u64 p64 = primes[i];
        if (p64 < 3ULL) continue;
        const uint32_t p = static_cast<uint32_t>(p64);
        uint32_t ni32 = 0u;
        const uint32_t bmod = d_eval_rh_tier0(p, limbs, metas, num_groups, deferred_e32, ni32, UseConst);
        if (bmod == 0u) continue;
        const u64 inv = static_cast<u64>(d_inv_mod_32(bmod, p, ni32));
        if (inv == 0ULL) continue;
        const u64 plus_res = p64 - inv;
        if (only_twins) {
            d_mark_residue_v2<FastP>(p64, inv, -1, min_k, max_k, exact_B, twin_bits, twin_factor, true, removed_count);
            d_mark_residue_v2<FastP>(p64, plus_res, +1, min_k, max_k, exact_B, twin_bits, twin_factor, true, removed_count);
        } else {
            d_mark_residue_v2<FastP>(p64, inv, -1, min_k, max_k, exact_B, minus_bits, minus_factor, false, removed_count);
            d_mark_residue_v2<FastP>(p64, plus_res, +1, min_k, max_k, exact_B, plus_bits, plus_factor, false, removed_count);
        }
    }
}

__global__ void mul_selftest_rh_kernel(
    const u64* __restrict__ primes, u64 prime_count,
    const u64* __restrict__ limbs, const MulRhGroupMeta* __restrict__ metas,
    uint32_t num_groups, u64 deferred_e64, u64 deferred_e32, bool force_tier0,
    u64* __restrict__ inv_out) {
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= prime_count) return;
    const u64 p = primes[tid];
    if (p == 2ULL) {
        // 1! = 1 (odd); any n>=2 factorial/primorial is even
        inv_out[tid] = (num_groups == 1u && metas[0].seg_len == 1u && (limbs[0] & 1ULL)) ? 1ULL : 0ULL;
        return;
    }
    if (force_tier0 && p <= UINT32_MAX) {
        uint32_t ni32 = 0u;
        const uint32_t p32 = static_cast<uint32_t>(p);
        const uint32_t bmod = d_eval_rh_tier0(p32, limbs, metas, num_groups, deferred_e32, ni32, false);
        inv_out[tid] = bmod ? static_cast<u64>(d_inv_mod_32(bmod, p32, ni32)) : 0ULL;
    } else {
        uint32_t ni32 = 0u; u64 ni64 = 0ULL;
        const u64 bmod = d_eval_rh_tier1(p, limbs, metas, num_groups, deferred_e64, ni32, ni64, false);
        inv_out[tid] = bmod ? d_inv_mod_62(bmod, p, ni32, ni64) : 0ULL;
    }
}

// Local BPSW kernels for mul-mode pure-VRAM prime generation (zero cross-TU symbol conflict!)
__global__ __launch_bounds__(256, 4)
void mul_bpsw_stage0_kernel(u64 seg_lo_odd, u64 seg_hi, uint32_t num_tiles,
                            const uint32_t* __restrict__ wheel1155,
                            const GpuSmallPrime* __restrict__ small_primes,
                            uint32_t num_small_primes,
                            u64* __restrict__ out_cands, uint32_t* __restrict__ out_count, uint32_t out_cap) {
    __shared__ uint32_t smem_bits[GPU_STAGE0_TILE_ODDS / 32u];
    const uint32_t tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const u64 tile_lo = seg_lo_odd + static_cast<u64>(tile_id) * (2ULL * GPU_STAGE0_TILE_ODDS);
    if (tile_lo > seg_hi) return;
    const u64 rem_odds = ((seg_hi - tile_lo) >> 1) + 1ULL;
    const uint32_t valid_odds = (rem_odds < GPU_STAGE0_TILE_ODDS) ? static_cast<uint32_t>(rem_odds) : GPU_STAGE0_TILE_ODDS;
    const uint32_t base_r = static_cast<uint32_t>(tile_lo % GPU_WHEEL_PERIOD);
    for (uint32_t w = threadIdx.x; w < (GPU_STAGE0_TILE_ODDS / 32u); w += blockDim.x)
        smem_bits[w] = wheel1155[(base_r + (w << 6)) % GPU_WHEEL_PERIOD];
    __syncthreads();
    const u64 tile_hi = tile_lo + 2ULL * (valid_odds - 1u);
    for (uint32_t idx = threadIdx.x; idx < num_small_primes; idx += blockDim.x) {
        const GpuSmallPrime sp = small_primes[idx];
        const uint32_t q = sp.q;
        if (q < 13u) continue;
        const u64 qq = static_cast<u64>(q) * static_cast<u64>(q);
        if (qq > tile_hi) continue;
        u64 start;
        if (tile_lo <= qq) start = qq;
        else {
            const uint32_t rem = d_mod64_u32_fast(tile_lo, q, sp.m32, sp.r2_32);
            uint32_t add = (rem == 0u) ? 0u : (q - rem);
            if (add & 1u) add += q;
            start = tile_lo + add;
        }
        for (uint32_t pos = static_cast<uint32_t>((start - tile_lo) >> 1); pos < valid_odds; pos += q)
            atomicOr(&smem_bits[pos >> 5], 1u << (pos & 31u));
    }
    __syncthreads();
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
void mul_bpsw_stage1_kernel(const u64* __restrict__ in_cands, const uint32_t* __restrict__ d_in_count, uint32_t in_cap,
                            u64* __restrict__ out_d5, uint32_t* __restrict__ cnt_d5,
                            u64* __restrict__ out_gen, uint32_t* __restrict__ cnt_gen, uint32_t out_cap) {
    const uint32_t raw_n = *d_in_count;
    const uint32_t in_count = (raw_n < in_cap) ? raw_n : in_cap;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < in_count; i += stride) {
        const u64 p = in_cands[i];
        const bool pass = d_base2_sprp_62(p);
        const bool is_d5 = pass && (p > UINT32_MAX) && ((p % 5ULL) == 2ULL || (p % 5ULL) == 3ULL);
        const bool is_gen = pass && !is_d5;
        const unsigned m_d5 = __ballot_sync(0xFFFFFFFFu, is_d5);
        const unsigned m_gen = __ballot_sync(0xFFFFFFFFu, is_gen);
        const uint32_t lane = threadIdx.x & 31u;
        uint32_t bd5 = 0u, bgen = 0u;
        if (lane == 0u) {
            if (m_d5) bd5 = atomicAdd(cnt_d5, static_cast<uint32_t>(__popc(m_d5)));
            if (m_gen) bgen = atomicAdd(cnt_gen, static_cast<uint32_t>(__popc(m_gen)));
        }
        bd5 = __shfl_sync(0xFFFFFFFFu, bd5, 0);
        bgen = __shfl_sync(0xFFFFFFFFu, bgen, 0);
        if (is_d5) {
            const uint32_t dst = bd5 + static_cast<uint32_t>(__popc(m_d5 & ((1u << lane) - 1u)));
            if (dst < out_cap) out_d5[dst] = p;
        } else if (is_gen) {
            const uint32_t dst = bgen + static_cast<uint32_t>(__popc(m_gen & ((1u << lane) - 1u)));
            if (dst < out_cap) out_gen[dst] = p;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void mul_bpsw_stage2_d5_kernel(const u64* __restrict__ in_d5, const uint32_t* __restrict__ d_count_d5, uint32_t in_cap,
                               u64* __restrict__ out_primes, uint32_t* __restrict__ out_count, uint32_t out_cap) {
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
void mul_bpsw_stage2_gen_kernel(const u64* __restrict__ in_gen, const uint32_t* __restrict__ d_count_gen, uint32_t in_cap,
                                u64* __restrict__ out_primes, uint32_t* __restrict__ out_count, uint32_t out_cap) {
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

} // namespace gfp_mul_rh
