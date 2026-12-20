// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS v1.2.1 — Zero-Spill 1.0-Conv Multi-Step Sparse Trinomial Montgomery REDC GPU Engine
// Round-1 Architecture (synthesizing all 6 orthogonal audits):
//   - Clean paps_ntt_core.cuh (0 dead gprps_fast kernels, 5x faster build)
//   - Pre-signed reversed scalar K1/K2 + mad.wide.s32 + aligned int4 loads/stores (STACK=0, L/SL=0, CALL=0!)
//   - 0-SMEM int4 register-sliding paps_step_fold_kernel (0 bank conflicts, 0 window barriers!)
//   - swiz64_4 sliding 4-limb CRT in paps_crt_step0_fold_kernel (0 bank conflicts, deduplicated pass loop)
//   - Toggleable Single-Pass Decoupled Lookback (PAPS_OPT_DLB_RESOLVE, acquire/release PTX, 0 MEMBAR, CUDA-Graph safe)
//   - u_pong aliased onto r0 (-18% working set for t>=3) + lazy cache0/cache1
//   - Autotunes (om=1 vs om=3/5, tile_log, fold_blk, occ3) with P0 convergence warmup + SM-relative bounds + MPS lockfile
//   - O(L) sparse trinomial host mont-encode + fixed contraction-guaranteed Newton reciprocal
#pragma once
#include "paps_ntt_core.cuh"
#include "paps_trinomial.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// Round 1/2 orthogonal micro-optimization toggles (for bundling + Leave-One-Out ablation)
#ifndef PAPS_OPT_MAD_WIDE
#define PAPS_OPT_MAD_WIDE 1
#endif
#ifndef PAPS_OPT_ZERO_SMEM_STEP
#define PAPS_OPT_ZERO_SMEM_STEP 1
#endif
#ifndef PAPS_OPT_SLIDING_CRT
#define PAPS_OPT_SLIDING_CRT 1
#endif
#ifndef PAPS_OPT_DLB_RESOLVE
#define PAPS_OPT_DLB_RESOLVE 1
#endif
#ifndef PAPS_OPT_ALIAS_UPONG
#define PAPS_OPT_ALIAS_UPONG 1
#endif
#ifndef PAPS_OPT_OM_AUTOTUNE
#define PAPS_OPT_OM_AUTOTUNE 1
#endif
#ifndef PAPS_OPT_EXTRACT_M0
#define PAPS_OPT_EXTRACT_M0 0
#endif

namespace paps_gpu {

using namespace fast_redc::fast_detail;
using gprps_fast::FastCarryMap;
using gprps_fast::eval_fcm;
using gprps_fast::compose_fcm;
using gprps_fast::shfl_up_fcm;
using gprps_fast::warp_scan_fcm;
using gprps_fast::crt2_biased;
using gprps_fast::swiz64_4;
using gprps_fast::swiz32_4;
using paps::Trinomial;
using paps::cpp_int;
using paps::u128_t;

// 16-byte-aligned block bounds: guarantees b_start is ALWAYS a multiple of 4 (safe for int4 STG.E.128!)
template<int BlockLimbs>
__host__ __device__ __forceinline__ void paps_block_bounds(
    int b, int num_blocks, int total_len, int& b_start, int& b_end) {
    const int rem = total_len - (num_blocks - 1) * BlockLimbs;
    if (num_blocks >= 2 && rem < 16) {
        const int second_last = (num_blocks - 2) * BlockLimbs;
        const int mid = second_last + (((total_len - second_last) >> 1) & ~3);
        if (b < num_blocks - 2) { b_start = b * BlockLimbs; b_end = b_start + BlockLimbs; }
        else if (b == num_blocks - 2) { b_start = second_last; b_end = mid; }
        else { b_start = mid; b_end = total_len; }
    } else {
        b_start = b * BlockLimbs;
        b_end = (b + 1 == num_blocks) ? total_len : (b_start + BlockLimbs);
    }
}

// Constant-bank-only scalar params (ZERO arrays -> ZERO local stack spill, STACK=0, L/SL=0!)
// R1_j = sa1 * K1[D1 - 1 - j] (pre-signed & reversed so term = sum_{j=0}^{D-1} R_j * x[t_start + m + j]!)
struct TrinomialFoldParams {
    int g;
    uint32_t rad;
    uint32_t mask;
    uint32_t half_u;
    uint64_t r_pow2;      // 1ULL << (2*g)
    int b_limbs;
    int q1, q2;           // q2 is identically 0 when k2 > 0
    int D1, D2;
    int32_t R1_0, R1_1, R1_2, R1_3, R1_4;
    int32_t R2_0, R2_1, R2_2, R2_3, R2_4;
    int coeff_count;      // 2*active - 1
    int L0;               // max non-zero v' index of U0
    uint64_t bias_u64;
    uint64_t neg_shift_u64;
    uint32_t Bp;
};

struct PapsPlan {
    Trinomial tr{};
    uint32_t n_bits = 0;
    int g = 21;
    int active = 0;
    int coeff_count = 0;
    int outer_m = 1;
    int pow2_log = 9;
    int len = 512;
    // Optional alternative pure-pow2 (om=1) NTT plan sharing exact same (g, active, b_limbs, t_steps)!
    int alt_om = 0;
    int alt_s = 0;
    int alt_len = 0;
    bool three_digit = true;
    uint64_t bias_u64 = 0;
    uint64_t neg_shift_u64 = 0;
    uint32_t Bp = 0;

    int b_limbs = 0;
    uint32_t B_bits = 0;
    int t_steps = 2;
    uint64_t mont_shift_bits = 0;

    int q1 = 0, r1 = 0, D1 = 0;
    int q2 = 0, r2 = 0, D2 = 0;
    int sa1 = 0, sa2 = 0;
    uint32_t K1[5] = {0, 0, 0, 0, 0};
    uint32_t K2[5] = {0, 0, 0, 0, 0};

    std::vector<int> step_len;
    int max_step_len = 0;

    TrinomialFoldParams make_fold_params() const {
        TrinomialFoldParams fp{};
        fp.g = g;
        fp.rad = 1u << g;
        fp.mask = fp.rad - 1u;
        fp.half_u = fp.rad >> 1;
        fp.r_pow2 = 1ULL << (g << 1);
        fp.b_limbs = b_limbs;
        fp.q1 = q1; fp.q2 = q2;
        fp.D1 = D1; fp.D2 = D2;
        int32_t r1s[5] = {0, 0, 0, 0, 0};
        int32_t r2s[5] = {0, 0, 0, 0, 0};
        for (int j = 0; j < D1; ++j) r1s[j] = sa1 * static_cast<int32_t>(K1[D1 - 1 - j]);
        for (int j = 0; j < D2; ++j) r2s[j] = sa2 * static_cast<int32_t>(K2[D2 - 1 - j]);
        fp.R1_0 = r1s[0]; fp.R1_1 = r1s[1]; fp.R1_2 = r1s[2]; fp.R1_3 = r1s[3]; fp.R1_4 = r1s[4];
        fp.R2_0 = r2s[0]; fp.R2_1 = r2s[1]; fp.R2_2 = r2s[2]; fp.R2_3 = r2s[3]; fp.R2_4 = r2s[4];
        fp.coeff_count = coeff_count;
        fp.L0 = step_len[0];
        fp.bias_u64 = bias_u64;
        fp.neg_shift_u64 = neg_shift_u64;
        fp.Bp = Bp;
        return fp;
    }
};

inline bool decompose_shifted_u64(uint64_t k, int r, int g, uint32_t out[5], int& D_out) {
    for (int i = 0; i < 5; ++i) out[i] = 0u;
    if (k == 0ULL) { D_out = 0; return true; }
    u128_t val = u128_t(k) << r;
    const uint32_t mask = (1u << g) - 1u;
    int d = 0;
    while (val > 0) {
        if (d >= 5) return false;
        out[d++] = static_cast<uint32_t>(val & mask);
        val >>= g;
    }
    D_out = d;
    return true;
}

inline bool select_paps_plan(const Trinomial& tr_in, PapsPlan& out, int force_g = 0) {
    if (force_g != 0 && (force_g < 14 || force_g > 22))
        throw std::runtime_error("--force-g must be in [14, 22]");
    Trinomial tr = tr_in;
    tr.canonicalize();
    const uint32_t n_bits = tr.exact_bits();
    const uint32_t v2 = tr.v2_factor();
    if (n_bits < 32u || v2 < 16u) return false;

    bool found = false;
    PapsPlan best{};
    const int g_lo = (force_g > 0) ? force_g : 14;
    const int g_hi = (force_g > 0) ? force_g : 22;

    for (int cg = g_hi; cg >= g_lo; --cg) {
        const uint64_t rad = 1ULL << cg;
        const uint64_t half_r = rad >> 1;
        const uint32_t b_lim = v2 / static_cast<uint32_t>(cg);
        if (b_lim < 2u) continue;
        const uint64_t B = static_cast<uint64_t>(b_lim) * static_cast<uint64_t>(cg);
        const uint64_t t_u64 = (static_cast<uint64_t>(n_bits) + 2ULL + B - 1ULL) / B;
        if (t_u64 < 2ULL || t_u64 > 16ULL) continue; // always t >= 2 since B <= v2 <= n_bits < n_bits + 2
        const int t = static_cast<int>(t_u64);

        const uint64_t cact_u64 = (static_cast<uint64_t>(n_bits) + 2ULL + static_cast<uint64_t>(cg) - 1ULL) / static_cast<uint64_t>(cg);
        if (cact_u64 < 8ULL || cact_u64 > 3ULL * (1ULL << 19)) continue;
        const int cact = static_cast<int>(cact_u64);

        const u128_t max_cj_128 = u128_t(cact) * u128_t(half_r) * u128_t(half_r);
        if (max_cj_128 > u128_t(kHalfP0P1)) continue;

        const u128_t rad_p2 = u128_t(rad) * u128_t(rad);
        const u128_t rad_p3 = rad_p2 * u128_t(rad);
        const u128_t rad_p4 = rad_p3 * u128_t(rad);
        u128_t bp128 = (max_cj_128 + rad_p2 - 1) / rad_p2;
        if (bp128 == 0) bp128 = 1;
        u128_t bias128 = 0;
        if (bp128 < u128_t(rad)) {
            bias128 = bp128 * rad_p2;
        } else {
            bp128 = (max_cj_128 + rad_p3 - 1) / rad_p3;
            if (bp128 >= u128_t(rad)) continue;
            bias128 = bp128 * rad_p3;
        }
        if (bias128 + max_cj_128 >= rad_p4 || bias128 + max_cj_128 >= (u128_t(1) << 61)) continue;
        const bool is_3d = (bias128 + max_cj_128 < rad_p3);
        if (!is_3d && cg >= 20) continue;

        if (tr.n1 < B) continue;
        const uint64_t d1_bits = static_cast<uint64_t>(tr.n1) - B;
        const int q1 = static_cast<int>(d1_bits / static_cast<uint64_t>(cg));
        const int r1 = static_cast<int>(d1_bits % static_cast<uint64_t>(cg));
        uint32_t K1[5]; int D1 = 0;
        if (!decompose_shifted_u64(tr.k1, r1, cg, K1, D1)) continue;

        int q2 = 0, r2 = 0, D2 = 0;
        uint32_t K2[5] = {0, 0, 0, 0, 0};
        if (tr.k2 > 0ULL) {
            if (tr.n2 < B) continue;
            const uint64_t d2_bits = static_cast<uint64_t>(tr.n2) - B;
            q2 = static_cast<int>(d2_bits / static_cast<uint64_t>(cg));
            r2 = static_cast<int>(d2_bits % static_cast<uint64_t>(cg));
            if (!decompose_shifted_u64(tr.k2, r2, cg, K2, D2)) continue;
        }
        if (static_cast<uint64_t>(1 + D1 + D2 + 2) >= rad) continue;

        const int ms[3] = {1, 3, 5};
        for (int om : ms) {
            int s = (2 * cact >= 512) ? 9 : 5;
            while (static_cast<uint64_t>(om) * (1ULL << s) < static_cast<uint64_t>(2 * cact - 1)) ++s;
            if (s > 21) continue;
            if (om == 3 && s > 20) continue;
            if (om == 5 && s > 19) continue;
            const int L = om * (1 << s);
            auto is_better = [&]() -> bool {
                if (!found) return true;
                if (L != best.len) return L < best.len;
                if (t != best.t_steps) return t < best.t_steps;
                if (om != best.outer_m) return om < best.outer_m;
                if (is_3d != best.three_digit) return is_3d;
                return cg > best.g;
            };
            if (is_better()) {
                found = true;
                best.tr = tr;
                best.n_bits = n_bits;
                best.g = cg;
                best.active = cact;
                best.coeff_count = 2 * cact - 1;
                best.outer_m = om;
                best.pow2_log = s;
                best.len = L;
                best.three_digit = is_3d;
                best.bias_u64 = static_cast<uint64_t>(bias128);
                best.neg_shift_u64 = best.bias_u64 - kP0P1;
                best.Bp = static_cast<uint32_t>(bp128);
                best.b_limbs = static_cast<int>(b_lim);
                best.B_bits = static_cast<uint32_t>(B);
                best.t_steps = t;
                best.mont_shift_bits = static_cast<uint64_t>(t) * B;
                best.q1 = q1; best.r1 = r1; best.D1 = D1;
                best.q2 = q2; best.r2 = r2; best.D2 = D2;
                best.sa1 = -tr.c;
                best.sa2 = (tr.k2 > 0ULL) ? (-tr.c * tr.s2) : 0;
                for (int i = 0; i < 5; ++i) { best.K1[i] = K1[i]; best.K2[i] = K2[i]; }
            }
        }
    }
    if (!found) return false;

    // If best plan uses om in {3, 5}, also record the smallest pure-pow2 (om=1) NTT covering the SAME active limbs
    // so layout-autotune can pick om=1 whenever half-zero DIF + zero radix-3/5 beats smaller L!
    best.alt_om = 0; best.alt_s = 0; best.alt_len = 0;
#if PAPS_OPT_OM_AUTOTUNE
    if (best.outer_m > 1) {
        int s1 = (2 * best.active >= 512) ? 9 : 5;
        while ((1ULL << s1) < static_cast<uint64_t>(2 * best.active - 1)) ++s1;
        if (s1 <= 21) {
            best.alt_om = 1;
            best.alt_s = s1;
            best.alt_len = 1 << s1;
        }
    }
#endif

    best.step_len.resize(static_cast<size_t>(best.t_steps) + 1u);
    best.step_len[0] = best.coeff_count + (best.three_digit ? 4 : 5);
    uint64_t cur_bits = 2ULL * static_cast<uint64_t>(best.n_bits) + 2ULL;
    best.max_step_len = best.active;
    for (int s = 1; s < best.t_steps; ++s) {
        const uint64_t shifted = (cur_bits > best.B_bits) ? (cur_bits - best.B_bits) : 0ULL;
        cur_bits = std::max<uint64_t>(shifted, static_cast<uint64_t>(best.n_bits)) + 2ULL;
        const int ls = static_cast<int>((cur_bits + 2ULL + static_cast<uint64_t>(best.g) - 1ULL) / static_cast<uint64_t>(best.g)) + 1;
        best.step_len[static_cast<size_t>(s)] = std::max(ls, best.active + 1);
        best.max_step_len = std::max(best.max_step_len, best.step_len[static_cast<size_t>(s)]);
    }
    best.step_len[static_cast<size_t>(best.t_steps)] = best.active;
    out = std::move(best);
    return true;
}

// ==================== ZERO-SPILL DEVICE PRIMITIVES ====================

__device__ __forceinline__ int64_t mad_s32_wide(int64_t acc, int32_t a, int32_t b) {
#if PAPS_OPT_MAD_WIDE
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(acc) : "r"(a), "r"(b));
    return acc;
#else
    return acc + static_cast<int64_t>(a) * static_cast<int64_t>(b);
#endif
}

// Acquire/Release 64-bit global atomics for Single-Pass Decoupled Lookback (0 MEMBAR on sm_70+!)
__device__ __forceinline__ uint64_t ld_acq_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.global.release.gpu.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

// Exact fast uint64_t / uint32_t quotient + remainder using precomputed 64-bit reciprocal (0 CALL, 0 MUFU!)
struct FastDivSmall {
    uint32_t d;
    uint64_t recip; // floor(2^64 / d) or UINT64_MAX when d == 1
};
inline FastDivSmall make_fast_div_small(uint32_t d) {
    if (d <= 1u) return FastDivSmall{1u, UINT64_MAX};
    return FastDivSmall{d, UINT64_MAX / static_cast<uint64_t>(d)};
}
__device__ __forceinline__ void divmod_ticket(uint64_t tk, FastDivSmall fd, uint64_t& gen_out, int& blk_out) {
    if (fd.d <= 1u) { gen_out = tk + 1ULL; blk_out = 0; return; }
    uint64_t q = __umul64hi(tk, fd.recip);
    uint64_t r = tk - q * static_cast<uint64_t>(fd.d);
    if (r >= static_cast<uint64_t>(fd.d)) { r -= static_cast<uint64_t>(fd.d); ++q; }
    gen_out = q + 1ULL;
    blk_out = static_cast<int>(r);
}

// Single-Pass Decoupled Lookback State (zero cudaMemset across unlimited CUDA Graph replays!)
struct DlbState {
    uint64_t* ticket;         // 1 u64 per step slot
    uint64_t* tag;            // max_nb u64s: (gen << 2) | status (1=AGG, 2=INC)
    FastCarryMap* agg;        // max_nb
    FastCarryMap* inc;        // max_nb
    FastDivSmall fd_nb;       // exact divmod by num_blocks
};

// Perform Decoupled Lookback for CTA `blk` with local aggregate `total_incl` and return `cin_blk`!
// With probability 1 - 2^(-2g) (~1 - 2^-42), resolves in 1 single acquire load of blk-1!
__device__ __forceinline__ int64_t dlb_resolve_cta(
    const DlbState& dlb, int blk, uint64_t gen, FastCarryMap total_incl) {
    // 1. Publish CTA aggregate (and immediately INC_READY if blk==0 or carry-absorbing!)
    dlb.agg[blk] = total_incl;
    const bool self_inc = (blk == 0) || (total_incl.thresh == INT64_MAX);
    if (self_inc) {
        dlb.inc[blk] = total_incl;
        st_rel_u64(&dlb.tag[blk], (gen << 2) | 2ULL);
    } else {
        st_rel_u64(&dlb.tag[blk], (gen << 2) | 1ULL);
    }
    if (blk == 0) return 0ll;

    // 2. Look back from p = blk - 1 (almost always 1 hop!)
    FastCarryMap acc{0ll, INT64_MAX};
    bool have_acc = false;
    int p = blk - 1;
    while (p >= 0) {
        uint64_t t = 0ULL;
        while (true) {
            t = ld_acq_u64(&dlb.tag[p]);
            if ((t >> 2) == gen) break;
        }
        const uint32_t st = static_cast<uint32_t>(t) & 3u;
        if (st == 2u) {
            const FastCarryMap fp = dlb.inc[p];
            acc = have_acc ? compose_fcm(fp, acc) : fp;
            break;
        } else {
            const FastCarryMap fp = dlb.agg[p];
            acc = have_acc ? compose_fcm(fp, acc) : fp;
            have_acc = true;
            if (fp.thresh == INT64_MAX) break;
            --p;
        }
    }
    // 3. Publish INC_READY if we weren't self-absorbing
    if (!self_inc) {
        dlb.inc[blk] = compose_fcm(acc, total_incl);
        st_rel_u64(&dlb.tag[blk], (gen << 2) | 2ULL);
    }
    return eval_fcm(acc, 0ll);
}

__device__ __forceinline__ void build_fcm_pow2_u4(
    const uint32_t u[4], int64_t carry, uint32_t mask, int g, uint64_t r_pow2, FastCarryMap& out) {
    const bool high_min = (u[2] == 0u) && (u[3] == 0u);
    const bool high_max = (u[2] == mask) && (u[3] == mask);
    const uint64_t low_val = static_cast<uint64_t>(u[0]) | (static_cast<uint64_t>(u[1]) << g);
    if (high_min)      out = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
    else if (high_max) out = FastCarryMap{carry,        static_cast<int64_t>(r_pow2 - low_val)};
    else               out = FastCarryMap{carry,        INT64_MAX};
}

// Coalesced 0-bank-conflict LDS.128 Term accumulation for is_full4 threads!
// sh has alignas(16) and length >= BlockLimbs + 8; term = sum_{j=0}^{D-1} R_j * sh[4*tid + m + j].
__device__ __forceinline__ void accum_term_full4_smem(
    const int32_t* __restrict__ sh, int tid, int D,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3, int32_t r4,
    int64_t& a0, int64_t& a1, int64_t& a2, int64_t& a3) {
    const int4 lo = reinterpret_cast<const int4*>(sh)[tid];
    a0 = mad_s32_wide(a0, r0, lo.x); a1 = mad_s32_wide(a1, r0, lo.y);
    a2 = mad_s32_wide(a2, r0, lo.z); a3 = mad_s32_wide(a3, r0, lo.w);
    if (D > 1) {
        const int4 hi = reinterpret_cast<const int4*>(sh)[tid + 1];
        a0 = mad_s32_wide(a0, r1, lo.y); a1 = mad_s32_wide(a1, r1, lo.z);
        a2 = mad_s32_wide(a2, r1, lo.w); a3 = mad_s32_wide(a3, r1, hi.x);
        if (D > 2) {
            a0 = mad_s32_wide(a0, r2, lo.z); a1 = mad_s32_wide(a1, r2, lo.w);
            a2 = mad_s32_wide(a2, r2, hi.x); a3 = mad_s32_wide(a3, r2, hi.y);
            if (D > 3) {
                a0 = mad_s32_wide(a0, r3, lo.w); a1 = mad_s32_wide(a1, r3, hi.x);
                a2 = mad_s32_wide(a2, r3, hi.y); a3 = mad_s32_wide(a3, r3, hi.z);
                if (D > 4) {
                    a0 = mad_s32_wide(a0, r4, hi.x); a1 = mad_s32_wide(a1, r4, hi.y);
                    a2 = mad_s32_wide(a2, r4, hi.z); a3 = mad_s32_wide(a3, r4, hi.w);
                }
            }
        }
    }
}

__device__ __forceinline__ int64_t dot_term_tail_smem(
    const int32_t* __restrict__ sh, int pos, int D,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3, int32_t r4) {
    int64_t s = mad_s32_wide(0ll, r0, sh[pos]);
    if (D > 1) {
        s = mad_s32_wide(s, r1, sh[pos + 1]);
        if (D > 2) {
            s = mad_s32_wide(s, r2, sh[pos + 2]);
            if (D > 3) {
                s = mad_s32_wide(s, r3, sh[pos + 3]);
                if (D > 4) s = mad_s32_wide(s, r4, sh[pos + 4]);
            }
        }
    }
    return s;
}

// 0-SMEM int4 register-sliding helper: reads 8 contiguous clamped int32 elements u_in[idx0 .. idx0+7]
// directly from L1/L2 via 2-3 aligned int4 LDG.E.128 (or clamped fallback near edges) into v[0..7]!
__device__ __forceinline__ void load_window8_ldg(
    const int32_t* __restrict__ u_in, int idx0, int clamp_lo, int clamp_hi,
    int D, int32_t v[8]) {
    if (idx0 >= clamp_lo && idx0 + 8 <= clamp_hi) {
        // Interior fast path (>98% of threads): 2 or 3 aligned int4 LDG.E.128, 100% coalesced across warp!
        const int al = idx0 & ~3;
        const int off = idx0 & 3;
        const int4 c0 = __ldg(reinterpret_cast<const int4*>(u_in + al));
        if (D == 1 && off == 0) {
            v[0] = c0.x; v[1] = c0.y; v[2] = c0.z; v[3] = c0.w;
            return;
        }
        const int4 c1 = __ldg(reinterpret_cast<const int4*>(u_in + al + 4));
        if (off == 0) {
            v[0] = c0.x; v[1] = c0.y; v[2] = c0.z; v[3] = c0.w;
            v[4] = c1.x; v[5] = c1.y; v[6] = c1.z; v[7] = c1.w;
        } else {
            const int4 c2 = (D > 1 && off + 4 + D - 1 > 8) ? __ldg(reinterpret_cast<const int4*>(u_in + al + 8)) : make_int4(0,0,0,0);
            if (off == 1) {
                v[0]=c0.y; v[1]=c0.z; v[2]=c0.w; v[3]=c1.x; v[4]=c1.y; v[5]=c1.z; v[6]=c1.w; v[7]=c2.x;
            } else if (off == 2) {
                v[0]=c0.z; v[1]=c0.w; v[2]=c1.x; v[3]=c1.y; v[4]=c1.z; v[5]=c1.w; v[6]=c2.x; v[7]=c2.y;
            } else {
                v[0]=c0.w; v[1]=c1.x; v[2]=c1.y; v[3]=c1.z; v[4]=c1.w; v[5]=c2.x; v[6]=c2.y; v[7]=c2.z;
            }
        }
    } else {
        const int need = 3 + D;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < need) {
                const int idx = idx0 + j;
                v[j] = (idx >= clamp_lo && idx < clamp_hi) ? __ldg(&u_in[idx]) : 0;
            } else {
                v[j] = 0;
            }
        }
    }
}

__device__ __forceinline__ void accum_term_full4_regs(
    const int32_t v[8], int D,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3, int32_t r4,
    int64_t& a0, int64_t& a1, int64_t& a2, int64_t& a3) {
    a0 = mad_s32_wide(a0, r0, v[0]); a1 = mad_s32_wide(a1, r0, v[1]);
    a2 = mad_s32_wide(a2, r0, v[2]); a3 = mad_s32_wide(a3, r0, v[3]);
    if (D > 1) {
        a0 = mad_s32_wide(a0, r1, v[1]); a1 = mad_s32_wide(a1, r1, v[2]);
        a2 = mad_s32_wide(a2, r1, v[3]); a3 = mad_s32_wide(a3, r1, v[4]);
        if (D > 2) {
            a0 = mad_s32_wide(a0, r2, v[2]); a1 = mad_s32_wide(a1, r2, v[3]);
            a2 = mad_s32_wide(a2, r2, v[4]); a3 = mad_s32_wide(a3, r2, v[5]);
            if (D > 3) {
                a0 = mad_s32_wide(a0, r3, v[3]); a1 = mad_s32_wide(a1, r3, v[4]);
                a2 = mad_s32_wide(a2, r3, v[5]); a3 = mad_s32_wide(a3, r3, v[6]);
                if (D > 4) {
                    a0 = mad_s32_wide(a0, r4, v[4]); a1 = mad_s32_wide(a1, r4, v[5]);
                    a2 = mad_s32_wide(a2, r4, v[6]); a3 = mad_s32_wide(a3, r4, v[7]);
                }
            }
        }
    }
}

// Compute 1 locally balanced v'[local_idx] from sh_u[swiz64_4(...)] (0 bank conflicts!)
template<bool ThreeDigit>
__device__ __forceinline__ int32_t eval_vprime_swiz(
    const uint64_t* __restrict__ sh_u, int local_idx,
    int g, uint32_t mask, uint32_t half_u, int32_t bpi) {
    constexpr int H = ThreeDigit ? 4 : 5;
    const int p = local_idx + H;
    const int g2 = g << 1;
    const int g3 = g2 + g;
    const uint64_t u0 = sh_u[swiz64_4(p)];
    const uint64_t u1 = sh_u[swiz64_4(p - 1)];
    const uint64_t u2 = sh_u[swiz64_4(p - 2)];
    const uint64_t u3 = sh_u[swiz64_4(p - 3)];
    const uint64_t u4 = sh_u[swiz64_4(p - 4)];
    uint64_t s0, s1, s2;
    if constexpr (ThreeDigit) {
        s0 = (u0 & mask) + ((u1 >> g) & mask) + (u2 >> g2);
        s1 = (u1 & mask) + ((u2 >> g) & mask) + (u3 >> g2);
        s2 = (u2 & mask) + ((u3 >> g) & mask) + (u4 >> g2);
    } else {
        const uint64_t u5 = sh_u[swiz64_4(p - 5)];
        s0 = (u0 & mask) + ((u1 >> g) & mask) + ((u2 >> g2) & mask) + (u3 >> g3);
        s1 = (u1 & mask) + ((u2 >> g) & mask) + ((u3 >> g2) & mask) + (u4 >> g3);
        s2 = (u2 & mask) + ((u3 >> g) & mask) + ((u4 >> g2) & mask) + (u5 >> g3);
    }
    const int32_t v_cur  = static_cast<int32_t>((s0 & mask) + (s1 >> g)) - bpi;
    const int32_t v_prev = static_cast<int32_t>((s1 & mask) + (s2 >> g)) - bpi;
    const int32_t hi_i = static_cast<int32_t>(half_u);
    const int32_t q_cur  = (v_cur  + hi_i) >> g;
    const int32_t q_prev = (v_prev + hi_i) >> g;
    return (v_cur - (q_cur << g)) + q_prev;
}

// ==================== KERNEL 1: ZERO-SPILL FUSED CRT + STEP-0 FOLD ====================
// Deduplicated 3-pass CRT loop (1x code!), swiz64_4 sliding 4-limb v', LDS.128 + mad.wide.s32, direct int4 STG,
// and optional Single-Pass Decoupled Lookback (0 resolve launch, 0 spill, 0 CALL, 0 MUFU!)
template<bool ThreeDigit, int BlockLimbs, bool UseDlb>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : ((BlockLimbs == 512) ? 6 : 8))
void paps_crt_step0_fold_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ u_out, FastCarryMap* __restrict__ block_maps,
    DlbState dlb, int out_len, int num_blocks, TrinomialFoldParams fp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    constexpr int H = ThreeDigit ? 4 : 5;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint64_t sh_u[BlockLimbs + 16];
    alignas(16) __shared__ int32_t sh_vp[BlockLimbs + 8];
    __shared__ int64_t  sh_acc_tail[8];
    __shared__ uint32_t sh_u_tail[8];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];
    __shared__ int sh_blk;
    __shared__ uint64_t sh_gen;
    __shared__ int64_t sh_cin_blk;

    int blk = blockIdx.x;
    uint64_t gen = 0ULL;
    if constexpr (UseDlb) {
        if (tid == 0) {
            const uint64_t tk = atomicAdd(reinterpret_cast<unsigned long long*>(dlb.ticket), 1ULL);
            uint64_t g_v = 0ULL; int b_v = 0;
            divmod_ticket(tk, dlb.fd_nb, g_v, b_v);
            sh_gen = g_v; sh_blk = b_v;
        }
        __syncthreads();
        blk = sh_blk; gen = sh_gen;
    }
    if (blk >= num_blocks) return;

    int b_start = 0, b_end = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, out_len, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    const int g = fp.g;
    const uint32_t mask = fp.mask, half_u = fp.half_u;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int32_t bpi = static_cast<int32_t>(fp.Bp);
    const int b = fp.b_limbs;

    int64_t a0 = 0ll, a1 = 0ll, a2 = 0ll, a3 = 0ll;
    if (tid == active_threads - 1 && !is_full4) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) sh_acc_tail[m] = 0ll;
    }

    // Single deduplicated loop over the 3 windows (pass 0=Hi, 1=Term2, 2=Term1) -> 1x CRT code in SASS!
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        bool active_win = false;
        int k_base = 0, win_len = 0, clamp_lo = 0, clamp_hi = 0;
        if (pass == 0) {
            active_win = (b_start + b < fp.L0);
            k_base = b_start + b; win_len = b_len; clamp_lo = b; clamp_hi = fp.L0;
        } else if (pass == 1) {
            active_win = (fp.D2 > 0 && b_end > fp.q2 && b_start < fp.q2 + b + fp.D2 - 1);
            const int extra = fp.D2 - 1;
            k_base = b_start - fp.q2 - extra; win_len = b_len + extra; clamp_lo = 0; clamp_hi = b;
        } else {
            active_win = (fp.D1 > 0 && b_end > fp.q1 && b_start < fp.q1 + b + fp.D1 - 1);
            const int extra = fp.D1 - 1;
            k_base = b_start - fp.q1 - extra; win_len = b_len + extra; clamp_lo = 0; clamp_hi = b;
        }
        if (!active_win) continue;

        const int load_n = win_len + H;
        #pragma unroll 1
        for (int i = tid; i < load_n; i += BlockThreads) {
            sh_u[swiz64_4(i)] = crt2_biased(r0, r1, k_base - H + i, fp.coeff_count, fp.bias_u64, fp.neg_shift_u64);
        }
        __syncthreads();

#if PAPS_OPT_SLIDING_CRT
        // Unified sliding 4-limb CRT across ALL 3 passes (Hi, Term2, Term1):
        // 2.5x fewer LDS.64, 2x fewer ALU, coalesced STS.128 into sh_vp, ZERO CALL outlining!
        if (is_full4) {
            const int g2 = g << 1, g3 = g2 + g;
            const int p0 = t_start + H;
            uint64_t u_m4 = sh_u[swiz64_4(p0 - 4)];
            uint64_t u_m3 = sh_u[swiz64_4(p0 - 3)];
            uint64_t u_m2 = sh_u[swiz64_4(p0 - 2)];
            uint64_t u_m1 = sh_u[swiz64_4(p0 - 1)];
            uint64_t s_m2, s_m1;
            if constexpr (ThreeDigit) {
                s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + (u_m4 >> g2);
                s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + (u_m3 >> g2);
            } else {
                const uint64_t u_m5 = sh_u[swiz64_4(p0 - 5)];
                s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + ((u_m4 >> g2) & mask) + (u_m5 >> g3);
                s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + ((u_m3 >> g2) & mask) + (u_m4 >> g3);
            }
            const int32_t v_m1 = static_cast<int32_t>((s_m1 & mask) + (s_m2 >> g)) - bpi;
            int32_t q_prev = (v_m1 + half_i) >> g;
            int32_t out4[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint64_t u_c = sh_u[swiz64_4(p0 + m)];
                uint64_t s_c;
                if constexpr (ThreeDigit) {
                    s_c = (u_c & mask) + ((u_m1 >> g) & mask) + (u_m2 >> g2);
                } else {
                    s_c = (u_c & mask) + ((u_m1 >> g) & mask) + ((u_m2 >> g2) & mask) + (u_m3 >> g3);
                }
                const int32_t v_c = static_cast<int32_t>((s_c & mask) + (s_m1 >> g)) - bpi;
                const int32_t q_c = (v_c + half_i) >> g;
                out4[m] = (v_c - (q_c << g)) + q_prev;
                q_prev = q_c; s_m1 = s_c;
                u_m3 = u_m2; u_m2 = u_m1; u_m1 = u_c;
            }
            const int gk = k_base + t_start;
            if (gk < clamp_lo || gk + 4 > clamp_hi) {
                if (gk + 0 < clamp_lo || gk + 0 >= clamp_hi) out4[0] = 0;
                if (gk + 1 < clamp_lo || gk + 1 >= clamp_hi) out4[1] = 0;
                if (gk + 2 < clamp_lo || gk + 2 >= clamp_hi) out4[2] = 0;
                if (gk + 3 < clamp_lo || gk + 3 >= clamp_hi) out4[3] = 0;
            }
            if (pass == 0) {
                a0 += static_cast<int64_t>(out4[0]); a1 += static_cast<int64_t>(out4[1]);
                a2 += static_cast<int64_t>(out4[2]); a3 += static_cast<int64_t>(out4[3]);
            } else {
                reinterpret_cast<int4*>(sh_vp)[tid] = make_int4(out4[0], out4[1], out4[2], out4[3]);
            }
        } else if (tid < active_threads) {
            const int seg_len = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int idx = k_base + t_start + m;
                const int32_t vp = (idx >= clamp_lo && idx < clamp_hi)
                    ? eval_vprime_swiz<ThreeDigit>(sh_u, t_start + m, g, mask, half_u, bpi) : 0;
                if (pass == 0) sh_acc_tail[m] += static_cast<int64_t>(vp);
                else sh_vp[t_start + m] = vp;
            }
        }
        // For Pass 1/2, evaluate the D-1 (<=4) extra halo limbs [b_len .. win_len-1] cleanly in lane 0..3!
        if (pass == 0) { __syncthreads(); continue; }
        if (tid < win_len - b_len) {
            const int hi_i = b_len + tid;
            const int idx = k_base + hi_i;
            sh_vp[hi_i] = (idx >= clamp_lo && idx < clamp_hi)
                ? eval_vprime_swiz<ThreeDigit>(sh_u, hi_i, g, mask, half_u, bpi) : 0;
        }
        __syncthreads();
#else
        // Populate sh_vp[0 .. win_len-1] (0 bank conflict swiz64_4 reads -> coalesced sh_vp writes)
        #pragma unroll 1
        for (int i = tid; i < win_len; i += BlockThreads) {
            const int idx = k_base + i;
            sh_vp[i] = (idx >= clamp_lo && idx < clamp_hi)
                ? eval_vprime_swiz<ThreeDigit>(sh_u, i, g, mask, half_u, bpi) : 0;
        }
        __syncthreads();
#endif

        if (pass == 0) {
            if (is_full4) {
                const int4 v = reinterpret_cast<const int4*>(sh_vp)[tid];
                a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            } else if (tid < active_threads) {
                const int seg_len = t_end - t_start;
                #pragma unroll 1
                for (int m = 0; m < seg_len; ++m) sh_acc_tail[m] += static_cast<int64_t>(sh_vp[t_start + m]);
            }
        } else if (pass == 1) {
            if (is_full4) {
                accum_term_full4_smem(sh_vp, tid, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4, a0, a1, a2, a3);
            } else if (tid < active_threads) {
                const int seg_len = t_end - t_start;
                #pragma unroll 1
                for (int m = 0; m < seg_len; ++m)
                    sh_acc_tail[m] += dot_term_tail_smem(sh_vp, t_start + m, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4);
            }
        } else {
            if (is_full4) {
                accum_term_full4_smem(sh_vp, tid, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4, a0, a1, a2, a3);
            } else if (tid < active_threads) {
                const int seg_len = t_end - t_start;
                #pragma unroll 1
                for (int m = 0; m < seg_len; ++m)
                    sh_acc_tail[m] += dot_term_tail_smem(sh_vp, t_start + m, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4);
            }
        }
        __syncthreads();
    }

    // Phase 4: Local carry normalize + FastCarryMap warp/block scan
    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0ll;
        if (is_full4) {
            const int64_t vp0 = a0 + static_cast<int64_t>(half_u);
            u_reg[0] = static_cast<uint32_t>(vp0) & mask; carry = vp0 >> g;
            const int64_t vp1 = a1 + carry + static_cast<int64_t>(half_u);
            u_reg[1] = static_cast<uint32_t>(vp1) & mask; carry = vp1 >> g;
            const int64_t vp2 = a2 + carry + static_cast<int64_t>(half_u);
            u_reg[2] = static_cast<uint32_t>(vp2) & mask; carry = vp2 >> g;
            const int64_t vp3 = a3 + carry + static_cast<int64_t>(half_u);
            u_reg[3] = static_cast<uint32_t>(vp3) & mask; carry = vp3 >> g;
            build_fcm_pow2_u4(u_reg, carry, mask, g, fp.r_pow2, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t vp = sh_acc_tail[m] + carry + static_cast<int64_t>(half_u);
                const uint32_t um = static_cast<uint32_t>(vp) & mask;
                carry = vp >> g;
                sh_u_tail[m] = um;
                if (m < 2) { low_val |= (static_cast<uint64_t>(um) << (m * g)); r_pow <<= g; }
                else { high_min &= (um == 0u); high_max &= (um == mask); }
            }
            if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
            else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
            else               mp = FastCarryMap{carry,        INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NumWarps > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap a = warp_agg[0];
            #pragma unroll 1
            for (int w = 1; w < num_warps; ++w) { a = compose_fcm(a, warp_agg[w]); warp_agg[w] = a; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }

    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);

    int64_t cin_blk = 0ll;
    if constexpr (UseDlb) {
        if (tid == active_threads - 1) {
            sh_cin_blk = dlb_resolve_cta(dlb, blk, gen, total_incl);
        }
        __syncthreads();
        cin_blk = sh_cin_blk;
    } else {
        if (tid == active_threads - 1) block_maps[blk] = total_incl;
    }

    // Phase 5: Branchless apply-cin + direct coalesced int4 STG.E.128 (0 SMEM store round-trip, 0 final barrier!)
    if (tid < active_threads) {
        int64_t cin = cin_blk;
        if (tid > 0) {
            if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_blk);
            else cin = eval_fcm(prev_in_warp, cin_blk);
        }
        if (is_full4) {
            const int64_t s0 = static_cast<int64_t>(u_reg[0]) + cin;
            const int32_t d0 = static_cast<int32_t>(static_cast<uint32_t>(s0) & mask) - half_i;
            const int64_t s1 = static_cast<int64_t>(u_reg[1]) + (s0 >> g);
            const int32_t d1 = static_cast<int32_t>(static_cast<uint32_t>(s1) & mask) - half_i;
            const int64_t s2 = static_cast<int64_t>(u_reg[2]) + (s1 >> g);
            const int32_t d2 = static_cast<int32_t>(static_cast<uint32_t>(s2) & mask) - half_i;
            const int32_t d3 = static_cast<int32_t>((u_reg[3] + static_cast<uint32_t>(s2 >> g)) & mask) - half_i;
            reinterpret_cast<int4*>(u_out)[(b_start + t_start) >> 2] = make_int4(d0, d1, d2, d3);
        } else {
            const int seg_len = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t val = static_cast<int64_t>(sh_u_tail[m]) + cin;
                const uint32_t u = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
                u_out[b_start + t_start + m] = static_cast<int32_t>(u) - half_i;
            }
        }
    }
}

// ==================== KERNEL 1B/1C: R2 SPLIT SINGLE-CRT EXTRACT_M0 + ZERO-SMEM-TERM STEP-0 FOLD ====================
// Eliminates redundant 2x CRT on [0, b), eliminates sh_vp SMEM & 2 extra barriers, eliminates non-sliding eval_vprime CALLs!
template<bool ThreeDigit, int BlockLimbs>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : ((BlockLimbs == 512) ? 6 : 8))
void paps_extract_m0_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    int32_t* __restrict__ m0_out, int m0_len, int num_blocks, TrinomialFoldParams fp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int H = ThreeDigit ? 4 : 5;
    const int blk = blockIdx.x;
    if (blk >= num_blocks) return;
    const int tid = threadIdx.x;

    __shared__ uint64_t sh_u[BlockLimbs + 16];
    int b_start = 0, b_end = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, m0_len, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = max(1, min(BlockThreads, b_len >> 2));
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    const int load_n = b_len + H;
    #pragma unroll 1
    for (int i = tid; i < load_n; i += BlockThreads) {
        sh_u[swiz64_4(i)] = crt2_biased(r0, r1, b_start - H + i, fp.coeff_count, fp.bias_u64, fp.neg_shift_u64);
    }
    __syncthreads();

    const int g = fp.g;
    const uint32_t mask = fp.mask, half_u = fp.half_u;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int32_t bpi = static_cast<int32_t>(fp.Bp);

    if (is_full4) {
        const int g2 = g << 1, g3 = g2 + g;
        const int p0 = t_start + H;
        uint64_t u_m4 = sh_u[swiz64_4(p0 - 4)];
        uint64_t u_m3 = sh_u[swiz64_4(p0 - 3)];
        uint64_t u_m2 = sh_u[swiz64_4(p0 - 2)];
        uint64_t u_m1 = sh_u[swiz64_4(p0 - 1)];
        uint64_t s_m2, s_m1;
        if constexpr (ThreeDigit) {
            s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + (u_m4 >> g2);
            s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + (u_m3 >> g2);
        } else {
            const uint64_t u_m5 = sh_u[swiz64_4(p0 - 5)];
            s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + ((u_m4 >> g2) & mask) + (u_m5 >> g3);
            s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + ((u_m3 >> g2) & mask) + (u_m4 >> g3);
        }
        const int32_t v_m1 = static_cast<int32_t>((s_m1 & mask) + (s_m2 >> g)) - bpi;
        int32_t q_prev = (v_m1 + half_i) >> g;
        int32_t out4[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint64_t u_c = sh_u[swiz64_4(p0 + m)];
            uint64_t s_c;
            if constexpr (ThreeDigit) {
                s_c = (u_c & mask) + ((u_m1 >> g) & mask) + (u_m2 >> g2);
            } else {
                s_c = (u_c & mask) + ((u_m1 >> g) & mask) + ((u_m2 >> g2) & mask) + (u_m3 >> g3);
            }
            const int32_t v_c = static_cast<int32_t>((s_c & mask) + (s_m1 >> g)) - bpi;
            const int32_t q_c = (v_c + half_i) >> g;
            out4[m] = (v_c - (q_c << g)) + q_prev;
            q_prev = q_c; s_m1 = s_c;
            u_m3 = u_m2; u_m2 = u_m1; u_m1 = u_c;
        }
        reinterpret_cast<int4*>(m0_out)[(b_start + t_start) >> 2] = make_int4(out4[0], out4[1], out4[2], out4[3]);
    } else if (tid < active_threads) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) {
            m0_out[b_start + t_start + m] = eval_vprime_swiz<ThreeDigit>(sh_u, t_start + m, g, mask, half_u, bpi);
        }
    }
}

template<bool ThreeDigit, int BlockLimbs, bool UseDlb>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : ((BlockLimbs == 512) ? 6 : 8))
void paps_crt_step0_from_m0_kernel(
    const uint32_t* __restrict__ r0, const uint32_t* __restrict__ r1,
    const int32_t* __restrict__ m0_in,
    int32_t* __restrict__ u_out, FastCarryMap* __restrict__ block_maps,
    DlbState dlb, int out_len, int num_blocks, TrinomialFoldParams fp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    constexpr int H = ThreeDigit ? 4 : 5;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint64_t sh_u[BlockLimbs + 16];
    __shared__ int64_t  sh_acc_tail[8];
    __shared__ uint32_t sh_u_tail[8];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];
    __shared__ int sh_blk;
    __shared__ uint64_t sh_gen;
    __shared__ int64_t sh_cin_blk;

    int blk = blockIdx.x;
    uint64_t gen = 0ULL;
    if constexpr (UseDlb) {
        if (tid == 0) {
            const uint64_t tk = atomicAdd(reinterpret_cast<unsigned long long*>(dlb.ticket), 1ULL);
            uint64_t g_v = 0ULL; int b_v = 0;
            divmod_ticket(tk, dlb.fd_nb, g_v, b_v);
            sh_gen = g_v; sh_blk = b_v;
        }
        __syncthreads();
        blk = sh_blk; gen = sh_gen;
    }
    if (blk >= num_blocks) return;

    int b_start = 0, b_end = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, out_len, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = max(1, min(BlockThreads, b_len >> 2));
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    const int g = fp.g;
    const uint32_t mask = fp.mask, half_u = fp.half_u;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int32_t bpi = static_cast<int32_t>(fp.Bp);
    const int b = fp.b_limbs;

    int64_t a0 = 0ll, a1 = 0ll, a2 = 0ll, a3 = 0ll;
    if (tid == active_threads - 1 && !is_full4) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) sh_acc_tail[m] = 0ll;
    }

    // Phase 1: Single-pass sliding CRT for Hi window (j + b in [b, L0)) — 0 sh_vp, 0 extra barriers!
    if (b_start + b < fp.L0) {
        const int k_base = b_start + b;
        const int load_n = b_len + H;
        #pragma unroll 1
        for (int i = tid; i < load_n; i += BlockThreads) {
            sh_u[swiz64_4(i)] = crt2_biased(r0, r1, k_base - H + i, fp.coeff_count, fp.bias_u64, fp.neg_shift_u64);
        }
        __syncthreads();

        if (is_full4) {
            const int g2 = g << 1, g3 = g2 + g;
            const int p0 = t_start + H;
            uint64_t u_m4 = sh_u[swiz64_4(p0 - 4)];
            uint64_t u_m3 = sh_u[swiz64_4(p0 - 3)];
            uint64_t u_m2 = sh_u[swiz64_4(p0 - 2)];
            uint64_t u_m1 = sh_u[swiz64_4(p0 - 1)];
            uint64_t s_m2, s_m1;
            if constexpr (ThreeDigit) {
                s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + (u_m4 >> g2);
                s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + (u_m3 >> g2);
            } else {
                const uint64_t u_m5 = sh_u[swiz64_4(p0 - 5)];
                s_m2 = (u_m2 & mask) + ((u_m3 >> g) & mask) + ((u_m4 >> g2) & mask) + (u_m5 >> g3);
                s_m1 = (u_m1 & mask) + ((u_m2 >> g) & mask) + ((u_m3 >> g2) & mask) + (u_m4 >> g3);
            }
            const int32_t v_m1 = static_cast<int32_t>((s_m1 & mask) + (s_m2 >> g)) - bpi;
            int32_t q_prev = (v_m1 + half_i) >> g;
            int32_t out4[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint64_t u_c = sh_u[swiz64_4(p0 + m)];
                uint64_t s_c;
                if constexpr (ThreeDigit) {
                    s_c = (u_c & mask) + ((u_m1 >> g) & mask) + (u_m2 >> g2);
                } else {
                    s_c = (u_c & mask) + ((u_m1 >> g) & mask) + ((u_m2 >> g2) & mask) + (u_m3 >> g3);
                }
                const int32_t v_c = static_cast<int32_t>((s_c & mask) + (s_m1 >> g)) - bpi;
                const int32_t q_c = (v_c + half_i) >> g;
                out4[m] = (v_c - (q_c << g)) + q_prev;
                q_prev = q_c; s_m1 = s_c;
                u_m3 = u_m2; u_m2 = u_m1; u_m1 = u_c;
            }
            const int gk = k_base + t_start;
            if (gk + 4 <= fp.L0) {
                a0 += out4[0]; a1 += out4[1]; a2 += out4[2]; a3 += out4[3];
            } else {
                if (gk + 0 < fp.L0) a0 += out4[0];
                if (gk + 1 < fp.L0) a1 += out4[1];
                if (gk + 2 < fp.L0) a2 += out4[2];
                if (gk + 3 < fp.L0) a3 += out4[3];
            }
        } else if (tid < active_threads) {
            const int seg_len = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                if (k_base + t_start + m < fp.L0)
                    sh_acc_tail[m] += static_cast<int64_t>(eval_vprime_swiz<ThreeDigit>(sh_u, t_start + m, g, mask, half_u, bpi));
            }
        }
    }

    // Phases 2 & 3: 0-SMEM aligned int4 LDG from L2-hot m0_in[0..b-1] + mad.wide.s32!
    if (is_full4) {
        const int j0 = b_start + t_start;
        if (fp.D2 > 0 && b_end > fp.q2 && b_start < fp.q2 + b + fp.D2 - 1) {
            int32_t v2[8];
            load_window8_ldg(m0_in, j0 - fp.q2 - (fp.D2 - 1), 0, b, fp.D2, v2);
            accum_term_full4_regs(v2, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4, a0, a1, a2, a3);
        }
        if (fp.D1 > 0 && b_end > fp.q1 && b_start < fp.q1 + b + fp.D1 - 1) {
            int32_t v1[8];
            load_window8_ldg(m0_in, j0 - fp.q1 - (fp.D1 - 1), 0, b, fp.D1, v1);
            accum_term_full4_regs(v1, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4, a0, a1, a2, a3);
        }
    } else if (tid < active_threads) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) {
            const int j = b_start + t_start + m;
            int64_t acc = sh_acc_tail[m];
            if (fp.D2 > 0) {
                const int p0 = j - fp.q2 - (fp.D2 - 1);
                auto rd = [&](int k) -> int32_t { return (k >= 0 && k < b) ? __ldg(&m0_in[k]) : 0; };
                acc = mad_s32_wide(acc, fp.R2_0, rd(p0));
                if (fp.D2 > 1) { acc = mad_s32_wide(acc, fp.R2_1, rd(p0 + 1));
                if (fp.D2 > 2) { acc = mad_s32_wide(acc, fp.R2_2, rd(p0 + 2));
                if (fp.D2 > 3) { acc = mad_s32_wide(acc, fp.R2_3, rd(p0 + 3));
                if (fp.D2 > 4) { acc = mad_s32_wide(acc, fp.R2_4, rd(p0 + 4)); }}}}
            }
            if (fp.D1 > 0) {
                const int p0 = j - fp.q1 - (fp.D1 - 1);
                auto rd = [&](int k) -> int32_t { return (k >= 0 && k < b) ? __ldg(&m0_in[k]) : 0; };
                acc = mad_s32_wide(acc, fp.R1_0, rd(p0));
                if (fp.D1 > 1) { acc = mad_s32_wide(acc, fp.R1_1, rd(p0 + 1));
                if (fp.D1 > 2) { acc = mad_s32_wide(acc, fp.R1_2, rd(p0 + 2));
                if (fp.D1 > 3) { acc = mad_s32_wide(acc, fp.R1_3, rd(p0 + 3));
                if (fp.D1 > 4) { acc = mad_s32_wide(acc, fp.R1_4, rd(p0 + 4)); }}}}
            }
            sh_acc_tail[m] = acc;
        }
    }

    // Phase 4: Local carry normalize + FastCarryMap warp/block scan
    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0ll;
        if (is_full4) {
            const int64_t vp0 = a0 + static_cast<int64_t>(half_u);
            u_reg[0] = static_cast<uint32_t>(vp0) & mask; carry = vp0 >> g;
            const int64_t vp1 = a1 + carry + static_cast<int64_t>(half_u);
            u_reg[1] = static_cast<uint32_t>(vp1) & mask; carry = vp1 >> g;
            const int64_t vp2 = a2 + carry + static_cast<int64_t>(half_u);
            u_reg[2] = static_cast<uint32_t>(vp2) & mask; carry = vp2 >> g;
            const int64_t vp3 = a3 + carry + static_cast<int64_t>(half_u);
            u_reg[3] = static_cast<uint32_t>(vp3) & mask; carry = vp3 >> g;
            build_fcm_pow2_u4(u_reg, carry, mask, g, fp.r_pow2, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t vp = sh_acc_tail[m] + carry + static_cast<int64_t>(half_u);
                const uint32_t um = static_cast<uint32_t>(vp) & mask;
                carry = vp >> g;
                sh_u_tail[m] = um;
                if (m < 2) { low_val |= (static_cast<uint64_t>(um) << (m * g)); r_pow <<= g; }
                else { high_min &= (um == 0u); high_max &= (um == mask); }
            }
            if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
            else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
            else               mp = FastCarryMap{carry,        INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NumWarps > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap a = warp_agg[0];
            #pragma unroll 1
            for (int w = 1; w < num_warps; ++w) { a = compose_fcm(a, warp_agg[w]); warp_agg[w] = a; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }

    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);

    int64_t cin_blk = 0ll;
    if constexpr (UseDlb) {
        if (tid == active_threads - 1) {
            sh_cin_blk = dlb_resolve_cta(dlb, blk, gen, total_incl);
        }
        __syncthreads();
        cin_blk = sh_cin_blk;
    } else {
        if (tid == active_threads - 1) block_maps[blk] = total_incl;
    }

    if (tid < active_threads) {
        int64_t cin = cin_blk;
        if (tid > 0) {
            if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_blk);
            else cin = eval_fcm(prev_in_warp, cin_blk);
        }
        if (is_full4) {
            const int64_t s0 = static_cast<int64_t>(u_reg[0]) + cin;
            const int32_t d0 = static_cast<int32_t>(static_cast<uint32_t>(s0) & mask) - half_i;
            const int64_t s1 = static_cast<int64_t>(u_reg[1]) + (s0 >> g);
            const int32_t d1 = static_cast<int32_t>(static_cast<uint32_t>(s1) & mask) - half_i;
            const int64_t s2 = static_cast<int64_t>(u_reg[2]) + (s1 >> g);
            const int32_t d2 = static_cast<int32_t>(static_cast<uint32_t>(s2) & mask) - half_i;
            const int32_t d3 = static_cast<int32_t>((u_reg[3] + static_cast<uint32_t>(s2 >> g)) & mask) - half_i;
            reinterpret_cast<int4*>(u_out)[(b_start + t_start) >> 2] = make_int4(d0, d1, d2, d3);
        } else {
            const int seg_len = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t val = static_cast<int64_t>(sh_u_tail[m]) + cin;
                const uint32_t u = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
                u_out[b_start + t_start + m] = static_cast<int32_t>(u) - half_i;
            }
        }
    }
}

// ==================== KERNEL 2: ZERO-SPILL, 0-SMEM STEP s >= 1 FOLD ====================
// Direct aligned int4 L1/L2 register-sliding loads + mad.wide.s32 + direct int4 STG.E.128!
// SMEM drops 4352 B -> ~256 B, LDS drops 349 -> 0, window barriers drop 8 -> 0, STACK=0, L/SL=0, CALL=0!
template<int BlockLimbs, bool SubConst, bool UseDlb>
__global__ __launch_bounds__(BlockLimbs >> 2, (BlockLimbs == 1024) ? 4 : ((BlockLimbs == 512) ? 6 : 8))
void paps_step_fold_kernel(
    const int32_t* __restrict__ u_in, int in_len,
    const int32_t* __restrict__ sub_arr,
    int32_t* __restrict__ u_out, FastCarryMap* __restrict__ block_maps,
    DlbState dlb, int out_len, int num_blocks, TrinomialFoldParams fp) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if !PAPS_OPT_ZERO_SMEM_STEP
    alignas(16) __shared__ int32_t sh_w[BlockLimbs + 8];
#endif
    __shared__ int64_t  sh_acc_tail[8];
    __shared__ uint32_t sh_u_tail[8];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];
    __shared__ int sh_blk;
    __shared__ uint64_t sh_gen;
    __shared__ int64_t sh_cin_blk;

    int blk = blockIdx.x;
    uint64_t gen = 0ULL;
    if constexpr (UseDlb) {
        if (tid == 0) {
            const uint64_t tk = atomicAdd(reinterpret_cast<unsigned long long*>(dlb.ticket), 1ULL);
            uint64_t g_v = 0ULL; int b_v = 0;
            divmod_ticket(tk, dlb.fd_nb, g_v, b_v);
            sh_gen = g_v; sh_blk = b_v;
        }
        __syncthreads();
        blk = sh_blk; gen = sh_gen;
    }
    if (blk >= num_blocks) return;

    int b_start = 0, b_end = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, out_len, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);

    const int g = fp.g;
    const uint32_t mask = fp.mask, half_u = fp.half_u;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const int b = fp.b_limbs;
    const int m_lim = min(b, in_len);

    int64_t a0 = 0ll, a1 = 0ll, a2 = 0ll, a3 = 0ll;

#if PAPS_OPT_ZERO_SMEM_STEP
    if (is_full4) {
        const int j0 = b_start + t_start;
        // 1. Hi window: u_in[j + b] for j + b in [b, in_len)
        if (b_start + b < in_len) {
            int32_t vh[8];
            load_window8_ldg(u_in, j0 + b, b, in_len, 1, vh);
            a0 += vh[0]; a1 += vh[1]; a2 += vh[2]; a3 += vh[3];
        }
        // 2. Term 2 window
        if (fp.D2 > 0 && b_end > fp.q2 && b_start < fp.q2 + m_lim + fp.D2 - 1) {
            int32_t v2[8];
            load_window8_ldg(u_in, j0 - fp.q2 - (fp.D2 - 1), 0, m_lim, fp.D2, v2);
            accum_term_full4_regs(v2, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4, a0, a1, a2, a3);
        }
        // 3. Term 1 window
        if (fp.D1 > 0 && b_end > fp.q1 && b_start < fp.q1 + m_lim + fp.D1 - 1) {
            int32_t v1[8];
            load_window8_ldg(u_in, j0 - fp.q1 - (fp.D1 - 1), 0, m_lim, fp.D1, v1);
            accum_term_full4_regs(v1, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4, a0, a1, a2, a3);
        }
        if constexpr (SubConst) {
            const int4 sv = __ldg(reinterpret_cast<const int4*>(sub_arr + j0));
            a0 -= sv.x; a1 -= sv.y; a2 -= sv.z; a3 -= sv.w;
        }
    } else if (tid < active_threads) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) {
            const int j = b_start + t_start + m;
            int64_t acc = (j + b < in_len) ? static_cast<int64_t>(__ldg(&u_in[j + b])) : 0ll;
            if (fp.D2 > 0) {
                const int p0 = j - fp.q2 - (fp.D2 - 1);
                auto rd = [&](int k) -> int32_t { return (k >= 0 && k < m_lim) ? __ldg(&u_in[k]) : 0; };
                acc = mad_s32_wide(acc, fp.R2_0, rd(p0));
                if (fp.D2 > 1) { acc = mad_s32_wide(acc, fp.R2_1, rd(p0 + 1));
                if (fp.D2 > 2) { acc = mad_s32_wide(acc, fp.R2_2, rd(p0 + 2));
                if (fp.D2 > 3) { acc = mad_s32_wide(acc, fp.R2_3, rd(p0 + 3));
                if (fp.D2 > 4) { acc = mad_s32_wide(acc, fp.R2_4, rd(p0 + 4)); }}}}
            }
            if (fp.D1 > 0) {
                const int p0 = j - fp.q1 - (fp.D1 - 1);
                auto rd = [&](int k) -> int32_t { return (k >= 0 && k < m_lim) ? __ldg(&u_in[k]) : 0; };
                acc = mad_s32_wide(acc, fp.R1_0, rd(p0));
                if (fp.D1 > 1) { acc = mad_s32_wide(acc, fp.R1_1, rd(p0 + 1));
                if (fp.D1 > 2) { acc = mad_s32_wide(acc, fp.R1_2, rd(p0 + 2));
                if (fp.D1 > 3) { acc = mad_s32_wide(acc, fp.R1_3, rd(p0 + 3));
                if (fp.D1 > 4) { acc = mad_s32_wide(acc, fp.R1_4, rd(p0 + 4)); }}}}
            }
            if constexpr (SubConst) acc -= static_cast<int64_t>(__ldg(&sub_arr[j]));
            sh_acc_tail[m] = acc;
        }
    }
#else
    if (tid == active_threads - 1 && !is_full4) {
        const int seg_len = t_end - t_start;
        #pragma unroll 1
        for (int m = 0; m < seg_len; ++m) sh_acc_tail[m] = 0ll;
    }
    auto load_int_win = [&](int k_base, int win_len, int lo, int hi) {
        #pragma unroll 1
        for (int i = tid; i < win_len; i += BlockThreads) {
            const int idx = k_base + i;
            sh_w[i] = (idx >= lo && idx < hi) ? __ldg(&u_in[idx]) : 0;
        }
        __syncthreads();
    };
    if (b_start + b < in_len) {
        load_int_win(b_start + b, b_len, b, in_len);
        if (is_full4) { const int4 v = reinterpret_cast<const int4*>(sh_w)[tid]; a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w; }
        else if (tid < active_threads) {
            const int sl = t_end - t_start;
            #pragma unroll 1
            for (int m=0;m<sl;++m) sh_acc_tail[m] += sh_w[t_start+m];
        }
        __syncthreads();
    }
    if (fp.D2 > 0 && b_end > fp.q2 && b_start < fp.q2 + m_lim + fp.D2 - 1) {
        load_int_win(b_start - fp.q2 - (fp.D2 - 1), b_len + fp.D2 - 1, 0, m_lim);
        if (is_full4) accum_term_full4_smem(sh_w, tid, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4, a0, a1, a2, a3);
        else if (tid < active_threads) {
            const int sl = t_end - t_start;
            #pragma unroll 1
            for (int m=0;m<sl;++m) sh_acc_tail[m] += dot_term_tail_smem(sh_w, t_start+m, fp.D2, fp.R2_0, fp.R2_1, fp.R2_2, fp.R2_3, fp.R2_4);
        }
        __syncthreads();
    }
    if (fp.D1 > 0 && b_end > fp.q1 && b_start < fp.q1 + m_lim + fp.D1 - 1) {
        load_int_win(b_start - fp.q1 - (fp.D1 - 1), b_len + fp.D1 - 1, 0, m_lim);
        if (is_full4) accum_term_full4_smem(sh_w, tid, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4, a0, a1, a2, a3);
        else if (tid < active_threads) {
            const int sl = t_end - t_start;
            #pragma unroll 1
            for (int m=0;m<sl;++m) sh_acc_tail[m] += dot_term_tail_smem(sh_w, t_start+m, fp.D1, fp.R1_0, fp.R1_1, fp.R1_2, fp.R1_3, fp.R1_4);
        }
        __syncthreads();
    }
    if constexpr (SubConst) {
        if (is_full4) { const int4 sv = __ldg(reinterpret_cast<const int4*>(sub_arr + b_start + t_start)); a0 -= sv.x; a1 -= sv.y; a2 -= sv.z; a3 -= sv.w; }
        else if (tid < active_threads) {
            const int sl = t_end - t_start;
            #pragma unroll 1
            for (int m=0;m<sl;++m) sh_acc_tail[m] -= __ldg(&sub_arr[b_start+t_start+m]);
        }
    }
#endif

    // Local carry normalize + FastCarryMap warp/block scan
    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0ll;
        if (is_full4) {
            const int64_t vp0 = a0 + static_cast<int64_t>(half_u);
            u_reg[0] = static_cast<uint32_t>(vp0) & mask; carry = vp0 >> g;
            const int64_t vp1 = a1 + carry + static_cast<int64_t>(half_u);
            u_reg[1] = static_cast<uint32_t>(vp1) & mask; carry = vp1 >> g;
            const int64_t vp2 = a2 + carry + static_cast<int64_t>(half_u);
            u_reg[2] = static_cast<uint32_t>(vp2) & mask; carry = vp2 >> g;
            const int64_t vp3 = a3 + carry + static_cast<int64_t>(half_u);
            u_reg[3] = static_cast<uint32_t>(vp3) & mask; carry = vp3 >> g;
            build_fcm_pow2_u4(u_reg, carry, mask, g, fp.r_pow2, mp);
        } else {
            const int seg_len = t_end - t_start;
            bool high_min = true, high_max = true;
            uint64_t low_val = 0, r_pow = 1;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t vp = sh_acc_tail[m] + carry + static_cast<int64_t>(half_u);
                const uint32_t um = static_cast<uint32_t>(vp) & mask;
                carry = vp >> g;
                sh_u_tail[m] = um;
                if (m < 2) { low_val |= (static_cast<uint64_t>(um) << (m * g)); r_pow <<= g; }
                else { high_min &= (um == 0u); high_max &= (um == mask); }
            }
            if (high_min)      mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(low_val)};
            else if (high_max) mp = FastCarryMap{carry,        static_cast<int64_t>(r_pow - low_val)};
            else               mp = FastCarryMap{carry,        INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NumWarps > 1) {
        const int num_warps = (active_threads + 31) >> 5;
        const int last_lane = min(31, active_threads - 1 - (warp << 5));
        if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap a = warp_agg[0];
            #pragma unroll 1
            for (int w = 1; w < num_warps; ++w) { a = compose_fcm(a, warp_agg[w]); warp_agg[w] = a; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }

    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);

    int64_t cin_blk = 0ll;
    if constexpr (UseDlb) {
        if (tid == active_threads - 1) {
            sh_cin_blk = dlb_resolve_cta(dlb, blk, gen, total_incl);
        }
        __syncthreads();
        cin_blk = sh_cin_blk;
    } else {
        if (tid == active_threads - 1) block_maps[blk] = total_incl;
    }

    if (tid < active_threads) {
        int64_t cin = cin_blk;
        if (tid > 0) {
            if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, cin_blk);
            else cin = eval_fcm(prev_in_warp, cin_blk);
        }
        if (is_full4) {
            const int64_t s0 = static_cast<int64_t>(u_reg[0]) + cin;
            const int32_t d0 = static_cast<int32_t>(static_cast<uint32_t>(s0) & mask) - half_i;
            const int64_t s1 = static_cast<int64_t>(u_reg[1]) + (s0 >> g);
            const int32_t d1 = static_cast<int32_t>(static_cast<uint32_t>(s1) & mask) - half_i;
            const int64_t s2 = static_cast<int64_t>(u_reg[2]) + (s1 >> g);
            const int32_t d2 = static_cast<int32_t>(static_cast<uint32_t>(s2) & mask) - half_i;
            const int32_t d3 = static_cast<int32_t>((u_reg[3] + static_cast<uint32_t>(s2 >> g)) & mask) - half_i;
            reinterpret_cast<int4*>(u_out)[(b_start + t_start) >> 2] = make_int4(d0, d1, d2, d3);
        } else {
            const int seg_len = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < seg_len; ++m) {
                const int64_t val = static_cast<int64_t>(sh_u_tail[m]) + cin;
                const uint32_t u = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
                u_out[b_start + t_start + m] = static_cast<int32_t>(u) - half_i;
            }
        }
    }
}

// ==================== KERNELS 3A/3B: STANDALONE RESOLVE (when PAPS_OPT_DLB_RESOLVE=0 or Lucas) ====================
template<int BlockLimbs>
__global__ __launch_bounds__(512, 2)
void paps_resolve_linear_kernel(
    int32_t* __restrict__ digits_i32, const FastCarryMap* __restrict__ block_maps,
    int total_len, int num_blocks, int g, uint32_t mask, uint32_t half_u) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int32_t half_i = static_cast<int32_t>(half_u);
    const bool two_per_t = (num_blocks > 512);
    const int b0 = two_per_t ? (tid << 1) : tid;
    const int active_t = two_per_t ? ((num_blocks + 1) >> 1) : num_blocks;
    const int num_warps = (active_t + 31) >> 5;
    __shared__ FastCarryMap warp_agg[16];

    FastCarryMap m0 = (b0 < num_blocks) ? block_maps[b0] : FastCarryMap{0ll, INT64_MAX};
    FastCarryMap v = m0;
    if (two_per_t && (b0 + 1) < num_blocks) v = compose_fcm(m0, block_maps[b0 + 1]);

    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_t - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_t) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);

    if (tid < active_t) {
        int64_t cin = 0ll;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ll);
        auto patch_blk = [&](int blk, int64_t c_in) {
            if (c_in == 0ll) return;
            int bs = 0, be = 0;
            paps_block_bounds<BlockLimbs>(blk, num_blocks, total_len, bs, be);
            #pragma unroll 1
            for (int i = bs; i < be && c_in != 0ll; ++i) {
                const int64_t vp = static_cast<int64_t>(digits_i32[i]) + c_in + static_cast<int64_t>(half_u);
                const uint32_t u = static_cast<uint32_t>(vp) & mask;
                c_in = vp >> g;
                digits_i32[i] = static_cast<int32_t>(u) - half_i;
            }
        };
        patch_blk(b0, cin);
        if (two_per_t && (b0 + 1) < num_blocks) {
            patch_blk(b0 + 1, eval_fcm(m0, cin));
        }
    }
}

__global__ __launch_bounds__(512, 2)
void paps_resolve_cin_split_kernel(
    const FastCarryMap* __restrict__ block_maps, int64_t* __restrict__ block_cin_out,
    int num_blocks, int chunk, int active_chunks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int start = tid * chunk;
    const int end = min(num_blocks, start + chunk);
    const int num_warps = (active_chunks + 31) >> 5;
    __shared__ FastCarryMap warp_agg[16];

    FastCarryMap v{0ll, INT64_MAX};
    if (start < end) {
        v = block_maps[start];
        #pragma unroll 1
        for (int i = start + 1; i < end; ++i) v = compose_fcm(v, block_maps[i]);
    }
    FastCarryMap wscan = warp_scan_fcm(v, lane);
    const int last_lane = min(31, active_chunks - 1 - (warp << 5));
    if (warp < num_warps && lane == last_lane) warp_agg[warp] = wscan;
    __syncthreads();

    FastCarryMap wa = (warp == 0 && lane < num_warps) ? warp_agg[lane] : FastCarryMap{0ll, INT64_MAX};
    wa = warp_scan_fcm(wa, lane);
    if (warp == 0 && lane < num_warps) warp_agg[lane] = wa;
    __syncthreads();

    FastCarryMap total_incl = (warp > 0 && tid < active_chunks) ? compose_fcm(warp_agg[warp - 1], wscan) : wscan;
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);
    if (start < end) {
        int64_t cin = 0ll;
        if (tid > 0) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ll);
        #pragma unroll 1
        for (int i = start; i < end; ++i) {
            block_cin_out[i] = cin;
            if (i + 1 < end) cin = eval_fcm(block_maps[i], cin);
        }
    }
}

template<int BlockLimbs>
__global__ __launch_bounds__(64, 8)
void paps_patch_blocks_kernel(
    int32_t* __restrict__ digits_i32, const int64_t* __restrict__ block_cin,
    int total_len, int num_blocks, int g, uint32_t mask, uint32_t half_u) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks) return;
    int64_t c_in = block_cin[blk];
    if (c_in == 0ll) return;
    const int32_t half_i = static_cast<int32_t>(half_u);
    int bs = 0, be = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, total_len, bs, be);
    #pragma unroll 1
    for (int i = bs; i < be && c_in != 0ll; ++i) {
        const int64_t vp = static_cast<int64_t>(digits_i32[i]) + c_in + static_cast<int64_t>(half_u);
        const uint32_t u = static_cast<uint32_t>(vp) & mask;
        c_in = vp >> g;
        digits_i32[i] = static_cast<int32_t>(u) - half_i;
    }
}

// ==================== KERNELS 4A/4B: LUCAS CONDITIONAL +/- SPARSE N (0-SMEM, CTA-UNIFORM GATED!) ====================
__global__ void paps_check_bound_kernel(
    const int32_t* __restrict__ x, int active, int g, int64_t thresh_top2, int32_t* __restrict__ d_sign) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int64_t v = static_cast<int64_t>(x[active - 1]);
    if (active >= 2) v = (v << g) + static_cast<int64_t>(x[active - 2]);
    int32_t sg = 0;
    if (v > thresh_top2) sg = -1;
    else if (v < -thresh_top2) sg = +1;
    *d_sign = sg;
}

template<int BlockLimbs>
__global__ __launch_bounds__(BlockLimbs >> 2, 6)
void paps_add_sparse_n_inplace_kernel(
    int32_t* __restrict__ x, FastCarryMap* __restrict__ block_maps,
    int active, int num_blocks, int g, uint32_t mask, uint32_t half_u, uint64_t r_pow2,
    const int32_t* __restrict__ d_sign_ptr,
    int q1_n, int D1_n, int q2_n, int D2_n, int s2_n, int c_n,
    uint32_t N1_0, uint32_t N1_1, uint32_t N1_2, uint32_t N1_3, uint32_t N1_4,
    uint32_t N2_0, uint32_t N2_1, uint32_t N2_2, uint32_t N2_3, uint32_t N2_4) {
    constexpr int BlockThreads = BlockLimbs >> 2;
    constexpr int NumWarps = BlockThreads >> 5;
    const int blk = blockIdx.x;
    if (blk >= num_blocks) return;
    const int add_n_sign = *d_sign_ptr;
    if (add_n_sign == 0) {
        if (threadIdx.x == 0) block_maps[blk] = FastCarryMap{0ll, INT64_MAX};
        return;
    }

    int b_start = 0, b_end = 0;
    paps_block_bounds<BlockLimbs>(blk, num_blocks, active, b_start, b_end);
    const int b_len = b_end - b_start;
    const int active_threads = min(BlockThreads, b_len >> 2);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t_start = tid << 2;
    const int t_end = (tid + 1 == active_threads) ? b_len : (t_start + 4);
    const bool is_full4 = (tid < active_threads) && (t_end - t_start == 4);
    const int32_t half_i = static_cast<int32_t>(half_u);

    // CTA-uniform check: 99% of blocks don't touch c_n, N1, or N2 -> instant skip!
    const bool blk_has_n = (b_start == 0) ||
                           (b_end > q1_n && b_start < q1_n + D1_n) ||
                           (D2_n > 0 && b_end > q2_n && b_start < q2_n + D2_n);
    if (!blk_has_n) {
        // Compute pure carry-pass-through FCM (check all 4 limbs for 0/mask without modifying x!)
        FastCarryMap mp{0ll, INT64_MAX};
        if (is_full4) {
            const int4 xv = reinterpret_cast<const int4*>(x)[(b_start + t_start) >> 2];
            uint32_t u[4] = {
                static_cast<uint32_t>(xv.x + half_i), static_cast<uint32_t>(xv.y + half_i),
                static_cast<uint32_t>(xv.z + half_i), static_cast<uint32_t>(xv.w + half_i)
            };
            build_fcm_pow2_u4(u, 0ll, mask, g, r_pow2, mp);
        } else if (tid < active_threads) {
            const int sl = t_end - t_start;
            bool hmin = true, hmax = true; uint64_t lv = 0, rp = 1;
            #pragma unroll 1
            for (int m = 0; m < sl; ++m) {
                const uint32_t um = static_cast<uint32_t>(x[b_start + t_start + m] + half_i);
                if (m < 2) { lv |= (static_cast<uint64_t>(um) << (m * g)); rp <<= g; }
                else { hmin &= (um == 0u); hmax &= (um == mask); }
            }
            if (hmin) mp = FastCarryMap{-1ll, -static_cast<int64_t>(lv)};
            else if (hmax) mp = FastCarryMap{0ll, static_cast<int64_t>(rp - lv)};
        }
        __shared__ FastCarryMap warp_agg_s[NumWarps > 1 ? NumWarps : 1];
        FastCarryMap wscan = warp_scan_fcm(mp, lane);
        FastCarryMap tot = wscan;
        if constexpr (NumWarps > 1) {
            const int nw = (active_threads + 31) >> 5;
            const int ll = min(31, active_threads - 1 - (warp << 5));
            if (warp < nw && lane == ll) warp_agg_s[warp] = wscan;
            __syncthreads();
            if (tid == 0) {
                FastCarryMap a = warp_agg_s[0];
                #pragma unroll 1
                for (int w = 1; w < nw; ++w) { a = compose_fcm(a, warp_agg_s[w]); warp_agg_s[w] = a; }
            }
            __syncthreads();
            if (warp > 0 && tid < active_threads) tot = compose_fcm(warp_agg_s[warp - 1], wscan);
        }
        if (tid == active_threads - 1) block_maps[blk] = tot;
        return;
    }

    __shared__ uint32_t sh_u_tail[8];
    __shared__ FastCarryMap warp_agg[NumWarps > 1 ? NumWarps : 1];

    auto n_limb = [&](int idx) -> int64_t {
        int64_t v = (idx == 0) ? static_cast<int64_t>(c_n) : 0ll;
        const int d1 = idx - q1_n;
        if (d1 >= 0 && d1 < D1_n) {
            uint32_t k = (d1==0)?N1_0:((d1==1)?N1_1:((d1==2)?N1_2:((d1==3)?N1_3:N1_4)));
            v += static_cast<int64_t>(k);
        }
        if (D2_n > 0) {
            const int d2 = idx - q2_n;
            if (d2 >= 0 && d2 < D2_n) {
                uint32_t k = (d2==0)?N2_0:((d2==1)?N2_1:((d2==2)?N2_2:((d2==3)?N2_3:N2_4)));
                v += (s2_n > 0) ? static_cast<int64_t>(k) : -static_cast<int64_t>(k);
            }
        }
        return (add_n_sign > 0) ? v : -v;
    };

    uint32_t u_reg[4];
    FastCarryMap mp{0ll, INT64_MAX};
    if (tid < active_threads) {
        int64_t carry = 0ll;
        if (is_full4) {
            const int4 xv = reinterpret_cast<const int4*>(x)[(b_start + t_start) >> 2];
            const int j0 = b_start + t_start;
            const int64_t vp0 = static_cast<int64_t>(xv.x) + n_limb(j0 + 0) + static_cast<int64_t>(half_u);
            u_reg[0] = static_cast<uint32_t>(vp0) & mask; carry = vp0 >> g;
            const int64_t vp1 = static_cast<int64_t>(xv.y) + n_limb(j0 + 1) + carry + static_cast<int64_t>(half_u);
            u_reg[1] = static_cast<uint32_t>(vp1) & mask; carry = vp1 >> g;
            const int64_t vp2 = static_cast<int64_t>(xv.z) + n_limb(j0 + 2) + carry + static_cast<int64_t>(half_u);
            u_reg[2] = static_cast<uint32_t>(vp2) & mask; carry = vp2 >> g;
            const int64_t vp3 = static_cast<int64_t>(xv.w) + n_limb(j0 + 3) + carry + static_cast<int64_t>(half_u);
            u_reg[3] = static_cast<uint32_t>(vp3) & mask; carry = vp3 >> g;
            build_fcm_pow2_u4(u_reg, carry, mask, g, r_pow2, mp);
        } else {
            const int sl = t_end - t_start;
            bool hmin = true, hmax = true; uint64_t lv = 0, rp = 1;
            #pragma unroll 1
            for (int m = 0; m < sl; ++m) {
                const int idx = b_start + t_start + m;
                const int64_t vp = static_cast<int64_t>(x[idx]) + n_limb(idx) + carry + static_cast<int64_t>(half_u);
                const uint32_t um = static_cast<uint32_t>(vp) & mask;
                carry = vp >> g;
                sh_u_tail[m] = um;
                if (m < 2) { lv |= (static_cast<uint64_t>(um) << (m * g)); rp <<= g; }
                else { hmin &= (um == 0u); hmax &= (um == mask); }
            }
            if (hmin) mp = FastCarryMap{carry - 1ll, -static_cast<int64_t>(lv)};
            else if (hmax) mp = FastCarryMap{carry, static_cast<int64_t>(rp - lv)};
            else mp = FastCarryMap{carry, INT64_MAX};
        }
    }

    FastCarryMap wscan = warp_scan_fcm(mp, lane);
    FastCarryMap total_incl = wscan;
    if constexpr (NumWarps > 1) {
        const int nw = (active_threads + 31) >> 5;
        const int ll = min(31, active_threads - 1 - (warp << 5));
        if (warp < nw && lane == ll) warp_agg[warp] = wscan;
        __syncthreads();
        if (tid == 0) {
            FastCarryMap a = warp_agg[0];
            #pragma unroll 1
            for (int w = 1; w < nw; ++w) { a = compose_fcm(a, warp_agg[w]); warp_agg[w] = a; }
        }
        __syncthreads();
        if (warp > 0 && tid < active_threads) total_incl = compose_fcm(warp_agg[warp - 1], wscan);
    }
    FastCarryMap prev_in_warp = shfl_up_fcm(total_incl, 1);

    if (tid < active_threads) {
        int64_t cin = 0ll;
        if (tid > 0) {
            if constexpr (NumWarps > 1) cin = eval_fcm((lane == 0) ? warp_agg[warp - 1] : prev_in_warp, 0ll);
            else cin = eval_fcm(prev_in_warp, 0ll);
        }
        if (is_full4) {
            const int64_t s0 = static_cast<int64_t>(u_reg[0]) + cin;
            const int32_t d0 = static_cast<int32_t>(static_cast<uint32_t>(s0) & mask) - half_i;
            const int64_t s1 = static_cast<int64_t>(u_reg[1]) + (s0 >> g);
            const int32_t d1 = static_cast<int32_t>(static_cast<uint32_t>(s1) & mask) - half_i;
            const int64_t s2 = static_cast<int64_t>(u_reg[2]) + (s1 >> g);
            const int32_t d2 = static_cast<int32_t>(static_cast<uint32_t>(s2) & mask) - half_i;
            const int32_t d3 = static_cast<int32_t>((u_reg[3] + static_cast<uint32_t>(s2 >> g)) & mask) - half_i;
            reinterpret_cast<int4*>(x)[(b_start + t_start) >> 2] = make_int4(d0, d1, d2, d3);
        } else {
            const int sl = t_end - t_start;
            #pragma unroll 1
            for (int m = 0; m < sl; ++m) {
                const int64_t val = static_cast<int64_t>(sh_u_tail[m]) + cin;
                const uint32_t u = static_cast<uint32_t>(val) & mask;
                cin = val >> g;
                x[b_start + t_start + m] = static_cast<int32_t>(u) - half_i;
            }
        }
        if (tid == active_threads - 1) block_maps[blk] = total_incl;
    }
}

// ==================== HOST <-> BALANCED LIMB CONVERSIONS & O(L) SPARSE MONT-ENCODE ====================

inline void cpp_int_to_balanced_limbs(const cpp_int& val_in, int active, int g, std::vector<int32_t>& out) {
    out.assign(static_cast<size_t>(active), 0);
    if (val_in == 0) return;
    const bool neg = (val_in < 0);
    const cpp_int mag = neg ? -val_in : val_in;
    std::vector<uint32_t> raw;
    raw.reserve(static_cast<size_t>(active) + 2u);
    export_bits(mag, std::back_inserter(raw), static_cast<unsigned>(g), false);
    const int64_t rad = int64_t(1) << g;
    const int64_t half = rad >> 1;
    const int64_t max_d = half - 1;
    int64_t carry = 0;
    for (int i = 0; i < active; ++i) {
        int64_t d = (i < static_cast<int>(raw.size())) ? static_cast<int64_t>(raw[static_cast<size_t>(i)]) : 0ll;
        if (neg) d = -d;
        d += carry;
        carry = 0;
        if (d > max_d) { d -= rad; carry = 1ll; }
        else if (d < -half) { d += rad; carry = -1ll; }
        out[static_cast<size_t>(i)] = static_cast<int32_t>(d);
    }
    if (carry != 0) throw std::runtime_error("cpp_int_to_balanced_limbs overflowed active limbs");
}

inline cpp_int balanced_limbs_to_cpp_int(const std::vector<int32_t>& bal, int g) {
    const int n = static_cast<int>(bal.size());
    const int64_t rad = int64_t(1) << g;
    std::vector<uint32_t> pos(static_cast<size_t>(n), 0u);
    int64_t carry = 0;
    for (int i = 0; i < n; ++i) {
        int64_t v = static_cast<int64_t>(bal[static_cast<size_t>(i)]) + carry;
        if (v < 0) {
            const int64_t borrow = (-v + rad - 1ll) / rad;
            v += borrow * rad;
            carry = -borrow;
        } else {
            carry = v >> g;
            v &= (rad - 1ll);
        }
        pos[static_cast<size_t>(i)] = static_cast<uint32_t>(v);
    }
    cpp_int res = fast_redc::fast_detail::limbs_to_z(pos, g);
    if (carry != 0) res += (cpp_int(carry) << (static_cast<size_t>(n) * static_cast<size_t>(g)));
    return res;
}

// Sparse O(L) multiply q * N where N = k1*2^n1 + s2*k2*2^n2 + c (0 CPU NTTs!)
inline cpp_int sparse_mul_trinomial(const cpp_int& q, const Trinomial& tr) {
    cpp_int res = (q * tr.k1) << tr.n1;
    if (tr.k2 > 0ULL) {
        cpp_int t2 = (q * tr.k2) << tr.n2;
        if (tr.s2 > 0) res += t2;
        else res -= t2;
    }
    if (tr.c > 0) res += q;
    else res -= q;
    return res;
}

// Contraction-guaranteed O(L log L) Newton reciprocal division (fixes P0 exponential error explosion!)
// Proven: z * (n_cur + 1) <= 2^(2*p_next) => diff >= 0 always, |q_est - q_true| <= 1 for ALL N and prec!
inline cpp_int fast_div_mod_cpu(const cpp_int& X_in, const cpp_int& N, const Trinomial* sparse_tr = nullptr) {
    if (X_in >= 0 && X_in < N) return X_in;
    const bool neg = (X_in < 0);
    const cpp_int X = neg ? -X_in : X_in;
    const unsigned bx = boost::multiprecision::msb(X) + 1u;
    const unsigned bn = boost::multiprecision::msb(N) + 1u;
    if (bx < bn) return neg ? cpp_int(N - X) : X;

    const unsigned qbits = bx - bn + 1u;
    cpp_int q = 0;
    if (qbits <= 64u || bn < 4096u) {
        q = X / N;
    } else {
        const unsigned prec = qbits + 16u; // >= 81
        const int sh_n = static_cast<int>(bn) - static_cast<int>(prec);
        const cpp_int N_top = (sh_n >= 0) ? cpp_int(N >> static_cast<unsigned>(sh_n))
                                          : cpp_int(N << static_cast<unsigned>(-sh_n));
        const unsigned ntop_bits = boost::multiprecision::msb(N_top) + 1u;
        unsigned p = 64u;
        const cpp_int n_init = ((ntop_bits > p) ? cpp_int(N_top >> (ntop_bits - p))
                                                : cpp_int(N_top << (p - ntop_bits))) + 1;
        cpp_int z = (cpp_int(1) << (2u * p)) / n_init;
        while (p < prec) {
            const unsigned p_next = std::min(prec, 2u * p - 4u);
            const cpp_int n_cur = ((ntop_bits > p_next) ? cpp_int(N_top >> (ntop_bits - p_next))
                                                        : cpp_int(N_top << (p_next - ntop_bits))) + 1;
            const cpp_int z_up = z << (p_next - p);
            const cpp_int diff = (cpp_int(1) << (2u * p_next)) - fast_redc::fast_mul_cpu(n_cur, z_up);
            z = z_up + (fast_redc::fast_mul_cpu(z_up, diff) >> (2u * p_next));
            p = p_next;
        }
        const int sh_x = static_cast<int>(bn) - 16;
        const cpp_int X_hi = (sh_x >= 0) ? cpp_int(X >> static_cast<unsigned>(sh_x))
                                         : cpp_int(X << static_cast<unsigned>(-sh_x));
        const int total_rshift = 2 * static_cast<int>(prec) + sh_n - sh_x;
        q = fast_redc::fast_mul_cpu(X_hi, z) >> static_cast<unsigned>(total_rshift);
    }
    cpp_int qN = sparse_tr ? sparse_mul_trinomial(q, *sparse_tr) : fast_redc::fast_mul_cpu(q, N);
    cpp_int r = X - qN;
    while (r < 0) { r += N; }
    while (r >= N) { r -= N; }
    if (neg) return (r == 0) ? cpp_int(0) : cpp_int(N - r);
    return r;
}

// Fast O(L) sparse encode a * 2^(mont_shift_bits) mod N centered in (-N/2, N/2] (< 2 ms for 95%+ of candidates!)
inline cpp_int encode_small_to_mont_centered(uint64_t a, const PapsPlan& plan, const cpp_int& N) {
    const uint64_t E = plan.mont_shift_bits;
    const Trinomial& tr = plan.tr;
    cpp_int r = 0;

    // Fast O(L) sparse path when top (qbits + 64) bits of N are purely k1 * 2^n1 (0 CPU NTTs!)
    if (a > 0ULL && E > static_cast<uint64_t>(tr.n1)) {
        const uint64_t qbits = (E - static_cast<uint64_t>(tr.n1)) + paps::bitlen_u64(a);
        const uint64_t gap = (tr.k2 > 0ULL) ? static_cast<uint64_t>(tr.n1 - tr.n2) : static_cast<uint64_t>(tr.n1);
        if (gap > qbits + 72ULL) {
            const cpp_int q = (cpp_int(a) << static_cast<size_t>(E - static_cast<uint64_t>(tr.n1))) / tr.k1;
            const cpp_int X = cpp_int(a) << static_cast<size_t>(E);
            r = X - sparse_mul_trinomial(q, tr);
            while (r < 0) r += N;
            while (r >= N) r -= N;
            if ((r << 1) > N) r -= N;
            return r;
        }
    }
    const cpp_int X = cpp_int(a) << static_cast<size_t>(E);
    r = fast_div_mod_cpu(X, N, &tr);
    if ((r << 1) > N) r -= N;
    return r;
}

// ==================== SHARED PRIMESEEKER ATOMIC LAYOUT CACHE (paps_v2) + CROSS-PROCESS LOCK ====================
struct PapsLayoutChoice {
    int outer_m = 1;
    int pow2_log = 12;
    int tile_log = 11;
    int fold_blk_limbs = 256;
    bool tile_occ3 = false;
    double us_per_sq = 0.0;
};

inline std::mutex& paps_layout_cache_mutex() { static std::mutex m; return m; }
inline std::unordered_map<std::string, PapsLayoutChoice>& paps_layout_mem_cache() {
    static std::unordered_map<std::string, PapsLayoutChoice> mp;
    return mp;
}

inline std::string make_paps_layout_key(const cudaDeviceProp& prop, const PapsPlan& plan, const std::string& mode) {
    std::ostringstream oss;
    oss << "paps_v2|" << gprps_fast::sanitize_gpu_name(prop.name)
        << "|cc" << prop.major << prop.minor
        << "|sm" << prop.multiProcessorCount
        << "|om" << plan.outer_m
        << "|s" << plan.pow2_log
        << "|aom" << plan.alt_om
        << "|t" << plan.t_steps
        << "|dlb" << PAPS_OPT_DLB_RESOLVE
        << "|xm" << PAPS_OPT_EXTRACT_M0
        << "|" << mode;
    return oss.str();
}

inline bool parse_paps_layout_val(const std::string& val, PapsLayoutChoice& out) {
    std::vector<std::string> p;
    size_t pos = 0;
    while (pos <= val.size()) {
        size_t c = val.find(',', pos);
        if (c == std::string::npos) { p.push_back(val.substr(pos)); break; }
        p.push_back(val.substr(pos, c - pos));
        pos = c + 1;
    }
    if (p.size() < 5) return false;
    int om = 0, s = 0, tl = 0, fb = 0, o3 = 0;
    double us = 0.0;
    if (!paps_io::parse_i32_strict(p[0], om) || !paps_io::parse_i32_strict(p[1], s) ||
        !paps_io::parse_i32_strict(p[2], tl) || !paps_io::parse_i32_strict(p[3], fb) ||
        !paps_io::parse_i32_strict(p[4], o3)) return false;
    if (p.size() >= 6) (void)paps_io::parse_double_strict(p[5], us);
    if ((om != 1 && om != 3 && om != 5) || s < 5 || s > 21 || tl < 9 || tl > 12) return false;
    if (fb != 128 && fb != 256 && fb != 512 && fb != 1024) return false;
    if (o3 != 0 && o3 != 1) return false;
    out = PapsLayoutChoice{om, s, tl, fb, o3 == 1, us};
    return true;
}

inline bool lookup_paps_layout_cache(const std::string& key, PapsLayoutChoice& out, std::string& source_tag) {
    {
        std::lock_guard<std::mutex> lk(paps_layout_cache_mutex());
        const auto it = paps_layout_mem_cache().find(key);
        if (it != paps_layout_mem_cache().end()) { out = it->second; source_tag = "mem-hit"; return true; }
    }
    const std::string path = gprps_fast::resolve_layout_cache_path("paps_layout_cache_v1.txt");
    if (path.empty()) return false;
    std::ifstream in(paps_io::utf8_path(path));
    if (!in) return false;
    std::string line;
    bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        if (eq == key.size() && line.compare(0, eq, key) == 0) {
            PapsLayoutChoice parsed{};
            if (parse_paps_layout_val(line.substr(eq + 1), parsed)) { out = parsed; found = true; }
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(paps_layout_cache_mutex());
        paps_layout_mem_cache()[key] = out;
        source_tag = "disk-hit";
    }
    return found;
}

inline bool save_paps_layout_cache_atomic(const std::string& key, const PapsLayoutChoice& choice) {
    {
        std::lock_guard<std::mutex> lk(paps_layout_cache_mutex());
        paps_layout_mem_cache()[key] = choice;
    }
    const std::string path_str = gprps_fast::resolve_layout_cache_path("paps_layout_cache_v1.txt");
    if (path_str.empty()) return false;
    std::vector<std::string> kept;
    {
        std::ifstream in(paps_io::utf8_path(path_str));
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const size_t eq = line.find('=');
            if (eq != std::string::npos && eq == key.size() && line.compare(0, eq, key) == 0) continue;
            kept.push_back(std::move(line));
        }
    }
    std::ostringstream entry;
    entry << key << "=" << choice.outer_m << "," << choice.pow2_log << ","
          << choice.tile_log << "," << choice.fold_blk_limbs << ","
          << (choice.tile_occ3 ? 1 : 0) << "," << std::fixed << std::setprecision(3) << choice.us_per_sq;
    kept.push_back(entry.str());
    std::ostringstream all;
    for (const auto& l : kept) all << l << "\n";
    const std::string data = all.str();
    return paps_io::write_file_atomic(path_str, reinterpret_cast<const uint8_t*>(data.data()), data.size());
}

// RAII cross-process lock for MPS autotune (prevents K^2 cache-miss storm!)
struct ScopedCacheLock {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    explicit ScopedCacheLock(const std::string& cache_path) {
        if (cache_path.empty()) return;
        const std::string lpath = cache_path + ".lock";
        std::error_code ec;
        const auto p = paps_io::utf8_path(lpath);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
#ifdef _WIN32
        h = CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov);
        }
#else
        fd = ::open(lpath.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd >= 0) (void)::flock(fd, LOCK_EX);
#endif
    }
    ~ScopedCacheLock() {
#ifdef _WIN32
        if (h != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            UnlockFileEx(h, 0, 1, 0, &ov);
            CloseHandle(h);
        }
#else
        if (fd >= 0) { (void)::flock(fd, LOCK_UN); ::close(fd); }
#endif
    }
};

// ==================== PapsGpuEngine ====================
struct PapsGpuEngine {
    PapsPlan plan;
    TrinomialFoldParams fp{};
    int fold_blk_limbs = 256;
    int sm_count = 24;
    NttPlan ntt;

    uint8_t* work_slab = nullptr;
    int32_t* digits_i32 = nullptr;
    int32_t* u_ping = nullptr;
    int32_t* u_pong = nullptr;     // aliased onto r0 when PAPS_OPT_ALIAS_UPONG=1!
    uint32_t* r0 = nullptr;
    uint32_t* r1 = nullptr;
    uint32_t* cache0 = nullptr;    // lazy-allocated only when launch_cache_operand is called!
    uint32_t* cache1 = nullptr;
    FastCarryMap* block_maps = nullptr;
    int64_t* block_cin = nullptr;
    int32_t* d_adj_sign = nullptr;

    // Decoupled Lookback persistent state (max 16 step slots, 1 dedicated tag bank per step, 0 memset per iteration!)
    static constexpr int kMaxDlbSlots = 16;
    uint64_t* dlb_tickets = nullptr;
    uint64_t* dlb_tags = nullptr;     // dlb_tag_banks * max_nb_alloc, where dlb_tag_banks = max(2, plan.t_steps)
    FastCarryMap* dlb_agg = nullptr;
    FastCarryMap* dlb_inc = nullptr;
    int max_nb_alloc = 1;

    // Sparse N decomposition (for Lucas conditional +/- N)
    int n_q1 = 0, n_D1 = 0, n_q2 = 0, n_D2 = 0;
    uint32_t n_K1[5] = {0,0,0,0,0}, n_K2[5] = {0,0,0,0,0};
    int64_t n_thresh_top2 = 0;

    static void launch_resolve(
        int32_t* buf, FastCarryMap* bmaps, int64_t* bcin,
        int len_v, int fold_blk, int g, uint32_t mask, uint32_t half_u, cudaStream_t stream) {
        const int nb = std::max(1, (len_v + fold_blk - 1) / fold_blk);
        if (nb <= 1) return;
        auto go = [&](auto blk_tag) {
            constexpr int BL = decltype(blk_tag)::value;
            if (nb <= 1024) {
                const int active_t = (nb > 512) ? ((nb + 1) >> 1) : nb;
                const int rth = std::max(32, std::min(512, ((active_t + 31) / 32) * 32));
                paps_resolve_linear_kernel<BL><<<1, rth, 0, stream>>>(buf, bmaps, len_v, nb, g, mask, half_u);
            } else {
                const int chunk = (nb + 511) / 512;
                const int active_chunks = (nb + chunk - 1) / chunk;
                paps_resolve_cin_split_kernel<<<1, 512, 0, stream>>>(bmaps, bcin, nb, chunk, active_chunks);
                paps_patch_blocks_kernel<BL><<<(nb + 63) / 64, 64, 0, stream>>>(buf, bcin, len_v, nb, g, mask, half_u);
            }
        };
        if (fold_blk == 128)      go(std::integral_constant<int, 128>{});
        else if (fold_blk == 256) go(std::integral_constant<int, 256>{});
        else if (fold_blk == 512) go(std::integral_constant<int, 512>{});
        else                      go(std::integral_constant<int, 1024>{});
    }

    static void launch_multistep_fold_on(
        const PapsPlan& pl, const TrinomialFoldParams& fpar, int fold_blk,
        const uint32_t* r0_p, const uint32_t* r1_p,
        int32_t* dst_digits, int32_t* ping, int32_t* pong,
        FastCarryMap* bmaps, int64_t* bcin,
        uint64_t* tickets, uint64_t* tags, FastCarryMap* agg, FastCarryMap* inc, int tag_stride,
        const int32_t* sub_arr, cudaStream_t stream) {
        auto go = [&](auto d3_tag, auto blk_tag) {
            constexpr bool D3 = decltype(d3_tag)::value;
            constexpr int BL = decltype(blk_tag)::value;
            constexpr int TH = BL >> 2;
            constexpr bool UseDlb = (PAPS_OPT_DLB_RESOLVE != 0);

            // Step 0: Fused CRT + Step-0 fold (or R2 split single-CRT extract_m0 + zero-SMEM-term step0_from_m0)
            const int l1 = pl.step_len[1];
            const int nb1 = std::max(1, (l1 + BL - 1) / BL);
            int32_t* out0 = (pl.t_steps == 1) ? dst_digits : ping;
            DlbState dlb0{tickets + 0, tags + 0, agg, inc, make_fast_div_small(static_cast<uint32_t>(nb1))};
#if PAPS_OPT_EXTRACT_M0
            if (pl.t_steps >= 2) {
                // dst_digits is dead after NTT and not written until final step s = t_steps-1 >= 1 (0 extra VRAM!)
                const int nb_m0 = std::max(1, (fpar.b_limbs + BL - 1) / BL);
                paps_extract_m0_kernel<D3, BL><<<nb_m0, TH, 0, stream>>>(
                    r0_p, r1_p, dst_digits, fpar.b_limbs, nb_m0, fpar);
                paps_crt_step0_from_m0_kernel<D3, BL, UseDlb><<<nb1, TH, 0, stream>>>(
                    r0_p, r1_p, dst_digits, out0, bmaps, dlb0, l1, nb1, fpar);
            } else {
                paps_crt_step0_fold_kernel<D3, BL, UseDlb><<<nb1, TH, 0, stream>>>(
                    r0_p, r1_p, out0, bmaps, dlb0, l1, nb1, fpar);
            }
#else
            paps_crt_step0_fold_kernel<D3, BL, UseDlb><<<nb1, TH, 0, stream>>>(
                r0_p, r1_p, out0, bmaps, dlb0, l1, nb1, fpar);
#endif
            if constexpr (!UseDlb) {
                launch_resolve(out0, bmaps, bcin, l1, BL, fpar.g, fpar.mask, fpar.half_u, stream);
            }

            // Steps s = 1 .. t_steps - 1 (Note: r0_p is dead after step 0, so pong == (int32_t*)r0_p is 100% safe!)
            int32_t* cur_in = ping;
            int32_t* cur_out = pong;
            for (int s = 1; s < pl.t_steps; ++s) {
                const int lin = pl.step_len[static_cast<size_t>(s)];
                const int lout = pl.step_len[static_cast<size_t>(s + 1)];
                const bool is_last = (s == pl.t_steps - 1);
                int32_t* dst = is_last ? dst_digits : cur_out;
                const int nb = std::max(1, (lout + BL - 1) / BL);
                // Dedicated tag bank per step s (slot s uses own ticket[s] and own tags[s * tag_stride ..])
                DlbState dlbs{tickets + s, tags + static_cast<size_t>(s) * tag_stride,
                              agg, inc, make_fast_div_small(static_cast<uint32_t>(nb))};
                if (is_last && sub_arr != nullptr) {
                    paps_step_fold_kernel<BL, true, UseDlb><<<nb, TH, 0, stream>>>(
                        cur_in, lin, sub_arr, dst, bmaps, dlbs, lout, nb, fpar);
                } else {
                    paps_step_fold_kernel<BL, false, UseDlb><<<nb, TH, 0, stream>>>(
                        cur_in, lin, nullptr, dst, bmaps, dlbs, lout, nb, fpar);
                }
                if constexpr (!UseDlb) {
                    launch_resolve(dst, bmaps, bcin, lout, BL, fpar.g, fpar.mask, fpar.half_u, stream);
                }
                std::swap(cur_in, cur_out);
            }
        };
        auto disp_blk = [&](auto d3) {
            if (fold_blk == 128)      go(d3, std::integral_constant<int, 128>{});
            else if (fold_blk == 256) go(d3, std::integral_constant<int, 256>{});
            else if (fold_blk == 512) go(d3, std::integral_constant<int, 512>{});
            else                      go(d3, std::integral_constant<int, 1024>{});
        };
        if (pl.three_digit) disp_blk(std::true_type{});
        else                disp_blk(std::false_type{});
    }

    static int choose_fallback_fold_blk(int max_len, int sm_cnt) {
        const int opts[4] = {128, 256, 512, 1024};
        for (int b : opts) {
            const int nb = std::max(1, (max_len + b - 1) / b);
            if (nb <= sm_cnt * 8 || b == 1024) return b;
        }
        return 512;
    }

    void ensure_mul_cache() {
        if (cache0 && cache1) return;
        const size_t sz = static_cast<size_t>(ntt.len) * sizeof(uint32_t);
        fast_redc::ck(cudaMalloc(&cache0, sz), "paps cache0");
        fast_redc::ck(cudaMalloc(&cache1, sz), "paps cache1");
    }

    void init(const PapsPlan& pl, bool allow_autotune = true, bool cache_allowed = true,
              bool quiet = false, cudaStream_t stream = nullptr, int force_fold_blk = 0) {
        release();
        if (pl.t_steps < 1 || pl.t_steps > kMaxDlbSlots) {
            throw std::runtime_error("Unsupported PAPS t_steps=" + std::to_string(pl.t_steps) +
                                     " (max " + std::to_string(kMaxDlbSlots) + ")");
        }
        plan = pl;
        fp = plan.make_fold_params();

        // Sparse N decomposition for Lucas +/- N
        n_q1 = static_cast<int>(plan.tr.n1 / static_cast<uint32_t>(plan.g));
        const int n_r1 = static_cast<int>(plan.tr.n1 % static_cast<uint32_t>(plan.g));
        decompose_shifted_u64(plan.tr.k1, n_r1, plan.g, n_K1, n_D1);
        if (plan.tr.k2 > 0ULL) {
            n_q2 = static_cast<int>(plan.tr.n2 / static_cast<uint32_t>(plan.g));
            const int n_r2 = static_cast<int>(plan.tr.n2 % static_cast<uint32_t>(plan.g));
            decompose_shifted_u64(plan.tr.k2, n_r2, plan.g, n_K2, n_D2);
        } else { n_q2 = 0; n_D2 = 0; }

        // O(1) top-2-limb threshold = floor(0.55 * N / 2^((active - 2)*g)) without allocating cpp_int N!
        {
            const uint32_t sh_bits = static_cast<uint32_t>(std::max(0, plan.active - 2)) * static_cast<uint32_t>(plan.g);
            paps::u256_t top = 0;
            if (plan.tr.n1 >= sh_bits) top += paps::u256_t(plan.tr.k1) << (plan.tr.n1 - sh_bits);
            else if (sh_bits - plan.tr.n1 < 64u) top += paps::u256_t(plan.tr.k1 >> (sh_bits - plan.tr.n1));
            if (plan.tr.k2 > 0ULL) {
                paps::u256_t t2 = 0;
                if (plan.tr.n2 >= sh_bits) t2 = paps::u256_t(plan.tr.k2) << (plan.tr.n2 - sh_bits);
                else if (sh_bits - plan.tr.n2 < 64u) t2 = paps::u256_t(plan.tr.k2 >> (sh_bits - plan.tr.n2));
                if (plan.tr.s2 > 0) top += t2;
                else if (top > t2) top -= t2;
            }
            const paps::u256_t th = (top * 55u) / 100u;
            n_thresh_top2 = static_cast<int64_t>(th > 2u ? static_cast<uint64_t>(th) : 2ULL);
        }

        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm_count = std::max(1, prop.multiProcessorCount);

        const int max_len_ntt = std::max(plan.len, plan.alt_len);
        max_nb_alloc = std::max(1, (plan.max_step_len + 127) / 128);
        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        const size_t sz_dig  = align256(static_cast<size_t>(plan.active) * sizeof(int32_t));
        const size_t sz_step = align256(static_cast<size_t>(plan.max_step_len) * sizeof(int32_t));
        const size_t sz_r    = align256(static_cast<size_t>(max_len_ntt) * sizeof(uint32_t));
        const size_t sz_bm   = align256(static_cast<size_t>(max_nb_alloc) * sizeof(FastCarryMap));
        const size_t sz_bc   = align256(static_cast<size_t>(max_nb_alloc) * sizeof(int64_t));
        const size_t sz_sg   = align256(sizeof(int32_t));
        const int dlb_tag_banks = std::max(2, plan.t_steps);
        const size_t sz_tkt  = align256(static_cast<size_t>(kMaxDlbSlots) * sizeof(uint64_t));
        const size_t sz_tag  = align256(static_cast<size_t>(dlb_tag_banks) * static_cast<size_t>(max_nb_alloc) * sizeof(uint64_t));
        const bool alias_upong = (PAPS_OPT_ALIAS_UPONG != 0) && (max_len_ntt >= plan.max_step_len);
        const size_t slab_bytes = sz_dig + (alias_upong ? sz_step : (2u * sz_step)) + 2u * sz_r
                                + 3u * sz_bm + sz_bc + sz_sg + sz_tkt + sz_tag;
        fast_redc::ck(cudaMalloc(&work_slab, slab_bytes), "paps work slab");
        uint8_t* ptr = work_slab;
        digits_i32  = reinterpret_cast<int32_t*>(ptr); ptr += sz_dig;
        u_ping      = reinterpret_cast<int32_t*>(ptr); ptr += sz_step;
        r0          = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        r1          = reinterpret_cast<uint32_t*>(ptr); ptr += sz_r;
        u_pong      = alias_upong ? reinterpret_cast<int32_t*>(r0) : reinterpret_cast<int32_t*>(ptr);
        if (!alias_upong) ptr += sz_step;
        block_maps  = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_bm;
        dlb_agg     = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_bm;
        dlb_inc     = reinterpret_cast<FastCarryMap*>(ptr); ptr += sz_bm;
        block_cin   = reinterpret_cast<int64_t*>(ptr); ptr += sz_bc;
        d_adj_sign  = reinterpret_cast<int32_t*>(ptr); ptr += sz_sg;
        dlb_tickets = reinterpret_cast<uint64_t*>(ptr); ptr += sz_tkt;
        dlb_tags    = reinterpret_cast<uint64_t*>(ptr);
        cudaStream_t init_st = stream ? stream : cudaStreamPerThread;
        fast_redc::ck(cudaMemsetAsync(dlb_tickets, 0, sz_tkt, init_st), "dlb clr tkt");
        fast_redc::ck(cudaMemsetAsync(dlb_tags, 0, sz_tag, init_st), "dlb clr tag");
        if (!stream) fast_redc::ck(cudaStreamSynchronize(init_st), "dlb init sync");

        // Build SM-relative candidate sets
        const std::string layout_mode = gprps_fast::detect_layout_mode();
        const bool is_mps = (layout_mode == "mps");
        const bool no_auto_env = (std::getenv("PAPS_NO_AUTOTUNE") && std::atoi(std::getenv("PAPS_NO_AUTOTUNE")) != 0);
        int forced_tl = 0, forced_fb = 0, forced_o3 = -1, forced_om = 0;
        if (force_fold_blk == 128 || force_fold_blk == 256 || force_fold_blk == 512 || force_fold_blk == 1024) {
            forced_fb = force_fold_blk;
        }
        if (const char* ft = std::getenv("FAST_FORCE_TILE_LOG")) {
            int v = std::atoi(ft); if (v >= 9 && v <= 12) forced_tl = v;
        }
        if (forced_fb == 0) {
            if (const char* ff = std::getenv("PAPS_FORCE_FOLD_BLK")) {
                int v = std::atoi(ff); if (v == 128 || v == 256 || v == 512 || v == 1024) forced_fb = v;
            }
        }
        if (const char* fo = std::getenv("PAPS_FORCE_OCC3")) forced_o3 = (std::atoi(fo) != 0) ? 1 : 0;
        if (const char* fom = std::getenv("PAPS_FORCE_OM")) {
            int v = std::atoi(fom); if (v == 1 || v == 3 || v == 5) forced_om = v;
        }

        // SM-relative fold_blk candidates (fixes 128-170 SM tail waves!)
        std::vector<int> fb_cands;
        if (forced_fb != 0) {
            fb_cands.push_back(forced_fb);
        } else {
            for (int b : {128, 256, 512, 1024}) {
                const int nb_max = std::max(1, (plan.max_step_len + b - 1) / b);
                const int nb_act = std::max(1, (plan.active + b - 1) / b);
                if (!PAPS_OPT_DLB_RESOLVE && nb_max > 4096) continue;
                if (nb_max > std::max(4096, sm_count * 32)) continue;
                if (b == 1024 && !is_mps && nb_act < sm_count * 2) continue;
                if (b == 128 && nb_act > sm_count * 16) continue;
                fb_cands.push_back(b);
            }
            if (fb_cands.empty()) fb_cands.push_back(choose_fallback_fold_blk(plan.max_step_len, sm_count));
        }

        // Candidate (om, s, tile_log, occ3) tuples — includes BOTH primary om and alt pure-pow2 om=1!
        struct NttCand { int om, s, tl; bool o3; };
        std::vector<NttCand> ntt_cands;
        auto add_om_cands = [&](int om, int s) {
            if (s < 9) { ntt_cands.push_back({om, s, s, false}); return; }
            const int L = om * (1 << s);
            std::vector<int> tl_raw;
            if (forced_tl != 0 && forced_tl <= s) {
                tl_raw.push_back(forced_tl);
            } else {
                bool any_3p = false;
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > s) continue;
                    const int Gu = s - tl;
                    if (Gu == 0 || top_fused_supported(om, Gu, tl)) any_3p = true;
                }
                for (int tl : {9, 10, 11, 12}) {
                    if (tl > s) continue;
                    const int Gu = s - tl;
                    const bool is_3p = (Gu == 0) || top_fused_supported(om, Gu, tl);
                    if (any_3p && !is_3p) continue;
                    const int t_ctas = (L >> tl) * 2;
                    if (t_ctas > sm_count * 16 && tl < 12) continue;
                    if (tl == 12 && !is_mps && t_ctas < sm_count) continue;
                    tl_raw.push_back(tl);
                }
                if (tl_raw.empty()) tl_raw.push_back(std::min(s, 11));
            }
            for (int tl : tl_raw) {
                if (tl <= 10 || !KBN_OPT_TILE_LB) {
                    ntt_cands.push_back({om, s, tl, false});
                } else if (forced_o3 != -1) {
                    ntt_cands.push_back({om, s, tl, forced_o3 == 1});
                } else {
                    const int t_ctas = (L >> tl) * 2;
                    ntt_cands.push_back({om, s, tl, false});
                    if (t_ctas > sm_count * 2 || is_mps) ntt_cands.push_back({om, s, tl, true});
                }
            }
        };
        if (forced_om == 1 && plan.alt_om == 1) {
            add_om_cands(plan.alt_om, plan.alt_s);
        } else if (forced_om != 0 && forced_om == plan.outer_m) {
            add_om_cands(plan.outer_m, plan.pow2_log);
        } else {
            add_om_cands(plan.outer_m, plan.pow2_log);
            if (plan.alt_om == 1) add_om_cands(plan.alt_om, plan.alt_s);
        }

        const bool fully_auto = (forced_tl == 0 && forced_fb == 0 && forced_o3 == -1 && forced_om == 0);
        const std::string cache_key = make_paps_layout_key(prop, plan, layout_mode);
        PapsLayoutChoice chosen{ntt_cands[0].om, ntt_cands[0].s, ntt_cands[0].tl, fb_cands[0], ntt_cands[0].o3, 0.0};

        auto in_cands = [&](const PapsLayoutChoice& lc) {
            bool ok_fb = std::find(fb_cands.begin(), fb_cands.end(), lc.fold_blk_limbs) != fb_cands.end();
            bool ok_ntt = false;
            for (const auto& nc : ntt_cands)
                if (nc.om == lc.outer_m && nc.s == lc.pow2_log && nc.tl == lc.tile_log && nc.o3 == lc.tile_occ3)
                    ok_ntt = true;
            return ok_fb && ok_ntt;
        };

        std::string cache_tag = "single";
        bool need_tune = allow_autotune && !no_auto_env && (plan.pow2_log >= 9) &&
                         (fb_cands.size() > 1 || ntt_cands.size() > 1);
        if (need_tune && fully_auto && cache_allowed && lookup_paps_layout_cache(cache_key, chosen, cache_tag) && in_cands(chosen)) {
            need_tune = false;
        }

        if (need_tune) {
            const std::string cpath = cache_allowed ? gprps_fast::resolve_layout_cache_path("paps_layout_cache_v1.txt") : std::string();
            ScopedCacheLock flock(cpath);
            if (fully_auto && cache_allowed && lookup_paps_layout_cache(cache_key, chosen, cache_tag) && in_cands(chosen)) {
                need_tune = false;
            }
            if (need_tune) {
                const auto tune_t0 = std::chrono::steady_clock::now();
                int tune_streams = 1;
                if (is_mps) {
                    const size_t ws = 2u * sz_r + sz_step + sz_dig;
                    const int k_l2 = std::max(2, static_cast<int>((0.85 * static_cast<double>(prop.l2CacheSize)) / std::max<size_t>(1u, ws)));
                    const int k_sm = (sm_count <= 32) ? 4 : ((sm_count <= 96) ? 6 : 8);
                    tune_streams = std::max(2, std::min({k_l2, k_sm, 8}));
                    if (const char* env_ks = std::getenv("PAPS_MPS_TUNE_STREAMS")) {
                        const int v = std::atoi(env_ks); if (v >= 1 && v <= 8) tune_streams = v;
                    }
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                        while (tune_streams > 1 && static_cast<size_t>(tune_streams - 1) * slab_bytes > std::min<size_t>(free_b / 8u, 256ull << 20))
                            --tune_streams;
                    }
                }
                struct TuneCtx {
                    cudaStream_t st = nullptr;
                    int32_t *dig = nullptr, *ping = nullptr, *pong = nullptr;
                    uint32_t *r0 = nullptr, *r1 = nullptr;
                    FastCarryMap *bm = nullptr, *agg = nullptr, *inc = nullptr;
                    int64_t* bc = nullptr;
                    uint64_t *tkt = nullptr, *tag = nullptr;
                    cudaEvent_t done_ev = nullptr;
                };
                std::vector<TuneCtx> ctxs(static_cast<size_t>(tune_streams));
                uint8_t* extra_slab = nullptr;
                cudaStream_t own_st0 = nullptr;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                auto cleanup = [&]() noexcept {
                    for (size_t s = 1; s < ctxs.size(); ++s) {
                        if (ctxs[s].done_ev) cudaEventDestroy(ctxs[s].done_ev);
                        if (ctxs[s].st) cudaStreamDestroy(ctxs[s].st);
                    }
                    if (extra_slab) cudaFree(extra_slab);
                    if (own_st0) cudaStreamDestroy(own_st0);
                    if (ev0) cudaEventDestroy(ev0);
                    if (ev1) cudaEventDestroy(ev1);
                };
                try {
                    fast_redc::ck(cudaEventCreate(&ev0), "paps tune ev0");
                    fast_redc::ck(cudaEventCreate(&ev1), "paps tune ev1");
                    if (stream) ctxs[0].st = stream;
                    else { fast_redc::ck(cudaStreamCreateWithFlags(&own_st0, cudaStreamNonBlocking), "paps tune st0"); ctxs[0].st = own_st0; }
                    ctxs[0] = TuneCtx{ctxs[0].st, digits_i32, u_ping, u_pong, r0, r1, block_maps, dlb_agg, dlb_inc, block_cin, dlb_tickets, dlb_tags, nullptr};
                    if (tune_streams > 1) {
                        fast_redc::ck(cudaMalloc(&extra_slab, slab_bytes * static_cast<size_t>(tune_streams - 1)), "paps tune slab");
                        for (int s = 1; s < tune_streams; ++s) {
                            fast_redc::ck(cudaStreamCreateWithFlags(&ctxs[s].st, cudaStreamNonBlocking), "paps tune st");
                            fast_redc::ck(cudaEventCreateWithFlags(&ctxs[s].done_ev, cudaEventDisableTiming), "paps tune ev");
                            uint8_t* p = extra_slab + slab_bytes * static_cast<size_t>(s - 1);
                            ctxs[s].dig = reinterpret_cast<int32_t*>(p); p += sz_dig;
                            ctxs[s].ping = reinterpret_cast<int32_t*>(p); p += sz_step;
                            ctxs[s].r0 = reinterpret_cast<uint32_t*>(p); p += sz_r;
                            ctxs[s].r1 = reinterpret_cast<uint32_t*>(p); p += sz_r;
                            ctxs[s].pong = alias_upong ? reinterpret_cast<int32_t*>(ctxs[s].r0) : reinterpret_cast<int32_t*>(p);
                            if (!alias_upong) p += sz_step;
                            ctxs[s].bm = reinterpret_cast<FastCarryMap*>(p); p += sz_bm;
                            ctxs[s].agg = reinterpret_cast<FastCarryMap*>(p); p += sz_bm;
                            ctxs[s].inc = reinterpret_cast<FastCarryMap*>(p); p += sz_bm;
                            ctxs[s].bc = reinterpret_cast<int64_t*>(p); p += sz_bc;
                            p += sz_sg;
                            ctxs[s].tkt = reinterpret_cast<uint64_t*>(p); p += sz_tkt;
                            ctxs[s].tag = reinterpret_cast<uint64_t*>(p);
                            fast_redc::ck(cudaMemsetAsync(ctxs[s].tkt, 0, sz_tkt, ctxs[s].st), "ts tkt");
                            fast_redc::ck(cudaMemsetAsync(ctxs[s].tag, 0, sz_tag, ctxs[s].st), "ts tag");
                        }
                    }
                    std::vector<int32_t> h1(static_cast<size_t>(plan.active), 0);
                    h1[0] = 3;
                    for (int s = 0; s < tune_streams; ++s) {
                        fast_redc::ck(cudaMemcpyAsync(ctxs[s].dig, h1.data(), static_cast<size_t>(plan.active) * 4, cudaMemcpyHostToDevice, ctxs[s].st), "tune init");
                        fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "tune sync");
                    }

                    // Pre-build unique (om, s, tl) NttPlans
                    std::unordered_map<uint32_t, NttPlan> np_pool;
                    auto pkey = [](int om, int s, int tl) -> uint32_t { return (static_cast<uint32_t>(om) << 16) | (static_cast<uint32_t>(s) << 8) | static_cast<uint32_t>(tl); };
                    for (const auto& nc : ntt_cands) {
                        const uint32_t pk = pkey(nc.om, nc.s, nc.tl);
                        if (np_pool.find(pk) == np_pool.end()) {
                            np_pool[pk].init(nc.om, nc.s, nc.tl, is_mps, nc.o3 ? 1 : 0, ctxs[0].st);
                        }
                    }

                    const int cc = plan.coeff_count;
                    auto time_cand = [&](const NttPlan& np, int fb, int meas_g_in) -> double {
                        std::vector<cudaGraph_t> grs(static_cast<size_t>(tune_streams), nullptr);
                        std::vector<cudaGraphExec_t> exs(static_cast<size_t>(tune_streams), nullptr);
                        for (int s = 0; s < tune_streams; ++s) {
                            // Clear DLB tickets/tags cleanly before each fb change (nb changes!)
                            fast_redc::ck(cudaMemsetAsync(ctxs[s].tkt, 0, sz_tkt, ctxs[s].st), "tc tkt");
                            fast_redc::ck(cudaMemsetAsync(ctxs[s].tag, 0, sz_tag, ctxs[s].st), "tc tag");
                            fast_redc::ck(cudaStreamBeginCapture(ctxs[s].st, cudaStreamCaptureModeThreadLocal), "t cap");
                            for (int k = 0; k < 4; ++k) {
                                np.convolve<true, 3>(reinterpret_cast<const uint32_t*>(ctxs[s].dig), ctxs[s].r0, ctxs[s].r1, nullptr, nullptr, plan.active, ctxs[s].st, cc);
                                launch_multistep_fold_on(plan, fp, fb, ctxs[s].r0, ctxs[s].r1, ctxs[s].dig, ctxs[s].ping, ctxs[s].pong,
                                                         ctxs[s].bm, ctxs[s].bc, ctxs[s].tkt, ctxs[s].tag, ctxs[s].agg, ctxs[s].inc, max_nb_alloc, nullptr, ctxs[s].st);
                            }
                            fast_redc::ck(cudaStreamEndCapture(ctxs[s].st, &grs[s]), "t end");
                            fast_redc::ck(cudaGraphInstantiate(&exs[s], grs[s], nullptr, nullptr, 0), "t inst");
                            fast_redc::ck(cudaGraphUpload(exs[s], ctxs[s].st), "t up");
                        }
                        for (int w = 0; w < 2; ++w)
                            for (int s = 0; s < tune_streams; ++s)
                                fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "t warm");
                        for (int s = 0; s < tune_streams; ++s) fast_redc::ck(cudaStreamSynchronize(ctxs[s].st), "t wsync");

                        fast_redc::ck(cudaEventRecord(ev0, ctxs[0].st), "t ev0");
                        for (int s = 1; s < tune_streams; ++s) fast_redc::ck(cudaStreamWaitEvent(ctxs[s].st, ev0, 0), "t join0");
                        for (int m = 0; m < meas_g_in; ++m)
                            for (int s = 0; s < tune_streams; ++s)
                                fast_redc::ck(cudaGraphLaunch(exs[s], ctxs[s].st), "t meas");
                        for (int s = 1; s < tune_streams; ++s) {
                            fast_redc::ck(cudaEventRecord(ctxs[s].done_ev, ctxs[s].st), "t done");
                            fast_redc::ck(cudaStreamWaitEvent(ctxs[0].st, ctxs[s].done_ev, 0), "t join1");
                        }
                        fast_redc::ck(cudaEventRecord(ev1, ctxs[0].st), "t ev1");
                        fast_redc::ck(cudaEventSynchronize(ev1), "t sync");
                        float ms = 0.0f;
                        fast_redc::ck(cudaEventElapsedTime(&ms, ev0, ev1), "t elap");
                        for (int s = 0; s < tune_streams; ++s) { cudaGraphExecDestroy(exs[s]); cudaGraphDestroy(grs[s]); }
                        return static_cast<double>(ms);
                    };

                    // Convergence-gated P0 pre-warmup (fixes idle 210 MHz laptop P-state poisoning!)
                    double us_est = 50.0;
                    {
                        const auto& ref_nc = ntt_cands[ntt_cands.size() / 2];
                        NttPlan& np_w = np_pool[pkey(ref_nc.om, ref_nc.s, ref_nc.tl)];
                        np_w.tile_occ3 = ref_nc.o3;
                        const int ref_fb = fb_cands[fb_cands.size() / 2];
                        double prev_ms = 0.0;
                        const auto w_t0 = std::chrono::steady_clock::now();
                        for (int burst = 0; burst < 12; ++burst) {
                            const double ms = time_cand(np_w, ref_fb, 16);
                            us_est = (ms * 1000.0) / (16.0 * 4.0 * tune_streams);
                            const double elap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w_t0).count();
                            if (burst >= 1 && elap_ms >= 150.0 && prev_ms > 0.0 && std::abs(ms - prev_ms) / prev_ms < 0.025) break;
                            if (elap_ms >= 350.0) break;
                            prev_ms = ms;
                        }
                    }

                    // Time-targeted meas_g (>= 10 ms per candidate across 4060..5090!)
                    const int meas_g = std::max(8, std::min(64, static_cast<int>(10000.0 / std::max(1.0, us_est * 4.0 * tune_streams))));
                    auto median3 = [](double a, double b, double c) {
                        if (a > b) std::swap(a, b);
                        if (b > c) std::swap(b, c);
                        if (a > b) std::swap(a, b);
                        return b;
                    };

                    // Stage A: Fold block-size 3-round interleaved median
                    int best_fb = fb_cands[0];
                    if (fb_cands.size() > 1) {
                        const auto& ref_nc = ntt_cands[ntt_cands.size() / 2];
                        NttPlan& np_ref = np_pool[pkey(ref_nc.om, ref_nc.s, ref_nc.tl)];
                        np_ref.tile_occ3 = ref_nc.o3;
                        std::vector<std::array<double, 3>> fms(fb_cands.size());
                        for (size_t i = 0; i < fb_cands.size(); ++i) fms[i][0] = time_cand(np_ref, fb_cands[i], meas_g);
                        for (size_t i = fb_cands.size(); i-- > 0;) fms[i][1] = time_cand(np_ref, fb_cands[i], meas_g);
                        for (size_t i = 0; i < fb_cands.size(); ++i) fms[i][2] = time_cand(np_ref, fb_cands[i], meas_g);
                        size_t bi = 0;
                        double bval = median3(fms[0][0], fms[0][1], fms[0][2]);
                        for (size_t i = 1; i < fb_cands.size(); ++i) {
                            const double v = median3(fms[i][0], fms[i][1], fms[i][2]);
                            if (v < bval) { bval = v; bi = i; }
                        }
                        best_fb = fb_cands[bi];
                    }

                    // Stage B: (om, s, tile_log, occ3) 3-round interleaved median
                    size_t best_ni = 0;
                    double best_ms = 1e30;
                    if (ntt_cands.size() > 1) {
                        std::vector<std::array<double, 3>> nms(ntt_cands.size());
                        for (size_t i = 0; i < ntt_cands.size(); ++i) {
                            NttPlan& np_ref = np_pool[pkey(ntt_cands[i].om, ntt_cands[i].s, ntt_cands[i].tl)];
                            np_ref.tile_occ3 = ntt_cands[i].o3;
                            nms[i][0] = time_cand(np_ref, best_fb, meas_g);
                        }
                        for (size_t i = ntt_cands.size(); i-- > 0;) {
                            NttPlan& np_ref = np_pool[pkey(ntt_cands[i].om, ntt_cands[i].s, ntt_cands[i].tl)];
                            np_ref.tile_occ3 = ntt_cands[i].o3;
                            nms[i][1] = time_cand(np_ref, best_fb, meas_g);
                        }
                        for (size_t i = 0; i < ntt_cands.size(); ++i) {
                            NttPlan& np_ref = np_pool[pkey(ntt_cands[i].om, ntt_cands[i].s, ntt_cands[i].tl)];
                            np_ref.tile_occ3 = ntt_cands[i].o3;
                            nms[i][2] = time_cand(np_ref, best_fb, meas_g);
                        }
                        for (size_t i = 0; i < ntt_cands.size(); ++i) {
                            const double v = median3(nms[i][0], nms[i][1], nms[i][2]);
                            if (v < best_ms) { best_ms = v; best_ni = i; }
                        }
                    } else {
                        NttPlan& np_ref = np_pool[pkey(ntt_cands[0].om, ntt_cands[0].s, ntt_cands[0].tl)];
                        np_ref.tile_occ3 = ntt_cands[0].o3;
                        best_ms = time_cand(np_ref, best_fb, meas_g);
                    }
                    const double best_us = (best_ms * 1000.0) / (static_cast<double>(meas_g) * 4.0 * static_cast<double>(tune_streams));
                    const auto& wnc = ntt_cands[best_ni];
                    chosen = PapsLayoutChoice{wnc.om, wnc.s, wnc.tl, best_fb, wnc.o3, best_us};
                    ntt = std::move(np_pool[pkey(chosen.outer_m, chosen.pow2_log, chosen.tile_log)]);
                    ntt.tile_occ3 = chosen.tile_occ3;
                    plan.outer_m = chosen.outer_m; plan.pow2_log = chosen.pow2_log; plan.len = chosen.outer_m * (1 << chosen.pow2_log);
                    // Reset DLB tickets/tags cleanly after autotune!
                    fast_redc::ck(cudaMemsetAsync(dlb_tickets, 0, sz_tkt, ctxs[0].st), "post tune tkt");
                    fast_redc::ck(cudaMemsetAsync(dlb_tags, 0, sz_tag, ctxs[0].st), "post tune tag");
                    fast_redc::ck(cudaStreamSynchronize(ctxs[0].st), "post tune sync");
                    cleanup();

                    const double tune_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tune_t0).count();
                    bool saved_disk = false;
                    if (fully_auto && cache_allowed) saved_disk = save_paps_layout_cache_atomic(cache_key, chosen);
                    cache_tag = (fully_auto && cache_allowed) ? (saved_disk ? "miss->saved" : "miss->mem") : "forced-tuned";
                    if (!quiet) {
                        std::cout << "layout-autotune: mode=" << layout_mode
                                  << (tune_streams > 1 ? ("(k" + std::to_string(tune_streams) + ")") : "")
                                  << ", cache=" << cache_tag
                                  << ", selected=L" << plan.len << "(om" << chosen.outer_m << ")/t" << chosen.tile_log
                                  << "/b" << chosen.fold_blk_limbs << "/o" << (chosen.tile_occ3 ? 3 : 2)
                                  << " (" << std::fixed << std::setprecision(2) << chosen.us_per_sq << " us/sq), tune_ms="
                                  << std::setprecision(1) << tune_ms << "\n";
                    }
                } catch (...) {
                    cleanup();
                    throw;
                }
            }
        }
        if (!need_tune) {
            if (!quiet && (cache_tag == "disk-hit" || cache_tag == "mem-hit")) {
                std::cout << "layout-autotune: mode=" << layout_mode << ", cache=" << cache_tag
                          << ", selected=L" << (chosen.outer_m * (1 << chosen.pow2_log)) << "(om" << chosen.outer_m << ")/t"
                          << chosen.tile_log << "/b" << chosen.fold_blk_limbs << "/o" << (chosen.tile_occ3 ? 3 : 2) << "\n";
            }
            if (forced_fb == 0 && cache_tag == "single") chosen.fold_blk_limbs = choose_fallback_fold_blk(plan.max_step_len, sm_count);
            plan.outer_m = chosen.outer_m; plan.pow2_log = chosen.pow2_log; plan.len = chosen.outer_m * (1 << chosen.pow2_log);
            ntt.init(chosen.outer_m, chosen.pow2_log, chosen.tile_log, is_mps, chosen.tile_occ3 ? 1 : 0, stream);
        }
        fold_blk_limbs = chosen.fold_blk_limbs;
    }

    void release() noexcept {
        ntt.release();
        if (work_slab) { cudaFree(work_slab); work_slab = nullptr; }
        if (cache0) { cudaFree(cache0); cache0 = nullptr; }
        if (cache1) { cudaFree(cache1); cache1 = nullptr; }
        digits_i32 = nullptr; u_ping = nullptr; u_pong = nullptr;
        r0 = nullptr; r1 = nullptr; block_maps = nullptr; block_cin = nullptr;
        d_adj_sign = nullptr; dlb_tickets = nullptr; dlb_tags = nullptr; dlb_agg = nullptr; dlb_inc = nullptr;
    }
    ~PapsGpuEngine() { release(); }

    void upload_digits(const std::vector<int32_t>& h, int32_t* dst, cudaStream_t stream) const {
        fast_redc::ck(cudaMemcpyAsync(dst, h.data(), static_cast<size_t>(plan.active) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "paps upload");
    }
    void download_digits(const int32_t* src, std::vector<int32_t>& h, cudaStream_t stream) const {
        h.resize(static_cast<size_t>(plan.active));
        fast_redc::ck(cudaMemcpyAsync(h.data(), src, static_cast<size_t>(plan.active) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "paps download");
        fast_redc::ck(cudaStreamSynchronize(stream), "paps download sync");
    }

    void launch_square(const int32_t* src, int32_t* dst, cudaStream_t stream, const int32_t* sub_arr = nullptr) const {
        ntt.convolve<true, 3>(reinterpret_cast<const uint32_t*>(src), r0, r1, nullptr, nullptr, plan.active, stream, plan.coeff_count);
        launch_multistep_fold_on(plan, fp, fold_blk_limbs, r0, r1, dst, u_ping, u_pong,
                                 block_maps, block_cin, dlb_tickets, dlb_tags, dlb_agg, dlb_inc, max_nb_alloc, sub_arr, stream);
    }

    void launch_cache_operand(const int32_t* y_src, cudaStream_t stream) {
        ensure_mul_cache();
        ntt.cache<3>(reinterpret_cast<const uint32_t*>(y_src), cache0, cache1, plan.active, stream);
    }

    void launch_mul_cached(const int32_t* x_src, int32_t* dst, cudaStream_t stream, const int32_t* sub_arr = nullptr) const {
        ntt.convolve<false, 3>(reinterpret_cast<const uint32_t*>(x_src), r0, r1, cache0, cache1, plan.active, stream, plan.coeff_count);
        launch_multistep_fold_on(plan, fp, fold_blk_limbs, r0, r1, dst, u_ping, u_pong,
                                 block_maps, block_cin, dlb_tickets, dlb_tags, dlb_agg, dlb_inc, max_nb_alloc, sub_arr, stream);
    }

    void launch_mul(const int32_t* x_src, const int32_t* y_src, int32_t* dst, cudaStream_t stream, const int32_t* sub_arr = nullptr) {
        launch_cache_operand(y_src, stream);
        launch_mul_cached(x_src, dst, stream, sub_arr);
    }

    // Zero-host-sync conditional +/- N reduction keeping |x| <= 0.56 N (used in Lucas V-ladder)
    void launch_reduce_bound_inplace(int32_t* x, cudaStream_t stream) const {
        paps_check_bound_kernel<<<1, 1, 0, stream>>>(x, plan.active, fp.g, n_thresh_top2, d_adj_sign);
        auto go = [&](auto blk_tag) {
            constexpr int BL = decltype(blk_tag)::value;
            const int nb = std::max(1, (plan.active + BL - 1) / BL);
            paps_add_sparse_n_inplace_kernel<BL><<<nb, BL >> 2, 0, stream>>>(
                x, block_maps, plan.active, nb, fp.g, fp.mask, fp.half_u, fp.r_pow2,
                d_adj_sign, n_q1, n_D1, n_q2, n_D2, plan.tr.s2, plan.tr.c,
                n_K1[0], n_K1[1], n_K1[2], n_K1[3], n_K1[4],
                n_K2[0], n_K2[1], n_K2[2], n_K2[3], n_K2[4]);
            launch_resolve(x, block_maps, block_cin, plan.active, BL, fp.g, fp.mask, fp.half_u, stream);
        };
        if (fold_blk_limbs == 128)      go(std::integral_constant<int, 128>{});
        else if (fold_blk_limbs == 256) go(std::integral_constant<int, 256>{});
        else if (fold_blk_limbs == 512) go(std::integral_constant<int, 512>{});
        else                            go(std::integral_constant<int, 1024>{});
    }

    // 0-NTT Montgomery Decode: REDC(X_mont * 1) -> canonical cpp_int in [0, N)
    cpp_int decode_mont_to_canonical(const int32_t* x_mont, const cpp_int& N, cudaStream_t stream) const {
        fast_redc::ck(cudaMemcpyAsync(u_ping, x_mont, static_cast<size_t>(plan.active) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream), "decode cp");
        int32_t* cur_in = u_ping;
        int32_t* cur_out = u_pong;
        auto run_step = [&](int32_t* in_p, int32_t* out_p) {
            auto go = [&](auto blk_tag) {
                constexpr int BL = decltype(blk_tag)::value;
                const int nb = std::max(1, (plan.active + BL - 1) / BL);
                DlbState dummy{};
                paps_step_fold_kernel<BL, false, false><<<nb, BL >> 2, 0, stream>>>(
                    in_p, plan.active, nullptr, out_p, block_maps, dummy, plan.active, nb, fp);
                launch_resolve(out_p, block_maps, block_cin, plan.active, BL, fp.g, fp.mask, fp.half_u, stream);
            };
            if (fold_blk_limbs == 128)      go(std::integral_constant<int, 128>{});
            else if (fold_blk_limbs == 256) go(std::integral_constant<int, 256>{});
            else if (fold_blk_limbs == 512) go(std::integral_constant<int, 512>{});
            else                            go(std::integral_constant<int, 1024>{});
        };
        for (int s = 0; s < plan.t_steps; ++s) {
            run_step(cur_in, cur_out);
            std::swap(cur_in, cur_out);
        }
        std::vector<int32_t> h;
        download_digits(cur_in, h, stream);
        cpp_int val = balanced_limbs_to_cpp_int(h, plan.g);
        while (val < 0) val += N;
        while (val >= N) val -= N;
        return val;
    }
};

} // namespace paps_gpu
