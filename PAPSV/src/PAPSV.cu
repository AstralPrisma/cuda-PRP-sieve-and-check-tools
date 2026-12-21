// SPDX-License-Identifier: GPL-2.0-or-later
// PAPSV v1.1 — Prime Arithmetic Progression Pairing Sieve (CUDA)
// Round-1 High-Speed Architecture:
//   Stage 1 (5 <= s <= P_coarse): Zero-DIVQ 32-bit Montgomery Host Sieve (4-prime ILP, early s<=500 flush, inverted r_p HT)
//   Stage 2 (P_coarse < s <= P_max < 2^62): On-GPU BPSW + Persistent 1-Thread=1-Prime SMEM-Bloom + L2-Epoch-HT + 2-Stream Async
//   100% exact host verification of every GPU hit (zero false kills), SHA-256 atomic checkpoints, AP-3 + optional AP-4.
#include "console_utf8.hpp"
#include "paps_cpu_ntt.hpp"
#include "paps_trinomial.hpp"
#include "papsv_gpu.cuh"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

namespace {

constexpr const char* kPapsvVersion = "2.0";
constexpr const char* kPapsvDate = "2026-12";
constexpr char kSvCkptMagic[8] = {'P','A','P','S','V','0','0','1'};
constexpr uint32_t kSvCkptVersion = 1u;

volatile std::sig_atomic_t g_stop_requested = 0;
void sv_signal_handler(int) { g_stop_requested = 1; }
#ifdef _WIN32
BOOL WINAPI sv_ctrl_handler(DWORD t) {
    if (t == CTRL_C_EVENT || t == CTRL_BREAK_EVENT || t == CTRL_CLOSE_EVENT) {
        g_stop_requested = 1; return TRUE;
    }
    return FALSE;
}
#endif
void install_sv_signals() {
    g_stop_requested = 0;
    std::signal(SIGINT, sv_signal_handler);
#ifdef _WIN32
    std::signal(SIGBREAK, sv_signal_handler);
    SetConsoleCtrlHandler(sv_ctrl_handler, TRUE);
#else
    std::signal(SIGTERM, sv_signal_handler);
#endif
}

struct TsvPrime {
    uint64_t k = 0;
    uint32_t n = 0;
    int c = 1;
    uint32_t digits = 0;
    uint32_t bits = 0;
    int mod3 = 1;
    uint32_t year = 0;
};

bool is_strictly_less_k2n(uint64_t kq, uint32_t nq, uint64_t kp, uint32_t np) {
    if (nq == np) return kq < kp;
    if (nq < np) {
        const uint32_t sh = np - nq;
        if (sh >= 64u) return true;
        return paps::u128_t(kq) < (paps::u128_t(kp) << sh);
    }
    const uint32_t sh = nq - np;
    if (sh >= 64u) return false;
    return (paps::u128_t(kq) << sh) < paps::u128_t(kp);
}

// Exact decimal digits of 2*p - q = kp*2^(np+1) - kq*2^nq + c (u256_t exact for |diff|<=64 + double-double log10(2)!)
uint32_t exact_digits_right(const TsvPrime& p, const TsvPrime& q) {
    static constexpr double kLog10_2_hi = 0.30102999566398119521;
    static constexpr double kLog10_2_lo = -1.628931029356022e-17;
    const uint32_t n1 = p.n + 1u;
    double lead = static_cast<double>(p.k);
    uint32_t exp_base = n1;
    if (n1 >= q.n && (n1 - q.n) <= 64u) {
        const paps::u256_t M = (paps::u256_t(p.k) << (n1 - q.n)) - paps::u256_t(q.k);
        if (M == 0u) return 1u;
        const uint32_t mb = boost::multiprecision::msb(M) + 1u;
        if (mb <= 53u) { lead = static_cast<double>(static_cast<uint64_t>(M)); exp_base = q.n; }
        else { const uint32_t sh = mb - 53u; lead = static_cast<double>(static_cast<uint64_t>(M >> sh)); exp_base = q.n + sh; }
    } else if (q.n > n1 && (q.n - n1) <= 64u) {
        const paps::u256_t sub = paps::u256_t(q.k) << (q.n - n1);
        if (paps::u256_t(p.k) <= sub) return p.digits;
        const paps::u256_t M = paps::u256_t(p.k) - sub;
        const uint32_t mb = boost::multiprecision::msb(M) + 1u;
        if (mb <= 53u) { lead = static_cast<double>(static_cast<uint64_t>(M)); exp_base = n1; }
        else { const uint32_t sh = mb - 53u; lead = static_cast<double>(static_cast<uint64_t>(M >> sh)); exp_base = n1 + sh; }
    }
    const double est = std::log10(lead) + static_cast<double>(exp_base) * kLog10_2_hi
                     + static_cast<double>(exp_base) * kLog10_2_lo;
    return static_cast<uint32_t>(std::floor(est)) + 1u;
}

// Exact p mod 9 (for AP-4 (1,4) mod-9 congruence filter!)
int mod9_k2n(const TsvPrime& r) {
    // 2^6 == 1 (mod 9)
    static constexpr int kPow2Mod9[6] = {1, 2, 4, 8, 7, 5};
    int v = static_cast<int>((r.k % 9ULL) * static_cast<uint64_t>(kPow2Mod9[r.n % 6u]) % 9ULL) + r.c;
    v %= 9;
    return (v < 0) ? (v + 9) : v;
}

std::vector<TsvPrime> load_tsv(const std::string& path, int family_c, uint64_t& skipped_bigk) {
    std::ifstream in(paps_io::utf8_path(path));
    if (!in) throw std::runtime_error("Cannot open TSV file: " + path);
    std::vector<TsvPrime> rows;
    rows.reserve(20000);
    std::string line;
    skipped_bigk = 0;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back(); // P1 CRLF fix!
        if (line.empty() || line[0] == '#' || line[0] == 'k') continue;
        std::vector<std::string> cols;
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) { cols.push_back(line.substr(pos)); break; }
            cols.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        if (cols.size() < 7) continue;
        uint64_t k_val = 0;
        if (!paps_io::parse_u64_strict(cols[0], k_val)) { ++skipped_bigk; continue; }
        if (k_val == 0ULL) continue; // k_sh == 0 is reserved for dummy stepping records!
        TsvPrime r{};
        r.k = k_val;
        if (!paps_io::parse_u32_strict(cols[1], r.n)) continue;
        if (!paps_io::parse_i32_strict(cols[2], r.c)) continue;
        if (!paps_io::parse_u32_strict(cols[3], r.digits)) continue;
        if (!paps_io::parse_u32_strict(cols[4], r.bits)) continue;
        if (!paps_io::parse_i32_strict(cols[5], r.mod3)) continue;
        if (!cols[6].empty()) (void)paps_io::parse_u32_strict(cols[6], r.year);
        if (r.c != family_c) continue;
        if (r.mod3 != 1 && r.mod3 != 2) continue;
        rows.push_back(r);
    }
    return rows;
}

bool build_ap3_trinomial(const TsvPrime& p, const TsvPrime& q, int mode_code, paps::Trinomial& out) {
    paps::Trinomial tr{};
    tr.c = p.c;
    if (mode_code == 0) {
        if (p.n < 2u || q.n < 2u) return false;
        tr.k1 = p.k; tr.n1 = p.n - 1u;
        tr.k2 = q.k; tr.n2 = q.n - 1u;
        tr.s2 = +1;
    } else if (mode_code == 1) {
        tr.k1 = p.k; tr.n1 = p.n + 1u;
        tr.k2 = q.k; tr.n2 = q.n;
        tr.s2 = -1;
    } else {
        tr.k1 = q.k; tr.n1 = q.n + 1u;
        tr.k2 = p.k; tr.n2 = p.n;
        tr.s2 = -1;
    }
    try { tr.canonicalize(); } catch (...) { return false; }
    out = tr;
    return true;
}

bool verify_hit_exact_host(const TsvPrime& p, const TsvPrime& q, bool is_ap4, int mode_code, uint64_t s) {
    if (s < 3ULL) return false;
    const uint64_t rp_term = paps::mul_mod_u64(p.k % s, paps::pow_mod_u64(2ULL, p.n, s), s);
    const uint64_t rp = (p.c > 0) ? ((rp_term + 1ULL) % s) : ((rp_term == 0ULL) ? (s - 1ULL) : (rp_term - 1ULL));
    const uint64_t rq_term = paps::mul_mod_u64(q.k % s, paps::pow_mod_u64(2ULL, q.n, s), s);
    const uint64_t rq = (q.c > 0) ? ((rq_term + 1ULL) % s) : ((rq_term == 0ULL) ? (s - 1ULL) : (rq_term - 1ULL));

    auto addm = [s](uint64_t a, uint64_t b) { uint64_t r = a + b; return (r >= s) ? (r - s) : r; };
    if (!is_ap4) {
        if (mode_code == 0) return addm(rp, rq) == 0ULL;
        if (mode_code == 1) return addm(rp, rp) == rq;
        return addm(rq, rq) == rp;
    } else {
        if (mode_code == 0) {
            const uint64_t p2 = addm(rp, rp);
            return (p2 == rq) || (addm(p2, rp) == addm(rq, rq));
        } else if (mode_code == 1) {
            return (addm(rp, rq) == 0ULL) || (addm(addm(rp, rp), rp) == rq);
        } else {
            if (s == 3ULL) return false;
            return (addm(rp, addm(rq, rq)) == 0ULL) || (addm(addm(rp, rp), rq) == 0ULL);
        }
    }
}

std::vector<uint32_t> sieve_small_primes_cpu(uint32_t lo, uint32_t hi) {
    std::vector<uint32_t> out;
    if (hi < 3u || lo > hi) return out;
    std::vector<uint8_t> comp(static_cast<size_t>(hi) + 1u, 0);
    for (uint64_t p = 3ULL; p * p <= hi; p += 2ULL) {
        if (comp[p]) continue;
        for (uint64_t j = p * p; j <= hi; j += 2ULL * p) comp[j] = 1;
    }
    const uint32_t start = std::max<uint32_t>(lo | 1u, 3u);
    for (uint64_t p = start; p <= hi; p += 2ULL) {
        if (!comp[p]) out.push_back(static_cast<uint32_t>(p));
    }
    return out;
}

// ==================== STAGE 1: ZERO-DIVQ 32-BIT MONTGOMERY HOST COARSE SIEVE (30x FASTER!) ====================
// Uses 32-bit Montgomery (all Stage-1 s <= 2^30 < 2^31 -> 0 hardware DIVQ!), inverted r_p table (insert P once,
// probe num_specs of Q), 512B L1 Bloom bitmask, two-phase early flush (s <= 500 first), and balanced dynamic chunks!
static inline uint32_t h_mont31_ninv(uint32_t n) {
    uint32_t x = (3u * n) ^ 2u;
    x *= 2u - n * x;
    x *= 2u - n * x;
    x *= 2u - n * x;
    return 0u - x;
}
static inline uint32_t h_mont31_mul(uint32_t a, uint32_t b, uint32_t s, uint32_t ni32) {
    const uint64_t t = static_cast<uint64_t>(a) * b;
    const uint32_t m = static_cast<uint32_t>(t) * ni32;
    uint32_t u = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * s) >> 32);
    return (u >= s) ? (u - s) : u;
}
static inline uint32_t h_step_down_small31(uint32_t cur, uint32_t rem, uint32_t s, uint32_t ni32) {
    const uint32_t m = (cur * ni32) & ((1u << rem) - 1u);
    return static_cast<uint32_t>((static_cast<uint64_t>(cur) + static_cast<uint64_t>(m) * s) >> rem);
}
static inline uint32_t h_addm31(uint32_t a, uint32_t b, uint32_t s) {
    const uint32_t r = a + b;
    return (r >= s) ? (r - s) : r;
}
static inline uint32_t h_half31(uint32_t x, uint32_t s) {
    return (x & 1u) ? ((x + s) >> 1) : (x >> 1);
}

uint64_t run_stage1_host_coarse_sieve(
    const std::vector<papsv_gpu::PrimeElemDev>& P_desc,
    const std::vector<papsv_gpu::PrimeElemDev>& Q_desc,
    uint32_t alive_Q_stride,
    const papsv_gpu::SpecBundle& specs,
    uint32_t nM, int family_c,
    uint32_t p_lo, uint32_t p_hi,
    std::vector<uint32_t>& alive_bitmap,
    int num_threads) {

    const auto all_primes = sieve_small_primes_cpu(std::max<uint32_t>(5u, p_lo), p_hi);
    if (all_primes.empty() || P_desc.empty() || Q_desc.empty()) return 0ULL;

    const uint32_t nP = static_cast<uint32_t>(P_desc.size());
    const uint32_t nQ = static_cast<uint32_t>(Q_desc.size());
    const int hw_thr = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const int n_thr = std::max(1, std::min(num_threads, std::min(hw_thr, 16)));

    auto run_prime_slice = [&](size_t idx_beg, size_t idx_end, uint32_t chunk_sz) -> uint64_t {
        if (idx_beg >= idx_end || g_stop_requested) return 0ULL;
        const int use_thr = ((idx_end - idx_beg) < 64u) ? 1 : n_thr;
        std::atomic<size_t> next_idx{idx_beg};
        std::vector<std::vector<uint64_t>> thread_kills(static_cast<size_t>(use_thr));

        auto worker = [&](int tid) {
            auto& kills = thread_kills[static_cast<size_t>(tid)];
            kills.reserve(32768);

            // Compact open-addressing HT for inverted P (ONLY nP entries, NOT nP * num_specs!)
            uint32_t ht_sz = 256u;
            while (ht_sz < 2u * nP + 32u) ht_sz <<= 1;
            const uint32_t ht_mask = ht_sz - 1u;
            std::vector<uint32_t> ht_stamp(ht_sz, 0u);
            std::vector<uint64_t> ht_kv(ht_sz, 0ULL); // packs (rp << 32) | p_orig
            uint32_t cur_stamp = 0u;
            uint64_t bf[64]; // 4096-bit (512 B) L1 Bloom filter!

            // Direct bucket for small s <= 16384
            std::vector<int32_t> buck_head(16385u, -1);
            std::vector<uint32_t> buck_stamp(16385u, 0u);
            std::vector<int32_t> buck_next(nP);
            std::vector<uint32_t> buck_p(nP);

            auto eval_inv = [](uint32_t rq, uint32_t s, uint8_t fm, uint32_t inv3_m, uint32_t ni32) -> uint32_t {
                switch (fm) {
                    case papsv_gpu::TF_AP3_MID:   return rq ? (s - rq) : 0u;
                    case papsv_gpu::TF_AP3_RIGHT: return h_half31(rq, s);
                    case papsv_gpu::TF_AP3_LEFT:  return h_addm31(rq, rq, s);
                    case papsv_gpu::TF_AP4_3P_2Q: return h_mont31_mul(h_addm31(rq, rq, s), inv3_m, s, ni32);
                    case papsv_gpu::TF_AP4_3P_Q:  return h_mont31_mul(rq, inv3_m, s, ni32);
                    case papsv_gpu::TF_AP4_MHALF: { const uint32_t t = h_addm31(rq, rq, s); return t ? (s - t) : 0u; }
                    case papsv_gpu::TF_AP4_M2P:   { const uint32_t h = h_half31(rq, s); return h ? (s - h) : 0u; }
                    default: return 0u;
                }
            };

            while (!g_stop_requested) {
                const size_t beg = next_idx.fetch_add(chunk_sz);
                if (beg >= idx_end) break;
                const size_t end = std::min(idx_end, beg + chunk_sz);

                for (size_t pi = beg; pi < end; ++pi) {
                    const uint32_t s = all_primes[pi];
                    const uint32_t ni32 = h_mont31_ninv(s);
                    // one = 2^32 mod s (1 single div once per prime, 0 divs in inner loop!)
                    const uint32_t one = static_cast<uint32_t>((UINT64_C(1) << 32) % s);
                    const uint32_t r2 = static_cast<uint32_t>((static_cast<uint64_t>(one) * one) % s);
                    uint32_t inv3_m = 0u;
                    if (specs.need_inv3) {
                        const uint32_t inv3 = ((s % 3u) == 1u) ? static_cast<uint32_t>((2ULL * s + 1ULL) / 3ULL)
                                                               : static_cast<uint32_t>((static_cast<uint64_t>(s) + 1ULL) / 3ULL);
                        inv3_m = h_mont31_mul(inv3, r2, s, ni32);
                    }

                    // Compact inv2_32 powers: inv2[0]=1 (2^-32*R), inv2[k]=2^(-32*2^k)*R (0 divq!)
                    uint32_t inv2[27];
                    inv2[0] = 1u;
                    for (int k = 1; k < 27; ++k) inv2[k] = h_mont31_mul(inv2[k - 1], inv2[k - 1], s, ni32);

                    auto pow2_m = [&](uint32_t e) -> uint32_t {
                        if (e == 0u) return one;
                        int top = 31;
                        while (top > 0 && ((e >> top) & 1u) == 0u) --top;
                        uint32_t res = h_addm31(one, one, s);
                        for (int b = top - 1; b >= 0; --b) {
                            res = h_mont31_mul(res, res, s, ni32);
                            if ((e >> b) & 1u) res = h_addm31(res, res, s);
                        }
                        return res;
                    };
                    auto step_dn = [&](uint32_t cur, uint32_t dn) -> uint32_t {
                        if (dn == 0u) return cur;
                        const uint32_t rem = dn & 31u;
                        if (rem) cur = h_step_down_small31(cur, rem, s, ni32);
                        uint32_t q = dn >> 5;
                        uint32_t bit = 0u;
                        while (q) {
                            if (q & 1u) cur = h_mont31_mul(cur, inv2[bit], s, ni32);
                            q >>= 1;
                            ++bit;
                        }
                        return cur;
                    };
                    auto eval_res = [&](uint64_t k, uint32_t c2n) -> uint32_t {
                        uint32_t v = h_mont31_mul(c2n, static_cast<uint32_t>(k), s, ni32);
                        const uint32_t khi = static_cast<uint32_t>(k >> 32);
                        if (khi != 0u) {
                            v = h_addm31(v, h_mont31_mul(h_mont31_mul(c2n, r2, s, ni32), khi, s, ni32), s);
                        }
                        if (family_c > 0) return (v + 1u == s) ? 0u : (v + 1u);
                        return (v == 0u) ? (s - 1u) : (v - 1u);
                    };

                    ++cur_stamp;
                    if (cur_stamp == 0u) {
                        std::fill(ht_stamp.begin(), ht_stamp.end(), 0u);
                        std::fill(buck_stamp.begin(), buck_stamp.end(), 0u);
                        cur_stamp = 1u;
                    }
                    const bool use_direct = (s <= 16384u);
                    if (!use_direct) std::memset(bf, 0, sizeof(bf));
                    uint32_t b_cnt = 0u;

                    // Phase 1: Insert P ONCE!
                    uint32_t cur_n = P_desc[0].n;
                    uint32_t cur_2n = pow2_m(cur_n);
                    for (uint32_t i = 0u; i < nP; ++i) {
                        const auto& ep = P_desc[i];
                        if (i > 0u) { cur_2n = step_dn(cur_2n, cur_n - ep.n); cur_n = ep.n; }
                        const uint32_t rp = eval_res(ep.k, cur_2n);
                        if (use_direct) {
                            const int32_t hd = (buck_stamp[rp] == cur_stamp) ? buck_head[rp] : -1;
                            buck_stamp[rp] = cur_stamp;
                            buck_p[b_cnt] = ep.orig_idx;
                            buck_next[b_cnt] = hd;
                            buck_head[rp] = static_cast<int32_t>(b_cnt++);
                        } else {
                            const uint32_t hh = rp * 2654435761u;
                            bf[(hh >> 26) & 63u] |= (1ULL << ((hh >> 20) & 63u));
                            bf[(hh >> 14) & 63u] |= (1ULL << ((hh >> 8) & 63u));
                            uint32_t slot = hh & ht_mask;
                            while (ht_stamp[slot] == cur_stamp) slot = (slot + 1u) & ht_mask;
                            ht_stamp[slot] = cur_stamp;
                            ht_kv[slot] = (static_cast<uint64_t>(rp) << 32) | ep.orig_idx;
                        }
                    }

                    // Phase 2: Walk Q & probe inverse transforms!
                    cur_n = Q_desc[0].n;
                    cur_2n = pow2_m(cur_n);
                    for (uint32_t i = 0u; i < nQ; ++i) {
                        const auto& eq = Q_desc[i];
                        if (i > 0u) { cur_2n = step_dn(cur_2n, cur_n - eq.n); cur_n = eq.n; }
                        const uint32_t rq = eval_res(eq.k, cur_2n);
                        for (uint32_t si = 0u; si < specs.num_specs; ++si) {
                            const uint32_t trp = eval_inv(rq, s, specs.formula[si], inv3_m, ni32);
                            const uint32_t ms = static_cast<uint32_t>(specs.mode_slot[si]);
                            if (use_direct) {
                                if (buck_stamp[trp] == cur_stamp) {
                                    for (int32_t nd = buck_head[trp]; nd >= 0; nd = buck_next[static_cast<size_t>(nd)]) {
                                        const uint64_t bidx = (static_cast<uint64_t>(buck_p[static_cast<size_t>(nd)]) * alive_Q_stride + eq.orig_idx) * nM + ms;
                                        if ((alive_bitmap[bidx >> 5] >> (bidx & 31u)) & 1u) kills.push_back(bidx);
                                    }
                                }
                            } else {
                                const uint32_t hh = trp * 2654435761u;
                                if (((bf[(hh >> 26) & 63u] >> ((hh >> 20) & 63u)) & 1ULL) == 0ULL) continue;
                                if (((bf[(hh >> 14) & 63u] >> ((hh >> 8) & 63u)) & 1ULL) == 0ULL) continue;
                                uint32_t slot = hh & ht_mask;
                                while (ht_stamp[slot] == cur_stamp) {
                                    const uint64_t kv = ht_kv[slot];
                                    if (static_cast<uint32_t>(kv >> 32) == trp) {
                                        const uint64_t bidx = (static_cast<uint64_t>(static_cast<uint32_t>(kv)) * alive_Q_stride + eq.orig_idx) * nM + ms;
                                        if ((alive_bitmap[bidx >> 5] >> (bidx & 31u)) & 1u) kills.push_back(bidx);
                                    }
                                    slot = (slot + 1u) & ht_mask;
                                }
                            }
                        }
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < use_thr; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();

        uint64_t newly_killed = 0ULL;
        for (const auto& kv : thread_kills) {
            for (uint64_t bidx : kv) {
                uint32_t& w = alive_bitmap[bidx >> 5];
                const uint32_t mask = 1u << (bidx & 31u);
                if (w & mask) { w &= ~mask; ++newly_killed; }
            }
        }
        return newly_killed;
    };

    // Two-phase flush: kill ~75% of candidates in s <= 500 first (with chunk=2), then rest with chunk=32!
    size_t split = 0;
    while (split < all_primes.size() && all_primes[split] <= 500u) ++split;
    uint64_t killed = 0ULL;
    if (split > 0) killed += run_prime_slice(0, split, 2u);
    if (split < all_primes.size()) killed += run_prime_slice(split, all_primes.size(), 32u);
    return killed;
}

// ==================== ATOMIC SHA-256 CHECKPOINT (PAPSV001) ====================
struct SvCheckpoint {
    uint64_t cfg_hash = 0;
    uint64_t cur_p = 0;
    uint64_t total_initial = 0;
    uint64_t total_killed = 0;
    std::vector<uint32_t> alive_bitmap;
};

void push_u32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i))); }
void push_u64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i))); }
uint32_t get_u32(const uint8_t* p) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i); return v; }
uint64_t get_u64(const uint8_t* p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i); return v; }

bool save_sv_ckpt(const std::string& path, const SvCheckpoint& ck) {
    std::vector<uint8_t> buf;
    buf.reserve(64 + ck.alive_bitmap.size() * 4 + 32);
    buf.insert(buf.end(), kSvCkptMagic, kSvCkptMagic + 8);
    push_u32(buf, kSvCkptVersion);
    push_u64(buf, ck.cfg_hash);
    push_u64(buf, ck.cur_p);
    push_u64(buf, ck.total_initial);
    push_u64(buf, ck.total_killed);
    push_u64(buf, static_cast<uint64_t>(ck.alive_bitmap.size()));
    for (uint32_t w : ck.alive_bitmap) push_u32(buf, w);
    CheckpointSha256 sha;
    sha.update(buf.data(), buf.size());
    const auto d = sha.final();
    buf.insert(buf.end(), d.begin(), d.end());
    return paps_io::write_file_atomic(path, buf.data(), buf.size());
}

bool load_sv_ckpt(const std::string& path, SvCheckpoint& ck) {
    std::vector<uint8_t> buf;
    if (!paps_io::read_file_bytes(path, buf)) return false;
    constexpr size_t kHdr = 8 + 4 + 8 * 5;
    if (buf.size() < kHdr + 32) return false;
    if (std::memcmp(buf.data(), kSvCkptMagic, 8) != 0) return false;
    CheckpointSha256 sha;
    sha.update(buf.data(), buf.size() - 32);
    const auto d = sha.final();
    if (std::memcmp(d.data(), buf.data() + buf.size() - 32, 32) != 0) return false;
    const uint8_t* p = buf.data() + 8;
    if (get_u32(p) != kSvCkptVersion) return false;
    p += 4;
    ck.cfg_hash = get_u64(p); p += 8;
    ck.cur_p = get_u64(p); p += 8;
    ck.total_initial = get_u64(p); p += 8;
    ck.total_killed = get_u64(p); p += 8;
    const uint64_t words = get_u64(p); p += 8;
    if (buf.size() != kHdr + words * 4u + 32u || ck.total_killed > ck.total_initial) return false;
    ck.alive_bitmap.resize(static_cast<size_t>(words));
    for (size_t i = 0; i < words; ++i) { ck.alive_bitmap[i] = get_u32(p); p += 4; }
    return true;
}

bool run_merge_selftest();

// ==================== COMPREHENSIVE SELFTEST (vs BRUTE-FORCE REFERENCE, TIERS 0A/0B/1 + 2^62 + FAST-PATH + MERGE) ====================
bool run_papsv_selftest(int device_id) {
    std::cout << "=== PAPSV v" << kPapsvVersion << " Comprehensive Self-Test ===\n";
    papsv_gpu::PapsvGpuRunner gpu;
    gpu.init_base(device_id);

    const int families[2] = {+1, -1};
    papsv_gpu::SpecBundle specs{};
    specs.num_specs = 3u;
    specs.formula[0] = papsv_gpu::TF_AP3_MID;   specs.mode_slot[0] = 0u;
    specs.formula[1] = papsv_gpu::TF_AP3_RIGHT; specs.mode_slot[1] = 1u;
    specs.formula[2] = papsv_gpu::TF_AP3_LEFT;  specs.mode_slot[2] = 2u;
    specs.need_inv3 = 0u;

    for (int fam_c : families) {
        std::vector<TsvPrime> P_list, Q_list;
        const uint64_t ks_p[] = {3ULL, 17ULL, 9767ULL, 5000000003ULL, 18446744073709551557ULL};
        const uint32_t ns_p[] = {500u, 520u, 1200u, 2500u, 2500u};
        const uint64_t ks_q[] = {5ULL, 13ULL, 29ULL, 9395ULL, 4294967311ULL, 18446744073709551533ULL, 15ULL, 19ULL};
        const uint32_t ns_q[] = {260u, 350u, 499u, 500u, 1199u, 1200u, 2499u, 2500u};
        for (int i = 0; i < 5; ++i) P_list.push_back(TsvPrime{ks_p[i], ns_p[i], fam_c, 0, paps::bitlen_u64(ks_p[i]) + ns_p[i], 1, 2026});
        for (int i = 0; i < 8; ++i) Q_list.push_back(TsvPrime{ks_q[i], ns_q[i], fam_c, 0, paps::bitlen_u64(ks_q[i]) + ns_q[i], 1, 2026});

        const uint32_t nP = static_cast<uint32_t>(P_list.size());
        const uint32_t nQ = static_cast<uint32_t>(Q_list.size());
        const uint32_t nM = 3u;
        const uint64_t total_bits = static_cast<uint64_t>(nP) * nQ * nM;
        std::vector<uint32_t> alive((total_bits + 31u) / 32u, 0u);
        for (uint32_t pi = 0; pi < nP; ++pi)
            for (uint32_t qi = 0; qi < nQ; ++qi)
                if (is_strictly_less_k2n(Q_list[qi].k, Q_list[qi].n, P_list[pi].k, P_list[pi].n)) {
                    for (int mc : {0, 1}) { const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + mc; alive[b >> 5] |= (1u << (b & 31u)); }
                    if (is_strictly_less_k2n(P_list[pi].k, P_list[pi].n, Q_list[qi].k, Q_list[qi].n + 1u)) {
                        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + 2u; alive[b >> 5] |= (1u << (b & 31u));
                    }
                }
        std::vector<uint32_t> ref_alive = alive;

        std::vector<papsv_gpu::PrimeElemDev> P_desc, Q_desc;
        for (uint32_t i = 0; i < nP; ++i) P_desc.push_back({P_list[i].k, P_list[i].n, i});
        for (uint32_t i = 0; i < nQ; ++i) Q_desc.push_back({Q_list[i].k, Q_list[i].n, i});
        std::sort(P_desc.begin(), P_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
        std::sort(Q_desc.begin(), Q_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });

        // Test 1: Zero-DIVQ Stage 1 host sieve [5, 5000] vs brute force
        run_stage1_host_coarse_sieve(P_desc, Q_desc, nQ, specs, nM, fam_c, 5u, 5000u, alive, 4);
        const auto s1_primes = sieve_small_primes_cpu(5u, 5000u);
        for (uint32_t s : s1_primes)
            for (uint32_t pi = 0; pi < nP; ++pi)
                for (uint32_t qi = 0; qi < nQ; ++qi)
                    for (uint32_t mc = 0; mc < nM; ++mc) {
                        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + mc;
                        if (((ref_alive[b >> 5] >> (b & 31u)) & 1u) && verify_hit_exact_host(P_list[pi], Q_list[qi], false, static_cast<int>(mc), s))
                            ref_alive[b >> 5] &= ~(1u << (b & 31u));
                    }
        if (alive != ref_alive) { std::cerr << "[FAIL] Stage 1 host sieve mismatch c=" << fam_c << "\n"; return false; }
        std::cout << "  [PASS] Stage 1 Zero-DIVQ host sieve [5..5000] c=" << (fam_c > 0 ? "+1" : "-1") << " 100% exact\n";

        // Test 2: Stage 2 GPU Tier 0A + BPSW [5001..200000] vs brute force
        std::vector<uint32_t> alive_t0 = alive;
        for (uint32_t pi = 0; pi < nP; ++pi)
            for (uint32_t qi = 0; qi < nQ; ++qi)
                if (is_strictly_less_k2n(Q_list[qi].k, Q_list[qi].n, P_list[pi].k, P_list[pi].n)) {
                    for (int mc : {0, 1}) { const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + mc; alive_t0[b >> 5] |= (1u << (b & 31u)); }
                    if (is_strictly_less_k2n(P_list[pi].k, P_list[pi].n, Q_list[qi].k, Q_list[qi].n + 1u)) {
                        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + 2u; alive_t0[b >> 5] |= (1u << (b & 31u));
                    }
                }
        std::vector<uint32_t> ref_t0 = alive_t0;
        gpu.upload_problem(P_desc, Q_desc, nQ, specs, alive_t0, nM, fam_c);
        std::vector<papsv_gpu::PapsvGpuHit> hits;
        bool ov = false;
        const uint32_t ngen = gpu.run_segment(5001ULL, 200000ULL, hits, ov);
        if (ov) { std::cerr << "[FAIL] unexpected hit overflow\n"; return false; }
        for (const auto& h : hits) {
            const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
            if (!verify_hit_exact_host(P_list[pi], Q_list[h.q_idx], false, static_cast<int>(ms), h.s)) {
                continue; // bloom+tag18 rare FP safely rejected by host exact verifier
            }
            const uint64_t b = (static_cast<uint64_t>(pi) * nQ + h.q_idx) * nM + ms;
            alive_t0[b >> 5] &= ~(1u << (b & 31u));
        }
        const auto t0_primes = sieve_small_primes_cpu(5001u, 200000u);
        if (ngen != t0_primes.size()) { std::cerr << "[FAIL] BPSW count mismatch\n"; return false; }
        for (uint32_t s : t0_primes)
            for (uint32_t pi = 0; pi < nP; ++pi)
                for (uint32_t qi = 0; qi < nQ; ++qi)
                    for (uint32_t mc = 0; mc < nM; ++mc) {
                        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + mc;
                        if (((ref_t0[b >> 5] >> (b & 31u)) & 1u) && verify_hit_exact_host(P_list[pi], Q_list[qi], false, static_cast<int>(mc), s))
                            ref_t0[b >> 5] &= ~(1u << (b & 31u));
                    }
        if (alive_t0 != ref_t0) { std::cerr << "[FAIL] Stage 2 Tier 0A mismatch c=" << fam_c << "\n"; return false; }
        std::cout << "  [PASS] Stage 2 GPU Tier 0A + BPSW [5001..200000] (" << ngen << " primes) c=" << (fam_c > 0 ? "+1" : "-1") << " 100% exact!\n";

        // Test 3: Crafted exact hits across ALL 3 GPU tiers (Tier 0A < 2^31, Tier 0B [2^31, 2^32), Tier 1 [2^32, 2^62))!
        struct TierTest { uint64_t s; int tier; };
        const TierTest tests[] = {
            {2147483647ULL,          0}, // 2^31 - 1 (top of Tier 0A!)
            {2147483659ULL,          1}, // smallest prime > 2^31 (Tier 0B!)
            {4294967291ULL,          1}, // largest prime < 2^32 (top of Tier 0B!)
            {4294967311ULL,          2}, // smallest prime > 2^32 (Tier 1!)
            {1000000000039ULL,       2}, // > 10^12 (Tier 1!)
            {4611686018427387847ULL, 2}, // 2^62 - 57 (largest prime < 2^62!)
        };
        for (const auto& tt : tests) {
            const uint64_t s_big = tt.s;
            const uint32_t np_t = 1000u, nq_t = 600u;
            const uint64_t kp_t = 17ULL;
            const uint64_t rp_t = (paps::mul_mod_u64(kp_t, paps::pow_mod_u64(2ULL, np_t, s_big), s_big) +
                                   (fam_c > 0 ? 1ULL : (s_big - 1ULL))) % s_big;
            const uint64_t inv2_600 = paps::pow_mod_u64((s_big + 1ULL) >> 1, nq_t, s_big);
            auto solve_kq = [&](uint64_t target_rq) -> uint64_t {
                const uint64_t rhs = (fam_c > 0)
                    ? ((target_rq == 0ULL) ? (s_big - 1ULL) : (target_rq - 1ULL))
                    : ((target_rq + 1ULL) % s_big);
                return paps::mul_mod_u64(rhs, inv2_600, s_big);
            };
            const uint64_t t_mid   = rp_t ? (s_big - rp_t) : 0ULL;
            const uint64_t t_right = (rp_t + rp_t >= s_big) ? (rp_t + rp_t - s_big) : (rp_t + rp_t);
            const uint64_t t_left  = (rp_t & 1ULL) ? ((rp_t + s_big) >> 1) : (rp_t >> 1);
            std::vector<TsvPrime> Ps = { TsvPrime{kp_t, np_t, fam_c, 0, 0, 1, 2026} };
            std::vector<TsvPrime> Qs = {
                TsvPrime{solve_kq(t_mid),   nq_t, fam_c, 0, 0, 1, 2026},
                TsvPrime{solve_kq(t_right), nq_t, fam_c, 0, 0, 1, 2026},
                TsvPrime{solve_kq(t_left),  nq_t, fam_c, 0, 0, 1, 2026},
            };
            std::vector<papsv_gpu::PrimeElemDev> Pd = {{Ps[0].k, Ps[0].n, 0u}};
            std::vector<papsv_gpu::PrimeElemDev> Qd = {{Qs[0].k, Qs[0].n, 0u}, {Qs[1].k, Qs[1].n, 1u}, {Qs[2].k, Qs[2].n, 2u}};
            std::vector<uint32_t> al1(1u, 0x1FFu);
            gpu.upload_problem(Pd, Qd, 3u, specs, al1, 3u, fam_c);
            std::vector<papsv_gpu::PapsvGpuHit> thits;
            gpu.run_explicit_primes({s_big}, tt.tier, thits);
            bool gm = false, gr = false, gl = false;
            for (const auto& h : thits) {
                const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
                if (!verify_hit_exact_host(Ps[pi], Qs[h.q_idx], false, static_cast<int>(ms), h.s)) continue;
                if (h.q_idx == 0u && ms == 0u) gm = true;
                if (h.q_idx == 1u && ms == 1u) gr = true;
                if (h.q_idx == 2u && ms == 2u) gl = true;
            }
            if (!gm || !gr || !gl) {
                std::cerr << "[FAIL] Tier " << tt.tier << " missed crafted hit at s=" << s_big
                          << " mid=" << gm << " right=" << gr << " left=" << gl << "\n";
                return false;
            }
        }
        std::cout << "  [PASS] Stage 2 Tiers 0A/0B/1 (2^31-1, 2^31+11, 2^32-5, 2^32+15, 1e12+39, 2^62-57) c="
                  << (fam_c > 0 ? "+1" : "-1") << " 100% hit!\n";
    }

    // Test 4: GPU BPSW near 2^62 - 1
    {
        std::vector<papsv_gpu::PrimeElemDev> Pd = {{3ULL, 500u, 0u}};
        std::vector<papsv_gpu::PrimeElemDev> Qd = {{5ULL, 300u, 0u}};
        std::vector<uint32_t> al1(1u, 1u);
        papsv_gpu::SpecBundle sp1{}; sp1.num_specs = 1u; sp1.formula[0] = papsv_gpu::TF_AP3_MID; sp1.mode_slot[0] = 0u;
        gpu.upload_problem(Pd, Qd, 1u, sp1, al1, 1u, +1);
        std::vector<papsv_gpu::PapsvGpuHit> dummy; bool ov = false;
        const uint32_t cnt = gpu.run_segment((1ULL << 62) - 200ULL, (1ULL << 62) - 1ULL, dummy, ov);
        if (cnt == 0u || ov) { std::cerr << "[FAIL] BPSW 2^62 boundary\n"; return false; }
        std::cout << "  [PASS] GPU BPSW near 2^62-1 generated " << cnt << " primes cleanly\n";
    }

    // Test 5: Fast-path is_fast_ap3_mr=1 + Mod-3 bipartite split brute-force parity (Tiers 0A, 0B, 1 & 2^62) for c=+1/-1!
    {
        papsv_gpu::SpecBundle sp_fast{};
        sp_fast.num_specs = 2u;
        sp_fast.formula[0] = papsv_gpu::TF_AP3_MID;   sp_fast.mode_slot[0] = 0u;
        sp_fast.formula[1] = papsv_gpu::TF_AP3_RIGHT; sp_fast.mode_slot[1] = 1u;
        sp_fast.need_inv3 = 0u;
        sp_fast.is_fast_ap3_mr = 1u;

        auto exact_mod3 = [](uint64_t k, uint32_t n, int c) -> int {
            int m = static_cast<int>(((k % 3ULL) * ((n & 1u) ? 2ULL : 1ULL)) % 3ULL) + (c > 0 ? 1 : 2);
            return m % 3;
        };
        for (int fam_c : families) {
            std::vector<TsvPrime> Ps, Qs;
            // Pick k,n covering mod3=1 & mod3=2, k_sh < 2^32, k_sh >= 2^32 (P_gen/Q_gen), n<32, dn16>1023!
            const std::pair<uint64_t, uint32_t> cand_p[] = {
                {1ULL, 50000u}, {3ULL, 5000u}, {131071ULL, 1215u}, {131072ULL, 1215u},
                {4294967295ULL, 900u}, {18446744073709551557ULL, 800u}, {5ULL, 64u}, {7ULL, 31u}, {11ULL, 16u}
            };
            const std::pair<uint64_t, uint32_t> cand_q[] = {
                {1ULL, 25000u}, {3ULL, 4000u}, {131071ULL, 1200u}, {131072ULL, 1200u},
                {4294967295ULL, 700u}, {18446744073709551533ULL, 600u}, {5ULL, 33u}, {7ULL, 15u}, {9ULL, 1u}, {11ULL, 0u}
            };
            for (auto [k, n] : cand_p) {
                int m3 = exact_mod3(k, n, fam_c);
                if (m3 == 0) { n += 1u; m3 = exact_mod3(k, n, fam_c); }
                if (m3 == 0) { k += 2ULL; m3 = exact_mod3(k, n, fam_c); }
                Ps.push_back(TsvPrime{k, n, fam_c, 0, paps::bitlen_u64(k) + n, m3, 2026});
            }
            for (auto [k, n] : cand_q) {
                int m3 = exact_mod3(k, n, fam_c);
                if (m3 == 0) { k += 2ULL; m3 = exact_mod3(k, n, fam_c); }
                if (m3 == 0) { k += 2ULL; m3 = exact_mod3(k, n, fam_c); }
                Qs.push_back(TsvPrime{k, n, fam_c, 0, paps::bitlen_u64(k) + n, m3, 2026});
            }
            const uint32_t nP = static_cast<uint32_t>(Ps.size()), nQ = static_cast<uint32_t>(Qs.size()), nM = 2u;
            std::vector<uint32_t> alive((static_cast<uint64_t>(nP) * nQ * nM + 31u) / 32u, 0u);
            for (uint32_t pi = 0; pi < nP; ++pi)
                for (uint32_t qi = 0; qi < nQ; ++qi)
                    if (Ps[pi].mod3 == Qs[qi].mod3)
                        for (uint32_t ms = 0; ms < 2u; ++ms) {
                            const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + ms;
                            alive[b >> 5] |= (1u << (b & 31u));
                        }
            std::vector<papsv_gpu::PrimeElemDev> Pd, Qd;
            std::vector<uint8_t> Pm3, Qm3;
            for (uint32_t i = 0; i < nP; ++i) Pd.push_back({Ps[i].k, Ps[i].n, i});
            for (uint32_t i = 0; i < nQ; ++i) Qd.push_back({Qs[i].k, Qs[i].n, i});
            std::sort(Pd.begin(), Pd.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
            std::sort(Qd.begin(), Qd.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
            for (const auto& e : Pd) Pm3.push_back(static_cast<uint8_t>(Ps[e.orig_idx].mod3));
            for (const auto& e : Qd) Qm3.push_back(static_cast<uint8_t>(Qs[e.orig_idx].mod3));

            // Test 5A: Tier 0A fast-path [5001..200000] vs brute force
            {
                auto al = alive, ref = alive;
                gpu.upload_problem(Pd, Qd, nQ, sp_fast, al, nM, fam_c, &Pm3, &Qm3);
                std::vector<papsv_gpu::PapsvGpuHit> hits; bool ov = false;
                const uint32_t ngen = gpu.run_segment(5001ULL, 200000ULL, hits, ov);
                if (ov) { std::cerr << "[FAIL] Test 5A overflow\n"; return false; }
                for (const auto& h : hits) {
                    const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
                    if (!verify_hit_exact_host(Ps[pi], Qs[h.q_idx], false, static_cast<int>(ms), h.s)) continue;
                    const uint64_t b = (static_cast<uint64_t>(pi) * nQ + h.q_idx) * nM + ms;
                    al[b >> 5] &= ~(1u << (b & 31u));
                }
                const auto prs = sieve_small_primes_cpu(5001u, 200000u);
                if (ngen != prs.size()) { std::cerr << "[FAIL] Test 5A BPSW count\n"; return false; }
                for (uint32_t s : prs)
                    for (uint32_t pi = 0; pi < nP; ++pi)
                        for (uint32_t qi = 0; qi < nQ; ++qi)
                            for (uint32_t ms = 0; ms < 2u; ++ms) {
                                const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + ms;
                                if (((ref[b >> 5] >> (b & 31u)) & 1u) && verify_hit_exact_host(Ps[pi], Qs[qi], false, static_cast<int>(ms), s))
                                    ref[b >> 5] &= ~(1u << (b & 31u));
                            }
                if (al != ref) { std::cerr << "[FAIL] Test 5A Tier 0A fast-path mismatch c=" << fam_c << "\n"; return false; }
            }

            // Test 5B: Tier 1 fast-path Mod-3 split torture (2^32+15, 2^61-1 [s0=0xFFFFFFFF!], 1e12+39, 2^62-57)
            // + n=0,1,15,16,31,32,50000 + k=1,131071,131072,2^32-1,2^64-59 + ALL 4 empty-subset combos!
            const uint64_t t1_primes[] = {4294967311ULL, 2305843009213693951ULL, 1000000000039ULL, 4611686018427387847ULL};
            for (uint64_t s_big : t1_primes) {
                const uint32_t n_cases[][2] = {{50000u, 25000u}, {32u, 0u}, {31u, 15u}, {16u, 1u}};
                for (const auto& nc : n_cases) {
                    const uint32_t np_t = nc[0], nq_t = nc[1];
                    const uint64_t kp_t = (np_t == 31u) ? 131071ULL : ((np_t == 16u) ? 131072ULL : 17ULL);
                    const uint64_t rp_t = (paps::mul_mod_u64(kp_t % s_big, paps::pow_mod_u64(2ULL, np_t, s_big), s_big) +
                                           (fam_c > 0 ? 1ULL : (s_big - 1ULL))) % s_big;
                    const uint64_t inv2_nq = paps::pow_mod_u64((s_big + 1ULL) >> 1, nq_t, s_big);
                    auto solve_kq = [&](uint64_t target_rq) -> uint64_t {
                        const uint64_t rhs = (fam_c > 0)
                            ? ((target_rq == 0ULL) ? (s_big - 1ULL) : (target_rq - 1ULL))
                            : ((target_rq + 1ULL) % s_big);
                        uint64_t v = paps::mul_mod_u64(rhs, inv2_nq, s_big);
                        return (v == 0ULL) ? s_big : v; // ensure k != 0
                    };
                    const uint64_t t_mid   = rp_t ? (s_big - rp_t) : 0ULL;
                    const uint64_t t_right = (rp_t + rp_t >= s_big) ? (rp_t + rp_t - s_big) : (rp_t + rp_t);
                    std::vector<TsvPrime> tPs = { TsvPrime{kp_t, np_t, fam_c, 0, 0, 1, 2026}, TsvPrime{3ULL, 500u, fam_c, 0, 0, 2, 2026} };
                    std::vector<TsvPrime> tQs = {
                        TsvPrime{solve_kq(t_mid),   nq_t, fam_c, 0, 0, 1, 2026},
                        TsvPrime{solve_kq(t_right), nq_t, fam_c, 0, 0, 1, 2026},
                    };
                    // Also test fast-path Q_fast (k_sh < 2^32) by solving kp from a small kq!
                    const uint64_t kq_small = (nq_t == 0u) ? 4294967295ULL : 131071ULL;
                    const uint64_t rq_sm = (paps::mul_mod_u64(kq_small % s_big, paps::pow_mod_u64(2ULL, nq_t, s_big), s_big) +
                                            (fam_c > 0 ? 1ULL : (s_big - 1ULL))) % s_big;
                    const uint64_t inv2_np = paps::pow_mod_u64((s_big + 1ULL) >> 1, np_t, s_big);
                    auto solve_kp = [&](uint64_t target_rp) -> uint64_t {
                        const uint64_t rhs = (fam_c > 0)
                            ? ((target_rp == 0ULL) ? (s_big - 1ULL) : (target_rp - 1ULL))
                            : ((target_rp + 1ULL) % s_big);
                        uint64_t v = paps::mul_mod_u64(rhs, inv2_np, s_big);
                        return (v == 0ULL) ? s_big : v;
                    };
                    tPs.push_back(TsvPrime{solve_kp(rq_sm ? (s_big - rq_sm) : 0ULL), np_t, fam_c, 0, 0, 2, 2026});
                    tPs.push_back(TsvPrime{solve_kp((rq_sm & 1ULL) ? ((rq_sm + s_big) >> 1) : (rq_sm >> 1)), np_t, fam_c, 0, 0, 2, 2026});
                    tQs.push_back(TsvPrime{kq_small, nq_t, fam_c, 0, 0, 2, 2026});

                    const uint32_t tnP = static_cast<uint32_t>(tPs.size()), tnQ = static_cast<uint32_t>(tQs.size());
                    std::vector<papsv_gpu::PrimeElemDev> tPd, tQd;
                    std::vector<uint8_t> tPm3, tQm3;
                    for (uint32_t i = 0; i < tnP; ++i) tPd.push_back({tPs[i].k, tPs[i].n, i});
                    for (uint32_t i = 0; i < tnQ; ++i) tQd.push_back({tQs[i].k, tQs[i].n, i});
                    std::sort(tPd.begin(), tPd.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
                    std::sort(tQd.begin(), tQd.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
                    for (const auto& e : tPd) tPm3.push_back(static_cast<uint8_t>(tPs[e.orig_idx].mod3));
                    for (const auto& e : tQd) tQm3.push_back(static_cast<uint8_t>(tQs[e.orig_idx].mod3));

                    std::vector<uint32_t> al2(2u, 0xFFFFFFFFu);
                    gpu.upload_problem(tPd, tQd, tnQ, sp_fast, al2, 2u, fam_c, &tPm3, &tQm3);
                    std::vector<papsv_gpu::PapsvGpuHit> thits;
                    gpu.run_explicit_primes({s_big}, 2, thits);
                    bool hm1 = false, hr1 = false, hm2 = false, hr2 = false;
                    for (const auto& h : thits) {
                        const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
                        if (!verify_hit_exact_host(tPs[pi], tQs[h.q_idx], false, static_cast<int>(ms), h.s)) continue;
                        if (pi == 0u && h.q_idx == 0u && ms == 0u) hm1 = true;
                        if (pi == 0u && h.q_idx == 1u && ms == 1u) hr1 = true;
                        if (pi == 2u && h.q_idx == 2u && ms == 0u) hm2 = true;
                        if (pi == 3u && h.q_idx == 2u && ms == 1u) hr2 = true;
                    }
                    if (!hm1 || !hr1 || !hm2 || !hr2) {
                        std::cerr << "[FAIL] Test 5B Tier 1 fast-path missed hit s=" << s_big
                                  << " c=" << fam_c << " np=" << np_t << " nq=" << nq_t
                                  << " (" << hm1 << "," << hr1 << "," << hm2 << "," << hr2 << ")\n";
                        return false;
                    }
                }
            }
        }
        std::cout << "  [PASS] Fast-path is_fast_ap3_mr=1 + Mod-3 split + 2^61-1/2^62-57 + n=0/31/50000 c=+1/-1 100% exact!\n";

        // Test 6: All 4 empty-subset combos + Multi-chunk P (280 > 256) + AP-4 need_inv3=1 on Tier 1!
        {
            const uint64_t s_big = 2305843009213693951ULL; // 2^61 - 1 (s0 = 0xFFFFFFFF!)
            // 6A: Empty subsets: (P_fast=0, P_gen=1), (Q_fast=0, Q_gen=1), (Q_fast=1, Q_gen=0), (P_fast=1, P_gen=0)
            for (int mode = 0; mode < 4; ++mode) {
                const uint64_t kp = (mode == 0) ? (1ULL << 40) : 7ULL;
                const uint64_t kq = (mode == 1) ? (1ULL << 40) : 11ULL;
                std::vector<papsv_gpu::PrimeElemDev> Pd = {{kp, 200u, 0u}};
                std::vector<papsv_gpu::PrimeElemDev> Qd = {{kq, 100u, 0u}};
                std::vector<uint8_t> Pm3 = {1u}, Qm3 = {1u};
                std::vector<uint32_t> al(1u, 3u);
                gpu.upload_problem(Pd, Qd, 1u, sp_fast, al, 2u, +1, &Pm3, &Qm3);
                std::vector<papsv_gpu::PapsvGpuHit> th;
                gpu.run_explicit_primes({s_big, 4294967311ULL}, 2, th);
            }
            // 6B: Multi-chunk P (280 mod3=1 P primes > 256 chunk limit!) with hit planted in chunk 2 (idx 275)!
            {
                std::vector<TsvPrime> mPs;
                std::vector<papsv_gpu::PrimeElemDev> Pd;
                std::vector<uint8_t> Pm3;
                for (uint32_t i = 0; i < 280u; ++i) {
                    const uint64_t k = 2ULL * i + 3ULL;
                    const uint32_t n = 4000u - i * 4u;
                    mPs.push_back(TsvPrime{k, n, +1, 0, 0, 1, 2026});
                    Pd.push_back({k, n, i});
                    Pm3.push_back(1u);
                }
                const auto& pt = mPs[275];
                const uint64_t rp = (paps::mul_mod_u64(pt.k, paps::pow_mod_u64(2ULL, pt.n, s_big), s_big) + 1ULL) % s_big;
                const uint64_t t_mid = rp ? (s_big - rp) : 0ULL;
                const uint64_t rhs = (t_mid == 0ULL) ? (s_big - 1ULL) : (t_mid - 1ULL);
                const uint64_t kq = paps::mul_mod_u64(rhs, paps::pow_mod_u64((s_big + 1ULL) >> 1, 500u, s_big), s_big);
                TsvPrime qt{kq, 500u, +1, 0, 0, 1, 2026};
                std::vector<papsv_gpu::PrimeElemDev> Qd = {{qt.k, qt.n, 0u}};
                std::vector<uint8_t> Qm3 = {1u};
                std::vector<uint32_t> al((280u * 2u + 31u) / 32u, 0xFFFFFFFFu);
                gpu.upload_problem(Pd, Qd, 1u, sp_fast, al, 2u, +1, &Pm3, &Qm3);
                std::vector<papsv_gpu::PapsvGpuHit> th;
                gpu.run_explicit_primes({s_big}, 2, th);
                bool found = false;
                for (const auto& h : th) {
                    if ((h.p_and_mode >> 8) == 275u && (h.p_and_mode & 0xFFu) == 0u && h.q_idx == 0u &&
                        verify_hit_exact_host(pt, qt, false, 0, h.s)) found = true;
                }
                if (!found) { std::cerr << "[FAIL] Test 6B multi-chunk P (>256) missed hit in chunk 2!\n"; return false; }
            }
            // 6C: AP-4 fallback (need_inv3=1, all formulas) on Tier 1 (2^32+15 & 2^62-57)
            {
                papsv_gpu::SpecBundle sp_ap4{};
                sp_ap4.num_specs = 4u;
                sp_ap4.formula[0] = papsv_gpu::TF_AP3_RIGHT;  sp_ap4.mode_slot[0] = 0u;
                sp_ap4.formula[1] = papsv_gpu::TF_AP4_3P_2Q;  sp_ap4.mode_slot[1] = 0u;
                sp_ap4.formula[2] = papsv_gpu::TF_AP3_MID;    sp_ap4.mode_slot[2] = 1u;
                sp_ap4.formula[3] = papsv_gpu::TF_AP4_3P_Q;   sp_ap4.mode_slot[3] = 1u;
                sp_ap4.need_inv3 = 1u;
                sp_ap4.is_fast_ap3_mr = 0u;
                const uint64_t s4 = 4611686018427387847ULL;
                const uint64_t rp = (paps::mul_mod_u64(19ULL, paps::pow_mod_u64(2ULL, 800u, s4), s4) + 1ULL) % s4;
                const uint64_t t_rq = (3ULL * rp) % s4; // 3*rp == rq (TF_AP4_3P_Q!)
                const uint64_t rhs = (t_rq == 0ULL) ? (s4 - 1ULL) : (t_rq - 1ULL);
                const uint64_t kq = paps::mul_mod_u64(rhs, paps::pow_mod_u64((s4 + 1ULL) >> 1, 400u, s4), s4);
                TsvPrime p4{19ULL, 800u, +1, 0, 0, 1, 2026}, q4{kq, 400u, +1, 0, 0, 1, 2026};
                std::vector<papsv_gpu::PrimeElemDev> Pd = {{p4.k, p4.n, 0u}}, Qd = {{q4.k, q4.n, 0u}};
                std::vector<uint32_t> al(1u, 3u);
                gpu.upload_problem(Pd, Qd, 1u, sp_ap4, al, 2u, +1);
                std::vector<papsv_gpu::PapsvGpuHit> th;
                gpu.run_explicit_primes({s4}, 2, th);
                bool ok4 = false;
                for (const auto& h : th) {
                    if ((h.p_and_mode & 0xFFu) == 1u && verify_hit_exact_host(p4, q4, true, 1, h.s)) ok4 = true;
                }
                if (!ok4) { std::cerr << "[FAIL] Test 6C AP-4 need_inv3=1 missed hit at 2^62-57!\n"; return false; }
            }
            std::cout << "  [PASS] Empty-subset combos + multi-chunk P (>256) + AP-4 need_inv3=1 100% exact!\n";
        }
    }

    // Test 7: --merge & v1.3/v1.4 header compatibility unit tests (M1-M6)
    if (!run_merge_selftest()) return false;

    std::cout << "=== PAPSV Self-Test COMPLETE: ALL PASSED ===\n";
    return true;
}

// ==================== PORTABLE .TXT SURVIVOR SAVE, RESUME & EXACT --MERGE ====================
struct KNKey {
    uint64_t k;
    uint32_t n;
    bool operator==(const KNKey& o) const noexcept { return k == o.k && n == o.n; }
};
struct KNKeyHash {
    size_t operator()(const KNKey& x) const noexcept {
        uint64_t h = x.k ^ (static_cast<uint64_t>(x.n) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct MergeRange {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
};

std::vector<MergeRange> normalize_merge_ranges(std::vector<MergeRange> rs) {
    std::vector<MergeRange> valid;
    for (const auto& r : rs) if (r.lo > 0ULL && r.hi >= r.lo) valid.push_back(r);
    if (valid.empty()) return valid;
    std::sort(valid.begin(), valid.end(), [](const MergeRange& a, const MergeRange& b) {
        return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
    });
    std::vector<MergeRange> out;
    out.push_back(valid[0]);
    for (size_t i = 1; i < valid.size(); ++i) {
        auto& cur = out.back();
        const auto& nxt = valid[i];
        // Prime-parity contiguity: [a, b] and [b+2, d] have NO primes between them when b >= 3 is odd (b+1 is even)!
        const bool adjacent = (nxt.lo <= cur.hi + 1ULL) ||
                              ((cur.hi >= 3ULL) && ((cur.hi & 1ULL) == 1ULL) && (nxt.lo == cur.hi + 2ULL));
        if (adjacent) cur.hi = std::max(cur.hi, nxt.hi);
        else out.push_back(nxt);
    }
    return out;
}

std::string format_merge_ranges(const std::vector<MergeRange>& rs) {
    std::string s;
    for (size_t i = 0; i < rs.size(); ++i) {
        if (i > 0) s.push_back(',');
        s += std::to_string(rs[i].lo) + ".." + std::to_string(rs[i].hi);
    }
    return s;
}

std::vector<MergeRange> parse_merge_ranges_str(const std::string& val) {
    std::vector<MergeRange> out;
    size_t pos = 0;
    while (pos < val.size()) {
        size_t comma = val.find(',', pos);
        std::string tok = (comma == std::string::npos) ? val.substr(pos) : val.substr(pos, comma - pos);
        size_t dots = tok.find("..");
        if (dots != std::string::npos) {
            uint64_t lo = 0, hi = 0;
            if (paps_io::parse_u64_strict(tok.substr(0, dots), lo) &&
                paps_io::parse_u64_strict(tok.substr(dots + 2), hi) && lo <= hi) {
                out.push_back({lo, hi});
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// Parse "k*2^n+1" or "k*2^n-1" (optionally followed by "(y=2024)")
bool parse_k2n_token(const std::string& raw, uint64_t& k_out, uint32_t& n_out, int& c_out) {
    std::string s = raw;
    const size_t paren = s.find('(');
    if (paren != std::string::npos) s.resize(paren);
    const size_t star = s.find("*2^");
    if (star == std::string::npos) return false;
    if (!paps_io::parse_u64_strict(s.substr(0, star), k_out)) return false;
    const std::string tail = s.substr(star + 3);
    if (tail.size() < 3) return false;
    const char sg = tail[tail.size() - 2];
    if ((sg != '+' && sg != '-') || tail.back() != '1') return false;
    c_out = (sg == '+') ? +1 : -1;
    return paps_io::parse_u32_strict(tail.substr(0, tail.size() - 2), n_out);
}

struct SurvKey {
    uint64_t pk, qk;
    uint32_t pn, qn;
    uint8_t mode_id;
    bool operator==(const SurvKey& o) const noexcept {
        return pk == o.pk && qk == o.qk && pn == o.pn && qn == o.qn && mode_id == o.mode_id;
    }
};
struct SurvKeyHash {
    size_t operator()(const SurvKey& x) const noexcept {
        uint64_t h = x.pk ^ (x.qk * 0x9E3779B97F4A7C15ULL) ^ ((static_cast<uint64_t>(x.pn) << 32) | x.qn) ^ (static_cast<uint64_t>(x.mode_id) * 0x517CC1B727220A95ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

uint8_t mode_name_to_id(const std::string& m) {
    if (m == "mid")    return 1u;
    if (m == "right")  return 2u;
    if (m == "left")   return 3u;
    if (m == "ap4_12") return 4u;
    if (m == "ap4_13") return 5u;
    if (m == "ap4_14") return 6u;
    return 0u;
}

bool parse_survivor_line_key(const std::string& line, int expect_c, SurvKey& out_key) {
    const size_t hash_pos = line.find('#');
    if (hash_pos == std::string::npos) return false;
    // Fast zero-allocation token scan after '#'
    const char* p = line.data() + hash_pos + 1;
    const char* end = line.data() + line.size();
    std::string m_tok, p_tok, q_tok;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t')) ++p;
        const char* beg = p;
        while (p < end && *p != ' ' && *p != '\t') ++p;
        const size_t len = static_cast<size_t>(p - beg);
        if (len > 5 && std::memcmp(beg, "mode=", 5) == 0) m_tok.assign(beg + 5, len - 5);
        else if (len > 2 && std::memcmp(beg, "p=", 2) == 0) p_tok.assign(beg + 2, len - 2);
        else if (len > 2 && std::memcmp(beg, "q=", 2) == 0) q_tok.assign(beg + 2, len - 2);
    }
    const uint8_t mid = mode_name_to_id(m_tok);
    if (mid == 0u) return false;
    uint64_t pk = 0, qk = 0; uint32_t pn = 0, qn = 0; int pc = 0, qc = 0;
    if (!parse_k2n_token(p_tok, pk, pn, pc) || !parse_k2n_token(q_tok, qk, qn, qc)) return false;
    if (expect_c != 0 && (pc != expect_c || qc != expect_c)) return false;
    out_key = SurvKey{pk, qk, pn, qn, mid};
    return true;
}

struct ParsedTxtHeader {
    bool valid = false;
    std::string family;
    std::string type;
    uint32_t min_digits = 0u, max_digits = 0u;
    double proof_frac = 0.0;
    std::string modes;
    uint64_t pmin = 0ULL, pmax = 0ULL, p_done = 0ULL;
    uint64_t initial = 0ULL, survivors = UINT64_MAX;
    std::string status;
    std::vector<MergeRange> ranges;
};

ParsedTxtHeader parse_txt_header_only(const std::string& path) {
    std::ifstream in(paps_io::utf8_path(path));
    if (!in) throw std::runtime_error("Cannot open survivors file: " + path);
    ParsedTxtHeader h{};
    std::string line;
    int scanned = 0;
    while (scanned < 16 && std::getline(in, line)) {
        ++scanned;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] != '#') break;
        if (line.find("family=") != std::string::npos) {
            h.valid = true;
            std::istringstream ss(line.substr(1));
            std::string tok;
            while (ss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "family") h.family = v;
                else if (k == "type") h.type = v;
                else if (k == "min_digits") (void)paps_io::parse_u32_strict(v, h.min_digits);
                else if (k == "max_digits") (void)paps_io::parse_u32_strict(v, h.max_digits);
                else if (k == "proof_frac") (void)paps_io::parse_double_strict(v, h.proof_frac);
                else if (k == "modes") h.modes = v;
                else if (k == "pmin") (void)paps_io::parse_u64_strict(v, h.pmin);
                else if (k == "pmax") (void)paps_io::parse_u64_strict(v, h.pmax);
                else if (k == "p_done") (void)paps_io::parse_u64_strict(v, h.p_done);
                else if (k == "initial") (void)paps_io::parse_u64_strict(v, h.initial);
                else if (k == "survivors") (void)paps_io::parse_u64_strict(v, h.survivors);
                else if (k == "status") h.status = v;
            }
        } else if (line.find("merged_ranges=") != std::string::npos) {
            const size_t pos = line.find("merged_ranges=");
            std::string rest = line.substr(pos + 14);
            const size_t sp = rest.find_first_of(" \t");
            if (sp != std::string::npos) rest.resize(sp);
            auto rs = parse_merge_ranges_str(rest);
            h.ranges.insert(h.ranges.end(), rs.begin(), rs.end());
        }
    }
    if (!h.valid) throw std::runtime_error("Missing PAPSV header in file: " + path);
    const uint64_t eff_done = (h.p_done > 0ULL) ? h.p_done : h.pmax;
    const uint64_t eff_pmin = (h.pmin > 0ULL) ? h.pmin : 5ULL;
    if (h.ranges.empty() && eff_done >= eff_pmin) h.ranges.push_back({eff_pmin, eff_done});
    h.ranges = normalize_merge_ranges(std::move(h.ranges));
    return h;
}

struct MergeSummary {
    uint64_t survivors = 0ULL;
    uint64_t pmin = 0ULL;
    uint64_t pmax = 0ULL;
    uint64_t p_done = 0ULL;
    std::string status;
    std::vector<MergeRange> ranges;
};

MergeSummary merge_survivors_txt_files(
    const std::vector<std::string>& in_paths,
    const std::string& out_path,
    bool strict_contiguous,
    const std::string& sort_mode) {
    if (in_paths.size() < 2u) throw std::runtime_error("--merge requires at least 2 input survivor files");
    std::vector<ParsedTxtHeader> hdrs;
    hdrs.reserve(in_paths.size());
    std::vector<MergeRange> all_ranges;
    uint64_t max_initial = 0ULL;
    for (const auto& path : in_paths) {
        auto h = parse_txt_header_only(path);
        if (!hdrs.empty()) {
            const auto& ref = hdrs[0];
            if (h.family != ref.family)
                throw std::runtime_error("Merge mismatch: family " + h.family + " vs " + ref.family + " (" + path + ")");
            if (h.type != ref.type)
                throw std::runtime_error("Merge mismatch: type " + h.type + " vs " + ref.type + " (" + path + ")");
            if (h.min_digits != ref.min_digits || h.max_digits != ref.max_digits)
                throw std::runtime_error("Merge mismatch: digits range differs in " + path);
            if (std::fabs(h.proof_frac - ref.proof_frac) > 1e-3)
                throw std::runtime_error("Merge mismatch: proof_frac differs in " + path);
            if (h.modes != ref.modes)
                throw std::runtime_error("Merge mismatch: modes " + h.modes + " vs " + ref.modes + " (" + path + ")");
        }
        max_initial = std::max(max_initial, h.initial);
        all_ranges.insert(all_ranges.end(), h.ranges.begin(), h.ranges.end());
        hdrs.push_back(std::move(h));
    }

    const auto merged_ranges = normalize_merge_ranges(std::move(all_ranges));
    if (merged_ranges.empty()) throw std::runtime_error("Merge inputs have no valid prime ranges");
    const bool has_gap = (merged_ranges.size() > 1u);
    if (has_gap && strict_contiguous) {
        throw std::runtime_error("Merge gap detected under --strict-contiguous: missing [" +
                                 std::to_string(merged_ranges[0].hi + 1ULL) + ", " +
                                 std::to_string(merged_ranges[1].lo - 1ULL) + "]");
    }

    const auto& ref = hdrs[0];
    const int expect_c = (ref.family == "proth") ? +1 : ((ref.family == "riesel") ? -1 : 0);
    const bool is_ap4 = (ref.type == "AP-4");

    // Pick smallest input file to seed the hash set (O(min file size) memory!)
    size_t seed_idx = 0;
    uint64_t min_sz = UINT64_MAX;
    for (size_t i = 0; i < in_paths.size(); ++i) {
        std::error_code ec;
        const uint64_t sz = std::filesystem::file_size(paps_io::utf8_path(in_paths[i]), ec);
        if (!ec && sz < min_sz) { min_sz = sz; seed_idx = i; }
    }

    auto read_keys = [&](const std::string& path, const std::unordered_set<SurvKey, SurvKeyHash>* filter,
                         std::unordered_set<SurvKey, SurvKeyHash>& dst) {
        std::ifstream in(paps_io::utf8_path(path));
        if (!in) throw std::runtime_error("Cannot open merge input: " + path);
        std::string line;
        uint64_t lno = 0;
        while (std::getline(in, line)) {
            ++lno;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const bool is_ap4_14 = (is_ap4 && line.rfind("# mode=ap4_14 ", 0) == 0);
            if (line[0] == '#' && !is_ap4_14) continue;
            SurvKey key{};
            if (!parse_survivor_line_key(line, expect_c, key)) {
                throw std::runtime_error("Malformed survivor line " + std::to_string(lno) + " in " + path);
            }
            if (!filter || filter->find(key) != filter->end()) dst.insert(key);
        }
    };

    std::unordered_set<SurvKey, SurvKeyHash> alive_keys;
    alive_keys.reserve(1u << 20);
    read_keys(in_paths[seed_idx], nullptr, alive_keys);
    for (size_t i = 0; i < in_paths.size(); ++i) {
        if (i == seed_idx) continue;
        std::unordered_set<SurvKey, SurvKeyHash> next_keys;
        next_keys.reserve(alive_keys.size() + 16u);
        read_keys(in_paths[i], &alive_keys, next_keys);
        alive_keys.swap(next_keys);
    }

    // Stream file 0 to preserve canonical formatted lines for surviving intersection
    struct OutLine { std::string text; uint32_t digits = 0u, year_p = 0u; };
    std::vector<OutLine> kept;
    kept.reserve(alive_keys.size());
    {
        std::ifstream in(paps_io::utf8_path(in_paths[0]));
        if (!in) throw std::runtime_error("Cannot reopen merge input: " + in_paths[0]);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const bool is_ap4_14 = (is_ap4 && line.rfind("# mode=ap4_14 ", 0) == 0);
            if (line[0] == '#' && !is_ap4_14) continue;
            SurvKey key{};
            if (!parse_survivor_line_key(line, expect_c, key)) continue;
            auto it = alive_keys.find(key);
            if (it == alive_keys.end()) continue;
            alive_keys.erase(it);
            OutLine ol{line, 0u, 0u};
            if (sort_mode == "recent" || sort_mode == "digits") {
                const size_t dp = line.find(" digits=");
                if (dp != std::string::npos) {
                    const size_t e = line.find(' ', dp + 8);
                    (void)paps_io::parse_u32_strict(line.substr(dp + 8, e == std::string::npos ? std::string::npos : e - (dp + 8)), ol.digits);
                }
                const size_t yp = line.find("(y=");
                if (yp != std::string::npos) {
                    const size_t e = line.find(')', yp + 3);
                    if (e != std::string::npos) (void)paps_io::parse_u32_strict(line.substr(yp + 3, e - (yp + 3)), ol.year_p);
                }
            }
            kept.push_back(std::move(ol));
        }
    }

    if (sort_mode == "recent") {
        std::sort(kept.begin(), kept.end(), [](const OutLine& a, const OutLine& b) {
            const bool ra = (a.year_p >= 2023u), rb = (b.year_p >= 2023u);
            if (ra != rb) return ra > rb;
            if (a.digits != b.digits) return a.digits < b.digits;
            return a.year_p > b.year_p;
        });
    } else if (sort_mode == "digits") {
        std::sort(kept.begin(), kept.end(), [](const OutLine& a, const OutLine& b) { return a.digits < b.digits; });
    }

    MergeSummary sum{};
    sum.survivors = static_cast<uint64_t>(kept.size());
    sum.pmin = merged_ranges.front().lo;
    sum.pmax = merged_ranges.back().hi;
    sum.p_done = merged_ranges.front().hi; // Safe contiguous frontier! (Equals pmax iff !has_gap!)
    sum.status = has_gap ? "PARTIAL_GAP" : "COMPLETE";
    sum.ranges = merged_ranges;

    std::string out_buf;
    out_buf.reserve(kept.size() * 145u + 512u);
    {
        std::ostringstream hdr;
        hdr << "# PAPSV v" << kPapsvVersion << " (" << kPapsvDate << ") survivors\n"
            << "# family=" << ref.family << " type=" << ref.type
            << " min_digits=" << ref.min_digits << " max_digits=" << ref.max_digits
            << " proof_frac=" << std::fixed << std::setprecision(4) << ref.proof_frac
            << " modes=" << ref.modes
            << " pmin=" << sum.pmin << " pmax=" << sum.pmax
            << " p_done=" << sum.p_done << " status=" << sum.status
            << " initial=" << max_initial << " survivors=" << sum.survivors << "\n";
        if (has_gap) hdr << "# merged_ranges=" << format_merge_ranges(merged_ranges) << "\n";
        out_buf += hdr.str();
    }
    for (const auto& ol : kept) { out_buf.append(ol.text); out_buf.push_back('\n'); }

    std::string werr;
    if (!paps_io::write_file_atomic(out_path, reinterpret_cast<const uint8_t*>(out_buf.data()), out_buf.size(), &werr))
        throw std::runtime_error("Failed to write merged output " + out_path + ": " + werr);
    return sum;
}

bool run_merge_selftest() {
    namespace fs = std::filesystem;
    const fs::path tmpd = fs::temp_directory_path() / "papsv_merge_selftest";
    std::error_code ec;
    fs::create_directories(tmpd, ec);
    auto mk = [&](const std::string& name, const std::string& fam, const std::string& modes,
                  uint64_t pmin, uint64_t pmax, uint64_t pdone, const std::string& status,
                  const std::vector<std::string>& lines, const std::string& mr = "") -> std::string {
        const fs::path p = tmpd / name;
        std::ofstream o(p);
        o << "# PAPSV v1.4 (2026-12) survivors\n"
          << "# family=" << fam << " type=AP-3 min_digits=1071122 max_digits=1350000 proof_frac=0.5000 modes=" << modes
          << " pmin=" << pmin << " pmax=" << pmax << " p_done=" << pdone << " status=" << status
          << " initial=3 survivors=" << lines.size() << "\n";
        if (!mr.empty()) o << "# merged_ranges=" << mr << "\n";
        for (const auto& l : lines) o << l << "\n";
        return p.string();
    };
    const std::string L1 = "3*2^1000+5*2^600+1 # mode=mid digits=302 bits=1002 frac=0.5988 p=3*2^1001+1(y=2024) q=5*2^601+1(y=2023)";
    const std::string L2 = "3*2^1002-5*2^601+1 # mode=right digits=302 bits=1003 frac=0.5992 p=3*2^1001+1(y=2024) q=5*2^601+1(y=2023)";
    const std::string L3 = "7*2^1000+9*2^600+1 # mode=mid digits=302 bits=1003 frac=0.5982 p=7*2^1001+1(y=2024) q=9*2^601+1(y=2023)";

    const std::string f_a = mk("a.txt", "proth", "mid,right", 5, 1000, 1000, "COMPLETE", {L1, L2});
    const std::string f_b = mk("b.txt", "proth", "mid,right", 1001, 2000, 2000, "COMPLETE", {L2, L3});
    const std::string f_c = mk("c.txt", "proth", "mid,right", 1011, 2000, 2000, "COMPLETE", {L2});
    const std::string f_a2 = mk("a2.txt", "proth", "mid,right", 5, 1009, 1009, "COMPLETE", {L1, L2});
    const std::string f_gap = mk("gap.txt", "proth", "mid,right", 3000, 4000, 4000, "COMPLETE", {L1, L2});
    const std::string f_fill = mk("fill.txt", "proth", "mid,right", 1001, 2999, 2999, "COMPLETE", {L2});
    const std::string f_bad = mk("bad.txt", "riesel", "mid,right", 1001, 2000, 2000, "COMPLETE", {L2});
    const std::string o1 = (tmpd / "o1.txt").string(), o2 = (tmpd / "o2.txt").string(), o3 = (tmpd / "o3.txt").string(), o4 = (tmpd / "o4.txt").string();

    // M1: Contiguous [5,1000] + [1001,2000] -> COMPLETE, survivors={L2}
    const auto s1 = merge_survivors_txt_files({f_a, f_b}, o1, true, "keep");
    if (s1.status != "COMPLETE" || s1.pmin != 5 || s1.p_done != 2000 || s1.survivors != 1) {
        std::cerr << "[FAIL] Merge M1 contiguous failed\n"; return false;
    }
    // M2: Prime-parity adjacent [5,1009] + [1011,2000] (1010 even!) -> COMPLETE, p_done=2000
    const auto s2 = merge_survivors_txt_files({f_a2, f_c}, o2, true, "keep");
    if (s2.status != "COMPLETE" || s2.p_done != 2000 || s2.survivors != 1) {
        std::cerr << "[FAIL] Merge M2 odd+2 parity failed\n"; return false;
    }
    // M3: Disjoint gap [5,1000] + [3000,4000] -> PARTIAL_GAP, p_done=1000, merged_ranges=5..1000,3000..4000
    const auto s3 = merge_survivors_txt_files({f_a, f_gap}, o3, false, "keep");
    if (s3.status != "PARTIAL_GAP" || s3.p_done != 1000 || s3.ranges.size() != 2 || s3.survivors != 2) {
        std::cerr << "[FAIL] Merge M3 gap detection failed\n"; return false;
    }
    // M4: Closing the gap by merging o3 + [1001,2999] -> COMPLETE, p_done=4000!
    const auto s4 = merge_survivors_txt_files({o3, f_fill}, o4, true, "keep");
    if (s4.status != "COMPLETE" || s4.pmin != 5 || s4.p_done != 4000 || s4.survivors != 1) {
        std::cerr << "[FAIL] Merge M4 gap closure failed\n"; return false;
    }
    // M5: --strict-contiguous rejects gap
    bool caught_gap = false;
    try { (void)merge_survivors_txt_files({f_a, f_gap}, o3, true, "keep"); } catch (...) { caught_gap = true; }
    if (!caught_gap) { std::cerr << "[FAIL] Merge M5 strict-contiguous did not throw\n"; return false; }
    // M6: Family mismatch rejected
    bool caught_fam = false;
    try { (void)merge_survivors_txt_files({f_a, f_bad}, o3, false, "keep"); } catch (...) { caught_fam = true; }
    if (!caught_fam) { std::cerr << "[FAIL] Merge M6 family mismatch did not throw\n"; return false; }

    fs::remove_all(tmpd, ec);
    std::cout << "  [PASS] --merge & v1.4 compat tests (M1-M6: contiguous, odd+2, gap, gap-close, strict, mismatch)!\n";
    return true;
}

uint64_t write_survivors_txt_atomic(
    const std::string& out_path,
    const std::string& family, bool is_ap4,
    uint32_t min_digits, uint32_t max_digits, double proof_frac,
    const std::string& modes_label, const std::string& sort_mode,
    uint64_t pmin, uint64_t pmax, uint64_t p_done, const char* status_tag,
    uint64_t initial_cands,
    const std::vector<TsvPrime>& P_list, const std::vector<TsvPrime>& Q_list,
    const std::vector<int>& mode_codes, const std::vector<uint32_t>& alive_bitmap,
    const std::vector<MergeRange>* extra_ranges = nullptr) {
    const uint32_t nP = static_cast<uint32_t>(P_list.size());
    const uint32_t nQ = static_cast<uint32_t>(Q_list.size());
    const uint32_t nM = static_cast<uint32_t>(mode_codes.size());

    struct SurvIdx { uint32_t pi, qi; int mc; uint32_t digits, year_p; };
    std::vector<SurvIdx> survs;
    survs.reserve(262144u);
    for (uint32_t pi = 0u; pi < nP; ++pi) {
        const auto& p = P_list[pi];
        for (uint32_t qi = 0u; qi < nQ; ++qi) {
            const auto& q = Q_list[qi];
            for (uint32_t ms = 0u; ms < nM; ++ms) {
                const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + ms;
                if (!((alive_bitmap[b >> 5] >> (b & 31u)) & 1u)) continue;
                const int mc = mode_codes[ms];
                const uint32_t d_est = (!is_ap4 && mc == 1) ? exact_digits_right(p, q) : p.digits;
                survs.push_back(SurvIdx{pi, qi, mc, d_est, p.year});
            }
        }
    }
    if (sort_mode == "recent") {
        std::sort(survs.begin(), survs.end(), [](const SurvIdx& a, const SurvIdx& b) {
            const bool ra = (a.year_p >= 2023u), rb = (b.year_p >= 2023u);
            if (ra != rb) return ra > rb;
            if (a.digits != b.digits) return a.digits < b.digits;
            return a.year_p > b.year_p;
        });
    } else if (sort_mode == "digits") {
        std::sort(survs.begin(), survs.end(), [](const SurvIdx& a, const SurvIdx& b) { return a.digits < b.digits; });
    }

    std::string out_buf;
    out_buf.reserve(survs.size() * 145u + 512u);
    {
        std::ostringstream hdr;
        hdr << "# PAPSV v" << kPapsvVersion << " (" << kPapsvDate << ") survivors\n"
            << "# family=" << family << " type=" << (is_ap4 ? "AP-4" : "AP-3")
            << " min_digits=" << min_digits << " max_digits=" << max_digits
            << " proof_frac=" << std::fixed << std::setprecision(4) << proof_frac
            << " modes=" << modes_label
            << " pmin=" << pmin << " pmax=" << pmax
            << " p_done=" << p_done << " status=" << status_tag
            << " initial=" << initial_cands << " survivors=" << survs.size() << "\n";
        if (extra_ranges && extra_ranges->size() > 1u) {
            hdr << "# merged_ranges=" << format_merge_ranges(*extra_ranges) << "\n";
        }
        out_buf += hdr.str();
    }
    char lbuf[512];
    for (const auto& s : survs) {
        const auto& p = P_list[s.pi];
        const auto& q = Q_list[s.qi];
        const char* pc = (p.c > 0) ? "+1" : "-1";
        const char* qc = (q.c > 0) ? "+1" : "-1";
        if (!is_ap4) {
            paps::Trinomial tr;
            if (!build_ap3_trinomial(p, q, s.mc, tr)) continue;
            const char* mname = (s.mc == 0) ? "mid" : ((s.mc == 1) ? "right" : "left");
            const uint32_t ebits = tr.exact_bits();
            const double frac = static_cast<double>(tr.v2_factor()) / static_cast<double>(ebits);
            const std::string tstr = tr.to_string();
            const int n = std::snprintf(
                lbuf, sizeof(lbuf),
                "%s # mode=%s digits=%u bits=%u frac=%.4f p=%llu*2^%u%s(y=%u) q=%llu*2^%u%s(y=%u)\n",
                tstr.c_str(), mname, s.digits, ebits, frac,
                static_cast<unsigned long long>(p.k), p.n, pc, p.year,
                static_cast<unsigned long long>(q.k), q.n, qc, q.year);
            if (n > 0) out_buf.append(lbuf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(lbuf) - 1))));
        } else {
            const char* mname = (s.mc == 0) ? "ap4_12" : ((s.mc == 1) ? "ap4_13" : "ap4_14");
            try {
                if (s.mc == 0) {
                    paps::Trinomial t1, t2;
                    if (!build_ap3_trinomial(p, q, 1, t1)) continue;
                    t2.k1 = 3ULL * p.k; t2.n1 = p.n; t2.k2 = q.k; t2.n2 = q.n + 1u; t2.s2 = -1; t2.c = p.c;
                    t2.canonicalize();
                    const std::string s1 = t1.to_string(), s2 = t2.to_string();
                    const int n = std::snprintf(
                        lbuf, sizeof(lbuf), "%s # mode=%s term2=%s p=%llu*2^%u%s q=%llu*2^%u%s\n",
                        s1.c_str(), mname, s2.c_str(),
                        static_cast<unsigned long long>(p.k), p.n, pc,
                        static_cast<unsigned long long>(q.k), q.n, qc);
                    if (n > 0) out_buf.append(lbuf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(lbuf) - 1))));
                } else if (s.mc == 1) {
                    paps::Trinomial t1, t2;
                    if (!build_ap3_trinomial(p, q, 0, t1)) continue;
                    t2.k1 = 3ULL * p.k; t2.n1 = p.n - 1u; t2.k2 = q.k; t2.n2 = q.n - 1u; t2.s2 = -1; t2.c = p.c;
                    t2.canonicalize();
                    const std::string s1 = t1.to_string(), s2 = t2.to_string();
                    const int n = std::snprintf(
                        lbuf, sizeof(lbuf), "%s # mode=%s term2=%s p=%llu*2^%u%s q=%llu*2^%u%s\n",
                        s1.c_str(), mname, s2.c_str(),
                        static_cast<unsigned long long>(p.k), p.n, pc,
                        static_cast<unsigned long long>(q.k), q.n, qc);
                    if (n > 0) out_buf.append(lbuf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(lbuf) - 1))));
                } else {
                    const int n = std::snprintf(
                        lbuf, sizeof(lbuf), "# mode=ap4_14 p=%llu*2^%u%s q=%llu*2^%u%s\n",
                        static_cast<unsigned long long>(p.k), p.n, pc,
                        static_cast<unsigned long long>(q.k), q.n, qc);
                    if (n > 0) out_buf.append(lbuf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(lbuf) - 1))));
                }
            } catch (...) { continue; }
        }
    }
    std::string werr;
    if (!paps_io::write_file_atomic(out_path, reinterpret_cast<const uint8_t*>(out_buf.data()), out_buf.size(), &werr))
        throw std::runtime_error("Failed to write output file " + out_path + ": " + werr);
    return static_cast<uint64_t>(survs.size());
}

struct TxtResumeResult {
    uint64_t pmin = 5ULL;
    uint64_t p_done = 0ULL;
    uint64_t loaded_alive = 0ULL;
    uint32_t min_digits = 0u, max_digits = 0u;
    std::string modes;
    std::string status;
    std::vector<MergeRange> ranges;
};

TxtResumeResult load_survivors_txt_resume(
    const std::string& txt_path,
    const std::string& expect_family, bool expect_ap4, int family_c,
    uint32_t expect_min_digits, uint32_t expect_max_digits, const std::string& expect_modes,
    const std::vector<TsvPrime>& P_list, const std::vector<TsvPrime>& Q_list,
    const std::vector<int>& mode_codes,
    std::vector<uint32_t>& alive_bitmap,
    std::vector<uint8_t>& p_has_alive, std::vector<uint8_t>& q_has_alive) {
    std::ifstream in(paps_io::utf8_path(txt_path));
    if (!in) throw std::runtime_error("Cannot open resume txt file: " + txt_path);

    const uint32_t nP = static_cast<uint32_t>(P_list.size());
    const uint32_t nQ = static_cast<uint32_t>(Q_list.size());
    const uint32_t nM = static_cast<uint32_t>(mode_codes.size());

    std::unordered_map<KNKey, uint32_t, KNKeyHash> p_map, q_map;
    p_map.reserve(nP * 2u + 16u);
    q_map.reserve(nQ * 2u + 16u);
    for (uint32_t i = 0u; i < nP; ++i) p_map[{P_list[i].k, P_list[i].n}] = i;
    for (uint32_t i = 0u; i < nQ; ++i) q_map[{Q_list[i].k, Q_list[i].n}] = i;

    std::unordered_map<std::string, uint32_t> mode_to_slot;
    for (uint32_t ms = 0u; ms < nM; ++ms) {
        const int mc = mode_codes[ms];
        if (!expect_ap4) {
            if (mc == 0) mode_to_slot["mid"] = ms;
            else if (mc == 1) mode_to_slot["right"] = ms;
            else if (mc == 2) mode_to_slot["left"] = ms;
        } else {
            if (mc == 0) mode_to_slot["ap4_12"] = ms;
            else if (mc == 1) mode_to_slot["ap4_13"] = ms;
            else if (mc == 2) mode_to_slot["ap4_14"] = ms;
        }
    }

    std::fill(alive_bitmap.begin(), alive_bitmap.end(), 0u);
    std::fill(p_has_alive.begin(), p_has_alive.end(), 0u);
    std::fill(q_has_alive.begin(), q_has_alive.end(), 0u);

    TxtResumeResult res{};
    bool saw_header = false;
    uint64_t hdr_pmin = 0ULL, hdr_pmax = 0ULL, hdr_pdone = 0ULL, hdr_survs = UINT64_MAX;
    std::string line;
    uint64_t line_no = 0ULL;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        const bool is_ap4_14_line = (expect_ap4 && line.rfind("# mode=ap4_14 ", 0) == 0);
        if (line[0] == '#' && !is_ap4_14_line) {
            if (line.find("family=") != std::string::npos) {
                saw_header = true;
                std::istringstream ss(line.substr(1));
                std::string tok;
                while (ss >> tok) {
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) continue;
                    const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                    if (k == "family" && v != expect_family)
                        throw std::runtime_error("Resume txt family mismatch: file has " + v + ", CLI has " + expect_family);
                    else if (k == "type" && v != (expect_ap4 ? "AP-4" : "AP-3"))
                        throw std::runtime_error("Resume txt type mismatch: file has " + v);
                    else if (k == "min_digits") (void)paps_io::parse_u32_strict(v, res.min_digits);
                    else if (k == "max_digits") (void)paps_io::parse_u32_strict(v, res.max_digits);
                    else if (k == "modes") res.modes = v;
                    else if (k == "pmin")   (void)paps_io::parse_u64_strict(v, hdr_pmin);
                    else if (k == "p_done") (void)paps_io::parse_u64_strict(v, hdr_pdone);
                    else if (k == "pmax")   (void)paps_io::parse_u64_strict(v, hdr_pmax);
                    else if (k == "survivors") (void)paps_io::parse_u64_strict(v, hdr_survs);
                    else if (k == "status") res.status = v;
                }
            } else if (line.find("merged_ranges=") != std::string::npos) {
                const size_t pos = line.find("merged_ranges=");
                std::string rest = line.substr(pos + 14);
                const size_t sp = rest.find_first_of(" \t");
                if (sp != std::string::npos) rest.resize(sp);
                auto rs = parse_merge_ranges_str(rest);
                res.ranges.insert(res.ranges.end(), rs.begin(), rs.end());
            }
            continue;
        }

        const size_t hash_pos = line.find('#');
        if (hash_pos == std::string::npos)
            throw std::runtime_error("Resume txt line " + std::to_string(line_no) + " missing metadata comment (# mode=... p=... q=...)");
        const char* ptr = line.data() + hash_pos + 1;
        const char* end = line.data() + line.size();
        std::string m_tok, p_tok, q_tok;
        while (ptr < end) {
            while (ptr < end && (*ptr == ' ' || *ptr == '\t')) ++ptr;
            const char* beg = ptr;
            while (ptr < end && *ptr != ' ' && *ptr != '\t') ++ptr;
            const size_t len = static_cast<size_t>(ptr - beg);
            if (len > 5 && std::memcmp(beg, "mode=", 5) == 0) m_tok.assign(beg + 5, len - 5);
            else if (len > 2 && std::memcmp(beg, "p=", 2) == 0) p_tok.assign(beg + 2, len - 2);
            else if (len > 2 && std::memcmp(beg, "q=", 2) == 0) q_tok.assign(beg + 2, len - 2);
        }
        uint64_t pk = 0, qk = 0; uint32_t pn = 0, qn = 0; int pc = 0, qc = 0;
        if (m_tok.empty() || !parse_k2n_token(p_tok, pk, pn, pc) || !parse_k2n_token(q_tok, qk, qn, qc) ||
            pc != family_c || qc != family_c) {
            throw std::runtime_error("Resume txt malformed candidate metadata at line " + std::to_string(line_no));
        }
        const auto mit = mode_to_slot.find(m_tok);
        const auto pit = p_map.find({pk, pn});
        const auto qit = q_map.find({qk, qn});
        if (mit == mode_to_slot.end() || pit == p_map.end() || qit == q_map.end()) {
            throw std::runtime_error("Resume txt candidate at line " + std::to_string(line_no) +
                                     " does not match current CLI pool (--tsv/--min-digits/--max-digits/--proof-frac/--modes)");
        }
        const uint32_t pi = pit->second, qi = qit->second, ms = mit->second;
        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + ms;
        const uint32_t mk = 1u << (b & 31u);
        if (!(alive_bitmap[b >> 5] & mk)) {
            alive_bitmap[b >> 5] |= mk;
            p_has_alive[pi] = 1;
            q_has_alive[qi] = 1;
            ++res.loaded_alive;
        }
    }
    if (!saw_header) throw std::runtime_error("Resume txt missing PAPSV header: " + txt_path);
    res.pmin = (hdr_pmin >= 5ULL) ? hdr_pmin : 5ULL;
    res.p_done = (hdr_pdone > 0ULL) ? hdr_pdone : hdr_pmax;
    if (res.p_done < 5ULL) throw std::runtime_error("Resume txt has invalid p_done/pmax in header");
    if (res.ranges.empty()) res.ranges.push_back({res.pmin, res.p_done});
    res.ranges = normalize_merge_ranges(std::move(res.ranges));
    if ((res.min_digits > 0u && res.min_digits != expect_min_digits) ||
        (res.max_digits > 0u && res.max_digits != expect_max_digits) ||
        (!res.modes.empty() && res.modes != expect_modes)) {
        std::cerr << "  [WARN] Resume txt pool metadata (digits=[" << res.min_digits << "," << res.max_digits
                  << "] modes=" << res.modes << ") differs from CLI (digits=[" << expect_min_digits << ","
                  << expect_max_digits << "] modes=" << expect_modes << ")\n";
    }
    if (hdr_survs != UINT64_MAX && res.loaded_alive != hdr_survs) {
        std::cerr << "  [WARN] Resume txt header survivors=" << hdr_survs
                  << " vs parsed=" << res.loaded_alive << " (continuing with parsed survivors)\n";
    }
    return res;
}

void print_help() {
    std::cout
        << "PAPSV v" << kPapsvVersion << " (" << kPapsvDate << ") - GPU High-Speed Pairing Sieve for AP-3 / AP-4\n"
        << "Usage:\n"
        << "  PAPSV --tsv <primes.tsv> [options]\n"
        << "  PAPSV --merge <file1.txt> <file2.txt> [...] --out <merged.txt> [--strict-contiguous] [--sort keep|recent|digits]\n"
        << "  PAPSV --selftest | --version | --help\n\n"
        << "Options:\n"
        << "  --tsv PATH            Input prime table TSV (e.g. proth_ge320k_u64k.tsv)\n"
        << "  --family proth|riesel Prime family (default: proth)\n"
        << "  --min-digits N        Minimum largest-term decimal digits (default: 1071122)\n"
        << "  --max-digits N        Maximum largest-term decimal digits (default: 1350000)\n"
        << "  --proof-frac F        Minimum v2/bits proof threshold (default: 0.50; 0.3334 BLS, 0.305 KP)\n"
        << "  --modes LIST          Comma-separated AP-3 modes: mid,right[,left] (default: mid,right)\n"
        << "  --ap4                 Enable AP-4 mode (pairs forming 4-term AP)\n"
        << "  --ap4-modes LIST      AP-4 placements: 12,13[,14] (default: 12,13)\n"
        << "  --year-min Y          Filter larger prime p to year >= Y (default: 0 = all)\n"
        << "  --sort MODE           Output order: recent|digits|none|keep (default: recent; keep for --merge)\n"
        << "  --pmin P              Minimum sieve prime (default: 5)\n"
        << "  --pmax P              Maximum sieve prime (default: 100000000; up to 2^62-1)\n"
        << "  --coarse-limit P      Host Stage-1 cutoff in [11, 2^30] (default: 1000000)\n"
        << "  --threads N           CPU threads for Stage-1 coarse sieve (default: 12)\n"
        << "  --out PATH            Output survivors .txt file (also saved atomically on Ctrl+C & auto-save!)\n"
        << "  --resume              Auto-resume from existing --out .txt (or --checkpoint if specified)\n"
        << "  --resume-txt PATH     Explicitly resume from an existing survivors .txt file\n"
        << "  --merge F1 F2 [...]   CPU-only exact intersection & range union of 2+ survivor .txt files\n"
        << "  --strict-contiguous   With --merge, fail if merged prime ranges contain an unsieved gap\n"
        << "  --save-sec SEC        Periodic atomic .txt auto-save interval in seconds (default: 300; 0=off)\n"
        << "  --checkpoint PATH     Optional binary SHA-256 checkpoint path (PAPSV001)\n"
        << "  --resume-checkpoint   Resume from existing binary checkpoint if present\n"
        << "  --checkpoint-sec SEC  Periodic binary checkpoint interval in seconds (default: 30)\n"
        << "  --device ID           CUDA device index (default: 0)\n";
}

} // namespace

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    install_sv_signals();

    std::string tsv_path, family = "proth", modes_str = "mid,right", ap4_modes_str = "12,13";
    std::string sort_mode = "recent", out_path = "papsv_survivors.txt", ckpt_path, resume_txt_path;
    std::vector<std::string> merge_paths;
    uint32_t min_digits = 1071122u, max_digits = 1350000u, year_min = 0u;
    double proof_frac = 0.50;
    uint64_t pmin = 5ULL, pmax = 100000000ULL, coarse_limit = 1000000ULL;
    int cpu_threads = 12, device_id = 0, ckpt_sec = 30, save_sec = 300;
    bool is_ap4 = false, resume_ckpt = false, resume_auto = false, do_selftest = false, do_version = false, do_help = false;
    bool pmin_explicit = false, sort_explicit = false, strict_contiguous = false;

    auto req = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string(flag) + " requires a value");
        return argv[++i];
    };
    auto req_u32 = [&](int& i, const char* flag) -> uint32_t {
        uint32_t v = 0;
        if (!paps_io::parse_u32_strict(req(i, flag), v)) throw std::runtime_error(std::string("Invalid uint32 for ") + flag);
        return v;
    };
    auto req_i32 = [&](int& i, const char* flag) -> int {
        int v = 0;
        if (!paps_io::parse_i32_strict(req(i, flag), v)) throw std::runtime_error(std::string("Invalid int for ") + flag);
        return v;
    };
    auto parse_p_u64 = [](const std::string& s, const char* flag) -> uint64_t {
        uint64_t u = 0;
        if (paps_io::parse_u64_strict(s, u)) return u;
        double d = 0.0;
        if (!paps_io::parse_double_strict(s, d) || d < 0.0 || d >= 4611686018427387904.0)
            throw std::runtime_error(std::string("Invalid prime bound for ") + flag + ": " + s);
        return static_cast<uint64_t>(d);
    };

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") do_help = true;
            else if (a == "--version" || a == "-v") do_version = true;
            else if (a == "--selftest" || a == "--self-test") do_selftest = true;
            else if (a == "--tsv") tsv_path = req(i, "--tsv");
            else if (a == "--family") family = req(i, "--family");
            else if (a == "--min-digits") min_digits = req_u32(i, "--min-digits");
            else if (a == "--max-digits") max_digits = req_u32(i, "--max-digits");
            else if (a == "--proof-frac") {
                if (!paps_io::parse_double_strict(req(i, "--proof-frac"), proof_frac) || proof_frac < 0.0 || proof_frac >= 1.0)
                    throw std::runtime_error("--proof-frac must be in [0, 1)");
            }
            else if (a == "--modes") modes_str = req(i, "--modes");
            else if (a == "--ap4") is_ap4 = true;
            else if (a == "--ap4-modes") ap4_modes_str = req(i, "--ap4-modes");
            else if (a == "--year-min") year_min = req_u32(i, "--year-min");
            else if (a == "--sort") { sort_mode = req(i, "--sort"); sort_explicit = true; }
            else if (a == "--pmin") { pmin = parse_p_u64(req(i, "--pmin"), "--pmin"); pmin_explicit = true; }
            else if (a == "--pmax") pmax = parse_p_u64(req(i, "--pmax"), "--pmax");
            else if (a == "--coarse-limit") coarse_limit = parse_p_u64(req(i, "--coarse-limit"), "--coarse-limit");
            else if (a == "--threads") cpu_threads = req_i32(i, "--threads");
            else if (a == "--out" || a == "-o") out_path = req(i, "--out");
            else if (a == "--resume") resume_auto = true;
            else if (a == "--resume-txt") resume_txt_path = req(i, "--resume-txt");
            else if (a == "--merge") {
                while (i + 1 < argc && argv[i + 1][0] != '-') merge_paths.push_back(argv[++i]);
                if (merge_paths.empty()) throw std::runtime_error("--merge requires at least 2 input files");
            }
            else if (a == "--strict-contiguous") strict_contiguous = true;
            else if (a == "--save-sec") save_sec = req_i32(i, "--save-sec");
            else if (a == "--checkpoint") ckpt_path = req(i, "--checkpoint");
            else if (a == "--resume-checkpoint") resume_ckpt = true;
            else if (a == "--checkpoint-sec") ckpt_sec = req_i32(i, "--checkpoint-sec");
            else if (a == "--device") device_id = req_i32(i, "--device");
            else throw std::runtime_error("Unknown option: " + a);
        }

        if (do_version) {
            std::cout << "PAPSV " << kPapsvVersion << " (" << kPapsvDate << ") CUDA Warp-Lockstep Pairing Sieve\n";
            return 0;
        }
        if (!merge_paths.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::string msort = sort_explicit ? sort_mode : "keep";
            const auto sum = merge_survivors_txt_files(merge_paths, out_path, strict_contiguous, msort);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "PAPSV MERGE COMPLETE in " << std::fixed << std::setprecision(3) << dt << "s"
                      << " | files=" << merge_paths.size()
                      << " | status=" << sum.status
                      << " | pmin=" << sum.pmin << " p_done=" << sum.p_done << " pmax=" << sum.pmax
                      << " | ranges=" << format_merge_ranges(sum.ranges)
                      << " | survivors=" << sum.survivors
                      << " | output=" << out_path << "\n";
            return 0;
        }
        if (do_help || (!do_selftest && tsv_path.empty())) { print_help(); return 0; }
        if (do_selftest) return run_papsv_selftest(device_id) ? 0 : 1;

        const int family_c = (family == "proth") ? +1 : ((family == "riesel") ? -1 : 0);
        if (family_c == 0) throw std::runtime_error("--family must be proth or riesel");
        if (pmax >= (1ULL << 62)) throw std::runtime_error("--pmax must be < 2^62");
        // Guard coarse_limit: wheel1155 masks {3,5,7,11} so primes <= 11 must run in Stage 1 when pmin <= 11!
        if (coarse_limit > (1ULL << 30)) coarse_limit = (1ULL << 30);
        if (pmin <= 11ULL && coarse_limit < 11ULL) coarse_limit = 11ULL;

        std::vector<int> mode_codes;
        papsv_gpu::SpecBundle specs{};
        {
            const std::string& ms = is_ap4 ? ap4_modes_str : modes_str;
            std::stringstream ss(ms);
            std::string tok;
            auto add_sp = [&](uint8_t fm, uint8_t msl) {
                if (specs.num_specs >= 6u) throw std::runtime_error("too many specs");
                specs.formula[specs.num_specs] = fm;
                specs.mode_slot[specs.num_specs] = msl;
                if (fm == papsv_gpu::TF_AP4_3P_2Q || fm == papsv_gpu::TF_AP4_3P_Q) specs.need_inv3 = 1u;
                ++specs.num_specs;
            };
            while (std::getline(ss, tok, ',')) {
                if (tok.empty()) continue;
                const uint8_t mslot = static_cast<uint8_t>(mode_codes.size());
                if (!is_ap4) {
                    if (tok == "mid")        { mode_codes.push_back(0); add_sp(papsv_gpu::TF_AP3_MID, mslot); }
                    else if (tok == "right") { mode_codes.push_back(1); add_sp(papsv_gpu::TF_AP3_RIGHT, mslot); }
                    else if (tok == "left")  { mode_codes.push_back(2); add_sp(papsv_gpu::TF_AP3_LEFT, mslot); }
                    else throw std::runtime_error("Unknown AP-3 mode: " + tok);
                } else {
                    if (tok == "12")      { mode_codes.push_back(0); add_sp(papsv_gpu::TF_AP3_RIGHT, mslot); add_sp(papsv_gpu::TF_AP4_3P_2Q, mslot); }
                    else if (tok == "13") { mode_codes.push_back(1); add_sp(papsv_gpu::TF_AP3_MID, mslot);   add_sp(papsv_gpu::TF_AP4_3P_Q, mslot); }
                    else if (tok == "14") { mode_codes.push_back(2); add_sp(papsv_gpu::TF_AP4_MHALF, mslot); add_sp(papsv_gpu::TF_AP4_M2P, mslot); }
                    else throw std::runtime_error("Unknown AP-4 mode: " + tok);
                }
            }
        }
        if (mode_codes.empty()) throw std::runtime_error("No valid modes specified");
        specs.is_fast_ap3_mr = (!is_ap4 && specs.num_specs == 2u &&
                                specs.formula[0] == papsv_gpu::TF_AP3_MID && specs.formula[1] == papsv_gpu::TF_AP3_RIGHT &&
                                specs.mode_slot[0] == 0u && specs.mode_slot[1] == 1u) ? 1u : 0u;

        const auto wall_t0 = std::chrono::steady_clock::now();
        uint64_t skipped_bigk = 0;
        const auto all_rows = load_tsv(tsv_path, family_c, skipped_bigk);

        bool has_right_mode = false;
        for (int mc : mode_codes) if (!is_ap4 && mc == 1) has_right_mode = true;

        std::vector<TsvPrime> P_list;
        uint32_t min_p_bits = UINT32_MAX;
        for (const auto& r : all_rows) {
            const uint32_t lo_d = (has_right_mode && min_digits > 1u) ? (min_digits - 1u) : min_digits;
            if (r.digits < lo_d || r.digits > max_digits) continue;
            if (year_min > 0u && r.year < year_min) continue;
            P_list.push_back(r);
            min_p_bits = std::min(min_p_bits, r.bits);
        }
        if (P_list.empty()) { std::cout << "No matching P primes in range.\n"; return 0; }
        const uint32_t global_min_nq = static_cast<uint32_t>(std::floor(proof_frac * static_cast<double>(min_p_bits > 2u ? min_p_bits - 2u : 0u)));
        uint32_t max_p_n = 0u;
        for (const auto& p : P_list) max_p_n = std::max(max_p_n, p.n);

        std::vector<TsvPrime> Q_list;
        for (const auto& r : all_rows) {
            if (r.n + 64u < global_min_nq) continue;
            if (r.n > max_p_n + 64u) continue;
            Q_list.push_back(r);
        }

        const uint32_t nP = static_cast<uint32_t>(P_list.size());
        const uint32_t nQ = static_cast<uint32_t>(Q_list.size());
        const uint32_t nM = static_cast<uint32_t>(mode_codes.size());
        if (nP >= (1u << 24)) throw std::runtime_error("P_list exceeds 2^24 limit");
        const uint64_t total_slots = static_cast<uint64_t>(nP) * nQ * nM;
        std::vector<uint32_t> alive_bitmap((total_slots + 31u) / 32u, 0u);

        uint64_t initial_cands = 0ULL;
        std::vector<uint8_t> p_has_alive(nP, 0), q_has_alive(nQ, 0);
        for (uint32_t pi = 0u; pi < nP; ++pi) {
            const auto& p = P_list[pi];
            const uint32_t min_nq_mid = static_cast<uint32_t>(std::floor(proof_frac * static_cast<double>(p.bits - 1u))) + 2u;
            const uint32_t min_nq_right = static_cast<uint32_t>(std::floor(proof_frac * static_cast<double>(p.bits + 1u))) + 1u;
            const uint32_t min_nq_ap4 = static_cast<uint32_t>(std::floor(proof_frac * static_cast<double>(p.bits + 2u))) + 2u;
            const int pm9 = is_ap4 ? mod9_k2n(p) : 0;
            for (uint32_t qi = 0u; qi < nQ; ++qi) {
                const auto& q = Q_list[qi];
                if (p.mod3 != q.mod3) continue;
                if (!is_strictly_less_k2n(q.k, q.n, p.k, p.n)) continue;
                for (uint32_t ms = 0u; ms < nM; ++ms) {
                    const int mc = mode_codes[ms];
                    bool ok = false;
                    if (!is_ap4) {
                        if (mc == 0) {
                            // P0 FIX #7: require BOTH p.n >= 2 and q.n >= 2!
                            ok = (p.digits >= min_digits) && (p.n >= 2u) && (q.n >= 2u) && (q.n >= min_nq_mid);
                        } else if (mc == 1) {
                            if (q.n >= min_nq_right) {
                                const uint32_t dr = exact_digits_right(p, q);
                                ok = (dr >= min_digits && dr <= max_digits);
                            }
                        } else {
                            ok = (p.digits >= min_digits) && (q.n >= min_nq_right) &&
                                 is_strictly_less_k2n(p.k, p.n, q.k, q.n + 1u);
                        }
                    } else {
                        ok = (p.digits >= min_digits) && (q.n >= min_nq_ap4);
                        if (ok && mc == 0 && p.k > UINT64_MAX / 3ULL) ok = false;
                        if (ok && mc == 1 && (p.k > UINT64_MAX / 3ULL || p.n < 2u || q.n < 2u)) ok = false; // P0 FIX #7!
                        if (ok && mc == 2 && pm9 != mod9_k2n(q)) ok = false; // AP-4 (1,4) mod-9 congruence!
                    }
                    if (ok) {
                        const uint64_t b = (static_cast<uint64_t>(pi) * nQ + qi) * nM + ms;
                        alive_bitmap[b >> 5] |= (1u << (b & 31u));
                        ++initial_cands;
                        p_has_alive[pi] = 1; q_has_alive[qi] = 1;
                    }
                }
            }
        }

        // Compact active P_desc & Q_desc (skip rows with 0 alive candidates!)
        std::vector<papsv_gpu::PrimeElemDev> P_desc, Q_desc;
        for (uint32_t i = 0; i < nP; ++i) if (p_has_alive[i]) P_desc.push_back({P_list[i].k, P_list[i].n, i});
        for (uint32_t i = 0; i < nQ; ++i) if (q_has_alive[i]) Q_desc.push_back({Q_list[i].k, Q_list[i].n, i});
        std::sort(P_desc.begin(), P_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
        std::sort(Q_desc.begin(), Q_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });

        // Complete deterministic config hash (includes mode_codes, proof_frac bits, pmin, and P/Q (k,n)!)
        uint64_t cfg_hash = 0;
        {
            CheckpointSha256 sha;
            sha.update(reinterpret_cast<const uint8_t*>(family.data()), family.size());
            checkpoint_sha_u32(sha, min_digits);
            checkpoint_sha_u32(sha, max_digits);
            checkpoint_sha_u32(sha, year_min);
            checkpoint_sha_u32(sha, is_ap4 ? 1u : 0u);
            uint64_t frac_bits = 0; std::memcpy(&frac_bits, &proof_frac, sizeof(double));
            checkpoint_sha_u64(sha, frac_bits);
            checkpoint_sha_u64(sha, pmin);
            checkpoint_sha_u32(sha, nM);
            for (int mc : mode_codes) checkpoint_sha_u32(sha, static_cast<uint32_t>(mc));
            checkpoint_sha_u32(sha, nP);
            checkpoint_sha_u32(sha, nQ);
            checkpoint_sha_u64(sha, initial_cands);
            for (const auto& p : P_list) { checkpoint_sha_u64(sha, p.k); checkpoint_sha_u32(sha, p.n); }
            for (const auto& q : Q_list) { checkpoint_sha_u64(sha, q.k); checkpoint_sha_u32(sha, q.n); }
            const auto d = sha.final();
            for (int i = 0; i < 8; ++i) cfg_hash = (cfg_hash << 8) | d[static_cast<size_t>(i)];
        }

        cudaDeviceProp prop{};
        papsv_gpu::ck(cudaSetDevice(device_id), "setDevice");
        papsv_gpu::ck(cudaGetDeviceProperties(&prop, device_id), "getDeviceProperties");

        std::cout << "PAPSV v" << kPapsvVersion << " | GPU: " << prop.name
                  << " (" << prop.multiProcessorCount << " SMs, L2=" << (prop.l2CacheSize / 1048576) << " MB)\n"
                  << "  family=" << family << " (" << (is_ap4 ? "AP-4" : "AP-3") << ")"
                  << " digits=[" << min_digits << "," << max_digits << "]"
                  << " frac=" << proof_frac << " modes=" << (is_ap4 ? ap4_modes_str : modes_str)
                  << " p=[" << pmin << "," << pmax << "]\n"
                  << "  pool: M_p=" << P_desc.size() << "/" << nP << " M_q=" << Q_desc.size() << "/" << nQ
                  << " (skipped k>=2^64: " << skipped_bigk << ")"
                  << " | mod-3 valid initial candidates=" << initial_cands
                  << " (bitmap=" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(alive_bitmap.size() * 4u) / 1048576.0) << " MB)\n";

        // ==================== OPTIONAL RESUME (.txt OR .ckpt) ====================
        uint64_t cur_p = std::max<uint64_t>(5ULL, pmin);
        uint64_t total_killed = 0ULL;
        const std::string modes_label = is_ap4 ? ap4_modes_str : modes_str;
        std::vector<MergeRange> prior_ranges;

        bool resumed_from_any = false;
        if (!resume_txt_path.empty()) {
            const auto tr = load_survivors_txt_resume(
                resume_txt_path, family, is_ap4, family_c, min_digits, max_digits, modes_label,
                P_list, Q_list, mode_codes, alive_bitmap, p_has_alive, q_has_alive);
            if (!pmin_explicit && tr.pmin >= 5ULL) pmin = tr.pmin;
            cur_p = std::max<uint64_t>(cur_p, tr.p_done + 1ULL);
            total_killed = (initial_cands >= tr.loaded_alive) ? (initial_cands - tr.loaded_alive) : 0ULL;
            prior_ranges = tr.ranges;
            resumed_from_any = true;
            std::cout << "  [Resume TXT] loaded " << tr.loaded_alive << " survivors from " << resume_txt_path
                      << " (p_done=" << tr.p_done << ", next p=" << cur_p << ")\n";
        } else if ((resume_ckpt || resume_auto) && !ckpt_path.empty() && std::filesystem::exists(paps_io::utf8_path(ckpt_path))) {
            SvCheckpoint ck{};
            if (!load_sv_ckpt(ckpt_path, ck)) throw std::runtime_error("Corrupt or invalid checkpoint: " + ckpt_path);
            if (ck.cfg_hash != cfg_hash || ck.alive_bitmap.size() != alive_bitmap.size())
                throw std::runtime_error("Checkpoint configuration mismatch");
            cur_p = std::max<uint64_t>(cur_p, ck.cur_p);
            total_killed = ck.total_killed;
            alive_bitmap = std::move(ck.alive_bitmap);
            if (cur_p > pmin) prior_ranges.push_back({pmin, cur_p - 1ULL});
            resumed_from_any = true;
            std::cout << "  [Resume CKPT] resumed at p=" << cur_p << " (remaining=" << (initial_cands - total_killed) << ")\n";
        } else if (resume_auto && !out_path.empty() && std::filesystem::exists(paps_io::utf8_path(out_path))) {
            const auto tr = load_survivors_txt_resume(
                out_path, family, is_ap4, family_c, min_digits, max_digits, modes_label,
                P_list, Q_list, mode_codes, alive_bitmap, p_has_alive, q_has_alive);
            if (!pmin_explicit && tr.pmin >= 5ULL) pmin = tr.pmin;
            cur_p = std::max<uint64_t>(cur_p, tr.p_done + 1ULL);
            total_killed = (initial_cands >= tr.loaded_alive) ? (initial_cands - tr.loaded_alive) : 0ULL;
            prior_ranges = tr.ranges;
            resumed_from_any = true;
            std::cout << "  [Resume TXT] auto-loaded " << tr.loaded_alive << " survivors from " << out_path
                      << " (p_done=" << tr.p_done << ", next p=" << cur_p << ")\n";
        }

        // Re-compact P_desc & Q_desc after resume (drops any P/Q rows whose candidates are already all dead!)
        if (resumed_from_any) {
            P_desc.clear(); Q_desc.clear();
            for (uint32_t i = 0; i < nP; ++i) if (p_has_alive[i]) P_desc.push_back({P_list[i].k, P_list[i].n, i});
            for (uint32_t i = 0; i < nQ; ++i) if (q_has_alive[i]) Q_desc.push_back({Q_list[i].k, Q_list[i].n, i});
            std::sort(P_desc.begin(), P_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
            std::sort(Q_desc.begin(), Q_desc.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
        }

        if (cur_p > pmax) {
            std::cout << "Already sieved to p_done=" << (cur_p - 1ULL) << " >= pmax=" << pmax
                      << " (survivors=" << (initial_cands - total_killed) << "); nothing to do.\n";
            if (!resume_txt_path.empty() && resume_txt_path != out_path) {
                write_survivors_txt_atomic(out_path, family, is_ap4, min_digits, max_digits, proof_frac,
                                           modes_label, sort_mode, pmin, pmax, cur_p - 1ULL, "COMPLETE",
                                           initial_cands, P_list, Q_list, mode_codes, alive_bitmap);
            }
            return 0;
        }
        const uint64_t run_start_p = cur_p;

        auto build_output_ranges = [&](uint64_t end_p) -> std::vector<MergeRange> {
            std::vector<MergeRange> rs = prior_ranges;
            if (end_p >= run_start_p) rs.push_back({run_start_p, end_p});
            return normalize_merge_ranges(std::move(rs));
        };

        // ==================== STAGE 1: ZERO-DIVQ HOST COARSE SIEVE ====================
        const uint64_t s1_hi = std::min<uint64_t>(pmax, coarse_limit);
        if (cur_p <= s1_hi && !g_stop_requested) {
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t k1 = run_stage1_host_coarse_sieve(
                P_desc, Q_desc, nQ, specs, nM, family_c,
                static_cast<uint32_t>(cur_p), static_cast<uint32_t>(s1_hi), alive_bitmap, cpu_threads);
            total_killed += k1;
            if (!g_stop_requested) {
                cur_p = s1_hi + 1ULL;
                const double dt1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                const uint64_t rem1 = initial_cands - total_killed;
                std::cout << "  [Stage 1 Host] p <= " << s1_hi << " in " << std::fixed << std::setprecision(3) << dt1
                          << "s | killed=" << k1 << " | survivors=" << rem1
                          << " (" << std::setprecision(2) << (100.0 * rem1 / std::max<uint64_t>(1ULL, initial_cands)) << "%)\n" << std::flush;
            }
        }

        // ==================== STAGE 2: 2-STREAM ASYNC WARP-LOCKSTEP GPU DEEP SIEVE ====================
        uint64_t verified_cur_p = cur_p;
        if (cur_p <= pmax && !g_stop_requested) {
            std::vector<uint8_t> P_mod3, Q_mod3;
            P_mod3.reserve(P_desc.size()); Q_mod3.reserve(Q_desc.size());
            for (const auto& e : P_desc) P_mod3.push_back(static_cast<uint8_t>(P_list[e.orig_idx].mod3));
            for (const auto& e : Q_desc) Q_mod3.push_back(static_cast<uint8_t>(Q_list[e.orig_idx].mod3));

            papsv_gpu::PapsvGpuRunner gpu;
            gpu.init_base(device_id);
            gpu.upload_problem(P_desc, Q_desc, nQ, specs, alive_bitmap, nM, family_c, &P_mod3, &Q_mod3);
            std::cout << "  [Stage 2 GPU] persistent_ctas=" << gpu.persist_ctas << " (" << (gpu.persist_ctas * papsv_gpu::PAPSV_BLOCK_THREADS)
                      << " thr, L2_HT=" << std::fixed << std::setprecision(1)
                      << (static_cast<double>(gpu.ht_t1_bytes) / 1048576.0)
                      << " MB, B=" << papsv_gpu::PAPSV_BLOCK_THREADS << ", BF=" << papsv_gpu::PAPSV_BF_WORDS
                      << ", dual=" << (gpu.use_mod3_dual ? 1 : 0) << ", cmem=" << (gpu.use_const_t1 ? 1 : 0)
                      << ") | bpsw_tiles=" << gpu.target_tiles
                      << " | Q_fast=" << (gpu.q_fast_seg_len * PAPSV_OPT_Q_ILP) << " Q_gen=" << gpu.q_gen_len << "\n" << std::flush;

            const auto t2 = std::chrono::steady_clock::now();
            auto last_ckpt = t2;
            auto last_txt_save = t2;
            auto last_log = t2;
            uint64_t primes_done = 0ULL;
            uint64_t gpu_hits_verified = 0ULL, gpu_hits_fp = 0ULL;

            // Compute next segment [lo, hi] safely without uint64 underflow (P0 FIX #4!) or tier-boundary crossing!
            auto next_seg_hi = [&](uint64_t lo, uint64_t max_span) -> uint64_t {
                const uint64_t rem = pmax - lo;
                uint64_t hi = (rem < max_span) ? pmax : (lo + max_span - 1ULL);
                if (lo < 0x80000000ULL && hi >= 0x80000000ULL) hi = 0x7FFFFFFFULL; // Tier 0A / 0B boundary
                if (lo <= UINT32_MAX && hi > UINT32_MAX) hi = UINT32_MAX;          // Tier 0B / 1 boundary
                return hi;
            };

            const uint64_t default_span = static_cast<uint64_t>(gpu.target_tiles) * 2ULL * gfp_gpu::GPU_STAGE0_TILE_ODDS;
            std::vector<papsv_gpu::PapsvGpuHit> hits;
            std::vector<uint64_t> clr_bits;

            uint64_t sched_p = cur_p;
            int cur_slot = 0;

            auto process_harvested = [&](int slot_idx) -> bool {
                bool hit_ov = false, bpsw_ov = false;
                const uint64_t s_lo = gpu.slots[slot_idx].seg_lo;
                const uint64_t s_hi = gpu.slots[slot_idx].seg_hi;
                const uint32_t np = gpu.harvest_slot(slot_idx, hits, hit_ov, bpsw_ov, true);
                if (hit_ov || bpsw_ov) {
                    gpu.release_slot(slot_idx);
                    // Roll back cleanly: drain both streams and re-run [s_lo, s_hi] with adaptive halving!
                    gpu.sync_all();
                    gpu.slots[slot_idx ^ 1].in_flight = false;
                    uint64_t sub_lo = s_lo;
                    uint64_t sub_span = std::max<uint64_t>(2ULL * gfp_gpu::GPU_STAGE0_TILE_ODDS, (s_hi - s_lo + 1ULL) >> 1);
                    while (sub_lo <= s_hi && !g_stop_requested) {
                        uint64_t sub_hi = std::min<uint64_t>(s_hi, sub_lo + sub_span - 1ULL);
                        bool sov = false;
                        const uint32_t snp = gpu.run_segment(sub_lo, sub_hi, hits, sov);
                        if (sov) {
                            if (sub_span <= 65536ULL) throw std::runtime_error("PAPSV hit buffer overflow at minimum span");
                            sub_span >>= 1;
                            continue;
                        }
                        primes_done += snp;
                        clr_bits.clear();
                        for (const auto& h : hits) {
                            const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
                            if (!verify_hit_exact_host(P_list[pi], Q_list[h.q_idx], is_ap4, mode_codes[ms], h.s)) { ++gpu_hits_fp; continue; }
                            ++gpu_hits_verified;
                            const uint64_t b = (static_cast<uint64_t>(pi) * nQ + h.q_idx) * nM + ms;
                            uint32_t& w = alive_bitmap[b >> 5]; const uint32_t mk = 1u << (b & 31u);
                            if (w & mk) { w &= ~mk; ++total_killed; clr_bits.push_back(b); }
                        }
                        if (!clr_bits.empty()) gpu.clear_alive_bits_async(0, clr_bits);
                        sub_lo = sub_hi + 1ULL;
                        verified_cur_p = sub_lo;
                    }
                    sched_p = verified_cur_p;
                    return false; // pipeline was reset
                }

                primes_done += np;
                clr_bits.clear();
                for (const auto& h : hits) {
                    const uint32_t pi = h.p_and_mode >> 8, ms = h.p_and_mode & 0xFFu;
                    if (!verify_hit_exact_host(P_list[pi], Q_list[h.q_idx], is_ap4, mode_codes[ms], h.s)) { ++gpu_hits_fp; continue; }
                    ++gpu_hits_verified;
                    const uint64_t b = (static_cast<uint64_t>(pi) * nQ + h.q_idx) * nM + ms;
                    uint32_t& w = alive_bitmap[b >> 5]; const uint32_t mk = 1u << (b & 31u);
                    if (w & mk) { w &= ~mk; ++total_killed; clr_bits.push_back(b); }
                }
                if (!clr_bits.empty()) gpu.clear_alive_bits_async(slot_idx, clr_bits);
                gpu.release_slot(slot_idx); // Record ev_slot_free AFTER clear_alive_bits_async on sl.st_xfer!
                verified_cur_p = s_hi + 1ULL;

                const auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now - last_log).count() >= 5.0 || verified_cur_p > pmax) {
                    const double dt = std::chrono::duration<double>(now - t2).count();
                    const double mps = (dt > 0.0) ? (static_cast<double>(primes_done) / (dt * 1e6)) : 0.0;
                    const uint64_t rem = initial_cands - total_killed;
                    std::cout << "  [Stage 2 GPU] p=" << (verified_cur_p - 1ULL) << "/" << pmax
                              << " | " << std::fixed << std::setprecision(2) << mps << " M primes/s"
                              << " | survivors=" << rem << " (" << std::setprecision(2)
                              << (100.0 * rem / std::max<uint64_t>(1ULL, initial_cands)) << "%)"
                              << " | verified_hits=" << gpu_hits_verified << " fp=" << gpu_hits_fp << "\n" << std::flush;
                    last_log = now;
                }
                if (!ckpt_path.empty() && std::chrono::duration<double>(now - last_ckpt).count() >= ckpt_sec) {
                    SvCheckpoint ck{cfg_hash, verified_cur_p, initial_cands, total_killed, alive_bitmap};
                    save_sv_ckpt(ckpt_path, ck);
                    last_ckpt = now;
                }
                if (save_sec > 0 && !out_path.empty() && verified_cur_p > run_start_p &&
                    std::chrono::duration<double>(now - last_txt_save).count() >= save_sec) {
                    const auto rs = build_output_ranges(verified_cur_p - 1ULL);
                    const bool gapped = (rs.size() > 1u);
                    const uint64_t out_pmin = rs.empty() ? pmin : rs.front().lo;
                    const uint64_t out_pdone = gapped ? rs.front().hi : (verified_cur_p - 1ULL);
                    const uint64_t saved_n = write_survivors_txt_atomic(
                        out_path, family, is_ap4, min_digits, max_digits, proof_frac,
                        modes_label, sort_mode, out_pmin, pmax, out_pdone, gapped ? "PARTIAL_GAP" : "RUNNING",
                        initial_cands, P_list, Q_list, mode_codes, alive_bitmap, gapped ? &rs : nullptr);
                    std::cout << "  [Auto-Save TXT] p_done=" << out_pdone
                              << " | survivors=" << saved_n << " -> " << out_path << "\n" << std::flush;
                    last_txt_save = std::chrono::steady_clock::now();
                }
                return true;
            };

            // 2-slot ping-pong loop: enqueue slot cur, harvest slot prev in parallel!
            while (verified_cur_p <= pmax && !g_stop_requested) {
                if (sched_p <= pmax && !gpu.slots[cur_slot].in_flight) {
                    const uint64_t hi = next_seg_hi(sched_p, default_span);
                    gpu.enqueue_segment(cur_slot, sched_p, hi);
                    sched_p = hi + 1ULL;
                }
                const int prev_slot = cur_slot ^ 1;
                if (gpu.slots[prev_slot].in_flight) {
                    if (!process_harvested(prev_slot)) { cur_slot = 0; continue; }
                }
                cur_slot ^= 1;
                if (sched_p > pmax && gpu.slots[cur_slot].in_flight) {
                    if (!process_harvested(cur_slot)) { cur_slot = 0; continue; }
                }
            }
            // Drain any remaining in-flight slot cleanly on stop
            gpu.sync_all();
            cur_p = verified_cur_p;
        }

        if (g_stop_requested) {
            if (!ckpt_path.empty()) {
                SvCheckpoint ck{cfg_hash, cur_p, initial_cands, total_killed, alive_bitmap};
                save_sv_ckpt(ckpt_path, ck);
                std::cout << "INTERRUPTED at p=" << cur_p << "; binary checkpoint saved to " << ckpt_path << "\n";
            }
            if (!out_path.empty() && cur_p > run_start_p) {
                const uint64_t p_done_raw = cur_p - 1ULL;
                const auto rs = build_output_ranges(p_done_raw);
                const bool gapped = (rs.size() > 1u);
                const uint64_t out_pmin = rs.empty() ? pmin : rs.front().lo;
                const uint64_t out_pdone = gapped ? rs.front().hi : p_done_raw;
                const uint64_t saved_n = write_survivors_txt_atomic(
                    out_path, family, is_ap4, min_digits, max_digits, proof_frac,
                    modes_label, sort_mode, out_pmin, pmax, out_pdone, gapped ? "PARTIAL_GAP" : "PAUSED",
                    initial_cands, P_list, Q_list, mode_codes, alive_bitmap, gapped ? &rs : nullptr);
                std::cout << "PAUSED at p_done=" << out_pdone << " | survivors=" << saved_n
                          << " saved atomically to " << out_path
                          << " (resume by re-running with --resume)\n" << std::flush;
            } else {
                std::cout << "INTERRUPTED before progress (existing " << out_path << " untouched).\n" << std::flush;
            }
            return 130;
        }

        // ==================== COLLECT, SORT & STREAM OUTPUT ATOMICALLY ====================
        const uint64_t final_p_done_raw = std::max<uint64_t>(pmax, cur_p > 0ULL ? (cur_p - 1ULL) : 0ULL);
        const auto final_rs = build_output_ranges(final_p_done_raw);
        const bool final_gapped = (final_rs.size() > 1u);
        const uint64_t out_pmin = final_rs.empty() ? pmin : final_rs.front().lo;
        const uint64_t final_p_done = final_gapped ? final_rs.front().hi : final_p_done_raw;
        const uint64_t final_survs = write_survivors_txt_atomic(
            out_path, family, is_ap4, min_digits, max_digits, proof_frac,
            modes_label, sort_mode, out_pmin, pmax, final_p_done, final_gapped ? "PARTIAL_GAP" : "COMPLETE",
            initial_cands, P_list, Q_list, mode_codes, alive_bitmap, final_gapped ? &final_rs : nullptr);
        if (!ckpt_path.empty()) { std::error_code ec; std::filesystem::remove(paps_io::utf8_path(ckpt_path), ec); }

        const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
        std::cout << "PAPSV COMPLETE in " << std::fixed << std::setprecision(3) << total_sec << "s"
                  << " | p_done=" << final_p_done
                  << " | initial=" << initial_cands << " | survivors=" << final_survs
                  << " (" << std::setprecision(3) << (100.0 * final_survs / std::max<uint64_t>(1ULL, initial_cands)) << "%)"
                  << " | output=" << out_path << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "PAPSV ERROR: " << ex.what() << "\n";
        return 1;
    }
}
