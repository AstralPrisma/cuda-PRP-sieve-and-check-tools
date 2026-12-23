// SPDX-License-Identifier: GPL-2.0-or-later
// Optional host-only GMP acceleration for Catena Siderum modulus construction & base conversions.
// Device kernels and checkpoint arithmetic do not depend on GMP.
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <gmp.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace csps_host {
using boost::multiprecision::cpp_int;

struct MpzGuard {
    mpz_t z;
    MpzGuard() { mpz_init(z); }
    MpzGuard(const MpzGuard&) = delete;
    MpzGuard& operator=(const MpzGuard&) = delete;
    ~MpzGuard() { mpz_clear(z); }
};

inline void load_cpp_int(MpzGuard& out, const cpp_int& n) {
    if (n == 0) { mpz_set_ui(out.z, 0); return; }
    std::vector<uint64_t> words;
    export_bits(n, std::back_inserter(words), 64, false);
    mpz_import(out.z, words.size(), -1, sizeof(uint64_t), 0, 0, words.data());
}

inline cpp_int to_cpp_int(const mpz_t z) {
    if (mpz_sgn(z) == 0) return cpp_int(0);
    const size_t nwords = (mpz_sizeinbase(z, 2) + 63) / 64;
    std::vector<uint64_t> words(nwords, 0);
    size_t used = 0;
    mpz_export(words.data(), &used, -1, sizeof(uint64_t), 0, 0, z);
    cpp_int out = 0;
    if (used > 0) import_bits(out, words.begin(), words.begin() + static_cast<std::ptrdiff_t>(used), 64, false);
    return (mpz_sgn(z) < 0) ? -out : out;
}

inline unsigned ctz64(uint64_t v) {
    unsigned c = 0;
    while ((v & 1ull) == 0ull) { v >>= 1; ++c; }
    return c;
}

inline void pow_u64_gmp(mpz_t out, uint64_t base, uint64_t exp, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("interrupted during product construction");
    if (base <= static_cast<uint64_t>(std::numeric_limits<unsigned long>::max()) &&
        exp  <= static_cast<uint64_t>(std::numeric_limits<unsigned long>::max())) {
        mpz_ui_pow_ui(out, static_cast<unsigned long>(base), static_cast<unsigned long>(exp));
        return;
    }
    mpz_set_ui(out, 1);
    MpzGuard b;
    mpz_import(b.z, 1, -1, sizeof(uint64_t), 0, 0, &base);
    int top = 63;
    while (top > 0 && ((exp >> top) & 1ull) == 0ull) --top;
    for (int bit = top; bit >= 0; --bit) {
        if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("interrupted during product construction");
        mpz_mul(out, out, out);
        if ((exp >> bit) & 1ull) mpz_mul(out, out, b.z);
    }
}

inline void catena_odd_tree_gmp(mpz_t out, uint64_t start, uint64_t step, uint64_t lo, uint64_t hi,
                                uint64_t& total_shift, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("interrupted during product construction");
    if (hi - lo == 1) {
        const uint64_t a = start + step * lo;
        const unsigned tz = ctz64(a);
        const uint64_t a_odd = a >> tz;
        total_shift += static_cast<uint64_t>(tz) * (a + 1ull);
        if (a_odd == 1ull) { mpz_set_ui(out, 1); return; }
        pow_u64_gmp(out, a_odd, a + 1ull, stop);
        return;
    }
    const uint64_t mid = lo + (hi - lo) / 2;
    MpzGuard left, right;
    catena_odd_tree_gmp(left.z, start, step, lo, mid, total_shift, stop);
    catena_odd_tree_gmp(right.z, start, step, mid, hi, total_shift, stop);
    if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("interrupted during product construction");
    mpz_mul(out, left.z, right.z);
}

inline cpp_int construct_catena_gmp(uint64_t start, uint64_t terms, uint64_t step, int sign,
                                    uint64_t max_bits, const std::atomic<bool>& stop) {
    MpzGuard prod;
    uint64_t total_shift = 0;
    catena_odd_tree_gmp(prod.z, start, step, 0, terms, total_shift, stop);
    if (total_shift > 0) {
        if (mpz_sizeinbase(prod.z, 2) + total_shift > max_bits + 64)
            throw std::runtime_error("candidate exceeds supported bit limit");
        mpz_mul_2exp(prod.z, prod.z, static_cast<mp_bitcnt_t>(total_shift));
    }
    if (sign > 0) mpz_add_ui(prod.z, prod.z, 1ul);
    else          mpz_sub_ui(prod.z, prod.z, 1ul);
    if (mpz_cmp_ui(prod.z, 2) < 0) throw std::runtime_error("candidate must be at least 2");
    if (mpz_sizeinbase(prod.z, 2) + 8 > max_bits) throw std::runtime_error("candidate exceeds supported bit limit");
    return to_cpp_int(prod.z);
}

// Fast O(M log^2 M) divide-and-conquer base-B conversion using GMP (for CSPS0001 checkpoint <-> Base-B state!)
inline void cpp_int_to_baseB_gmp(const cpp_int& x, uint64_t B, size_t M, std::vector<int64_t>& out_bal) {
    out_bal.assign(M, 0);
    if (x == 0) return;
    MpzGuard z, bm;
    load_cpp_int(z, x);
    mpz_import(bm.z, 1, -1, sizeof(uint64_t), 0, 0, &B);

    // Precompute B^(2^k) powers
    std::vector<MpzGuard*> pows;
    struct PowsClean {
        std::vector<MpzGuard*>& v;
        ~PowsClean() { for (auto* p : v) delete p; }
    } clean{pows};
    auto* p0 = new MpzGuard();
    mpz_set(p0->z, bm.z);
    pows.push_back(p0);
    size_t span = 1;
    while (span * 2 < M) {
        auto* pn = new MpzGuard();
        mpz_mul(pn->z, pows.back()->z, pows.back()->z);
        pows.push_back(pn);
        span <<= 1;
    }

    std::vector<uint64_t> u_digs(M, 0);
    auto split_rec = [&](auto&& self, const mpz_t val, size_t off, size_t len, int lvl) -> void {
        if (mpz_sgn(val) == 0 || off >= M) return;
        if (len <= 16) {
            MpzGuard cur, q, r;
            mpz_set(cur.z, val);
            for (size_t i = 0; i < len && off + i < M && mpz_sgn(cur.z) != 0; ++i) {
                mpz_tdiv_qr(q.z, r.z, cur.z, bm.z);
                uint64_t d = 0;
                size_t used = 0;
                mpz_export(&d, &used, -1, sizeof(uint64_t), 0, 0, r.z);
                u_digs[off + i] = (used ? d : 0ull);
                mpz_swap(cur.z, q.z);
            }
            return;
        }
        size_t half = size_t(1) << lvl;
        while (half >= len && lvl > 0) { --lvl; half >>= 1; }
        MpzGuard q, r;
        mpz_tdiv_qr(q.z, r.z, val, pows[lvl]->z);
        self(self, r.z, off, half, lvl - 1);
        self(self, q.z, off + half, len - half, lvl - 1);
    };
    split_rec(split_rec, z.z, 0, M, static_cast<int>(pows.size()) - 1);

    // Convert unsigned [0, B) digits to balanced (-B/2, B/2]
    const int64_t halfB = static_cast<int64_t>(B >> 1);
    int64_t carry = 0;
    for (size_t i = 0; i < M; ++i) {
        int64_t v = static_cast<int64_t>(u_digs[i]) + carry;
        carry = 0;
        if (v > halfB) { v -= static_cast<int64_t>(B); carry = 1; }
        out_bal[i] = v;
    }
    if (carry != 0 && M > 0) out_bal[M - 1] += carry * static_cast<int64_t>(B);
}

inline cpp_int baseB_to_cpp_int_gmp(const std::vector<int64_t>& bal, uint64_t B) {
    const size_t M = bal.size();
    if (M == 0) return cpp_int(0);
    MpzGuard bm;
    mpz_import(bm.z, 1, -1, sizeof(uint64_t), 0, 0, &B);
    std::vector<MpzGuard*> pows;
    struct PowsClean {
        std::vector<MpzGuard*>& v;
        ~PowsClean() { for (auto* p : v) delete p; }
    } clean{pows};
    auto* p0 = new MpzGuard();
    mpz_set(p0->z, bm.z);
    pows.push_back(p0);
    size_t span = 1;
    while (span * 2 < M) {
        auto* pn = new MpzGuard();
        mpz_mul(pn->z, pows.back()->z, pows.back()->z);
        pows.push_back(pn);
        span <<= 1;
    }
    auto combine_rec = [&](auto&& self, mpz_t out, size_t off, size_t len, int lvl) -> void {
        if (len <= 16) {
            mpz_set_ui(out, 0);
            MpzGuard tmp;
            for (size_t i = len; i-- > 0;) {
                mpz_mul(out, out, bm.z);
                const int64_t d = bal[off + i];
                if (d != 0) {
                    const uint64_t ad = (d >= 0) ? static_cast<uint64_t>(d) : static_cast<uint64_t>(-d);
                    mpz_import(tmp.z, 1, -1, sizeof(uint64_t), 0, 0, &ad);
                    if (d >= 0) mpz_add(out, out, tmp.z);
                    else        mpz_sub(out, out, tmp.z);
                }
            }
            return;
        }
        size_t half = size_t(1) << lvl;
        while (half >= len && lvl > 0) { --lvl; half >>= 1; }
        MpzGuard lo, hi;
        self(self, lo.z, off, half, lvl - 1);
        self(self, hi.z, off + half, len - half, lvl - 1);
        mpz_mul(hi.z, hi.z, pows[lvl]->z);
        mpz_add(out, lo.z, hi.z);
    };
    MpzGuard res;
    combine_rec(combine_rec, res.z, 0, M, static_cast<int>(pows.size()) - 1);
    return to_cpp_int(res.z);
}

inline cpp_int inv_mod_gmp(const cpp_int& a, const cpp_int& mod) {
    MpzGuard za, zm, zinv;
    load_cpp_int(za, a);
    load_cpp_int(zm, mod);
    if (!mpz_invert(zinv.z, za.z, zm.z)) throw std::runtime_error("modular inverse does not exist");
    return to_cpp_int(zinv.z);
}

inline cpp_int mul_mod_gmp(const cpp_int& a, const cpp_int& b, const cpp_int& mod) {
    MpzGuard za, zb, zm, zr;
    load_cpp_int(za, a);
    load_cpp_int(zb, b);
    load_cpp_int(zm, mod);
    mpz_mul(zr.z, za.z, zb.z);
    mpz_fdiv_r(zr.z, zr.z, zm.z);
    return to_cpp_int(zr.z);
}

inline cpp_int mod_n_gmp(const cpp_int& a, const cpp_int& mod) {
    MpzGuard za, zm, zr;
    const bool neg = (a < 0);
    load_cpp_int(za, neg ? -a : a);
    if (neg) mpz_neg(za.z, za.z);
    load_cpp_int(zm, mod);
    mpz_fdiv_r(zr.z, za.z, zm.z);
    return to_cpp_int(zr.z);
}

} // namespace csps_host
