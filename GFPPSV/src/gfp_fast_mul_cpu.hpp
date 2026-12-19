// SPDX-License-Identifier: GPL-2.0-or-later
// Standalone 19-bit Lazy-Shoup 2-Prime CPU NTT Multiplier (0 hardware divq, up to 79.7M bits).
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace gfp_cpu {
using boost::multiprecision::cpp_int;

inline cpp_int fast_mul_cpu(const cpp_int& a, const cpp_int& b) {
    if (a == 0 || b == 0) return 0;
    const bool neg_a = (a < 0), neg_b = (b < 0);
    cpp_int abs_a_buf, abs_b_buf;
    const cpp_int* pa = &a;
    if (neg_a) { abs_a_buf = -a; pa = &abs_a_buf; }
    const bool sq = (&a == &b);
    const cpp_int* pb = sq ? pa : &b;
    if (!sq && neg_b) { abs_b_buf = -b; pb = &abs_b_buf; }

    const unsigned ba = boost::multiprecision::msb(*pa) + 1;
    const unsigned bb = sq ? ba : (boost::multiprecision::msb(*pb) + 1);
    if (ba < 4096 || bb < 4096) return a * b;
    const bool neg = neg_a ^ neg_b;

    std::vector<uint32_t> la, lb;
    export_bits(*pa, std::back_inserter(la), 19, false);
    if (!sq) export_bits(*pb, std::back_inserter(lb), 19, false);
    const size_t na = la.size(), nb = sq ? na : lb.size();
    constexpr uint32_t P0 = 943718401u, G0 = 7u, P1 = 998244353u, G1 = 3u, INV_P0_P1 = 844668317u;
    constexpr uint32_t INV_P0_P1_S = static_cast<uint32_t>((static_cast<uint64_t>(INV_P0_P1) << 32) / P1);
    if (std::min(na, nb) > 3400000) return a * b;
    size_t L = 1; while (L < na + nb) L <<= 1;
    if (L > (size_t(1) << 22)) return a * b;

    auto pm = [](uint32_t x, uint64_t e, uint32_t p) {
        uint64_t r = 1, v = x % p;
        while (e) { if (e & 1) r = (r * v) % p; v = (v * v) % p; e >>= 1; }
        return static_cast<uint32_t>(r);
    };
    auto shoup_cpu = [](uint32_t x, uint32_t w, uint32_t ws, uint32_t p) -> uint32_t {
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * ws) >> 32);
        return x * w - q * p;
    };
    std::vector<uint32_t> ws, wss;
    auto ntt = [&](std::vector<uint32_t>& v, bool inv, uint32_t p, uint32_t g) {
        const size_t n = v.size();
        const uint32_t p2 = 2u * p;
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) std::swap(v[i], v[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            uint32_t wl = pm(g, (p - 1ull) / len, p);
            if (inv) wl = pm(wl, p - 2ull, p);
            const size_t half = len >> 1;
            ws.resize(half); wss.resize(half);
            uint64_t cur = 1;
            for (size_t j = 0; j < half; ++j) {
                const uint32_t w = static_cast<uint32_t>(cur);
                ws[j] = w;
                wss[j] = static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
                cur = (cur * wl) % p;
            }
            for (size_t i = 0; i < n; i += len) {
                uint32_t* vp0 = v.data() + i;
                uint32_t* vp1 = vp0 + half;
                for (size_t j = 0; j < half; ++j) {
                    uint32_t u = vp0[j];
                    if (u >= p2) u -= p2;
                    const uint32_t w = shoup_cpu(vp1[j], ws[j], wss[j], p);
                    vp0[j] = u + w;
                    vp1[j] = u + p2 - w;
                }
            }
        }
        if (inv) {
            const uint32_t inv_n = pm(static_cast<uint32_t>(n), p - 2ull, p);
            const uint32_t inv_ns = static_cast<uint32_t>((static_cast<uint64_t>(inv_n) << 32) / p);
            for (auto& x : v) {
                uint32_t r = shoup_cpu(x, inv_n, inv_ns, p);
                if (r >= p) r -= p;
                x = r;
            }
        } else {
            for (auto& x : v) {
                if (x >= p2) x -= p2;
                if (x >= p) x -= p;
            }
        }
    };
    auto mont_mul_cpu = [](uint32_t x, uint32_t y, uint32_t p, uint32_t nprime) -> uint32_t {
        const uint64_t t = static_cast<uint64_t>(x) * y;
        const uint32_t m = static_cast<uint32_t>(t) * nprime;
        uint32_t u = static_cast<uint32_t>((t + static_cast<uint64_t>(m) * p) >> 32);
        return (u >= p) ? (u - p) : u;
    };
    constexpr uint32_t NP0 = 943718399u, NP1 = 998244351u;
    constexpr uint32_t R2_0 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P0) * ((1ull << 32) % P0)) % P0);
    constexpr uint32_t R2_1 = static_cast<uint32_t>(((static_cast<uint64_t>(1ull << 32) % P1) * ((1ull << 32) % P1)) % P1);

    std::vector<uint32_t> a0(L, 0), a1(L, 0);
    for (size_t i = 0; i < na; ++i) a0[i] = a1[i] = la[i];
    ntt(a0, false, P0, G0); ntt(a1, false, P1, G1);
    if (sq) {
        for (size_t i = 0; i < L; ++i) {
            a0[i] = mont_mul_cpu(mont_mul_cpu(a0[i], R2_0, P0, NP0), a0[i], P0, NP0);
            a1[i] = mont_mul_cpu(mont_mul_cpu(a1[i], R2_1, P1, NP1), a1[i], P1, NP1);
        }
    } else {
        std::vector<uint32_t> b0(L, 0), b1(L, 0);
        for (size_t i = 0; i < nb; ++i) b0[i] = b1[i] = lb[i];
        ntt(b0, false, P0, G0); ntt(b1, false, P1, G1);
        for (size_t i = 0; i < L; ++i) {
            a0[i] = mont_mul_cpu(mont_mul_cpu(a0[i], R2_0, P0, NP0), b0[i], P0, NP0);
            a1[i] = mont_mul_cpu(mont_mul_cpu(a1[i], R2_1, P1, NP1), b1[i], P1, NP1);
        }
    }
    ntt(a0, true, P0, G0); ntt(a1, true, P1, G1);
    const size_t out_n = na + nb;
    std::vector<uint32_t> out(out_n + 6, 0);
    uint64_t carry = 0;
    constexpr uint32_t MASK19 = (1u << 19) - 1u;
    for (size_t i = 0; i < out_n; ++i) {
        const uint32_t x0 = a0[i], x1 = a1[i];
        const uint32_t diff = (x1 >= x0) ? (x1 - x0) : (x1 + P1 - x0);
        uint32_t t = shoup_cpu(diff, INV_P0_P1, INV_P0_P1_S, P1);
        if (t >= P1) t -= P1;
        const uint64_t c = static_cast<uint64_t>(x0) + static_cast<uint64_t>(P0) * t;
        const uint64_t lo = (c & MASK19) + (carry & MASK19);
        out[i] = static_cast<uint32_t>(lo & MASK19);
        carry = (c >> 19) + (carry >> 19) + (lo >> 19);
    }
    size_t pos = out_n;
    while (carry) { out[pos++] = static_cast<uint32_t>(carry & MASK19); carry >>= 19; }
    while (pos > 1 && out[pos - 1] == 0) --pos;
    cpp_int r = 0;
    import_bits(r, out.begin(), out.begin() + static_cast<std::ptrdiff_t>(pos), 19, false);
    return neg ? -r : r;
}
} // namespace gfp_cpu
