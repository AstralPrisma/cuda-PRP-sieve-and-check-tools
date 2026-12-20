// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS — Canonical Sparse Trinomial Number Model, Parser, Exact Bits/Digits, Fast Mod & Jacobi
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace paps {

using boost::multiprecision::cpp_int;
using u128_t = boost::multiprecision::uint128_t;
using u256_t = boost::multiprecision::uint256_t;

inline uint32_t bitlen_u64(uint64_t x) {
    if (x == 0) return 0;
    uint32_t b = 0;
    while (x) { x >>= 1; ++b; }
    return b;
}

inline uint32_t ctz_u64(uint64_t x) {
    if (x == 0) return 64;
    uint32_t c = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++c; }
    return c;
}

// Fast exact (a * b) mod m for any uint64_t a, b, m (MSVC-safe, zero __int128!)
inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    a %= m; b %= m;
    if (m <= 0xFFFFFFFFULL) return (a * b) % m;
    return static_cast<uint64_t>((u128_t(a) * u128_t(b)) % m);
}

inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    uint64_t res = 1ULL % m;
    uint64_t b = base % m;
    while (exp) {
        if (exp & 1ULL) res = mul_mod_u64(res, b, m);
        exp >>= 1;
        if (exp) b = mul_mod_u64(b, b, m);
    }
    return res;
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

// Canonical sparse trinomial: N = k1 * 2^n1 + s2 * k2 * 2^n2 + c
// Invariants after canonicalize():
//   k1 > 0, k1 odd
//   c in {+1, -1}
//   Either k2 == 0 (binomial: n2 = 0, s2 = +1, v2(N - c) = n1)
//   Or k2 > 0, k2 odd, s2 in {+1, -1}, n1 > n2 > 0, N > 1 (v2(N - c) = n2)
struct Trinomial {
    uint64_t k1 = 0;
    uint32_t n1 = 0;
    uint64_t k2 = 0;
    uint32_t n2 = 0;
    int s2 = +1;   // +1 or -1
    int c = +1;    // +1 (Proth) or -1 (Riesel)

    // Optional provenance metadata from PAPSV
    std::string meta;

    uint32_t v2_factor() const {
        return (k2 == 0ULL) ? n1 : n2;
    }

    void canonicalize() {
        if (c != 1 && c != -1)
            throw std::runtime_error("Trinomial c must be +1 or -1");
        if (s2 != 1 && s2 != -1)
            throw std::runtime_error("Trinomial s2 must be +1 or -1");
        if (k1 == 0ULL) {
            if (k2 == 0ULL || s2 < 0)
                throw std::runtime_error("Trinomial must be strictly positive");
            k1 = k2; n1 = n2; k2 = 0; n2 = 0; s2 = +1;
        }
        // Strip powers of 2 from k1, k2
        if (k1 > 0ULL) {
            const uint32_t tz = ctz_u64(k1);
            k1 >>= tz;
            n1 += tz;
        }
        if (k2 > 0ULL) {
            const uint32_t tz = ctz_u64(k2);
            k2 >>= tz;
            n2 += tz;
        } else {
            n2 = 0;
            s2 = +1;
        }

        // Ensure n1 > n2 when k2 > 0
        if (k2 > 0ULL) {
            if (n1 == n2) {
                if (s2 == +1) {
                    // Both k1, k2 odd -> k1 + k2 is even! (k1 + k2)/2 fits strictly in uint64_t!
                    const u128_t sum = u128_t(k1) + u128_t(k2);
                    u128_t val = sum >> 1;
                    uint32_t n = n1 + 1u;
                    while ((val & 1u) == 0u) { val >>= 1; ++n; }
                    if (val > u128_t(UINT64_MAX))
                        throw std::runtime_error("Merged trinomial coefficient exceeds uint64_t");
                    k1 = static_cast<uint64_t>(val);
                    n1 = n;
                    k2 = 0; n2 = 0; s2 = +1;
                } else {
                    if (k1 <= k2)
                        throw std::runtime_error("Trinomial value is non-positive");
                    uint64_t diff = k1 - k2;
                    uint32_t tz = ctz_u64(diff);
                    k1 = diff >> tz;
                    n1 = n1 + tz;
                    k2 = 0; n2 = 0; s2 = +1;
                }
            } else if (n1 < n2) {
                if (s2 == +1) {
                    std::swap(k1, k2);
                    std::swap(n1, n2);
                } else {
                    // k1*2^n1 - k2*2^n2 > 0 => n2 - n1 < 64 and k1 > k2 * 2^(n2 - n1)
                    const uint32_t sh = n2 - n1;
                    if (sh >= 64u)
                        throw std::runtime_error("Trinomial value is non-positive (negative high term)");
                    const u128_t sub = u128_t(k2) << sh;
                    if (u128_t(k1) <= sub)
                        throw std::runtime_error("Trinomial value is non-positive");
                    const uint64_t diff = k1 - static_cast<uint64_t>(sub);
                    const uint32_t tz = ctz_u64(diff);
                    k1 = diff >> tz;
                    n1 = n1 + tz;
                    k2 = 0; n2 = 0; s2 = +1;
                }
            } else {
                // n1 > n2: if s2 == -1, ensure k1*2^n1 > k2*2^n2
                if (s2 == -1 && (n1 - n2) < 64u) {
                    const u128_t hi = u128_t(k1) << (n1 - n2);
                    if (hi <= u128_t(k2))
                        throw std::runtime_error("Trinomial value is non-positive");
                }
            }
        }
        if (n1 == 0u || (k2 > 0ULL && n2 == 0u))
            throw std::runtime_error("Trinomial exponents must be >= 1");
        if (n1 > 0xE0000000u || (k2 > 0ULL && n2 > 0xE0000000u))
            throw std::runtime_error("Trinomial exponent out of supported range");
        // Reject N <= 1 (e.g. 2^1 - 1 == 1)
        if (exact_bits() <= 1u)
            throw std::runtime_error("Trinomial value must be > 1");
    }

    uint32_t exact_bits() const {
        if (k2 == 0ULL) {
            if (k1 == 1ULL && c == -1) return n1;
            return bitlen_u64(k1) + n1;
        }
        const uint32_t diff = n1 - n2;
        if (diff >= 65u) {
            if (s2 == -1 && k1 == 1ULL) return n1;
            return bitlen_u64(k1) + n1;
        }
        // Exact 256-bit calculation of M = k1*2^(n1-n2) + s2*k2, so N = M * 2^n2 + c
        u256_t M = (u256_t(k1) << diff);
        if (s2 == +1) M += u256_t(k2);
        else M -= u256_t(k2);
        if (M == 0) return 1;
        const uint32_t mb = boost::multiprecision::msb(M) + 1u;
        // N = M * 2^n2 + c. Only decreases bit length if M is exact power of 2 and c == -1.
        if (c == -1 && (M & (M - 1u)) == 0u) return (mb - 1u) + n2;
        return mb + n2;
    }

    uint32_t approx_digits() const {
        // Double-double log10(2) for full 53-bit fractional accuracy even at 10M+ digits!
        static constexpr double kLog10_2_hi = 0.30102999566398119521;
        static constexpr double kLog10_2_lo = -1.628931029356022e-17;
        double lead = static_cast<double>(k1);
        uint32_t exp_base = n1;
        if (k2 > 0ULL && (n1 - n2) <= 64u) {
            const uint32_t diff = n1 - n2;
            u256_t M = (u256_t(k1) << diff);
            if (s2 == +1) M += u256_t(k2);
            else M -= u256_t(k2);
            if (M == 0u) return 1u;
            const uint32_t mb = boost::multiprecision::msb(M) + 1u;
            if (mb <= 53u) {
                lead = static_cast<double>(static_cast<uint64_t>(M));
                exp_base = n2;
            } else {
                const uint32_t sh = mb - 53u;
                lead = static_cast<double>(static_cast<uint64_t>(M >> sh));
                exp_base = n2 + sh;
            }
        }
        const double est = std::log10(lead) + static_cast<double>(exp_base) * kLog10_2_hi
                         + static_cast<double>(exp_base) * kLog10_2_lo;
        return static_cast<uint32_t>(std::floor(est)) + 1u;
    }

    uint64_t mod_u64(uint64_t m) const {
        if (m <= 1ULL) return 0ULL;
        const uint64_t p1 = mul_mod_u64(k1 % m, pow_mod_u64(2ULL, n1, m), m);
        uint64_t res = p1;
        if (k2 > 0ULL) {
            const uint64_t p2 = mul_mod_u64(k2 % m, pow_mod_u64(2ULL, n2, m), m);
            if (s2 == +1) {
                res += p2;
                if (res >= m) res -= m;
            } else {
                res = (res >= p2) ? (res - p2) : (res + m - p2);
            }
        }
        if (c == +1) {
            res += 1ULL;
            if (res >= m) res -= m;
        } else {
            res = (res == 0ULL) ? (m - 1ULL) : (res - 1ULL);
        }
        return res;
    }

    // Exact N mod 8
    uint32_t mod8() const {
        const uint32_t t1 = (n1 >= 3u) ? 0u : static_cast<uint32_t>((k1 << n1) & 7u);
        const uint32_t t2 = (k2 == 0ULL || n2 >= 3u) ? 0u : static_cast<uint32_t>((k2 << n2) & 7u);
        int v = static_cast<int>(t1) + s2 * static_cast<int>(t2) + c;
        v %= 8;
        if (v < 0) v += 8;
        return static_cast<uint32_t>(v);
    }

    // Exact odd prime Legendre symbol (a / p) for odd prime p, 0 <= a < p
    static int jacobi_u64(uint64_t a, uint64_t b) {
        if (b == 1ULL) return 1;
        a %= b;
        int res = 1;
        while (a != 0ULL) {
            const uint32_t tz = ctz_u64(a);
            a >>= tz;
            if ((tz & 1u) && ((b & 7ULL) == 3ULL || (b & 7ULL) == 5ULL)) res = -res;
            if (a < b) {
                std::swap(a, b);
                if ((a & 3ULL) == 3ULL && (b & 3ULL) == 3ULL) res = -res;
            }
            a -= b;
        }
        return (b == 1ULL) ? res : 0;
    }

    // Exact Jacobi symbol (a / N) for small positive integer a >= 1 using quadratic reciprocity (O(1) time!)
    // Returns 0 if gcd(a, N) > 1 (sets factor_out to a prime divisor if provided).
    int jacobi_small(uint64_t a, uint64_t* factor_out = nullptr) const {
        if (a == 0ULL) return 0;
        if (a == 1ULL) return 1;
        const uint32_t n_mod8 = mod8();
        const bool n_3mod4 = ((n_mod8 & 3u) == 3u);
        int sign = 1;
        // Factor out powers of 2
        uint32_t e2 = 0;
        while ((a & 1ULL) == 0ULL) { a >>= 1; ++e2; }
        if ((e2 & 1u) && (n_mod8 == 3u || n_mod8 == 5u)) sign = -sign;

        // Trial factor remaining small odd a (overflow-safe q <= a / q)
        for (uint64_t q = 3ULL; q <= a / q; q += 2ULL) {
            if (a % q != 0ULL) continue;
            uint32_t eq = 0;
            while (a % q == 0ULL) { a /= q; ++eq; }
            const uint64_t r = mod_u64(q);
            if (r == 0ULL) {
                if (factor_out) *factor_out = q;
                return 0;
            }
            if (eq & 1u) {
                int leg = jacobi_u64(r, q);
                if (n_3mod4 && ((q & 3ULL) == 3ULL)) leg = -leg;
                sign *= leg;
            }
        }
        if (a > 1ULL) {
            const uint64_t r = mod_u64(a);
            if (r == 0ULL) {
                if (factor_out) *factor_out = a;
                return 0;
            }
            int leg = jacobi_u64(r, a);
            if (n_3mod4 && ((a & 3ULL) == 3ULL)) leg = -leg;
            sign *= leg;
        }
        return sign;
    }

    cpp_int to_cpp_int() const {
        cpp_int v = (cpp_int(k1) << n1);
        if (k2 > 0ULL) {
            cpp_int t2 = (cpp_int(k2) << n2);
            if (s2 == +1) v += t2;
            else v -= t2;
        }
        v += c;
        return v;
    }

    // Build exact R = (N - c) / 2^v2 = k1 * 2^(n1 - v2) + s2 * k2 (if k2 > 0) else k1
    cpp_int build_R() const {
        if (k2 == 0ULL) return cpp_int(k1);
        cpp_int R = (cpp_int(k1) << (n1 - n2));
        if (s2 == +1) R += cpp_int(k2);
        else R -= cpp_int(k2);
        return R;
    }

    std::string to_string() const {
        std::ostringstream oss;
        if (k1 != 1ULL) oss << k1 << "*";
        oss << "2^" << n1;
        if (k2 > 0ULL) {
            oss << (s2 > 0 ? "+" : "-");
            if (k2 != 1ULL) oss << k2 << "*";
            oss << "2^" << n2;
        }
        oss << (c > 0 ? "+1" : "-1");
        return oss.str();
    }

    // Parse expression like "9767*2^1343790+9395*2^1339498+1" or "k1*2^n1-k2*2^n2-1" or "k*2^n+1"
    // Trailing "#..." or tab-separated metadata is stored in meta.
    static bool parse(const std::string& raw_line, Trinomial& out, std::string* err = nullptr) {
        std::string line = raw_line;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        size_t pos = 0;
        while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
        if (pos >= line.size() || line[pos] == '#') {
            if (err) *err = "empty or comment line";
            return false;
        }
        // Split off comment/metadata at '#' or '\t'
        std::string expr_part, meta_part;
        size_t split = line.find_first_of("#\t", pos);
        if (split != std::string::npos) {
            expr_part = line.substr(pos, split - pos);
            meta_part = line.substr(split);
            while (!meta_part.empty() && std::isspace(static_cast<unsigned char>(meta_part.front())))
                meta_part.erase(meta_part.begin());
        } else {
            expr_part = line.substr(pos);
        }
        // Strip spaces in expression
        std::string s;
        s.reserve(expr_part.size());
        for (char ch : expr_part) {
            if (!std::isspace(static_cast<unsigned char>(ch))) s.push_back(ch);
        }
        if (s.size() < 4) {
            if (err) *err = "expression too short: " + s;
            return false;
        }

        // Parse signed terms separated by '+' or '-'
        struct Term {
            int sign;
            bool has_pow2;
            uint64_t coeff;
            uint32_t exp;
        };
        std::vector<Term> terms;
        size_t i = 0;
        auto parse_u64_tok = [&](size_t& idx, uint64_t& val) -> bool {
            if (idx >= s.size() || !std::isdigit(static_cast<unsigned char>(s[idx]))) return false;
            u128_t acc = 0;
            while (idx < s.size() && std::isdigit(static_cast<unsigned char>(s[idx]))) {
                acc = acc * 10u + static_cast<uint32_t>(s[idx] - '0');
                if (acc > u128_t(UINT64_MAX)) return false;
                ++idx;
            }
            val = static_cast<uint64_t>(acc);
            return true;
        };

        while (i < s.size()) {
            int sg = +1;
            if (s[i] == '+') { sg = +1; ++i; }
            else if (s[i] == '-') { sg = -1; ++i; }
            else if (!terms.empty()) {
                if (err) *err = "expected +/- in expression: " + s;
                return false;
            }

            uint64_t a = 0;
            if (!parse_u64_tok(i, a)) {
                if (err) *err = "invalid integer token in expression: " + s;
                return false;
            }
            if (i < s.size() && s[i] == '*') {
                ++i;
                if (i + 2 >= s.size() || s[i] != '2' || s[i + 1] != '^') {
                    if (err) *err = "expected 2^n after '*' in: " + s;
                    return false;
                }
                i += 2;
                uint64_t e = 0;
                if (!parse_u64_tok(i, e) || e == 0 || e > 0xE0000000ULL) {
                    if (err) *err = "invalid exponent in: " + s;
                    return false;
                }
                terms.push_back(Term{sg, true, a, static_cast<uint32_t>(e)});
            } else if (i < s.size() && s[i] == '^') {
                if (a != 2ULL) {
                    if (err) *err = "only base 2 is supported in: " + s;
                    return false;
                }
                ++i;
                uint64_t e = 0;
                if (!parse_u64_tok(i, e) || e == 0 || e > 0xE0000000ULL) {
                    if (err) *err = "invalid exponent in: " + s;
                    return false;
                }
                terms.push_back(Term{sg, true, 1ULL, static_cast<uint32_t>(e)});
            } else {
                terms.push_back(Term{sg, false, a, 0u});
            }
        }

        if (terms.size() < 2 || terms.size() > 3) {
            if (err) *err = "expected 2 or 3 terms (binomial or trinomial): " + s;
            return false;
        }
        int const_val = 0;
        std::vector<Term> pow_terms;
        for (const auto& t : terms) {
            if (!t.has_pow2) {
                if (t.coeff != 1ULL) {
                    if (err) *err = "constant term must be +/-1: " + s;
                    return false;
                }
                const_val += t.sign;
            } else {
                pow_terms.push_back(t);
            }
        }
        if (const_val != 1 && const_val != -1) {
            if (err) *err = "must have single constant term +1 or -1: " + s;
            return false;
        }
        if (pow_terms.empty() || pow_terms.size() > 2) {
            if (err) *err = "expected 1 or 2 k*2^n terms: " + s;
            return false;
        }
        if (pow_terms[0].sign < 0) {
            if (pow_terms.size() == 2 && pow_terms[1].sign > 0) std::swap(pow_terms[0], pow_terms[1]);
            else {
                if (err) *err = "no positive k*2^n term: " + s;
                return false;
            }
        }

        Trinomial tr{};
        tr.k1 = pow_terms[0].coeff;
        tr.n1 = pow_terms[0].exp;
        if (pow_terms.size() == 2) {
            tr.k2 = pow_terms[1].coeff;
            tr.n2 = pow_terms[1].exp;
            tr.s2 = pow_terms[1].sign;
        } else {
            tr.k2 = 0ULL; tr.n2 = 0u; tr.s2 = +1;
        }
        tr.c = const_val;
        tr.meta = meta_part;
        try {
            tr.canonicalize();
        } catch (const std::exception& ex) {
            if (err) *err = ex.what();
            return false;
        }
        out = std::move(tr);
        return true;
    }
};

// Small prime trial division guard for N = k1*2^n1 + s2*k2*2^n2 + c (returns divisor > 1 if composite, 0 otherwise)
inline uint64_t check_small_divisors(const Trinomial& tr, uint32_t limit = 1000u) {
    static const uint16_t kSmallPrimes[] = {
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
        79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239,
        241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331,
        337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
        431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509,
        521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613,
        617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709,
        719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821,
        823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919,
        929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997
    };
    const uint32_t bits = tr.exact_bits();
    for (uint16_t p : kSmallPrimes) {
        if (p > limit) break;
        if (bits <= 20u) {
            cpp_int N = tr.to_cpp_int();
            if (N == p) return 0ULL;
            if (N % p == 0) return p;
        } else {
            if (tr.mod_u64(p) == 0ULL) return p;
        }
    }
    return 0ULL;
}

// Find smallest prime a >= 2 with Jacobi(a / N) = -1 (returns 0 if small factor found -> factor_out set)
inline uint32_t find_proth_witness(const Trinomial& tr, uint64_t* factor_out = nullptr) {
    static const uint16_t kPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
        79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239,
        241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331,
        337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
        431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509,
        521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613,
        617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709,
        719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821,
        823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919,
        929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997, 1009, 1013, 1019, 1021
    };
    const uint32_t bits = tr.exact_bits();
    for (uint16_t a : kPrimes) {
        if (bits <= 16u && tr.to_cpp_int() <= a) continue;
        uint64_t fac = 0;
        const int j = tr.jacobi_small(a, &fac);
        if (j == 0) {
            if (factor_out) *factor_out = fac;
            return 0u;
        }
        if (j == -1) return static_cast<uint32_t>(a);
    }
    return 0u;
}

// Find smallest integer P >= 3 with Jacobi((P-2)/N) = +1 and Jacobi((P+2)/N) = -1 (Q = 1, LLR / Morrison / BLS N+1)
// Returns 0 if small factor found (factor_out set) or none found up to 10000.
inline uint32_t find_llr_lucas_P(const Trinomial& tr, uint64_t* factor_out = nullptr) {
    const uint32_t bits = tr.exact_bits();
    for (uint32_t P = 3u; P <= 10000u; ++P) {
        if (bits <= 16u && tr.to_cpp_int() <= P + 2u) continue;
        uint64_t fac = 0;
        const int jm = tr.jacobi_small(P - 2u, &fac);
        if (jm == 0) {
            if (factor_out) *factor_out = fac;
            return 0u;
        }
        if (jm != +1) continue;
        const int jp = tr.jacobi_small(P + 2u, &fac);
        if (jp == 0) {
            if (factor_out) *factor_out = fac;
            return 0u;
        }
        if (jp == -1) return P;
    }
    return 0u;
}

} // namespace paps
