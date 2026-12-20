// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS — Built-in Deterministic Primality Provers:
//   1. Proth 50% (c = +1, 2^v2 > R)
//   2. BLS N-1 Theorem 5 (c = +1, 2^v2 > N^(1/3))
//   3. LLR / Morrison N+1 50% (c = -1, 2^v2 > R, Q=1 V_{(N+1)/4} == 0)
//   4. BLS N+1 Theorem 19 (c = -1, 2^v2 > N^(1/3), Q=1 V_{(N+1)/4} == 0)
//   5. K-P classifier (30.5%..33.3%, emits PRP(needs-KP-proof) + metadata for kppm.gp)
#pragma once
#include "paps_trinomial.hpp"
#include "paps_cpu_ntt.hpp"
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace paps {

enum class ProofRegime {
    Proth50,
    BlsNMinus1,
    Llr50,
    BlsNPlus1,
    NeedsKP,
    GeneralPRP
};

inline const char* regime_name(ProofRegime r) {
    switch (r) {
        case ProofRegime::Proth50:    return "Proth";
        case ProofRegime::BlsNMinus1: return "BLS-N-1";
        case ProofRegime::Llr50:      return "LLR";
        case ProofRegime::BlsNPlus1:  return "BLS-N+1";
        case ProofRegime::NeedsKP:    return "needs-KP-proof";
        default:                      return "general-PRP";
    }
}

// Fast exact check: does (2^v2 + sign_f) divide N = k1*2^n1 + s2*k2*2^n2 + c?
// sign_f in {+1, -1}, using 2^v2 == -sign_f (mod 2^v2 + sign_f) -> O(1) shift+add, zero big division!
inline bool divides_pow2_pm1(const Trinomial& tr, uint32_t v2, int sign_f) {
    if (v2 == 0u) return false;
    // M = 2^v2 + sign_f
    // N = k1*2^n1 + s2*k2*2^n2 + c, where v2 <= n2 < n1 (or k2==0 and v2==n1)
    const uint32_t q1 = tr.n1 / v2;
    const uint32_t rem1 = tr.n1 % v2;
    const int sg1 = (sign_f == +1 && (q1 & 1u)) ? -1 : +1;
    cpp_int acc = cpp_int(tr.k1) << rem1;
    if (sg1 < 0) acc = -acc;

    if (tr.k2 > 0ULL) {
        const uint32_t q2 = tr.n2 / v2;
        const uint32_t rem2 = tr.n2 % v2;
        const int sg2 = tr.s2 * ((sign_f == +1 && (q2 & 1u)) ? -1 : +1);
        cpp_int t2 = cpp_int(tr.k2) << rem2;
        if (sg2 < 0) acc -= t2;
        else acc += t2;
    }
    acc += tr.c;

    // Reduce acc modulo M = 2^v2 + sign_f (rem1 < v2 and k1 < 2^64, so |acc| < 2^(v2 + 65))
    const cpp_int M = (cpp_int(1) << v2) + sign_f;
    if (M <= 1) return false;
    // Fast folding loop: at most 2 iterations since |acc| < 2^(v2 + 65)
    for (int iter = 0; iter < 4; ++iter) {
        if (acc == 0) return true;
        const bool neg = (acc < 0);
        cpp_int mag = neg ? -acc : acc;
        if (boost::multiprecision::msb(mag) < v2) break;
        cpp_int hi = mag >> v2;
        cpp_int lo = mag - (hi << v2);
        cpp_int folded = (sign_f == +1) ? cpp_int(lo - hi) : cpp_int(lo + hi);
        acc = neg ? cpp_int(-folded) : folded;
    }
    return (acc % M) == 0;
}

// Fast exact check: is (r_val^2 + k8 * s_val) a perfect square?
// Uses a 100% sound modular quadratic-residue filter over 48 small prime/prime-power moduli first (< 5 us),
// and ONLY falls back to exact fast_mul_cpu + cpp_int sqrt if all 48 modular QR checks pass!
// Computes (r mod m) and (s mod m) directly from sparse R = 2*F*s + r where F = 2^v2!
struct SparseRS {
    uint32_t v2 = 0;       // F = 2^v2, 2F = 2^(v2 + 1)
    uint32_t shift_s = 0;  // v2 + 1
    // R = k1 * 2^d1 + s2 * k2 (d1 = n1 - v2; if k2 == 0 then R = k1, d1 = 0)
    // We store exact sparse representation of r = R mod 2^(v2+1) and s = floor(R / 2^(v2+1))
    Trinomial tr{};
    bool s_is_zero = false;
    bool r_is_small = false; // true if r fits in uint64_t (e.g. d1 >= v2+1 and s2 == +1 -> r = k2!)
    uint64_t r_small = 0;

    void init(const Trinomial& t) {
        tr = t;
        v2 = tr.v2_factor();
        shift_s = v2 + 1u;
        if (tr.k2 == 0ULL) {
            // R = k1. Since k1 < 2^64 and v2 >= 64 typically:
            if (shift_s >= 64u) {
                s_is_zero = true;
                r_is_small = true;
                r_small = tr.k1;
            } else {
                const uint64_t mask = (UINT64_C(1) << shift_s) - 1ULL;
                r_is_small = true;
                r_small = tr.k1 & mask;
                s_is_zero = (tr.k1 >> shift_s) == 0ULL;
            }
            return;
        }
        const uint32_t d1 = tr.n1 - v2;
        // Exact O(1) check for s_is_zero (R < 2^shift_s), fixing P0 edge case d1 == shift_s && k1 == 1 && s2 == -1!
        if (shift_s >= 64u) {
            if (tr.s2 == +1) {
                if (d1 >= shift_s) {
                    s_is_zero = false;
                    r_is_small = true;
                    r_small = tr.k2;
                } else {
                    const uint32_t hi_bits = bitlen_u64(tr.k1) + d1;
                    if (hi_bits <= shift_s) {
                        // k1*2^d1 + k2 < 2^shift_s unless k1*2^d1 is near 2^shift_s; exact check when hi_bits == shift_s
                        s_is_zero = (hi_bits < shift_s) || (d1 >= 64u) ||
                                    ((u256_t(tr.k1) << d1) + u256_t(tr.k2) < (u256_t(1) << shift_s));
                    } else {
                        s_is_zero = false;
                    }
                    r_is_small = false;
                }
            } else {
                // s2 == -1: R = k1*2^d1 - k2
                if (d1 > shift_s) {
                    s_is_zero = false;
                } else if (d1 == shift_s) {
                    // k1*2^shift_s - k2 < 2^shift_s iff k1 == 1 (since k2 >= 1)!
                    s_is_zero = (tr.k1 == 1ULL);
                } else {
                    const uint32_t hi_bits = bitlen_u64(tr.k1) + d1;
                    if (hi_bits <= shift_s) {
                        s_is_zero = true;
                    } else if (hi_bits == shift_s + 1u && d1 < 64u) {
                        s_is_zero = ((u256_t(tr.k1) << d1) - u256_t(tr.k2)) < (u256_t(1) << shift_s);
                    } else if (hi_bits == shift_s + 1u) {
                        // d1 >= 64: k1*2^d1 >= 2^shift_s + 2^64 (if k1 > 2^(shift_s-d1)) or == 2^shift_s (k1 power of 2, impossible since k1 odd > 1!)
                        s_is_zero = false;
                    } else {
                        s_is_zero = false;
                    }
                }
                r_is_small = false;
            }
        } else {
            // shift_s < 64 (tiny selftest numbers)
            const cpp_int R = tr.build_R();
            s_is_zero = (R < (cpp_int(1) << shift_s));
            r_is_small = false;
        }
    }

    // Exact (r mod m, s mod m) for any odd prime/prime-power m (gcd(m, 2) == 1) in O(log n) time!
    // Uses exact identity: R = 2^(v2+1) * s + r, AND handles all cases cleanly!
    void rs_mod_odd(uint64_t m, uint64_t& r_m, uint64_t& s_m) const {
        if (tr.k2 == 0ULL) {
            if (shift_s >= 64u) {
                r_m = tr.k1 % m;
                s_m = 0ULL;
            } else {
                const uint64_t mask = (UINT64_C(1) << shift_s) - 1ULL;
                r_m = (tr.k1 & mask) % m;
                s_m = (tr.k1 >> shift_s) % m;
            }
            return;
        }
        const uint32_t d1 = tr.n1 - v2;
        if (d1 >= shift_s && shift_s >= 64u) {
            const uint64_t pow_d = pow_mod_u64(2ULL, d1 - shift_s, m);
            const uint64_t k1_pow = mul_mod_u64(tr.k1 % m, pow_d, m);
            if (tr.s2 == +1) {
                // R = (k1 * 2^(d1 - shift_s)) * 2^shift_s + k2
                r_m = tr.k2 % m;
                s_m = k1_pow;
            } else {
                // R = (k1 * 2^(d1 - shift_s) - 1) * 2^shift_s + (2^shift_s - k2)
                const uint64_t p_sh = pow_mod_u64(2ULL, shift_s, m);
                const uint64_t k2m = tr.k2 % m;
                r_m = (p_sh >= k2m) ? (p_sh - k2m) : (p_sh + m - k2m);
                s_m = (k1_pow == 0ULL) ? (m - 1ULL) : (k1_pow - 1ULL);
            }
            return;
        }
        // Fallback for small d1 < shift_s (rare: happens only near 50% or tiny selftests where R < 2^(v2+65)!)
        // Even here R only differs from 2^shift_s by <= 64 bits, so s fits in uint64_t!
        const cpp_int R = tr.build_R();
        const cpp_int s_big = R >> shift_s;
        const cpp_int r_big = R - (s_big << shift_s);
        r_m = static_cast<uint64_t>(r_big % m);
        s_m = static_cast<uint64_t>(s_big % m);
    }

    // Exact (r mod 64, s mod 64) for power-of-2 mod 64 QR check (squares mod 64 in {0,1,4,9,16,17,25,33,36,41,49,57})
    void rs_mod64(uint64_t& r64, uint64_t& s64) const {
        if (tr.k2 == 0ULL) {
            if (shift_s >= 64u) { r64 = tr.k1 & 63ULL; s64 = 0ULL; }
            else {
                const uint64_t mask = (UINT64_C(1) << shift_s) - 1ULL;
                r64 = (tr.k1 & mask) & 63ULL;
                s64 = (tr.k1 >> shift_s) & 63ULL;
            }
            return;
        }
        const uint32_t d1 = tr.n1 - v2;
        if (d1 >= shift_s && shift_s >= 64u) {
            const uint32_t ds = d1 - shift_s;
            const uint64_t k1_sh = (ds >= 6u) ? 0ULL : ((tr.k1 << ds) & 63ULL);
            if (tr.s2 == +1) {
                r64 = tr.k2 & 63ULL;
                s64 = k1_sh;
            } else {
                r64 = (64ULL - (tr.k2 & 63ULL)) & 63ULL;
                s64 = (k1_sh + 63ULL) & 63ULL;
            }
            return;
        }
        const cpp_int R = tr.build_R();
        const cpp_int s_big = R >> shift_s;
        const cpp_int r_big = R - (s_big << shift_s);
        r64 = static_cast<uint64_t>(r_big & 63);
        s64 = static_cast<uint64_t>(s_big & 63);
    }

    // Check if discriminant D = (use_complement_r ? (2F - r) : r)^2 + coeff_s * (s + s_add) is a perfect square.
    // coeff_s is -8 (for BLS N-1) or +8 (for BLS N+1); s_add is 0 or 1.
    bool is_discriminant_square(bool use_complement_r, int64_t coeff_s, uint64_t s_add) const {
        // 1. Instant negative check when coeff_s == -8 and r is small (s2 == +1, d1 >= shift_s)
        if (!use_complement_r && coeff_s < 0 && r_is_small && !s_is_zero) {
            // r < 2^64 -> r^2 < 2^128. Check if 8 * (s + s_add) > r^2!
            const uint32_t d1 = tr.n1 - v2;
            if (tr.k2 > 0ULL && d1 >= shift_s && (d1 - shift_s) >= 128u) {
                return false; // 8*s >= 2^131 > r^2 => Delta < 0 => NOT a square!
            }
        }

        // 2. Fast exact mod-64 quadratic residue filter
        {
            uint64_t r64 = 0, s64 = 0;
            rs_mod64(r64, s64);
            const uint64_t rv = use_complement_r ? ((64ULL - r64) & 63ULL) : r64;
            const uint64_t sv = (s64 + s_add) & 63ULL;
            const int64_t d64_s = static_cast<int64_t>((rv * rv) & 63ULL) + coeff_s * static_cast<int64_t>(sv);
            const uint64_t d64 = static_cast<uint64_t>((d64_s % 64 + 64) % 64);
            // Bitmask of quadratic residues mod 64:
            // {0,1,4,9,16,17,25,33,36,41,49,57}
            constexpr uint64_t kQR64 =
                (1ULL << 0) | (1ULL << 1) | (1ULL << 4) | (1ULL << 9) |
                (1ULL << 16) | (1ULL << 17) | (1ULL << 25) | (1ULL << 33) |
                (1ULL << 36) | (1ULL << 41) | (1ULL << 49) | (1ULL << 57);
            if (((kQR64 >> d64) & 1ULL) == 0ULL) return false;
        }

        // 3. Fast exact modular QR filter over 48 odd primes (probability of non-square passing < 2^-48!)
        static const uint16_t kFilterPrimes[48] = {
            3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
            61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
            139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227
        };
        for (uint16_t p : kFilterPrimes) {
            uint64_t rm = 0, sm = 0;
            rs_mod_odd(p, rm, sm);
            uint64_t rv = rm;
            if (use_complement_r) {
                const uint64_t p_sh = pow_mod_u64(2ULL, shift_s, p);
                rv = (p_sh >= rm) ? (p_sh - rm) : (p_sh + p - rm);
            }
            const uint64_t sv = (sm + s_add) % p;
            const uint64_t r2 = (rv * rv) % p;
            const uint64_t term = (static_cast<uint64_t>(coeff_s < 0 ? -coeff_s : coeff_s) * sv) % p;
            const uint64_t dm = (coeff_s >= 0) ? ((r2 + term) % p) : ((r2 >= term) ? (r2 - term) : (r2 + p - term));
            if (dm != 0ULL && Trinomial::jacobi_u64(dm, p) == -1) return false;
        }

        // 4. Exact big-integer fallback (using fast_mul_cpu for r^2 + exact boost::multiprecision::sqrt!)
        const cpp_int R = tr.build_R();
        const cpp_int s_big = R >> shift_s;
        const cpp_int r_big = R - (s_big << shift_s);
        const cpp_int rv = use_complement_r ? cpp_int((cpp_int(1) << shift_s) - r_big) : r_big;
        const cpp_int sv = s_big + s_add;
        const cpp_int rsq = fast_redc::fast_mul_cpu(rv, rv);
        const cpp_int delta = rsq + cpp_int(coeff_s) * sv;
        if (delta < 0) return false;
        cpp_int rem = 0;
        (void)boost::multiprecision::sqrt(delta, rem);
        return rem == 0;
    }
};

struct ProofVerdict {
    bool proved = false;
    bool composite_found = false;
    ProofRegime regime = ProofRegime::GeneralPRP;
    std::string label;   // e.g., "PROVED_PRIME(Proth)", "PROVED_PRIME(BLS-N-1)", "PROVED_PRIME(LLR)", "PROVED_PRIME(BLS-N+1)", "PRP(needs-KP-proof)"
    std::string detail;
};

// Classify which proof regime applies to N (purely from structure of N, before/after PRP)
inline ProofRegime classify_regime(const Trinomial& tr) {
    const uint32_t v2 = tr.v2_factor();
    const uint32_t bits = tr.exact_bits();
    // Exact 50% check: F = 2^v2 > R = (N - c) / 2^v2
    // Notice R has bits(R) <= bits - v2. More precisely:
    // If bits < 2*v2 => R < 2^v2 ALWAYS! If bits == 2*v2 or 2*v2+1, check exact R < 2^v2.
    bool is_50 = false;
    if (2u * v2 > bits) {
        is_50 = true;
    } else if (2u * v2 + 2u >= bits) {
        is_50 = (tr.build_R() < (cpp_int(1) << v2));
    }
    if (is_50) return (tr.c == +1) ? ProofRegime::Proth50 : ProofRegime::Llr50;

    // 33.3% BLS check: with B=1 or B=2 (2*F)^3 = 8*2^(3*v2) > N (exact check performed in verify_bls_*)
    if (3ULL * static_cast<uint64_t>(v2) + 2ULL >= static_cast<uint64_t>(bits)) {
        return (tr.c == +1) ? ProofRegime::BlsNMinus1 : ProofRegime::BlsNPlus1;
    }
    // 30.5%..33.3% K-P interval
    const double frac = static_cast<double>(v2) / static_cast<double>(bits);
    if (frac >= 0.300) return ProofRegime::NeedsKP;
    return ProofRegime::GeneralPRP;
}

// Verify Proth 50% or BLS N-1 Theorem 5 given that a^((N-1)/2) == -1 (mod N) has been verified!
inline ProofVerdict verify_proth_or_bls_n_minus_1(const Trinomial& tr, uint32_t witness_a, bool euler_minus_one) {
    ProofVerdict out{};
    if (tr.c != +1 || !euler_minus_one) {
        out.regime = classify_regime(tr);
        out.label = (out.regime == ProofRegime::NeedsKP) ? "PRP(needs-KP-proof)" : "PRP";
        return out;
    }
    const uint32_t v2 = tr.v2_factor();
    const uint32_t bits = tr.exact_bits();
    const cpp_int F1 = cpp_int(1) << v2;

    // Path 1: Proth 50% (R < F1 = 2^v2)
    bool is_proth50 = (2u * v2 > bits);
    if (!is_proth50 && 2u * v2 + 2u >= bits) {
        is_proth50 = (tr.build_R() < F1);
    }
    if (is_proth50) {
        out.proved = true;
        out.regime = ProofRegime::Proth50;
        out.label = "PROVED_PRIME(Proth)";
        std::ostringstream oss;
        oss << "a=" << witness_a << ", 2^" << v2 << " > R (Proth theorem)";
        out.detail = oss.str();
        return out;
    }

    // Path 2: BLS N-1 Theorem 5 (2^v2 > N^(1/3), or with B1=2 checking (F1+1) nmid N up to 4*F1^3)
    if (3ULL * static_cast<uint64_t>(v2) + 2ULL >= static_cast<uint64_t>(bits)) {
        // Determine whether B1 = 1 suffices or we verify B1 = 2 via (F1 + 1) nmid N
        int B1 = 0;
        const cpp_int N = tr.to_cpp_int();
        // Fast check B1 = 1: N < (F1 + 1)^3 = F1^3 + 3*F1^2 + 3*F1 + 1
        // Note for B1=1 and r >= 1, (F1+1)*(2*F1^2 + (r-1)*F1 + 1) >= (F1+1)*(2*F1^2 + 1) > (F1+1)^3 always!
        const cpp_int bound_b1_3 = (cpp_int(1) << (3u * v2)) + (cpp_int(3) << (2u * v2)) + (cpp_int(3) << v2) + 1;
        if (N < bound_b1_3) {
            B1 = 1;
        } else {
            // Check (F1 + 1) | N in O(1)
            if (divides_pow2_pm1(tr, v2, +1)) {
                out.composite_found = true;
                out.label = "COMPOSITE(divides 2^v2+1)";
                return out;
            }
            // For B1 = 2: need N < (2*F1 + 1)^3 AND N < (2*F1 + 1)*(2*F1^2 + (r - 2)*F1 + 1)
            // Since r >= 1, 2*F1^2 + (r - 2)*F1 + 1 >= 2*F1^2 - F1 + 1, so lower bound >= (2*F1+1)*(2*F1^2 - F1 + 1) = 4*F1^3 + F1 + 1
            const cpp_int bound_b2_2 = (cpp_int(4) << (3u * v2)) + (cpp_int(1) << v2) + 1;
            const cpp_int bound_b2_3 = (cpp_int(8) << (3u * v2)) + (cpp_int(12) << (2u * v2)) + (cpp_int(6) << v2) + 1;
            if (N < bound_b2_2 && N < bound_b2_3) {
                B1 = 2;
            }
        }
        if (B1 > 0) {
            SparseRS rs;
            rs.init(tr);
            if (rs.s_is_zero || !rs.is_discriminant_square(false, -8, 0ULL)) {
                out.proved = true;
                out.regime = ProofRegime::BlsNMinus1;
                out.label = "PROVED_PRIME(BLS-N-1)";
                std::ostringstream oss;
                oss << "a=" << witness_a << ", v2=" << v2 << ", B1=" << B1
                    << ", r^2-8s non-square (BLS Thm 5)";
                out.detail = oss.str();
                return out;
            } else {
                // r^2 - 8s IS a square -> N is composite!
                out.composite_found = true;
                out.label = "COMPOSITE(BLS-N-1-factor)";
                out.detail = "r^2-8s is a perfect square";
                return out;
            }
        }
    }

    // Path 5: K-P interval or general PRP (unified kppm.gp metadata!)
    out.regime = classify_regime(tr);
    out.label = (out.regime == ProofRegime::NeedsKP) ? "PRP(needs-KP-proof)" : "PRP";
    std::ostringstream oss;
    oss << "side=N-1, a=" << witness_a << ", euler_m1=1, v2=" << v2 << ", bits=" << bits
        << ", frac=" << std::fixed << std::setprecision(4) << (static_cast<double>(v2) / bits);
    if (tr.k2 > 0ULL) oss << ", R=" << tr.k1 << "*2^" << (tr.n1 - v2) << (tr.s2 > 0 ? "+" : "-") << tr.k2;
    else oss << ", R=" << tr.k1;
    if (out.regime == ProofRegime::NeedsKP) oss << " (ready for kppm.gp)";
    out.detail = oss.str();
    return out;
}

// Verify LLR 50% or BLS N+1 Theorem 19 given that Q=1 Lucas V_{(N+1)/4} == 0 (mod N) with
// Jacobi((P-2)/N) = +1, Jacobi((P+2)/N) = -1 has been verified!
inline ProofVerdict verify_llr_or_bls_n_plus_1(const Trinomial& tr, uint32_t lucas_P, bool v_quarter_zero) {
    ProofVerdict out{};
    if (tr.c != -1) {
        out.regime = classify_regime(tr);
        out.label = "PRP";
        return out;
    }
    if (!v_quarter_zero) {
        out.composite_found = true;
        out.label = "COMPOSITE(LLR/Lucas-failed)";
        std::ostringstream oss;
        oss << "P=" << lucas_P << ", Q=1, V_{(N+1)/4} != 0";
        out.detail = oss.str();
        return out;
    }
    const uint32_t v2 = tr.v2_factor();
    const uint32_t bits = tr.exact_bits();
    const cpp_int F2 = cpp_int(1) << v2;

    // Path 3: LLR / Morrison N+1 50% (R2 < F2 = 2^v2)
    bool is_llr50 = (2u * v2 > bits);
    if (!is_llr50 && 2u * v2 + 2u >= bits) {
        is_llr50 = (tr.build_R() < F2);
    }
    if (is_llr50) {
        out.proved = true;
        out.regime = ProofRegime::Llr50;
        out.label = "PROVED_PRIME(LLR)";
        std::ostringstream oss;
        oss << "P=" << lucas_P << ", Q=1, V_{(N+1)/4}=0, 2^" << v2 << " > R (LLR/Morrison N+1)";
        out.detail = oss.str();
        return out;
    }

    // Path 4: BLS N+1 Theorem 19 (2^v2 > N^(1/3), or B2=2 checking (F2 +/- 1) nmid N up to ~4*F2^3)
    if (3ULL * static_cast<uint64_t>(v2) + 2ULL >= static_cast<uint64_t>(bits)) {
        int B2 = 0;
        const cpp_int N = tr.to_cpp_int();
        // B2 = 1: N < (F2 - 1)^3 = F2^3 - 3*F2^2 + 3*F2 - 1
        // Note: B1(t>=1) bound is > 2*F2^3 and B2(t>=1) bound is > 2*F2^3, both strictly > (F2 - 1)^3!
        const cpp_int bound_b1_3 = (cpp_int(1) << (3u * v2)) - (cpp_int(3) << (2u * v2)) + (cpp_int(3) << v2) - 1;
        if (v2 >= 3u && N < bound_b1_3) {
            B2 = 1;
        } else {
            if (divides_pow2_pm1(tr, v2, -1)) {
                out.composite_found = true;
                out.label = "COMPOSITE(divides 2^v2-1)";
                return out;
            }
            if (divides_pow2_pm1(tr, v2, +1)) {
                out.composite_found = true;
                out.label = "COMPOSITE(divides 2^v2+1)";
                return out;
            }
            // B2 = 2:
            //   >=3 factors: N < (2*F2 - 1)^3 = 8*F2^3 - 12*F2^2 + 6*F2 - 1
            //   Subcase B1 (t>=1): N < (2*F2 + 1)*((2*F2 + r + 2)*F2 - 1) >= (2*F2 + 1)*(2*F2^2 + 3*F2 - 1) > 4*F2^3
            //   Subcase B2 (t>=1): N < ((4*F2 - r + 2)*F2 + 1)*(2*F2 - 1) >= ((2*F2 + 3)*F2 + 1)*(2*F2 - 1) > 4*F2^3
            const cpp_int bound_b2 = (cpp_int(4) << (3u * v2));
            if (v2 >= 3u && N < bound_b2) {
                B2 = 2;
            }
        }
        if (B2 > 0) {
            SparseRS rs;
            rs.init(tr);
            // Check BOTH Subcase B1 (s > 0: Delta1 = r^2 + 8*s) AND Subcase B2 (Delta2 = (2F - r)^2 + 8*(s + 1))!
            const bool sq1 = (!rs.s_is_zero) && rs.is_discriminant_square(false, +8, 0ULL);
            const bool sq2 = rs.is_discriminant_square(true, +8, 1ULL);
            if (!sq1 && !sq2) {
                out.proved = true;
                out.regime = ProofRegime::BlsNPlus1;
                out.label = "PROVED_PRIME(BLS-N+1)";
                std::ostringstream oss;
                oss << "P=" << lucas_P << ", Q=1, V_{(N+1)/4}=0, v2=" << v2 << ", B2=" << B2
                    << ", Delta1/Delta2 non-square (BLS N+1 Thm 19)";
                out.detail = oss.str();
                return out;
            } else {
                out.composite_found = true;
                out.label = "COMPOSITE(BLS-N+1-factor)";
                out.detail = sq1 ? "r^2+8s is a perfect square" : "(2F-r)^2+8(s+1) is a perfect square";
                return out;
            }
        }
    }

    out.regime = classify_regime(tr);
    out.label = (out.regime == ProofRegime::NeedsKP) ? "PRP(needs-KP-proof)" : "PRP";
    std::ostringstream oss;
    oss << "side=N+1, P=" << lucas_P << ", Q=1, v_quarter_zero=1, v2=" << v2 << ", bits=" << bits
        << ", frac=" << std::fixed << std::setprecision(4) << (static_cast<double>(v2) / bits);
    if (tr.k2 > 0ULL) oss << ", R=" << tr.k1 << "*2^" << (tr.n1 - v2) << (tr.s2 > 0 ? "+" : "-") << tr.k2;
    else oss << ", R=" << tr.k1;
    if (out.regime == ProofRegime::NeedsKP) oss << " (ready for kppm.gp)";
    out.detail = oss.str();
    return out;
}

} // namespace paps
