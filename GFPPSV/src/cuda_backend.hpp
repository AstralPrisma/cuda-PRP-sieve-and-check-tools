// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <string>

namespace gfpdiv_cuda {
// Legacy packed groups (descending binary-weight order): A <- A^2 * product(group).
using Groups = std::vector<std::vector<uint64_t>>;

// Full 64-bit little-endian limb plan for Reverse-Horner REDC(acc + W_j) evaluation:
//   1. binary_groups: descending binary-weight groups (high-valuation primes v > V_max, or single group for primorial/raw).
//      For each group G: total <- total^2 * M(G) mod p.
//   2. mult_groups[0..K-1]: exact-multiplicity products P_K, P_{K-1}, ..., P_1 (v = K down to 1).
//      Running S <- S * P_v, A <- A * S yields prod_{v=1}^K P_v^v with ZERO valuation duplication!
//      Finally total <- total * A mod p.
struct ReverseHornerPlan {
    std::vector<std::vector<uint64_t>> binary_groups; // each vector is little-endian full 64-bit limbs of M_g (empty => 1)
    std::vector<std::vector<uint64_t>> mult_groups;   // descending multiplicity: index 0 is P_{K}, index K-1 is P_1
};

class Backend {
public:
    Backend(const Groups&, int device, int chains, uint32_t tile_chunks);
    Backend(const ReverseHornerPlan&, int device, int chains, uint32_t tile_chunks);
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    // False means an interrupted, uncommitted batch; output must not be used.
    bool remainders(const std::vector<uint64_t>& primes,
                    std::vector<uint64_t>& output,
                    const std::function<bool()>& should_stop);
    double stream_seconds() const;
    std::string tuning_identity() const;
    void reset_timing();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
int selftest();
}
