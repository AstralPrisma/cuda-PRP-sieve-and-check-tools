// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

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
    std::vector<std::vector<uint64_t>> binary_groups;
    std::vector<std::vector<uint64_t>> mult_groups;
};

struct GpuHit {
    uint32_t divisor;
    int32_t sign;
    uint64_t factor;
};

class Backend {
public:
    Backend(const Groups&, int device, int chains, uint32_t tile_chunks);
    Backend(const ReverseHornerPlan&, int device, int chains, uint32_t tile_chunks);
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    // Legacy full-residue API (used by --verify-cuda, selftest, and fallback).
    // False means an interrupted, uncommitted batch; output must not be used.
    bool remainders(const std::vector<uint64_t>& primes,
                    std::vector<uint64_t>& output,
                    const std::function<bool()>& should_stop);

    // On-GPU hit-filtering API (eliminates 4.96 GB D2H + CPU residue scan!).
    void upload_mask(const std::vector<uint8_t>& mask, uint32_t low, uint32_t high);
    size_t pipeline_slots() const;
    uint64_t* acquire_pinned_primes(size_t slot, size_t count);
    bool submit_hits(size_t slot, size_t count, const std::function<bool()>& should_stop);
    bool retire_hits(size_t slot, std::vector<GpuHit>& hits, uint64_t& last_prime,
                     bool& overflowed, const std::function<bool()>& should_stop);

    // Integrated deterministic 64-bit GPU BPSW prime generator + Reverse-Horner fused sieve!
    // Generates all odd primes in [range_lo, range_hi] directly in VRAM and filters hits on GPU.
    bool sieve_gpu_range(uint64_t range_lo, uint64_t range_hi,
                         std::vector<GpuHit>& hits, uint64_t& primes_tested,
                         bool& overflowed, const std::function<bool()>& should_stop);

    // Pure GPU BPSW prime generation (sorted, for selftest / --verify-cuda).
    bool generate_gpu_primes(uint64_t range_lo, uint64_t range_hi,
                             std::vector<uint64_t>& out,
                             const std::function<bool()>& should_stop);

    double stream_seconds() const;
    double gpu_primegen_seconds() const;
    int sm_count() const;
    std::string tuning_identity() const;
    void reset_timing();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int selftest();
} // namespace gfpdiv_cuda
