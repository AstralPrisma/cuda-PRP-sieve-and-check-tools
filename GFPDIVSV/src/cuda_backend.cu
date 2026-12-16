// SPDX-License-Identifier: GPL-2.0-or-later
// High-Speed GFPDIVSV GPU remainder backend (Reverse-Horner 64-bit REDC + Legacy MulMode).
// No floating point arithmetic.
#include "cuda_backend.hpp"
#include <cuda_runtime.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>

namespace gfpdiv_cuda {
using u64 = uint64_t;
constexpr u64 max_modulus = (u64(1) << 62) - 1;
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
struct Mont { u64 p, negative_inverse, one, r2; };

__device__ __forceinline__ u64 add_mod(u64 a, u64 b, u64 p) {
    u64 s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint32_t d_mont_ninv32(uint32_t n0) {
    uint32_t inv = 1u;
    #pragma unroll
    for (int i = 0; i < 5; ++i) inv *= 2u - n0 * inv;
    return 0u - inv;
}

// 6-IMUL branchless 64-bit Reverse-Horner step:
// Input invariant: 0 <= acc <= p < 2^62, 0 <= w <= 2^64 - 1.
// Output: exact r = (acc + w) * 2^{-64} (mod p) with 0 <= r <= p STRICTLY (ZERO branches!).
__device__ __forceinline__ u64 redc_add_u64(u64 acc, u64 w, uint32_t n0, uint32_t n1, uint32_t ni32) {
    const u64 s = acc + w;
    const u64 c_in = (s < acc) ? 1ULL : 0ULL;
    const uint32_t s0 = static_cast<uint32_t>(s);
    const uint32_t s1 = static_cast<uint32_t>(s >> 32);
    const uint32_t m0 = s0 * ni32;
    const u64 u0 = static_cast<u64>(s0) + static_cast<u64>(m0) * n0;
    const u64 u1 = static_cast<u64>(s1) + static_cast<u64>(m0) * n1 + (u0 >> 32);
    const uint32_t t1 = static_cast<uint32_t>(u1);
    const u64 t2 = (u1 >> 32) + c_in;
    const uint32_t m1 = t1 * ni32;
    const u64 v0 = static_cast<u64>(t1) + static_cast<u64>(m1) * n0;
    return t2 + static_cast<u64>(m1) * n1 + (v0 >> 32);
}

__device__ __forceinline__ uint64_t fast_mont_mul_fast44(uint64_t a, uint64_t b, uint64_t mod, uint64_t ninv) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(mod), n1 = static_cast<uint32_t>(mod >> 32);
    const uint32_t ni = static_cast<uint32_t>(ninv);
    const uint64_t p00 = static_cast<uint64_t>(a0) * b0;
    const uint64_t cross = (p00 >> 32) + static_cast<uint64_t>(a0) * b1 + static_cast<uint64_t>(a1) * b0;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    uint32_t t1 = static_cast<uint32_t>(cross);
    uint64_t t2 = (cross >> 32) + static_cast<uint64_t>(a1) * b1;
    const uint32_t m0 = t0 * ni;
    const uint64_t u0 = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m0) * n1 + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1); t2 += (u1 >> 32);
    const uint32_t m1 = t1 * ni;
    const uint64_t v0 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m1) * n0;
    uint64_t r = t2 + static_cast<uint64_t>(m1) * n1 + (v0 >> 32);
    if (r >= mod) r -= mod;
    return r;
}
__device__ __forceinline__ uint64_t fast_mont_mul_2x32(uint64_t a, uint64_t b, uint64_t mod, uint64_t ninv) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(mod), n1 = static_cast<uint32_t>(mod >> 32);
    const uint32_t ni = static_cast<uint32_t>(ninv);
    const uint64_t p00 = static_cast<uint64_t>(a0) * b0;
    const uint64_t p01 = static_cast<uint64_t>(a0) * b1;
    const uint64_t p10 = static_cast<uint64_t>(a1) * b0;
    const uint64_t p11 = static_cast<uint64_t>(a1) * b1;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    const uint64_t s1 = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    uint32_t t1 = static_cast<uint32_t>(s1);
    const uint64_t s2 = (p01 >> 32) + (p10 >> 32) + static_cast<uint32_t>(p11) + (s1 >> 32);
    uint32_t t2 = static_cast<uint32_t>(s2);
    const uint64_t s3 = (p11 >> 32) + (s2 >> 32);
    uint32_t t3 = static_cast<uint32_t>(s3);
    uint32_t m = t0 * ni;
    uint64_t u = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m) * n0;
    uint64_t carry = u >> 32;
    u = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m) * n1 + carry;
    t1 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t2) + carry; t2 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t3) + carry; t3 = static_cast<uint32_t>(u);
    m = t1 * ni;
    u = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m) * n0;
    carry = u >> 32;
    u = static_cast<uint64_t>(t2) + static_cast<uint64_t>(m) * n1 + carry;
    t2 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t3) + carry; t3 = static_cast<uint32_t>(u);
    uint64_t r = static_cast<uint64_t>(t2) | (static_cast<uint64_t>(t3) << 32);
    if (r >= mod) r -= mod;
    return r;
}

template<int MulMode>
__device__ __forceinline__ u64 multiply_mode(u64 a, u64 b, const Mont& c) {
    if constexpr (MulMode == 0) {
        return fast_mont_mul_fast44(a, b, c.p, c.negative_inverse);
    } else if constexpr (MulMode == 1) {
        return fast_mont_mul_2x32(a, b, c.p, c.negative_inverse);
    } else {
        const u64 low = a * b;
        const u64 m = low * c.negative_inverse;
        u64 value = __umul64hi(a, b) + __umul64hi(m, c.p) + u64(low != 0);
        if (value >= c.p) value -= c.p;
        return value;
    }
}
__device__ __forceinline__ u64 multiply(u64 a, u64 b, const Mont& c) {
    if (b < (1ULL << 62)) {
        if (c.p < (1ULL << 44)) return fast_mont_mul_fast44(a, b, c.p, c.negative_inverse);
        return fast_mont_mul_2x32(a, b, c.p, c.negative_inverse);
    }
    return multiply_mode<2>(a, b, c);
}
__device__ __forceinline__ Mont make_mont(u64 p) {
    // 32-bit seeded Newton inversion (14 IMUL vs 36!)
    uint32_t inv32 = 1u;
    const uint32_t p32 = static_cast<uint32_t>(p);
    #pragma unroll
    for (int i = 0; i < 5; ++i) inv32 *= 2u - p32 * inv32;
    u64 inverse = inv32;
    inverse *= 2ULL - p * inverse;
    const u64 ninv = u64(0) - inverse;
    const u64 one = (u64(0) - p) % p; // 2^64 mod p
    u64 r2 = one;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { r2 += r2; if (r2 >= p) r2 -= p; }
    Mont tmp{p, ninv, one, 0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) r2 = multiply(r2, r2, tmp);
    return {p, ninv, one, r2};
}
__device__ __forceinline__ u64 power_encoded(u64 x, uint32_t e, const Mont& c) {
    u64 y = c.one;
    while (e) {
        if (e & 1u) y = multiply(y, x, c);
        e >>= 1;
        if (e) x = multiply(x, x, c);
    }
    return y;
}

// =============================================================================
// Legacy Packed-Product Kernels (retained for --gpu-product raw / legacy tests)
// =============================================================================
__global__ void initialize(const u64* primes, size_t count, Mont* contexts, u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { const Mont c = make_mont(primes[i]); contexts[i] = c; totals[i] = c.one; }
}
template<int Chains>
__global__ void initialize_group(const Mont* contexts, size_t count, uint32_t chunks,
                                 u64* accumulators) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    const uint32_t q = chunks / Chains, r = chunks % Chains;
    const u64 seed = power_encoded(c.r2, q, c);
    const u64 extra = multiply(seed, c.r2, c);
    #pragma unroll
    for (int k = 0; k < Chains; ++k) accumulators[size_t(k) * count + i] = k < int(r) ? extra : seed;
}
template<int Chains, int MulMode>
__global__ void product_tile(const Mont* contexts, size_t count, const u64* chunks,
                            uint32_t begin, uint32_t end, uint32_t total,
                            u64* accumulators) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    u64 values[Chains];
    #pragma unroll
    for (int k = 0; k < Chains; ++k) values[k] = accumulators[size_t(k) * count + i];
    for (uint32_t j = begin; j < end; j += Chains) {
        #pragma unroll
        for (int k = 0; k < Chains; ++k)
            if (j + k < total && j + k < end) values[k] = multiply_mode<MulMode>(values[k], chunks[j + k], c);
    }
    #pragma unroll
    for (int k = 0; k < Chains; ++k) accumulators[size_t(k) * count + i] = values[k];
}
template<int Chains>
__global__ void finish_group(const Mont* contexts, size_t count, const u64* accumulators,
                            u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    u64 group = accumulators[i];
    #pragma unroll
    for (int k = 1; k < Chains; ++k) group = multiply(group, accumulators[size_t(k) * count + i], c);
    totals[i] = multiply(multiply(totals[i], totals[i], c), group, c);
}
__global__ void decode(const Mont* contexts, size_t count, u64* totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) totals[i] = multiply(totals[i], 1, contexts[i]);
}

// =============================================================================
// NEW Reverse-Horner 64-bit REDC Kernels (6 IMUL/limb, 0 branches, 12B SoA!)
// =============================================================================
struct RhGroupMeta {
    uint32_t offset;   // start index in flat padded limb buffer
    uint32_t seg_len;  // limbs per chain (padded so total limbs = seg_len * chains_used)
    uint32_t chains;   // 1, 2, 4, or 8
    uint32_t kind;     // 0 = binary square-mul, 1 = exact-multiplicity step (S *= M, A *= S)
};

// Compact 12B SoA setup (p[] + ninv32[]) + Mont contexts + totals/running_S/running_A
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

// Fused all-in-one Reverse-Horner kernel when total plan limbs fit in a single short launch (<= 8192 limbs):
// ZERO DRAM context reloads between groups! Everything stays in registers!
template<int Chains>
__global__ void rh_fused_plan_kernel(const u64* __restrict__ primes, size_t count,
                                     const u64* __restrict__ limbs,
                                     const RhGroupMeta* __restrict__ metas,
                                     uint32_t num_groups,
                                     u64* __restrict__ totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 p = primes[i];
    const Mont c = make_mont(p);
    const uint32_t n0 = static_cast<uint32_t>(p);
    const uint32_t n1 = static_cast<uint32_t>(p >> 32);
    const uint32_t ni32 = static_cast<uint32_t>(c.negative_inverse);

    u64 total = c.one;
    u64 run_S = c.one;
    u64 run_A = c.one;
    bool has_mult = false;

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const RhGroupMeta gm = metas[gi];
        u64 grp_mont = c.one;
        if (gm.seg_len > 0) {
            const u64* base = limbs + gm.offset;
            const uint32_t sl = gm.seg_len;
            u64 val = 0;
            if (gm.chains == Chains && Chains > 1) {
                u64 acc[Chains];
                #pragma unroll
                for (int k = 0; k < Chains; ++k) acc[k] = 0;
                for (uint32_t t = 0; t < sl; ++t) {
                    #pragma unroll
                    for (int k = 0; k < Chains; ++k) {
                        acc[k] = redc_add_u64(acc[k], base[static_cast<size_t>(k) * sl + t], n0, n1, ni32);
                    }
                }
                #pragma unroll
                for (int k = 0; k < Chains; ++k) if (acc[k] >= p) acc[k] -= p;
                const u64 Ps = power_encoded(c.r2, sl, c);
                val = acc[Chains - 1];
                #pragma unroll
                for (int k = Chains - 2; k >= 0; --k) {
                    val = add_mod(multiply(val, Ps, c), acc[k], p);
                }
                const u64 Ps2 = multiply(Ps, c.r2, c);
                grp_mont = multiply(val, Ps2, c);
            } else {
                // Short group (1 chain): zero extra chain overhead
                u64 acc0 = 0;
                for (uint32_t t = 0; t < sl; ++t) {
                    acc0 = redc_add_u64(acc0, base[t], n0, n1, ni32);
                }
                if (acc0 >= p) acc0 -= p;
                const u64 Ps = power_encoded(c.r2, sl, c);
                const u64 Ps2 = multiply(Ps, c.r2, c);
                grp_mont = multiply(acc0, Ps2, c);
            }
        }
        if (gm.kind == 0u) {
            total = multiply(multiply(total, total, c), grp_mont, c);
        } else {
            has_mult = true;
            if (gm.seg_len > 0) run_S = multiply(run_S, grp_mont, c);
            run_A = multiply(run_A, run_S, c);
        }
    }
    if (has_mult) total = multiply(total, run_A, c);
    totals[i] = multiply(total, 1ULL, c);
}

// Tiled multi-chain Reverse-Horner kernels for huge groups (> 8192 limbs, e.g., 3M# = 67k limbs):
// Uses compact 12B SoA (primes[i] + ninv32[i]) per prime!
template<int Chains>
__global__ void rh_tile_kernel(const u64* __restrict__ primes,
                               const uint32_t* __restrict__ ninv32_arr,
                               size_t count,
                               const u64* __restrict__ limbs,
                               uint32_t seg_len, uint32_t begin, uint32_t end,
                               bool first_tile,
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
        for (int k = 0; k < Chains; ++k) acc[k] = 0;
    } else {
        #pragma unroll
        for (int k = 0; k < Chains; ++k) acc[k] = accumulators[static_cast<size_t>(k) * count + i];
    }

    for (uint32_t t = begin; t < end; ++t) {
        #pragma unroll
        for (int k = 0; k < Chains; ++k) {
            acc[k] = redc_add_u64(acc[k], limbs[static_cast<size_t>(k) * seg_len + t], n0, n1, ni32);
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
    u64 grp_mont = c.one;
    if (seg_len > 0) {
        u64 acc[Chains];
        #pragma unroll
        for (int k = 0; k < Chains; ++k) {
            u64 v = accumulators[static_cast<size_t>(k) * count + i];
            if (v >= c.p) v -= c.p;
            acc[k] = v;
        }
        const u64 Ps = power_encoded(c.r2, seg_len, c);
        u64 val = acc[Chains - 1];
        #pragma unroll
        for (int k = Chains - 2; k >= 0; --k) {
            val = add_mod(multiply(val, Ps, c), acc[k], c.p);
        }
        const u64 Ps2 = multiply(Ps, c.r2, c);
        grp_mont = multiply(val, Ps2, c);
    }
    if (kind == 0u) {
        totals[i] = multiply(multiply(totals[i], totals[i], c), grp_mont, c);
    } else {
        u64 s = run_S[i];
        if (seg_len > 0) { s = multiply(s, grp_mont, c); run_S[i] = s; }
        run_A[i] = multiply(run_A[i], s, c);
    }
}

__global__ void rh_finalize_decode_kernel(const Mont* __restrict__ contexts, size_t count,
                                          bool has_mult, const u64* __restrict__ run_A,
                                          u64* __restrict__ totals) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Mont c = contexts[i];
    u64 t = totals[i];
    if (has_mult) t = multiply(t, run_A[i], c);
    totals[i] = multiply(t, 1ULL, c);
}

struct Backend::Impl {
    Buffer<u64> chunks, primes, accumulators, totals, run_S, run_A;
    Buffer<uint32_t> ninv32;
    Buffer<Mont> contexts;
    Buffer<RhGroupMeta> d_metas;
    std::vector<std::pair<uint32_t, uint32_t>> groups;
    std::vector<RhGroupMeta> h_metas;
    cudaStream_t stream = nullptr;
    cudaEvent_t started = nullptr, ended = nullptr;
    int chains;
    uint32_t tile;
    bool all_chunks_lt62 = true;
    bool use_rh = false;
    bool rh_fused = false;
    bool rh_has_mult = false;
    double elapsed = 0;
    std::string identity;

    void init_device(int device, const char* tag) {
        if ((chains != 1 && chains != 2 && chains != 4 && chains != 8) || tile < 8 || tile % 8)
            throw std::runtime_error("CUDA chains must be 1/2/4/8; tile must be a positive multiple of 8");
        check(cudaSetDevice(device), "select CUDA device");
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop, device), "query CUDA device");
        int driver = 0, runtime = 0; check(cudaDriverGetVersion(&driver), "query CUDA driver version"); check(cudaRuntimeGetVersion(&runtime), "query CUDA runtime version");
        std::ostringstream key; key << tag << ':' << prop.major << '.' << prop.minor << ':' << prop.multiProcessorCount << ':' << driver << ':' << runtime << ':' << chains << ':' << tile << ':';
        key << std::hex << std::setfill('0'); for (unsigned char byte : prop.uuid.bytes) key << std::setw(2) << unsigned(byte); identity = key.str();
        std::cout << "CUDA device=" << prop.name << ", SMs=" << prop.multiProcessorCount
                  << ", engine=" << tag << ", independent_chains=" << chains << ", tile_chunks=" << tile << "\n";
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
        check(cudaEventCreate(&started), "create CUDA event");
        check(cudaEventCreate(&ended), "create CUDA event");
    }

    Impl(const Groups& input, int device, int c, uint32_t t) : chains(c), tile(t), use_rh(false) {
        init_device(device, "mont-packed");
        std::vector<u64> all;
        for (const auto& group : input) {
            if (all.size() + group.size() > UINT32_MAX) throw std::runtime_error("CUDA product representation too large");
            groups.push_back({uint32_t(all.size()), uint32_t(group.size())});
            for (u64 w : group) if (w >= (1ULL << 62)) all_chunks_lt62 = false;
            all.insert(all.end(), group.begin(), group.end());
        }
        chunks.reserve(std::max<size_t>(1, all.size()));
        if (!all.empty()) check(cudaMemcpyAsync(chunks.p, all.data(), all.size() * sizeof(u64), cudaMemcpyHostToDevice, stream), "upload product chunks");
        check(cudaStreamSynchronize(stream), "commit product upload");
    }

    Impl(const ReverseHornerPlan& plan, int device, int c, uint32_t t) : chains(c), tile(t), use_rh(true) {
        init_device(device, "reverse-horner-64");
        std::vector<u64> all;
        size_t total_raw_limbs = 0;
        auto append_group = [&](const std::vector<u64>& raw, uint32_t kind) {
            if (raw.empty()) {
                h_metas.push_back({uint32_t(all.size()), 0u, 1u, kind});
                return;
            }
            const uint32_t L = uint32_t(raw.size());
            total_raw_limbs += L;
            const uint32_t gc = (L >= uint32_t(chains) * 4u) ? uint32_t(chains) : 1u;
            const uint32_t sl = (L + gc - 1u) / gc;
            if (all.size() + size_t(sl) * gc > UINT32_MAX) throw std::runtime_error("CUDA Reverse-Horner plan too large");
            h_metas.push_back({uint32_t(all.size()), sl, gc, kind});
            const size_t base = all.size();
            all.resize(base + size_t(sl) * gc, 0ULL);
            for (uint32_t idx = 0; idx < L; ++idx) all[base + idx] = raw[idx];
        };
        for (const auto& g : plan.binary_groups) append_group(g, 0u);
        if (!plan.mult_groups.empty()) {
            rh_has_mult = true;
            for (const auto& g : plan.mult_groups) append_group(g, 1u);
        }
        rh_fused = (total_raw_limbs <= 8192u && h_metas.size() <= 128u);
        chunks.reserve(std::max<size_t>(1, all.size()));
        if (!all.empty()) check(cudaMemcpyAsync(chunks.p, all.data(), all.size() * sizeof(u64), cudaMemcpyHostToDevice, stream), "upload RH limbs");
        d_metas.reserve(std::max<size_t>(1, h_metas.size()));
        if (!h_metas.empty()) check(cudaMemcpyAsync(d_metas.p, h_metas.data(), h_metas.size() * sizeof(RhGroupMeta), cudaMemcpyHostToDevice, stream), "upload RH metas");
        check(cudaStreamSynchronize(stream), "commit RH upload");
    }

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (started) cudaEventDestroy(started);
        if (ended) cudaEventDestroy(ended);
        if (stream) cudaStreamDestroy(stream);
    }

    template<int C, int MulMode> bool run_groups_legacy(size_t n, const std::function<bool()>& stop) {
        const unsigned blocks = unsigned((n + 127) / 128);
        for (auto [offset, size] : groups) {
            if (stop()) return false;
            initialize_group<C><<<blocks, 128, 0, stream>>>(contexts.p, n, size, accumulators.p);
            check(cudaGetLastError(), "initialize product group");
            for (uint32_t begin = 0; begin < size;) {
                if (stop()) return false;
                const uint32_t end = uint32_t(std::min<uint64_t>(size, uint64_t(begin) + tile));
                product_tile<C, MulMode><<<blocks, 128, 0, stream>>>(contexts.p, n, chunks.p + offset, begin, end, size, accumulators.p);
                check(cudaGetLastError(), "CUDA product tile");
                begin = end;
            }
            finish_group<C><<<blocks, 128, 0, stream>>>(contexts.p, n, accumulators.p, totals.p);
            check(cudaGetLastError(), "reduce product group");
        }
        return !stop();
    }

    template<int C> bool run_rh_plan(size_t n, const std::function<bool()>& stop) {
        const unsigned blocks = unsigned((n + 127) / 128);
        if (rh_fused) {
            if (stop()) return false;
            rh_fused_plan_kernel<C><<<blocks, 128, 0, stream>>>(primes.p, n, chunks.p, d_metas.p, uint32_t(h_metas.size()), totals.p);
            check(cudaGetLastError(), "rh_fused_plan_kernel");
            return !stop();
        }
        ninv32.reserve(n); contexts.reserve(n); accumulators.reserve(n * C); run_S.reserve(n); run_A.reserve(n);
        rh_initialize_soa<<<blocks, 128, 0, stream>>>(primes.p, n, ninv32.p, contexts.p, totals.p, run_S.p, run_A.p);
        check(cudaGetLastError(), "rh_initialize_soa");
        const uint32_t tile_sl = std::max<uint32_t>(1u, tile / uint32_t(C));
        for (const auto& gm : h_metas) {
            if (stop()) return false;
            if (gm.seg_len > 0) {
                const bool use_c = (gm.chains == uint32_t(C));
                for (uint32_t begin = 0; begin < gm.seg_len;) {
                    if (stop()) return false;
                    const uint32_t end = uint32_t(std::min<uint64_t>(gm.seg_len, uint64_t(begin) + tile_sl));
                    if (use_c) {
                        rh_tile_kernel<C><<<blocks, 128, 0, stream>>>(primes.p, ninv32.p, n, chunks.p + gm.offset, gm.seg_len, begin, end, begin == 0, accumulators.p);
                    } else {
                        rh_tile_kernel<1><<<blocks, 128, 0, stream>>>(primes.p, ninv32.p, n, chunks.p + gm.offset, gm.seg_len, begin, end, begin == 0, accumulators.p);
                    }
                    check(cudaGetLastError(), "rh_tile_kernel");
                    begin = end;
                }
                if (use_c) {
                    rh_finish_group_kernel<C><<<blocks, 128, 0, stream>>>(contexts.p, n, gm.seg_len, gm.kind, accumulators.p, totals.p, run_S.p, run_A.p);
                } else {
                    rh_finish_group_kernel<1><<<blocks, 128, 0, stream>>>(contexts.p, n, gm.seg_len, gm.kind, accumulators.p, totals.p, run_S.p, run_A.p);
                }
                check(cudaGetLastError(), "rh_finish_group_kernel");
            } else {
                rh_finish_group_kernel<1><<<blocks, 128, 0, stream>>>(contexts.p, n, 0u, gm.kind, accumulators.p, totals.p, run_S.p, run_A.p);
                check(cudaGetLastError(), "rh_finish_group_kernel_empty");
            }
        }
        rh_finalize_decode_kernel<<<blocks, 128, 0, stream>>>(contexts.p, n, rh_has_mult, run_A.p, totals.p);
        check(cudaGetLastError(), "rh_finalize_decode_kernel");
        return !stop();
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
        primes.reserve(n); totals.reserve(n);
        check(cudaMemcpyAsync(primes.p, input.data(), n * sizeof(u64), cudaMemcpyHostToDevice, stream), "upload sieve primes");
        check(cudaEventRecord(started, stream), "start CUDA timing");
        bool complete = false;
        if (use_rh) {
            switch (chains) {
                case 1: complete = run_rh_plan<1>(n, stop); break;
                case 2: complete = run_rh_plan<2>(n, stop); break;
                case 4: complete = run_rh_plan<4>(n, stop); break;
                case 8: complete = run_rh_plan<8>(n, stop); break;
            }
        } else {
            contexts.reserve(n); accumulators.reserve(n * chains);
            initialize<<<unsigned((n + 127) / 128), 128, 0, stream>>>(primes.p, n, contexts.p, totals.p);
            check(cudaGetLastError(), "initialize modular contexts");
            const int mul_mode = !all_chunks_lt62 ? 2 : (max_p < (1ULL << 44) ? 0 : 1);
            auto dispatch_mode = [&](auto c_tag) -> bool {
                constexpr int C = decltype(c_tag)::value;
                if (mul_mode == 0) return run_groups_legacy<C, 0>(n, stop);
                if (mul_mode == 1) return run_groups_legacy<C, 1>(n, stop);
                return run_groups_legacy<C, 2>(n, stop);
            };
            switch (chains) {
                case 1: complete = dispatch_mode(std::integral_constant<int, 1>{}); break;
                case 2: complete = dispatch_mode(std::integral_constant<int, 2>{}); break;
                case 4: complete = dispatch_mode(std::integral_constant<int, 4>{}); break;
                case 8: complete = dispatch_mode(std::integral_constant<int, 8>{}); break;
            }
            if (complete) {
                decode<<<unsigned((n + 127) / 128), 128, 0, stream>>>(contexts.p, n, totals.p);
                check(cudaGetLastError(), "decode modular residues");
            }
        }
        if (!complete) { check(cudaStreamSynchronize(stream), "discard interrupted CUDA batch"); output.clear(); return false; }
        check(cudaEventRecord(ended, stream), "finish CUDA timing");
        output.resize(n);
        check(cudaMemcpyAsync(output.data(), totals.p, n * sizeof(u64), cudaMemcpyDeviceToHost, stream), "download modular residues");
        check(cudaStreamSynchronize(stream), "complete CUDA batch");
        float milliseconds = 0; check(cudaEventElapsedTime(&milliseconds, started, ended), "read CUDA timing");
        elapsed += milliseconds / 1000.;
        return true;
    }
};
Backend::Backend(const Groups& groups, int device, int chains, uint32_t tile)
    : impl_(std::make_unique<Impl>(groups, device, chains, tile)) {}
Backend::Backend(const ReverseHornerPlan& plan, int device, int chains, uint32_t tile)
    : impl_(std::make_unique<Impl>(plan, device, chains, tile)) {}
Backend::~Backend() = default;
bool Backend::remainders(const std::vector<u64>& p, std::vector<u64>& r,
                         const std::function<bool()>& stop) { return impl_->calculate(p, r, stop); }
double Backend::stream_seconds() const { return impl_->elapsed; }
std::string Backend::tuning_identity() const { return impl_->identity; }
void Backend::reset_timing() { impl_->elapsed = 0; }

int selftest() {
    using boost::multiprecision::uint128_t;
    using boost::multiprecision::cpp_int;
    u64 random = 0xf3a85c1e2d640b79ULL;
    auto next = [&]() { random ^= random << 13; random ^= random >> 7; random ^= random << 17; return random; };
    std::vector<u64> moduli_lo = {3, 5, 7, 17, 31, 65537, 4294967291ULL, 4294967311ULL, (u64(1) << 44) - 17};
    std::vector<u64> moduli_hi = {(u64(1) << 44) + 1, (u64(1) << 61) - 1, max_modulus, max_modulus - 2};
    for (int i = 0; i < 24; ++i) moduli_lo.push_back((next() & ((u64(1) << 44) - 1)) | 3);
    for (int i = 0; i < 29; ++i) moduli_hi.push_back((next() & max_modulus) | 3);
    std::vector<u64> moduli_all = moduli_lo;
    moduli_all.insert(moduli_all.end(), moduli_hi.begin(), moduli_hi.end());
    size_t comparisons = 0;

    // 1. Test ALL legacy MulMode=0 (p<2^44, words<2^62), MulMode=1 (p<2^62, words<2^62), and MulMode=2 (full 64-bit words)
    for (int mode_pass = 0; mode_pass < 3; ++mode_pass) {
        const auto& mods = (mode_pass == 0) ? moduli_lo : moduli_all;
        const u64 wmask = (mode_pass < 2) ? ((u64(1) << 62) - 1) : UINT64_MAX;
        for (unsigned length : {0u, 1u, 2u, 7u, 31u, 1025u}) {
            Groups groups(3);
            for (unsigned i = 0; i < length; ++i) {
                u64 w = (mode_pass == 2 && i == 0) ? UINT64_MAX : (mode_pass == 2 && i == 1) ? (u64(1) << 63) : (next() & wmask);
                if (w == 0) w = 1;
                groups[0].push_back(w);
            }
            groups[1] = {UINT64_MAX & wmask, ((u64(1) << 61) - 1) & wmask, 3};
            std::vector<u64> expected;
            for (u64 p : mods) {
                u64 value = 1;
                for (const auto& group : groups) {
                    value = uint64_t(uint128_t(value) * value % p);
                    for (u64 word : group) value = uint64_t(uint128_t(value) * word % p);
                }
                expected.push_back(value);
            }
            for (int chains : {1, 2, 4, 8}) {
                Backend engine(groups, 0, chains, 256); std::vector<u64> actual;
                if (!engine.remainders(mods, actual, [] { return false; }) || actual != expected)
                    throw std::runtime_error("CUDA legacy MulMode=" + std::to_string(mode_pass) + " selftest failed");
                comparisons += actual.size();
            }
        }
    }

    // 2. Test Reverse-Horner 64-bit full-limb engine (both fused <=8192 and tiled >8192 + exact-multiplicity mult_groups!)
    for (unsigned length : {0u, 1u, 3u, 17u, 129u, 9000u}) {
        ReverseHornerPlan plan;
        plan.binary_groups.resize(3);
        for (unsigned i = 0; i < length; ++i)
            plan.binary_groups[0].push_back(i == 0 ? UINT64_MAX : (i == 1 ? (u64(1) << 63) : next()));
        plan.binary_groups[1] = {UINT64_MAX, 0x8000000000000000ULL, 0ULL, 3ULL};
        // Also test exact-multiplicity mult_groups (v=3,2,1 with an empty v=2 slot!)
        plan.mult_groups = {{UINT64_MAX, 5ULL}, {}, {next(), next(), UINT64_MAX}};
        auto limbs_to_cpp = [](const std::vector<u64>& v) -> cpp_int {
            if (v.empty()) return cpp_int(1);
            cpp_int x = 0;
            boost::multiprecision::import_bits(x, v.begin(), v.end(), 64, false);
            return x;
        };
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
        std::vector<u64> expected;
        for (u64 p : moduli_all) expected.push_back(uint64_t(exact_total % p));
        for (int chains : {1, 2, 4, 8}) {
            Backend engine(plan, 0, chains, 256); std::vector<u64> actual;
            if (!engine.remainders(moduli_all, actual, [] { return false; }) || actual != expected)
                throw std::runtime_error("CUDA Reverse-Horner selftest failed at length=" + std::to_string(length) + ", chains=" + std::to_string(chains));
            comparisons += actual.size();
            if (engine.remainders(moduli_all, actual, [] { return true; }))
                throw std::runtime_error("CUDA Reverse-Horner cancellation selftest failed");
        }
    }

    std::cout << "CUDA_SELFTEST_PASS comparisons=" << comparisons
              << " (Reverse-Horner 64-bit fused/tiled + MulMode 0/1/2, odd moduli through 2^62-1, chains 1/2/4/8, cancellation)\n";
    return 0;
}
}
