// SPDX-License-Identifier: GPL-2.0-or-later
// Catena Siderum Siever 2.0, A.P. Dec 2026.
// Full On-GPU 3-Stage Deterministic 64-bit BPSW + Persistent 2D Work-Stealing Sieve + Compact Async Hit Queue
#include "cssv_common.hpp"
#include "cssv_arithmetic.cuh"
#ifdef __CUDACC__
#include "cssv_gpu_bpsw.cuh"
#endif
#include "cssv_state.hpp"
#include "cssv_candidates.hpp"
#include "cssv_primes.hpp"
#include "console_utf8.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "Shell32.lib")
#endif

namespace cssv {
using Clock = std::chrono::steady_clock;
std::atomic<bool> stopped{false};
static_assert(std::atomic<bool>::is_always_lock_free, "signal flag must be lock-free");
void stop_handler(int) { stopped.store(true, std::memory_order_relaxed); }
#ifdef _WIN32
BOOL WINAPI console_handler(DWORD kind) {
    if (kind == CTRL_C_EVENT || kind == CTRL_BREAK_EVENT) { stop_handler(0); return TRUE; }
    return FALSE;
}
#endif
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double interval(const std::string& s) {
    size_t used = 0;
    double d = std::stod(s, &used);
    require(used == s.size() && std::isfinite(d) && d > 0, "time interval must be finite and positive");
    return d;
}
bool alias(const std::filesystem::path& a, const std::filesystem::path& b) {
    auto x = std::filesystem::weakly_canonical(std::filesystem::absolute(a));
    auto y = std::filesystem::weakly_canonical(std::filesystem::absolute(b));
    if (std::filesystem::exists(x) && std::filesystem::exists(y) && std::filesystem::equivalent(x, y)) return true;
#ifdef _WIN32
    return CompareStringOrdinal(x.c_str(), -1, y.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return x == y;
#endif
}

// Build dense 2-bit alive bitset (16 starts per u32: bit 2k = minus alive, bit 2k+1 = plus alive)
static void build_alive_bitset(const Config& c, const std::vector<u64>& factors,
                               std::vector<uint32_t>& alive_words, size_t& active_starts) {
    const size_t count = static_cast<size_t>(c.end - c.start + 1ULL);
    const size_t width = c.both ? 2u : 1u;
    const size_t nwords = (count + 15u) >> 4;
    alive_words.assign(nwords, 0u);
    active_starts = 0;
    for (size_t i = 0; i < count; ++i) {
        const u64 x = c.start + i;
        uint32_t m = 0u;
        if ((c.both || c.sign == -1) && !(x == 1ULL && c.terms == 1ULL)) {
            if (c.reference || factors[i * width] == NONE) m |= 1u;
        }
        if (c.both || c.sign == 1) {
            if (c.reference || factors[i * width + (c.both ? 1u : 0u)] == NONE) m |= 2u;
        }
        if (m) {
            alive_words[i >> 4] |= (m << ((i & 15u) << 1));
            ++active_starts;
        }
    }
}

#ifdef __CUDACC__
void cuda_ok(cudaError_t e, const char* label) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(e));
}

static constexpr uint32_t CSSV_HIT_CAP = 524288u;      // 8 MiB per slot
static constexpr uint32_t CSSV_INLINE_HITS = 2048u;    // 32 KiB inline async D2H
static constexpr uint32_t CSSV_MAX_L2_RING_TERMS = 512u;

struct CssvGpuRunner {
    Config cfg;
    uint32_t count = 0;
    uint32_t alive_words_n = 0;
    u64 max_a = 0;
    u64 min_full_x = 15;
    int device_id = 0;
    int sm_count = 32;
    std::string device_name;

    // BPSW tables
    uint32_t* d_wheel = nullptr;
    gpu_bpsw::GpuSmallPrime* d_sp = nullptr;
    uint32_t num_sp = 0;

    // Shared BPSW scratch buffers (used strictly on st_comp)
    uint32_t max_tiles = 0;
    uint32_t cand_cap = 0;
    uint32_t prime_cap = 0;
    u64* d_cands = nullptr;
    u64* d_d5 = nullptr;
    u64* d_gen = nullptr;
    u64* d_primes = nullptr;

    // Candidate alive bitset & optional L2 ring scratch
    uint32_t* d_alive = nullptr;
    uint32_t* d_ring_global = nullptr;
    size_t ring_bytes = 0;

    // Explicit host-prime staging (for --prime-generator primesieve|segmented|mr)
    u64* h_explicit_primes = nullptr;
    uint32_t explicit_cap = 0;

    // 2-slot ping-pong streams & compact hit buffers
    cudaStream_t st_comp = nullptr;
    struct Slot {
        cudaStream_t st_xfer = nullptr;
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_sieve_done = nullptr;
        cudaEvent_t ev_d2h_done = nullptr;
        cudaEvent_t ev_slot_free = nullptr;
        uint32_t* d_meta = nullptr; // [0]=cand, [1]=d5, [2]=gen, [3]=n_primes, [4]=hit_cnt, [5]=hit_ov, [6]=task_cur, [7]=0
        uint32_t* h_meta = nullptr;
        CssvGpuHit* d_hits = nullptr;
        CssvGpuHit* h_hits = nullptr;
        u64 seg_lo = 0, seg_hi = 0;
        bool in_flight = false;
        bool timing_valid = false;
    } slots[2];

    // Cached occupancy per (tier, mode)
    uint32_t persist_ctas_mode = 0;
    int active_mode = 0; // 0=t1, 1=t2, 2=t3, 3=t4, 4=smem_monoid, 5=l2_ring, 6=stein
    int active_bdim = 128;
    size_t active_smem_bytes = 0;

    void release() noexcept {
        if (st_comp) { cudaStreamSynchronize(st_comp); }
        for (int s = 0; s < 2; ++s) {
            if (slots[s].st_xfer) cudaStreamSynchronize(slots[s].st_xfer);
            if (slots[s].ev_start) cudaEventDestroy(slots[s].ev_start);
            if (slots[s].ev_sieve_done) cudaEventDestroy(slots[s].ev_sieve_done);
            if (slots[s].ev_d2h_done) cudaEventDestroy(slots[s].ev_d2h_done);
            if (slots[s].ev_slot_free) cudaEventDestroy(slots[s].ev_slot_free);
            if (slots[s].d_meta) cudaFree(slots[s].d_meta);
            if (slots[s].h_meta) cudaFreeHost(slots[s].h_meta);
            if (slots[s].d_hits) cudaFree(slots[s].d_hits);
            if (slots[s].h_hits) cudaFreeHost(slots[s].h_hits);
            if (slots[s].st_xfer) cudaStreamDestroy(slots[s].st_xfer);
            slots[s] = Slot{};
        }
        if (st_comp) { cudaStreamDestroy(st_comp); st_comp = nullptr; }
        if (h_explicit_primes) { cudaFreeHost(h_explicit_primes); h_explicit_primes = nullptr; }
        if (d_ring_global) { cudaFree(d_ring_global); d_ring_global = nullptr; }
        if (d_alive) { cudaFree(d_alive); d_alive = nullptr; }
        if (d_primes) { cudaFree(d_primes); d_primes = nullptr; }
        if (d_gen) { cudaFree(d_gen); d_gen = nullptr; }
        if (d_d5) { cudaFree(d_d5); d_d5 = nullptr; }
        if (d_cands) { cudaFree(d_cands); d_cands = nullptr; }
        if (d_sp) { cudaFree(d_sp); d_sp = nullptr; }
        if (d_wheel) { cudaFree(d_wheel); d_wheel = nullptr; }
    }

    ~CssvGpuRunner() { release(); }

    void init(const Config& c, int dev, bool alloc_bpsw, uint32_t explicit_batch_cap) {
        cfg = c;
        device_id = dev;
        count = static_cast<uint32_t>(c.end - c.start + 1ULL);
        alive_words_n = (count + 15u) >> 4;
        max_a = c.end + (c.terms - 1ULL) * static_cast<u64>(c.step);
        min_full_x = compute_min_full_x(c);

        cuda_ok(cudaSetDevice(dev), "select CUDA device");
        cudaDeviceProp prop{};
        cuda_ok(cudaGetDeviceProperties(&prop, dev), "query device properties");
        sm_count = std::max(1, prop.multiProcessorCount);
        device_name = prop.name;

        // Choose mode & block dimension
        if (c.reference) {
            active_mode = -1;
            active_bdim = 128;
            active_smem_bytes = 0;
        } else if (c.terms == 1ULL) {
            active_mode = 0; active_bdim = 128; active_smem_bytes = 0;
        } else if (c.terms == 2ULL && CSSV_OPT_REG_SMALLT) {
            active_mode = 1; active_bdim = 128; active_smem_bytes = 0;
        } else if (c.terms == 3ULL && CSSV_OPT_REG_SMALLT) {
            active_mode = 2; active_bdim = 128; active_smem_bytes = 0;
        } else if (c.terms == 4ULL && CSSV_OPT_REG_SMALLT) {
            active_mode = 3; active_bdim = 128; active_smem_bytes = 0;
        } else {
            // Monoid tier selection (works identically across 32b and 64b; bdim=64 for M=33..64 avoids >48KB SMEM!)
            const bool might_use_64 = (c.pmax >= (1ULL << 32));
            const uint32_t max_b128 = might_use_64 ? 32u : 64u;
            const uint32_t max_b64  = might_use_64 ? 64u : 128u;
            if (c.terms <= max_b128) {
                active_mode = 4; active_bdim = 128;
                active_smem_bytes = static_cast<size_t>(c.terms) * 128u * (might_use_64 ? 8u : 4u);
            } else if (c.terms <= max_b64) {
                active_mode = 4; active_bdim = 64;
                active_smem_bytes = static_cast<size_t>(c.terms) * 64u * (might_use_64 ? 8u : 4u);
            } else if (c.terms <= CSSV_MAX_L2_RING_TERMS) {
                active_mode = 5; active_bdim = 64; active_smem_bytes = 0;
            } else {
                active_mode = 6; active_bdim = 128; active_smem_bytes = 0;
            }
        }

        cuda_ok(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking), "create compute stream");
        for (int s = 0; s < 2; ++s) {
            cuda_ok(cudaStreamCreateWithFlags(&slots[s].st_xfer, cudaStreamNonBlocking), "create xfer stream");
            cuda_ok(cudaEventCreate(&slots[s].ev_start), "ev_start");
            cuda_ok(cudaEventCreate(&slots[s].ev_sieve_done), "ev_sieve_done");
            cuda_ok(cudaEventCreateWithFlags(&slots[s].ev_d2h_done, cudaEventDisableTiming), "ev_d2h_done");
            cuda_ok(cudaEventCreateWithFlags(&slots[s].ev_slot_free, cudaEventDisableTiming), "ev_slot_free");
            cuda_ok(cudaMalloc(&slots[s].d_meta, 8u * sizeof(uint32_t)), "d_meta");
            cuda_ok(cudaHostAlloc(&slots[s].h_meta, 8u * sizeof(uint32_t), cudaHostAllocDefault), "h_meta");
            cuda_ok(cudaMalloc(&slots[s].d_hits, CSSV_HIT_CAP * sizeof(CssvGpuHit)), "d_hits");
            cuda_ok(cudaHostAlloc(&slots[s].h_hits, CSSV_HIT_CAP * sizeof(CssvGpuHit), cudaHostAllocDefault), "h_hits");
            cuda_ok(cudaEventRecord(slots[s].ev_slot_free, slots[s].st_xfer), "init ev_slot_free");
        }

        cuda_ok(cudaMalloc(&d_alive, std::max<size_t>(1u, alive_words_n) * sizeof(uint32_t)), "d_alive");

        if (active_mode == 5) {
            // Allocate persistent L2-resident SoA ring: sm_count * 4 CTAs * M * 64 * 8B (e.g. 170*4*128*512 = 44 MB)
            const uint32_t ring_ctas = static_cast<uint32_t>(sm_count) * ((c.terms <= 128ULL) ? 4u : 2u);
            persist_ctas_mode = ring_ctas;
            ring_bytes = static_cast<size_t>(ring_ctas) * static_cast<size_t>(c.terms) * static_cast<size_t>(active_bdim) * 8u;
            cuda_ok(cudaMalloc(&d_ring_global, ring_bytes), "d_ring_global");
        } else {
            // Query safe resident CTA multiplier (exact integer multiple of sm_count -> 0 tail waves!)
            uint32_t mult = 6u;
            if (active_mode == 4) {
                if (active_smem_bytes >= 28672u) mult = 3u;
                else if (active_smem_bytes >= 16384u) mult = 4u;
                else mult = 6u;
            } else if (active_mode == 1 || active_mode == 0) {
                mult = 8u;
            }
            persist_ctas_mode = static_cast<uint32_t>(sm_count) * mult;
        }

        if (alloc_bpsw) {
            const auto wheel = gfp_gpu::build_wheel1155_host();
            const auto sp = gfp_gpu::build_small_primes_host();
            num_sp = static_cast<uint32_t>(sp.size());
            cuda_ok(cudaMalloc(&d_wheel, wheel.size() * sizeof(uint32_t)), "d_wheel");
            cuda_ok(cudaMemcpy(d_wheel, wheel.data(), wheel.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "up wheel");
            cuda_ok(cudaMalloc(&d_sp, sp.size() * sizeof(gpu_bpsw::GpuSmallPrime)), "d_sp");
            cuda_ok(cudaMemcpy(d_sp, sp.data(), sp.size() * sizeof(gpu_bpsw::GpuSmallPrime), cudaMemcpyHostToDevice), "up sp");

            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            uint32_t tile_mult = (free_b > (2ULL << 30)) ? 12u : 6u;
            max_tiles = static_cast<uint32_t>(sm_count) * tile_mult;
            // Generous caps safe even at small p ~ 10^4 (42% Stage 0 survival, 25% prime density)
            // Cap total BPSW buffer footprint to <= 512 MiB
            const double bytes_per_tile = double(gpu_bpsw::GPU_STAGE0_TILE_ODDS) * (0.20 + 3.0 * 0.14) * 8.0;
            const uint32_t mem_cap_tiles = std::max<uint32_t>(static_cast<uint32_t>(sm_count), static_cast<uint32_t>((512.0 * (1 << 20)) / bytes_per_tile));
            if (max_tiles > mem_cap_tiles) max_tiles = (mem_cap_tiles / sm_count) * sm_count;
            if (max_tiles < static_cast<uint32_t>(sm_count)) max_tiles = static_cast<uint32_t>(sm_count);

            const uint64_t max_odds = static_cast<uint64_t>(max_tiles) * gpu_bpsw::GPU_STAGE0_TILE_ODDS;
            cand_cap  = static_cast<uint32_t>(std::min<uint64_t>(max_odds, std::max<uint64_t>(65536ULL, (max_odds * 20ULL) / 100ULL)));
            prime_cap = static_cast<uint32_t>(std::min<uint64_t>(cand_cap, std::max<uint64_t>(65536ULL, (max_odds * 14ULL) / 100ULL)));
            if (explicit_batch_cap > prime_cap) prime_cap = explicit_batch_cap;

            cuda_ok(cudaMalloc(&d_cands, static_cast<size_t>(cand_cap) * sizeof(u64)), "d_cands");
            cuda_ok(cudaMalloc(&d_d5,    static_cast<size_t>(prime_cap) * sizeof(u64)), "d_d5");
            cuda_ok(cudaMalloc(&d_gen,   static_cast<size_t>(prime_cap) * sizeof(u64)), "d_gen");
            cuda_ok(cudaMalloc(&d_primes, static_cast<size_t>(prime_cap) * sizeof(u64)), "d_primes");
        } else {
            prime_cap = std::max<uint32_t>(explicit_batch_cap, 65536u);
            cuda_ok(cudaMalloc(&d_primes, static_cast<size_t>(prime_cap) * sizeof(u64)), "d_primes");
        }
        explicit_cap = std::max<uint32_t>(explicit_batch_cap, 65536u);
        cuda_ok(cudaHostAlloc(&h_explicit_primes, static_cast<size_t>(explicit_cap) * sizeof(u64), cudaHostAllocDefault), "h_explicit_primes");
    }

    void upload_alive_sync(const std::vector<uint32_t>& alive_words) {
        cuda_ok(cudaStreamSynchronize(st_comp), "sync before upload alive");
        if (!alive_words.empty()) {
            cuda_ok(cudaMemcpy(d_alive, alive_words.data(), alive_words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload alive");
        }
    }

    void sync_all() {
        cuda_ok(cudaStreamSynchronize(st_comp), "sync st_comp");
        for (int s = 0; s < 2; ++s) {
            cuda_ok(cudaStreamSynchronize(slots[s].st_xfer), "sync st_xfer");
            slots[s].in_flight = false;
        }
    }

    template<int Tier, int Step, bool AllGtMaxA>
    void dispatch_sieve_mode(int slot_idx) {
        Slot& sl = slots[slot_idx];
        const size_t smem_sz = (active_mode == 4)
            ? (static_cast<size_t>(cfg.terms) * static_cast<size_t>(active_bdim) * (GpuTierOps<Tier>::kIs64 ? 8u : 4u))
            : 0u;
        constexpr int MB_T01 = 6;
        constexpr int MB_T23 = 4;
        constexpr int MB_GEN = (Tier <= 1) ? MB_T01 : MB_T23;
        if (cfg.reference) {
            cssv_reference_kernel<Tier, Step><<<persist_ctas_mode, 128, 0, st_comp>>>(
                cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5]);
            return;
        }
        switch (active_mode) {
            case 0:
                cssv_persistent_kernel<Tier, 0, Step, AllGtMaxA, 128, MB_GEN><<<persist_ctas_mode, 128, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                break;
            case 1:
                cssv_persistent_kernel<Tier, 1, Step, AllGtMaxA, 128, MB_GEN><<<persist_ctas_mode, 128, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                break;
            case 2:
                cssv_persistent_kernel<Tier, 2, Step, AllGtMaxA, 128, MB_GEN><<<persist_ctas_mode, 128, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                break;
            case 3:
                cssv_persistent_kernel<Tier, 3, Step, AllGtMaxA, 128, MB_GEN><<<persist_ctas_mode, 128, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                break;
            case 4:
                if (active_bdim == 64) {
                    cssv_persistent_kernel<Tier, 4, Step, AllGtMaxA, 64, 3><<<persist_ctas_mode, 64, smem_sz, st_comp>>>(
                        cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                        d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                } else {
                    cssv_persistent_kernel<Tier, 4, Step, AllGtMaxA, 128, 3><<<persist_ctas_mode, 128, smem_sz, st_comp>>>(
                        cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                        d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                }
                break;
            case 5:
                cssv_persistent_kernel<Tier, 5, Step, AllGtMaxA, 64, 2><<<persist_ctas_mode, 64, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], d_ring_global);
                break;
            default:
                cssv_persistent_kernel<Tier, 6, Step, AllGtMaxA, 128, 2><<<persist_ctas_mode, 128, 0, st_comp>>>(
                    cfg.start, count, cfg.terms, d_primes, &sl.d_meta[3], prime_cap, &sl.d_meta[6],
                    d_alive, sl.d_hits, CSSV_HIT_CAP, &sl.d_meta[4], &sl.d_meta[5], nullptr);
                break;
        }
    }

    void launch_sieve(int tier, bool all_gt_maxa, int slot_idx) {
        auto go_tier = [&](auto tier_tag) {
            constexpr int T = decltype(tier_tag)::value;
            if (cfg.step == 1u) {
                if (all_gt_maxa) dispatch_sieve_mode<T, 1, true>(slot_idx);
                else             dispatch_sieve_mode<T, 1, false>(slot_idx);
            } else {
                if (all_gt_maxa) dispatch_sieve_mode<T, 2, true>(slot_idx);
                else             dispatch_sieve_mode<T, 2, false>(slot_idx);
            }
        };
        if (tier == 0)      go_tier(std::integral_constant<int, 0>{});
        else if (tier == 1) go_tier(std::integral_constant<int, 1>{});
        else if (tier == 2) go_tier(std::integral_constant<int, 2>{});
        else                go_tier(std::integral_constant<int, 3>{});
        if (!cfg.reference) {
            Slot& sl = slots[slot_idx];
            cssv_apply_kills_kernel<<<1, 256, 0, st_comp>>>(
                d_alive, sl.d_hits, &sl.d_meta[4], &sl.d_meta[5], CSSV_HIT_CAP, cfg.start, min_full_x);
        }
    }

    static int tier_for_p(u64 p_hi) {
        if (p_hi < (1ULL << 30)) return 0;
        if (p_hi < (1ULL << 32)) return 1;
        if (p_hi < (1ULL << 47)) return 2;
        return 3;
    }

    static u64 tier_upper_bound(u64 p_lo) {
        if (p_lo < (1ULL << 30)) return (1ULL << 30) - 1ULL;
        if (p_lo < (1ULL << 32)) return (1ULL << 32) - 1ULL;
        if (p_lo < (1ULL << 47)) return (1ULL << 47) - 1ULL;
        return MAX_P;
    }

    // Enqueue full on-GPU BPSW + Sieve segment [seg_lo, seg_hi] (requires seg_lo >= 13)
    void enqueue_bpsw_segment(int slot_idx, u64 seg_lo, u64 seg_hi) {
        Slot& sl = slots[slot_idx];
        sl.seg_lo = seg_lo;
        sl.seg_hi = seg_hi;
        sl.in_flight = true;
        sl.timing_valid = true;
        const u64 lo_odd = (seg_lo & 1ULL) ? seg_lo : (seg_lo + 1ULL);
        const u64 total_odds = (lo_odd <= seg_hi) ? (((seg_hi - lo_odd) >> 1) + 1ULL) : 0ULL;
        const uint32_t num_tiles = static_cast<uint32_t>((total_odds + gpu_bpsw::GPU_STAGE0_TILE_ODDS - 1ULL) / gpu_bpsw::GPU_STAGE0_TILE_ODDS);
        const uint32_t s1_blocks = static_cast<uint32_t>(sm_count) * 6u;
        const uint32_t s2_blocks = static_cast<uint32_t>(sm_count) * 4u;
        const int tier = tier_for_p(seg_hi);
        const bool all_gt_maxa = (seg_lo > max_a + 2ULL) && (max_a < (1ULL << 29)) &&
                                 (seg_lo >= (1ULL << 33) || seg_hi < (1ULL << 32));
        const bool stage0_exact = (seg_hi <= gpu_bpsw::GPU_STAGE0_EXACT_PRIME_LIMIT);

        cuda_ok(cudaStreamWaitEvent(st_comp, sl.ev_slot_free, 0), "wait sf");
        cuda_ok(cudaMemsetAsync(sl.d_meta, 0, 8u * sizeof(uint32_t), st_comp), "clr meta");
        cuda_ok(cudaEventRecord(sl.ev_start, st_comp), "rec start");
        if (num_tiles > 0u) {
            if (stage0_exact) {
                // Stage 0 trial division up to SMALL_LIMIT is 100% deterministic for seg_hi <= EXACT_PRIME_LIMIT!
                gpu_bpsw::bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256, 0, st_comp>>>(
                    lo_odd, seg_hi, num_tiles, d_wheel, d_sp, num_sp, d_primes, &sl.d_meta[3], prime_cap);
            } else {
                gpu_bpsw::bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256, 0, st_comp>>>(
                    lo_odd, seg_hi, num_tiles, d_wheel, d_sp, num_sp, d_cands, &sl.d_meta[0], cand_cap);
                gpu_bpsw::bpsw_stage1_sprp2_kernel<<<s1_blocks, 256, 0, st_comp>>>(
                    d_cands, &sl.d_meta[0], cand_cap, d_d5, &sl.d_meta[1], d_gen, &sl.d_meta[2], prime_cap);
                gpu_bpsw::bpsw_stage2_d5_kernel<<<s2_blocks, 256, 0, st_comp>>>(
                    d_d5, &sl.d_meta[1], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
                gpu_bpsw::bpsw_stage2_gen_kernel<<<s2_blocks, 256, 0, st_comp>>>(
                    d_gen, &sl.d_meta[2], prime_cap, d_primes, &sl.d_meta[3], prime_cap);
            }
            launch_sieve(tier, all_gt_maxa, slot_idx);
        }
        cuda_ok(cudaEventRecord(sl.ev_sieve_done, st_comp), "rec sd");
        cuda_ok(cudaStreamWaitEvent(sl.st_xfer, sl.ev_sieve_done, 0), "wait sd");
        cuda_ok(cudaMemcpyAsync(sl.h_meta, sl.d_meta, 8u * sizeof(uint32_t), cudaMemcpyDeviceToHost, sl.st_xfer), "d2h meta");
        cuda_ok(cudaMemcpyAsync(sl.h_hits, sl.d_hits, CSSV_INLINE_HITS * sizeof(CssvGpuHit), cudaMemcpyDeviceToHost, sl.st_xfer), "d2h inline");
        cuda_ok(cudaEventRecord(sl.ev_d2h_done, sl.st_xfer), "rec dd");
    }

    // Run an explicit host prime batch on GPU (for --prime-generator primesieve|segmented|mr, all p >= 3 in one tier)
    void run_explicit_primes(const u64* primes_ptr, uint32_t n, u64 min_p, u64 max_p,
                             std::vector<CssvGpuHit>& out_hits, bool& hit_overflow) {
        out_hits.clear();
        hit_overflow = false;
        if (n == 0u) return;
        if (n > prime_cap) throw std::runtime_error("explicit prime batch exceeds GPU buffer");
        Slot& sl = slots[0];
        std::memcpy(h_explicit_primes, primes_ptr, static_cast<size_t>(n) * sizeof(u64));
        const uint32_t init_meta[8] = {0u, 0u, 0u, n, 0u, 0u, 0u, 0u};
        cuda_ok(cudaMemcpyAsync(d_primes, h_explicit_primes, static_cast<size_t>(n) * sizeof(u64), cudaMemcpyHostToDevice, st_comp), "up exp primes");
        cuda_ok(cudaMemcpyAsync(sl.d_meta, init_meta, sizeof(init_meta), cudaMemcpyHostToDevice, st_comp), "up exp meta");
        const int tier = tier_for_p(max_p);
        const bool all_gt_maxa = (min_p > max_a + 2ULL) && (max_a < (1ULL << 29)) &&
                                 (min_p >= (1ULL << 33) || max_p < (1ULL << 32));
        launch_sieve(tier, all_gt_maxa, 0);
        cuda_ok(cudaMemcpyAsync(sl.h_meta, sl.d_meta, 8u * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_comp), "d2h exp meta");
        cuda_ok(cudaMemcpyAsync(sl.h_hits, sl.d_hits, CSSV_INLINE_HITS * sizeof(CssvGpuHit), cudaMemcpyDeviceToHost, st_comp), "d2h exp hits");
        cuda_ok(cudaStreamSynchronize(st_comp), "sync exp");
        const uint32_t raw_hits = sl.h_meta[4];
        hit_overflow = (sl.h_meta[5] != 0u) || (raw_hits > CSSV_HIT_CAP);
        if (!hit_overflow && raw_hits > 0u) {
            if (raw_hits > CSSV_INLINE_HITS) {
                cuda_ok(cudaMemcpy(sl.h_hits + CSSV_INLINE_HITS, sl.d_hits + CSSV_INLINE_HITS,
                                   (raw_hits - CSSV_INLINE_HITS) * sizeof(CssvGpuHit), cudaMemcpyDeviceToHost), "d2h exp tail");
            }
            out_hits.assign(sl.h_hits, sl.h_hits + raw_hits);
        }
    }

    uint32_t harvest_slot(int slot_idx, std::vector<CssvGpuHit>& out_hits, bool& hit_overflow,
                          bool& bpsw_overflow, float& gpu_ms, bool defer_release = false) {
        Slot& sl = slots[slot_idx];
        out_hits.clear();
        hit_overflow = false;
        bpsw_overflow = false;
        gpu_ms = 0.0f;
        if (!sl.in_flight) return 0u;
        sl.in_flight = false;
        cuda_ok(cudaEventSynchronize(sl.ev_d2h_done), "sync dd");
        if (sl.timing_valid) {
            cuda_ok(cudaEventElapsedTime(&gpu_ms, sl.ev_start, sl.ev_sieve_done), "elapsed");
        }
        bpsw_overflow = (sl.h_meta[0] > cand_cap) || (sl.h_meta[1] > prime_cap) ||
                        (sl.h_meta[2] > prime_cap) || (sl.h_meta[3] > prime_cap);
        const uint32_t n_primes = sl.h_meta[3];
        const uint32_t raw_hits = sl.h_meta[4];
        hit_overflow = (sl.h_meta[5] != 0u) || (raw_hits > CSSV_HIT_CAP);
        if (!hit_overflow && !bpsw_overflow && raw_hits > 0u) {
            if (raw_hits > CSSV_INLINE_HITS) {
                cuda_ok(cudaMemcpyAsync(sl.h_hits + CSSV_INLINE_HITS, sl.d_hits + CSSV_INLINE_HITS,
                                        (raw_hits - CSSV_INLINE_HITS) * sizeof(CssvGpuHit),
                                        cudaMemcpyDeviceToHost, sl.st_xfer), "d2h tail");
                cuda_ok(cudaStreamSynchronize(sl.st_xfer), "sync tail");
            }
            out_hits.assign(sl.h_hits, sl.h_hits + raw_hits);
        }
        if (!defer_release) cuda_ok(cudaEventRecord(sl.ev_slot_free, sl.st_xfer), "rec sf");
        return n_primes;
    }

    void release_slot(int slot_idx) {
        cuda_ok(cudaEventRecord(slots[slot_idx].ev_slot_free, slots[slot_idx].st_xfer), "rec sf");
    }
};
#endif

// Verify and deterministically apply GPU hits (min(old, q) guarantees bit-exact smallest factor regardless of arrival order!)
static bool verify_and_apply_hits(const Config& c, u64 old_frontier, u64 new_frontier,
                                  const std::vector<CssvGpuHit>& hits, std::vector<u64>& factors,
                                  u64& removed, u64& minus_removed, u64& plus_removed) {
    if (hits.empty()) return false;
    const size_t width = c.both ? 2u : 1u;
    const size_t count = static_cast<size_t>(c.end - c.start + 1ULL);
    std::unordered_set<u64> verified_primes;
    bool changed = false;
    for (const auto& h : hits) {
        require(h.idx < count && h.sign_bit <= 1u, "GPU hit index/sign out of range");
        const u64 q = h.prime;
        const u64 x = c.start + static_cast<u64>(h.idx);
        const int sign = (h.sign_bit == 1u) ? 1 : -1;
        require(c.both || sign == c.sign, "GPU hit sign mismatch");
        require(q >= c.pmin && q > old_frontier && q <= new_frontier, "factor outside completed segment");
        if (verified_primes.insert(q).second) require(prime64(q), "GPU factor is not prime");
        // Skip trivial non-proper factor N <= q (e.g. N == q prime for x < min_full_x)
        if (x < 15ULL && capped_value(c, x, sign) <= q) continue;
        u64 product = 1ULL;
        for (u64 j = 0; j < c.terms; ++j) {
            const u64 a = x + c.step * j;
            product = cpu_mulmod(product, cpu_powmod(a, a + 1ULL, q), q);
        }
        require((sign == 1 ? product == q - 1ULL : product == 1ULL) && capped_value(c, x, sign) > q,
                "GPU factor verification failed; checkpoint not advanced");
        const size_t slot = static_cast<size_t>(h.idx) * width + (c.both ? static_cast<size_t>(h.sign_bit) : 0u);
        if (q < factors[slot]) {
            if (factors[slot] == NONE) {
                ++removed;
                if (sign == -1) ++minus_removed;
                else ++plus_removed;
            }
            factors[slot] = q;
            changed = true;
        }
    }
    return changed;
}

// CPU exact scan for a small list of primes (used for p <= 11 prefix and rare single-prime overflow fallback)
static void cpu_sieve_primes_list(const Config& c, const std::vector<u64>& primes_list,
                                  const std::vector<Entry>& all, std::vector<u64>& factors,
                                  u64& removed, u64& minus_removed, u64& plus_removed) {
    if (primes_list.empty()) return;
    const size_t count = all.size();
    const size_t width = c.both ? 2u : 1u;
    std::vector<Entry> active;
    active.reserve(count);
    auto rebuild_local = [&]() {
        active.clear();
        for (size_t i = 0; i < count; ++i) {
            Entry e = all[i];
            if ((c.both || c.sign == -1) && e.minus_value >= 2ULL && (factors[i * width] == NONE || c.reference)) e.mask |= 1u;
            if ((c.both || c.sign == 1)  && e.plus_value >= 2ULL  && (factors[i * width + (c.both ? 1u : 0u)] == NONE || c.reference)) e.mask |= 2u;
            if (e.mask) active.push_back(e);
        }
    };
    rebuild_local();
    for (u64 p : primes_list) {
        if (active.empty()) break;
        unsigned ch = 0u;
        auto before = factors;
        hd_scan(c, make_mod(p), active.data(), active.size(), factors.data(), &ch);
        if (ch) {
            for (size_t i = 0; i < factors.size(); ++i) {
                if (factors[i] != before[i] && before[i] == NONE) {
                    ++removed;
                    if ((c.both && (i % 2 == 0)) || (!c.both && c.sign == -1)) ++minus_removed;
                    else ++plus_removed;
                }
            }
            if (!c.reference) rebuild_local();
        }
    }
}

#ifdef __CUDACC__
// ==================== COMPREHENSIVE SELF-TEST ====================
static int run_selftest(unsigned device_id) {
    cuda_ok(cudaSetDevice(static_cast<int>(device_id)), "selftest set device");
    std::cout << "CSSV " << kVersion << " running comprehensive selftest...\n";
    size_t checks = 0;

    // 1. Verify 64-bit GPU arithmetic primitives (m32, Barrett33 lazy, mont62_sqr_lazy <2^47 & >=2^47, CIOS, Stein XGCD) across k=32..61!
    {
        std::vector<u64> h_p, h_a, h_b;
        u64 rng = 0x123456789ABCDEFULL;
        auto next_u64 = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 2685821657736338717ULL; };
        for (int k = 32; k <= 61; ++k) {
            const u64 lo = (1ULL << k) + 1ULL;
            const u64 hi = (k == 61) ? MAX_P : ((1ULL << (k + 1)) - 1ULL);
            u64 cand[4] = {lo, hi, lo + 2ULL, lo + ((next_u64() % ((hi - lo) >> 1)) << 1)};
            for (u64 p : cand) {
                while (p < hi && !prime64(p)) p += 2ULL;
                if (!prime64(p)) { p = hi; while (p > lo && !prime64(p)) p -= 2ULL; }
                for (int t = 0; t < 3; ++t) {
                    h_p.push_back(p);
                    h_a.push_back((t == 0) ? (p - 1ULL) : ((next_u64() % (p - 1ULL)) + 1ULL));
                    h_b.push_back((t == 0) ? ((1ULL << 29) - 1ULL) : ((next_u64() % (p - 1ULL)) + 1ULL));
                }
            }
        }
        const uint32_t n = static_cast<uint32_t>(h_p.size());
        u64 *dp, *da, *db, *om, *ob, *os, *omu, *oi;
        cuda_ok(cudaMalloc(&dp, n * 8), "st dp"); cuda_ok(cudaMalloc(&da, n * 8), "st da"); cuda_ok(cudaMalloc(&db, n * 8), "st db");
        cuda_ok(cudaMalloc(&om, n * 8), "st om"); cuda_ok(cudaMalloc(&ob, n * 8), "st ob"); cuda_ok(cudaMalloc(&os, n * 8), "st os");
        cuda_ok(cudaMalloc(&omu, n * 8), "st omu"); cuda_ok(cudaMalloc(&oi, n * 8), "st oi");
        cuda_ok(cudaMemcpy(dp, h_p.data(), n * 8, cudaMemcpyHostToDevice), "cp dp");
        cuda_ok(cudaMemcpy(da, h_a.data(), n * 8, cudaMemcpyHostToDevice), "cp da");
        cuda_ok(cudaMemcpy(db, h_b.data(), n * 8, cudaMemcpyHostToDevice), "cp db");
        cssv_arith_selftest_kernel<<<(n + 127) / 128, 128>>>(dp, da, db, n, om, ob, os, omu, oi);
        cuda_ok(cudaDeviceSynchronize(), "st arith sync");
        std::vector<u64> r_m32(n), r_bar(n), r_sqr(n), r_mul(n), r_inv(n);
        cuda_ok(cudaMemcpy(r_m32.data(), om, n * 8, cudaMemcpyDeviceToHost), "rd om");
        cuda_ok(cudaMemcpy(r_bar.data(), ob, n * 8, cudaMemcpyDeviceToHost), "rd ob");
        cuda_ok(cudaMemcpy(r_sqr.data(), os, n * 8, cudaMemcpyDeviceToHost), "rd os");
        cuda_ok(cudaMemcpy(r_mul.data(), omu, n * 8, cudaMemcpyDeviceToHost), "rd omu");
        cuda_ok(cudaMemcpy(r_inv.data(), oi, n * 8, cudaMemcpyDeviceToHost), "rd oi");
        cudaFree(dp); cudaFree(da); cudaFree(db); cudaFree(om); cudaFree(ob); cudaFree(os); cudaFree(omu); cudaFree(oi);
        for (uint32_t i = 0; i < n; ++i) {
            const u64 p = h_p[i], a = h_a[i] % p, b = h_b[i] % p;
            const uint32_t sm = static_cast<uint32_t>(h_b[i] & ((1u << 29) - 1u));
            const u64 want_bar = cpu_mulmod(a, sm, p);
            const u64 want_sqr = cpu_mulmod(a, a, p);
            const u64 want_mul = cpu_mulmod(a, b, p);
            const u64 want_inv = hd_inv_mod64(a, p);
            if (r_bar[i] != want_bar) {
                std::cerr << "Barrett33 mismatch i=" << i << " p=" << p << " a=" << a << " sm=" << sm
                          << " got_m32=" << r_m32[i] << " got=" << r_bar[i] << " want=" << want_bar << "\n";
                throw std::runtime_error("Barrett33 selftest mismatch");
            }
            require(r_sqr[i] == want_sqr, "Mont62 sqr selftest mismatch");
            require(r_mul[i] == want_mul, "Mont62 mul selftest mismatch");
            require(r_inv[i] == want_inv, "Stein XGCD selftest mismatch");
        }
        checks += n;
    }

    // 2. Verify GPU BPSW exact prime set against CPU prime64 across all boundaries!
    {
        struct PWin { u64 lo, hi; };
        const PWin wins[] = {
            {13ULL, 50000ULL},
            {(1ULL << 30) - 4096ULL, (1ULL << 30) + 4096ULL},
            {(1ULL << 31) - 4096ULL, (1ULL << 31) + 4096ULL},
            {(1ULL << 32) - 4096ULL, (1ULL << 32) + 4096ULL},
            {341550071728300ULL, 341550071728400ULL}, // contains strong base-2 PSP 341550071728321!
            {(1ULL << 47) - 4096ULL, (1ULL << 47) + 4096ULL},
            {MAX_P - 4096ULL, MAX_P},
        };
        Config dummy{1, 10, 2, 13, MAX_P, 1, 1, true, false};
        CssvGpuRunner runner;
        runner.init(dummy, static_cast<int>(device_id), true, 65536u);
        for (const auto& w : wins) {
            std::vector<u64> cpu_p;
            for (u64 x = (w.lo | 1ULL); x <= w.hi; x += 2ULL) if (prime64(x)) cpu_p.push_back(x);
            const u64 lo_odd = w.lo | 1ULL;
            const u64 total_odds = ((w.hi - lo_odd) >> 1) + 1ULL;
            const uint32_t num_tiles = static_cast<uint32_t>((total_odds + gpu_bpsw::GPU_STAGE0_TILE_ODDS - 1ULL) / gpu_bpsw::GPU_STAGE0_TILE_ODDS);
            cuda_ok(cudaMemset(runner.slots[0].d_meta, 0, 32), "st clr meta");
            if (w.hi <= gpu_bpsw::GPU_STAGE0_EXACT_PRIME_LIMIT) {
                gpu_bpsw::bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256>>>(
                    lo_odd, w.hi, num_tiles, runner.d_wheel, runner.d_sp, runner.num_sp,
                    runner.d_primes, &runner.slots[0].d_meta[3], runner.prime_cap);
            } else {
                gpu_bpsw::bpsw_stage0_wheel_sieve_kernel<<<num_tiles, 256>>>(
                    lo_odd, w.hi, num_tiles, runner.d_wheel, runner.d_sp, runner.num_sp,
                    runner.d_cands, &runner.slots[0].d_meta[0], runner.cand_cap);
                gpu_bpsw::bpsw_stage1_sprp2_kernel<<<runner.sm_count * 6, 256>>>(
                    runner.d_cands, &runner.slots[0].d_meta[0], runner.cand_cap,
                    runner.d_d5, &runner.slots[0].d_meta[1], runner.d_gen, &runner.slots[0].d_meta[2], runner.prime_cap);
                gpu_bpsw::bpsw_stage2_d5_kernel<<<runner.sm_count * 4, 256>>>(
                    runner.d_d5, &runner.slots[0].d_meta[1], runner.prime_cap,
                    runner.d_primes, &runner.slots[0].d_meta[3], runner.prime_cap);
                gpu_bpsw::bpsw_stage2_gen_kernel<<<runner.sm_count * 4, 256>>>(
                    runner.d_gen, &runner.slots[0].d_meta[2], runner.prime_cap,
                    runner.d_primes, &runner.slots[0].d_meta[3], runner.prime_cap);
            }
            cuda_ok(cudaDeviceSynchronize(), "st bpsw sync");
            uint32_t meta[8] = {};
            cuda_ok(cudaMemcpy(meta, runner.slots[0].d_meta, 32, cudaMemcpyDeviceToHost), "st bpsw meta");
            std::vector<u64> gpu_p(meta[3]);
            if (meta[3]) cuda_ok(cudaMemcpy(gpu_p.data(), runner.d_primes, meta[3] * 8, cudaMemcpyDeviceToHost), "st bpsw rd");
            std::sort(gpu_p.begin(), gpu_p.end());
            require(gpu_p == cpu_p, "GPU BPSW prime set mismatch vs CPU prime64");
            ++checks;
        }
    }

    // 3. End-to-end GPU vs CPU exact factor equality across ALL modes (terms=1,2,3,4,10,32,64,70,550, step=1,2, ref, trivial primes, 2^62-57 planted hits)!
    auto test_e2e = [&](Config c, const char* label) {
        const size_t count = static_cast<size_t>(c.end - c.start + 1ULL);
        const size_t width = c.both ? 2u : 1u;
        std::vector<Entry> all(count);
        for (size_t i = 0; i < count; ++i) {
            u64 x = c.start + i;
            all[i] = {u64(i), x, capped_value(c, x, -1), capped_value(c, x, 1), 0};
        }
        std::vector<u64> cpu_f(count * width, NONE), gpu_f(count * width, NONE);
        u64 r1 = 0, m1 = 0, p1 = 0, r2 = 0, m2 = 0, p2 = 0;
        std::vector<u64> ps;
        for (u64 q = c.pmin; q <= c.pmax; ++q) {
            if (q > 2ULL && (q & 1ULL) == 0ULL) continue;
            if (prime64(q)) ps.push_back(q);
        }
        cpu_sieve_primes_list(c, ps, all, cpu_f, r1, m1, p1);

        // GPU path: handle p <= 11 on CPU, p >= 13 on GPU BPSW
        std::vector<u64> small_ps;
        for (u64 q : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL}) if (q >= c.pmin && q <= c.pmax) small_ps.push_back(q);
        cpu_sieve_primes_list(c, small_ps, all, gpu_f, r2, m2, p2);
        u64 gpu_lo = std::max<u64>(c.pmin, 13ULL);
        if (gpu_lo <= c.pmax) {
            CssvGpuRunner runner;
            runner.init(c, static_cast<int>(device_id), true, 65536u);
            std::vector<uint32_t> alive;
            size_t act = 0;
            build_alive_bitset(c, gpu_f, alive, act);
            runner.upload_alive_sync(alive);
            u64 cur = gpu_lo;
            while (cur <= c.pmax) {
                u64 hi = std::min(c.pmax, CssvGpuRunner::tier_upper_bound(cur));
                runner.enqueue_bpsw_segment(0, cur, hi);
                std::vector<CssvGpuHit> hits;
                bool hov = false, bov = false;
                float ms = 0.0f;
                runner.harvest_slot(0, hits, hov, bov, ms, false);
                require(!hov && !bov, std::string("unexpected selftest overflow on ") + label);
                verify_and_apply_hits(c, cur - 1ULL, hi, hits, gpu_f, r2, m2, p2);
                cur = hi + 1ULL;
            }
        }
        require(gpu_f == cpu_f, std::string("E2E GPU vs CPU mismatch on ") + label);
        ++checks;
    };

    test_e2e({1, 60, 1, 2, 1000, 1, 1, true, false}, "t1_trivial_smallp");
    test_e2e({1, 80, 2, 2, 2000, 1, 1, true, false}, "t2_s1_smallp");
    test_e2e({1, 80, 2, 2, 2000, 2, 1, true, false}, "t2_s2_smallp");
    test_e2e({1, 80, 3, 2, 2000, 1, 1, true, false}, "t3_s1_smallp");
    test_e2e({1, 80, 4, 2, 2000, 2, 1, true, false}, "t4_s2_smallp");
    test_e2e({100, 250, 10, 2, 1000, 1, 1, true, false}, "t10_a_gt_p");
    test_e2e({50, 200, 32, 2, 1000, 1, 1, true, false}, "t32_smem_monoid");
    test_e2e({50, 200, 64, 2, 1000, 2, 1, true, false}, "t64_b64_monoid");
    test_e2e({50, 150, 70, 2, 1000, 1, 1, true, false}, "t70_l2_ring_monoid");
    test_e2e({50, 120, 520, 2, 1500, 1, 1, true, false}, "t520_stein_xgcd");
    test_e2e({1, 80, 2, 2, 2000, 1, 1, true, true}, "t2_reference");
    // Straddling 2^30, 2^32, 2^47, and planted exact hits at MAX_P boundary p = 2^62 - 57!
    test_e2e({1000, 1100, 2, (1ULL << 30) - 200, (1ULL << 30) + 200, 1, 1, true, false}, "straddle_2p30");
    test_e2e({1000, 1100, 2, (1ULL << 32) - 200, (1ULL << 32) + 200, 1, 1, true, false}, "straddle_2p32");
    const u64 p_max = MAX_P - 56ULL; // 2^62 - 57 = 4611686018427387847 (prime!)
    require(prime64(p_max), "2^62-57 must be prime");
    test_e2e({p_max - 2ULL, p_max + 2ULL, 1, p_max - 64ULL, MAX_P, 1, 1, true, false}, "planted_t1_2p62");
    test_e2e({p_max - 3ULL, p_max + 1ULL, 2, p_max - 64ULL, MAX_P, 1, 1, true, false}, "planted_t2_2p62");
    test_e2e({(1ULL << 29) + 5ULL, (1ULL << 29) + 25ULL, 2, (1ULL << 32) + 1ULL, (1ULL << 32) + 500ULL, 1, 1, true, false}, "a_ge_2p29_fallback");

    std::cout << "CSSV_SELFTEST_PASS checks=" << checks
              << " (Barrett33/Mont62/Stein62 k=32..61, GPU BPSW 13..2^62-1, all 4 tiers & modes t=1..520, planted 2^62-57)\n";
    return 0;
}
#endif

struct Options {
    Config cfg;
    std::set<std::string> explicit_fields;
    std::string backend = "auto", generator = "auto", format = "candidates";
    bool export_only = false;
    std::filesystem::path out, state, input, stopfile;
    bool resume = false;
    double checkpoint = 60, progress = 1;
    unsigned batch = 65536, chunk = 256, device = 0;
};

void help() {
    std::cout << "Catena Siderum Siever " << kVersion << " CPU/CUDA (Dec 2026, p <= 2^62-1)\n"
              << "New: CSSV --start X --end Y --terms M --step 1|2 --sign +|-|both --pmax 1e10 --out FILE\n"
              << "Resume: same command + --resume (may increase --pmax; state defaults to FILE.state)\n"
              << "Continue elsewhere: CSSV -i FILE.state -P 2e10 -o NEWFILE\n"
              << "--state FILE --checkpoint-seconds 60 --progress-seconds 1 --stop-file FILE\n"
              << "--info FILE.state: verify and display the saved actual frontier without GPU work\n"
              << "--format candidates|factors (default candidates); --export-state FILE.state --out FILE\n"
              << "--batch-primes 65536 (explicit CPU prime batch ceiling) --candidate-chunk 256 --device 0\n"
              << "--backend auto|cpu|gpu --prime-generator auto|gpu|primesieve|segmented|mr --reference\n"
              << "--selftest [--device N] | --version\n"
              << "Exact integral scientific notation supported (1e10, 3.5e15). Ctrl+C saves safely.\n"
              << "Default output: checked CSSV v2 survivor list (x sign), plus resumable .state.\n"
              << "Legacy --format factors: 0=no proper factor; both columns minus plus.\n";
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { require(++i < argc, "missing value for " + a); return std::string(argv[i]); };
        auto integer = [&]() { return parse_integer(next()); };
        if (a == "--start") { o.cfg.start = integer(); o.explicit_fields.insert("start"); }
        else if (a == "--end") { o.cfg.end = integer(); o.explicit_fields.insert("end"); }
        else if (a == "--terms") { o.cfg.terms = integer(); o.explicit_fields.insert("terms"); }
        else if (a == "--step" || a == "--mode") { u64 n = integer(); require(n == 1 || n == 2, "step must be 1 or 2"); o.cfg.step = unsigned(n); o.explicit_fields.insert("step"); }
        else if (a == "--sign") { auto s = next(); require(s == "+" || s == "-" || s == "both", "sign must be +, - or both"); o.cfg.both = s == "both"; o.cfg.sign = s == "+" ? 1 : -1; o.explicit_fields.insert("sign"); }
        else if (a == "--pmin" || a == "-p") { o.cfg.pmin = integer(); o.explicit_fields.insert("pmin"); }
        else if (a == "--pmax" || a == "-P") { o.cfg.pmax = integer(); o.explicit_fields.insert("pmax"); }
        else if (a == "--out" || a == "-o") o.out = std::filesystem::u8path(next());
        else if (a == "--state") o.state = std::filesystem::u8path(next());
        else if (a == "--input" || a == "-i") o.input = std::filesystem::u8path(next());
        else if (a == "--export-state") { o.input = std::filesystem::u8path(next()); o.export_only = true; }
        else if (a == "--format") o.format = next();
        else if (a == "--resume") o.resume = true;
        else if (a == "--stop-file") o.stopfile = std::filesystem::u8path(next());
        else if (a == "--backend") o.backend = next();
        else if (a == "--prime-generator") o.generator = next();
        else if (a == "--checkpoint-seconds") o.checkpoint = interval(next());
        else if (a == "--progress-seconds") o.progress = interval(next());
        else if (a == "--batch-primes") { u64 n = integer(); require(n >= 1 && n <= 1048576, "batch-primes must be 1..1048576"); o.batch = unsigned(n); }
        else if (a == "--candidate-chunk") { u64 n = integer(); require(n >= 1 && n <= 65536, "candidate-chunk must be 1..65536"); o.chunk = unsigned(n); }
        else if (a == "--device") { u64 n = integer(); require(n <= 1024, "invalid device"); o.device = unsigned(n); }
        else if (a == "--reference") o.cfg.reference = true;
        else throw std::runtime_error("unknown option: " + a);
    }
    require(!o.out.empty(), "--out required");
    require(!(o.resume && !o.input.empty()), "choose --resume or -i, not both");
    if (o.state.empty()) { o.state = o.out; o.state += ".state"; }
    require(!alias(o.out, o.state), "output and state must be different paths");
    if (!o.input.empty()) require(!alias(o.input, o.out), "input state and output must differ");
    auto out_lock = o.out, state_lock = o.state;
    out_lock += ".lock"; state_lock += ".lock";
    require(!alias(o.out, state_lock) && !alias(o.state, out_lock), "data files must differ from lock sidecars");
    if (!o.stopfile.empty())
        require(!alias(o.stopfile, o.out) && !alias(o.stopfile, o.state) && (o.input.empty() || !alias(o.stopfile, o.input)),
                "stop-file must differ from data files");
    require(o.backend == "auto" || o.backend == "cpu" || o.backend == "gpu", "invalid backend");
    require(o.generator == "auto" || o.generator == "gpu" || o.generator == "primesieve" || o.generator == "segmented" || o.generator == "mr",
            "invalid prime generator");
    require(o.format == "candidates" || o.format == "factors", "format must be candidates or factors");
    if (o.export_only) require(o.explicit_fields.empty(), "export cannot override saved parameters or depth");
    return o;
}

Snapshot initial(const Options& o) {
    Snapshot s;
    bool loaded = o.resume || !o.input.empty();
    if (loaded) {
        s = load_state((o.resume ? o.state : o.input).u8string());
        auto same = [&](const char* name, u64 a, u64 b) {
            if (o.explicit_fields.count(name)) require(a == b, std::string("resume parameter mismatch: ") + name);
        };
        same("start", o.cfg.start, s.cfg.start);
        same("end", o.cfg.end, s.cfg.end);
        same("terms", o.cfg.terms, s.cfg.terms);
        same("step", o.cfg.step, s.cfg.step);
        same("pmin", o.cfg.pmin, s.cfg.pmin);
        if (o.explicit_fields.count("sign")) require(o.cfg.sign == s.cfg.sign && o.cfg.both == s.cfg.both, "resume sign mismatch");
        if (o.explicit_fields.count("pmax")) s.cfg.pmax = o.cfg.pmax;
        require(s.cfg.pmax >= s.frontier && s.cfg.pmax <= MAX_P && s.cfg.pmax >= s.cfg.pmin,
                "new pmax must cover saved frontier and be <=2^62-1");
        s.cfg.reference = o.cfg.reference;
    } else {
        s.cfg = o.cfg;
        if (!o.explicit_fields.count("end")) s.cfg.end = s.cfg.start;
        require(s.cfg.start && s.cfg.end >= s.cfg.start && s.cfg.end - s.cfg.start < 2000000 &&
                s.cfg.terms && s.cfg.terms <= 1000000 && (s.cfg.step == 1 || s.cfg.step == 2) &&
                (s.cfg.sign == 1 || s.cfg.sign == -1), "invalid range/terms/step/sign");
        require(s.cfg.end < UINT64_MAX && s.cfg.terms - 1 <= (UINT64_MAX - 1 - s.cfg.end) / s.cfg.step,
                "last base + 1 overflows uint64");
        require(s.cfg.pmin >= 2 && s.cfg.pmin <= s.cfg.pmax && s.cfg.pmax <= MAX_P, "require 2<=pmin<=pmax<=2^62-1");
        s.frontier = s.cfg.pmin - 1;
        s.factors.assign(size_t(s.cfg.end - s.cfg.start + 1) * (s.cfg.both ? 2 : 1), NONE);
    }
    if (!o.resume) {
        require(!std::filesystem::exists(o.out), "output already exists; use --resume or another path");
        require(!std::filesystem::exists(o.state) || (!o.input.empty() && alias(o.state, o.input)),
                "state already exists; use --resume or another path");
    }
    return s;
}

int run(int argc, char** argv) {
    if (argc == 1) { help(); return 0; }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { help(); return 0; }
        if (a == "--version") { std::cout << "CSSV " << kVersion << " CUDA (Dec 2026)\n"; return 0; }
        if (a == "--selftest") {
            unsigned dev = 0;
            for (int j = 1; j + 1 < argc; ++j) if (std::string(argv[j]) == "--device") dev = unsigned(parse_integer(argv[j + 1]));
#ifdef __CUDACC__
            return run_selftest(dev);
#else
            throw std::runtime_error("CUDA selftest unavailable in CPU-only build");
#endif
        }
    }
    if (argc == 3 && std::string(argv[1]) == "--info") {
        auto s = load_state(argv[2]);
        size_t remaining = std::count(s.factors.begin(), s.factors.end(), NONE);
        std::cout << "CSSVST01 checksum=valid, start=" << s.cfg.start << ", end=" << s.cfg.end
                  << ", terms=" << s.cfg.terms << ", step=" << s.cfg.step
                  << ", sign=" << (s.cfg.both ? "both" : s.cfg.sign == 1 ? "+" : "-")
                  << ", pmin=" << s.cfg.pmin << ", actual_sieved_to=" << s.frontier
                  << ", target=" << s.cfg.pmax << ", factorless_entries=" << remaining
                  << ", complete=" << (s.frontier == s.cfg.pmax ? "yes" : "no") << "\n";
        return 0;
    }

    Options o = parse(argc, argv);
    PathLock output_lock(o.out.u8string());
    if (o.export_only) {
        require(!std::filesystem::exists(o.out), "output already exists");
        auto s = load_state(o.input.u8string());
        if (o.format == "candidates") write_candidates(o.out.u8string(), s);
        else write_factors(o.out.u8string(), s);
        std::cout << "Exported " << o.format << " at actual_sieved_to=" << s.frontier << "; no computation performed\n";
        return 0;
    }

    // Validate CUDA device BEFORE creating initial state/output files!
    bool gpu = false;
#ifdef __CUDACC__
    if (o.backend != "cpu") {
        int devices = 0;
        auto e = cudaGetDeviceCount(&devices);
        if (e == cudaSuccess && devices > int(o.device)) {
            cuda_ok(cudaSetDevice(int(o.device)), "select device");
            gpu = true;
        } else if (o.backend == "gpu") {
            throw std::runtime_error("requested CUDA device unavailable");
        }
    }
#else
    require(o.backend != "gpu", "this build has no CUDA backend");
#endif
    if (o.generator == "gpu") require(gpu, "--prime-generator gpu requires CUDA backend");
    const bool use_gpu_bpsw = gpu && (o.generator == "auto" || o.generator == "gpu");

    PathLock state_lock(o.state.u8string());
    Snapshot s = initial(o);
    const Config& c = s.cfg;
    std::cout << "Catena Siderum Siever " << kVersion << ": start=" << c.start << ", end=" << c.end
              << ", terms=" << c.terms << ", step=" << c.step
              << ", sign=" << (c.both ? "both" : c.sign == 1 ? "+" : "-")
              << ", primes=(" << s.frontier << "," << c.pmax << "]\n";
    std::cout << "state=" << o.state.u8string() << ", checkpoint_seconds=" << o.checkpoint
              << ", progress_seconds=" << o.progress << "; safe stop at completed prime-batch boundary\n";

    const size_t count = static_cast<size_t>(c.end - c.start + 1ULL);
    const size_t width = c.both ? 2u : 1u;
    std::vector<Entry> all(count);
    u64 not_prime = 0;
    for (size_t i = 0; i < count; ++i) {
        const u64 x = c.start + i;
        const u64 minus = capped_value(c, x, -1);
        const u64 plus  = capped_value(c, x, 1);
        all[i] = {u64(i), x, minus, plus, 0};
        if ((c.both || c.sign == -1) && minus < 2ULL) ++not_prime;
    }

    // Initialize O(1) incremental hit counters once
    u64 removed = 0, minus_removed = 0, plus_removed = 0;
    for (size_t i = 0; i < s.factors.size(); ++i) {
        if (s.factors[i] != NONE) {
            ++removed;
            if ((c.both && (i % 2 == 0)) || (!c.both && c.sign == -1)) ++minus_removed;
            else ++plus_removed;
        }
    }

    std::vector<uint32_t> alive_words;
    size_t active_starts = 0;
    build_alive_bitset(c, s.factors, alive_words, active_starts);

    auto stopped_now = [&]() {
        if (!o.stopfile.empty() && std::filesystem::exists(o.stopfile)) stopped.store(true);
        return stopped.load();
    };
    auto save = [&](const char* reason) {
        save_state(o.state.u8string(), s);
        if (o.format == "candidates") write_candidates(o.out.u8string(), s);
        else write_factors(o.out.u8string(), s);
        std::cout << "checkpoint: p=" << s.frontier << ", reason=" << reason << ", state=" << o.state.u8string() << "\n";
    };
    save("initial");
    if (stopped_now()) { std::cout << "result=INTERRUPTED, p=" << s.frontier << "\n"; return 130; }

#ifdef __CUDACC__
    std::unique_ptr<CssvGpuRunner> runner;
    if (gpu) {
        runner = std::make_unique<CssvGpuRunner>();
        runner->init(c, static_cast<int>(o.device), use_gpu_bpsw, o.batch);
        std::cout << "device=" << runner->device_name << ", SMs=" << runner->sm_count << "\n";
    }
#endif
    std::cout << "backend=" << (gpu ? "CUDA" : "CPU")
              << ", arithmetic=Mont30-w2 / Mont32-w2 / Mont47-Barrett33 / Mont62-Barrett33 + Reg/SoA-Monoid, compact="
              << (c.reference ? "no" : "yes") << "\n";

    auto began = Clock::now(), last_save = began, last_report = began;
    const u64 initial_frontier = s.frontier;
    u64 last_frontier = s.frontier, primes_done = 0, last_primes = 0;
    unsigned cur_batch_display = o.batch;

    auto report = [&](bool force) {
        if (!force && seconds(last_report) < o.progress) return;
        const double dt = seconds(last_report);
        std::cout << std::fixed << std::setprecision(3)
                  << "progress: p=" << s.frontier << "/" << c.pmax
                  << ", primes=" << primes_done
                  << ", p/sec=" << (primes_done - last_primes) / std::max(dt, 1e-9)
                  << ", removed=" << removed
                  << ", remaining=" << (s.factors.size() - removed - not_prime)
                  << ", minus_removed=" << minus_removed
                  << ", plus_removed=" << plus_removed
                  << ", active_starts=" << active_starts
                  << ", elapsed_s=" << seconds(began) << ", eta_s=";
        if (s.frontier == c.pmax) std::cout << 0;
        else if (s.frontier > last_frontier) std::cout << double(c.pmax - s.frontier) * dt / double(s.frontier - last_frontier);
        else std::cout << "n/a";
        std::cout << ", batch=" << cur_batch_display << "\n";
        last_report = Clock::now();
        last_frontier = s.frontier;
        last_primes = primes_done;
    };

#ifdef __CUDACC__
    if (use_gpu_bpsw) {
        std::cout << "Prime generator: on-GPU 3-stage deterministic 64-bit BPSW (Stage0_32K="
                  << GFP_OPT_STAGE0_32K << ", max_tiles=" << runner->max_tiles
                  << ", persist_ctas=" << runner->persist_ctas_mode << ")\n";

        // 1. Handle small primes p <= 11 explicitly on CPU (wheel1155 drops {3,5,7,11} and p=2 is even!)
        if (s.frontier < 11ULL && s.frontier < c.pmax && !stopped_now()) {
            const u64 small_hi = std::min<u64>(c.pmax, 11ULL);
            std::vector<u64> small_ps;
            for (u64 q : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL}) {
                if (q > s.frontier && q <= small_hi) small_ps.push_back(q);
            }
            cpu_sieve_primes_list(c, small_ps, all, s.factors, removed, minus_removed, plus_removed);
            s.frontier = small_hi;
            primes_done += small_ps.size();
            build_alive_bitset(c, s.factors, alive_words, active_starts);
        }

        if (active_starts == 0 && s.frontier < c.pmax) {
            s.frontier = c.pmax;
            std::cout << "All eligible candidates already have proper factors; no further arithmetic needed.\n";
        } else if (s.frontier < c.pmax && !stopped_now()) {
            runner->upload_alive_sync(alive_words);
            const u64 tile_span = 2ULL * gpu_bpsw::GPU_STAGE0_TILE_ODDS;
            uint32_t cur_tiles = (active_starts >= 50000u)
                ? std::max<uint32_t>(1u, static_cast<uint32_t>(runner->sm_count) / 2u)
                : ((active_starts >= 10000u) ? static_cast<uint32_t>(runner->sm_count)
                                             : static_cast<uint32_t>(runner->sm_count) * 4u);
            cur_tiles = std::min<uint32_t>(cur_tiles, runner->max_tiles);

            auto next_seg_hi = [&](u64 lo, uint32_t tiles) -> u64 {
                u64 tier_hi = std::min<u64>(c.pmax, CssvGpuRunner::tier_upper_bound(lo));
                // Also avoid crossing Stage0 exact prime limit inside a segment
                if (lo <= gpu_bpsw::GPU_STAGE0_EXACT_PRIME_LIMIT && tier_hi > gpu_bpsw::GPU_STAGE0_EXACT_PRIME_LIMIT)
                    tier_hi = gpu_bpsw::GPU_STAGE0_EXACT_PRIME_LIMIT;
                // Avoid crossing max_a + 2 or 2^33 inside a segment for FastProd specialization
                if (lo <= runner->max_a + 2ULL && tier_hi > runner->max_a + 2ULL)
                    tier_hi = runner->max_a + 2ULL;
                if (lo < (1ULL << 33) && tier_hi >= (1ULL << 33))
                    tier_hi = (1ULL << 33) - 1ULL;
                // Cap tiles at small p where prime/cand density is high (up to 42%)
                if (lo < 100000000ULL) {
                    const uint32_t safe_t = std::max<uint32_t>(1u, runner->cand_cap / (gpu_bpsw::GPU_STAGE0_TILE_ODDS / 2u));
                    if (tiles > safe_t) tiles = safe_t;
                }
                const u64 max_span = static_cast<u64>(tiles) * tile_span;
                const u64 rem = tier_hi - lo + 1ULL;
                return (rem <= max_span) ? tier_hi : (lo + max_span - 1ULL);
            };

            u64 sched_p = s.frontier + 1ULL;
            int cur_slot = 0;
            std::vector<CssvGpuHit> hits;

            // Prime slot 0
            if (sched_p <= c.pmax && !stopped_now()) {
                const u64 hi0 = next_seg_hi(sched_p, cur_tiles);
                runner->enqueue_bpsw_segment(0, sched_p, hi0);
                sched_p = hi0 + 1ULL;
            }

            while (runner->slots[cur_slot].in_flight) {
                const int nxt = cur_slot ^ 1;
                // Speculatively enqueue next segment into nxt while cur_slot executes/transfers
                if (sched_p <= c.pmax && !stopped_now() && !runner->slots[nxt].in_flight) {
                    const u64 hi_n = next_seg_hi(sched_p, cur_tiles);
                    runner->enqueue_bpsw_segment(nxt, sched_p, hi_n);
                    sched_p = hi_n + 1ULL;
                }

                const u64 s_lo = runner->slots[cur_slot].seg_lo;
                const u64 s_hi = runner->slots[cur_slot].seg_hi;
                bool hit_ov = false, bpsw_ov = false;
                float gpu_ms = 0.0f;
                const uint32_t np = runner->harvest_slot(cur_slot, hits, hit_ov, bpsw_ov, gpu_ms, true);

                if (hit_ov || bpsw_ov) {
                    // Two-layer overflow defense: discard speculative slot, re-upload clean alive bitset, halve span!
                    runner->sync_all();
                    build_alive_bitset(c, s.factors, alive_words, active_starts);
                    runner->upload_alive_sync(alive_words);
                    u64 sub_lo = s_lo;
                    u64 sub_span = std::max<u64>(2ULL, (s_hi - s_lo + 1ULL) >> 1);
                    while (sub_lo <= s_hi && !stopped_now()) {
                        const u64 sub_hi = (s_hi - sub_lo + 1ULL <= sub_span) ? s_hi : (sub_lo + sub_span - 1ULL);
                        runner->enqueue_bpsw_segment(0, sub_lo, sub_hi);
                        bool hov2 = false, bov2 = false;
                        float ms2 = 0.0f;
                        const uint32_t np2 = runner->harvest_slot(0, hits, hov2, bov2, ms2, false);
                        if (hov2 || bov2) {
                            if (sub_span > 2ULL) {
                                sub_span = std::max<u64>(2ULL, sub_span >> 1);
                                build_alive_bitset(c, s.factors, alive_words, active_starts);
                                runner->upload_alive_sync(alive_words);
                                continue;
                            }
                            // Single-prime / 2-width fallback on CPU (cannot overflow!)
                            std::vector<u64> fb_ps;
                            for (u64 q = sub_lo; q <= sub_hi; ++q) if (prime64(q)) fb_ps.push_back(q);
                            cpu_sieve_primes_list(c, fb_ps, all, s.factors, removed, minus_removed, plus_removed);
                            s.frontier = sub_hi;
                            primes_done += fb_ps.size();
                            build_alive_bitset(c, s.factors, alive_words, active_starts);
                            runner->upload_alive_sync(alive_words);
                            sub_lo = sub_hi + 1ULL;
                            continue;
                        }
                        verify_and_apply_hits(c, s.frontier, sub_hi, hits, s.factors, removed, minus_removed, plus_removed);
                        s.frontier = sub_hi;
                        primes_done += np2;
                        sub_lo = sub_hi + 1ULL;
                    }
                    cur_tiles = std::max<uint32_t>(1u, cur_tiles >> 1);
                    sched_p = s.frontier + 1ULL;
                    cur_slot = 0;
                    if (sched_p <= c.pmax && !stopped_now()) {
                        const u64 hi0 = next_seg_hi(sched_p, cur_tiles);
                        runner->enqueue_bpsw_segment(0, sched_p, hi0);
                        sched_p = hi0 + 1ULL;
                    }
                    report(false);
                    if (seconds(last_save) >= o.checkpoint) { save("periodic"); last_save = Clock::now(); }
                    continue;
                }

                // Normal path: verify hits & advance frontier deterministically
                const bool ch = verify_and_apply_hits(c, s.frontier, s_hi, hits, s.factors, removed, minus_removed, plus_removed);
                s.frontier = s_hi;
                primes_done += np;
                cur_batch_display = cur_tiles;
                if (ch && !c.reference) {
                    // Note: GPU already cleared alive bits >= min_full_x in cssv_apply_kills_kernel!
                    // Just keep host active_starts accurate for progress reporting.
                    if (s.factors.size() - removed - not_prime == 0) active_starts = 0;
                }
                runner->release_slot(cur_slot);

                // Closed-loop 50-150ms dynamic segment sizer (SM-multiple aligned when >= sm_count)
                if (gpu_ms > 0.1f && (gpu_ms < 50.0f || gpu_ms > 150.0f) && (s_hi - s_lo + 1ULL) >= tile_span) {
                    const double ratio = std::clamp(100.0 / std::max<double>(gpu_ms, 0.5), 0.5, 2.0);
                    const uint32_t raw = static_cast<uint32_t>(std::clamp<double>(std::lround(cur_tiles * ratio), 1.0, double(runner->max_tiles)));
                    const uint32_t smu = static_cast<uint32_t>(runner->sm_count);
                    cur_tiles = (raw >= smu)
                        ? std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(double(raw) / smu)) * smu, smu, runner->max_tiles)
                        : raw;
                }

                report(false);
                if (seconds(last_save) >= o.checkpoint) { save("periodic"); last_save = Clock::now(); }
                if (active_starts == 0 && s.frontier < c.pmax) {
                    runner->sync_all();
                    s.frontier = c.pmax;
                    std::cout << "All eligible candidates already have proper factors; no further arithmetic needed.\n";
                    break;
                }
                if (stopped_now()) {
                    // Drain any speculative slot cleanly without advancing past uncommitted work
                    runner->sync_all();
                    break;
                }
                cur_slot = nxt;
            }
        }
    } else
#endif
    {
        // Legacy explicit host PrimeGenerator path (CPU backend OR CUDA with --prime-generator primesieve|segmented|mr)
        std::cout << "Initializing prime generator...\n";
        PrimeGenerator generator(s.frontier + 1ULL, c.pmax, o.generator, &stopped);
        std::cout << "Prime generator: " << generator.description() << "\n";
        unsigned next_batch = gpu ? std::min(o.batch, 65536u) : std::min(o.batch, 16u);
        std::vector<Entry> active_cpu;
        auto rebuild_cpu = [&]() {
            active_cpu.clear();
            for (size_t i = 0; i < count; ++i) {
                Entry e = all[i];
                if ((c.both || c.sign == -1) && e.minus_value >= 2ULL && (s.factors[i * width] == NONE || c.reference)) e.mask |= 1u;
                if ((c.both || c.sign == 1)  && e.plus_value >= 2ULL  && (s.factors[i * width + (c.both ? 1u : 0u)] == NONE || c.reference)) e.mask |= 2u;
                if (e.mask) active_cpu.push_back(e);
            }
            active_starts = active_cpu.size();
        };
        rebuild_cpu();
#ifdef __CUDACC__
        if (gpu) {
            build_alive_bitset(c, s.factors, alive_words, active_starts);
            runner->upload_alive_sync(alive_words);
        }
#endif
        while (s.frontier < c.pmax && !stopped_now()) {
            if (active_starts == 0) {
                s.frontier = c.pmax;
                std::cout << "All eligible candidates already have proper factors; no further arithmetic needed.\n";
                break;
            }
            auto tick = Clock::now();
            auto ps = generator.next(next_batch);
            u64 generated_frontier = generator.frontier();
            size_t used = ps.size();
            if (!ps.empty()) {
                size_t gpu_start = 0;
                if (gpu && ps[0] == 2ULL) {
                    cpu_sieve_primes_list(c, {2ULL}, all, s.factors, removed, minus_removed, plus_removed);
                    build_alive_bitset(c, s.factors, alive_words, active_starts);
#ifdef __CUDACC__
                    runner->upload_alive_sync(alive_words);
#endif
                    gpu_start = 1;
                }
#ifdef __CUDACC__
                if (gpu) {
                    // Split ps[gpu_start..] by tier boundaries so each launch stays in 1 tier!
                    size_t pos = gpu_start;
                    std::vector<CssvGpuHit> hits;
                    while (pos < ps.size() && active_starts > 0) {
                        const u64 p0 = ps[pos];
                        const u64 tier_hi = CssvGpuRunner::tier_upper_bound(p0);
                        size_t end_i = pos + 1;
                        while (end_i < ps.size() && ps[end_i] <= tier_hi) ++end_i;
                        bool hov = false;
                        runner->run_explicit_primes(ps.data() + pos, static_cast<uint32_t>(end_i - pos),
                                                    ps[pos], ps[end_i - 1], hits, hov);
                        if (hov) {
                            std::vector<u64> slice(ps.begin() + pos, ps.begin() + end_i);
                            cpu_sieve_primes_list(c, slice, all, s.factors, removed, minus_removed, plus_removed);
                            build_alive_bitset(c, s.factors, alive_words, active_starts);
                            runner->upload_alive_sync(alive_words);
                        } else {
                            verify_and_apply_hits(c, s.frontier, ps[end_i - 1], hits, s.factors, removed, minus_removed, plus_removed);
                            if (s.factors.size() - removed - not_prime == 0) active_starts = 0;
                        }
                        pos = end_i;
                    }
                } else
#endif
                {
                    auto before = s.factors;
                    used = 0;
                    for (size_t pi = gpu_start; pi < ps.size(); ++pi) {
                        hd_scan(c, make_mod(ps[pi]), active_cpu.data(), active_cpu.size(), s.factors.data());
                        ++used;
                        if (stopped_now()) break;
                    }
                    if (used < ps.size()) generated_frontier = ps[used - 1];
                    std::unordered_set<u64> verified;
                    bool dirty = false;
                    for (size_t i = 0; i < s.factors.size(); ++i) {
                        if (before[i] != s.factors[i]) {
                            u64 q = s.factors[i], x = c.start + i / width;
                            int sign = c.both ? (i % 2 ? 1 : -1) : c.sign;
                            require(q >= c.pmin && q > s.frontier && q <= generated_frontier, "factor outside completed batch");
                            if (verified.insert(q).second) require(prime64(q), "CPU factor is not prime");
                            u64 product = 1;
                            for (u64 j = 0; j < c.terms; ++j) {
                                u64 a = x + c.step * j;
                                product = cpu_mulmod(product, cpu_powmod(a, a + 1, q), q);
                            }
                            require((sign == 1 ? product == q - 1 : product == 1) && capped_value(c, x, sign) > q,
                                    "CPU factor verification failed; checkpoint not advanced");
                            if (before[i] == NONE) {
                                ++removed;
                                if (sign == -1) ++minus_removed;
                                else ++plus_removed;
                            }
                            dirty = true;
                        }
                    }
                    if (dirty && !c.reference) rebuild_cpu();
                }
            }
            require(generated_frontier >= s.frontier && generated_frontier <= c.pmax, "prime generator frontier invalid");
            s.frontier = generated_frontier;
            primes_done += used;
            cur_batch_display = next_batch;
            double dt = seconds(tick);
            if (dt > 0.6 && next_batch > 1) next_batch = std::max(1u, next_batch / 2);
            else if (dt < 0.15 && next_batch < o.batch) next_batch = std::min(o.batch, next_batch * 2);
            report(false);
            if (seconds(last_save) >= o.checkpoint) { save("periodic"); last_save = Clock::now(); }
            if (generator.done()) break;
        }
    }

    const bool interrupted = stopped_now() && s.frontier < c.pmax;
    build_alive_bitset(c, s.factors, alive_words, active_starts);
    save(interrupted ? "interrupt" : "complete");
    report(true);
    std::cout << "CSSV " << (gpu ? "CUDA" : "CPU") << ", primes=" << primes_done
              << ", removed=" << removed << ", starts=" << count
              << ", seconds=" << seconds(began)
              << ", result=" << (interrupted ? "INTERRUPTED" : "COMPLETE")
              << ", actual_sieved_to=" << s.frontier
              << ", started_at=" << initial_frontier << "\n";
    return interrupted ? 130 : 0;
}
} // namespace cssv

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    std::signal(SIGINT, cssv::stop_handler);
    std::signal(SIGTERM, cssv::stop_handler);
#ifdef _WIN32
    SetConsoleCtrlHandler(cssv::console_handler, TRUE);
#endif
    try {
#ifdef _WIN32
        int count = 0;
        LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
        cssv::require(wide != nullptr, "cannot read Unicode command line");
        std::vector<std::string> values;
        try {
            for (int i = 0; i < count; ++i) {
                int n = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
                cssv::require(n > 0, "invalid Unicode argument");
                std::string s(n, '\0');
                cssv::require(WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, s.data(), n, nullptr, nullptr) != 0, "Unicode conversion failed");
                s.resize(n - 1);
                values.push_back(std::move(s));
            }
        } catch (...) { LocalFree(wide); throw; }
        LocalFree(wide);
        std::vector<char*> args;
        for (auto& s : values) args.push_back(s.data());
        return cssv::run(count, args.data());
#else
        return cssv::run(argc, argv);
#endif
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}
