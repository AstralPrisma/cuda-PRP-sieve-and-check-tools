// SPDX-License-Identifier: GPL-2.0-or-later
// Catena Siderum Prime Search 2.0 CUDA by A.P. Dec 2026.
// Dual-Engine CUDA PRP Engine:
//   - Engine 1 (General): Balanced-Signed 2.5-Conv Montgomery NTT + Hybrid 3-Pass NTT + W=64 Device-Bit CUDA Graph
//   - Engine 2 (terms=2): Base-B 1.0-Conv 3-Prime Linear-Folding NTT (B^(x+1+d) === -c*x^d mod N, 5 kernels/bit!)
// 100% protocol & CSPS0001 checkpoint compatible with PrimeSeeker csps_engines.py.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include "fast_montgomery_core.cuh"
#include "catena_baseb_iface.hpp"
#include "sha256.hpp"
#ifdef CSPS_USE_GMP
#include "catena_host_gmp.hpp"
#endif
#include <boost/multiprecision/cpp_int.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#ifndef GFPPS_FUSED_RELAX
#define GFPPS_FUSED_RELAX 1
#endif
#if GFPPS_FUSED_RELAX != 0 && GFPPS_FUSED_RELAX != 1
#error GFPPS_FUSED_RELAX must be 0 or 1
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <io.h>
#pragma comment(lib, "Shell32.lib")
#else
#include <unistd.h>
#include <fcntl.h>
#endif

namespace gfpps {
using boost::multiprecision::cpp_int;
using fast_redc::ck;
inline void cuda_check(cudaError_t e, const char* m) { fast_redc::ck(e, m); }
constexpr char kVersion[] = "2.0.2";
constexpr uint32_t BITS = 15, BASE = 1u << BITS;
constexpr uint32_t MAX_LIMBS = 1u << 20;
std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free, "signal flag must be lock-free");
void signal_handler(int) { stop_requested.store(true, std::memory_order_relaxed); }
#ifdef _WIN32
BOOL WINAPI console_handler(DWORD kind) {
    if (kind == CTRL_C_EVENT || kind == CTRL_BREAK_EVENT) { signal_handler(0); return TRUE; }
    return FALSE;
}
#endif

std::vector<uint32_t> limbs(const cpp_int& x, size_t size) {
    if (x < 0) throw std::runtime_error("negative radix export");
    std::vector<uint32_t> v;
    if (x != 0) export_bits(x, std::back_inserter(v), BITS, false);
    while (!v.empty() && !v.back()) v.pop_back();
    if (v.size() > size) throw std::runtime_error("radix export overflow");
    v.resize(size, 0);
    return v;
}
cpp_int from_limbs(const std::vector<uint32_t>& v) {
    cpp_int x = 0;
    if (!v.empty()) import_bits(x, v.begin(), v.end(), BITS, false);
    return x;
}

uint64_t number(const std::string& s) {
    if (s.empty() || s[0] == '-' || s[0] == '+') throw std::runtime_error("invalid unsigned number: " + s);
    int base = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
    size_t start = base == 16 ? 2 : 0;
    if (start == s.size()) throw std::runtime_error("empty numeric literal");
    for (size_t i = start; i < s.size(); ++i)
        if (!(base == 16 ? std::isxdigit((unsigned char)s[i]) : std::isdigit((unsigned char)s[i])))
            throw std::runtime_error("invalid numeric literal: " + s);
    size_t end = 0;
    uint64_t v = std::stoull(s, &end, base);
    if (end != s.size()) throw std::runtime_error("invalid numeric tail");
    return v;
}

struct Expression {
    uint64_t k, n;
    char family;
    int c;
    std::string text() const {
        return "Catena(x=" + std::to_string(k) + ",terms=" + std::to_string(n) +
               ",step=" + std::to_string(int(family)) + ")" + (c == 1 ? "+1" : "-1");
    }
};

Expression parse(const std::string& text) {
    std::istringstream input(text);
    std::string x, m, d, s, extra;
    if (!std::getline(input, x, ':') || !std::getline(input, m, ':') || !std::getline(input, d, ':') ||
        !std::getline(input, s, ':') || std::getline(input, extra, ':'))
        throw std::runtime_error("expected x:terms:step:+ or x:terms:step:-");
    uint64_t start = number(x), count = number(m), step = number(d);
    if (!start || !count || count > 1000000 || (step != 1 && step != 2) || (s != "+" && s != "-"))
        throw std::runtime_error("requires start>=1, terms=1..1000000, step=1/2, sign=+/-");
    if (start == UINT64_MAX || count - 1 > (UINT64_MAX - 1 - start) / step)
        throw std::runtime_error("last base + 1 overflows uint64");
    return Expression{start, count, char(step), s == "+" ? 1 : -1};
}

// Fast MSB-first binary exponentiation: squarings use 19-bit lazy-Shoup NTT (sq=true), 1-bits use O(N) scalar *= uint64_t!
cpp_int pow_integer_msb(uint64_t a, uint64_t exponent) {
    if (exponent == 0 || a == 1) return cpp_int(1);
    int top = 63;
    while (top > 0 && ((exponent >> top) & 1ull) == 0ull) --top;
    cpp_int result = a;
    for (int bit = top - 1; bit >= 0; --bit) {
        if (stop_requested.load(std::memory_order_relaxed))
            throw std::runtime_error("interrupted during product construction");
        result = fast_redc::fast_mul_cpu(result, result);
        if ((exponent >> bit) & 1ull) result *= a;
    }
    return result;
}

inline unsigned ctz64_u(uint64_t v) {
    unsigned c = 0;
    while ((v & 1ull) == 0ull) { v >>= 1; ++c; }
    return c;
}

cpp_int catena_odd_tree_boost(const Expression& e, uint64_t lo, uint64_t hi, uint64_t& total_shift) {
    if (stop_requested.load(std::memory_order_relaxed))
        throw std::runtime_error("interrupted during product construction");
    if (hi - lo == 1) {
        const uint64_t a = e.k + uint64_t(e.family) * lo;
        const unsigned tz = ctz64_u(a);
        const uint64_t a_odd = a >> tz;
        total_shift += static_cast<uint64_t>(tz) * (a + 1ull);
        return pow_integer_msb(a_odd, a + 1ull);
    }
    const uint64_t mid = lo + (hi - lo) / 2;
    cpp_int L = catena_odd_tree_boost(e, lo, mid, total_shift);
    cpp_int R = catena_odd_tree_boost(e, mid, hi, total_shift);
    return fast_redc::fast_mul_cpu(L, R);
}

cpp_int modulus(const Expression& e) {
    constexpr uint64_t limit = uint64_t(MAX_LIMBS) * BITS - 16;
    uint64_t lower = 0;
    for (uint64_t i = 0; i < e.n; ++i) {
        uint64_t a = e.k + uint64_t(e.family) * i, bits = 0, t = a;
        while (t >>= 1) ++bits;
        if (bits && (a + 1) > (limit - lower) / bits) throw std::runtime_error("candidate exceeds supported bit limit");
        lower += (a + 1) * bits;
    }
#ifdef CSPS_USE_GMP
    return csps_host::construct_catena_gmp(e.k, e.n, uint64_t(e.family), e.c, uint64_t(MAX_LIMBS) * BITS, stop_requested);
#else
    uint64_t total_shift = 0;
    cpp_int prod = catena_odd_tree_boost(e, 0, e.n, total_shift);
    if (total_shift > 0) {
        if (boost::multiprecision::msb(prod) + 1 + total_shift > uint64_t(MAX_LIMBS) * BITS + 64)
            throw std::runtime_error("candidate exceeds supported bit limit");
        prod <<= static_cast<unsigned>(total_shift);
    }
    cpp_int n = prod + e.c;
    if (n < 2) throw std::runtime_error("candidate must be at least 2");
    if (boost::multiprecision::msb(n) + 9 > MAX_LIMBS * BITS)
        throw std::runtime_error("candidate exceeds supported bit limit");
    return n;
#endif
}

// Unified dual-engine wrapper: auto-selects Base-B 1.0-Conv for terms==2 (16 <= x <= 250000), or 2.5-Conv Montgomery!
class CatenaGpuEngine {
    std::unique_ptr<fast_redc::FastMontgomeryEngine> mont_;
    std::unique_ptr<catena_baseb::IBaseBEngine> baseb_;
public:
    CatenaGpuEngine(const Expression& e, const cpp_int& n, uint32_t witness, bool use_graphs, int force_engine = 0) {
        // force_engine: 0=auto, 1=force mont, 2=force baseb
        bool want_baseb = (force_engine != 1) && catena_baseb::baseb_supports(e.k, e.n, int(e.family), witness);
        if (force_engine == 0) {
            if (const char* env_e = std::getenv("CSPS_ENGINE")) {
                std::string s(env_e);
                if (s == "mont" || s == "2.5conv") want_baseb = false;
                else if (s == "baseb" || s == "1.0conv") want_baseb = catena_baseb::baseb_supports(e.k, e.n, int(e.family), witness);
            }
        }
        if (want_baseb) {
            baseb_ = catena_baseb::create_baseb_engine(e.k, int(e.family), e.c, n, witness, use_graphs, BITS);
        } else {
            mont_ = std::make_unique<fast_redc::FastMontgomeryEngine>(n, witness, use_graphs, BITS, &stop_requested);
        }
    }
    bool is_baseb() const { return baseb_ != nullptr; }
    int size() const { return baseb_ ? baseb_->size() : mont_->size(); }
    const cpp_int& r() const { return baseb_ ? baseb_->r() : mont_->r(); }
    uint32_t pace_bits() const { return baseb_ ? baseb_->pace_bits() : mont_->pace_bits(); }
    void set(const std::vector<uint32_t>& v) {
        if (v.size() != static_cast<size_t>(size())) throw std::runtime_error("state limb count mismatch");
        if (baseb_) baseb_->set_ext_mont(from_limbs(v));
        else        mont_->set_canonical(from_limbs(v));
    }
    bool prepare_win64(const std::vector<uint64_t>& exp_msb, uint32_t start_bit) {
        return baseb_ ? baseb_->prepare_win64(exp_msb, start_bit) : mont_->prepare_win64(exp_msb, start_bit);
    }
    void set_win64_cursor(uint32_t bit_pos) {
        if (baseb_) baseb_->set_win64_cursor(bit_pos);
        else        mont_->set_win64_cursor(bit_pos);
    }
    bool step_win64() { return baseb_ ? baseb_->step_win64() : mont_->step_win64(); }
    bool step64(bool multiply) { return baseb_ ? false : mont_->step64(multiply); }
    void step(bool multiply) { if (baseb_) baseb_->step(multiply); else mont_->step(multiply); }
    void pace() { if (baseb_) baseb_->pace(); else mont_->pace(); }
    void check() { if (baseb_) baseb_->check(); else mont_->check(); }
    std::vector<uint32_t> get() { return limbs(baseb_ ? baseb_->get_ext_mont() : mont_->get_ext_mont(), static_cast<size_t>(size())); }
    cpp_int decode() { return baseb_ ? baseb_->decode() : mont_->decode(); }
};

std::array<uint8_t, 32> digest(const std::vector<uint8_t>& data) {
    CheckpointSha256 h; h.update(data.data(), data.size()); return h.final();
}
std::array<uint8_t, 32> modulus_hash(const cpp_int& n) {
    std::vector<uint8_t> bytes; export_bits(n, std::back_inserter(bytes), 8, false); return digest(bytes);
}
void append64(std::vector<uint8_t>& out, uint64_t x) { for (int j = 0; j < 8; ++j) out.push_back(uint8_t(x >> (j * 8))); }
std::vector<uint8_t> checkpoint_data(const Expression& e, uint32_t witness, const cpp_int& n,
                                     const std::array<uint8_t, 32>& nh,
                                     uint64_t bits, uint64_t done, const std::vector<uint32_t>& v) {
    std::vector<uint8_t> out = {'C', 'S', 'P', 'S', '0', '0', '0', '1'};
    for (uint64_t x : {uint64_t(1), uint64_t(e.family), e.k, e.n, uint64_t(e.c + 1), uint64_t(witness), uint64_t(v.size()),
                       uint64_t(boost::multiprecision::msb(n) + 1), bits, done}) append64(out, x);
    out.insert(out.end(), nh.begin(), nh.end());
    for (uint32_t x : v) for (int j = 0; j < 4; ++j) out.push_back(uint8_t(x >> (j * 8)));
    auto hash = digest(out);
    out.insert(out.end(), hash.begin(), hash.end());
    return out;
}
void atomic_write(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
    auto temp = path;
#ifdef _WIN32
    temp += ".tmp." + std::to_string(GetCurrentProcessId());
    FILE* f = _wfopen(temp.c_str(), L"wb");
#else
    temp += ".tmp." + std::to_string(getpid());
    FILE* f = std::fopen(temp.c_str(), "wb");
#endif
    if (!f) throw std::runtime_error("cannot create checkpoint temporary file");
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size() && std::fflush(f) == 0;
#ifdef _WIN32
    if (ok) ok = _commit(_fileno(f)) == 0;
#else
    if (ok) ok = fsync(fileno(f)) == 0;
#endif
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint write/flush failed; previous checkpoint kept");
    }
#ifdef _WIN32
    bool moved = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { moved = true; break; }
        Sleep(static_cast<DWORD>(5 + attempt * 10));
    }
    if (!moved) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint replace failed; previous checkpoint kept");
    }
#else
    if (std::rename(temp.c_str(), path.c_str()) != 0) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint replace failed");
    }
    auto parent = path.parent_path(); if (parent.empty()) parent = ".";
    int fd = open(parent.c_str(), O_RDONLY | O_DIRECTORY); if (fd >= 0) { fsync(fd); close(fd); }
#endif
}
std::pair<uint64_t, std::vector<uint32_t>> read_checkpoint(const std::filesystem::path& path,
        const Expression& e, uint32_t witness, const cpp_int& n, const std::array<uint8_t, 32>& nh,
        uint64_t bits, int m, const cpp_int& r) {
    uint64_t size = std::filesystem::file_size(path);
    if (size != 152 + uint64_t(m) * 4 || m < 1 || m > int(MAX_LIMBS)) throw std::runtime_error("checkpoint length/limb mismatch");
    std::ifstream input(path, std::ios::binary);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) throw std::runtime_error("checkpoint read failed");
    std::array<uint8_t, 32> saved{};
    std::copy(bytes.end() - 32, bytes.end(), saved.begin());
    bytes.resize(bytes.size() - 32);
    if (digest(bytes) != saved) throw std::runtime_error("checkpoint SHA-256 mismatch");
    if (std::memcmp(bytes.data(), "CSPS0001", 8) != 0) throw std::runtime_error("not a Catena Siderum checkpoint");
    size_t pos = 8;
    auto take64 = [&]() { uint64_t x = 0; for (int j = 0; j < 8; ++j) x |= uint64_t(bytes[pos++]) << (8 * j); return x; };
    for (uint64_t want : {uint64_t(1), uint64_t(e.family), e.k, e.n, uint64_t(e.c + 1), uint64_t(witness), uint64_t(m),
                          uint64_t(boost::multiprecision::msb(n) + 1), bits})
        if (take64() != want) throw std::runtime_error("checkpoint parameters do not match");
    uint64_t done = take64();
    if (done > bits) throw std::runtime_error("checkpoint progress out of range");
    if (!std::equal(nh.begin(), nh.end(), bytes.begin() + pos)) throw std::runtime_error("checkpoint modulus mismatch");
    pos += 32;
    std::vector<uint32_t> v(m);
    for (auto& x : v) { x = 0; for (int j = 0; j < 4; ++j) x |= uint32_t(bytes[pos++]) << (j * 8); if (x >= BASE) throw std::runtime_error("checkpoint digit out of range"); }
    cpp_int value = from_limbs(v);
    if (value >= n || (done == 0 && value != r % n)) throw std::runtime_error("checkpoint residue not canonical/initial");
    return {done, std::move(v)};
}

// Pack exponent bits in MSB-first order so bit_idx = 0..bits-1 directly maps to bit (bits-1-bit_idx) of exponent!
static std::vector<uint64_t> pack_exp_msb_words(const cpp_int& exponent, uint64_t bits) {
    std::vector<uint64_t> lsb_words;
    export_bits(exponent, std::back_inserter(lsb_words), 64, false);
    const size_t nwords = static_cast<size_t>((bits + 63ull) >> 6);
    std::vector<uint64_t> msb_words(nwords, 0ull);
    for (uint64_t idx = 0; idx < bits; ++idx) {
        const uint64_t pos = bits - 1ull - idx;
        const size_t sw = static_cast<size_t>(pos >> 6);
        if (sw < lsb_words.size() && ((lsb_words[sw] >> (pos & 63u)) & 1ull)) {
            msb_words[static_cast<size_t>(idx >> 6)] |= (1ull << (idx & 63u));
        }
    }
    return msb_words;
}

void display_banner() {
    std::cout << "Catena Siderum Prime Search " << kVersion << " CUDA by A.P. Dec 2026\n";
}

int run_selftest() {
    struct Case { const char* expr; uint32_t witness; bool want_prp; };
    const Case cases[] = {
        {"1:2:1:-", 2, true},     // 7 (prime)
        {"1:2:1:+", 2, false},    // 9 (composite)
        {"1:3:1:-", 2, true},     // 647 (prime)
        {"6:4:1:+", 2, true},     // known Catena PRP!
        {"16:2:1:+", 2, false},   // exercises Base-B 1.0-Conv small d=1, c=+1
        {"16:2:1:-", 3, false},   // exercises Base-B 1.0-Conv small d=1, c=-1, witness=3
        {"18:2:2:+", 2, false},   // exercises Base-B 1.0-Conv step=2, c=+1
        {"18:2:2:-", 255, false}, // exercises Base-B 1.0-Conv step=2, c=-1, witness=255
        {"32:2:1:+", 2, false},   // exercises Base-B + Mont cross-check
        {"64:2:2:-", 2, false},   // exercises Base-B step=2
        {"100:2:1:+", 2, false},  // ~1340 bits: exercises win64 graph on BOTH engines!
        {"100:2:2:-", 3, false},  // ~1360 bits: d=2, c=-1, witness=3
        {"20:10:1:+", 2, false},  // multi-terms (Mont 2.5-Conv)
        {"20:10:2:-", 5, false},  // multi-terms step=2 (even x -> odd N)
    };
    size_t checks = 0;
    for (const auto& tc : cases) {
        Expression e = parse(tc.expr);
        cpp_int n = modulus(e), exponent = n - 1;
        uint64_t bits = boost::multiprecision::msb(exponent) + 1;
        cpp_int exp_v = boost::multiprecision::powm(cpp_int(tc.witness), exponent, n);
        if ((exp_v == 1) != tc.want_prp) throw std::runtime_error(std::string("selftest expected verdict wrong on ") + tc.expr);
        auto exp_msb = pack_exp_msb_words(exponent, bits);

        auto run_eng = [&](int force_eng, const char* tag) -> cpp_int {
            CatenaGpuEngine eng(e, n, tc.witness, true, force_eng);
            const bool have_w64 = eng.prepare_win64(exp_msb, 0u);
            uint64_t done = 0;
            while (done < bits) {
                if (have_w64 && (bits - done) >= 64ull) {
                    eng.step_win64();
                    done += 64ull;
                } else {
                    const bool b = ((exp_msb[done >> 6] >> (done & 63u)) & 1ull) != 0ull;
                    eng.step(b);
                    ++done;
                }
            }
            cpp_int res = eng.decode();
            if (res != exp_v) throw std::runtime_error(std::string("CSPS selftest residue mismatch (") + tag + ") on " + tc.expr);
            return res;
        };

        // Always test Engine 1 (Mont 2.5-Conv)
        run_eng(1, "mont");
        ++checks;

        // Test Engine 2 (Base-B 1.0-Conv) AND cross-engine CSPS0001 checkpoint roundtrip whenever supported!
        if (catena_baseb::baseb_supports(e.k, e.n, int(e.family))) {
            run_eng(2, "baseb");
            ++checks;
            // Cross-engine checkpoint roundtrip: half on Mont -> CSPS0001 15-bit limbs -> resume on Base-B, and vice-versa!
            const uint64_t half = bits / 2;
            {
                CatenaGpuEngine g1(e, n, tc.witness, true, 1);
                for (uint64_t d = 0; d < half; ++d) g1.step(((exp_msb[d >> 6] >> (d & 63u)) & 1ull) != 0ull);
                auto ckpt_digits = g1.get();
                CatenaGpuEngine g2(e, n, tc.witness, true, 2);
                g2.set(ckpt_digits);
                const bool w64 = g2.prepare_win64(exp_msb, static_cast<uint32_t>(half));
                uint64_t d = half;
                while (d < bits) {
                    if (w64 && (bits - d) >= 64ull) { g2.step_win64(); d += 64ull; }
                    else { g2.step(((exp_msb[d >> 6] >> (d & 63u)) & 1ull) != 0ull); ++d; }
                }
                if (g2.decode() != exp_v) throw std::runtime_error(std::string("CSPS cross-ckpt Mont->BaseB mismatch on ") + tc.expr);
                ++checks;
            }
            {
                CatenaGpuEngine g1(e, n, tc.witness, true, 2);
                for (uint64_t d = 0; d < half; ++d) g1.step(((exp_msb[d >> 6] >> (d & 63u)) & 1ull) != 0ull);
                auto ckpt_digits = g1.get();
                CatenaGpuEngine g2(e, n, tc.witness, true, 1);
                g2.set(ckpt_digits);
                const bool w64 = g2.prepare_win64(exp_msb, static_cast<uint32_t>(half));
                uint64_t d = half;
                while (d < bits) {
                    if (w64 && (bits - d) >= 64ull) { g2.step_win64(); d += 64ull; }
                    else { g2.step(((exp_msb[d >> 6] >> (d & 63u)) & 1ull) != 0ull); ++d; }
                }
                if (g2.decode() != exp_v) throw std::runtime_error(std::string("CSPS cross-ckpt BaseB->Mont mismatch on ") + tc.expr);
                ++checks;
            }
        }
    }

    // Large multi-pass prefix checks (Base-B vs Mont vs exact powm on 2000:2:1:+, 5000:2:2:-, 1000:32:1:+)!
    for (const char* big_expr : {"2000:2:1:+", "5000:2:2:-", "1000:32:1:+"}) {
        Expression e = parse(big_expr);
        cpp_int n = modulus(e), exponent = n - 1;
        uint64_t bits = boost::multiprecision::msb(exponent) + 1;
        constexpr uint64_t prefix_bits = 140; // tests 2x win64 + 12 remainder!
        auto exp_msb = pack_exp_msb_words(exponent, bits);
        cpp_int exp_v = boost::multiprecision::powm(cpp_int(2), exponent >> static_cast<unsigned>(bits - prefix_bits), n);
        for (int fe : {1, 2}) {
            if (fe == 2 && !catena_baseb::baseb_supports(e.k, e.n, int(e.family))) continue;
            CatenaGpuEngine eng(e, n, 2, true, fe);
            const bool w64 = eng.prepare_win64(exp_msb, 0u);
            uint64_t d = 0;
            while (d < prefix_bits) {
                if (w64 && (prefix_bits - d) >= 64ull) { eng.step_win64(); d += 64ull; }
                else { eng.step(((exp_msb[d >> 6] >> (d & 63u)) & 1ull) != 0ull); ++d; }
            }
            if (eng.decode() != exp_v)
                throw std::runtime_error(std::string("CSPS big prefix mismatch (eng=") + std::to_string(fe) + ") on " + big_expr);
            ++checks;
        }
    }

    std::cout << "CSPS_SELFTEST_PASS checks=" << checks
              << " (Base-B 1.0-Conv 3-prime + Mont 2.5-Conv Signed/Unsigned + W64 Graph + cross-engine CSPS0001 roundtrip)\n";
    return 0;
}

int run(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--capabilities") {
        std::cout << "{\"program\":\"CSPS\",\"version\":\"" << kVersion
                  << "\",\"features\":[\"layout-cache-v2\",\"baseb-1conv-v1\"],\"checkpoints\":[\"CSPS0001\"]}\n";
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << "CSPS " << kVersion << " CUDA (Dec 2026)\n";
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }

    std::string expression, checkpoint, stop_file, start, terms, step, sign;
    uint32_t witness = 2;
    uint64_t max_bits = 0, every = 100000, progress = 100000;
    bool resume = false, verify = false, graphs = true, print_residue = false, help = false, interval_given = false;
    bool construct_only = false, print_value = false;
    int blocks = 256;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { if (++i >= argc) throw std::runtime_error("missing value for " + arg); return argv[i]; };
        if (arg == "--check") expression = next();
        else if (arg == "--start") start = next();
        else if (arg == "--terms") terms = next();
        else if (arg == "--step" || arg == "--mode") step = next();
        else if (arg == "--sign") sign = next();
        else if (arg == "--witness") { uint64_t v = number(next()); if (v < 2 || v > 255) throw std::runtime_error("witness must be 2..255"); witness = uint32_t(v); }
        else if (arg == "--max-bits") max_bits = number(next());
        else if (arg == "--checkpoint") checkpoint = next();
        else if (arg == "--stop-file") stop_file = next();
        else if (arg == "--checkpoint-every-bits") { every = number(next()); interval_given = true; }
        else if (arg == "--progress-every-bits") { progress = number(next()); if (!progress) throw std::runtime_error("progress interval must be positive"); }
        else if (arg == "--resume-checkpoint") resume = true;
        else if (arg == "--verify-cpp-int") verify = true;
        else if (arg == "--no-graphs") graphs = false;
        else if (arg == "--print-residue") print_residue = true;
        else if (arg == "--construct-only") construct_only = true;
        else if (arg == "--print-value") print_value = true;
        else if (arg == "--force-ntt-blocks") { uint64_t v = number(next()); if (v < 1 || v > 4096) throw std::runtime_error("blocks must be 1..4096"); blocks = int(v); (void)blocks; }
        else if (arg == "--version") { std::cout << "CSPS " << kVersion << " CUDA (Dec 2026)\n"; return 0; }
        else if (arg == "--selftest") return run_selftest();
        else if (arg == "-h" || arg == "--help") help = true;
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (!start.empty() || !terms.empty() || !step.empty() || !sign.empty()) {
        if (!expression.empty()) throw std::runtime_error("do not mix --check with the four parameter options");
        if (start.empty() || terms.empty() || step.empty() || sign.empty()) throw std::runtime_error("all four parameters are required");
        expression = start + ":" + terms + ":" + step + ":" + sign;
    }
    if (help || expression.empty()) {
        display_banner();
        std::cout << "CSPS --step 1|2 --sign +|- --start X --terms M [options]\n"
                  << "N = product((X+step*i)^(X+step*i+1), i=0..M-1) +/- 1.\n"
                  << "Options: --witness 2..255 (default 2), --max-bits N (0=full),\n"
                  << " --checkpoint FILE --checkpoint-every-bits N --resume-checkpoint --stop-file FILE,\n"
                  << " --progress-every-bits N (default 100000) --force-ntt-blocks N --no-graphs,\n"
                  << " --verify-cpp-int (explicit, <=8192-bit N), --print-residue, --selftest, --version.\n"
                  << "Env: CSPS_ENGINE=auto|baseb|mont; PRIMESEEKER_LAYOUT_CACHE=<file|dir>; PRIMESEEKER_LAYOUT_MODE=serial|mps\n"
                  << "Fermat PRP only, not a primality proof. Independently verify important results.\n";
        return 0;
    }
    if (resume && checkpoint.empty()) throw std::runtime_error("resume requires --checkpoint");
    if (interval_given && checkpoint.empty()) throw std::runtime_error("checkpoint interval requires --checkpoint");
    if (checkpoint.empty()) std::cout << "checkpoint: disabled; use --checkpoint FILE to enable save/resume\n";
    else std::cout << "checkpoint: enabled, periodic_bits=" << every << ", file=" << checkpoint << "\n";

    auto started = std::chrono::steady_clock::now();
    Expression e = parse(expression);
    std::cout << "CSPS " << kVersion << ": N=" << e.text() << ", witness=" << witness << "; constructing modulus\n";
    cpp_int n = modulus(e), exponent = n - 1;
    uint64_t bits = boost::multiprecision::msb(exponent) + 1;
    unsigned nbits = boost::multiprecision::msb(n) + 1;
    const unsigned log_shift = nbits > 53 ? nbits - 53 : 0;
    const double top = static_cast<double>(n >> log_shift);
    const uint64_t decimal_estimate = static_cast<uint64_t>(std::floor(std::log10(top) + log_shift * std::log10(2.0))) + 1;
    std::cout << "modulus: bits=" << nbits << ", digits_estimate=" << decimal_estimate
              << ", construction_seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << "\n";
    if (construct_only) {
        if (print_value) {
            if (nbits > 8192) throw std::runtime_error("print-value capped at 8192 bits");
            std::cout << "value=" << n << "\n";
        }
        return 0;
    }
    if (print_value) throw std::runtime_error("print-value requires --construct-only");
    if (verify && nbits > 8192) throw std::runtime_error("explicit cpp_int verification capped at 8192 bits");
    if (n == 2) { std::cout << "csps-check: N=" << e.text() << ", result=PRP, reason=trivial-prime-2\n"; return 0; }
    if ((n & 1) == 0) { std::cout << "csps-check: N=" << e.text() << ", result=COMPOSITE, factor=2\n"; return 0; }
    uint32_t g = std::gcd(witness, static_cast<uint32_t>(n % witness));
    if (g > 1) {
        if (n == g) throw std::runtime_error("invalid witness: divisible by candidate");
        std::cout << "csps-check: N=" << e.text() << ", result=COMPOSITE, factor=" << g << "\n";
        return 0;
    }
    if (print_residue && nbits > 8192) throw std::runtime_error("print-residue capped at 8192 bits");

    uint64_t done = 0;
    const auto path = std::filesystem::u8path(checkpoint);
    const auto stop_path = stop_file.empty() ? std::filesystem::path() : std::filesystem::u8path(stop_file);
    std::array<uint8_t, 32> cached_nh{};
    if (!checkpoint.empty()) cached_nh = modulus_hash(n);
    std::vector<uint32_t> saved_digits;
    if (resume) {
        const unsigned needed = (witness == 2u) ? (nbits + 1) : (boost::multiprecision::msb(n * witness) + 1);
        const int m = int((needed + BITS - 1) / BITS);
        const cpp_int r = cpp_int(1) << (BITS * m);
        auto saved = read_checkpoint(path, e, witness, n, cached_nh, bits, m, r);
        done = saved.first;
        saved_digits = std::move(saved.second);
    } else if (!checkpoint.empty() && std::filesystem::exists(path)) {
        throw std::runtime_error("checkpoint exists; use --resume-checkpoint or another path");
    }

    CatenaGpuEngine gpu(e, n, witness, graphs, 0);
    if (resume) {
        gpu.set(saved_digits);
        std::cout << "checkpoint: resumed, processed_bits=" << done << "/" << bits << "\n";
    }
    auto save = [&](const char* reason) {
        if (!checkpoint.empty()) {
            auto digits = gpu.get();
            if (from_limbs(digits) >= n) throw std::runtime_error("refusing noncanonical checkpoint");
            atomic_write(path, checkpoint_data(e, witness, n, cached_nh, bits, done, digits));
            std::cout << "checkpoint: saved, processed_bits=" << done << ", reason=" << reason << "\n";
        }
    };
    if (!resume) save("initial");

    uint64_t start_done = done;
    uint64_t limit = max_bits ? std::min(bits, done + std::min(max_bits, bits - done)) : bits;
    uint64_t last_saved = done, last_progress = done;
    const uint64_t pace_step = std::max<uint64_t>(64, gpu.pace_bits());
    uint64_t next_pace = done + pace_step;

    auto exp_msb = pack_exp_msb_words(exponent, bits);
    const bool have_w64 = (bits >= 128ull && done <= UINT32_MAX && limit <= UINT32_MAX)
                        ? gpu.prepare_win64(exp_msb, static_cast<uint32_t>(done)) : false;
    bool cursor_dirty = false;

    auto check_stop_file = [&]() -> bool {
        if (stop_file.empty()) return false;
        std::error_code ec;
        return std::filesystem::exists(stop_path, ec);
    };

    auto exp_started = std::chrono::steady_clock::now();
    while (done < limit && !stop_requested.load(std::memory_order_relaxed)) {
        const uint64_t rem_to_limit = limit - done;
        const uint64_t next_prog_at = (progress > UINT64_MAX - last_progress) ? UINT64_MAX : (last_progress + progress);
        const uint64_t next_ckpt_at = (!checkpoint.empty() && every)
            ? ((every > UINT64_MAX - last_saved) ? UINT64_MAX : (last_saved + every)) : UINT64_MAX;
        bool advanced64 = false;
        if (have_w64 && rem_to_limit >= 64ull && done + 64ull <= next_pace &&
            done + 64ull <= next_prog_at && done + 64ull <= next_ckpt_at) {
            if (cursor_dirty) {
                gpu.set_win64_cursor(static_cast<uint32_t>(done));
                cursor_dirty = false;
            }
            if (gpu.step_win64()) {
                done += 64ull;
                advanced64 = true;
            }
        }
        if (!advanced64) {
            const bool bit = ((exp_msb[done >> 6] >> (done & 63u)) & 1ull) != 0ull;
            gpu.step(bit);
            ++done;
            cursor_dirty = true;
        }

        const bool report_due = (done - last_progress >= progress);
        const bool checkpoint_due = !checkpoint.empty() && every && (done - last_saved >= every);
        if (done == limit || report_due || checkpoint_due) {
            gpu.check();
            if (checkpoint_due) { save("periodic"); last_saved = done; }
            if (report_due || done == limit) {
                double seconds = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - exp_started).count());
                double eta = done > start_done ? seconds * (bits - done) / (done - start_done) : 0.0;
                std::cout << "progress: " << std::fixed << std::setprecision(2) << 100.0 * done / bits
                          << "%, bits=" << done << "/" << bits
                          << ", elapsed_s=" << seconds << ", eta_s=" << eta << "\n";
                last_progress = done;
            }
            next_pace = done + pace_step;
        } else if (done >= next_pace) {
            gpu.pace();
            next_pace = done + pace_step;
            if (check_stop_file()) { stop_requested.store(true, std::memory_order_relaxed); break; }
        }
    }

    gpu.check();
    const bool interrupted = stop_requested.load() && (done < limit);
    if (done != last_saved) {
        save(interrupted ? "interrupt" : done == bits ? "complete" : "partial");
        last_saved = done;
    }
    double elapsed = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - exp_started).count());
    cpp_int residue = gpu.decode();
    if (verify) {
        cpp_int prefix = exponent >> (bits - done);
        cpp_int expected = boost::multiprecision::powm(cpp_int(witness), prefix, n);
        if (residue != expected) throw std::runtime_error("independent cpp_int residue mismatch");
    }
    auto checksum0 = static_cast<uint32_t>(residue % 1000000007), checksum1 = static_cast<uint32_t>(residue % 1000000009);
    const double total_sec = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    std::cout << "csps-check: N=" << e.text() << ", witness=" << witness << ", processed_bits=" << done << "/" << bits
              << ", exponentiation_seconds=" << std::setprecision(6) << elapsed
              << ", total_seconds=" << total_sec
              << ", checksum=" << checksum0 << ":" << checksum1
              << ", verification=" << (verify ? "cpp_int-match" : "not-requested")
              << ", result=" << (interrupted ? "INTERRUPTED" : done < bits ? "PARTIAL" : residue == 1 ? "PRP" : "COMPOSITE") << "\n";
    if (print_residue) std::cout << "residue=" << residue << "\n";
    return interrupted ? 130 : 0;
}
} // namespace gfpps
#include "console_utf8.hpp"

int main(int argc, char** argv) {
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf); std::cerr.setf(std::ios::unitbuf);
    std::signal(SIGINT, gfpps::signal_handler); std::signal(SIGTERM, gfpps::signal_handler);
#ifdef _WIN32
    SetConsoleCtrlHandler(gfpps::console_handler, TRUE);
#endif
    try {
#ifdef _WIN32
        int count = 0; LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
        if (!wide) throw std::runtime_error("cannot read Unicode command line");
        std::vector<std::string> utf8;
        try {
            for (int i = 0; i < count; ++i) {
                int length = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
                if (length < 1) throw std::runtime_error("invalid Unicode argument");
                std::string arg(static_cast<size_t>(length), '\0');
                if (!WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, arg.data(), length, nullptr, nullptr))
                    throw std::runtime_error("argument conversion failed");
                arg.resize(static_cast<size_t>(length) - 1); utf8.push_back(std::move(arg));
            }
        } catch (...) { LocalFree(wide); throw; }
        LocalFree(wide);
        std::vector<char*> args;
        for (auto& arg : utf8) args.push_back(arg.data());
        return gfpps::run(count, args.data());
#else
        return gfpps::run(argc, argv);
#endif
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return gfpps::stop_requested.load() ? 130 : 1;
    }
}
