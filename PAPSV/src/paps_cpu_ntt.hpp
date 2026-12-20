// SPDX-License-Identifier: GPL-2.0-or-later
// PAPS — CPU-Only Fast 19-bit Lazy-Shoup 2-Prime NTT Multiply, Strict GLIBC<=2.34 Parsers, and Crash-Safe Atomic I/O
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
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

namespace paps_io {

inline std::filesystem::path utf8_path(const std::string& s) {
    return std::filesystem::u8path(s);
}

// Strict, locale-free, GLIBC<=2.34-safe integer parsers (avoids __isoc23_strtoul@GLIBC_2.38!)
inline bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;
    uint64_t v = 0;
    const char* beg = s.data();
    const char* end = beg + s.size();
    const auto rc = std::from_chars(beg, end, v, 10);
    if (rc.ec != std::errc{} || rc.ptr != end) return false;
    out = v;
    return true;
}

inline bool parse_u32_strict(const std::string& s, uint32_t& out) {
    uint64_t v = 0;
    if (!parse_u64_strict(s, v) || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool parse_i32_strict(const std::string& s, int& out) {
    if (s.empty()) return false;
    int v = 0;
    const char* beg = s.data();
    const char* end = beg + s.size();
    const auto rc = std::from_chars(beg, end, v, 10);
    if (rc.ec != std::errc{} || rc.ptr != end) return false;
    out = v;
    return true;
}

inline bool parse_double_strict(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno == ERANGE || end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// Crash-safe atomic file write:
//   Windows: CreateFileW + WriteFile + FlushFileBuffers + CloseHandle + MoveFileExW (8 jittered retries)
//   POSIX:   open + EINTR-safe write loop + fsync + close + rename + parent-dir fsync
inline bool write_file_atomic(const std::string& path_str, const uint8_t* data, size_t size, std::string* err = nullptr) {
    try {
        const std::filesystem::path dst = utf8_path(path_str);
        std::error_code ec;
        if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
        const uint64_t stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
        const uint64_t tid_h = static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        const std::string tmp_str = path_str + ".tmp." + std::to_string(pid) + "." +
                                    std::to_string(tid_h & 0xFFFFu) + "." + std::to_string(stamp);
        const std::filesystem::path tmp = utf8_path(tmp_str);
#ifdef _WIN32
        const std::wstring wtmp = tmp.wstring();
        const std::wstring wdst = dst.wstring();
        HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) { if (err) *err = "CreateFileW temp failed"; return false; }
        size_t off = 0;
        while (off < size) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(size - off, 64u << 20));
            DWORD nw = 0;
            if (!WriteFile(h, data + off, chunk, &nw, nullptr) || nw == 0) {
                CloseHandle(h); DeleteFileW(wtmp.c_str());
                if (err) *err = "WriteFile failed";
                return false;
            }
            off += nw;
        }
        if (!FlushFileBuffers(h)) {
            CloseHandle(h); DeleteFileW(wtmp.c_str());
            if (err) *err = "FlushFileBuffers failed";
            return false;
        }
        CloseHandle(h);
        bool ok = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            if (MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                ok = true; break;
            }
            Sleep(static_cast<DWORD>(3 + ((pid + attempt) % 11)));
        }
        if (!ok) {
            DeleteFileW(wtmp.c_str());
            if (err) *err = "MoveFileExW failed after 8 retries";
        }
        return ok;
#else
        const int fd = ::open(tmp_str.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { if (err) *err = "open temp file failed"; return false; }
        size_t written = 0;
        while (written < size) {
            const ssize_t n = ::write(fd, data + written, size - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(fd); ::unlink(tmp_str.c_str());
                if (err) *err = "write failed";
                return false;
            }
            if (n == 0) { ::close(fd); ::unlink(tmp_str.c_str()); if (err) *err = "short write"; return false; }
            written += static_cast<size_t>(n);
        }
        while (::fsync(fd) != 0) {
            if (errno == EINTR) continue;
            ::close(fd); ::unlink(tmp_str.c_str());
            if (err) *err = "fsync failed";
            return false;
        }
        ::close(fd);
        if (::rename(tmp_str.c_str(), path_str.c_str()) != 0) {
            ::unlink(tmp_str.c_str());
            if (err) *err = "rename failed";
            return false;
        }
        // Best-effort parent directory fsync
        const std::string dir_s = dst.has_parent_path() ? dst.parent_path().string() : std::string(".");
        const int dfd = ::open(dir_s.c_str(), O_RDONLY);
        if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }
        return true;
#endif
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

// Fast whole-file binary read using seekg + read() (avoids slow istreambuf_iterator)
inline bool read_file_bytes(const std::string& path_str, std::vector<uint8_t>& out) {
    std::ifstream in(utf8_path(path_str), std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

} // namespace paps_io

namespace fast_redc {
using boost::multiprecision::cpp_int;

#ifndef FAST_REDC_HAS_FAST_MUL_CPU
#define FAST_REDC_HAS_FAST_MUL_CPU 1
// Fast CPU 2-prime 19-bit lazy-Shoup NTT multiply (0 divq in butterflies/scale/CRT, up to 79.7M-bit product!)
inline cpp_int fast_mul_cpu(const cpp_int& a, const cpp_int& b) {
    if (a == 0 || b == 0) return 0;
    const bool neg_a = (a < 0), neg_b = (b < 0);
    cpp_int abs_a_buf, abs_b_buf;
    const cpp_int* pa = &a;
    if (neg_a) { abs_a_buf = -a; pa = &abs_a_buf; }
    const bool sq = (&a == &b);
    const cpp_int* pb = sq ? pa : &b;
    if (!sq && neg_b) { abs_b_buf = -b; pb = &abs_b_buf; }

    const unsigned ba = boost::multiprecision::msb(*pa) + 1u;
    const unsigned bb = sq ? ba : (boost::multiprecision::msb(*pb) + 1u);
    if (ba < 4096u || bb < 4096u) return a * b;
    const bool neg = neg_a ^ neg_b;

    std::vector<uint32_t> la, lb;
    la.reserve(ba / 19u + 2u);
    export_bits(*pa, std::back_inserter(la), 19, false);
    if (!sq) {
        lb.reserve(bb / 19u + 2u);
        export_bits(*pb, std::back_inserter(lb), 19, false);
    }
    const size_t na = la.size(), nb = sq ? na : lb.size();
    constexpr uint32_t P0 = 943718401u, G0 = 7u, P1 = 998244353u, G1 = 3u, INV_P0_P1 = 844668317u;
    constexpr uint32_t INV_P0_P1_S = static_cast<uint32_t>((static_cast<uint64_t>(INV_P0_P1) << 32) / P1);
    if (std::min(na, nb) > 3400000u) return a * b;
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
            uint32_t v0 = mont_mul_cpu(a0[i], R2_0, P0, NP0);
            a0[i] = mont_mul_cpu(v0, a0[i], P0, NP0);
            uint32_t v1 = mont_mul_cpu(a1[i], R2_1, P1, NP1);
            a1[i] = mont_mul_cpu(v1, a1[i], P1, NP1);
        }
    } else {
        std::vector<uint32_t> b0(L, 0), b1(L, 0);
        for (size_t i = 0; i < nb; ++i) b0[i] = b1[i] = lb[i];
        ntt(b0, false, P0, G0); ntt(b1, false, P1, G1);
        for (size_t i = 0; i < L; ++i) {
            uint32_t v0 = mont_mul_cpu(a0[i], R2_0, P0, NP0);
            a0[i] = mont_mul_cpu(v0, b0[i], P0, NP0);
            uint32_t v1 = mont_mul_cpu(a1[i], R2_1, P1, NP1);
            a1[i] = mont_mul_cpu(v1, b1[i], P1, NP1);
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
#endif

} // namespace fast_redc
