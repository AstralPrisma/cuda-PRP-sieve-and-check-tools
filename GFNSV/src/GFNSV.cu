/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (C) 2026 AstralPrisma (A.P.)
 */
// Integer-only GPU interval sieve for N=b^(2^n)+1, version 1.1.
// SHA-256-protected single-file checkpoints support Ctrl+C and continued sieving.
// Linux build: nvcc -O3 -std=c++17 -arch=sm_89 GFNSV.cu -o GFNSV
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "Shell32.lib")
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "gfnsv_state.hpp"
#include "gfnsv_output.hpp"
#include "gfnsv_efficiency.hpp"
#if defined(_MSC_VER)
#include <boost/multiprecision/cpp_int.hpp>
#endif

using u64 = unsigned long long;
#if defined(_MSC_VER)
using u128 = boost::multiprecision::uint128_t;
#else
using u128 = unsigned __int128;
#endif
static std::atomic<int> stopped{0};
static_assert(std::atomic<int>::is_always_lock_free,
              "interrupt flag must be signal-safe and lock-free");
static void stop_handler(int) { stopped = 1; }
#ifdef _WIN32
static BOOL WINAPI console_handler(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
        stopped = 1;
        return TRUE;
    }
    return FALSE;
}
#endif
static void install_stop_handlers() {
    std::signal(SIGINT, stop_handler);
#ifdef SIGBREAK
    std::signal(SIGBREAK, stop_handler);
#endif
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(console_handler, TRUE))
        throw std::runtime_error("cannot install Ctrl+C handler");
#endif
}
#ifdef _WIN32
static std::vector<std::string> utf8_command_line() {
    int count=0;
    wchar_t** args=CommandLineToArgvW(GetCommandLineW(),&count);
    if(!args)throw std::runtime_error("cannot read Unicode command line");
    std::vector<std::string> result;
    try {
        result.reserve(static_cast<std::size_t>(count));
        for(int i=0;i<count;++i) {
            const int length=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,nullptr,0,nullptr,nullptr);
            if(length<=0)throw std::runtime_error("invalid Unicode command line");
            std::string text(static_cast<std::size_t>(length),'\0');
            if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,args[i],-1,text.data(),length,nullptr,nullptr))
                throw std::runtime_error("cannot convert command line to UTF-8");
            text.pop_back();
            result.push_back(std::move(text));
        }
    }catch(...) {LocalFree(args);throw;}
    LocalFree(args);
    return result;
}
#endif
static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
#define CUDA(x) ck((x), #x)
static constexpr u64 MAX_P = (1ULL << 62) - 1;
static constexpr unsigned ROOT_THREADS = 256;
static constexpr double PROGRESS_INTERVAL_SECONDS = 1.0;

struct Mont {
    u64 p, ni, r2, one;
};
__device__ __forceinline__ u64 mm_fast44(u64 a, u64 b, const Mont& m) {
    const uint32_t a0 = static_cast<uint32_t>(a), a1 = static_cast<uint32_t>(a >> 32);
    const uint32_t b0 = static_cast<uint32_t>(b), b1 = static_cast<uint32_t>(b >> 32);
    const uint32_t n0 = static_cast<uint32_t>(m.p), n1 = static_cast<uint32_t>(m.p >> 32);
    const uint32_t ni = static_cast<uint32_t>(m.ni);
    const u64 p00 = static_cast<u64>(a0) * b0;
    const u64 cross = (p00 >> 32) + static_cast<u64>(a0) * b1 + static_cast<u64>(a1) * b0;
    const uint32_t t0 = static_cast<uint32_t>(p00);
    uint32_t t1 = static_cast<uint32_t>(cross);
    u64 t2 = (cross >> 32) + static_cast<u64>(a1) * b1;
    const uint32_t m0 = t0 * ni;
    const u64 u0 = static_cast<u64>(t0) + static_cast<u64>(m0) * n0;
    const u64 u1 = static_cast<u64>(t1) + static_cast<u64>(m0) * n1 + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1); t2 += (u1 >> 32);
    const uint32_t m1 = t1 * ni;
    const u64 v0 = static_cast<u64>(t1) + static_cast<u64>(m1) * n0;
    u64 r = t2 + static_cast<u64>(m1) * n1 + (v0 >> 32);
    return r >= m.p ? r - m.p : r;
}
__device__ __forceinline__ u64 mm(u64 a, u64 b, const Mont& m) {
    if (m.p < (1ULL << 44)) return mm_fast44(a, b, m);
    u64 lo=a*b, hi=__umul64hi(a,b), t=lo*m.ni;
    u64 th=__umul64hi(t,m.p);
    // Exact REDC carry: lo + low(t*p) == 0 (mod 2^64), so carry is (lo != 0)!
    u64 v=hi+th+(lo!=0ULL);
    return v>=m.p?v-m.p:v;
}
__device__ __forceinline__ Mont make_mont(u64 p) {
    u64 x=1;
#pragma unroll
    for (int i=0;i<6;++i) x*=2-p*x;
    Mont m{p,0-x,0,(0ULL-p)%p};
    // 4 doublings (16*R) + 4 Montgomery squarings = 2^64*R = R^2 mod p.
    x=m.one;
    x=x>=p-x?x-(p-x):x+x;
    x=x>=p-x?x-(p-x):x+x;
    x=x>=p-x?x-(p-x):x+x;
    x=x>=p-x?x-(p-x):x+x;
    x=mm(x,x,m);
    x=mm(x,x,m);
    x=mm(x,x,m);
    x=mm(x,x,m);
    m.r2=x;
    return m;
}
__device__ __forceinline__ u64 mpow(u64 a, u64 e, const Mont& m) {
    u64 r=m.one;
    while(e) {
        if(e&1) r=mm(r,a,m);
        e>>=1;
        if(e) a=mm(a,a,m);
    }
    return r;
}
__device__ bool prime(u64 p, const Mont& m) {
    u64 d=p-1;
    unsigned s=__ffsll(d)-1;
    d>>=s;
    const u64 witnesses[]={2,325,9375,28178,450775,9780504,1795265022};
    for(u64 a:witnesses) {
        a%=p;
        if(!a) continue;
        u64 x=mpow(mm(a,m.r2,m),d,m);
        if(x==m.one || x==p-m.one) continue;
        bool pass=false;
        for(unsigned j=1;j<s;++j) {
            x=mm(x,x,m);
            if(x==p-m.one) { pass=true; break; }
        }
        if(!pass) return false;
    }
    return true;
}
struct Prime {
    Mont m;
    u64 h, mult, stride, start_mod;
};
__global__ void prepare(u64 kfirst, unsigned count, unsigned n, u64 bstart,
                        Prime* found, unsigned* found_count) {
    unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=count) return;
    u64 p=((kfirst+idx)<<(n+1))+1;
    const unsigned trial_primes[]={3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97};
    for(unsigned s:trial_primes) if(p!=s && p%s==0) return;
    Mont m=make_mont(p);
    if(!prime(p,m)) return;
    auto d_jacobi_odd = [](u64 a, u64 mod) -> int {
        a %= mod;
        int res = 1;
        while (a) {
            unsigned tz = __ffsll(static_cast<long long>(a)) - 1u;
            if (tz) {
                a >>= tz;
                if ((tz & 1u) && ((mod & 7ULL) == 3ULL || (mod & 7ULL) == 5ULL)) res = -res;
            }
            u64 tmp = a; a = mod; mod = tmp;
            if ((a & 3ULL) == 3ULL && (mod & 3ULL) == 3ULL) res = -res;
            a %= mod;
        }
        return (mod == 1ULL) ? res : 0;
    };
    u64 qnr = 0ULL;
    if (n == 1u) {
        qnr = 2ULL; // p == 5 (mod 8) => (2/p) = -1 always!
    } else {
        // For n >= 2, p == 1 (mod 8) => (2/p) = +1 always; find smallest odd prime with (a/p) == -1 in ~10 cycles (1 mpow, 0 verify squarings!).
        const unsigned qnr_cands[] = {3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127};
        for (unsigned c : qnr_cands) {
            if (c < p && d_jacobi_odd(c, p) == -1) { qnr = c; break; }
        }
    }
    u64 h = 0ULL;
    if (qnr) {
        h = mpow(mm(qnr, m.r2, m), (p - 1ULL) >> (n + 1u), m);
    } else {
        for (u64 a = 2;; ++a) {
            h = mpow(mm(a, m.r2, m), (p - 1ULL) >> (n + 1u), m);
            u64 x = h;
            for (unsigned j = 0; j < n; ++j) x = mm(x, x, m);
            if (x == p - m.one) break;
        }
    }
    u64 mult=mm(h,h,m);
    Prime rec{m,h,mult,mpow(mult,ROOT_THREADS,m),bstart%p};
    found[atomicAdd(found_count,1)]=rec;
}
__device__ bool same_as_factor(u64 b, unsigned n, u64 p) {
    // p=N is not a proper factor; all products bounded by p-1.
    if(b>=p) return false;
    u64 v=b, target=p-1;
    for(unsigned j=0;j<n;++j) {
        if(v>target/v) return false;
        v*=v;
    }
    return v==target;
}
__device__ __noinline__ void record_root_hit(u64 idx, u64 p, unsigned n, u64 bstart, u64 slots,
                                             u64* first_factor, u64* removed_total) {
    do {
        u64 b=bstart+(idx<<1);
        if(!same_as_factor(b,n,p) && atomicCAS(first_factor+idx,0ULL,p)==0ULL)
            atomicAdd(removed_total,1ULL);
        idx+=p;
    } while(idx<slots);
}
__device__ __forceinline__ void check_root_general(u64 r, u64 p, u64 sm, unsigned n, u64 bstart, u64 slots,
                                                   u64* first_factor, u64* removed_total) {
    u64 delta = (r >= sm) ? (r - sm) : (r + (p - sm));
    if (delta & 1ULL) delta += p;
    u64 idx = delta >> 1;
    if (idx < slots) record_root_hit(idx, p, n, bstart, slots, first_factor, removed_total);
}
// When p >= bstart + 2*slots (99.9999% of batches!), bstart <= b < p for every even candidate b.
// For PairRoots: r and p-r have opposite parity (p odd), so ONLY the even one can match b!
// That reduces BOTH roots (r and -r) to ONE branchless select + ONE unsigned compare!
template<bool PairRoots, bool FastRange>
__device__ __forceinline__ void check_root_opt(u64 r, u64 p, u64 sm, u64 span2, unsigned n, u64 bstart, u64 slots,
                                               u64* first_factor, u64* removed_total) {
    if constexpr (FastRange && PairRoots) {
        const u64 cand = (r & 1ULL) ? (p - r) : r;
        const u64 d = cand - bstart;
        if (d < span2) record_root_hit(d >> 1, p, n, bstart, slots, first_factor, removed_total);
    } else if constexpr (FastRange && !PairRoots) {
        const u64 d = r - bstart;
        if (d < span2 && !(d & 1ULL)) record_root_hit(d >> 1, p, n, bstart, slots, first_factor, removed_total);
    } else {
        check_root_general(r, p, sm, n, bstart, slots, first_factor, removed_total);
        if constexpr (PairRoots) check_root_general(p - r, p, sm, n, bstart, slots, first_factor, removed_total);
    }
}
// Ordinary-domain stepping + 4-chain ILP + small-n multi-prime packing + early exit guard!
template<bool PairRoots, bool FastRange>
__global__ __launch_bounds__(256, 4) void sieve_roots(const Prime* primes, unsigned found, unsigned n, u64 bstart,
                           u64 slots, u64* first_factor, u64* removed_total) {
    const unsigned total = 1U << (n - (PairRoots ? 1 : 0));
    unsigned pidx = blockIdx.x;
    unsigned local_tid = threadIdx.x;
    if (total < ROOT_THREADS) {
        // Pack multiple primes per 256-thread block when total < 256 (eliminates 50%..99% idle threads for n<=8!)
        const unsigned grp_shift = n - (PairRoots ? 1 : 0);
        const unsigned primes_per_blk = ROOT_THREADS >> grp_shift;
        pidx = blockIdx.x * primes_per_blk + (threadIdx.x >> grp_shift);
        if (pidx >= found) return;
        local_tid = threadIdx.x & (total - 1U);
    } else if (pidx >= found) {
        return;
    }
    const Prime rec = primes[pidx];
    const Mont m = rec.m;
    const u64 p = m.p;
    const u64 sm = rec.start_mod;
    const u64 span2 = slots << 1;
    const u64 stride1 = rec.stride;
    // Start in ordinary domain: mm(r_ord, stride_mont) = r_ord * stride mod p stays ordinary!
    u64 r0 = mm(mm(rec.h, mpow(rec.mult, local_tid, m), m), 1ULL, m);
    if (total >= 4U * ROOT_THREADS) {
        __shared__ u64 sh_s4_ord, sh_s4_shoup;
        if (threadIdx.x == 0) {
            const u64 stride2 = mm(stride1, stride1, m);
            const u64 stride4 = mm(stride2, stride2, m);
            const u64 s4o = mm(stride4, 1ULL, m);
            u64 rem = s4o, qsh = 0ULL;
            #pragma unroll 4
            for (int bi = 0; bi < 64; ++bi) {
                rem <<= 1; qsh <<= 1;
                if (rem >= p) { rem -= p; qsh |= 1ULL; }
            }
            sh_s4_ord = s4o;
            sh_s4_shoup = qsh;
        }
        u64 r1 = mm(r0, stride1, m);
        u64 r2 = mm(r1, stride1, m);
        u64 r3 = mm(r2, stride1, m);
        __syncthreads();
        const u64 s4_ord = sh_s4_ord;
        const u64 s4_shoup = sh_s4_shoup;
        auto shoup_step = [&](u64 r) -> u64 {
            const u64 q = __umul64hi(r, s4_shoup);
            u64 res = r * s4_ord - q * p;
            return (res >= p) ? (res - p) : res;
        };
        const unsigned iters = total / (4U * ROOT_THREADS);
        for (unsigned it = 0; it < iters; ++it) {
            check_root_opt<PairRoots, FastRange>(r0, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            check_root_opt<PairRoots, FastRange>(r1, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            check_root_opt<PairRoots, FastRange>(r2, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            check_root_opt<PairRoots, FastRange>(r3, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            if (it + 1U < iters) {
                const u64 n0 = shoup_step(r0);
                const u64 n1 = shoup_step(r1);
                const u64 n2 = shoup_step(r2);
                const u64 n3 = shoup_step(r3);
                r0 = n0; r1 = n1; r2 = n2; r3 = n3;
            }
        }
    } else if (total < ROOT_THREADS) {
        check_root_opt<PairRoots, FastRange>(r0, p, sm, span2, n, bstart, slots, first_factor, removed_total);
    } else {
        for (unsigned j = local_tid; j < total; j += ROOT_THREADS) {
            check_root_opt<PairRoots, FastRange>(r0, p, sm, span2, n, bstart, slots, first_factor, removed_total);
            r0 = mm(r0, stride1, m);
        }
    }
}

static u64 mul_host(u64 a,u64 b,u64 p) { return u64(u128(a)*b%p); }
static u64 pow_host(u64 a,u64 e,u64 p) {
    u64 r=1;
    a%=p;
    while(e) { if(e&1) r=mul_host(r,a,p); e>>=1; if(e) a=mul_host(a,a,p); }
    return r;
}
static bool prime_host(u64 p) {
    if(p<2) return false;
    for(u64 s:{2ULL,3ULL,5ULL,7ULL,11ULL,13ULL,17ULL,19ULL,23ULL,29ULL,31ULL,37ULL}) {
        if(p==s) return true;
        if(p%s==0) return false;
    }
    u64 d=p-1; unsigned s=0; while(!(d&1)) { d>>=1; ++s; }
    for(u64 a:{2ULL,325ULL,9375ULL,28178ULL,450775ULL,9780504ULL,1795265022ULL}) {
        if(a%p==0) continue;
        u64 x=pow_host(a,d,p);
        if(x==1||x==p-1) continue;
        bool pass=false;
        for(unsigned j=1;j<s;++j) { x=mul_host(x,x,p); if(x==p-1) {pass=true;break;} }
        if(!pass) return false;
    }
    return true;
}
static bool same_host(u64 b,unsigned n,u64 p) {
    if(b>=p) return false;
    u64 v=b;
    for(unsigned j=0;j<n;++j) {if(v>(p-1)/v)return false;v*=v;}
    return v==p-1;
}
static u64 number(std::string s) {
    s.erase(std::remove(s.begin(),s.end(),'_'),s.end());
    if(s.empty()||s[0]=='-'||s[0]=='+') throw std::runtime_error("invalid unsigned integer: "+s);
    auto pos=s.find_first_of("eE");
    if(pos!=std::string::npos && s.rfind("0x",0)!=0 && s.rfind("0X",0)!=0) {
        u64 a=number(s.substr(0,pos)), e=number(s.substr(pos+1));
        if(e>19) throw std::runtime_error("integer exponent too large");
        for(u64 i=0;i<e;++i) {if(a>~0ULL/10)throw std::runtime_error("integer overflow");a*=10;}
        return a;
    }
    std::size_t used=0;
    u64 v=std::stoull(s,&used,(s.rfind("0x",0)==0||s.rfind("0X",0)==0)?16:10);
    if(used!=s.size()) throw std::runtime_error("invalid integer: "+s);
    return v;
}
struct Options {
    unsigned n=16,batch=65536,device=0;
    u64 bmin=0,bmax=0,pmin=3,pmax=0;
    bool verify=true,quiet=false,pairs=true;
    std::string out="cand_gpu.txt", factors, format="G";
    bool resume=false,n_given=false,bmin_given=false,bmax_given=false;
    bool pmin_given=false,pmax_given=false,format_given=false,out_given=false;
    std::string resume_file,resolved_state,state_out;
    bool inline_resume=false,output_owned=false,state_owned=false;
    double state_every=30.0,progress_every=PROGRESS_INTERVAL_SECONDS;
    gfnsv_efficiency::Config efficiency;
};
static void usage() {
    std::cout<<"GFNSV CUDA 1.2 (integer-only, root/prime parallelism)\n"
      <<"  -n N -b BMIN -B BMAX -P PMAX [options]\n"
      <<"Ranges are inclusive. Only even b>=2 are considered. n=1..20; p<=2^62-1.\n"
      <<"  -b, --bmin B       minimum base\n"
      <<"  -B, --bmax B       maximum base (included)\n"
      <<"  -n, --n N          GFN index: exponent=2^N (default 16 means 65536)\n"
      <<"  -p, --pmin P       inclusive lower factor bound (default 3)\n"
      <<"  -P, --pmax P       inclusive upper factor bound\n"
      <<"  -w, --batch N      AP candidates per GPU batch, NOT primes (default 65536)\n"
      <<"  --device N         CUDA device (default 0)\n"
      <<"  -o, --outputterms FILE  candidate output; --out remains an alias\n"
      <<"  -i, --inputterms FILE   resume a self-contained GFN/ABC file or old CUDA state\n"
      <<"  --resume [FILE]    same resume operation; omitted FILE uses --out\n"
      <<"  -f, --format G|A|base|expr  all outputs are self-contained; G=GFN (default)\n"
      <<"  -O, --outputfactors FILE  OPTIONAL factor log; not needed for resume\n"
      <<"  --progress-seconds S    progress interval, default 1; minimum 0.1\n"
      <<"  --state-every S    periodic save interval in seconds, default 30; 0=interrupt/end only\n"
      <<"  --checkpoint-info FILE  inspect a saved checkpoint without using the GPU\n"
      <<"  --no-verify        omit independent CPU factor verification\n"
      <<"  --verify           independently verify saved factors on CPU (default)\n"
      <<"  --root-pairs       paired roots r and -r (default, faster)\n"
      <<"  --full-roots       enumerate every root (reference path)\n"
      <<"  -q, --quiet        hide progress; checkpoint/final messages remain\n"
      <<"Lowest acceptable efficiency (supply all three, same units as GPRSV):\n"
      <<"  -4, --max-factor-seconds S          stop after S seconds with no new removal\n"
      <<"  -5, --max-average-factor-seconds S  stop when rolling seconds/removal exceeds S\n"
      <<"      --spftarget S                   alias for -5\n"
      <<"  -6, --efficiency-window-minutes M   full rolling window length\n"
      <<"      --minutesforspf M               alias for -6\n"
      <<"Efficiency limits force pmax=2^62-1, overriding -P. Timers reset on resume.\n"
      <<"A normal efficiency stop saves the completed prefix; repeat the limits to continue it.\n"
      <<"Progress includes survivors and eta_s estimated from this run's completed AP batches.\n"
      <<"ETA is n/a for efficiency-controlled stopping. Updates occur at completed batch boundaries.\n"
      <<"Decimal/hex/underscores/integer scientific notation accepted.\n"
      <<"Ctrl+C drains the batch and atomically saves one self-contained file; exit code 130.\n"
      <<"Default header: GFN n=16 // format=4 Sieved to P; body lists surviving b values.\n"
      <<"Small metadata and SHA-256 footer detect damage; no historical factor table is required.\n"
      <<"No .sieve-state is created. Old v3 files and old GFN+state pairs can migrate on resume.\n"
      <<"Historical factor details are omitted unless retained in an optional -O log.\n"
      <<"Fresh outputs must not exist. Bare sparse/legacy CPU files are not safe resume states.\n"
      <<"Maximum 64M candidate slots; partial and completed CUDA checkpoints can both resume.\n";
}
static double duration_value(const std::string& text,const std::string& option,double minimum) {
    std::size_t used=0;
    const double value=std::stod(text,&used);
    if(used!=text.size()||!std::isfinite(value)||value<minimum||value<=0)
        throw std::runtime_error(option+" must be a finite positive number");
    return value;
}
static Options options(int argc,char**argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];
        std::string attached;
        bool has_attached=false;
        const auto equal=a.find('=');
        if(a.rfind("--",0)==0&&equal!=std::string::npos) {
            attached=a.substr(equal+1);a.resize(equal);has_attached=true;
        }else if(a.size()>2&&a[0]=='-'&&std::string("bBnpPwoOif456").find(a[1])!=std::string::npos) {
            attached=a.substr(2);a.resize(2);has_attached=true;
            if(!attached.empty()&&attached[0]=='=')attached.erase(0,1);
        }
        auto val=[&](){
            if(has_attached){has_attached=false;return attached;}
            if(++i>=argc)throw std::runtime_error("missing value for "+a);
            return std::string(argv[i]);
        };
        if(a=="--n"||a=="-n") {u64 v=number(val());if(v<1||v>20)throw std::runtime_error("n must be 1..20");o.n=unsigned(v);o.n_given=true;}
        else if(a=="--bmin"||a=="-b") {o.bmin=number(val());o.bmin_given=true;}
        else if(a=="--bmax"||a=="-B") {o.bmax=number(val());o.bmax_given=true;}
        else if(a=="--pmin"||a=="-p") {o.pmin=number(val());o.pmin_given=true;}
        else if(a=="--pmax"||a=="-P") {o.pmax=number(val());o.pmax_given=true;}
        else if(a=="--batch"||a=="-w") {u64 v=number(val());if(v<1||v>1048576)throw std::runtime_error("batch must be 1..1048576");o.batch=unsigned(v);}
        else if(a=="--device") {u64 v=number(val());if(v>1024)throw std::runtime_error("invalid device");o.device=unsigned(v);}
        else if(a=="--out"||a=="--outputterms"||a=="-o") {o.out=val();o.out_given=true;}
        else if(a=="--factors"||a=="--outputfactors"||a=="-O")o.factors=val();
        else if(a=="--format"||a=="-f") {o.format=val();o.format_given=true;}
        else if(a=="--progress-seconds")o.progress_every=duration_value(val(),a,0.1);
        else if(a=="-4"||a=="--max-factor-seconds"||a=="--max-no-factor-seconds")
            o.efficiency.max_factor_seconds=duration_value(val(),a,0.0);
        else if(a=="-5"||a=="--max-average-factor-seconds"||a=="--max-average-seconds-per-factor"||a=="--spftarget")
            o.efficiency.max_average_factor_seconds=duration_value(val(),a,0.0);
        else if(a=="-6"||a=="--efficiency-window-minutes"||a=="--minutesforspf")
            o.efficiency.window_minutes=duration_value(val(),a,0.0);
        else if(a=="--state-every") {
            const std::string text=val();std::size_t used=0;
            o.state_every=std::stod(text,&used);
            if(used!=text.size()||!std::isfinite(o.state_every)||o.state_every<0||o.state_every>86400)
                throw std::runtime_error("--state-every must be 0..86400 seconds");
        }
        else if(a=="--no-verify")o.verify=false;
        else if(a=="--verify")o.verify=true;
        else if(a=="--root-pairs")o.pairs=true;
        else if(a=="--full-roots")o.pairs=false;
        else if(a=="--quiet"||a=="-q")o.quiet=true;
        else if(a=="--help"||a=="-h") {usage();std::exit(0);}
        else if(a=="--resume"||a=="--inputterms"||a=="-i") {
            if(o.resume)throw std::runtime_error("--resume specified more than once");
            o.resume=true;
            if(a!="--resume"||has_attached||(i+1<argc&&argv[i+1][0]!='-'))o.resume_file=val();
        }
        else throw std::runtime_error("unknown option: "+a);
        if(has_attached)throw std::runtime_error(a+" does not accept a value");
    }
    o.efficiency.validate();
    if(o.efficiency.max_factor_seconds>0) {o.pmax=MAX_P;o.pmax_given=true;}
    if(!o.resume && (o.bmin<2||o.bmax<o.bmin||o.pmin<3||o.pmax<o.pmin||o.pmax>MAX_P))
        throw std::runtime_error("invalid b/p range (bmin>=2, pmax<=2^62-1)");
    if(o.format=="a"||o.format=="ABC"||o.format=="abc")o.format="A";
    if(o.format=="g"||o.format=="GFN"||o.format=="gfn")o.format="G";
    if(!gfnsv_output::is_view_format(o.format)&&o.format!="base"&&o.format!="expr")
        throw std::runtime_error("format must be G (GFN), A (ABC), base or expr; fixed-base NewPGen is not a GFN format");
    if(o.resume) {
        if(!o.resume_file.empty()&&!o.out_given)o.out=o.resume_file;
        if(o.resume_file.empty())o.resume_file=o.out;
        o.inline_resume=gfnsv_output::legacy_state(o.resume_file);
        o.resolved_state=gfnsv_output::resume_state(o.resume_file);
        if(!o.format_given)o.format=o.inline_resume?"base":gfnsv_output::view_format(o.resume_file);
    }
    if(o.out.empty())throw std::runtime_error("output path must be nonempty");
    o.state_out=o.out;
    if(o.resume&&gfnsv_state::same_path(o.out,o.resolved_state)&&!gfnsv_state::same_path(o.out,o.resume_file))
        throw std::runtime_error("output must not overwrite a different input's legacy companion checkpoint");
    if(!o.factors.empty() &&
       (gfnsv_state::same_path(o.out,o.factors)||
        gfnsv_state::same_path(o.state_out,o.factors)||
        (o.resume&&(gfnsv_state::same_path(o.resume_file,o.factors)||gfnsv_state::same_path(o.resolved_state,o.factors)))))
        throw std::runtime_error("candidate output, checkpoint and factor log must be different files");
    o.output_owned=o.resume&&(gfnsv_state::same_path(o.out,o.resume_file)||gfnsv_state::same_path(o.out,o.resolved_state));
    o.state_owned=o.output_owned;
    if(!o.output_owned&&gfnsv_output::exists(o.out))
        throw std::runtime_error("output exists; use --resume --out FILE to continue it");
    if(!o.resume&&!o.factors.empty()&&std::filesystem::exists(std::filesystem::u8path(o.factors)))
        throw std::runtime_error("factor output exists; choose a new path");
    return o;
}
template<class T> struct DeviceArray {
    T* p=nullptr;
    explicit DeviceArray(std::size_t n) {if(n)CUDA(cudaMalloc(&p,n*sizeof(T)));}
    ~DeviceArray(){if(p)cudaFree(p);}
    DeviceArray(const DeviceArray&)=delete;
    DeviceArray&operator=(const DeviceArray&)=delete;
};
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}

static u64 removed_count(const gfnsv_state::State& state) {
    return static_cast<u64>(std::count_if(state.factors.begin(),state.factors.end(),
        [](u64 factor){return factor!=0;}));
}

static void verify_factors(const gfnsv_state::State& state) {
    const u64 first=gfnsv_state::first_even(state),q=1ULL<<(state.n+1);
    const u64 frontier=gfnsv_state::next_p(state);
    std::vector<u64> used;
    for(std::size_t i=0;i<state.factors.size();++i)if(state.factors[i]) {
        if(gfnsv_state::is_historical_removed(state,i))continue;
        const u64 b=first+2*static_cast<u64>(i),p=state.factors[i];
        if(p<state.pmin||p>state.pmax||p>=frontier||(p-1)%q||
           pow_host(b,1ULL<<state.n,p)!=p-1||same_host(b,state.n,p))
            throw std::runtime_error("CPU factor verification failed at b="+std::to_string(b));
        used.push_back(p);
    }
    std::sort(used.begin(),used.end());used.erase(std::unique(used.begin(),used.end()),used.end());
    for(u64 p:used)if(!prime_host(p))throw std::runtime_error("non-prime factor in checkpoint");
}

static void persist_checkpoint(Options& opt,const gfnsv_state::State& state,
                               const char* reason,bool& factor_owned) {
    if(opt.verify)verify_factors(state);
    // A single atomic publication contains the verified survivor set and its
    // complete resume metadata. Historical factor details are optional.
    gfnsv_compact::write_state_atomic(opt.out,state,opt.format,opt.output_owned);
    opt.state_owned=true;
    opt.output_owned=true;
    std::cout<<"checkpoint: saved path="<<opt.state_out
             <<", next_p="<<gfnsv_state::next_p(state)
             <<", survivors="<<(state.factors.size()-removed_count(state))
             <<", reason="<<reason;
    std::cout<<"\n";
    if(!opt.factors.empty()) {
        try {
            gfnsv_state::write_factors_atomic(opt.factors,state,factor_owned);
            factor_owned=true;
        }catch(const std::exception& e) {
            throw std::runtime_error(std::string("candidate checkpoint was saved, but factor export failed: ")+e.what());
        }
    }
}

static gfnsv_state::State initial_state(Options& opt) {
    gfnsv_state::State state;
    if(opt.resume) {
        std::string saved_format;
        state=gfnsv_output::read_resume_state(opt.resolved_state,&saved_format);
        if(!opt.format_given&&gfnsv_state::same_path(opt.resume_file,opt.resolved_state))opt.format=saved_format;
        if((opt.n_given&&opt.n!=state.n)||
           (opt.bmin_given&&opt.bmin!=state.bmin)||
           (opt.bmax_given&&opt.bmax!=state.bmax)||
           (opt.pmin_given&&opt.pmin!=state.pmin)||
           (opt.format_given&&!gfnsv_output::is_view_format(opt.format)&&(opt.format=="expr")!=state.expr))
            throw std::runtime_error("resume n/base range/pmin/format does not match saved checkpoint");
        if(opt.pmax_given) {
            const u64 q=1ULL<<(state.n+1);
            const u64 first_k=gfnsv_state::first_k(state.pmin,state.n);
            const u64 processed_bound=state.next_k>first_k?(state.next_k-1)*q+1:state.pmin-1;
            if(opt.pmax<state.pmin||opt.pmax>MAX_P||opt.pmax<processed_bound)
                throw std::runtime_error("--pmax cannot be below already processed factors or outside supported bounds");
            state.pmax=opt.pmax;
        }
        opt.n=state.n;opt.bmin=state.bmin;opt.bmax=state.bmax;
        opt.pmin=state.pmin;opt.pmax=state.pmax;
        if(!opt.inline_resume)gfnsv_output::validate_view_identity(opt.resume_file,state);
        if(!opt.factors.empty()&&gfnsv_output::exists(opt.factors))
            gfnsv_compact::merge_factor_log(opt.factors,state);
        if(opt.verify)verify_factors(state);
        std::cout<<"resume: loaded path="<<opt.resume_file<<", next_p="<<gfnsv_state::next_p(state)
                 <<", survivors="<<(state.factors.size()-removed_count(state))<<"\n";
    }else {
        state.n=opt.n;state.bmin=opt.bmin;state.bmax=opt.bmax;
        state.pmin=opt.pmin;state.pmax=opt.pmax;state.expr=opt.format=="expr";
        state.next_k=gfnsv_state::first_k(state.pmin,state.n);
        const u64 slots=gfnsv_state::slot_count(state);
        state.factors.assign(static_cast<std::size_t>(slots),0);
        if(slots==0)state.next_k=gfnsv_state::last_k(state.pmax,state.n)+1;
    }
    return state;
}

static int checkpoint_info(const std::string& path) {
    const auto state_path=gfnsv_output::resume_state(path);
    const auto state=gfnsv_output::read_resume_state(state_path);
    gfnsv_output::validate_view_identity(path,state);
    std::cout<<"checkpoint-info: n="<<state.n<<", bmin="<<state.bmin<<", bmax="<<state.bmax
             <<", pmin="<<state.pmin<<", pmax="<<state.pmax
             <<", next_p="<<gfnsv_state::next_p(state)<<", next_k="<<state.next_k
             <<", survivors="<<(state.factors.size()-removed_count(state))
             <<", complete="<<((state.factors.empty()||state.next_k>gfnsv_state::last_k(state.pmax,state.n))?"yes":"no")<<"\n";
    return 0;
}

void display_banner() {
    printf("%s\n","════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","       .oooooo.        oooooooooooo     ooooo      ooo      .oooooo..o   oooooo     oooo        ");
    printf("%s\n","      d8P'  `Y8b       `888'     `8     `888b.     `8'     d8P'    `Y8    `888.     .8'         ");
    printf("%s\n","     888                888              8 `88b.    8      Y88bo.          `888.   .8'          ");
    printf("%s\n","     888                888oooo8         8   `88b.  8       `'Y8888o.       `888. .8'           ");
    printf("%s\n","     888     ooooo      888    '         8     `88b.8           `'Y88b       `888.8'            ");
    printf("%s\n","     `88.    .88'  .o.  888         .o.  8       `888  .o. oo     .d8P .o.    `888'    .o.      ");
    printf("%s\n","      `Y8bood8P'   Y8P o888o        Y8P o8o        `8  Y8P 8''88888P'  Y8P     `8'     Y8P      ");
    printf("%s\n","════════════════════════════════════════════════════════════════════════════════════════════════");
    printf("%s\n","                                Generalized-Fermat-Number-Siever                                ");
    printf("%s\n","                               Version 1.2 CUDA by A.P. Dec 2026                                ");
}

#include "console_utf8.hpp"

int main(int argc,char**argv) {
    prp_console::initialize_utf8_output();
    display_banner();
    std::fflush(stdout);
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    try {
        install_stop_handlers();
#ifdef _WIN32
        auto utf8_args=utf8_command_line();
        std::vector<char*> argument_pointers;
        argument_pointers.reserve(utf8_args.size());
        for(auto& arg:utf8_args)argument_pointers.push_back(arg.data());
        argc=static_cast<int>(argument_pointers.size());argv=argument_pointers.data();
#endif
        if(argc==1){usage();return 0;}
        if(argc==3&&std::string(argv[1])=="--checkpoint-info")return checkpoint_info(argv[2]);
        Options o=options(argc,argv);
        auto state=initial_state(o);
        const u64 first=gfnsv_state::first_even(state),slots=state.factors.size();
        bool factor_owned=o.resume;
        if(!o.factors.empty())gfnsv_state::validate_factor_destination(o.factors,state,factor_owned);
        const auto overall_started=Clock::now();
        double checkpoint_s=0;
        const auto persist=[&](const char* reason) {
            const auto t=Clock::now();
            persist_checkpoint(o,state,reason,factor_owned);
            checkpoint_s+=seconds(t);
        };
        // Create a complete, recoverable initial snapshot before any GPU work.
        // On resume the existing file is replaced only after validation succeeds.
        persist("initial");
        const auto interrupted=[&]() {
            std::cerr<<"interrupted: checkpoint saved; resume with --resume --out \""<<o.out<<"\"\n";
            return 130;
        };
        if(stopped) {persist("interrupt");return interrupted();}
        const u64 q=1ULL<<(o.n+1),klast=gfnsv_state::last_k(o.pmax,o.n);
        if(slots==0||state.next_k>klast) {
            persist("complete");
            std::cout<<"done: no new factor interval; survivors="<<(slots-removed_count(state))
                     <<", next_p="<<gfnsv_state::next_p(state)<<"\n";
            return 0;
        }
        CUDA(cudaSetDevice(o.device));
        cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,o.device));
        std::size_t free=0,total=0;CUDA(cudaMemGetInfo(&free,&total));
        std::size_t needed=slots*sizeof(u64)+o.batch*sizeof(Prime)+sizeof(unsigned)+sizeof(u64);
        if(needed>free/2)throw std::runtime_error("GPU free memory too low for safe allocation");
        DeviceArray<u64> factors(slots);
        DeviceArray<Prime> primes(o.batch);
        DeviceArray<unsigned> count(1);
        DeviceArray<u64> removed_total(1);
        CUDA(cudaMemcpy(factors.p,state.factors.data(),slots*sizeof(u64),cudaMemcpyHostToDevice));
        const u64 initial_removed=removed_count(state);
        CUDA(cudaMemcpy(removed_total.p,&initial_removed,sizeof(u64),cudaMemcpyHostToDevice));
        u64 np=0,nk=0;
        u64 batches=0,stop_after_batches=0;
        if(const char* text=std::getenv("GFNSV_STOP_AFTER_BATCHES"))stop_after_batches=number(text);
        double prep_s=0,sieve_s=0;
        auto start=Clock::now();
        auto last_saved=start;
        auto last_progress=start;
        u64 last_reported_nk=0;
        const u64 run_total_ap=klast-state.next_k+1;
        gfnsv_efficiency::Monitor efficiency(o.efficiency);
        u64 observed_removed=initial_removed;
        bool efficiency_stopped=false;
        std::string efficiency_reason;
        const auto read_removed=[&]() {
            u64 removed=0;
            CUDA(cudaMemcpy(&removed,removed_total.p,sizeof(u64),cudaMemcpyDeviceToHost));
            if(removed<initial_removed||removed>slots)
                throw std::runtime_error("invalid GPU removal count");
            return removed;
        };
        const auto report_progress=[&](bool final_update) {
            if(o.quiet||nk==last_reported_nk)return;
            if(!final_update&&seconds(last_progress)<o.progress_every)return;
            // All roots have completed. Read just one scalar, not the full
            // factor array, and base the ETA on work performed since resume.
            const u64 removed=read_removed();
            const double elapsed=seconds(start);
            const u64 remaining_ap=run_total_ap-nk;
            const double eta=remaining_ap==0?0.0:elapsed*(static_cast<double>(remaining_ap)/static_cast<double>(nk));
            std::cout<<std::fixed<<std::setprecision(3)
                     <<"progress: p="<<((state.next_k-1)*q+1)<<", primes="<<np
                     <<", survivors="<<(slots-removed)
                     <<", elapsed_s="<<elapsed<<", eta_s=";
            if(efficiency.enabled())std::cout<<"n/a(efficiency-stop)";
            else std::cout<<eta;
            std::cout<<"\n";
            last_progress=Clock::now();
            last_reported_nk=nk;
        };
        const auto snapshot=[&](const char* reason) {
            // Only called after all roots in the current batch have completed.
            CUDA(cudaMemcpy(state.factors.data(),factors.p,slots*sizeof(u64),cudaMemcpyDeviceToHost));
            if(read_removed()!=removed_count(state))
                throw std::runtime_error("GPU removal count does not match checkpoint factors");
            persist(reason);
            last_saved=Clock::now();
        };
        std::cout<<"device="<<prop.name<<", n="<<o.n<<", candidates="<<slots
          <<", p=["<<gfnsv_state::next_p(state)<<","<<o.pmax<<"], batch="<<o.batch
          <<", root_pairs="<<(o.pairs?"yes":"no")<<", verify="<<(o.verify?"yes":"no")
          <<", state_every="<<o.state_every<<", progress_every_s="<<o.progress_every<<"\n";
        if(efficiency.enabled())
            std::cout<<"efficiency: max_factor_seconds="<<o.efficiency.max_factor_seconds
                     <<", max_average_factor_seconds="<<o.efficiency.max_average_factor_seconds
                     <<", window_minutes="<<o.efficiency.window_minutes
                     <<", pmax="<<o.pmax<<" (overrides -P); timers start fresh for this run\n";
        while(state.next_k<=klast) {
            if(stopped)break;
            const u64 k=state.next_k;
            unsigned batch=unsigned(std::min<u64>(o.batch,klast-k+1));
            unsigned found=0;
            auto t=Clock::now();
            CUDA(cudaMemset(count.p,0,sizeof(unsigned)));
            prepare<<<(batch+127)/128,128>>>(k,batch,o.n,first,primes.p,count.p);
            CUDA(cudaGetLastError());
            CUDA(cudaMemcpy(&found,count.p,sizeof(unsigned),cudaMemcpyDeviceToHost));
            prep_s+=seconds(t);
            t=Clock::now();
            if(found) {
                const u64 min_batch_p = (k << (o.n + 1)) + 1ULL;
                const u64 b_end_excl = first + (slots << 1);
                const bool fast_range = (b_end_excl >= first) && (min_batch_p >= b_end_excl);
                const unsigned total_roots = 1U << (o.n - (o.pairs ? 1 : 0));
                const unsigned grid_blocks = (total_roots < ROOT_THREADS)
                    ? ((found + (ROOT_THREADS / total_roots) - 1U) / (ROOT_THREADS / total_roots))
                    : found;
                if(o.pairs) {
                    if(fast_range) sieve_roots<true,true><<<grid_blocks,ROOT_THREADS>>>(primes.p,found,o.n,first,slots,factors.p,removed_total.p);
                    else sieve_roots<true,false><<<grid_blocks,ROOT_THREADS>>>(primes.p,found,o.n,first,slots,factors.p,removed_total.p);
                } else {
                    if(fast_range) sieve_roots<false,true><<<grid_blocks,ROOT_THREADS>>>(primes.p,found,o.n,first,slots,factors.p,removed_total.p);
                    else sieve_roots<false,false><<<grid_blocks,ROOT_THREADS>>>(primes.p,found,o.n,first,slots,factors.p,removed_total.p);
                }
                CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
            }
            sieve_s+=seconds(t);np+=found;nk+=batch;
            // Publish the first unfinished k only after prepare AND every root
            // in this batch have completed. Interrupts never skip a partial p.
            state.next_k=k+batch;
            ++batches;
            if(efficiency.enabled()) {
                // Sample every completed batch, independently of progress
                // output throttling. Historical removals are not new events.
                const u64 current_removed=read_removed();
                if(current_removed<observed_removed)
                    throw std::runtime_error("GPU removal count moved backwards");
                const auto status=efficiency.observe(seconds(start),current_removed-observed_removed);
                observed_removed=current_removed;
                efficiency_stopped=status.stop;
                efficiency_reason=status.reason;
            }
            report_progress(false);
            if(stop_after_batches!=0&&batches>=stop_after_batches)stopped=1;
            if(stopped)break;
            if(efficiency_stopped)break;
            if(o.state_every>0&&seconds(last_saved)>=o.state_every)snapshot("periodic");
        }
        report_progress(true);
        if(efficiency_stopped&&!stopped) {
            // Intentional efficiency completion owns only the verified prefix,
            // not the old open-ended pmax. This allows safe PRP queue export.
            state.pmax=gfnsv_output::sieved_to(state);
            std::cout<<"efficiency-stop: "<<efficiency_reason
                     <<"; completed prefix pmax="<<state.pmax<<"\n";
        }
        snapshot(stopped?"interrupt":efficiency_stopped?"efficiency":"complete");
        if(stopped)return interrupted();
        const u64 removed=removed_count(state);
        std::cout<<std::fixed<<std::setprecision(6)<<"done: tested_ap="<<nk<<", primes="<<np<<", roots="<<(np*(1ULL<<o.n))
          <<", removed="<<removed<<", survivors="<<(slots-removed)<<", prepare_s="<<prep_s<<", sieve_s="<<sieve_s
          <<", gpu_wall_s="<<(prep_s+sieve_s)<<", checkpoint_s="<<checkpoint_s
          <<", next_p="<<gfnsv_state::next_p(state)<<", total_s="<<seconds(overall_started)<<"\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<"\n";return 1;}
}
