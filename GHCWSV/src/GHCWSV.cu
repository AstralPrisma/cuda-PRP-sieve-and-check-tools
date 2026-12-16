// SPDX-License-Identifier: GPL-2.0-or-later
// GHCWSV, Copyright (C) 2026 AstralPrisma (A.P.).
// Infrastructure derived from GNCWSV / GPRSV and GPL mtsieve (Mark Rodenkirch).
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "Shell32.lib")
#include <intrin.h>
#include <io.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#endif
#include "sha256.hpp"
#include "ghcw_model.hpp"
#include "console_utf8.hpp"
#include "work_batching.hpp"

namespace ghcw_sieve {
constexpr uint64_t PMAX_MAX=(uint64_t(1)<<62)-1;
constexpr size_t MAX_CANDIDATES=10000000;
constexpr size_t MAX_SNAPSHOT_BYTES=320*1024*1024;
constexpr uint32_t PLUS=1u, MINUS=2u;
static volatile std::sig_atomic_t g_interrupted=0;
static void handle_interrupt(int) {g_interrupted=1;}
#ifdef _WIN32
static BOOL WINAPI console_handler(DWORD kind) {
    if(kind==CTRL_C_EVENT || kind==CTRL_BREAK_EVENT){g_interrupted=1;return TRUE;}return FALSE;
}
#endif
[[noreturn]] static void fail(const std::string& s){throw std::runtime_error(s);}
static void cuda_check(cudaError_t e,const char* text) {if(e!=cudaSuccess)fail(std::string(text)+": "+cudaGetErrorString(e));}
#define CUDA_CHECK(expr) cuda_check((expr),#expr)
enum class PrimeMode {Auto,PrimeSieve,Segmented,MillerRabin};
#include "prime_pipeline.hpp"
#include "mont64.cuh"

// Extended Euclid coefficients fit int64: modulus <= 2^62-2. No inverse is
// assumed when gcd != 1; those primes always use the direct, complete path.
__host__ __device__ uint64_t inverse_exponent(uint64_t b,uint64_t modulus) {
    uint64_t r=modulus,nr=b%modulus;int64_t t=0,nt=1;
    while(nr){uint64_t q=r/nr,rr=r-q*nr;int64_t tt=t-int64_t(q)*nt;r=nr;nr=rr;t=nt;nt=tt;}
    if(r!=1)return 0;if(t<0)t+=int64_t(modulus);return uint64_t(t);
}
__host__ __device__ uint64_t power_capped(uint64_t a,uint64_t e,uint64_t cap) {
    uint64_t r=1;
    while(e){if(e&1){if(a>cap || r>cap/a)return cap+1;r*=a;}e>>=1;
        if(e){if(a>cap || a>cap/a)a=cap+1;else a*=a;}}
    return r;
}
__host__ __device__ bool term_equals_prime(uint32_t b,uint32_t n,int c,uint64_t p) {
    uint64_t want=c==1?p-1:p+1;
    uint64_t x=power_capped(b,n,want),y=power_capped(n,b,want);
    return x<=want && y<=want && x<=want/y && x*y==want;
}

template<bool Fast44>
__device__ __forceinline__ uint64_t gh_mul_t(uint64_t a, uint64_t b, const Mont64& c) {
    if constexpr (Fast44) return d_mont_mul_fast44(a, b, c);
    else return d_mont_mul_2x32(a, b, c);
}
template<bool Fast44>
__device__ __forceinline__ uint64_t gh_pow_t(uint64_t x, uint64_t e, const Mont64& c) {
    return d_sparse_mont_pow_rep<Fast44>(x, e, c);
}
__device__ __noinline__ void record_ghcw_hit(uint32_t b, uint32_t n_val, uint64_t p, size_t gi,
        uint32_t sign_mask, bool hit_plus, bool hit_minus,
        uint32_t* alive, uint64_t* factors, unsigned* changed) {
    if ((sign_mask & PLUS) && hit_plus && !term_equals_prime(b, n_val, 1, p) &&
        (atomicAnd(alive + gi, ~PLUS) & PLUS)) {
        factors[2 * gi] = p;
        if (changed) atomicExch(changed, 1u);
    }
    if ((sign_mask & MINUS) && hit_minus && !term_equals_prime(b, n_val, -1, p) &&
        (atomicAnd(alive + gi, ~MINUS) & MINUS)) {
        factors[2 * gi + 1] = p;
        if (changed) atomicExch(changed, 1u);
    }
}
struct PrepPrime {
    uint64_t p, ninv, rmod, r2, step;
};
__device__ __forceinline__ uint64_t d_gcd64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}
template<bool Fast44, bool UseTransform, bool HasCoeffs>
__global__ void prepare_ghcw_primes_kernel(const uint64_t* __restrict__ primes, size_t count,
        uint32_t b, uint32_t b_odd, bool coprime_odd_b, PrepPrime* __restrict__ out) {
    const size_t stride = size_t(blockDim.x) * gridDim.x;
    for (size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x; pi < count; pi += stride) {
        const uint64_t p = primes[pi];
        if (p <= 2) { out[pi].p = 0; continue; }
        const uint64_t b_mod = (uint64_t(b) < p) ? uint64_t(b) : (uint64_t(b) % p);
        if (b_mod == 0) { out[pi].p = 0; continue; }
        const Mont64 mc = d_make_mont(p);
        uint64_t step;
        if constexpr (HasCoeffs) {
            step = gh_mul_t<Fast44>(d_inverse_base(b, p), mc.r2, mc);
        } else if constexpr (UseTransform) {
            const uint64_t bm = gh_mul_t<Fast44>(b_mod, mc.r2, mc);
            const uint64_t e = inverse_exponent(b, p - 1);
            step = e ? gh_pow_t<Fast44>(bm, p - 1 - e, mc) : 0ULL;
        } else {
            const uint64_t bm = gh_mul_t<Fast44>(b_mod, mc.r2, mc);
            // Exact q-th power residue skip: since every surviving n has gcd(n, b_odd) == 1
            // and odd G = gcd(b_odd, p-1) divides b and (p-1)/2, any solution requires
            // (b^n * n^b)^((p-1)/G) = (b^((p-1)/G))^n == (+-1)^((p-1)/G) = 1 (mod p),
            // hence b^((p-1)/G) == 1 (mod p)! Skips (G-1)/G of all direct primes in 1 powm!
            if (coprime_odd_b && b_odd > 1u) {
                const uint64_t G = d_gcd64(static_cast<uint64_t>(b_odd), p - 1ULL);
                if (G > 1ULL) {
                    if (gh_pow_t<Fast44>(bm, (p - 1ULL) / G, mc) != mc.rmod) {
                        out[pi].p = 0;
                        continue;
                    }
                }
            }
            step = bm;
        }
        out[pi] = {mc.mod, mc.ninv, mc.rmod, mc.r2, step};
    }
}
// 2D-grid shared-memory tile + precomputed prime table + zero local-mem spill + warp-uniform gap switch + templated Fast44!
template<bool Fast44, bool UseTransform, bool HasCoeffs>
__global__ void sieve_kernel_opt(const PrepPrime* __restrict__ prep, size_t count,
        const uint32_t* __restrict__ ns, size_t nc, uint32_t b, uint32_t sign_mask,
        bool even_gaps,
        uint32_t* __restrict__ alive, uint64_t* __restrict__ factors,
        const uint64_t* __restrict__ coefficients, unsigned* __restrict__ changed) {
    constexpr size_t tile = 1024;
    const size_t first = size_t(blockIdx.y) * tile;
    if (first >= nc) return;
    const size_t tile_n = (nc - first < tile) ? (nc - first) : tile;

    __shared__ uint32_t sh_ns[tile];
    __shared__ uint32_t sh_gap[tile];
    __shared__ uint64_t sh_coeff[HasCoeffs ? tile : 1];

    for (size_t k = threadIdx.x; k < tile_n; k += blockDim.x) {
        sh_ns[k] = ns[first + k];
        if constexpr (HasCoeffs) sh_coeff[k] = coefficients[first + k];
    }
    __syncthreads();
    for (size_t k = threadIdx.x; k + 1 < tile_n; k += blockDim.x) {
        sh_gap[k] = sh_ns[k + 1] - sh_ns[k];
    }
    __syncthreads();

    const size_t pi_stride = size_t(blockDim.x) * gridDim.x;
    for (size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x; pi < count; pi += pi_stride) {
        const PrepPrime pp = prep[pi];
        const uint64_t p = pp.p;
        if (p == 0) continue;
        const Mont64 mc{p, pp.ninv, pp.r2, pp.rmod};
        const uint64_t s1_raw = pp.step;
        if constexpr (UseTransform) {
            if (s1_raw == 0) continue;
        }
        // When all gaps are even (always true for odd b!), step unit is step^2 so 8 cached entries cover gaps 2..16 (and 2-mul covers up to 32)!
        const uint64_t u1 = even_gaps ? gh_mul_t<Fast44>(s1_raw, s1_raw, mc) : s1_raw;
        const uint64_t u2 = gh_mul_t<Fast44>(u1, u1, mc);
        const uint64_t u3 = gh_mul_t<Fast44>(u2, u1, mc);
        const uint64_t u4 = gh_mul_t<Fast44>(u2, u2, mc);
        const uint64_t u5 = gh_mul_t<Fast44>(u4, u1, mc);
        const uint64_t u6 = gh_mul_t<Fast44>(u4, u2, mc);
        const uint64_t u7 = gh_mul_t<Fast44>(u4, u3, mc);
        const uint64_t u8 = gh_mul_t<Fast44>(u4, u4, mc);
        const uint64_t s1 = s1_raw;

        uint64_t value = gh_pow_t<Fast44>(s1, sh_ns[0], mc);
        const bool fast_b2_direct = (!HasCoeffs && !UseTransform && b == 2u);
        const bool fast_b3_direct = (!HasCoeffs && !UseTransform && b == 3u);
        const bool fast_b4_direct = (!HasCoeffs && !UseTransform && b == 4u);
        if constexpr (HasCoeffs || UseTransform) {
            value = gh_mul_t<Fast44>(value, 1ULL, mc);
        } else if (fast_b2_direct) {
            value = gh_mul_t<Fast44>(value, mc.r2, mc);
        } else if (fast_b3_direct) {
            value = gh_mul_t<Fast44>(gh_mul_t<Fast44>(value, mc.r2, mc), mc.r2, mc);
        } else if (fast_b4_direct) {
            value = gh_mul_t<Fast44>(gh_mul_t<Fast44>(gh_mul_t<Fast44>(value, mc.r2, mc), mc.r2, mc), mc.r2, mc);
        }

        const uint64_t p_minus_rmod = p - mc.rmod;
        for (size_t k = 0; k < tile_n; ++k) {
            const uint32_t n32 = sh_ns[k];
            bool hit_plus, hit_minus;
            if constexpr (HasCoeffs) {
                const uint64_t target = sh_coeff[k];
                hit_plus = ((p - value) == target);
                hit_minus = (value == target);
            } else if constexpr (UseTransform) {
                const uint64_t target = (uint64_t(n32) < p) ? uint64_t(n32) : (uint64_t(n32) % p);
                hit_plus = ((p - value) == target);
                hit_minus = (value == target);
            } else {
                const uint64_t n_mod = (uint64_t(n32) < p) ? uint64_t(n32) : (uint64_t(n32) % p);
                if (fast_b2_direct) {
                    const uint64_t n2_invr = gh_mul_t<Fast44>(n_mod, n_mod, mc);
                    const uint64_t prod = gh_mul_t<Fast44>(value, n2_invr, mc);
                    hit_plus = (prod == p - 1ULL);
                    hit_minus = (prod == 1ULL);
                } else if (fast_b3_direct) {
                    const uint64_t n2 = gh_mul_t<Fast44>(n_mod, n_mod, mc);
                    const uint64_t n3 = gh_mul_t<Fast44>(n2, n_mod, mc);
                    const uint64_t prod = gh_mul_t<Fast44>(value, n3, mc);
                    hit_plus = (prod == p - 1ULL);
                    hit_minus = (prod == 1ULL);
                } else if (fast_b4_direct) {
                    const uint64_t n2 = gh_mul_t<Fast44>(n_mod, n_mod, mc);
                    const uint64_t n4 = gh_mul_t<Fast44>(n2, n2, mc);
                    const uint64_t prod = gh_mul_t<Fast44>(value, n4, mc);
                    hit_plus = (prod == p - 1ULL);
                    hit_minus = (prod == 1ULL);
                } else {
                    const uint64_t nm = gh_mul_t<Fast44>(n_mod, mc.r2, mc);
                    const uint64_t nb = gh_pow_t<Fast44>(nm, b, mc);
                    const uint64_t product = gh_mul_t<Fast44>(value, nb, mc);
                    hit_plus = (product == p_minus_rmod);
                    hit_minus = (product == mc.rmod);
                }
            }
            if (((sign_mask & PLUS) && hit_plus) || ((sign_mask & MINUS) && hit_minus)) {
                record_ghcw_hit(b, n32, p, first + k, sign_mask, hit_plus, hit_minus, alive, factors, changed);
            }
            if (k + 1 < tile_n) {
                const uint32_t gap = sh_gap[k];
                const uint32_t g = even_gaps ? (gap >> 1) : gap;
                if (g <= 8u) {
                    uint64_t mult;
                    switch (g) {
                        case 1u: mult = u1; break;
                        case 2u: mult = u2; break;
                        case 3u: mult = u3; break;
                        case 4u: mult = u4; break;
                        case 5u: mult = u5; break;
                        case 6u: mult = u6; break;
                        case 7u: mult = u7; break;
                        default: mult = u8; break;
                    }
                    value = gh_mul_t<Fast44>(value, mult, mc);
                } else if (g <= 16u) {
                    uint64_t mult;
                    switch (g - 8u) {
                        case 1u: mult = u1; break;
                        case 2u: mult = u2; break;
                        case 3u: mult = u3; break;
                        case 4u: mult = u4; break;
                        case 5u: mult = u5; break;
                        case 6u: mult = u6; break;
                        case 7u: mult = u7; break;
                        default: mult = u8; break;
                    }
                    value = gh_mul_t<Fast44>(gh_mul_t<Fast44>(value, u8, mc), mult, mc);
                } else {
                    value = gh_mul_t<Fast44>(value, gh_pow_t<Fast44>(u1, g, mc), mc);
                }
            }
        }
    }
}

struct ModTest {uint64_t p;uint32_t b,n;};
__global__ void mod_test_kernel(const ModTest* tests,size_t count,uint64_t* products,uint64_t* inverses,uint64_t* targets){
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    auto t=tests[i];auto m=d_make_mont(t.p);
    auto bm=d_mont_mul(t.b%t.p,m.r2,m),nm=d_mont_mul(t.n%t.p,m.r2,m);
    auto product=d_mont_mul(d_mont_pow_rep(bm,t.n,m),d_mont_pow_rep(nm,t.b,m),m);
    products[i]=d_mont_mul(product,1,m);
    auto e=t.b%t.p?inverse_exponent(t.b,t.p-1):0;inverses[i]=e;targets[i]=0;
    if(e){auto step=d_mont_pow_rep(bm,t.p-1-e,m);targets[i]=d_mont_mul(d_mont_pow_rep(step,t.n,m),1,m);}
}
int selftest(){
    std::vector<ModTest> tests;
    for(uint64_t low:std::vector<uint64_t>{3ull,65521ull,4294967200ull,1000000000000ull,100000000000000ull,100000000000000000ull,PMAX_MAX-2000}){
        while(!is_prime_mr(low))++low;
        for(uint32_t b:{2u,3u,7u,325u,65537u,UINT32_MAX})for(uint32_t n:{2u,3u,17u,65537u,1000000u,UINT32_MAX})tests.push_back({low,b,n});
    }
    ModTest* dt=nullptr;uint64_t *dp=nullptr,*di=nullptr,*dv=nullptr;
    try{
        CUDA_CHECK(cudaMalloc(&dt,tests.size()*sizeof(ModTest)));CUDA_CHECK(cudaMalloc(&dp,tests.size()*8));
        CUDA_CHECK(cudaMalloc(&di,tests.size()*8));CUDA_CHECK(cudaMalloc(&dv,tests.size()*8));
        CUDA_CHECK(cudaMemcpy(dt,tests.data(),tests.size()*sizeof(ModTest),cudaMemcpyHostToDevice));
        mod_test_kernel<<<int((tests.size()+127)/128),128>>>(dt,tests.size(),dp,di,dv);CUDA_CHECK(cudaGetLastError());
        std::vector<uint64_t> products(tests.size()),inverses(tests.size()),targets(tests.size());
        CUDA_CHECK(cudaMemcpy(products.data(),dp,tests.size()*8,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inverses.data(),di,tests.size()*8,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(targets.data(),dv,tests.size()*8,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<tests.size();++i){auto t=tests[i];
            auto want=mul_mod_host(pow_mod_host(t.b,t.n,t.p),pow_mod_host(t.n,t.b,t.p),t.p);
            if(products[i]!=want)fail("selftest modular product mismatch");
            bool valid=t.b%t.p && std::gcd(uint64_t(t.b),t.p-1)==1;
            if(bool(inverses[i])!=valid)fail("selftest inverse availability mismatch");
            if(valid && (mul_mod_host(t.b,inverses[i],t.p-1)!=1 || targets[i]!=pow_mod_host(pow_mod_host(t.b,t.p-1-inverses[i],t.p),t.n,t.p)))
                fail("selftest transformed target mismatch");
        }
    }catch(...){if(dt)cudaFree(dt);if(dp)cudaFree(dp);if(di)cudaFree(di);if(dv)cudaFree(dv);throw;}
    cudaFree(dt);cudaFree(dp);cudaFree(di);cudaFree(dv);
    std::cout<<"selftest: PASS, "<<tests.size()<<" GPU residues/transform targets verified, p up to2^62\n";return 0;
}

std::string sha(const std::string& bytes) {
    CheckpointSha256 h;h.update(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size());auto digest=h.final();
    std::ostringstream out;for(auto x:digest)out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(x);return out.str();
}
void atomic_text(const std::filesystem::path& path,const std::string& text) {
    auto tmp=path;
#ifdef _WIN32
    tmp+=".tmp."+std::to_string(GetCurrentProcessId());FILE* f=_wfopen(tmp.c_str(),L"wb");
#else
    tmp+=".tmp."+std::to_string(getpid());FILE* f=std::fopen(tmp.c_str(),"wb");
#endif
    if(!f)fail("cannot create output temporary file");
    bool ok=std::fwrite(text.data(),1,text.size(),f)==text.size() && std::fflush(f)==0;
#ifdef _WIN32
    if(ok)ok=_commit(_fileno(f))==0;
#else
    if(ok)ok=fsync(fileno(f))==0;
#endif
    if(std::fclose(f)!=0)ok=false;if(!ok)fail("output flush failed; previous file kept");
    if(std::filesystem::exists(path)){
        auto backup=path;backup+=".previous";
        std::filesystem::copy_file(path,backup,std::filesystem::copy_options::overwrite_existing);
    }
#ifdef _WIN32
    if(!MoveFileExW(tmp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))fail("output replace failed");
#else
    if(std::rename(tmp.c_str(),path.c_str()))fail("output replace failed");
    auto parent=path.parent_path();if(parent.empty())parent=".";
    int fd=open(parent.c_str(),O_RDONLY|O_DIRECTORY);if(fd>=0){fsync(fd);close(fd);}
#endif
}
struct Queue {
    uint32_t b=0;int c=1;uint64_t p=1;
    std::vector<uint32_t> ns,masks;
    uint32_t sign_mask() const {return c==0?PLUS|MINUS:c==1?PLUS:MINUS;}
    std::pair<size_t,size_t> sign_counts() const {
        size_t plus=0,minus=0;for(auto mask:masks){plus+=bool(mask&PLUS);minus+=bool(mask&MINUS);}return {plus,minus};
    }
    size_t terms() const {auto counts=sign_counts();return counts.first+counts.second;}
};
std::string serialize(const Queue& q) {
    if(q.ns.size()!=q.masks.size())fail("internal sign-mask length mismatch");
    std::ostringstream out;out<<"ABC "<<q.b<<"^$a*$a^"<<q.b;
    if(q.c==0)out<<"$b // GHCWSV v2";
    else out<<(q.c==1?"+1":"-1")<<" // GHCWSV v1";
    out<<" sieved_to="<<q.p<<" count="<<q.terms()<<"\n";
    for(size_t i=0;i<q.ns.size();++i){
        if(!q.masks[i] || (q.masks[i]&~q.sign_mask()) || (i && q.ns[i]<=q.ns[i-1]))fail("internal invalid candidate/sign ordering");
        if(q.c==0){
            if(q.masks[i]&MINUS)out<<q.ns[i]<<" -1\n";
            if(q.masks[i]&PLUS)out<<q.ns[i]<<" +1\n";
        }else out<<q.ns[i]<<"\n";
    }
    std::string body=out.str();return body+"#SHA256 "+sha(body)+"\n";
}
Queue deserialize(std::string content) {
    if(content.size()>MAX_SNAPSHOT_BYTES)fail("input exceeds 320MiB limit");
    // Permit Windows text editors to change LF to CRLF without changing the
    // semantic checkpoint; all other header/body edits require a new digest.
    content.erase(std::remove(content.begin(),content.end(),'\r'),content.end());
    auto end=content.rfind("#SHA256 ");
    if(end==std::string::npos || content.size()!=end+8+64+1 || content.back()!='\n')fail("missing/truncated GHCWSV checksum footer");
    std::string body=content.substr(0,end);
    if(sha(body)!=content.substr(end+8,64))fail("GHCWSV SHA256 mismatch");
    std::istringstream input(body);std::string line;std::getline(input,line);
    static const std::regex pattern(R"(^ABC ([0-9]+)\^\$a\*\$a\^([0-9]+)(\+1|-1|\$b) // GHCWSV v([12]) sieved_to=([0-9]+) count=([0-9]+)$)");
    std::smatch m;if(!std::regex_match(line,m,pattern))fail("unsupported GHCWSV header");
    bool both=m[3]=="$b";if((both && m[4]!="2") || (!both && m[4]!="1"))fail("header sign/version mismatch");
    uint64_t base=ghcw_model::number(m[1]);if(base!=ghcw_model::number(m[2]))fail("header base mismatch");
    Queue q;ghcw_model::validate({base,2,1});q.b=uint32_t(base);q.c=both?0:m[3]=="+1"?1:-1;
    q.p=ghcw_model::number(m[5]);if(q.p<1 || q.p>PMAX_MAX)fail("invalid saved sieve boundary");
    uint64_t count=ghcw_model::number(m[6]);if(count>MAX_CANDIDATES*(both?2u:1u))fail("too many candidates");
    uint64_t rows=0,previous_n=0;int previous_sign=0;
    static const std::regex pair_pattern(R"(^([0-9]+) ([+-]1)$)");
    while(std::getline(input,line)){
        uint64_t n;int sign=q.c;
        if(both){std::smatch pair;if(!std::regex_match(line,pair,pair_pattern))fail("both-sign rows require n and +1/-1");n=ghcw_model::number(pair[1]);sign=pair[2]=="+1"?1:-1;}
        else n=ghcw_model::number(line);
        ghcw_model::validate({q.b,n,sign});
        if(n<previous_n || (n==previous_n && sign<=previous_sign))fail("candidates must be strictly ordered by n, then sign (-1 before +1)");
        uint32_t mask=sign==1?PLUS:MINUS;
        if(!q.ns.empty() && n==q.ns.back())q.masks.back()|=mask;
        else {q.ns.push_back(uint32_t(n));q.masks.push_back(mask);}
        previous_n=n;previous_sign=sign;
        if(++rows>count || q.ns.size()>MAX_CANDIDATES)fail("extra/oversized candidate data");
    }
    if(rows!=count)fail("truncated candidate list");return q;
}
uint64_t number(const std::string& text) {
    static const std::regex pat(R"(^([0-9]+)(?:[eE]([0-9]+))?$)");std::smatch m;
    if(!std::regex_match(text,m,pat))fail("invalid integer: "+text);
    uint64_t x=ghcw_model::number(m[1]);if(m[2].matched){auto e=ghcw_model::number(m[2]);
        if(e>18)fail("exponent too large");for(uint64_t j=0;j<e;++j){if(x>UINT64_MAX/10)fail("integer overflow");x*=10;}}
    return x;
}
struct Options {
    bool host_cache=true;
    std::string input,output,factors,algorithm="auto",work_batching="adaptive";uint64_t base=0,lo=0,hi=0,pmax=0;
    int sign=0,device=0,blocks=0,threads=128,prime_threads=8;
    uint64_t batch=65536,progress=1,checkpoint=60;bool cpu=false,verify=false,sign_given=false;
    PrimeMode prime_mode=PrimeMode::Auto;
};
void help(){std::cout<<"GHCWSV 1.6 CUDA - Generalized Hyper-Cullen / Woodall Siever\n"
 <<"Generate: GHCWSV -b B -n NMIN -N NMAX --sign +1|-1|both -P PMAX -o FILE\n"
 <<"Resume:   GHCWSV -i FILE -P PMAX -o FILE\n"
 <<"Ranges inclusive; candidates are b^n*n^b+/-1; b,n in [2,2^32-1].\n"
 <<"--algorithm auto|direct|transform --prime-generator auto|primesieve|segmented|mr\n"
 <<"--prime-threads 1..16 --batch-primes N --device N --blocks N --threads N\n"
 <<"--work-batching adaptive|fixed (adaptive; rebuild after 20% fewer n values)\n"
 <<"--host-cache on|off (default on)\n"
 <<"--progress-seconds N (1) --checkpoint-seconds N (60) --verify\n"
 <<"-O FACTORS (optional) --cpu-reference (small tests, no CUDA calls)\n"
 <<"--selftest runs bounded GPU arithmetic tests.\n"
 <<"A single checksummed candidate file holds the safe completed prime boundary.\n"
 <<"Both signs share modular work; v2 rows are n -1 / n +1; v1 single-sign files remain supported.\n";}
Options parse(int argc,char** argv){Options o;
 for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](){if(++i>=argc)fail("missing value for "+a);return std::string(argv[i]);};
    if(a=="-b"||a=="--base")o.base=number(next());
    else if(a=="-n"||a=="--nmin")o.lo=number(next());else if(a=="-N"||a=="--nmax")o.hi=number(next());
    else if(a=="--sign"){auto s=next();if(s!="+1"&&s!="-1"&&s!="1"&&s!="both"&&s!="+/-1")fail("sign must be +1, -1 or both");o.sign=(s=="both"||s=="+/-1")?0:s=="-1"?-1:1;o.sign_given=true;}
    else if(a=="-P"||a=="--pmax")o.pmax=number(next());
    else if(a=="-i")o.input=next();else if(a=="-o")o.output=next();else if(a=="-O")o.factors=next();
    else if(a=="--algorithm")o.algorithm=next();
    else if(a=="--work-batching")o.work_batching=next();
    else if(a=="--host-cache"){auto value=next();if(value!="on"&&value!="off")fail("host-cache must be on or off");o.host_cache=value=="on";}
    else if(a=="--cpu-reference")o.cpu=true;else if(a=="--verify")o.verify=true;
    else if(a=="--prime-generator"){auto s=next();if(s=="auto")o.prime_mode=PrimeMode::Auto;
        else if(s=="primesieve")o.prime_mode=PrimeMode::PrimeSieve;else if(s=="segmented")o.prime_mode=PrimeMode::Segmented;
        else if(s=="mr")o.prime_mode=PrimeMode::MillerRabin;else fail("unknown prime generator");}
    else if(a=="--prime-threads"){auto n=number(next());if(n<1||n>16)fail("prime-threads must be 1..16");o.prime_threads=int(n);}
    else if(a=="--device"){auto n=number(next());if(n>63)fail("device out of range");o.device=int(n);}
    else if(a=="--blocks"){auto n=number(next());if(n<1||n>65535)fail("blocks out of range");o.blocks=int(n);}
    else if(a=="--threads"){auto n=number(next());if(n<32||n>512||n%32)fail("threads must be a multiple of32 in32..512");o.threads=int(n);}
    else if(a=="--batch-primes"){o.batch=number(next());if(o.batch<1||o.batch>1048576)fail("batch-primes out of range");}
    else if(a=="--progress-seconds")o.progress=number(next());else if(a=="--checkpoint-seconds")o.checkpoint=number(next());
    else fail("unknown option: "+a);
 }
 if(o.output.empty() || o.pmax<2 || o.pmax>PMAX_MAX || !o.progress || !o.checkpoint)fail("output, pmax and positive report/checkpoint intervals required");
 if(o.algorithm!="auto" && o.algorithm!="direct" && o.algorithm!="transform")fail("algorithm must be auto, direct or transform");
 if(o.work_batching!="adaptive" && o.work_batching!="fixed")fail("work-batching must be adaptive or fixed");return o;
}
Queue load(const Options& o){Queue q;
 if(!o.input.empty()){
    auto path=std::filesystem::u8path(o.input);if(std::filesystem::file_size(path)>MAX_SNAPSHOT_BYTES)fail("input too large");
    std::ifstream f(path,std::ios::binary);std::string text((std::istreambuf_iterator<char>(f)),{});if(f.bad())fail("read error");q=deserialize(text);
    if((o.base&&o.base!=q.b)||(o.sign_given&&o.sign!=q.c)||o.lo||o.hi)fail("resume header mismatch; n-range overrides not allowed");
 }else{
    if(!o.sign_given)fail("new ranges require --sign +1, -1 or both");
    ghcw_model::validate({o.base,o.lo,1});ghcw_model::validate({o.base,o.hi,1});
    if(o.hi<o.lo || o.hi-o.lo+1>MAX_CANDIDATES)fail("invalid/oversized n range (limit10M slots)");
    if(std::filesystem::exists(std::filesystem::u8path(o.output)))fail("output already exists; resume with -i or choose another file");
    q.b=uint32_t(o.base);q.c=o.sign;
    for(uint64_t n=o.lo;n<=o.hi;++n){
        uint32_t mask=0;
        if((q.sign_mask()&PLUS) && ghcw_model::composite_reason({q.b,n,1}).empty())mask|=PLUS;
        if((q.sign_mask()&MINUS) && ghcw_model::composite_reason({q.b,n,-1}).empty())mask|=MINUS;
        if(mask){q.ns.push_back(uint32_t(n));q.masks.push_back(mask);}
    }
 }
 if(o.pmax<q.p)fail("pmax is below saved sieve boundary");return q;
}
template<class T>struct Device {T* p=nullptr;~Device(){if(p)cudaFree(p);}void alloc(size_t n){CUDA_CHECK(cudaMalloc(&p,n*sizeof(T)));}};
int run(int argc,char** argv){
 if(argc==1){help();return 0;}if(argc==2 && std::string(argv[1])=="--selftest")return selftest();
 if(argc==2 && std::string(argv[1])=="--version"){std::cout<<"GHCWSV 1.6\n";return 0;}
 for(int i=1;i<argc;++i)if(std::string(argv[i])=="--help" || std::string(argv[i])=="-h"){help();return 0;}
 auto o=parse(argc,argv);auto q=load(o);auto output=std::filesystem::u8path(o.output);
 if(!o.factors.empty()) {
    auto f=std::filesystem::absolute(std::filesystem::u8path(o.factors)).lexically_normal();
    for(const auto& name:{o.input,o.output}) if(!name.empty()) {
        auto p=std::filesystem::absolute(std::filesystem::u8path(name)).lexically_normal();
        if(f==p || (std::filesystem::exists(f)&&std::filesystem::exists(p)&&std::filesystem::equivalent(f,p)))
            fail("factor output must differ from candidate input/output");
    }
 }
 const uint64_t start_p=q.p;const size_t initial=q.terms(),initial_ns=q.ns.size();
 std::ofstream factors;if(!o.factors.empty()){factors.open(std::filesystem::u8path(o.factors),std::ios::app);if(!factors)fail("cannot open factors output");}
 auto save=[&](){atomic_text(output,serialize(q));auto counts=q.sign_counts();std::cout<<"checkpoint: sieved_to="<<q.p<<", survivors="<<counts.first+counts.second<<", plus="<<counts.first<<", minus="<<counts.second<<", file="<<o.output<<"\n";};
 save();if(q.ns.empty()||q.p==o.pmax)return 0;
 std::cout<<"GHCWSV 1.6: b="<<q.b<<", sign="<<(q.c==0?"both":q.c==1?"+1":"-1")<<", candidates="<<initial<<", n_values="<<q.ns.size()<<", p in ("<<q.p<<","<<o.pmax<<"]\n";
 const auto started=std::chrono::steady_clock::now();auto last_progress=started,last_save=started;
  uint64_t prime_count=0,gpu_batches=0;double gpu_seconds=0,wait_seconds=0,accept_seconds=0;
  struct RateSample {double seconds;uint64_t primes,p;};
  std::deque<RateSample> rate_samples{{0,0,start_p}};
 auto report=[&](bool force){auto now=std::chrono::steady_clock::now();double elapsed=std::chrono::duration<double>(now-started).count();
    if(force||std::chrono::duration<double>(now-last_progress).count()>=o.progress){
        while(rate_samples.size()>1 && elapsed-rate_samples[1].seconds>=30)rate_samples.pop_front();
        const auto recent=rate_samples.front();const double span=elapsed-recent.seconds;
        const double recent_rate=span>0?double(prime_count-recent.primes)/span:0;
        const double p_rate=span>0?double(q.p-recent.p)/span:0;
        rate_samples.push_back({elapsed,prime_count,q.p});
       auto counts=q.sign_counts();size_t survivors=counts.first+counts.second;
       std::cout<<"progress: p="<<q.p<<", survivors="<<survivors<<", plus="<<counts.first<<", minus="<<counts.second<<", removed="<<initial-survivors
       <<", primes_per_s="<<(elapsed?prime_count/elapsed:0)
       <<", recent_primes_per_s="<<recent_rate<<", p_per_s="<<p_rate<<", rate_window_s="<<span<<", elapsed_s="<<elapsed
       <<", eta_s=";
       if(q.ns.empty()||q.p==o.pmax)std::cout<<0;
       else if(p_rate>0)std::cout<<double(o.pmax-q.p)/p_rate;
       else std::cout<<"n/a";
       std::cout<<"\n";last_progress=now;}
    if(std::chrono::duration<double>(now-last_save).count()>=o.checkpoint){save();last_save=now;}
 };
 auto accept=[&](const std::vector<uint32_t>& alive,const std::vector<uint64_t>& fs){
    if(alive.size()!=q.ns.size()||fs.size()!=2*q.ns.size())fail("batch result length mismatch");
    std::vector<uint32_t> kept,masks;kept.reserve(q.ns.size());masks.reserve(q.ns.size());
    for(size_t i=0;i<q.ns.size();++i){
        if(alive[i]&~q.masks[i])fail("batch resurrected an excluded sign");
        for(unsigned slot=0;slot<2;++slot){uint32_t bit=1u<<slot;if(!(q.masks[i]&bit)||(alive[i]&bit))continue;
            int c=slot==0?1:-1;uint64_t p=fs[2*i+slot];
            if(p<2 || !is_prime_mr(p) || (mul_mod_host(pow_mod_host(q.b,q.ns[i],p),pow_mod_host(q.ns[i],q.b,p),p)+(c==1?1:p-1))%p!=0 || term_equals_prime(q.b,q.ns[i],c,p))
                fail("factor verification failed; refusing to save this batch");
            if(factors.is_open())factors<<p<<" | "<<ghcw_model::Expression{q.b,q.ns[i],c}.text()<<"\n";
        }
        if(alive[i]){kept.push_back(q.ns[i]);masks.push_back(alive[i]);}
    }q.ns.swap(kept);q.masks.swap(masks);if(factors.is_open()){factors.flush();if(!factors)fail("factor output write failed");}
 };
 if(o.cpu){
    if(o.pmax-q.p>1000000 || (o.pmax-q.p)*q.ns.size()>5000000)fail("CPU reference restricted to small validation ranges");
    for(uint64_t p=q.p+1;p<=o.pmax&&!g_interrupted;++p){if(!is_prime_mr(p))continue;
       std::vector<uint32_t> alive=q.masks;std::vector<uint64_t> fs(2*q.ns.size());
       for(size_t i=0;i<q.ns.size();++i){
           auto product=mul_mod_host(pow_mod_host(q.b,q.ns[i],p),pow_mod_host(q.ns[i],q.b,p),p);
           for(unsigned slot=0;slot<2;++slot){uint32_t bit=1u<<slot;int c=slot==0?1:-1;
               if((alive[i]&bit) && (product+(c==1?1:p-1))%p==0 && !term_equals_prime(q.b,q.ns[i],c,p)){alive[i]&=~bit;fs[2*i+slot]=p;}
           }
       }
       accept(alive,fs);q.p=p;++prime_count;report(false);
    }
 }else{
    CUDA_CHECK(cudaSetDevice(o.device));cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,o.device));
    std::cout<<"CUDA device: "<<prop.name<<", algorithm="<<o.algorithm<<", fallback=direct, prime_threads="<<o.prime_threads<<"\n";
    const size_t term_budget=std::max<size_t>(ghcw_work::Batching::term_budget, size_t(prop.multiProcessorCount)*2000000ULL);
    ghcw_work::Batching sizing(o.batch,initial_ns,o.work_batching=="adaptive",term_budget);
    const uint64_t producer_batch=sizing.producer_batch();
    std::cout<<"work-batching: primes="<<sizing.selected()<<", mode="<<o.work_batching
             <<", producer_primes="<<producer_batch<<", candidate_tile=1024, pairs_per_kernel<="<<term_budget<<"\n";
    Device<uint64_t> dp,df,dc;Device<uint32_t> dn,da;Device<PrepPrime> d_prep;
    dp.alloc(producer_batch);d_prep.alloc(producer_batch);dn.alloc(initial_ns);da.alloc(initial_ns);df.alloc(2*initial_ns);dc.alloc(initial_ns);
    PrimeStream stream(q.p,o.pmax,producer_batch,o.prime_mode,100000000,8,o.prime_threads,12,4,1,false);
    PrimeBatchPipeline pipeline(stream,4);std::cout<<"Prime generator: "<<stream.description()<<"\n";
    PrimeBatch produced;
    const bool resident_host_cache=o.host_cache;
    std::cout<<"host-cache: "<<(resident_host_cache?"on":"off")<<"\n";
    Device<unsigned> d_changed;d_changed.alloc(1);bool resident_dirty=true;
    std::vector<uint32_t> alive;std::vector<uint64_t> fs;
    while(!g_interrupted&&!q.ns.empty()&&pipeline.next(produced,wait_seconds)){
      size_t cursor=0;
      while(cursor<produced.count&&!g_interrupted&&!q.ns.empty()){
       if(sizing.refresh(q.ns.size()))
           std::cout<<"workset-rebuild: p="<<q.p<<", n_values="<<q.ns.size()
                    <<", gpu_primes="<<sizing.selected()<<", producer_primes="<<producer_batch<<"\n";
       PrimeBatch batch=produced;
       batch.data=produced.data+cursor;
       batch.count=ghcw_work::next_chunk(produced.count,cursor,sizing.selected());
       auto begin=std::chrono::steady_clock::now();size_t count=q.ns.size();
       alive.resize(count);fs.resize(2*count);
       static bool cached_coprime_odd_b = false;
       static bool cached_even_gaps = false;
       static bool cached_coeffs_uploaded = false;
       static uint32_t cached_b_odd = 0;
       if(!resident_host_cache||resident_dirty){
           CUDA_CHECK(cudaMemcpy(dn.p,q.ns.data(),count*4,cudaMemcpyHostToDevice));
           CUDA_CHECK(cudaMemcpy(da.p,q.masks.data(),count*4,cudaMemcpyHostToDevice));
           CUDA_CHECK(cudaMemset(df.p,0,count*16));
           cached_b_odd = q.b;
           while (cached_b_odd > 0u && (cached_b_odd & 1u) == 0u) cached_b_odd >>= 1;
           cached_coprime_odd_b = (cached_b_odd > 1u);
           cached_even_gaps = (count >= 2);
           for (size_t i = 0; i < count; ++i) {
               if (cached_coprime_odd_b && std::gcd(q.ns[i], cached_b_odd) > 1u) cached_coprime_odd_b = false;
               if (cached_even_gaps && i > 0 && ((q.ns[i] - q.ns[i - 1]) & 1u) != 0u) cached_even_gaps = false;
           }
           cached_coeffs_uploaded = false;
           resident_dirty=false;
       }
       if(resident_host_cache)CUDA_CHECK(cudaMemset(d_changed.p,0,sizeof(unsigned)));
       size_t root_count=0;std::vector<uint64_t> ordered;
       const bool use_coeffs = (o.algorithm=="auto" && power_capped(q.ns.back(),q.b,batch.first()-1)<batch.first());
       if(use_coeffs && !cached_coeffs_uploaded) {
           std::vector<uint64_t> coefficients;
           coefficients.reserve(count);
           for(auto n:q.ns)coefficients.push_back(power_capped(n,q.b,batch.first()-1));
           CUDA_CHECK(cudaMemcpy(dc.p,coefficients.data(),count*8,cudaMemcpyHostToDevice));
           cached_coeffs_uploaded = true;
       }
       if(!use_coeffs && (o.algorithm=="transform" || (o.algorithm=="auto" && q.b>=3 && count>=24)) && (q.b&1)) {
           ordered.assign(batch.data,batch.data+batch.count);
           auto cut=std::partition(ordered.begin(),ordered.end(),[&](uint64_t p){return p>2 && q.b%p && std::gcd(uint64_t(q.b),p-1)==1;});
           root_count=size_t(cut-ordered.begin());
       }
       CUDA_CHECK(cudaMemcpy(dp.p,ordered.empty()?batch.data:ordered.data(),batch.count*8,cudaMemcpyHostToDevice));
       const bool fast44_batch = (batch.last() < (1ULL << 44));
       const bool has_coeffs = use_coeffs;
       auto launch_prep=[&](size_t pi,size_t np,bool direct){
           if(!np)return;
           const unsigned pblocks = unsigned(std::max<size_t>(1, (np + 127) / 128));
           if (has_coeffs) {
               if (fast44_batch) prepare_ghcw_primes_kernel<true, false, true><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
               else prepare_ghcw_primes_kernel<false, false, true><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
           } else if (!direct) {
               if (fast44_batch) prepare_ghcw_primes_kernel<true, true, false><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
               else prepare_ghcw_primes_kernel<false, true, false><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
           } else {
               if (fast44_batch) prepare_ghcw_primes_kernel<true, false, false><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
               else prepare_ghcw_primes_kernel<false, false, false><<<pblocks, 128>>>(dp.p+pi, np, q.b, cached_b_odd, cached_coprime_odd_b, d_prep.p+pi);
           }
           CUDA_CHECK(cudaGetLastError());
       };
       launch_prep(0, root_count, false);
       launch_prep(root_count, batch.count - root_count, true);
       const size_t per_launch=std::max(size_t(1),term_budget/batch.count);
       for(size_t offset=0;offset<count;offset+=per_launch){
           size_t take=std::min(per_launch,count-offset);
            auto launch=[&](size_t pi,size_t np,bool direct){if(!np)return;
                const unsigned tiles = unsigned((take + 1023) / 1024);
                const unsigned pblocks = o.blocks ? unsigned(o.blocks) : unsigned(std::max<size_t>(1, (np + o.threads - 1) / o.threads));
                const dim3 grid(pblocks, tiles);
                const uint64_t* cptr = has_coeffs ? (dc.p + offset) : nullptr;
                unsigned* chptr = resident_host_cache ? d_changed.p : nullptr;
                if (has_coeffs) {
                    if (fast44_batch) sieve_kernel_opt<true, false, true><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,cptr,chptr);
                    else sieve_kernel_opt<false, false, true><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,cptr,chptr);
                } else if (!direct) {
                    if (fast44_batch) sieve_kernel_opt<true, true, false><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,nullptr,chptr);
                    else sieve_kernel_opt<false, true, false><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,nullptr,chptr);
                } else {
                    if (fast44_batch) sieve_kernel_opt<true, false, false><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,nullptr,chptr);
                    else sieve_kernel_opt<false, false, false><<<grid, o.threads>>>(d_prep.p+pi,np,dn.p+offset,take,q.b,q.sign_mask(),cached_even_gaps,da.p+offset,df.p+2*offset,nullptr,chptr);
                }
                CUDA_CHECK(cudaGetLastError());
            };
           launch(0,root_count,false);launch(root_count,batch.count-root_count,true);
       }
       CUDA_CHECK(cudaDeviceSynchronize());
       unsigned changed=1;
       if(resident_host_cache)CUDA_CHECK(cudaMemcpy(&changed,d_changed.p,sizeof(changed),cudaMemcpyDeviceToHost));
       if(changed){
           CUDA_CHECK(cudaMemcpy(alive.data(),da.p,count*4,cudaMemcpyDeviceToHost));
           CUDA_CHECK(cudaMemcpy(fs.data(),df.p,count*16,cudaMemcpyDeviceToHost));
       }
       gpu_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
       const auto accept_start=std::chrono::steady_clock::now();
       if(changed){accept(alive,fs);resident_dirty=true;}accept_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-accept_start).count();
       // Commit only this fully completed chunk. The producer's remaining tail
       // stays owned by 'produced', including across workset resize/checkpoint.
       q.p=batch.last();prime_count+=batch.count;++gpu_batches;cursor+=batch.count;report(false);
      }
    }
 }
 if(!g_interrupted)q.p=o.pmax;
 save();report(true);
 auto counts=q.sign_counts();std::cout<<"done: primes="<<prime_count<<", survivors="<<counts.first+counts.second<<", plus="<<counts.first<<", minus="<<counts.second<<", producer_wait_s="<<wait_seconds
 <<", gpu_batch_wall_s="<<gpu_seconds<<", host_accept_s="<<accept_seconds<<", gpu_batches="<<gpu_batches
 <<", result="<<(g_interrupted?"INTERRUPTED":"COMPLETE")<<"\n";
 return g_interrupted?130:0;
}
}

void display_banner() {
    printf("%s\n","\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90");
    printf("%s\n","        .oooooo.        ooooo   ooooo       .oooooo.     oooooo   oooooo     oooo    .oooooo..o   oooooo     oooo        ");
    printf("%s\n","       d8P'  `Y8b       `888'   `888'      d8P'  `Y8b     `888.    `888.     .8'    d8P'    `Y8    `888.     .8'         ");
    printf("%s\n","      888                888     888      888              `888.   .8888.   .8'     Y88bo.          `888.   .8'          ");
    printf("%s\n","      888                888ooooo888      888               `888  .8'`888. .8'       `'Y8888o.       `888. .8'           ");
    printf("%s\n","      888     ooooo      888     888      888                `888.8'  `888.8'            `'Y88b       `888.8'            ");
    printf("%s\n","      `88.    .88'  .o.  888     888  .o. `88b    ooo  .o.    `888'    `888'    .o. oo     .d8P .o.    `888'    .o.      ");
    printf("%s\n","       `Y8bood8P'   Y8P o888o   o888o Y8P  `Y8bood8P'  Y8P     `8'      `8'     Y8P 8''88888P'  Y8P     `8'     Y8P      ");
    printf("%s\n","\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90");
    printf("%s\n","                                        Generalized Hyper Cullen / Woodall Siever                                        ");
    printf("%s\n","                                            Version 1.6 CUDA by A.P. Dec 2026                                            ");
}

int main(int argc,char** argv){prp_console::initialize_utf8_output();std::cout.setf(std::ios::unitbuf);
 display_banner();
 std::signal(SIGINT,ghcw_sieve::handle_interrupt);std::signal(SIGTERM,ghcw_sieve::handle_interrupt);
#ifdef _WIN32
 SetConsoleCtrlHandler(ghcw_sieve::console_handler,TRUE);
#endif
 try{
#ifdef _WIN32
    int count=0;LPWSTR* wide=CommandLineToArgvW(GetCommandLineW(),&count);
    if(!wide)throw std::runtime_error("cannot read Unicode arguments");
    std::vector<std::string> utf8;
    try {for(int i=0;i<count;++i){
        int length=WideCharToMultiByte(CP_UTF8,0,wide[i],-1,nullptr,0,nullptr,nullptr);
        if(length<1)throw std::runtime_error("invalid Unicode argument");
        std::string arg(size_t(length),'\0');
        if(!WideCharToMultiByte(CP_UTF8,0,wide[i],-1,arg.data(),length,nullptr,nullptr))throw std::runtime_error("Unicode conversion failed");
        arg.resize(size_t(length)-1);utf8.push_back(std::move(arg));
    }}catch(...){LocalFree(wide);throw;}LocalFree(wide);
    std::vector<char*> args;for(auto& arg:utf8)args.push_back(arg.data());
    return ghcw_sieve::run(count,args.data());
#else
    return ghcw_sieve::run(argc,argv);
#endif
 }catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<"\n";return 1;}
}
