// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "cssv_common.hpp"
#include <algorithm>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CSSV_HD __host__ __device__
#else
#define CSSV_HD
#endif
namespace cssv {
struct Mod {u64 p,ninv,r2,one;};
struct Entry {u64 index,x,minus_value,plus_value;unsigned mask;};
CSSV_HD inline u64 hd_high(u64 a,u64 b) {
#if defined(__CUDA_ARCH__)
 return __umul64hi(a,b);
#elif defined(_MSC_VER)
 u64 hi;_umul128(a,b,&hi);return hi;
#else
 return u64((static_cast<unsigned __int128>(a)*b)>>64);
#endif
}
#ifdef __CUDACC__

__device__ __forceinline__ uint32_t d_mont32_ninv(uint32_t n) {
    uint32_t x = 1u;
    #pragma unroll
    for (int i = 0; i < 5; ++i) x *= 2u - n * x;
    return 0u - x;
}
__device__ __forceinline__ uint32_t d_mont32_mul(uint32_t a, uint32_t b, uint32_t p, uint32_t ninv) {
    const uint64_t t = static_cast<uint64_t>(a) * b;
    const uint32_t m = static_cast<uint32_t>(t) * ninv;
    const uint64_t u = t + static_cast<uint64_t>(m) * p;
    uint32_t r = static_cast<uint32_t>(u >> 32);
    if (r >= p) r -= p;
    return r;
}
struct Mont32 {
    uint32_t p, ninv, r2, one;
};
__device__ __forceinline__ Mont32 d_make_mont32(uint32_t p) {
    Mont32 m;
    m.p = p;
    m.ninv = d_mont32_ninv(p);
    m.one = static_cast<uint32_t>((uint64_t(1) << 32) % p);
    m.r2 = static_cast<uint32_t>((static_cast<uint64_t>(m.one) * m.one) % p);
    return m;
}
__device__ __forceinline__ uint32_t d_mont32_pow_reduced(uint32_t a_mod, u64 exp, const Mont32& m) {
    uint32_t a = d_mont32_mul(a_mod, m.r2, m.p, m.ninv);
    uint32_t val = m.one;
    while (exp) {
        if (exp & 1ULL) val = d_mont32_mul(val, a, m.p, m.ninv);
        exp >>= 1;
        if (exp) a = d_mont32_mul(a, a, m.p, m.ninv);
    }
    return val;
}
__device__ __forceinline__ uint32_t d_inv_mod32_euclid(uint32_t a, uint32_t p) {
    int64_t t = 0, nt = 1;
    int64_t r = p, nr = a;
    while (nr != 0) {
        int64_t q = r / nr;
        int64_t tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    if (t < 0) t += p;
    return static_cast<uint32_t>(t);
}
__device__ __forceinline__ uint32_t d_mont32_term(u64 a, const Mont32& m) {
    const uint32_t am = (a < m.p) ? static_cast<uint32_t>(a) : static_cast<uint32_t>(a % m.p);
    if (!am) return 0u;
    const uint32_t pm1 = m.p - 1u;
    const u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
    return d_mont32_pow_reduced(am, e, m);
}
__device__ __forceinline__ uint32_t d_mont32_inv_term(u64 a, const Mont32& m) {
    const uint32_t am = (a < m.p) ? static_cast<uint32_t>(a) : static_cast<uint32_t>(a % m.p);
    const uint32_t pm1 = m.p - 1u;
    const u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
    if (e == 0ULL) return m.one;
    if (e < (static_cast<u64>(m.p) >> 2)) {
        const uint32_t inv_a = d_inv_mod32_euclid(am, m.p);
        return d_mont32_pow_reduced(inv_a, e, m);
    }
    return d_mont32_pow_reduced(am, pm1 - e, m);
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
    const uint32_t m0 = static_cast<uint32_t>(static_cast<uint64_t>(t0) * ni);
    const uint64_t u0 = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m0) * n0;
    const uint64_t u1 = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m0) * n1 + (u0 >> 32);
    t1 = static_cast<uint32_t>(u1); t2 += (u1 >> 32);
    const uint32_t m1 = static_cast<uint32_t>(static_cast<uint64_t>(t1) * ni);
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
    uint32_t m = static_cast<uint32_t>(static_cast<uint64_t>(t0) * ni);
    uint64_t u = static_cast<uint64_t>(t0) + static_cast<uint64_t>(m) * n0;
    uint64_t carry = u >> 32;
    u = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m) * n1 + carry;
    t1 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t2) + carry; t2 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t3) + carry; t3 = static_cast<uint32_t>(u);
    m = static_cast<uint32_t>(static_cast<uint64_t>(t1) * ni);
    u = static_cast<uint64_t>(t1) + static_cast<uint64_t>(m) * n0;
    carry = u >> 32;
    u = static_cast<uint64_t>(t2) + static_cast<uint64_t>(m) * n1 + carry;
    t2 = static_cast<uint32_t>(u); carry = u >> 32;
    u = static_cast<uint64_t>(t3) + carry; t3 = static_cast<uint32_t>(u);
    uint64_t r = static_cast<uint64_t>(t2) | (static_cast<uint64_t>(t3) << 32);
    if (r >= mod) r -= mod;
    return r;
}
__device__ __forceinline__ uint64_t fast_mont_mul_auto(uint64_t a, uint64_t b, uint64_t mod, uint64_t ninv) {
    if (mod < (1ULL << 44)) return fast_mont_mul_fast44(a, b, mod, ninv);
    return fast_mont_mul_2x32(a, b, mod, ninv);
}

#endif
CSSV_HD inline u64 hd_inv_mod64(u64 a, u64 p) {
    // Extended Euclidean algorithm; p <= 2^62-1 fits in int64_t safely!
    int64_t t = 0, nt = 1;
    u64 r = p, nr = a;
    while (nr != 0) {
        u64 q = r / nr;
        u64 rr = r - q * nr;
        int64_t tt = t - static_cast<int64_t>(q) * nt;
        r = nr; nr = rr;
        t = nt; nt = tt;
    }
    if (t < 0) t += static_cast<int64_t>(p);
    return static_cast<u64>(t);
}
CSSV_HD inline u64 hd_mul(u64 a,u64 b,const Mod& m) {
 if(m.p==2)return (a&b)&1ULL;
#if defined(__CUDA_ARCH__)
 return fast_mont_mul_auto(a,b,m.p,m.ninv);
#else
 u64 lo=a*b,hi=hd_high(a,b),t=lo*m.ninv,mlo=t*m.p,mhi=hd_high(t,m.p);
 u64 out=hi+mhi+u64(lo+mlo<lo);return out>=m.p?out-m.p:out;
#endif
}
inline Mod make_mod(u64 p) {
 if(p==2)return {2,0,0,1};
 u64 inv=1;for(int i=0;i<6;++i)inv*=2-p*inv;
 u64 one=(u64(0)-p)%p,r2=one;for(int i=0;i<64;++i)r2=r2>=p-r2?r2-(p-r2):r2+r2;
 return {p,u64(0)-inv,r2,one};
}
CSSV_HD inline u64 hd_power_reduced(u64 a_mod,u64 exp,const Mod& m) {
 u64 a=(m.p>2)?hd_mul(a_mod,m.r2,m):a_mod;
 u64 value=m.one;while(exp){if(exp&1)value=hd_mul(value,a,m);exp>>=1;if(exp)a=hd_mul(a,a,m);}return value;
}
CSSV_HD inline u64 hd_power(u64 a,u64 exp,const Mod& m) {
 u64 am=(a<m.p)?a:(a%m.p);
 return hd_power_reduced(am,exp,m);
}
CSSV_HD inline u64 hd_term(u64 a,const Mod& m) {
 u64 am=(a<m.p)?a:(a%m.p);
 if(!am)return 0;
 u64 pm1=m.p-1;
 u64 e=(a+1<pm1)?(a+1):((a+1)%pm1);
 return hd_power_reduced(am,e,m);
}
CSSV_HD inline u64 hd_inverse_term(u64 a,const Mod& m) {
 u64 am=(a<m.p)?a:(a%m.p);
 u64 pm1=m.p-1;
 u64 e=(a+1<pm1)?(a+1):((a+1)%pm1);
 if(e==0)return m.one;
 if(m.p>2 && e<(m.p>>2))return hd_power_reduced(hd_inv_mod64(am,m.p),e,m);
 return hd_power_reduced(am,pm1-e,m);
}
CSSV_HD inline void hd_mark(u64* factors,u64 idx,u64 p,unsigned* changed=nullptr) {
#ifdef __CUDA_ARCH__
 u64 prev=atomicMin(reinterpret_cast<unsigned long long*>(factors+idx),static_cast<unsigned long long>(p));
 if(prev>p && changed) atomicExch(changed,1u);
#else
 if(p<factors[idx]){factors[idx]=p;if(changed)*changed=1u;}
#endif
}
CSSV_HD inline void hd_match(const Config& c,const Entry& e,u64 product,const Mod& m,u64* factors,unsigned* changed=nullptr) {
 const u64 base=e.index*(c.both?2:1);
 if((e.mask&1)&&product==m.one&&e.minus_value>m.p)hd_mark(factors,base,m.p,changed);
 if((e.mask&2)&&product==m.p-m.one&&e.plus_value>m.p)hd_mark(factors,base+(c.both?1:0),m.p,changed);
}
CSSV_HD inline void hd_scan(const Config& c,const Mod& m,const Entry* entries,u64 count,u64* factors,unsigned* changed=nullptr) {
 if(m.p!=2&&c.terms>=m.p)return;
 if(c.reference) {
  for(u64 i=0;i<count;++i){u64 product=m.one;for(u64 j=0;j<c.terms;++j){product=hd_mul(product,hd_term(entries[i].x+c.step*j,m),m);if(!product)break;}hd_match(c,entries[i],product,m,factors,changed);}return;
 }
 if(c.terms<8) {
  // Small-terms sliding cache: reuse overlapping hd_term() values across nearby x!
  u64 cache_a[8], cache_v[8];
  unsigned cache_n = 0;
  for(u64 i=0;i<count;++i){
   const u64 x0 = entries[i].x;
   u64 next_a[8], next_v[8];
   u64 product = m.one;
   for(u64 j=0;j<c.terms;++j){
    const u64 a = x0 + c.step * j;
    u64 v = 0; bool hit = false;
    for(unsigned k=0;k<cache_n;++k) if(cache_a[k]==a){ v=cache_v[k]; hit=true; break; }
    if(!hit) v = hd_term(a, m);
    next_a[j]=a; next_v[j]=v;
    product = hd_mul(product, v, m);
   }
   for(u64 j=0;j<c.terms;++j){ cache_a[j]=next_a[j]; cache_v[j]=next_v[j]; }
   cache_n = static_cast<unsigned>(c.terms);
   if(product) hd_match(c, entries[i], product, m, factors, changed);
  }
  return;
 }
 for(unsigned lane=0;lane<c.step;++lane){
  bool initialized=false;u64 previous=0,product=m.one,zeros=0;
  for(u64 i=0;i<count;++i){const Entry& e=entries[i];if(e.x%c.step!=lane)continue;
   u64 gap=initialized?(e.x-previous)/c.step:NONE;
   if(!initialized||gap>=c.terms/2){product=m.one;zeros=0;for(u64 j=0;j<c.terms;++j){u64 v=hd_term(e.x+c.step*j,m);if(v)product=hd_mul(product,v,m);else ++zeros;}}
   else for(u64 j=0;j<gap;++j){u64 outgoing=previous+c.step*j,incoming=outgoing+c.step*c.terms;if(outgoing%m.p)product=hd_mul(product,hd_inverse_term(outgoing,m),m);else --zeros;u64 v=hd_term(incoming,m);if(v)product=hd_mul(product,v,m);else ++zeros;}
   if(!zeros)hd_match(c,e,product,m,factors,changed);previous=e.x;initialized=true;
  }
 }
}

#ifdef __CUDACC__
// Zero-branch templated GPU scan:
//   Tier 0: Mont32 (3 <= p < 2^32) + in-SMEM Blocked Prefix-Suffix Monoid for terms <= 64
//   Tier 1: Fast44 (3 <= p < 2^44) + in-SMEM Blocked Prefix-Suffix Monoid for terms <= 32
//   Tier 2: 2x32   (3 <= p < 2^62) + in-SMEM Blocked Prefix-Suffix Monoid for terms <= 32
template<int Tier>
struct GpuTierOps;

template<>
struct GpuTierOps<0> {
    using Val = uint32_t;
    using Ctx = Mont32;
    static constexpr unsigned kMaxMonoidTerms = 64u;
    __device__ __forceinline__ static Ctx make(const Mod& m) { return d_make_mont32(static_cast<uint32_t>(m.p)); }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) { return d_mont32_mul(a, b, ctx.p, ctx.ninv); }
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) { return d_mont32_term(a, ctx); }
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) { return d_mont32_inv_term(a, ctx); }
};

template<>
struct GpuTierOps<1> {
    using Val = u64;
    using Ctx = Mod;
    static constexpr unsigned kMaxMonoidTerms = 32u;
    __device__ __forceinline__ static Ctx make(const Mod& m) { return m; }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) { return fast_mont_mul_fast44(a, b, ctx.p, ctx.ninv); }
    __device__ __forceinline__ static Val pow_red(u64 am, u64 e, const Ctx& ctx) {
        u64 a = fast_mont_mul_fast44(am, ctx.r2, ctx.p, ctx.ninv);
        u64 val = ctx.one;
        while (e) {
            if (e & 1ULL) val = fast_mont_mul_fast44(val, a, ctx.p, ctx.ninv);
            e >>= 1;
            if (e) a = fast_mont_mul_fast44(a, a, ctx.p, ctx.ninv);
        }
        return val;
    }
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) {
        u64 am = (a < ctx.p) ? a : (a % ctx.p);
        if (!am) return 0ULL;
        u64 pm1 = ctx.p - 1ULL;
        u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
        return pow_red(am, e, ctx);
    }
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) {
        u64 am = (a < ctx.p) ? a : (a % ctx.p);
        u64 pm1 = ctx.p - 1ULL;
        u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
        if (e == 0ULL) return ctx.one;
        if (e < (ctx.p >> 2)) return pow_red(hd_inv_mod64(am, ctx.p), e, ctx);
        return pow_red(am, pm1 - e, ctx);
    }
};

template<>
struct GpuTierOps<2> {
    using Val = u64;
    using Ctx = Mod;
    static constexpr unsigned kMaxMonoidTerms = 32u;
    __device__ __forceinline__ static Ctx make(const Mod& m) { return m; }
    __device__ __forceinline__ static Val one(const Ctx& ctx) { return ctx.one; }
    __device__ __forceinline__ static Val neg_one(const Ctx& ctx) { return ctx.p - ctx.one; }
    __device__ __forceinline__ static u64 prime(const Ctx& ctx) { return ctx.p; }
    __device__ __forceinline__ static Val mul(Val a, Val b, const Ctx& ctx) { return fast_mont_mul_2x32(a, b, ctx.p, ctx.ninv); }
    __device__ __forceinline__ static Val pow_red(u64 am, u64 e, const Ctx& ctx) {
        u64 a = fast_mont_mul_2x32(am, ctx.r2, ctx.p, ctx.ninv);
        u64 val = ctx.one;
        while (e) {
            if (e & 1ULL) val = fast_mont_mul_2x32(val, a, ctx.p, ctx.ninv);
            e >>= 1;
            if (e) a = fast_mont_mul_2x32(a, a, ctx.p, ctx.ninv);
        }
        return val;
    }
    __device__ __forceinline__ static Val term(u64 a, const Ctx& ctx) {
        u64 am = (a < ctx.p) ? a : (a % ctx.p);
        if (!am) return 0ULL;
        u64 pm1 = ctx.p - 1ULL;
        u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
        return pow_red(am, e, ctx);
    }
    __device__ __forceinline__ static Val inv_term(u64 a, const Ctx& ctx) {
        u64 am = (a < ctx.p) ? a : (a % ctx.p);
        u64 pm1 = ctx.p - 1ULL;
        u64 e = (a + 1ULL < pm1) ? (a + 1ULL) : ((a + 1ULL) % pm1);
        if (e == 0ULL) return ctx.one;
        if (e < (ctx.p >> 2)) return pow_red(hd_inv_mod64(am, ctx.p), e, ctx);
        return pow_red(am, pm1 - e, ctx);
    }
};

template<int Tier>
__device__ __forceinline__ void d_match_tier(const Config& c, const Entry& e, typename GpuTierOps<Tier>::Val product,
                                             const typename GpuTierOps<Tier>::Ctx& ctx, u64* factors, unsigned* changed) {
    using Ops = GpuTierOps<Tier>;
    const u64 p = Ops::prime(ctx);
    const u64 base = e.index * (c.both ? 2ULL : 1ULL);
    if ((e.mask & 1u) && product == Ops::one(ctx) && e.minus_value > p) hd_mark(factors, base, p, changed);
    if ((e.mask & 2u) && product == Ops::neg_one(ctx) && e.plus_value > p) hd_mark(factors, base + (c.both ? 1ULL : 0ULL), p, changed);
}

// Requires m.p >= 3 (p == 2 is handled in host/generic path).
template<int Tier, bool UseMonoid>
__device__ void d_scan_tier(const Config& c, const Mod& m, const Entry* entries, u64 count,
                            u64* factors, unsigned* changed, void* smem_raw) {
    using Ops = GpuTierOps<Tier>;
    using Val = typename Ops::Val;
    if (c.terms >= m.p) return;
    const auto ctx = Ops::make(m);
    const Val v_one = Ops::one(ctx);

    if (c.reference) {
        for (u64 i = 0; i < count; ++i) {
            Val product = v_one;
            for (u64 j = 0; j < c.terms; ++j) {
                product = Ops::mul(product, Ops::term(entries[i].x + c.step * j, ctx), ctx);
                if (!product) break;
            }
            d_match_tier<Tier>(c, entries[i], product, ctx, factors, changed);
        }
        return;
    }

    if (c.terms == 1) {
        for (u64 i = 0; i < count; ++i) {
            Val product = Ops::term(entries[i].x, ctx);
            if (product) d_match_tier<Tier>(c, entries[i], product, ctx, factors, changed);
        }
        return;
    }

    if constexpr (UseMonoid) {
        // In-place SMEM Blocked Prefix-Suffix Monoid (ZERO inversions, ZERO zeros-counter, 1 term/step!)
        const unsigned M = static_cast<unsigned>(c.terms);
        Val* const smem = reinterpret_cast<Val*>(smem_raw);
        const unsigned tid = threadIdx.x;
        const unsigned bdim = blockDim.x;
        auto buf = [&](unsigned r) -> Val& { return smem[r * bdim + tid]; };

        for (unsigned lane = 0; lane < c.step; ++lane) {
            bool valid = false;
            u64 blk_x0 = 0;
            unsigned pos = 0;
            Val prefix = v_one;

            for (u64 i = 0; i < count; ++i) {
                const Entry& e = entries[i];
                if ((e.x % c.step) != lane) continue;
                const u64 cur_x = blk_x0 + static_cast<u64>(pos) * c.step;
                const u64 gap = valid ? (e.x - cur_x) / c.step : NONE;

                if (!valid || gap >= M) {
                    blk_x0 = e.x;
                    pos = 0;
                    prefix = v_one;
                    Val run = v_one;
                    for (int r = static_cast<int>(M) - 1; r >= 0; --r) {
                        const Val v = Ops::term(blk_x0 + static_cast<u64>(r) * c.step, ctx);
                        run = (r == static_cast<int>(M) - 1) ? v : Ops::mul(v, run, ctx);
                        buf(static_cast<unsigned>(r)) = run;
                    }
                    valid = true;
                } else {
                    for (u64 g = 0; g < gap; ++g) {
                        const Val v_in = Ops::term(blk_x0 + static_cast<u64>(M + pos) * c.step, ctx);
                        prefix = Ops::mul(prefix, v_in, ctx);
                        buf(pos) = v_in;
                        ++pos;
                        if (pos == M) {
                            for (int r = static_cast<int>(M) - 2; r >= 0; --r) {
                                buf(static_cast<unsigned>(r)) = Ops::mul(buf(static_cast<unsigned>(r)), buf(static_cast<unsigned>(r + 1)), ctx);
                            }
                            blk_x0 += static_cast<u64>(M) * c.step;
                            pos = 0;
                            prefix = v_one;
                        }
                    }
                }
                const Val prod = (pos == 0) ? buf(0) : Ops::mul(buf(pos), prefix, ctx);
                if (prod) d_match_tier<Tier>(c, e, prod, ctx, factors, changed);
            }
        }
        return;
    } else {
    // Large terms (> MaxMonoidTerms): sliding window with fast Euclid inverse-exponent!
    for (unsigned lane = 0; lane < c.step; ++lane) {
        bool initialized = false;
        u64 previous = 0, zeros = 0;
        Val product = v_one;
        for (u64 i = 0; i < count; ++i) {
            const Entry& e = entries[i];
            if ((e.x % c.step) != lane) continue;
            const u64 gap = initialized ? (e.x - previous) / c.step : NONE;
            if (!initialized || gap >= c.terms / 2) {
                product = v_one;
                zeros = 0;
                for (u64 j = 0; j < c.terms; ++j) {
                    const Val v = Ops::term(e.x + c.step * j, ctx);
                    if (v) product = Ops::mul(product, v, ctx);
                    else ++zeros;
                }
            } else {
                for (u64 j = 0; j < gap; ++j) {
                    const u64 outgoing = previous + c.step * j;
                    const u64 incoming = outgoing + c.step * c.terms;
                    if ((outgoing < m.p) ? (outgoing != 0ULL) : ((outgoing % m.p) != 0ULL)) {
                        product = Ops::mul(product, Ops::inv_term(outgoing, ctx), ctx);
                    } else {
                        --zeros;
                    }
                    const Val v = Ops::term(incoming, ctx);
                    if (v) product = Ops::mul(product, v, ctx);
                    else ++zeros;
                }
            }
            if (!zeros) d_match_tier<Tier>(c, e, product, ctx, factors, changed);
            previous = e.x;
            initialized = true;
        }
    }
    }
}
#endif

inline u64 capped_value(const Config& c,u64 x,int sign) {
 const u64 cap=MAX_P,limit=cap+1;
 auto multiply=[&](u64 a,u64 b){return b&&a>limit/b?limit+1:a*b;};
 u64 product=1;for(u64 i=0;i<c.terms;++i){u64 a=x+c.step*i,e=a+1,power=1;while(e){if(e&1){power=multiply(power,a);if(power>limit)return cap+1;}e>>=1;if(e)a=multiply(a,a);}product=multiply(product,power);if(product>limit)return cap+1;}
 u64 n=sign==1?product+1:product-1;return std::min(n,cap+1);
}
}
