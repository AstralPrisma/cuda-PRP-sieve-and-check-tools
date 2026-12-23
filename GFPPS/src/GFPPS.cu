// SPDX-License-Identifier: GPL-2.0-or-later
// GFPPS, Copyright (C) 2026 AstralPrisma (A.P.).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include "fast_montgomery_core.cuh"
#include "sha256.hpp"
#include "factorial_expression.hpp"
#ifdef GFPPS_USE_GMP
#include "host_gmp.hpp"
#endif
#include <boost/multiprecision/cpp_int.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <regex>
#include <sstream>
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
constexpr char kVersion[]="1.7.1";
constexpr uint32_t BITS=15, BASE=1u<<BITS, MASK=BASE-1;
constexpr uint32_t P0=998244353, P1=1004535809;
constexpr uint32_t MAX_LIMBS=1u<<20;
std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free, "signal flag must be lock-free");
void signal_handler(int) { stop_requested.store(true, std::memory_order_relaxed); }
#ifdef _WIN32
BOOL WINAPI console_handler(DWORD kind) {
    if(kind==CTRL_C_EVENT || kind==CTRL_BREAK_EVENT) { signal_handler(0); return TRUE; }
    return FALSE;
}
#endif

std::vector<uint32_t> limbs(const cpp_int& x,size_t size) {
    if(x<0) throw std::runtime_error("negative radix export");
    std::vector<uint32_t> v;
    if(x!=0) export_bits(x,std::back_inserter(v),BITS,false);
    while(!v.empty() && !v.back()) v.pop_back();
    if(v.size()>size) throw std::runtime_error("radix export overflow");
    v.resize(size,0); return v;
}
cpp_int from_limbs(const std::vector<uint32_t>& v) {
    cpp_int x=0; if(!v.empty()) import_bits(x,v.begin(),v.end(),BITS,false); return x;
}

class Montgomery {
    fast_redc::FastMontgomeryEngine eng_;
public:
    Montgomery(const cpp_int& modulus,uint32_t witness,bool use_graphs,int /*block_cap*/)
        : eng_(modulus, witness, use_graphs, BITS, &stop_requested) {}
    int size() const { return eng_.size(); }
    const cpp_int& r() const { return eng_.r(); }
    uint32_t pace_bits() const { return eng_.pace_bits(); }
    void set(const std::vector<uint32_t>& v) {
        if(v.size()!=size_t(eng_.size())) throw std::runtime_error("state limb count mismatch");
        eng_.set_canonical(from_limbs(v));
    }
    void step(bool multiply) { eng_.step(multiply); }
    bool step64(bool multiply) { return eng_.step64(multiply); }
    void pace() { eng_.pace(); }
    void check() { eng_.check(); }
    std::vector<uint32_t> get() { return limbs(eng_.get_ext_mont(), size_t(eng_.size())); }
    cpp_int decode() { return eng_.decode(); }
};

uint64_t number(const std::string& s) {
    if(s.empty() || s[0]=='-' || s[0]=='+') throw std::runtime_error("invalid unsigned number: "+s);
    int base=(s.size()>2 && s[0]=='0' && (s[1]=='x'||s[1]=='X'))?16:10;
    size_t start=base==16?2:0;
    if(start==s.size()) throw std::runtime_error("empty numeric literal");
    for(size_t i=start;i<s.size();++i) if(!(base==16?std::isxdigit((unsigned char)s[i]):std::isdigit((unsigned char)s[i])))
        throw std::runtime_error("invalid numeric literal: "+s);
    size_t end=0; uint64_t v=std::stoull(s,&end,base); if(end!=s.size()) throw std::runtime_error("invalid numeric tail"); return v;
}
using Expression=gfpps_model::Expression;
Expression parse(const std::string& text) { return gfpps_model::parse(text); }
cpp_int modulus(const Expression& e) {
#ifdef GFPPS_USE_GMP
    return gfpps_host::construct(e,uint64_t(MAX_LIMBS)*BITS,[]{return stop_requested.load(std::memory_order_relaxed);});
#else
    return gfpps_model::construct(e,uint64_t(MAX_LIMBS)*BITS,[]{return stop_requested.load(std::memory_order_relaxed);});
#endif
}

std::array<uint8_t,32> digest(const std::vector<uint8_t>& data) {
    CheckpointSha256 h; h.update(data.data(),data.size()); return h.final();
}
std::array<uint8_t,32> modulus_hash(const cpp_int& n) {
    std::vector<uint8_t> bytes; export_bits(n,std::back_inserter(bytes),8,false); return digest(bytes);
}
void append64(std::vector<uint8_t>& out,uint64_t x) { for(int j=0;j<8;++j) out.push_back(uint8_t(x>>(j*8))); }
std::vector<uint8_t> checkpoint_data(const Expression& e,uint32_t witness,const cpp_int& n,
                                    const std::array<uint8_t,32>& nh,
                                    uint64_t bits,uint64_t done,const std::vector<uint32_t>& v) {
    const bool quotient=e.divisor!=1;
    std::vector<uint8_t> out={'G','F','P','P','S','0','0',uint8_t(quotient?'2':'1')};
    for(uint64_t x:{uint64_t(quotient?2:1),uint64_t(e.family=='!'?1:2),e.k,e.n}) append64(out,x);
    if(quotient)append64(out,e.divisor);
    for(uint64_t x:{uint64_t(e.c+1),uint64_t(witness),uint64_t(v.size()),
                    uint64_t(boost::multiprecision::msb(n)+1),bits,done}) append64(out,x);
    out.insert(out.end(),nh.begin(),nh.end());
    for(uint32_t x:v) for(int j=0;j<4;++j) out.push_back(uint8_t(x>>(j*8)));
    auto hash=digest(out); out.insert(out.end(),hash.begin(),hash.end()); return out;
}
void atomic_write(const std::filesystem::path& path,const std::vector<uint8_t>& data) {
    auto temp=path;
#ifdef _WIN32
    const unsigned long pid=GetCurrentProcessId();
    temp+=".tmp."+std::to_string(pid);
#else
    temp+=".tmp."+std::to_string(getpid());
#endif
#ifdef _WIN32
    FILE* f=_wfopen(temp.c_str(),L"wb");
#else
    FILE* f=std::fopen(temp.c_str(),"wb");
#endif
    if(!f) throw std::runtime_error("cannot create checkpoint temporary file");
    bool ok=std::fwrite(data.data(),1,data.size(),f)==data.size() && std::fflush(f)==0;
#ifdef _WIN32
    if(ok) ok=_commit(_fileno(f))==0;
#else
    if(ok) ok=fsync(fileno(f))==0;
#endif
    if(std::fclose(f)!=0) ok=false;
    if(!ok) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint write/flush failed; previous checkpoint kept");
    }
#ifdef _WIN32
    bool moved=false;
    for(int attempt=0;attempt<8;++attempt) {
        if(MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) { moved=true; break; }
        Sleep(static_cast<DWORD>(5 + attempt * 10));
    }
    if(!moved) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint replace failed; previous checkpoint kept");
    }
#else
    if(std::rename(temp.c_str(),path.c_str())!=0) {
        std::error_code ec; std::filesystem::remove(temp, ec);
        throw std::runtime_error("checkpoint replace failed");
    }
    auto parent=path.parent_path(); if(parent.empty()) parent=".";
    int fd=open(parent.c_str(),O_RDONLY|O_DIRECTORY); if(fd>=0){ fsync(fd); close(fd); }
#endif
}
std::pair<uint64_t,std::vector<uint32_t>> read_checkpoint(const std::filesystem::path& path,
        const Expression& e,uint32_t witness,const cpp_int& n,const std::array<uint8_t,32>& nh,uint64_t bits,int m,const cpp_int& r) {
    uint64_t size=std::filesystem::file_size(path);
    const bool quotient=e.divisor!=1;
    if(size!=(quotient?160:152)+uint64_t(m)*4 || m<1 || m>int(MAX_LIMBS)) throw std::runtime_error("checkpoint length/limb mismatch");
    std::ifstream input(path,std::ios::binary); std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if(!input.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) throw std::runtime_error("checkpoint read failed");
    std::array<uint8_t,32> saved{}; std::copy(bytes.end()-32,bytes.end(),saved.begin()); bytes.resize(bytes.size()-32);
    if(digest(bytes)!=saved) throw std::runtime_error("checkpoint SHA-256 mismatch");
    if(std::memcmp(bytes.data(),quotient?"GFPPS002":"GFPPS001",8)!=0) throw std::runtime_error("wrong GFPPS checkpoint family/version");
    size_t pos=8;
    auto take64=[&](){ uint64_t x=0; for(int j=0;j<8;++j) x|=uint64_t(bytes[pos++])<<(8*j); return x; };
    for(uint64_t want:{uint64_t(quotient?2:1),uint64_t(e.family=='!'?1:2),e.k,e.n})
        if(take64()!=want) throw std::runtime_error("checkpoint parameters do not match");
    if(quotient&&take64()!=e.divisor)throw std::runtime_error("checkpoint divisor does not match");
    for(uint64_t want:{uint64_t(e.c+1),uint64_t(witness),uint64_t(m),
                       uint64_t(boost::multiprecision::msb(n)+1),bits})
        if(take64()!=want) throw std::runtime_error("checkpoint parameters do not match");
    uint64_t done=take64(); if(done>bits) throw std::runtime_error("checkpoint progress out of range");
    if(!std::equal(nh.begin(),nh.end(),bytes.begin()+pos)) throw std::runtime_error("checkpoint modulus mismatch"); pos+=32;
    std::vector<uint32_t> v(m);
    for(auto& x:v) { x=0; for(int j=0;j<4;++j) x|=uint32_t(bytes[pos++])<<(j*8); if(x>=BASE) throw std::runtime_error("checkpoint digit out of range"); }
    cpp_int value=from_limbs(v); if(value>=n || (done==0 && value!=r%n)) throw std::runtime_error("checkpoint residue not canonical/initial");
    return {done,std::move(v)};
}

void display_banner() {
    printf("%s\n","\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90");
    printf("%s\n","       .oooooo.        oooooooooooo     ooooooooo.       ooooooooo.        .oooooo..o          ");
    printf("%s\n","      d8P'  `Y8b       `888'     `8     `888   `Y88.     `888   `Y88.     d8P'    `Y8          ");
    printf("%s\n","     888                888              888   .d88'      888   .d88'     Y88bo.               ");
    printf("%s\n","     888                888oooo8         888ooo88P'       888ooo88P'       `'Y8888o.           ");
    printf("%s\n","     888     ooooo      888    '         888              888                  `'Y88b          ");
    printf("%s\n","     `88.    .88'  .o.  888         .o.  888         .o.  888         .o. oo     .d8P .o.      ");
    printf("%s\n","      `Y8bood8P'   Y8P o888o        Y8P o888o        Y8P o888o        Y8P 8''88888P'  Y8P      ");
    printf("%s\n","\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90\xE2\x95\x90");
    printf("%s\n","                        Generalized-Factorial / Primorial-Primes-Seeker                        ");
    printf("%s\n","                             Version 1.7.1 CUDA by A.P. Dec 2026                             ");
}

int run_selftest() {
    struct TestCase { const char* expr; uint32_t witness; bool want_prp; };
    const TestCase cases[] = {
        {"1*11!+1", 2, true},
        {"1*12!-1", 2, true},
        {"1*11#+1", 2, true},
        {"1*13#-1", 2, true},
        {"170*2!+1", 2, true},   // 341 base-2 pseudoprime
        {"1*27!+1", 2, true},    // known factorial prime
        {"1*37#-1", 2, false},
        {"1*100!+1", 3, false},
        {"1*200!-1", 255, false},
        {"1*500#+1", 2, false},
        {"30!/7-1", 2, false},
        {"100!/13+1", 5, false},
        {"300#/17-1", 2, false},
        {"1*600!+1", 2, false},  // ~4680 bits (exercises GPU Newton inverse + graphs4!)
    };
    size_t checks = 0;
    for (const auto& tc : cases) {
        Expression e = parse(tc.expr);
        cpp_int n = modulus(e), exponent = n - 1;
        uint64_t bits = boost::multiprecision::msb(exponent) + 1;
        Montgomery gpu(n, tc.witness, true, 256);
        for (uint64_t done = 0; done < bits; ++done)
            gpu.step(boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - done)));
        cpp_int res = gpu.decode();
        cpp_int exp_v = boost::multiprecision::powm(cpp_int(tc.witness), exponent, n);
        if (res != exp_v)
            throw std::runtime_error(std::string("GFPPS selftest residue mismatch on ") + tc.expr);
        if ((res == 1) != tc.want_prp)
            throw std::runtime_error(std::string("GFPPS selftest PRP verdict mismatch on ") + tc.expr);
        // Also test checkpoint roundtrip (ext 15-bit radix) halfway through
        if (bits >= 64) {
            uint64_t half = bits / 2;
            Montgomery g1(n, tc.witness, true, 256);
            for (uint64_t d = 0; d < half; ++d) g1.step(boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - d)));
            auto ckpt_digits = g1.get();
            Montgomery g2(n, tc.witness, false, 256);
            g2.set(ckpt_digits);
            for (uint64_t d = half; d < bits; ++d) g2.step(boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - d)));
            if (g2.decode() != exp_v)
                throw std::runtime_error(std::string("GFPPS selftest checkpoint roundtrip mismatch on ") + tc.expr);
        }
        ++checks;
    }
    // Multi-pass large-modulus prefix checks covering om=1 (m=4096), om=3 (m=6144), om=5 (m=10240), top_fused & nb>1!
    for (const char* big_expr : {"1*8000!+1", "1*10000!+1", "1*16000!+1"}) {
        Expression e = parse(big_expr);
        cpp_int n = modulus(e), exponent = n - 1;
        uint64_t bits = boost::multiprecision::msb(exponent) + 1;
        constexpr uint64_t prefix_bits = 64;
        Montgomery gpu(n, 2, true, 256);
        for (uint64_t d = 0; d < prefix_bits; ++d)
            gpu.step(boost::multiprecision::bit_test(exponent, static_cast<unsigned>(bits - 1 - d)));
        cpp_int res = gpu.decode();
        cpp_int exp_v = boost::multiprecision::powm(cpp_int(2), exponent >> static_cast<unsigned>(bits - prefix_bits), n);
        if (res != exp_v)
            throw std::runtime_error(std::string("GFPPS multi-pass selftest mismatch on ") + big_expr);
        ++checks;
    }
    std::cout << "GFPPS_SELFTEST_PASS cases=" << checks << " (signed/unsigned 2.5-conv, om=1/3/5 multi-pass, witnesses 2..255, quotient, checkpoint roundtrip)\n";
    return 0;
}

int run(int argc,char** argv) {
    if(argc==2&&std::string(argv[1])=="--capabilities"){
        std::cout<<"{\"program\":\"GFPPS\",\"version\":\""<<kVersion<<"\",\"features\":[\"gfpps-division-v1\",\"layout-cache-v2\"],\"checkpoints\":[\"GFPPS001\",\"GFPPS002\"]}\n";return 0;
    }
    if(argc==2&&std::string(argv[1])=="--version"){
        std::cout<<"GFPPS "<<kVersion<<" CUDA (Dec 2026)\n";return 0;
    }
    if(argc==2&&std::string(argv[1])=="--selftest"){
        return run_selftest();
    }
    std::string expression,checkpoint,stop_file; uint32_t witness=2; uint64_t max_bits=0,every=100000,progress=100000;
    bool resume=false,verify=false,graphs=true,print_residue=false,help=false,interval_given=false,inspect=false,print_value=false;
    int blocks=256;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        auto next=[&]()->std::string { if(++i>=argc) throw std::runtime_error("missing value for "+arg); return argv[i]; };
        if(arg=="--check") expression=next();
        else if(arg=="--witness") { uint64_t v=number(next()); if(v<2||v>255) throw std::runtime_error("witness must be 2..255"); witness=uint32_t(v); }
        else if(arg=="--max-bits") max_bits=number(next());
        else if(arg=="--checkpoint") checkpoint=next();
        else if(arg=="--stop-file") stop_file=next();
        else if(arg=="--checkpoint-every-bits") { every=number(next()); interval_given=true; }
        else if(arg=="--progress-every-bits") { progress=number(next()); if(!progress) throw std::runtime_error("progress interval must be positive"); }
        else if(arg=="--resume-checkpoint") resume=true;
        else if(arg=="--verify-cpp-int") verify=true;
        else if(arg=="--no-graphs") graphs=false;
        else if(arg=="--print-residue") print_residue=true;
        else if(arg=="--construct-only") inspect=true;
        else if(arg=="--print-value") print_value=true;
        else if(arg=="--force-ntt-blocks") { uint64_t v=number(next()); if(v<1||v>4096) throw std::runtime_error("blocks must be 1..4096"); blocks=int(v); }
        else if(arg=="--version") { std::cout<<"GFPPS "<<kVersion<<" CUDA (Dec 2026)\n"; return 0; }
        else if(arg=="--selftest") { return run_selftest(); }
        else if(arg=="-h" || arg=="--help") help=true;
        else throw std::runtime_error("unknown option: "+arg);
    }
    if(help || expression.empty()) {
        display_banner();
        std::cout<<"  GFPPS --check \"k*n!+/-1\" [options]\n  GFPPS --check \"k*n#+/-1\" [options]\n"
                 <<"n# = product of all primes <= n; 0! = 0# = 1. Quote the expression.\n"
                 <<"Single-factor removal: --check 'n!/d+/-1' or 'n#/q+/-1' (optional k*).\n"
                 <<"Factorial: 2<=d<n; primorial: prime q below its largest prime factor.\n"
                 <<"The sieve excludes q=2; explicit n#/2 checks detect even candidates.\n"
                 <<" --construct-only [--print-value] constructs exactly without using the GPU.\n"
                 <<"Options: --witness 2..255 (default 2), --max-bits N (0=full),\n"
                 <<" --checkpoint FILE --checkpoint-every-bits N --resume-checkpoint,\n"
                 <<" --stop-file FILE requests a safe checkpoint and interruption.\n"
                 <<" --progress-every-bits N (default 100000) --force-ntt-blocks N --no-graphs,\n"
                 <<" --verify-cpp-int (explicit, <=8192-bit N), --print-residue, --selftest, --version.\n"
                 <<"Env: PRIMESEEKER_LAYOUT_CACHE=<file|dir>; PRIMESEEKER_LAYOUT_MODE=serial|mps\n"
                 <<"Fermat PRP only, not a primality proof. Independently verify important results.\n";
        return 0;
    }
    if(resume && checkpoint.empty()) throw std::runtime_error("resume requires --checkpoint");
    if(interval_given && checkpoint.empty()) throw std::runtime_error("checkpoint interval requires --checkpoint");
    if(checkpoint.empty()) std::cout<<"checkpoint: disabled; use --checkpoint FILE to enable save/resume\n";
    else std::cout<<"checkpoint: enabled, periodic_bits="<<every<<", file="<<checkpoint<<"\n";
    auto started=std::chrono::steady_clock::now(); Expression e=parse(expression);
    std::cout<<"GFPPS "<<kVersion<<": N="<<e.text()<<", witness="<<witness<<"; constructing modulus\n";
    cpp_int n=modulus(e), exponent=n-1;
    uint64_t bits=boost::multiprecision::msb(exponent)+1;
    unsigned nbits=boost::multiprecision::msb(n)+1;
    const unsigned log_shift=nbits>53?nbits-53:0;
    const double top=static_cast<double>(n>>log_shift);
    const uint64_t decimal_estimate=static_cast<uint64_t>(std::floor(std::log10(top)+log_shift*std::log10(2.0)))+1;
    std::cout<<"modulus: bits="<<nbits<<", digits_estimate="<<decimal_estimate
             <<", construction_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";
    if(inspect){if(print_value){if(nbits>8192)throw std::runtime_error("print-value capped at 8192 bits");std::cout<<"value="<<n<<"\n";}return 0;}
    if(print_value)throw std::runtime_error("print-value requires --construct-only");
    if(verify && nbits>8192) throw std::runtime_error("explicit cpp_int verification capped at 8192 bits");
    if(n==2) { std::cout<<"gfpps-check: N="<<e.text()<<", result=PRP, reason=trivial-prime-2\n"; return 0; }
    if((n&1)==0) { std::cout<<"gfpps-check: N="<<e.text()<<", result=COMPOSITE, factor=2\n"; return 0; }
    uint32_t g=std::gcd(witness,static_cast<uint32_t>(n%witness));
    if(g>1) { if(n==g) throw std::runtime_error("invalid witness: divisible by candidate");
        std::cout<<"gfpps-check: N="<<e.text()<<", result=COMPOSITE, factor="<<g<<"\n"; return 0; }
    if(print_residue && nbits>8192) throw std::runtime_error("print-residue capped at 8192 bits");
    uint64_t done=0;
    const auto path=std::filesystem::u8path(checkpoint);
    const auto stop_path=stop_file.empty()?std::filesystem::path():std::filesystem::u8path(stop_file);
    std::array<uint8_t,32> cached_nh{};
    const bool need_nh=!checkpoint.empty();
    if(need_nh) cached_nh=modulus_hash(n);
    std::vector<uint32_t> saved_digits;
    if(resume) {
        const unsigned needed=(witness==2u)?(nbits+1):(boost::multiprecision::msb(n*witness)+1);
        const int m=int((needed+BITS-1)/BITS);
        const cpp_int r=cpp_int(1)<<(BITS*m);
        auto saved=read_checkpoint(path,e,witness,n,cached_nh,bits,m,r);
        done=saved.first; saved_digits=std::move(saved.second);
    } else if(!checkpoint.empty() && std::filesystem::exists(path)) {
        throw std::runtime_error("checkpoint exists; use --resume-checkpoint or another path");
    }
    Montgomery gpu(n,witness,graphs,blocks);
    if(resume) {
        gpu.set(saved_digits);
        std::cout<<"checkpoint: resumed, processed_bits="<<done<<"/"<<bits<<"\n";
    }
    auto save=[&](const char* reason) {
        if(!checkpoint.empty()) {
            auto digits=gpu.get();
            if(from_limbs(digits)>=n) throw std::runtime_error("refusing noncanonical checkpoint");
            atomic_write(path,checkpoint_data(e,witness,n,cached_nh,bits,done,digits));
            std::cout<<"checkpoint: saved, processed_bits="<<done<<", reason="<<reason<<"\n";
        }
    };
    if(!resume) save("initial");
    uint64_t start_done=done,limit=max_bits?std::min(bits,done+std::min(max_bits,bits-done)):bits;
    uint64_t last_saved=done,last_progress=done;
    const uint64_t pace_step=std::max<uint64_t>(64, gpu.pace_bits());
    uint64_t next_pace=done+pace_step;
    // Pre-export exponent bits to compact uint64_t words for O(1) 64-bit run detection (n!+/-1 trailing 0/1 runs!)
    std::vector<uint64_t> exp_words;
    export_bits(exponent, std::back_inserter(exp_words), 64, false);
    auto get_exp_bit=[&](uint64_t idx)->bool {
        const uint64_t pos=bits-1-idx;
        const size_t w=static_cast<size_t>(pos>>6);
        return (w<exp_words.size()) && (((exp_words[w]>>(pos&63u))&1ull)!=0ull);
    };
    auto check_stop_file=[&]()->bool {
        if(stop_file.empty()) return false;
        std::error_code ec;
        return std::filesystem::exists(stop_path, ec);
    };
    auto exp_started=std::chrono::steady_clock::now();
    while(done<limit && !stop_requested.load(std::memory_order_relaxed)) {
        // Fast 64-bit constant run path when aligned on 64-bit exponent word boundary and >= 64 bits remain
        const uint64_t rem_to_limit=limit-done;
        const uint64_t pos=bits-1-done;
        bool advanced64=false;
        if(rem_to_limit>=64 && ((pos&63u)==63u) && (done+64<=next_pace)) {
            const uint64_t next_prog_at=last_progress+progress;
            const uint64_t next_ckpt_at=(!checkpoint.empty()&&every)?(last_saved+every):UINT64_MAX;
            if(done+64<=next_prog_at && done+64<=next_ckpt_at) {
                const uint64_t wval=exp_words[static_cast<size_t>(pos>>6)];
                if((wval==0ull || wval==UINT64_MAX) && gpu.step64(wval!=0ull)) {
                    done+=64;
                    advanced64=true;
                }
            }
        }
        if(!advanced64) {
            gpu.step(get_exp_bit(done));
            ++done;
        }
        const bool report_due=done-last_progress>=progress;
        const bool checkpoint_due=!checkpoint.empty() && every && done-last_saved>=every;
        if(done==limit || report_due || checkpoint_due) {
            gpu.check();
            if(checkpoint_due) { save("periodic"); last_saved=done; }
            if(report_due || done==limit) {
                double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-exp_started).count();
                double eta=done>start_done?seconds*(bits-done)/(done-start_done):0;
                std::cout<<"progress: "<<std::fixed<<std::setprecision(2)<<100.0*done/bits<<"%, bits="<<done<<"/"<<bits
                         <<", elapsed_s="<<seconds<<", eta_s="<<eta<<"\n";
                last_progress=done;
            }
            next_pace=done+pace_step;
        } else if(done>=next_pace) {
            // Zero-bubble double-buffered event pacing: keeps GPU 100% fed while polling stop_file/SIGINT!
            gpu.pace();
            next_pace=done+pace_step;
            if(check_stop_file()) { stop_requested.store(true, std::memory_order_relaxed); break; }
        }
    }
    gpu.check();
    const bool interrupted=stop_requested.load() && (done<bits);
    save(interrupted?"interrupt":done==bits?"complete":"partial");
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-exp_started).count();
    cpp_int residue=gpu.decode();
    if(verify) {
        cpp_int prefix=exponent>>(bits-done);
        cpp_int expected=boost::multiprecision::powm(cpp_int(witness),prefix,n);
        if(residue!=expected) throw std::runtime_error("independent cpp_int residue mismatch");
    }
    auto checksum0=static_cast<uint32_t>(residue%1000000007), checksum1=static_cast<uint32_t>(residue%1000000009);
    std::cout<<"gfpps-check: N="<<e.text()<<", witness="<<witness<<", processed_bits="<<done<<"/"<<bits
             <<", exponentiation_seconds="<<std::setprecision(6)<<elapsed
             <<", total_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
             <<", checksum="<<checksum0<<":"<<checksum1<<", verification="<<(verify?"cpp_int-match":"not-requested")
             <<", result="<<(interrupted?"INTERRUPTED":done<bits?"PARTIAL":residue==1?"PRP":"COMPOSITE")<<"\n";
    if(print_residue) std::cout<<"residue="<<residue<<"\n";
    return interrupted?130:0;
}
} // namespace gfpps
#include "console_utf8.hpp"

int main(int argc,char** argv) {
    prp_console::initialize_utf8_output();
    std::cout.setf(std::ios::unitbuf); std::cerr.setf(std::ios::unitbuf);
    std::signal(SIGINT,gfpps::signal_handler); std::signal(SIGTERM,gfpps::signal_handler);
#ifdef _WIN32
    SetConsoleCtrlHandler(gfpps::console_handler,TRUE);
#endif
    try {
#ifdef _WIN32
        int count=0; LPWSTR* wide=CommandLineToArgvW(GetCommandLineW(),&count);
        if(!wide) throw std::runtime_error("cannot read Unicode command line");
        std::vector<std::string> utf8;
        try {
            for(int i=0;i<count;++i) {
                int length=WideCharToMultiByte(CP_UTF8,0,wide[i],-1,nullptr,0,nullptr,nullptr);
                if(length<1) throw std::runtime_error("invalid Unicode argument");
                std::string arg(static_cast<size_t>(length),'\0');
                if(!WideCharToMultiByte(CP_UTF8,0,wide[i],-1,arg.data(),length,nullptr,nullptr)) throw std::runtime_error("argument conversion failed");
                arg.resize(static_cast<size_t>(length)-1); utf8.push_back(std::move(arg));
            }
        } catch(...) { LocalFree(wide); throw; }
        LocalFree(wide); std::vector<char*> args;
        for(auto& arg:utf8) args.push_back(arg.data());
        return gfpps::run(count,args.data());
#else
        return gfpps::run(argc,argv);
#endif
    }
    catch(const std::exception& e) { std::cerr<<"error: "<<e.what()<<"\n"; return gfpps::stop_requested.load()?130:1; }
}
