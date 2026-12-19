// Intentionally included twice with distinct ghcwps namespaces.
// SPDX-License-Identifier: GPL-2.0-or-later
// GHCWPS, Copyright (C) 2026 AstralPrisma (A.P.).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include "fast_montgomery_core.cuh"
#include "sha256.hpp"
#include "ghcw_model.hpp"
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
#ifndef GHCWPS_FUSED_RELAX
#define GHCWPS_FUSED_RELAX 1
#endif
#if GHCWPS_FUSED_RELAX != 0 && GHCWPS_FUSED_RELAX != 1
#error GHCWPS_FUSED_RELAX must be 0 or 1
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

void display_banner();
namespace ghcwps {
using boost::multiprecision::cpp_int;
using fast_redc::ck;
inline void cuda_check(cudaError_t e, const char* m) { fast_redc::ck(e, m); }
constexpr char kVersion[]="2.0";
#ifndef GHCWPS_RADIX_BITS
#define GHCWPS_RADIX_BITS 15
#endif
static_assert(GHCWPS_RADIX_BITS==15||GHCWPS_RADIX_BITS==18||GHCWPS_RADIX_BITS==21,"supported compiled radix");
constexpr uint32_t BITS=GHCWPS_RADIX_BITS, BASE=1u<<BITS, MASK=BASE-1;
constexpr const char* CHECKPOINT_MAGIC=BITS==15?"GHCWPS01":BITS==18?"GHCW18A1":"GHCW21A1";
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
    void set(const std::vector<uint32_t>& v) {
        if(v.size()!=size_t(eng_.size())) throw std::runtime_error("state limb count mismatch");
        eng_.set_canonical(from_limbs(v));
    }
    void step(bool multiply) { eng_.step(multiply); }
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
using Expression=ghcw_model::Expression;
Expression parse(const std::string& text) { return ghcw_model::parse(text); }
cpp_int modulus(const Expression& e) {
    return ghcw_model::modulus(e,[]{return stop_requested.load(std::memory_order_relaxed);});
}

std::array<uint8_t,32> digest(const std::vector<uint8_t>& data) {
    CheckpointSha256 h; h.update(data.data(),data.size()); return h.final();
}
std::array<uint8_t,32> modulus_hash(const cpp_int& n) {
    std::vector<uint8_t> bytes; export_bits(n,std::back_inserter(bytes),8,false); return digest(bytes);
}
void append64(std::vector<uint8_t>& out,uint64_t x) { for(int j=0;j<8;++j) out.push_back(uint8_t(x>>(j*8))); }
std::vector<uint8_t> checkpoint_data(const Expression& e,uint32_t witness,const cpp_int& n,
                                    uint64_t bits,uint64_t done,const std::vector<uint32_t>& v) {
    std::vector<uint8_t> out(CHECKPOINT_MAGIC,CHECKPOINT_MAGIC+8);
    for(uint64_t x:{uint64_t(1),uint64_t(3),e.b,e.n,uint64_t(e.c+1),uint64_t(witness),uint64_t(v.size()),
                    uint64_t(boost::multiprecision::msb(n)+1),bits,done}) append64(out,x);
    auto nh=modulus_hash(n); out.insert(out.end(),nh.begin(),nh.end());
    for(uint32_t x:v) for(int j=0;j<4;++j) out.push_back(uint8_t(x>>(j*8)));
    auto hash=digest(out); out.insert(out.end(),hash.begin(),hash.end()); return out;
}
void atomic_write(const std::filesystem::path& path,const std::vector<uint8_t>& data) {
    auto temp=path;
#ifdef _WIN32
    temp+=".tmp."+std::to_string(GetCurrentProcessId());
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
    if(!ok) throw std::runtime_error("checkpoint write/flush failed; previous checkpoint kept");
#ifdef _WIN32
    if(!MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("checkpoint replace failed; previous checkpoint kept");
#else
    if(std::rename(temp.c_str(),path.c_str())!=0) throw std::runtime_error("checkpoint replace failed");
    auto parent=path.parent_path(); if(parent.empty()) parent=".";
    int fd=open(parent.c_str(),O_RDONLY|O_DIRECTORY); if(fd>=0){ fsync(fd); close(fd); }
#endif
}
std::pair<uint64_t,std::vector<uint32_t>> read_checkpoint(const std::filesystem::path& path,
        const Expression& e,uint32_t witness,const cpp_int& n,uint64_t bits,int m,const cpp_int& r) {
    uint64_t size=std::filesystem::file_size(path);
    if(size!=152+uint64_t(m)*4 || m<1 || m>int(MAX_LIMBS)) throw std::runtime_error("checkpoint length/limb mismatch");
    std::ifstream input(path,std::ios::binary); std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if(!input.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) throw std::runtime_error("checkpoint read failed");
    std::array<uint8_t,32> saved{}; std::copy(bytes.end()-32,bytes.end(),saved.begin()); bytes.resize(bytes.size()-32);
    if(digest(bytes)!=saved) throw std::runtime_error("checkpoint SHA-256 mismatch");
    if(std::memcmp(bytes.data(),CHECKPOINT_MAGIC,8)!=0) throw std::runtime_error("checkpoint radix/format mismatch");
    size_t pos=8;
    auto take64=[&](){ uint64_t x=0; for(int j=0;j<8;++j) x|=uint64_t(bytes[pos++])<<(8*j); return x; };
    for(uint64_t want:{uint64_t(1),uint64_t(3),e.b,e.n,uint64_t(e.c+1),uint64_t(witness),uint64_t(m),
                       uint64_t(boost::multiprecision::msb(n)+1),bits})
        if(take64()!=want) throw std::runtime_error("checkpoint parameters do not match");
    uint64_t done=take64(); if(done>bits) throw std::runtime_error("checkpoint progress out of range");
    auto nh=modulus_hash(n); if(!std::equal(nh.begin(),nh.end(),bytes.begin()+pos)) throw std::runtime_error("checkpoint modulus mismatch"); pos+=32;
    std::vector<uint32_t> v(m);
    for(auto& x:v) { x=0; for(int j=0;j<4;++j) x|=uint32_t(bytes[pos++])<<(j*8); if(x>=BASE) throw std::runtime_error("checkpoint digit out of range"); }
    cpp_int value=from_limbs(v); if(value>=n || (done==0 && value!=r%n)) throw std::runtime_error("checkpoint residue not canonical/initial");
    return {done,std::move(v)};
}

int run(int argc,char** argv,const cpp_int* precomputed_n=nullptr) {
    if(argc==2 && std::string(argv[1])=="--version"){std::cout<<"GHCWPS "<<kVersion<<"\n";return 0;}
    std::string expression,checkpoint; uint32_t witness=2; uint64_t max_bits=0,every=100000,progress=100000;
    bool resume=false,verify=false,graphs=true,print_residue=false,help=false,interval_given=false,cpu_reference=false;
    // Validated parallel NTT profile; the CLI can still override this limit.
    int blocks=256;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        auto next=[&]()->std::string { if(++i>=argc) throw std::runtime_error("missing value for "+arg); return argv[i]; };
        if(arg=="--check") expression=next();
        else if(arg=="--witness") { uint64_t v=number(next()); if(v<2||v>255) throw std::runtime_error("witness must be 2..255"); witness=uint32_t(v); }
        else if(arg=="--max-bits") max_bits=number(next());
        else if(arg=="--checkpoint") checkpoint=next();
        else if(arg=="--checkpoint-every-bits") { every=number(next()); interval_given=true; }
        else if(arg=="--progress-every-bits") { progress=number(next()); if(!progress) throw std::runtime_error("progress interval must be positive"); }
        else if(arg=="--resume-checkpoint") resume=true;
        else if(arg=="--verify-cpp-int") verify=true;
        else if(arg=="--cpu-reference") cpu_reference=true;
        else if(arg=="--no-graphs") graphs=false;
        else if(arg=="--print-residue") print_residue=true;
        else if(arg=="--force-ntt-blocks") { uint64_t v=number(next()); if(v<1||v>4096) throw std::runtime_error("blocks must be 1..4096"); blocks=int(v); }
        else if(arg=="-h" || arg=="--help") help=true;
        else throw std::runtime_error("unknown option: "+arg);
    }
    if(help || expression.empty()) {
        ::display_banner();
        std::cout << "GHCWPS --check \"b^n*n^b+/-1\" [options]\n"
                  << "2<=b,n<=4294967295; decimal integers; quote the expression.\n"
                  << "--witness 2..255 --max-bits N --checkpoint FILE\n"
                  << "--checkpoint-every-bits N --resume-checkpoint\n"
                  << "--progress-every-bits N (default100000) --force-ntt-blocks N\n"
                  << "--no-graphs --verify-cpp-int --print-residue\n"
                  << "--radix-bits auto|15|18|21 (default auto; checkpoint format preserved)\n"
                  << "--cpu-reference (test-only, <=8192 bits, no CUDA calls)\n"
                  << "Fermat PRP only, not a primality proof.\n";
        return 0;
    }
    if(resume && checkpoint.empty()) throw std::runtime_error("resume requires --checkpoint");
    if(interval_given && checkpoint.empty()) throw std::runtime_error("checkpoint interval requires --checkpoint");
    if(checkpoint.empty()) std::cout<<"checkpoint: disabled; use --checkpoint FILE to enable save/resume\n";
    else std::cout<<"checkpoint: enabled, periodic_bits="<<every<<", file="<<checkpoint<<"\n";
    auto started=std::chrono::steady_clock::now(); Expression e=parse(expression);
    std::cout<<"GHCWPS "<<kVersion<<": N="<<e.text()<<", witness="<<witness<<"; constructing modulus\n";
    auto algebraic=ghcw_model::composite_reason(e);
    if(!algebraic.empty() && !resume && !cpu_reference) {
        std::cout<<"ghcwps-check: N="<<e.text()<<", result=COMPOSITE, reason="<<algebraic<<"\n";return 0;
    }
    cpp_int n=precomputed_n ? *precomputed_n : ghcwps::modulus(e), exponent=n-1;
    uint64_t bits=boost::multiprecision::msb(exponent)+1;
    unsigned nbits=boost::multiprecision::msb(n)+1;
    const unsigned log_shift=nbits>53?nbits-53:0;
    const double top=static_cast<double>(n>>log_shift);
    const uint64_t decimal_estimate=static_cast<uint64_t>(std::floor(std::log10(top)+log_shift*std::log10(2.0)))+1;
    std::cout<<"modulus: bits="<<nbits<<", digits_estimate="<<decimal_estimate
             <<", construction_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";
    if(verify && nbits>8192) throw std::runtime_error("explicit cpp_int verification capped at 8192 bits");
    if(n==2) { std::cout<<"ghcwps-check: N="<<e.text()<<", result=PRP, reason=trivial-prime-2\n"; return 0; }
    if((n&1)==0) { std::cout<<"ghcwps-check: N="<<e.text()<<", result=COMPOSITE, factor=2\n"; return 0; }
    uint32_t g=std::gcd(witness,static_cast<uint32_t>(n%witness));
    if(g>1) { if(n==g) throw std::runtime_error("invalid witness: divisible by candidate");
        std::cout<<"ghcwps-check: N="<<e.text()<<", result=COMPOSITE, factor="<<g<<"\n"; return 0; }
    if(print_residue && nbits>8192) throw std::runtime_error("print-residue capped at8192bits");
    uint64_t done=0;
    const auto path=std::filesystem::u8path(checkpoint);
    std::vector<uint32_t> saved_digits;
    if(resume) {
        const unsigned needed=boost::multiprecision::msb(n*witness)+1;
        const int m=int((needed+BITS-1)/BITS);
        const cpp_int r=cpp_int(1)<<(BITS*m);
        auto saved=read_checkpoint(path,e,witness,n,bits,m,r);
        done=saved.first; saved_digits=std::move(saved.second);
    } else if(!checkpoint.empty() && std::filesystem::exists(path)) {
        throw std::runtime_error("checkpoint exists; use --resume-checkpoint or another path");
    }
    if(cpu_reference) {
        if(nbits>8192) throw std::runtime_error("CPU reference capped at8192bits");
        const unsigned needed=boost::multiprecision::msb(n*witness)+1;
        const int m=int((needed+BITS-1)/BITS);const cpp_int r=cpp_int(1)<<(BITS*m);
        cpp_int value=1;
        // R inverse modulo an odd, possibly composite N: extended Euclid.
        if(resume) {
            cpp_int a=r,b=n,x=1,y=0;
            while(b!=0) {cpp_int q=a/b,rem=a-q*b,t=x-q*y;a=b;b=rem;x=y;y=t;}
            if(a!=1)throw std::runtime_error("invalid radix inverse");
            value=(from_limbs(saved_digits)*((x%n+n)%n))%n;
        }
        uint64_t limit=max_bits?std::min(bits,done+std::min(max_bits,bits-done)):bits;
        while(done<limit && !stop_requested.load()) {
            value=(value*value)%n;
            if(boost::multiprecision::bit_test(exponent,unsigned(bits-1-done)))value=value*witness%n;
            ++done;
        }
        if(!checkpoint.empty())atomic_write(path,checkpoint_data(e,witness,n,bits,done,limbs(value*r%n,m)));
        std::cout<<"ghcwps-check: N="<<e.text()<<", processed_bits="<<done<<"/"<<bits
                 <<", backend=cpu-reference, result="<<(done<bits?"PARTIAL":value==1?"PRP":"COMPOSITE")<<"\n";
        if(print_residue)std::cout<<"residue="<<value<<"\n";
        return stop_requested.load()?130:0;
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
            atomic_write(path,checkpoint_data(e,witness,n,bits,done,digits));
            std::cout<<"checkpoint: saved, processed_bits="<<done<<", reason="<<reason<<"\n";
        }
    };
    if(!resume) save("initial");
    uint64_t start_done=done,limit=max_bits?std::min(bits,done+std::min(max_bits,bits-done)):bits;
    uint64_t last_saved=done,last_progress=done;
    auto exp_started=std::chrono::steady_clock::now();
    while(done<limit && !stop_requested.load(std::memory_order_relaxed)) {
        gpu.step(boost::multiprecision::bit_test(exponent,static_cast<unsigned>(bits-1-done)));
        ++done;
        const bool report_due=done-last_progress>=progress;
        const bool checkpoint_due=!checkpoint.empty() && every && done-last_saved>=every;
        if((done-start_done)%2048==0 || done==limit || report_due || checkpoint_due) {
            gpu.check();
            if(checkpoint_due) { save("periodic"); last_saved=done; }
            if(report_due || done==limit) {
                double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-exp_started).count();
                double eta=done>start_done?seconds*(bits-done)/(done-start_done):0;
                std::cout<<"progress: "<<std::fixed<<std::setprecision(2)<<100.0*done/bits<<"%, bits="<<done<<"/"<<bits
                         <<", elapsed_s="<<seconds<<", eta_s="<<eta<<"\n";
                last_progress=done;
            }
        }
    }
    gpu.check(); bool interrupted=stop_requested.load();
    save(interrupted?"interrupt":done==bits?"complete":"partial");
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-exp_started).count();
    cpp_int residue=gpu.decode();
    if(verify) {
        cpp_int prefix=exponent>>(bits-done);
        cpp_int expected=boost::multiprecision::powm(cpp_int(witness),prefix,n);
        if(residue!=expected) throw std::runtime_error("independent cpp_int residue mismatch");
    }
    auto checksum0=static_cast<uint32_t>(residue%1000000007), checksum1=static_cast<uint32_t>(residue%1000000009);
    std::cout<<"ghcwps-check: N="<<e.text()<<", witness="<<witness<<", processed_bits="<<done<<"/"<<bits
             <<", exponentiation_seconds="<<std::setprecision(6)<<elapsed
             <<", total_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
             <<", checksum="<<checksum0<<":"<<checksum1<<", verification="<<(verify?"cpp_int-match":"not-requested")
             <<", result="<<(interrupted?"INTERRUPTED":done<bits?"PARTIAL":residue==1?"PRP":"COMPOSITE")<<"\n";
    if(print_residue) std::cout<<"residue="<<residue<<"\n";
    return interrupted?130:0;
}
} // namespace ghcwps
