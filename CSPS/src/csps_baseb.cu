// SPDX-License-Identifier: GPL-2.0-or-later
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#define FAST_REDC_NTT_PLANES_ONLY 1
#include "catena_baseb_iface.hpp"
#include "catena_baseb_engine.cuh"

namespace catena_baseb {

class BaseBEngineAdapter final : public IBaseBEngine {
    CatenaBaseBEngine eng_;
public:
    BaseBEngineAdapter(uint64_t x, int step_d, int sign_c, const cpp_int& modulus,
                       uint32_t witness, bool use_graphs, uint32_t ext_bits)
        : eng_(x, step_d, sign_c, modulus, witness, use_graphs, ext_bits) {}
    int size() const override { return eng_.size(); }
    const cpp_int& r() const override { return eng_.r(); }
    uint32_t pace_bits() const override { return eng_.pace_bits(); }
    void set_ext_mont(const cpp_int& mont_val) override { eng_.set_ext_mont(mont_val); }
    bool prepare_win64(const std::vector<uint64_t>& exp_msb_words, uint32_t start_bit) override { return eng_.prepare_win64(exp_msb_words, start_bit); }
    void set_win64_cursor(uint32_t bit_pos) override { eng_.set_win64_cursor(bit_pos); }
    bool step_win64() override { return eng_.step_win64(); }
    void step(bool multiply) override { eng_.step(multiply); }
    void pace() override { eng_.pace(); }
    void check() override { eng_.check(); }
    cpp_int decode() override { return eng_.decode(); }
    cpp_int get_ext_mont() override { return eng_.get_ext_mont(); }
};

bool baseb_supports(uint64_t x, uint64_t terms, int step_d, uint32_t witness) {
    return CatenaBaseBEngine::supports(x, terms, step_d, witness);
}

std::unique_ptr<IBaseBEngine> create_baseb_engine(uint64_t x, int step_d, int sign_c, const cpp_int& modulus,
                                                  uint32_t witness, bool use_graphs, uint32_t ext_bits) {
    return std::make_unique<BaseBEngineAdapter>(x, step_d, sign_c, modulus, witness, use_graphs, ext_bits);
}

} // namespace catena_baseb
