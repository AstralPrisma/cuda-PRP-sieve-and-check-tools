// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <memory>
#include <vector>

namespace catena_baseb {
using boost::multiprecision::cpp_int;

class IBaseBEngine {
public:
    virtual ~IBaseBEngine() = default;
    virtual int size() const = 0;
    virtual const cpp_int& r() const = 0;
    virtual uint32_t pace_bits() const = 0;
    virtual void set_ext_mont(const cpp_int& mont_val) = 0;
    virtual bool prepare_win64(const std::vector<uint64_t>& exp_msb_words, uint32_t start_bit) = 0;
    virtual void set_win64_cursor(uint32_t bit_pos) = 0;
    virtual bool step_win64() = 0;
    virtual void step(bool multiply) = 0;
    virtual void pace() = 0;
    virtual void check() = 0;
    virtual cpp_int decode() = 0;
    virtual cpp_int get_ext_mont() = 0;
};

bool baseb_supports(uint64_t x, uint64_t terms, int step_d, uint32_t witness = 2);
std::unique_ptr<IBaseBEngine> create_baseb_engine(uint64_t x, int step_d, int sign_c, const cpp_int& modulus,
                                                  uint32_t witness, bool use_graphs, uint32_t ext_bits);
} // namespace catena_baseb
