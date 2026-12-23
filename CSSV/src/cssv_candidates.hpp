// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "cssv_state.hpp"
#include <string>
namespace cssv {
inline void write_candidates(const std::string& path, const Snapshot& state) {
    state_detail::validate(state);
    const auto& c = state.cfg;
    const size_t width = c.both ? 2 : 1;
    auto eligible = [&](size_t i) -> bool {
        const int sign = c.both ? (i & 1 ? 1 : -1) : c.sign;
        const u64 x = c.start + i / width;
        return state.factors[i] == NONE && !(x == 1 && c.terms == 1 && sign == -1);
    };
    size_t count = 0;
    for (size_t i = 0; i < state.factors.size(); ++i) if (eligible(i)) ++count;
    std::string text;
    text.reserve(192 + count * 14 + 80);
    text.append("# CSSV v2 start=");
    append_u64_dec(text, c.start);
    text.append(" end=");
    append_u64_dec(text, c.end);
    text.append(" terms=");
    append_u64_dec(text, c.terms);
    text.append(" step=");
    append_u64_dec(text, c.step);
    text.append(" signs=");
    text.append(c.both ? "both" : (c.sign == 1 ? "plus" : "minus"));
    text.append(" pmin=");
    append_u64_dec(text, c.pmin);
    text.append(" sieved_to=");
    append_u64_dec(text, state.frontier);
    text.append(" count=");
    append_u64_dec(text, count);
    text.push_back('\n');
    for (size_t i = 0; i < state.factors.size(); ++i) {
        if (eligible(i)) {
            const int sign = c.both ? (i & 1 ? 1 : -1) : c.sign;
            append_u64_dec(text, c.start + i / width);
            text.append(sign == 1 ? " +1\n" : " -1\n", 4);
        }
    }
    CheckpointSha256 hash;
    hash.update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    const auto bytes = hash.final();
    static constexpr char hex[] = "0123456789abcdef";
    text.append("#SHA256 ", 8);
    for (uint8_t b : bytes) {
        text.push_back(hex[b >> 4]);
        text.push_back(hex[b & 15]);
    }
    text.push_back('\n');
    state_detail::atomic_write(std::filesystem::u8path(path), reinterpret_cast<const uint8_t*>(text.data()), text.size());
}
} // namespace cssv
