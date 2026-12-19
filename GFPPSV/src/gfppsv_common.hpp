// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 AstralPrisma (A.P.).
// Shared lifecycle, version, and lock-free signal state for GFPPSV.
#pragma once
#include <atomic>

namespace gfppsv {

constexpr const char* APP_VERSION = "1.0";
constexpr const char* APP_DATE = "Dec 2026";

inline std::atomic<bool>& stop_flag() noexcept {
    static std::atomic<bool> flag{false};
    static_assert(std::atomic<bool>::is_always_lock_free, "signal flag must be lock-free");
    return flag;
}

inline void request_stop() noexcept {
    stop_flag().store(true, std::memory_order_relaxed);
}

inline bool is_stop_requested() noexcept {
    return stop_flag().load(std::memory_order_relaxed);
}

inline void reset_stop_flag() noexcept {
    stop_flag().store(false, std::memory_order_relaxed);
}

} // namespace gfppsv
