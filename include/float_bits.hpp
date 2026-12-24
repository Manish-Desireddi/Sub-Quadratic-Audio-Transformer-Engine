/*
 * Copyright (c) 2026 Manish. All rights reserved.
 *
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#pragma once

#include <cstdint>
#include <cstring>

// Float classification on the bit pattern. The kernels are compiled with fast-math, which lets the
// compiler assume NaN and inf never occur and delete std::isfinite, including in inline headers.
namespace subq {

// memcpy instead of std::bit_cast: the manylinux2014 toolchain (GCC 10) does not provide it.
inline std::uint32_t float_bits(float x) {
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

inline std::uint64_t float_bits(double x) {
    std::uint64_t bits;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

// NaN and inf are exactly the values with an all-ones exponent.
inline bool is_finite(float x) { return (float_bits(x) & 0x7F800000u) != 0x7F800000u; }

}  // namespace subq
