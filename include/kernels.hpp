/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.  
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cmath>
#include <limits>

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

namespace subq {

// Step count of one scan chunk in the CPU forward pass; also the minimum checkpoint stride of
// the backward pass. Both recurrences are sequential, so the value affects speed and memory,
// not results beyond floating-point summation order.
inline constexpr size_t kAttentionChunkSize = 64;

// True when |x| is zero or subnormal (below the smallest normal value of T).
// Used to flush underflowing recurrence state while preserving legitimate small values.
// Decided on the exponent bits rather than a floating-point compare: under fast-math the
// compiler may lower `abs(x) < min` so that NaN is flushed to zero, hiding poisoned state.
// NaN and inf have an all-ones exponent, so they are never flushed.
template <typename T>
inline bool is_subnormal_or_zero(T x) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    if constexpr (std::is_same_v<T, float>) {
        return (std::bit_cast<std::uint32_t>(x) & 0x7F800000u) == 0u;
    } else {
        return (std::bit_cast<std::uint64_t>(x) & 0x7FF0000000000000ull) == 0ull;
    }
}

template <typename T>
struct AttentionBackwardContext {
    const T* __restrict__ Q;             // [B, L, D] or [B, H, L, D]
    const T* __restrict__ K;             // [B, L, D] or [B, H, L, D]
    const T* __restrict__ V;             // [B, L, D] or [B, H, L, D]
    const T* __restrict__ dO;            // [B, L, D] or [B, H, L, D] (incoming grad)
    T* __restrict__ dQ;                  // [B, L, D] or [B, H, L, D] (output grad wrt Q)
    T* __restrict__ dK;                  // [B, L, D] or [B, H, L, D] (output grad wrt K)
    T* __restrict__ dV;                  // [B, L, D] or [B, H, L, D] (output grad wrt V)
    T raw_decay_w;                       // Learnable unconstrained decay parameter w where gamma = sigmoid(w)
    T* __restrict__ d_raw_decay_w;       // Output grad wrt raw parameter w
    T* __restrict__ d_gamma;             // Output grad wrt gamma
    size_t batch_size;                   // B
    size_t num_heads;                    // H (default 1 if 3D)
    size_t seq_len;                      // L or T
    size_t head_dim;                     // D
    // Initial recurrence state S_{-1} per (batch, head): [B, H, D, D]. nullptr means all zeros.
    // Must match the state the forward pass started from to ensure correct gradient propagation.
    const T* __restrict__ S0 = nullptr;
};

template <typename T>
void subquadratic_attention_backward(AttentionBackwardContext<T>& ctx);

template <typename T>
void run_attention_backward_raw(AttentionBackwardContext<T>& ctx);

template <typename T>
void run_attention_forward_raw(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    T* __restrict__ O, T* __restrict__ S,
    size_t batch, size_t num_heads, size_t seq_len, size_t head_dim, T gamma
);

} // namespace subq
