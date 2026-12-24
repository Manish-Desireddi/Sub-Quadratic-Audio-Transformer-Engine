/*
 * Copyright (c) 2026 Manish. All rights reserved.
 *
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#pragma once

#include "attention.hpp"
#include "float_bits.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

// Entry-point checks shared by the forward, feature-map and backward kernels. The kernels
// treat every buffer as raw float memory, so anything that would make that wrong (wrong rank,
// precision, shape, null pointer, unusable decay) must be rejected before the first access.
namespace subq {

[[noreturn]] inline void reject_context(const char* where, const std::string& what) {
    throw std::invalid_argument(std::string(where) + ": " + what);
}

inline void check_tensor(const TensorDescriptor& t, const char* name, const char* where,
                         size_t expected_rank) {
    if (t.dimensions.size() != expected_rank) {
        reject_context(where, std::string(name) + " must have rank " + std::to_string(expected_rank) +
                                  ", got " + std::to_string(t.dimensions.size()));
    }
    for (size_t dim : t.dimensions) {
        if (dim == 0) reject_context(where, std::string(name) + " has a zero-sized dimension");
        if (dim > static_cast<size_t>(INT32_MAX)) {
            reject_context(where, std::string(name) + " dimension exceeds the supported maximum (2^31-1)");
        }
    }
    if (t.data == nullptr) reject_context(where, std::string(name) + " has a null data pointer");
    // Kernels read float memory; FP16/BF16 data would be misread, not converted.
    if (t.precision != PrecisionMode::FP32) {
        reject_context(where, std::string(name) + " must be FP32 (kernels compute in float32)");
    }
}

inline void check_decay(float decay_factor, const char* where) {
    // 0 (no memory) and 1 (no forgetting) are valid; outside [0, 1] the recurrence diverges
    // or oscillates.
    if (!is_finite(decay_factor) || decay_factor < 0.0f || decay_factor > 1.0f) {
        reject_context(where, "decay_factor must be finite and within [0, 1]");
    }
}

// Q, K, V and O share one [batch, seq_len, d_model] shape, d_model = num_heads * head_dim.
// When `requires_state` is set, S must be [batch * num_heads, head_dim, head_dim].
inline void validate_attention_context(const AttentionContext& ctx, const char* where,
                                       bool requires_state) {
    check_tensor(ctx.Q, "Q", where, 3);
    check_tensor(ctx.K, "K", where, 3);
    check_tensor(ctx.V, "V", where, 3);
    check_tensor(ctx.O, "O", where, 3);
    if (ctx.K.dimensions != ctx.Q.dimensions || ctx.V.dimensions != ctx.Q.dimensions ||
        ctx.O.dimensions != ctx.Q.dimensions) {
        reject_context(where, "Q, K, V and O must have identical shapes");
    }
    const size_t d_model = ctx.Q.dimensions[2];
    if (ctx.num_heads == 0 || d_model % ctx.num_heads != 0) {
        reject_context(where, "d_model must be a positive multiple of num_heads");
    }
    const size_t head_dim = d_model / ctx.num_heads;
    if (requires_state) {
        check_tensor(ctx.S, "S", where, 3);
        if (ctx.S.dimensions[0] != ctx.Q.dimensions[0] * ctx.num_heads || ctx.S.dimensions[1] != head_dim ||
            ctx.S.dimensions[2] != head_dim) {
            reject_context(where, "S must have shape [batch * num_heads, head_dim, head_dim]");
        }
    }
    check_decay(ctx.decay_factor, where);
    if (ctx.head_decay != nullptr) {
        std::vector<float> decay(ctx.num_heads);
        if (ctx.S.is_on_host) {
            std::copy(ctx.head_decay, ctx.head_decay + ctx.num_heads, decay.begin());
        } else {
            CHECK_GPU_ERROR(gpuMemcpy(decay.data(), ctx.head_decay, ctx.num_heads * sizeof(float),
                                      gpuMemcpyDeviceToHost));
        }
        for (float g : decay) check_decay(g, where);
    }

    // Element count must be representable; the CPU paths index with size_t.
    size_t elements = 1;
    for (size_t dim : ctx.Q.dimensions) {
        if (elements > SIZE_MAX / dim) reject_context(where, "tensor element count overflows size_t");
        elements *= dim;
    }
#if defined(USE_CUDA) || defined(USE_HIP)
    // One thread per head feature; CUDA and HIP cap a block at 1024 threads.
    if (head_dim > 1024) reject_context(where, "head_dim must be <= 1024 on GPU builds");
#endif
}

inline void validate_feature_map_tensor(const TensorDescriptor& t, const char* where) {
    check_tensor(t, "tensor", where, 3);
}

} // namespace subq
