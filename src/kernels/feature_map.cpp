/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include "attention.hpp"
#include "attention_validation.hpp"
#include "gpu_macros.hpp"
#include <cmath>

#if defined(USE_CUDA) || defined(USE_HIP)
__global__ void elu_plus_one_kernel(float* x, size_t total_elements) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        float val = x[idx];
        if (val > 0.0f) {
            x[idx] = val + 1.0f;
        } else {
            x[idx] = expf(val); // exp(x) - 1 + 1 = exp(x)
        }
    }
}
#endif

void run_feature_map(TensorDescriptor& x) {
    subq::validate_feature_map_tensor(x, "run_feature_map");
    float* data = static_cast<float*>(x.data);

    const size_t total_elements = x.dimensions[0] * x.dimensions[1] * x.dimensions[2];

#if defined(USE_CUDA) || defined(USE_HIP)
    const size_t threads = 256;
    const size_t blocks = (total_elements + threads - 1) / threads;
    if (blocks > static_cast<size_t>(INT32_MAX)) {
        throw std::invalid_argument("run_feature_map: tensor too large for a single kernel launch");
    }
    elu_plus_one_kernel<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads)>>>(data, total_elements);
    CHECK_GPU_ERROR(gpuGetLastError());
#else
    // CPU Fallback ELU + 1
    for (size_t i = 0; i < total_elements; ++i) {
        float val = data[i];
        if (val > 0.0f) {
            data[i] = val + 1.0f;
        } else {
            data[i] = std::exp(val);
        }
    }
#endif
}
