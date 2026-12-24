/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "engine.hpp"
#include "arena.hpp"
#include "attention.hpp"
#include "kernels.hpp"
#include "gpu_macros.hpp"
#include "safetensors.hpp"
#include "audio_stream.hpp"
#include <memory>
#include <optional>
#include <mutex>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace py = pybind11;

// Backward works on w = logit(gamma), which is infinite at gamma = 0 or 1. Both ends are pulled
// in by this much; the Python layer reads the same value from the module.
constexpr float kDecayClampEps = 1e-6f;

// Where the kernels' buffers live. Context validation reads head_decay through this flag, so a
// device pointer labelled as host memory is dereferenced on the CPU and crashes.
#if defined(USE_CUDA) || defined(USE_HIP)
constexpr bool kBuffersOnHost = false;
#else
constexpr bool kBuffersOnHost = true;
#endif

py::dict get_device_info() {
    py::dict info;
#if defined(USE_CUDA)
    int device = 0;
    CHECK_GPU_ERROR(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CHECK_GPU_ERROR(cudaGetDeviceProperties(&prop, device));
    info["backend"] = "CUDA";
    info["architecture"] = std::string("SM ") + std::to_string(prop.major) + "." + std::to_string(prop.minor);
    info["memory_size"] = prop.totalGlobalMem;
    info["bfloat16_supported"] = (prop.major >= 8);
#elif defined(USE_HIP)
    int device = 0;
    CHECK_GPU_ERROR(hipGetDevice(&device));
    hipDeviceProp_t prop;
    CHECK_GPU_ERROR(hipGetDeviceProperties(&prop, device));
    info["backend"] = "HIP";
    info["architecture"] = std::string(prop.gcnArchName);
    info["memory_size"] = prop.totalGlobalMem;
    std::string arch(prop.gcnArchName);
    info["bfloat16_supported"] = (arch.find("gfx11") != std::string::npos || arch.find("gfx90a") != std::string::npos);
#else
    info["backend"] = "CPU";
    info["architecture"] = "Host";
    info["memory_size"] = 0;
    info["bfloat16_supported"] = false;
#endif
    // bfloat16_supported describes the hardware only; every kernel computes in float32.
    info["compute_precision"] = "FP32";
    return info;
}

class SubQEngineWrapper {
public:
    static int prepare_device(int device_id) {
#if defined(USE_CUDA)
        if (device_id >= 0) {
            cudaError_t err = cudaSetDevice(device_id);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaSetDevice failed for device ") + 
                                         std::to_string(device_id) + ": " + cudaGetErrorString(err));
            }
        }
#elif defined(USE_HIP)
        if (device_id >= 0) {
            hipError_t err = hipSetDevice(device_id);
            if (err != hipSuccess) {
                throw std::runtime_error(std::string("hipSetDevice failed for device ") + 
                                         std::to_string(device_id) + ": " + hipGetErrorString(err));
            }
        }
#else
        (void)device_id;
#endif
        return device_id;
    }

    explicit SubQEngineWrapper(size_t vram_capacity = 32 * 1024 * 1024, int device_id = 0) 
        : device_id_(prepare_device(device_id)), arena_(vram_capacity), engine_(arena_) {
    }

    int device_id() const {
        return device_id_;
    }

    void load(const std::string& filepath) {
        // GIL first, then the arena mutex: taking them in the other order deadlocks against a
        // thread that holds the mutex and is waiting to get the GIL back.
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(arena_mutex_);
        try {
            CHECK_GPU_ERROR(gpuSetDevice(device_id_));
            SafetensorLoader loader(arena_);
            if (!loader.load(filepath)) {
                throw std::runtime_error("Failed to load safetensors file: " + filepath);
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Loader Error: ") + e.what());
        } catch (...) {
            throw std::runtime_error("Unknown Loader Error occurred.");
        }
    }

    using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
    // No forcecast: the state is updated in place, so a converted copy would silently lose it.
    using StateArray = py::array_t<float, py::array::c_style>;

    // state: optional [batch * num_heads, head_dim, head_dim], read as the initial recurrence
    // state and overwritten with the final one, so a stream can be processed in pieces without
    // losing context. head_decay: optional [num_heads] per-head gamma (overrides decay_factor).
    py::array_t<float> forward(FloatArray Q, FloatArray K, FloatArray V, float decay_factor = 0.99f,
                               std::optional<StateArray> state = std::nullopt, size_t num_heads = 1,
                               std::optional<FloatArray> head_decay = std::nullopt) {
        try {
            py::buffer_info buf_Q = Q.request();
            py::buffer_info buf_K = K.request();
            py::buffer_info buf_V = V.request();

            if (buf_Q.ndim != 3 || buf_K.ndim != 3 || buf_V.ndim != 3) {
                throw std::runtime_error("Number of dimensions must be 3 (batch, seq_len, d_model)");
            }

            size_t batch = buf_Q.shape[0];
            size_t seq_len = buf_Q.shape[1];
            size_t d_model = buf_Q.shape[2];

            if (buf_K.shape[0] != batch || buf_K.shape[1] != seq_len || buf_K.shape[2] != d_model ||
                buf_V.shape[0] != batch || buf_V.shape[1] != seq_len || buf_V.shape[2] != d_model) {
                throw std::runtime_error("Shape mismatch between Q, K, V tensors");
            }
            if (num_heads == 0 || d_model % num_heads != 0) {
                throw std::runtime_error("d_model must be a positive multiple of num_heads (heads=" +
                                         std::to_string(num_heads) + ")");
            }
            const size_t head_dim = d_model / num_heads;
            const size_t state_elements = batch * num_heads * head_dim * head_dim;

            float* host_state = nullptr;
            if (state) {
                py::buffer_info buf_S = state->request(true);
                if (buf_S.ndim != 3 || static_cast<size_t>(buf_S.shape[0]) != batch * num_heads ||
                    static_cast<size_t>(buf_S.shape[1]) != head_dim || static_cast<size_t>(buf_S.shape[2]) != head_dim) {
                    throw std::runtime_error("State must have shape [batch * num_heads, head_dim, head_dim] = [" +
                                             std::to_string(batch * num_heads) + ", " + std::to_string(head_dim) +
                                             ", " + std::to_string(head_dim) + "]");
                }
                host_state = static_cast<float*>(buf_S.ptr);
            }
            std::vector<float> host_decay;
            if (head_decay) {
                py::buffer_info buf_D = head_decay->request();
                if (buf_D.ndim != 1 || static_cast<size_t>(buf_D.shape[0]) != num_heads) {
                    throw std::runtime_error("head_decay must have shape [num_heads]");
                }
                const float* d = static_cast<const float*>(buf_D.ptr);
                host_decay.assign(d, d + num_heads);
            }

            size_t total_elements = batch * seq_len * d_model;
            float* host_out_data = new float[total_elements];
            py::capsule free_when_done(host_out_data, [](void *f) {
                delete[] reinterpret_cast<float*>(f);
            });

            auto result = py::array_t<float>(
                {batch, seq_len, d_model}, 
                {seq_len * d_model * sizeof(float), d_model * sizeof(float), sizeof(float)}, 
                host_out_data, 
                free_when_done
            );

            {
            // Inputs are validated and the output array exists; the rest touches no Python objects.
            py::gil_scoped_release nogil;
            std::lock_guard<std::mutex> lock(arena_mutex_);
            CHECK_GPU_ERROR(gpuSetDevice(device_id_));
            arena_.reset_head();
            size_t state_bytes = state_elements * sizeof(float);
            float* d_S = reinterpret_cast<float*>(arena_.allocate(state_bytes));
            float* d_decay = head_decay ? reinterpret_cast<float*>(arena_.allocate(num_heads * sizeof(float))) : nullptr;

#if defined(USE_CUDA) || defined(USE_HIP)
            if (host_state) {
                CHECK_GPU_ERROR(gpuMemcpy(d_S, host_state, state_bytes, gpuMemcpyHostToDevice));
            } else {
                CHECK_GPU_ERROR(gpuMemset(d_S, 0, state_bytes));
            }
            if (d_decay) {
                CHECK_GPU_ERROR(gpuMemcpy(d_decay, host_decay.data(), num_heads * sizeof(float), gpuMemcpyHostToDevice));
            }
#else
            if (host_state) {
                std::memcpy(d_S, host_state, state_bytes);
            } else {
                std::memset(d_S, 0, state_bytes);
            }
            if (d_decay) std::memcpy(d_decay, host_decay.data(), num_heads * sizeof(float));
#endif

            size_t saved_offset = arena_.get_offset();
            size_t available_bytes = (arena_.get_total_bytes() > saved_offset) ? (arena_.get_total_bytes() - saved_offset) : 0;
            size_t denominator = 4 * batch * d_model * sizeof(float);
            size_t max_chunk_size = (denominator > 0) ? (available_bytes / denominator) : 1024;
            size_t chunk_size = std::max<size_t>(1, std::min(max_chunk_size, static_cast<size_t>(16384)));

            float* host_Q = static_cast<float*>(buf_Q.ptr);
            float* host_K = static_cast<float*>(buf_K.ptr);
            float* host_V = static_cast<float*>(buf_V.ptr);

            for (size_t t = 0; t < seq_len; t += chunk_size) {
                size_t current_chunk = std::min(chunk_size, seq_len - t);
                size_t chunk_bytes = batch * current_chunk * d_model * sizeof(float);

                arena_.set_offset(saved_offset);
                float* d_Q = reinterpret_cast<float*>(arena_.allocate(chunk_bytes));
                float* d_K = reinterpret_cast<float*>(arena_.allocate(chunk_bytes));
                float* d_V = reinterpret_cast<float*>(arena_.allocate(chunk_bytes));
                float* d_O = reinterpret_cast<float*>(arena_.allocate(chunk_bytes));

                for (size_t b = 0; b < batch; ++b) {
                    size_t src_offset = b * (seq_len * d_model) + t * d_model;
                    size_t dst_offset = b * (current_chunk * d_model);
                    size_t batch_chunk_bytes = current_chunk * d_model * sizeof(float);

#if defined(USE_CUDA) || defined(USE_HIP)
                    CHECK_GPU_ERROR(gpuMemcpy(d_Q + dst_offset, host_Q + src_offset, batch_chunk_bytes, gpuMemcpyHostToDevice));
                    CHECK_GPU_ERROR(gpuMemcpy(d_K + dst_offset, host_K + src_offset, batch_chunk_bytes, gpuMemcpyHostToDevice));
                    CHECK_GPU_ERROR(gpuMemcpy(d_V + dst_offset, host_V + src_offset, batch_chunk_bytes, gpuMemcpyHostToDevice));
#else
                    std::memcpy(d_Q + dst_offset, host_Q + src_offset, batch_chunk_bytes);
                    std::memcpy(d_K + dst_offset, host_K + src_offset, batch_chunk_bytes);
                    std::memcpy(d_V + dst_offset, host_V + src_offset, batch_chunk_bytes);
#endif
                }

                AttentionContext ctx;
                ctx.Q = { {batch, current_chunk, d_model}, {}, PrecisionMode::FP32, d_Q, kBuffersOnHost };
                ctx.K = { {batch, current_chunk, d_model}, {}, PrecisionMode::FP32, d_K, kBuffersOnHost };
                ctx.V = { {batch, current_chunk, d_model}, {}, PrecisionMode::FP32, d_V, kBuffersOnHost };
                // The kernels keep the state in float32 whatever the device supports.
                ctx.S = { {batch * num_heads, head_dim, head_dim}, {}, PrecisionMode::FP32, d_S, kBuffersOnHost };
                ctx.O = { {batch, current_chunk, d_model}, {}, PrecisionMode::FP32, d_O, kBuffersOnHost };
                ctx.decay_factor = decay_factor;
                ctx.num_heads = num_heads;
                ctx.head_decay = d_decay;

                engine_.forward(ctx);

                for (size_t b = 0; b < batch; ++b) {
                    size_t dst_offset = b * (seq_len * d_model) + t * d_model;
                    size_t src_offset = b * (current_chunk * d_model);
                    size_t batch_chunk_bytes = current_chunk * d_model * sizeof(float);

#if defined(USE_CUDA) || defined(USE_HIP)
                    CHECK_GPU_ERROR(gpuMemcpy(host_out_data + dst_offset, d_O + src_offset, batch_chunk_bytes, gpuMemcpyDeviceToHost));
#else
                    std::memcpy(host_out_data + dst_offset, d_O + src_offset, batch_chunk_bytes);
#endif
                }
            }

            if (host_state) {
#if defined(USE_CUDA) || defined(USE_HIP)
                CHECK_GPU_ERROR(gpuMemcpy(host_state, d_S, state_bytes, gpuMemcpyDeviceToHost));
#else
                std::memcpy(host_state, d_S, state_bytes);
#endif
            }
            }
            return result;
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Engine Forward Error: ") + e.what());
        } catch (...) {
            throw std::runtime_error("Unknown Engine Forward Error occurred.");
        }
    }

    // Pointers are device pointers on GPU builds. state_ptr (optional) is the persistent
    // [batch * num_heads, head_dim, head_dim] state, used and updated in place with no copies;
    // head_decay_ptr (optional) is [num_heads] floats in the same memory space.
    void forward_raw(uintptr_t q_ptr, uintptr_t k_ptr, uintptr_t v_ptr, uintptr_t o_ptr,
                     size_t batch, size_t seq_len, size_t d_model, float decay_factor = 0.99f,
                     uintptr_t state_ptr = 0, size_t num_heads = 1, uintptr_t head_decay_ptr = 0) {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(arena_mutex_);
        try {
            CHECK_GPU_ERROR(gpuSetDevice(device_id_));
            if (num_heads == 0 || d_model % num_heads != 0) {
                throw std::runtime_error("d_model must be a positive multiple of num_heads");
            }
            const size_t head_dim = d_model / num_heads;
            const size_t state_bytes = batch * num_heads * head_dim * head_dim * sizeof(float);

            float* d_S = reinterpret_cast<float*>(state_ptr);
            if (d_S == nullptr) {
                arena_.reset_head();
                d_S = reinterpret_cast<float*>(arena_.allocate(state_bytes));
#if defined(USE_CUDA) || defined(USE_HIP)
                CHECK_GPU_ERROR(gpuMemset(d_S, 0, state_bytes));
#else
                std::memset(d_S, 0, state_bytes);
#endif
            }

            AttentionContext ctx;
            ctx.Q = { {batch, seq_len, d_model}, {}, PrecisionMode::FP32, reinterpret_cast<void*>(q_ptr), kBuffersOnHost };
            ctx.K = { {batch, seq_len, d_model}, {}, PrecisionMode::FP32, reinterpret_cast<void*>(k_ptr), kBuffersOnHost };
            ctx.V = { {batch, seq_len, d_model}, {}, PrecisionMode::FP32, reinterpret_cast<void*>(v_ptr), kBuffersOnHost };
            ctx.O = { {batch, seq_len, d_model}, {}, PrecisionMode::FP32, reinterpret_cast<void*>(o_ptr), kBuffersOnHost };
            ctx.S = { {batch * num_heads, head_dim, head_dim}, {}, PrecisionMode::FP32, d_S, kBuffersOnHost };
            ctx.decay_factor = decay_factor;
            ctx.num_heads = num_heads;
            ctx.head_decay = reinterpret_cast<const float*>(head_decay_ptr);

            engine_.forward(ctx);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Engine Forward Raw Error: ") + e.what());
        }
    }

    py::tuple backward(py::array_t<float, py::array::c_style | py::array::forcecast> dO,
                       py::array_t<float, py::array::c_style | py::array::forcecast> Q,
                       py::array_t<float, py::array::c_style | py::array::forcecast> K,
                       py::array_t<float, py::array::c_style | py::array::forcecast> V,
                       float decay_factor = 0.99f) {
        try {
            py::buffer_info buf_dO = dO.request();
            py::buffer_info buf_Q = Q.request();
            py::buffer_info buf_K = K.request();
            py::buffer_info buf_V = V.request();

            if (buf_dO.ndim != 3 || buf_Q.ndim != 3 || buf_K.ndim != 3 || buf_V.ndim != 3) {
                throw std::runtime_error("Number of dimensions must be 3 (batch, seq_len, d_model)");
            }

            for (const py::buffer_info* other : {&buf_dO, &buf_K, &buf_V}) {
                if (other->shape[0] != buf_Q.shape[0] || other->shape[1] != buf_Q.shape[1] ||
                    other->shape[2] != buf_Q.shape[2]) {
                    throw std::runtime_error("Shape mismatch between dO, Q, K, V tensors");
                }
            }

            size_t batch = buf_Q.shape[0];
            size_t seq_len = buf_Q.shape[1];
            size_t d_model = buf_Q.shape[2];
            size_t total_elements = batch * seq_len * d_model;

            // Owned until the kernel succeeds so a validation error cannot leak them.
            std::unique_ptr<float[]> dQ_owner(new float[total_elements]);
            std::unique_ptr<float[]> dK_owner(new float[total_elements]);
            std::unique_ptr<float[]> dV_owner(new float[total_elements]);
            float* dQ_data = dQ_owner.get();
            float* dK_data = dK_owner.get();
            float* dV_data = dV_owner.get();

            float total_d_decay = 0.0f;
            float d_w = 0.0f;
            float clamped_decay = std::max(std::min(decay_factor, 1.0f - kDecayClampEps), kDecayClampEps);
            float w_val = std::log(clamped_decay / (1.0f - clamped_decay));

            subq::AttentionBackwardContext<float> bwd_ctx;
            bwd_ctx.Q = static_cast<const float*>(buf_Q.ptr);
            bwd_ctx.K = static_cast<const float*>(buf_K.ptr);
            bwd_ctx.V = static_cast<const float*>(buf_V.ptr);
            bwd_ctx.dO = static_cast<const float*>(buf_dO.ptr);
            bwd_ctx.S0 = nullptr;
            bwd_ctx.dQ = dQ_data;
            bwd_ctx.dK = dK_data;
            bwd_ctx.dV = dV_data;
            bwd_ctx.raw_decay_w = w_val;
            bwd_ctx.d_raw_decay_w = &d_w;
            bwd_ctx.d_gamma = &total_d_decay;
            bwd_ctx.batch_size = batch;
            bwd_ctx.num_heads = 1;
            bwd_ctx.seq_len = seq_len;
            bwd_ctx.head_dim = d_model;

            {
                py::gil_scoped_release nogil;
                std::lock_guard<std::mutex> lock(arena_mutex_);
                CHECK_GPU_ERROR(gpuSetDevice(device_id_));
                engine_.backward(bwd_ctx);
            }

            py::capsule free_dq(dQ_owner.release(), [](void *f) { delete[] reinterpret_cast<float*>(f); });
            py::capsule free_dk(dK_owner.release(), [](void *f) { delete[] reinterpret_cast<float*>(f); });
            py::capsule free_dv(dV_owner.release(), [](void *f) { delete[] reinterpret_cast<float*>(f); });

            auto dQ_arr = py::array_t<float>({batch, seq_len, d_model}, dQ_data, free_dq);
            auto dK_arr = py::array_t<float>({batch, seq_len, d_model}, dK_data, free_dk);
            auto dV_arr = py::array_t<float>({batch, seq_len, d_model}, dV_data, free_dv);

            return py::make_tuple(dQ_arr, dK_arr, dV_arr, total_d_decay);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Engine Backward Error: ") + e.what());
        }
    }

    float backward_raw(uintptr_t do_ptr, uintptr_t q_ptr, uintptr_t k_ptr, uintptr_t v_ptr,
                       uintptr_t dq_ptr, uintptr_t dk_ptr, uintptr_t dv_ptr,
                       size_t batch, size_t seq_len, size_t d_model, float decay_factor = 0.99f) {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(arena_mutex_);
        try {
            CHECK_GPU_ERROR(gpuSetDevice(device_id_));
            size_t total_elements = batch * seq_len * d_model;

            float total_d_decay = 0.0f;
            float d_w = 0.0f;
            float clamped_decay = std::max(std::min(decay_factor, 1.0f - kDecayClampEps), kDecayClampEps);
            float w_val = std::log(clamped_decay / (1.0f - clamped_decay));

#if defined(USE_CUDA) || defined(USE_HIP)
            std::vector<float> host_dO(total_elements);
            std::vector<float> host_Q(total_elements);
            std::vector<float> host_K(total_elements);
            std::vector<float> host_V(total_elements);
            std::vector<float> host_dQ(total_elements, 0.0f);
            std::vector<float> host_dK(total_elements, 0.0f);
            std::vector<float> host_dV(total_elements, 0.0f);

            CHECK_GPU_ERROR(gpuMemcpy(host_dO.data(), reinterpret_cast<const void*>(do_ptr), total_elements * sizeof(float), gpuMemcpyDeviceToHost));
            CHECK_GPU_ERROR(gpuMemcpy(host_Q.data(), reinterpret_cast<const void*>(q_ptr), total_elements * sizeof(float), gpuMemcpyDeviceToHost));
            CHECK_GPU_ERROR(gpuMemcpy(host_K.data(), reinterpret_cast<const void*>(k_ptr), total_elements * sizeof(float), gpuMemcpyDeviceToHost));
            CHECK_GPU_ERROR(gpuMemcpy(host_V.data(), reinterpret_cast<const void*>(v_ptr), total_elements * sizeof(float), gpuMemcpyDeviceToHost));

            subq::AttentionBackwardContext<float> bwd_ctx;
            bwd_ctx.Q = host_Q.data();
            bwd_ctx.K = host_K.data();
            bwd_ctx.V = host_V.data();
            bwd_ctx.dO = host_dO.data();
            bwd_ctx.S0 = nullptr;
            bwd_ctx.dQ = host_dQ.data();
            bwd_ctx.dK = host_dK.data();
            bwd_ctx.dV = host_dV.data();
            bwd_ctx.raw_decay_w = w_val;
            bwd_ctx.d_raw_decay_w = &d_w;
            bwd_ctx.d_gamma = &total_d_decay;
            bwd_ctx.batch_size = batch;
            bwd_ctx.num_heads = 1;
            bwd_ctx.seq_len = seq_len;
            bwd_ctx.head_dim = d_model;

            engine_.backward(bwd_ctx);

            CHECK_GPU_ERROR(gpuMemcpy(reinterpret_cast<void*>(dq_ptr), host_dQ.data(), total_elements * sizeof(float), gpuMemcpyHostToDevice));
            CHECK_GPU_ERROR(gpuMemcpy(reinterpret_cast<void*>(dk_ptr), host_dK.data(), total_elements * sizeof(float), gpuMemcpyHostToDevice));
            CHECK_GPU_ERROR(gpuMemcpy(reinterpret_cast<void*>(dv_ptr), host_dV.data(), total_elements * sizeof(float), gpuMemcpyHostToDevice));
#else
            subq::AttentionBackwardContext<float> bwd_ctx;
            bwd_ctx.Q = reinterpret_cast<const float*>(q_ptr);
            bwd_ctx.K = reinterpret_cast<const float*>(k_ptr);
            bwd_ctx.V = reinterpret_cast<const float*>(v_ptr);
            bwd_ctx.dO = reinterpret_cast<const float*>(do_ptr);
            bwd_ctx.S0 = nullptr;
            bwd_ctx.dQ = reinterpret_cast<float*>(dq_ptr);
            bwd_ctx.dK = reinterpret_cast<float*>(dk_ptr);
            bwd_ctx.dV = reinterpret_cast<float*>(dv_ptr);
            bwd_ctx.raw_decay_w = w_val;
            bwd_ctx.d_raw_decay_w = &d_w;
            bwd_ctx.d_gamma = &total_d_decay;
            bwd_ctx.batch_size = batch;
            bwd_ctx.num_heads = 1;
            bwd_ctx.seq_len = seq_len;
            bwd_ctx.head_dim = d_model;

            engine_.backward(bwd_ctx);
#endif
            return total_d_decay;
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Engine Backward Raw Error: ") + e.what());
        }
    }

private:
    int device_id_{0};
    std::mutex arena_mutex_;
    MemoryArena arena_;
    Engine engine_;
};

PYBIND11_MODULE(_C, m) {
    m.doc() = "Sub-Quadratic Audio Transformer Engine C++ backend (_C)";
    m.attr("DECAY_CLAMP_EPS") = kDecayClampEps;

    m.def("get_device_info", &get_device_info, "Hardware info (backend, architecture, memory, bfloat16_supported = hardware capability only) and compute_precision (always FP32)");

    py::class_<SubQEngineWrapper>(m, "SubQEngine")
        .def(py::init<size_t, int>(), 
             py::arg("vram_capacity") = 1024 * 1024 * 32,
             py::arg("device_id") = 0)
        .def_property_readonly("device_id", &SubQEngineWrapper::device_id, "Physical GPU device ID for isolated VRAM arena")
        .def("load", &SubQEngineWrapper::load, py::arg("filepath"), "Load weights from safetensors file")
        .def("forward", &SubQEngineWrapper::forward, 
             py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("decay_factor") = 0.99f,
             py::arg("state") = py::none(), py::arg("num_heads") = 1, py::arg("head_decay") = py::none(),
             "Forward linear attention scan on NumPy arrays [batch, seq_len, num_heads * head_dim]. "
             "state ([batch * num_heads, head_dim, head_dim], float32, C-contiguous) is the initial "
             "recurrence state and is updated in place; head_decay ([num_heads]) overrides decay_factor.")
        .def("forward_raw", &SubQEngineWrapper::forward_raw,
             py::arg("q_ptr"), py::arg("k_ptr"), py::arg("v_ptr"), py::arg("o_ptr"),
             py::arg("batch"), py::arg("seq_len"), py::arg("d_model"), py::arg("decay_factor") = 0.99f,
             py::arg("state_ptr") = 0, py::arg("num_heads") = 1, py::arg("head_decay_ptr") = 0,
             "Execute zero-copy forward pass on raw device pointers; state_ptr persists the recurrence state in place")
        .def("backward", &SubQEngineWrapper::backward,
             py::arg("dO"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("decay_factor") = 0.99f,
             "Execute reverse adjoint backward pass returning (dQ, dK, dV, d_decay)")
        .def("backward_raw", &SubQEngineWrapper::backward_raw,
             py::arg("do_ptr"), py::arg("q_ptr"), py::arg("k_ptr"), py::arg("v_ptr"),
             py::arg("dq_ptr"), py::arg("dk_ptr"), py::arg("dv_ptr"),
             py::arg("batch"), py::arg("seq_len"), py::arg("d_model"), py::arg("decay_factor") = 0.99f,
             "Execute zero-copy backward pass on raw device pointers returning d_decay");

    py::class_<AudioStreamBuffer>(m, "AudioStreamBuffer")
        .def(py::init<size_t>(), py::arg("max_chunks") = 1024)
        .def("push_samples", [](AudioStreamBuffer& self, py::array_t<float, py::array::c_style | py::array::forcecast> samples, uint64_t timestamp) {
            AudioChunk chunk;
            chunk.timestamp = timestamp;
            py::buffer_info buf = samples.request();
            const float* ptr = static_cast<const float*>(buf.ptr);
            size_t n = static_cast<size_t>(buf.size);
            chunk.samples.assign(ptr, ptr + n);
            return self.push(chunk);
        }, py::arg("samples"), py::arg("timestamp") = 0, "Push raw audio samples into buffer")
        .def("pop_samples", [](AudioStreamBuffer& self, bool block) -> py::object {
            AudioChunk chunk;
            bool popped;
            {
                // A blocking pop waits on a producer that may be another Python thread.
                py::gil_scoped_release release;
                popped = self.pop(chunk, block);
            }
            if (!popped) {
                return py::none();
            }
            py::array_t<float> result(chunk.samples.size());
            py::buffer_info buf = result.request();
            std::memcpy(buf.ptr, chunk.samples.data(), chunk.samples.size() * sizeof(float));
            return py::make_tuple(chunk.timestamp, result);
        }, py::arg("block") = false, "Pop oldest audio chunk returning (timestamp, samples) or None")
        .def("stop", &AudioStreamBuffer::stop, "Signal buffer stop and shutdown ingestion")
        .def("capacity", &AudioStreamBuffer::capacity, "Get maximum chunk capacity")
        .def("is_stopped", &AudioStreamBuffer::is_stopped, "Check if buffer has been stopped")
        .def("size", &AudioStreamBuffer::size, "Get current number of queued chunks")
        .def("empty", &AudioStreamBuffer::empty, "Check if buffer is empty");
}
