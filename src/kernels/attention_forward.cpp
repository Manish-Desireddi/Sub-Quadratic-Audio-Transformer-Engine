/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include "attention.hpp"
#include "attention_validation.hpp"
#include "kernels.hpp"
#include "gpu_macros.hpp"

#if defined(USE_CUDA) || defined(USE_HIP)
#include <algorithm>
#include <mutex>
#include <vector>

namespace {

// Chunk-parallel scan, the same factorisation as the CPU path. A chunk of kChunk tokens
// contributes A_c = sum_tau gamma^(len-1-tau) phi(K_tau)^T V_tau to the state, and its outputs
// need only the state before it:
//   O_t = gamma^(t+1) phi(Q_t) S_prev + sum_{tau<=t} (phi(Q_t).phi(K_tau)) gamma^(t-tau) V_tau
// so chunks are independent once the boundary states are known. Three kernels per super-block
// of up to kMaxSuperChunks chunks: chunk_state (parallel over chunks), state_scan (sequential
// over chunks, parallel over state elements) and chunk_output (parallel over chunks). Boundary
// states live in a workspace bounded by kWorkspaceBudgetBytes, so extra memory does not grow
// with the sequence length.
constexpr int kChunk = static_cast<int>(subq::kAttentionChunkSize);
static_assert(kChunk == 64, "the GPU kernels are written for 64-token chunks");
constexpr int kThreads = 128;
constexpr int kMaxSuperChunks = 64;
constexpr size_t kWorkspaceBudgetBytes = 64u * 1024u * 1024u;
constexpr int kFeatureTile = 32;

struct ScanArgs {
    const float* Q;
    const float* K;
    const float* V;
    float* O;
    float* S;           // [batch * heads, head_dim, head_dim], updated in place
    float* boundary;    // workspace [chunks_in_block, batch * heads, head_dim, head_dim]
    const float* head_decay;
    float decay;
    int batch;
    int heads;
    int head_dim;
    int seq_len;
    int d_model;
    int first_chunk;    // first chunk of this super-block
};

__device__ __forceinline__ float elu_plus_one(float x) { return x > 0.0f ? x + 1.0f : expf(x); }

__device__ __forceinline__ float head_gamma(const ScanArgs& a, int head) {
    return a.head_decay ? a.head_decay[head] : a.decay;
}

// A_c for rows [i0, i0 + TI) of the head's state; one thread owns JPT columns.
template <int TI, int JPT>
__global__ void chunk_state_kernel(ScanArgs a) {
    const int bh = blockIdx.x;
    const int chunk = a.first_chunk + blockIdx.y;
    const int i0 = blockIdx.z * TI;
    const int b = bh / a.heads, h = bh % a.heads;
    const int Dh = a.head_dim;
    const int start = chunk * kChunk;
    const int len = min(kChunk, a.seq_len - start);
    const float gamma = head_gamma(a, h);

    __shared__ float gpow[kChunk + 1];
    __shared__ float ks[kChunk][TI + 1];
    for (int n = threadIdx.x; n <= kChunk; n += blockDim.x) gpow[n] = powf(gamma, static_cast<float>(n));
    __syncthreads();

    const size_t row0 = static_cast<size_t>(b) * a.seq_len + start;
    for (int e = threadIdx.x; e < len * TI; e += blockDim.x) {
        const int tau = e / TI, r = e % TI, i = i0 + r;
        // phi(K) already scaled by gamma^(len-1-tau) so the accumulation below is a plain FMA.
        ks[tau][r] = (i < Dh)
            ? gpow[len - 1 - tau] * elu_plus_one(a.K[(row0 + tau) * a.d_model + h * Dh + i])
            : 0.0f;
    }
    __syncthreads();

    float acc[TI][JPT];
#pragma unroll
    for (int r = 0; r < TI; ++r)
#pragma unroll
        for (int jj = 0; jj < JPT; ++jj) acc[r][jj] = 0.0f;

    for (int tau = 0; tau < len; ++tau) {
        float v[JPT];
#pragma unroll
        for (int jj = 0; jj < JPT; ++jj) {
            const int j = threadIdx.x + jj * kThreads;
            v[jj] = (j < Dh) ? a.V[(row0 + tau) * a.d_model + h * Dh + j] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < TI; ++r) {
            const float k = ks[tau][r];
#pragma unroll
            for (int jj = 0; jj < JPT; ++jj) acc[r][jj] += k * v[jj];
        }
    }

    float* out = a.boundary + (static_cast<size_t>(blockIdx.y) * gridDim.x + bh) * Dh * Dh;
#pragma unroll
    for (int r = 0; r < TI; ++r) {
        const int i = i0 + r;
        if (i >= Dh) break;
#pragma unroll
        for (int jj = 0; jj < JPT; ++jj) {
            const int j = threadIdx.x + jj * kThreads;
            if (j < Dh) out[static_cast<size_t>(i) * Dh + j] = acc[r][jj];
        }
    }
}

// Turns the per-chunk contributions into the state *before* each chunk (in place) and leaves
// the state after the last chunk in S. Sequential over chunks, parallel over elements.
__global__ void state_scan_kernel(ScanArgs a, int chunks) {
    const int bh = blockIdx.x;
    const int h = bh % a.heads;
    const size_t elems = static_cast<size_t>(a.head_dim) * a.head_dim;
    const size_t e = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (e >= elems) return;

    const float gamma = head_gamma(a, h);
    float s = a.S[bh * elems + e];
    for (int c = 0; c < chunks; ++c) {
        const int len = min(kChunk, a.seq_len - (a.first_chunk + c) * kChunk);
        float* slot = a.boundary + (static_cast<size_t>(c) * gridDim.x + bh) * elems + e;
        const float contribution = *slot;
        *slot = s;
        s = powf(gamma, static_cast<float>(len)) * s + contribution;
        // Same underflow policy as the CPU path.
        if ((__float_as_uint(s) & 0x7F800000u) == 0u) s = 0.0f;
    }
    a.S[bh * elems + e] = s;
}

// Outputs of one chunk for a tile of kThreads columns.
__global__ void chunk_output_kernel(ScanArgs a) {
    const int bh = blockIdx.x;
    const int chunk = a.first_chunk + blockIdx.y;
    const int b = bh / a.heads, h = bh % a.heads;
    const int Dh = a.head_dim;
    const int start = chunk * kChunk;
    const int len = min(kChunk, a.seq_len - start);
    const int j = blockIdx.z * kThreads + threadIdx.x;
    const float gamma = head_gamma(a, h);
    const size_t row0 = static_cast<size_t>(b) * a.seq_len + start;
    const float* prev = a.boundary + (static_cast<size_t>(blockIdx.y) * gridDim.x + bh) * Dh * Dh;

    __shared__ float gpow[kChunk + 1];
    __shared__ float qk[kChunk][kChunk + 1];
    __shared__ float qt[kChunk][kFeatureTile + 1];
    __shared__ float kt[kChunk][kFeatureTile + 1];
    for (int n = threadIdx.x; n <= kChunk; n += blockDim.x) gpow[n] = powf(gamma, static_cast<float>(n));
    for (int e = threadIdx.x; e < kChunk * kChunk; e += blockDim.x) qk[e / kChunk][e % kChunk] = 0.0f;

    float acc[kChunk];
#pragma unroll
    for (int t = 0; t < kChunk; ++t) acc[t] = 0.0f;

    for (int i0 = 0; i0 < Dh; i0 += kFeatureTile) {
        __syncthreads();
        for (int e = threadIdx.x; e < kChunk * kFeatureTile; e += blockDim.x) {
            const int t = e / kFeatureTile, ii = e % kFeatureTile, i = i0 + ii;
            const bool live = (t < len) && (i < Dh);
            const size_t off = (row0 + t) * a.d_model + h * Dh + i;
            qt[t][ii] = live ? elu_plus_one(a.Q[off]) : 0.0f;
            kt[t][ii] = live ? elu_plus_one(a.K[off]) : 0.0f;
        }
        __syncthreads();

        // phi(Q).phi(K) for this feature tile; each thread owns a strided set of (t, tau) pairs.
        for (int e = threadIdx.x; e < kChunk * kChunk; e += blockDim.x) {
            const int t = e / kChunk, tau = e % kChunk;
            if (tau > t) continue;
            float dot = 0.0f;
#pragma unroll
            for (int ii = 0; ii < kFeatureTile; ++ii) dot += qt[t][ii] * kt[tau][ii];
            qk[t][tau] += dot;
        }

        // phi(Q_t) S_prev for this feature tile, one output column per thread.
        if (j < Dh) {
            float s_col[kFeatureTile];
#pragma unroll
            for (int ii = 0; ii < kFeatureTile; ++ii) {
                const int i = i0 + ii;
                s_col[ii] = (i < Dh) ? prev[static_cast<size_t>(i) * Dh + j] : 0.0f;
            }
#pragma unroll
            for (int t = 0; t < kChunk; ++t) {
                float part = 0.0f;
#pragma unroll
                for (int ii = 0; ii < kFeatureTile; ++ii) part += qt[t][ii] * s_col[ii];
                acc[t] += part;
            }
        }
    }
    __syncthreads();
    if (j >= Dh) return;

#pragma unroll
    for (int t = 0; t < kChunk; ++t) acc[t] *= gpow[t + 1];
    for (int tau = 0; tau < len; ++tau) {
        const float v = a.V[(row0 + tau) * a.d_model + h * Dh + j];
#pragma unroll
        for (int t = 0; t < kChunk; ++t) {
            if (t >= tau) acc[t] += qk[t][tau] * gpow[t - tau] * v;
        }
    }
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
        if (t < len) a.O[(row0 + t) * a.d_model + h * Dh + j] = acc[t];
    }
}

// Boundary-state workspace, one per device, grown on demand and kept for the process lifetime
// (freeing during static destruction races the driver shutting down).
float* boundary_workspace(size_t bytes) {
    static std::mutex guard;
    static std::vector<std::pair<float*, size_t>> per_device(64, {nullptr, 0});
    int device = 0;
    CHECK_GPU_ERROR(gpuGetDevice(&device));
    std::lock_guard<std::mutex> lock(guard);
    auto& slot = per_device.at(static_cast<size_t>(device));
    if (slot.second < bytes) {
        if (slot.first) CHECK_GPU_ERROR(gpuFree(slot.first));
        slot.first = nullptr;
        CHECK_GPU_ERROR(gpuMalloc(reinterpret_cast<void**>(&slot.first), bytes));
        slot.second = bytes;
    }
    return slot.first;
}

template <int TI, int JPT>
void launch_chunk_state(const ScanArgs& a, int chunks, int bh) {
    const dim3 grid(bh, chunks, (a.head_dim + TI - 1) / TI);
    chunk_state_kernel<TI, JPT><<<grid, kThreads>>>(a);
}

} // namespace
#endif

void run_attention_forward(AttentionContext& ctx) {
    subq::validate_attention_context(ctx, "run_attention_forward", /*requires_state=*/true);
    const size_t batch = ctx.Q.dimensions[0];
    const size_t seq_len = ctx.Q.dimensions[1];
    const size_t d_model = ctx.Q.dimensions[2];

#if defined(USE_CUDA) || defined(USE_HIP)
    const int heads = static_cast<int>(ctx.num_heads);
    const int head_dim = static_cast<int>(d_model / ctx.num_heads);
    const int bh = static_cast<int>(batch * ctx.num_heads);
    const int total_chunks = static_cast<int>((seq_len + kChunk - 1) / kChunk);

    ScanArgs args{};
    args.Q = static_cast<const float*>(ctx.Q.data);
    args.K = static_cast<const float*>(ctx.K.data);
    args.V = static_cast<const float*>(ctx.V.data);
    args.O = static_cast<float*>(ctx.O.data);
    args.S = static_cast<float*>(ctx.S.data);
    args.head_decay = ctx.head_decay;
    args.decay = ctx.decay_factor;
    args.batch = static_cast<int>(batch);
    args.heads = heads;
    args.head_dim = head_dim;
    args.seq_len = static_cast<int>(seq_len);
    args.d_model = static_cast<int>(d_model);

    const size_t chunk_state_bytes = static_cast<size_t>(bh) * head_dim * head_dim * sizeof(float);
    const int block_chunks = static_cast<int>(std::clamp<size_t>(
        kWorkspaceBudgetBytes / chunk_state_bytes, 1, kMaxSuperChunks));
    args.boundary = boundary_workspace(chunk_state_bytes * static_cast<size_t>(std::min(block_chunks, total_chunks)));

    const int j_tiles = (head_dim + kThreads - 1) / kThreads;
    const size_t elems = static_cast<size_t>(head_dim) * head_dim;
    for (int first = 0; first < total_chunks; first += block_chunks) {
        const int chunks = std::min(block_chunks, total_chunks - first);
        args.first_chunk = first;

        // Per-thread accumulator tile of ~64 registers: rows x columns-per-thread.
        if (head_dim <= 128)      launch_chunk_state<64, 1>(args, chunks, bh);
        else if (head_dim <= 256) launch_chunk_state<32, 2>(args, chunks, bh);
        else if (head_dim <= 512) launch_chunk_state<16, 4>(args, chunks, bh);
        else                      launch_chunk_state<8, 8>(args, chunks, bh);
        CHECK_GPU_ERROR(gpuGetLastError());

        state_scan_kernel<<<dim3(bh, static_cast<unsigned>((elems + 255) / 256)), 256>>>(args, chunks);
        CHECK_GPU_ERROR(gpuGetLastError());

        chunk_output_kernel<<<dim3(bh, chunks, j_tiles), kThreads>>>(args);
        CHECK_GPU_ERROR(gpuGetLastError());
    }
#else
    float* Q = static_cast<float*>(ctx.Q.data);
    float* K = static_cast<float*>(ctx.K.data);
    float* V = static_cast<float*>(ctx.V.data);
    float* O = static_cast<float*>(ctx.O.data);
    float* S = static_cast<float*>(ctx.S.data);

    // Head h works on columns [h * head_dim, (h + 1) * head_dim) of every token (row stride
    // d_model) and owns the state block S[(b * num_heads + h)].
    const size_t num_heads = ctx.num_heads;
    const size_t head_dim = d_model / num_heads;

    // Chunked scan: inside a chunk the output is an intra-chunk (q.k) term plus the carried
    // state decayed by gamma^(t+1); the state then advances across the chunk boundary.
    constexpr size_t CHUNK_SIZE = subq::kAttentionChunkSize;

    // gamma^n for n = 0..CHUNK_SIZE per head, computed once per call. Calling std::pow inside
    // the head_dim^2 state-update loops used to dominate the runtime.
    std::vector<float> gamma_table(num_heads * (CHUNK_SIZE + 1));
    for (size_t h = 0; h < num_heads; ++h) {
        const float gamma = ctx.head_decay ? ctx.head_decay[h] : ctx.decay_factor;
        for (size_t n = 0; n <= CHUNK_SIZE; ++n) {
            gamma_table[h * (CHUNK_SIZE + 1) + n] = std::pow(gamma, static_cast<float>(n));
        }
    }

    // Scratch reused for every chunk of every (batch, head) (was allocated per chunk).
    std::vector<float> q_chunk(CHUNK_SIZE * head_dim);
    std::vector<float> k_chunk(CHUNK_SIZE * head_dim);

    for (size_t b = 0; b < batch; ++b) {
        const size_t qkv_offset_base = b * seq_len * d_model;
        for (size_t h = 0; h < num_heads; ++h) {
            const float* gamma_pow = &gamma_table[h * (CHUNK_SIZE + 1)];
            float* S_curr = &S[(b * num_heads + h) * head_dim * head_dim];
            const size_t col = h * head_dim;

            for (size_t c_start = 0; c_start < seq_len; c_start += CHUNK_SIZE) {
                const size_t remaining = seq_len - c_start;
                const size_t c_len = remaining < CHUNK_SIZE ? remaining : CHUNK_SIZE;

                // 1. ELU+1 feature maps for the chunk.
                for (size_t t = 0; t < c_len; ++t) {
                    const size_t qkv_offset = qkv_offset_base + (c_start + t) * d_model + col;
                    for (size_t i = 0; i < head_dim; ++i) {
                        const float q_val = Q[qkv_offset + i];
                        q_chunk[t * head_dim + i] = (q_val > 0.0f) ? (q_val + 1.0f) : std::exp(q_val);
                        const float k_val = K[qkv_offset + i];
                        k_chunk[t * head_dim + i] = (k_val > 0.0f) ? (k_val + 1.0f) : std::exp(k_val);
                    }
                }

                // 2. Outputs. Loops keep the innermost index contiguous (j) so they vectorise.
                for (size_t t = 0; t < c_len; ++t) {
                    float* out = &O[qkv_offset_base + (c_start + t) * d_model + col];
                    const float* q_t = &q_chunk[t * head_dim];

                    // Inter-chunk: O = gamma^(t+1) * (phi(Q_t) S_prev)
                    std::fill(out, out + head_dim, 0.0f);
                    for (size_t i = 0; i < head_dim; ++i) {
                        const float q_i = q_t[i];
                        const float* s_row = &S_curr[i * head_dim];
                        for (size_t j = 0; j < head_dim; ++j) out[j] += q_i * s_row[j];
                    }
                    const float decay_q = gamma_pow[t + 1];
                    for (size_t j = 0; j < head_dim; ++j) out[j] *= decay_q;

                    // Intra-chunk: sum over tau <= t of (phi(Q_t).phi(K_tau)) * gamma^(t-tau) * V_tau
                    for (size_t tau = 0; tau <= t; ++tau) {
                        const float* k_tau = &k_chunk[tau * head_dim];
                        const float* v_row = &V[qkv_offset_base + (c_start + tau) * d_model + col];
                        float dot_qk = 0.0f;
                        for (size_t i = 0; i < head_dim; ++i) dot_qk += q_t[i] * k_tau[i];
                        const float weight = dot_qk * gamma_pow[t - tau];
                        for (size_t j = 0; j < head_dim; ++j) out[j] += weight * v_row[j];
                    }
                }

                // 3. State across the chunk boundary:
                // S_next = gamma^c_len * S_prev + sum_tau gamma^(c_len-1-tau) * phi(K_tau)^T V_tau
                const float chunk_decay = gamma_pow[c_len];
                for (size_t idx = 0; idx < head_dim * head_dim; ++idx) S_curr[idx] *= chunk_decay;
                for (size_t tau = 0; tau < c_len; ++tau) {
                    const float step_decay = gamma_pow[c_len - 1 - tau];
                    const float* v_row = &V[qkv_offset_base + (c_start + tau) * d_model + col];
                    for (size_t i = 0; i < head_dim; ++i) {
                        const float k_scaled = step_decay * k_chunk[tau * head_dim + i];
                        float* s_row = &S_curr[i * head_dim];
                        for (size_t j = 0; j < head_dim; ++j) s_row[j] += k_scaled * v_row[j];
                    }
                }
                for (size_t idx = 0; idx < head_dim * head_dim; ++idx) {
                    if (subq::is_subnormal_or_zero(S_curr[idx])) S_curr[idx] = 0.0f;
                }
            }
        }
    }
#endif
}
