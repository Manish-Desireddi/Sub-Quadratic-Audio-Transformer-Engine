# Architecture: Sub-Quadratic Audio Transformer Engine

This document describes what the code does. Decisions and their reasons are in [docs/adr](docs/adr/README.md); where this text and an ADR disagree, fix this text.

## 1. The quadratic problem

Scaled dot-product attention computes

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
```

The $N \times N$ score matrix costs $O(N^2)$ memory and compute. Audio at 16 kHz or 44.1 kHz yields long sequences, so the matrix does not fit on a small GPU.

## 2. Linear attention as a recurrence

Replacing softmax with the positive feature map $\phi(x) = \text{ELU}(x) + 1$ lets us reorder $(\phi(Q)\phi(K)^T)V$ into $\phi(Q)(\phi(K)^T V)$. For causal attention this becomes a recurrence over a fixed-size state:

```math
S_t = \gamma S_{t-1} + \phi(K_t)^T V_t, \qquad O_t = \phi(Q_t)\, S_t
```

`S` is $d_h \times d_h$ per head ($d_h = d_{model} / \text{heads}$), row = key feature, column = value feature. $\gamma \in [0, 1]$ is the decay; the state is updated before the read, so the current token has weight 1. Cost is $O(N \cdot d_h \cdot d_{model})$, linear in $N$. The invariants are in [ADR-0006](docs/adr/0006-attention-recurrence-invariants.md).

The $\text{ELU}(x) + 1$ map is applied inside the scan kernels, so no intermediate tensor is written.

### Two operators

The C++ kernels compute the recurrence above, unnormalised, in float32. The PyTorch layer (`SubQLinearAttention`) computes a normalised variant: $\phi(Q)$ is scaled by $d^{-1/2}$ and divided by a clamped running denominator $Z_t = \gamma Z_{t-1} + \phi(K_t)^T$. They are different operators on purpose ([ADR-0007](docs/adr/0007-engine-scope-and-streaming.md), decision 6).

### State and streaming

The state is an explicit argument (`AttentionContext::S`; `state` in the Python bindings). Feeding a long sequence in pieces and carrying the state gives the same result as one pass, so memory for the state does not depend on the sequence length. Memory for one call still holds that call's Q, K, V and O. The CLI therefore caps a chunk at `AUDIO_CHUNK_CAPACITY` (16,384 samples).

On the PyTorch side, inference without autograd runs the scan in 2048-token segments with the state carried across them, and `SubQAudioModel.stream` also carries per-layer state and an incremental convolutional frontend, so activation memory is bounded by the chunk size.

## 3. Backends

| Backend | Forward | Backward |
| :--- | :--- | :--- |
| CPU | chunked scan, 64-token chunks | yes, checkpointed |
| CUDA | chunk-parallel scan | not implemented (throws) |
| HIP | same sources as CUDA through `gpu_macros.hpp`; not exercised in this repository | not implemented (throws) |

The GPU forward runs three kernels per super-block of up to 64 chunks: the state contributed by each chunk, a sequential scan of the states across chunks, and the per-chunk outputs. Boundary states live in a workspace capped at 64 MiB. It supports `head_dim <= 1024`. Autograd for training goes through PyTorch ([ADR-0007](docs/adr/0007-engine-scope-and-streaming.md)).

`include/gpu_macros.hpp` maps the CUDA and HIP runtime calls to one set of names so the kernel sources compile for either. There is no Metal backend: Apple Silicon and other CPUs run the portable CPU path.

## 4. Memory arena

To avoid driver allocation calls on the hot path the engine allocates one arena at start-up.

1. Allocation advances a plain, non-atomic offset, rounded up to 256 bytes.
2. The arena is not thread-safe: allocate from one thread. Requests beyond capacity throw rather than grow.
3. `get_offset()` / `set_offset()` let a streaming loop reuse the same scratch region each chunk. Individual allocations are never freed.

See [ADR-0003](docs/adr/0003-bump-pointer-arena.md). The arena holds the tensors of the chunk being processed, so peak use is about $4 \cdot B \cdot T \cdot d_{model}$ floats plus the state.

## 5. Weights and audio ingest

- A `.safetensors` file is memory-mapped read-only and validated (bounds, dtype whitelist, shape-to-byte-length match, no overlapping or duplicate tensors) before anything is allocated. Tensors are copied once into the arena and the mapping is released. No kernel consumes these weights; see ADR-0007.
- Audio chunks from `libsndfile` or the network receiver go into a ring buffer with a single consumer. Network ingest runs one thread per client, so producers are serialized with a mutex; when the ring is full the oldest chunk is overwritten ([ADR-0002](docs/adr/0002-audio-ring-buffer.md)). The wire format is in [ADR-0001](docs/adr/0001-subq-wire-protocol.md) and the security posture in [ADR-0005](docs/adr/0005-ingest-security-posture.md).
- Chunks are uploaded host to device as pageable copies; pinned memory is not used.

## 6. Python boundary

- Results cross the FFI boundary as NumPy arrays whose buffers are owned by a `py::capsule`.
- The GIL is released while the C++ engine computes. The engine takes a mutex after releasing the GIL, so concurrent Python threads serialize on the engine instead of blocking the interpreter.
