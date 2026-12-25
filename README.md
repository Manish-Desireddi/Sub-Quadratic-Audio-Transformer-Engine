<div align="center">

# Sub-Quadratic Audio Transformer Engine

Linear-time causal attention with an explicit recurrence state, for streaming audio on small GPUs.

[![C++20](https://img.shields.io/badge/C++-20-blue.svg)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-tested-green.svg)](https://developer.nvidia.com/cuda-zone)
[![ROCm](https://img.shields.io/badge/ROCm-HIP_build,_untested-red.svg)](https://rocm.docs.amd.com/en/latest/)
[![CPU](https://img.shields.io/badge/CPU-portable_C++-blue.svg)](https://isocpp.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## Why

Softmax attention needs an $N \times N$ score matrix, so memory and compute grow quadratically with the sequence length $N$. Continuous audio produces long sequences (tens of thousands of frames within minutes).

This engine uses the positive feature map $\phi(x) = \text{ELU}(x) + 1$, which lets the attention be computed as a recurrence over a fixed-size state:

$$S_t = \gamma S_{t-1} + \phi(K_t)^\top V_t, \qquad O_t = \phi(Q_t)\, S_t$$

Compute is linear in $N$. The state is $d \times d$ per head and never grows, so a stream can run indefinitely if it is fed in pieces and the state is carried between them (see below). Memory for one call is still linear in the length of that call: the arena holds Q, K, V and O for the chunk.

## Measured performance

RTX 4050 laptop GPU, CUDA build, `subq_cli --benchmark`, batch 1, $d_{model}=256$, float32, single head:

| Chunk length | Mean latency | Throughput | Arena used |
| :--- | :--- | :--- | :--- |
| 1,024 | 0.69 ms | 1.5M tokens/s | 4.25 MB |
| 16,384 | 6.5 ms | 2.5M tokens/s | 64 MB |

Kernel time for a 4096-token chunk, single head, before and after the chunk-parallel scan:

| d_model | before | now |
| :--- | :--- | :--- |
| 64 | 11.9 ms | 0.6 ms |
| 256 | 138 ms | 2.1 ms |
| 1024 | 707 ms | 33 ms (4.2 ms with 16 heads) |

Reproduce with `subq_cli --benchmark -s <chunk> -d <d_model> -n 50`. Numbers on other hardware are not published; run the command on yours.

PyTorch layer against softmax, one causal attention layer on CPU (Ryzen, 8 threads), hidden size 256, 4 heads, streamed in 2,048-token segments. Softmax is `scaled_dot_product_attention` without its projections:

| Tokens | This layer | Softmax |
| :--- | :--- | :--- |
| 2,048 | 18 ms, 36 MB | 6 ms, 9 MB |
| 8,192 | 52 ms, 38 MB | 106 ms, 16 MB |
| 65,536 | 0.33 s, 38 MB | 6.66 s, 72 MB |

Softmax is faster and smaller on short inputs; this layer pays off beyond roughly 4,000 to 8,000 tokens. Timings on this laptop vary by up to about 2x between runs. Reproduce with `python benchmarks/scaling_study.py`; raw numbers are in `benchmarks/results/`.

## Speech quality after distillation

`facebook/wav2vec2-base-960h` with all 12 softmax attention layers replaced and distilled on LibriSpeech train-clean-100, scored on the full test-clean set under a pre-registered protocol:

| | Teacher (softmax) | Student (this operator) | Bound |
| :--- | :--- | :--- | :--- |
| Word error rate | 3.38 % | 4.02 % (gap 0.64, 95 % interval 0.46 to 0.85) | gap <= 2.0 |
| Change of the gap from 10 s to 120 s of audio | | -1.18 points | <= 1.0 |

One seed, one teacher, bidirectional attention only. The quality of the causal, streaming form is not measured yet. test-clean had been scored for earlier, failed attempts; all of them are recorded in the [protocol](docs/research/h5_h6_protocol.md).

## Streaming inference on a low-end GPU

State is explicit, so audio of any length runs in bounded memory. The CLI limits one chunk to 16,384 samples; longer audio is several chunks with the state carried across them.

```python
# Trained model (PyTorch): activations bounded by the chunk size, output equals one full pass.
model = SubQAudioForCausalLM.from_pretrained(path).half().cuda().eval()
for logits in model.stream(chunks_of_waveform):   # chunks: [batch, samples] tensors, any length
    ...

# Kernel engine (NumPy / CUDA tensors): carry the recurrence state between calls.
state = np.zeros((batch * heads, d_model // heads, d_model // heads), dtype=np.float32)
for q, k, v in pieces:                             # [batch, t, d_model]; heads split d_model
    out = engine.forward(q, k, v, decay_factor=0.97, state=state, num_heads=heads)
```

PyTorch CPU, 4-layer model, 160 s of 16 kHz audio: one pass peaks at +3.1 GB; `stream` with 1 s chunks peaks at +35 MB and is faster. `SubQAudioForCausalLM` is in `subq_audio.model` and needs the `hf` extra.

Limits: the C++ kernels compute in float32 (the torch path accepts fp16/bf16 and accumulates in float32). The C++ engine does not use `--weights`; see [ADR-0007](docs/adr/0007-engine-scope-and-streaming.md). Cached decoding through a Hugging Face `Cache` raises on surgered models; use `use_cache=False` or `SubQAudioForCausalLM`.

## Architecture

The math and memory layout are described in the [Architecture document](Architecture.md); design decisions are in [docs/adr](docs/adr/README.md).

```mermaid
graph TD
    subgraph Host[Host CPU & Memory]
        A[libsndfile / network audio] -->|chunks| B(Ring buffer, single consumer)
        Z[.safetensors] -->|mmap, validated| C[Parsed tensors]
    end
    subgraph Dev[Device: CUDA, HIP or CPU]
        B -->|host to device copy| D[(Memory arena)]
        D --> E{Backend}
        E -->|CUDA| F[Chunk-parallel scan]
        E -->|HIP| G[Chunk-parallel scan]
        E -->|CPU| H[Chunked scan]
        F --> I[S_t state, d x d per head]
        G --> I
        H --> I
        I --> J[O_t = phi Q_t S_t]
    end
    subgraph API[Python API]
        J -->|pybind11| K[NumPy / torch tensors]
    end
```

## Install

Requires CMake 3.24+ and a C++20 compiler. A CUDA toolkit or ROCm is optional; without one the build falls back to the CPU path.

```bash
git clone https://github.com/Manish-Desireddi/Sub-Quadratic-Audio-Transformer-Engine.git
cd Sub-Quadratic-Audio-Transformer-Engine
python -m venv venv
venv\Scripts\activate        # Windows; use `source venv/bin/activate` elsewhere
pip install -e .             # CUDA if a toolkit is found, otherwise CPU
```

| Goal | Command |
| :--- | :--- |
| AMD ROCm/HIP | `USE_ROCM=1 pip install -e .` |
| Force the CPU path | `pip install -e . -C cmake.define.FORCE_CPU=ON` |
| Build for chosen GPU architectures (no GPU at build time) | `pip install -e . -C cmake.define.SUBQ_CUDA_ARCHITECTURES="75;86"` |
| Hugging Face model and surgery | `pip install -e ".[hf]"` |

Apple Silicon and Intel/AMD CPUs use the portable CPU path. It is not part of CI on macOS, so treat it as unverified there.

## Quickstart

```python
import numpy as np
import subq_audio

engine = subq_audio.SubQEngine(256 * 1024 * 1024)   # fixed 256 MB arena, allocated once

Q = np.random.rand(1, 1024, 256).astype(np.float32)
K = np.random.rand(1, 1024, 256).astype(np.float32)
V = np.random.rand(1, 1024, 256).astype(np.float32)
output = engine.forward(Q, K, V)                     # decay_factor defaults to 0.99
```

`engine.load("model.safetensors")` validates and parses a weights file but `forward` does not consume it.

## Features

- **Linear-time causal attention** with an explicit, carryable $d \times d$ state per head, multi-head and per-head decay.
- **Backends**: CUDA and HIP chunk-parallel scan (workspace capped at 64 MiB), and a CPU path. Only CUDA and CPU are exercised in this repository's tests.
- **Backward pass**: CPU backward kernels and a PyTorch autograd bridge for fine-tuning. GPU backward is not implemented and throws.
- **Fused feature map**: $\phi(x) = \text{ELU}(x) + 1$ is applied inside the scan kernels.
- **Memory arena**: bump-pointer allocator with checkpoint and rewind; requests beyond capacity throw ([ADR-0003](docs/adr/0003-bump-pointer-arena.md)).
- **Hardened ingest**: `.safetensors` is memory-mapped and fully validated before use; network ingest uses a versioned wire protocol, an optional auth token (a warning is printed when listening beyond loopback without one), and a drop-oldest ring buffer ([ADR-0001](docs/adr/0001-subq-wire-protocol.md), [ADR-0002](docs/adr/0002-audio-ring-buffer.md), [ADR-0005](docs/adr/0005-ingest-security-posture.md)). Parsers are fuzzed in CI.
- **GIL released during compute**, so Python threads are not blocked by a long call; calls into one engine are serialized.
- **Flush-to-zero**: CUDA kernels are built with `-ftz=true`; the CPU kernels build with fast-math.

## Configuration

| Parameter | Description | Default |
|----------|-------------|---------|
| `SubQEngine(vram_capacity)` | Bytes in the engine's memory arena | required (examples use 256 MB) |
| `forward(decay_factor=)` | Decay $\gamma$, clamped away from 0 and 1 | `0.99` |
| `forward(state=)` | In/out recurrence state, shape `[B*H, d/H, d/H]` | zeros |
| `forward(num_heads=)` | Heads; must divide `d_model` | `1` |
| `forward(head_decay=)` | Per-head decay, shape `[H]` | uses `decay_factor` |
| `subq_cli --seq-len` | Samples per chunk, at most 16,384 | `1024` |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for build and test commands.

## License

This project is licensed under the terms of the [MIT License](LICENSE).
