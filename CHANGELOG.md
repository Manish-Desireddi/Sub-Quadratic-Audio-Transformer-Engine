# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `benchmarks/h5/confidence.py`: speaker-level bootstrap intervals for H5 and H6. The H5 gap is 0.64 (95 % interval 0.46 to 0.85).

## [v1.1.0] - 2026-12-24

### Added
- Explicit recurrence state in the C++ engine and Python bindings (`state`, `num_heads`, `head_decay`), so a stream can be processed in chunks with the state carried across them.
- Chunk-parallel CUDA/HIP forward scan; 4096-token chunk at d_model 256 went from 138 ms to 2.1 ms on an RTX 4050.
- Segmented no-grad inference in the torch layer and `SubQAudioModel.stream` / `SubQAudioForCausalLM.stream` with bounded activation memory.
- `SUBQ_CUDA_ARCHITECTURES` CMake variable for builds without a GPU present.
- Architecture decision records in `docs/adr/`, libFuzzer targets for the safetensors loader and packet decoder, an ASan/UBSan CI job, a Windows C++ CI job.
- `tests/test_docs_consistency.py`, guarding README, CONTRIBUTING, CI and packaging claims.
- `test` and `hf` extras.

- Research governance: PR template, CODEOWNERS, `docs/research/` with the claims table and a pre-registered H5/H6 protocol, `benchmarks/scaling_study.py`, `benchmarks/h5/` (distillation and evaluation scripts).
- `bypass_transformer_with_subq(..., return_tuple_arity=...)` for Hugging Face releases whose attention call site unpacks 3 values.

### Research results
- H3 and H4 (linear time, flat streamed memory) measured on CPU, 1k to 64k tokens.
- H5 and H6 met with the joint-normalised bidirectional operator: wav2vec2-base-960h distilled on train-clean-100 scores 4.02 % WER on test-clean against the teacher's 3.38 % (gap 0.64, bound 2.0), and the gap does not grow from 10 s to 120 s. One seed, bidirectional only. Earlier attempts that failed are recorded in `docs/research/h5_h6_protocol.md`.

### Changed
- **Breaking for bidirectional checkpoints:** `SubQLinearAttention(is_causal=False)` is one normalised average over past and future instead of `fwd + bwd - v`, which gave each token a weight near -1 on itself. Weights trained with the old form need retraining. Causal mode is unchanged.
- The CLI zeroes the recurrence state before the first chunk and rejects `--seq-len` above 16384 with an error message. Worker-thread failures report a message and exit with status 1 instead of terminating the process.
- A second cached-decoding step on a surgered Hugging Face model raises `NotImplementedError` instead of silently restarting from zero state.
- `--weights` and `load_weights` validate the file and report that it is not used by the kernels.
- CI: least-privilege permissions, job timeouts, concurrency, Python 3.10 and 3.12, actions pinned by commit; wheels build on `master`, are smoke-tested and an sdist is built.
- Documentation rewritten from measurements; the Metal backend, the constant-memory-regardless-of-context claim and the old benchmark table were removed because the code does not support them.

### Fixed
- Cached generation on a surgered Hugging Face model is refused again on transformers releases that pass the cache as `cache`; it ran and silently restarted from zero state at every step.
- On GCC and Clang, fast-math removed the check that rejects a NaN or infinite decay, so the kernels accepted one.
- The engine builds with GCC 10 (manylinux2014), which lacks `std::bit_cast`.
- `SubQLinearAttention` runs the recurrent scan in fp32 under fp16/bf16 autocast; fp16 accumulation overflowed on utterance-length inputs.
- GIL held during compute in the bindings.
- `SubQEngine.forward(head_decay=...)` crashed with an access violation on CUDA builds: device buffers were labelled as host memory.
- Bidirectional mode reversed `[B, H]` decay over heads and did not reverse `[T]` decay over time in the backward scan.
- Distillation trainer: per-token KD loss, layer pairing by name, hook buffers cleared.
- `tests/download_audio.py` exits nonzero when the download fails.
- `tests/test_version_consistency.py` no longer needs `tomllib` (Python 3.10).

### Removed
- `setup.py` and `UPDATE_DRAFT.md`.
- `0xDEADBEEF` as a recognised foreign magic number.

## [v1.0.1]

### Added
- Dynamic CUDA/ROCm hardware telemetry.
- BFloat16 kernel abstraction.
- Rigorous pytest validation suite, fuzzing pipelines, and 1M token continuous endurance scripts.
- Real-world audio ingestion tests and verification suite.
- Python PyBind11 wrapper building.

### Changed
- Modernized CMake policies (CMP0148 FindPython fixes, MSVC/NVCC build isolation).
- Overhauled test suite and verification logic.
- Synchronized repository documentation with v1.0 production architecture and verified benchmarks.

### Fixed
- Fixed C++ compilation errors for `test_network_ingest.cpp` related to rvalue binding.
- Implemented `std::mutex` lock to prevent GIL-bypassing race conditions in Python FFI.
- Secured safetensors parser against `SIZE_MAX` overflow.
- Silenced CMP0148 FindPython warnings.
- Enforced subnormal FTZ/DAZ bounds in calculations.
- Fixed 32-byte header packing size alignment for Python `struct` module unpacking.
- Resolved `_tied_weights_keys` attribute error for HuggingFace `save_pretrained`.

## [1.0.0] - Initial Release

### Added
- O(1) Memory Causal Attention.
- Exact PyTorch TRL backward pass support.
- Core architecture with CI/CD and wheels deployment.
- O(1) Kernel Fusion and ROCm/HIP cross-backend dispatch.
