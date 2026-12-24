# ADR-0007: Engine scope, streaming state and GPU scan

Status: proposed (reconstructed during the production-readiness retrospective)

## Context

The C++ engine is a kernel runtime for the linear-attention recurrence. The CLI feeds it Q, K, V
derived from audio samples and `--weights` loads a safetensors file that no kernel consumes
(K-008, P-009, I-006). Inference on a low-end GPU needs three properties: time linear in the
sequence, memory independent of the sequence, and a state that survives across calls.

## Decision

1. Scope. The C++ engine ships kernels and state handling, not a model. `--weights` and
   `load_weights` validate and parse a file and say so; they do not imply a trained model runs.
   The supported path for a trained audio model is `subq_audio.model` on PyTorch.
2. State. The recurrence state is an explicit in/out argument (`AttentionContext::S`, `state` /
   `state_ptr` in the bindings), shaped `[batch * num_heads, head_dim, head_dim]`. Streaming
   keeps it between calls; its size is independent of the sequence length.
3. Heads. `AttentionContext::num_heads` splits `d_model` into heads that each own their state and
   may have their own decay (`head_decay`). Cost and state per token are `d_model^2 / num_heads`.
4. GPU scan. Chunk-parallel, three kernels per super-block of up to 64 chunks: per-chunk state
   contribution, sequential state scan across chunks, per-chunk outputs. Boundary states live in
   a workspace capped at 64 MiB, so extra memory does not grow with the sequence.
5. Torch inference. Without autograd the scan runs in segments (default 2048 tokens) with the
   state carried across them, and `SubQAudioModel.stream` carries per-layer state and an
   incremental convolutional frontend so activation memory is bounded by the chunk size.

6. Two operators, kept apart. The C++ kernels compute the unnormalised recurrence of ADR-0006.
   The PyTorch layer (`SubQLinearAttention`) computes the normalised one: `phi(Q)` scaled by
   `D^-0.5`, divided by a clamped running denominator, per-token gating allowed. Unifying them
   would change the outputs of every trained model or every kernel benchmark, so they stay
   separate and each is documented as its own operator (P-010, P-013). `AudioTransformerEngine`
   sends float32 CUDA tensors and NumPy arrays to the C++ kernels and everything else to PyTorch.
7. Bidirectional blocks. The non-causal mode is one normalised average over past and future,
   `(N_f + N_b - N_self) / (Z_f + Z_b - Z_self)`: both scans include the current token, so its
   term is removed once from each sum. Weights are non-negative and sum to one.
   Superseded 2026-12-23: the mode was `fwd + bwd - v` with each scan normalised separately. That
   assumes a token's own weight is 1 in each direction; it is close to 0, so the subtraction left
   it near -1 (layer means -0.68 to -0.94 in the attempt-3 speech student). Checkpoints trained
   with the old form are not compatible with the new one (P-012).
8. Hugging Face caches. A surgered model cannot keep SubQ state inside a `Cache` and the block
   never advances the cache length, so a second step on the same cache would silently restart
   from zero state. The adapter raises `NotImplementedError` on that second use; use
   `use_cache=False` or `SubQAudioForCausalLM` (P-015).

## Consequences

- RTX 4050, 4096-token chunk, single head: D=256 went from 138 ms to 2.1 ms, D=1024 from 707 ms
  to 33 ms (4.2 ms with 16 heads).
- Training stays on the PyTorch autograd path; GPU backward is not implemented in C++.
- FP16/BF16 compute is not provided (ADR-0006); the CLI rejects those precisions.
