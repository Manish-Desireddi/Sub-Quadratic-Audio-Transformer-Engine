# ADR-0006: Linear-attention recurrence semantics and kernel invariants

Status: proposed (reconstructed). Date: 2026-12-02. Derived from `src/kernels/*`,
`include/kernels.hpp` and the tests in `tests/test_attention.cpp`; the original intent is not
recorded anywhere, so the rationale below is inferred.

## Context
These rules were enforced only by code. Several were broken or ambiguous at the audit
snapshot (rows K-002, K-009, K-013): precision was ignored, decay was unchecked, and the chunk
size existed as two independent constants.

## Decision (what the code does)
- Recurrence per batch item: `S_t = gamma * S_{t-1} + phi(K_t)^T V_t`, then
  `O_t = phi(Q_t) S_t`, with `phi(x) = x + 1` for `x > 0`, else `exp(x)`. The state is updated
  before the read, so the current token contributes with weight 1.
- State layout `[batch, d_model, d_model]`, row = key feature, column = value feature. It lives
  in `ctx.S`, persists across calls, and the caller zeroes it for a new stream.
- `gamma` must be finite and within `[0, 1]`. 0 keeps no history, 1 never forgets.
- All compute is FP32. Descriptors with another precision are rejected, not converted.
- Subnormal state values are flushed to zero after each update. The test is on exponent bits so
  NaN and inf are never flushed (fast-math could otherwise hide poisoned state).
- The CPU forward scans in chunks of `subq::kAttentionChunkSize` (64). Backward uses it as the
  minimum checkpoint stride and grows the stride to about sqrt(T) (cap 1024) to cut boundary
  storage. Both recurrences are sequential, so the stride does not change gradients.
- Fast-math applies only to the three kernel translation units.
- GPU forward needs `d_model <= 1024` (one thread per state column). There is no GPU backward;
  both backward entry points throw on GPU builds.

## Consequences
- Changing the chunk size changes floating-point summation order in the forward pass, so
  results move within tolerance but not bitwise.
- Callers that reuse a stream must keep `ctx.S` alive between calls.
- Any new precision needs its own kernel and validator change, not a descriptor flag.

## Owner to confirm
That `gamma = 1` (no forgetting) is intended to stay valid, and that "CPU backward only" is the
intended product boundary for gradients.
