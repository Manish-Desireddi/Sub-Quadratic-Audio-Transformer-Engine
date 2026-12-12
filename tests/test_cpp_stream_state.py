"""C++ engine: state carried across calls, multi-head layout, per-head decay."""

import numpy as np
import pytest

from subq_audio import _C
from subq_audio.engine import AudioTransformerEngine


def _phi(x):
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0)))


def _reference(q, k, v, state, gamma, heads):
    """Sequential float64 recurrence; state is [B*H, Dh, Dh] and is returned updated."""
    b_, t_, d_ = q.shape
    dh = d_ // heads
    out = np.zeros(q.shape, dtype=np.float64)
    state = state.astype(np.float64).copy()
    for b in range(b_):
        for h in range(heads):
            s = state[b * heads + h]
            g = gamma[h] if np.ndim(gamma) else gamma
            cols = slice(h * dh, (h + 1) * dh)
            for t in range(t_):
                s = g * s + np.outer(_phi(k[b, t, cols]), v[b, t, cols])
                out[b, t, cols] = _phi(q[b, t, cols]) @ s
            state[b * heads + h] = s
    return out, state


def _data(b=2, t=150, d=12, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal((b, t, d)).astype(np.float32) for _ in range(3))


def test_state_carries_across_calls():
    engine = _C.SubQEngine(8 * 1024 * 1024, 0)
    q, k, v = _data(d=8)
    whole = engine.forward(q, k, v, 0.93)

    state = np.zeros((2, 8, 8), dtype=np.float32)
    first = engine.forward(q[:, :70], k[:, :70], v[:, :70], 0.93, state)
    second = engine.forward(q[:, 70:], k[:, 70:], v[:, 70:], 0.93, state)
    np.testing.assert_allclose(np.concatenate([first, second], axis=1), whole, rtol=1e-4, atol=1e-5)
    assert np.abs(state).max() > 0, "state was not updated in place"


@pytest.mark.parametrize("heads", [1, 3])
def test_multihead_with_per_head_decay_matches_reference(heads):
    engine = _C.SubQEngine(8 * 1024 * 1024, 0)
    q, k, v = _data(d=12)
    decay = np.linspace(0.5, 0.99, heads).astype(np.float32)
    state = np.zeros((2 * heads, 12 // heads, 12 // heads), dtype=np.float32)
    out = engine.forward(q, k, v, 0.0, state, heads, decay)
    ref, ref_state = _reference(q, k, v, np.zeros_like(state), decay, heads)
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(state, ref_state, rtol=2e-4, atol=2e-4)


def test_state_shape_and_dtype_are_validated():
    engine = _C.SubQEngine(8 * 1024 * 1024, 0)
    q, k, v = _data(d=8)
    with pytest.raises(RuntimeError, match="[Ss]tate"):
        engine.forward(q, k, v, 0.9, np.zeros((2, 8, 7), dtype=np.float32))
    with pytest.raises((RuntimeError, TypeError)):
        engine.forward(q, k, v, 0.9, np.zeros((2, 8, 8), dtype=np.float64))
    with pytest.raises(RuntimeError, match="heads"):
        engine.forward(q, k, v, 0.9, None, 3)


def test_wrapper_exposes_state_and_heads():
    engine = AudioTransformerEngine(8 * 1024 * 1024)
    q, k, v = _data(d=12)
    state = np.zeros((2 * 3, 4, 4), dtype=np.float32)
    out = engine.forward(q, k, v, 0.9, state=state, num_heads=3)
    ref, _ = _reference(q, k, v, np.zeros_like(state), 0.9, 3)
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)
