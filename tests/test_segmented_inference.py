"""Inference runs in bounded segments with the recurrent state carried across them."""

import pytest

torch = pytest.importorskip("torch")

from subq_audio import autograd as ag
from subq_audio.autograd import SubQLinearAttention, chunkwise_flash_linear_attention


def _qkv(B=2, H=3, T=1000, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, H, T, D, generator=g) for _ in range(3))


@pytest.mark.parametrize("decay_kind", ["scalar", "per_head", "per_token"])
def test_segmented_matches_single_pass(decay_kind):
    q, k, v = _qkv()
    B, H, T, _ = q.shape
    decay = {
        "scalar": torch.tensor(2.0),
        "per_head": torch.linspace(1.0, 3.0, H),
        "per_token": torch.randn(B, H, T),
    }[decay_kind]
    with torch.no_grad():
        ref, ref_state = chunkwise_flash_linear_attention(q, k, v, decay, segment_size=0)
        out, state = chunkwise_flash_linear_attention(q, k, v, decay, segment_size=128)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state, ref_state, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state.Z, ref_state.Z, rtol=1e-4, atol=1e-4)


def test_segmented_with_padding_mask_and_past_state():
    q, k, v = _qkv(T=700)
    decay = torch.tensor(2.0)
    mask = torch.ones(2, 700)
    mask[1, 500:] = 0
    with torch.no_grad():
        _, past = chunkwise_flash_linear_attention(q[:, :, :200], k[:, :, :200], v[:, :, :200], decay)
        ref, _ = chunkwise_flash_linear_attention(
            q[:, :, 200:], k[:, :, 200:], v[:, :, 200:], decay,
            past_state=past, attention_mask=mask[:, 200:], segment_size=0)
        out, _ = chunkwise_flash_linear_attention(
            q[:, :, 200:], k[:, :, 200:], v[:, :, 200:], decay,
            past_state=past, attention_mask=mask[:, 200:], segment_size=128)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_scan_never_sees_more_than_one_segment(monkeypatch):
    # Memory of the scan scales with the tokens handed to it at once, so bound that.
    seen = []
    real = ag._raw_chunkwise_scan

    def spy(phi_q, *args, **kwargs):
        seen.append(phi_q.shape[2])
        return real(phi_q, *args, **kwargs)

    monkeypatch.setattr(ag, "_raw_chunkwise_scan", spy)
    q, k, v = _qkv(T=1000)
    with torch.no_grad():
        chunkwise_flash_linear_attention(q, k, v, torch.tensor(2.0), segment_size=256)
    assert max(seen) <= 256
    assert sum(seen) >= 1000


def test_numerator_and_denominator_share_one_scan(monkeypatch):
    calls = []
    real = ag._raw_chunkwise_scan
    monkeypatch.setattr(ag, "_raw_chunkwise_scan", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    q, k, v = _qkv(T=64)
    with torch.no_grad():
        chunkwise_flash_linear_attention(q, k, v, torch.tensor(2.0), segment_size=0)
    assert len(calls) == 1


def test_gradients_unchanged_when_grad_is_required():
    # Segmentation is an inference path; training keeps a single differentiable pass.
    q, k, v = (t.clone().requires_grad_(True) for t in _qkv(T=300))
    out, _ = chunkwise_flash_linear_attention(q, k, v, torch.tensor(2.0), segment_size=64)
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_module_default_segments_long_inputs(monkeypatch):
    seen = []
    real = ag._raw_chunkwise_scan
    monkeypatch.setattr(ag, "_raw_chunkwise_scan", lambda p, *a, **kw: (seen.append(p.shape[2]), real(p, *a, **kw))[1])
    torch.manual_seed(0)
    layer = SubQLinearAttention(hidden_size=32, num_heads=2).eval()
    with torch.no_grad():
        layer(torch.randn(1, 5000, 32))
    assert max(seen) <= ag.DEFAULT_INFERENCE_SEGMENT


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_io_keeps_float32_state(dtype):
    # Activations in half precision halve memory; the recurrence itself must accumulate in
    # float32 or the state saturates on long sequences.
    q, k, v = _qkv(T=600)
    decay = torch.tensor(2.5)
    with torch.no_grad():
        ref, ref_state = chunkwise_flash_linear_attention(q, k, v, decay)
        out, state = chunkwise_flash_linear_attention(q.to(dtype), k.to(dtype), v.to(dtype), decay.to(dtype))
    assert out.dtype == dtype
    assert state.dtype == torch.float32 and state.Z.dtype == torch.float32
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(state, ref_state, rtol=5e-2, atol=5e-1)


def test_half_precision_long_sequence_does_not_overflow():
    q = torch.full((1, 1, 20000, 8), 3.0, dtype=torch.float16)
    v = torch.full((1, 1, 20000, 8), 50.0, dtype=torch.float16)
    with torch.no_grad():
        out, state = chunkwise_flash_linear_attention(q, q, v, torch.tensor(8.0, dtype=torch.float16))
    assert torch.isfinite(out.float()).all()
    assert torch.isfinite(state).all()


def test_module_runs_in_bfloat16():
    torch.manual_seed(0)
    layer = SubQLinearAttention(hidden_size=32, num_heads=2).to(torch.bfloat16).eval()
    with torch.no_grad():
        out, state = layer(torch.randn(1, 300, 32, dtype=torch.bfloat16), use_cache=True)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    assert state.dtype == torch.float32
