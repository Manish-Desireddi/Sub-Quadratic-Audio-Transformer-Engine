"""Bidirectional mode against its explicit O(T^2) definition: one normalised kernel average."""
import math

import pytest
import torch

from subq_audio.autograd import (
    SubQAttentionFunction,
    chunkwise_flash_linear_attention,
    feature_map,
)

B, H, T, D = 2, 3, 37, 4


def _inputs(seed=0, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64, generator=g) for _ in range(3))
    w = 2.0 + torch.randn(B, H, T, dtype=torch.float64, generator=g)
    return [t.requires_grad_(requires_grad) for t in (q, k, v, w)]


def _mask():
    mask = torch.ones(B, T, dtype=torch.long)
    mask[0, 29:] = 0
    mask[1, :5] = 0
    return mask


def _log_gamma(w):
    """[B, H, T] log decay for every supported layout of the decay logits."""
    if w.ndim == 1 and w.shape[0] == H:
        w = w.view(1, H, 1)
    elif w.ndim == 2 and w.shape == (B, H):
        w = w.view(B, H, 1)
    elif w.ndim == 2:
        w = w.view(B, 1, T)
    return torch.nn.functional.logsigmoid(w).expand(B, H, T)


def _reference(q, k, v, w, mask=None):
    valid = torch.ones(B, T, dtype=q.dtype) if mask is None else mask.to(q.dtype)
    lg = _log_gamma(w) * valid[:, None]
    c = torch.cumsum(lg, dim=-1)
    # Past key j < i decays by gamma_{j+1..i}; future key j > i by gamma_{i..j-1}.
    past = c[..., :, None] - c[..., None, :]
    before = c - lg
    future = before[..., None, :] - before[..., :, None]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    decay = torch.exp(torch.where(causal, past, future))
    kernel = feature_map(q) @ feature_map(k).transpose(-1, -2) / math.sqrt(D)
    weights = kernel * decay * valid[:, None, None, :]
    weights = weights / weights.sum(-1, keepdim=True)
    return (weights @ v) * valid[:, None, :, None]


@pytest.mark.parametrize("chunk_size", [8, 64])
@pytest.mark.parametrize("masked", [False, True])
def test_matches_explicit_definition(chunk_size, masked):
    q, k, v, w = _inputs()
    mask = _mask() if masked else None
    out, _ = chunkwise_flash_linear_attention(
        q, k, v, w, chunk_size=chunk_size, attention_mask=mask, is_causal=False
    )
    torch.testing.assert_close(out, _reference(q, k, v, w, mask), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("shape", [(H,), (B, H), (B, T)])
def test_decay_layouts(shape):
    q, k, v, _ = _inputs()
    w = 1.0 + torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    out, _ = chunkwise_flash_linear_attention(q, k, v, w, chunk_size=8, is_causal=False)
    torch.testing.assert_close(out, _reference(q, k, v, w), rtol=1e-9, atol=1e-9)


def test_weights_are_a_convex_combination():
    q, k, _, w = _inputs()
    eye = torch.eye(T, dtype=torch.float64).expand(B, H, T, T)
    weights, _ = chunkwise_flash_linear_attention(q, k, eye, w, chunk_size=8, is_causal=False)
    assert weights.min() >= -1e-12
    torch.testing.assert_close(weights.sum(-1), torch.ones(B, H, T, dtype=torch.float64))


def test_segmented_inference_matches_single_pass():
    q, k, v, w = _inputs()
    whole, _ = chunkwise_flash_linear_attention(q, k, v, w, chunk_size=8, is_causal=False, segment_size=0)
    parts, _ = chunkwise_flash_linear_attention(q, k, v, w, chunk_size=8, is_causal=False, segment_size=16)
    torch.testing.assert_close(parts, whole)


@pytest.mark.parametrize("masked", [False, True])
def test_analytic_adjoint_matches_reference_gradient(masked):
    mask = _mask() if masked else None
    cot = torch.randn(B, H, T, D, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    analytic, expected = _inputs(requires_grad=True), _inputs(requires_grad=True)
    (SubQAttentionFunction.apply(*analytic, 8, mask, False) * cot).sum().backward()
    (_reference(*expected, mask) * cot).sum().backward()
    for a, e in zip(analytic, expected):
        torch.testing.assert_close(a.grad, e.grad, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("shape", [(H,), (B, H), (B, T)])
def test_analytic_adjoint_decay_layouts(shape):
    q, k, v, _ = _inputs()
    init = 1.0 + torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    a, e = init.clone().requires_grad_(), init.clone().requires_grad_()
    SubQAttentionFunction.apply(q, k, v, a, 8, None, False).square().sum().backward()
    _reference(q, k, v, e).square().sum().backward()
    torch.testing.assert_close(a.grad, e.grad, rtol=1e-8, atol=1e-8)
