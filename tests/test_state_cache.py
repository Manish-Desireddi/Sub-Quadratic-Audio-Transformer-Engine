"""Recurrent state handoff between chunkwise_flash_linear_attention calls."""

import pytest

torch = pytest.importorskip("torch")

from subq_audio.autograd import chunkwise_flash_linear_attention as attention


def _inputs():
    torch.manual_seed(0)
    return (torch.randn(1, 2, 20, 4) for _ in range(3))


def test_state_handoff_matches_single_pass():
    q, k, v = _inputs()
    w = torch.tensor(1.0)
    whole, _ = attention(q, k, v, w)
    first, state = attention(q[:, :, :10], k[:, :, :10], v[:, :, :10], w)
    second, _ = attention(q[:, :, 10:], k[:, :, 10:], v[:, :, 10:], w, past_state=state)
    assert torch.allclose(torch.cat([first, second], dim=2), whole, atol=1e-5)


def test_explicit_state_and_normalizer_pair_matches_single_pass():
    # The normalizer travels with the state; a plain copy of the state tensor does not carry it.
    q, k, v = _inputs()
    w = torch.tensor(1.0)
    whole, _ = attention(q, k, v, w)
    first, state = attention(q[:, :, :10], k[:, :, :10], v[:, :, :10], w)
    pair = (state.clone(), state.Z.clone())
    second, _ = attention(q[:, :, 10:], k[:, :, 10:], v[:, :, 10:], w, past_state=pair)
    assert torch.allclose(torch.cat([first, second], dim=2), whole, atol=1e-5)


def test_copied_state_without_normalizer_is_rejected():
    # clone()/to()/index_select() drop the Python attribute that carries the normalizer. Using
    # the bare numerator state would silently give wrong outputs, so it must fail loudly.
    q, k, v = _inputs()
    w = torch.tensor(1.0)
    _, state = attention(q[:, :, :10], k[:, :, :10], v[:, :, :10], w)
    with pytest.raises(ValueError, match="normalizer"):
        attention(q[:, :, 10:], k[:, :, 10:], v[:, :, 10:], w, past_state=state.clone())
