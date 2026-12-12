"""SubQAudioForCausalLM boundaries: config validation, padding, audio-frontend masks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from subq_audio.model import SubQAudioConfig, SubQAudioForCausalLM, SubQAudioMLP


def _model():
    torch.manual_seed(0)
    cfg = SubQAudioConfig(
        vocab_size=50, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64
    )
    return SubQAudioForCausalLM(cfg).eval()


def test_unknown_activation_is_rejected():
    # An unrecognised name used to fall back to GELU without a word.
    with pytest.raises(ValueError, match="hidden_act"):
        SubQAudioMLP(SubQAudioConfig(hidden_act="swish", hidden_size=8, intermediate_size=8))


def test_generate_honours_left_padding():
    model = _model()
    ids = torch.tensor([[5, 6, 7, 8]])
    padded = torch.tensor([[0, 0, 5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        ref = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False)
        out = model.generate(padded, attention_mask=mask, max_new_tokens=5, do_sample=False)
    assert ref[0, 4:].tolist() == out[0, 6:].tolist()


def test_cached_generation_matches_uncached():
    model = _model()
    ids = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        cached = model.generate(ids, max_new_tokens=6, do_sample=False, use_cache=True)
        plain = model.generate(ids, max_new_tokens=6, do_sample=False, use_cache=False)
    assert cached.tolist() == plain.tolist()


def test_audio_input_accepts_sample_level_attention_mask():
    # The frontend downsamples 8x; a per-sample mask must be mapped to frames.
    model = _model()
    wave = torch.randn(2, 800)
    mask = torch.ones(2, 800, dtype=torch.long)
    mask[1, 400:] = 0
    with torch.no_grad():
        out = model(input_values=wave, attention_mask=mask)
    assert out.logits.shape[:2] == (2, 100)


@pytest.mark.parametrize("chunk", [8, 100, 333, 4096])
def test_stream_matches_full_forward_for_waveforms(chunk):
    model = _model()
    wave = torch.randn(2, 5000)
    with torch.no_grad():
        ref = model.model(input_values=wave).last_hidden_state
        parts = list(model.model.stream(wave.split(chunk, dim=-1)))
    out = torch.cat(parts, dim=1)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_stream_matches_full_forward_for_token_ids():
    model = _model()
    ids = torch.randint(0, 50, (2, 300))
    with torch.no_grad():
        ref = model.model(input_ids=ids).last_hidden_state
        out = torch.cat(list(model.model.stream(ids.split(37, dim=-1), kind="input_ids")), dim=1)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_stream_logits_match_causal_lm_forward():
    model = _model()
    wave = torch.randn(1, 2400)
    with torch.no_grad():
        ref = model(input_values=wave).logits
        out = torch.cat(list(model.stream(wave.split(500, dim=-1))), dim=1)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
