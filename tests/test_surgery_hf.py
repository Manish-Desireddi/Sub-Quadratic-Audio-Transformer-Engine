"""Attention surgery on real Hugging Face model classes (tiny configs, random weights)."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM

from subq_audio.surgery import SubQBypassAttention, bypass_transformer_with_subq


def _tiny_llama(num_heads, num_kv_heads):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("num_heads,num_kv_heads", [(4, 4), (4, 2), (4, 1)])
def test_surgery_infers_kv_heads_from_hf_llama(num_heads, num_kv_heads):
    model = _tiny_llama(num_heads, num_kv_heads)
    model, info = bypass_transformer_with_subq(model)
    assert len(info) == 2
    for entry in info:
        assert entry["num_heads"] == num_heads
        assert entry["num_key_value_heads"] == num_kv_heads
    ids = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits
    assert logits.shape == (1, 10, 64)
    assert torch.isfinite(logits).all()
    assert any(isinstance(m, SubQBypassAttention) for m in model.modules())


def test_cached_generation_on_surgered_hf_model_fails_loudly():
    # The adapter cannot keep SubQ state inside a Hugging Face Cache, so a second step on the
    # same cache would silently restart from zero state. It must refuse instead.
    transformers = pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).eval()
    bypass_transformer_with_subq(model, target_select_suffixes=("self_attn",))
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        model(ids)  # one forward on a fresh cache is fine
        with pytest.raises(NotImplementedError, match="use_cache=False"):
            model.generate(ids, max_new_tokens=4, do_sample=False, use_cache=True)
        out = model.generate(ids, max_new_tokens=4, do_sample=False, use_cache=False)
    assert out.shape[1] == 10


def test_surgery_return_tuple_arity_matches_the_call_site():
    # Wav2Vec2 unpacks 2 or 3 values depending on the transformers release; the other length must fail.
    import inspect
    import re

    pytest.importorskip("transformers")
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    from subq_audio.surgery import bypass_transformer_with_subq

    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_stride=(5, 2), conv_kernel=(10, 3), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2)
    model = Wav2Vec2Model(cfg).eval()
    call_site = inspect.getsource(type(model.encoder.layers[0]).forward)
    arity = len(re.search(r"([\w, ]+?)\s*=\s*self\.attention\(", call_site).group(1).split(","))
    x = torch.randn(1, 2000)
    with pytest.raises(ValueError):
        bypass_transformer_with_subq(Wav2Vec2Model(cfg).eval(), target_select_suffixes=("attention",),
                                     return_tuple_arity=5 - arity)[0](x)
    student, info = bypass_transformer_with_subq(model, target_select_suffixes=("attention",), return_tuple_arity=arity)
    assert len(info) == 2 and all(not i["is_causal"] for i in info)
    with torch.no_grad():
        assert student(x).last_hidden_state.shape[-1] == 32
