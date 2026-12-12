# 
# Copyright (c) 2026 Manish. All rights reserved.
# 
# This work is licensed under the terms of the MIT license.  
# For a copy, see <https://opensource.org/licenses/MIT>.
# 

import math
from typing import Iterable, Iterator, Optional, Tuple, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.generation.utils import GenerationMixin

from subq_audio.autograd import SubQLinearAttention


class _StreamingConv1d:
    """Exact incremental evaluation of an nn.Conv1d over a stream.

    Keeps only the unconsumed tail of the zero-padded input, so memory is bounded by the kernel
    size and the chunk length. `feed` returns the outputs that are complete; `finish` appends the
    right padding and returns the rest, matching a single padded pass.
    """

    def __init__(self, conv: nn.Conv1d):
        self.conv = conv
        self.buffer: Optional[torch.Tensor] = None

    def _run(self) -> torch.Tensor:
        k, s = self.conv.kernel_size[0], self.conv.stride[0]
        length = self.buffer.shape[-1]
        if length < k:
            return self.buffer.new_zeros(self.buffer.shape[0], self.conv.out_channels, 0)
        n_out = (length - k) // s + 1
        out = F.conv1d(self.buffer, self.conv.weight, self.conv.bias, stride=s)
        self.buffer = self.buffer[..., n_out * s:]
        return out

    def feed(self, x: torch.Tensor) -> torch.Tensor:
        if self.buffer is None:
            left = x.new_zeros(x.shape[0], x.shape[1], self.conv.padding[0])
            self.buffer = left
        self.buffer = torch.cat([self.buffer, x], dim=-1)
        return self._run()

    def finish(self) -> torch.Tensor:
        if self.buffer is None:
            return None
        right = self.buffer.new_zeros(self.buffer.shape[0], self.buffer.shape[1], self.conv.padding[0])
        self.buffer = torch.cat([self.buffer, right], dim=-1)
        return self._run()


class SubQAudioConfig(PretrainedConfig):
    """
    Configuration class for Sub-Quadratic Audio Transformer models.
    Compatible with Hugging Face PretrainedConfig and Model Hub serialization.
    """
    model_type = "subq_audio"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 256,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        intermediate_size: int = 1024,
        hidden_act: str = "gelu",
        decay_init: float = 0.99,
        sample_rate: int = 24000,
        audio_channels: int = 1,
        max_position_embeddings: int = 4096,
        layer_norm_eps: float = 1e-5,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        use_data_dependent_gating: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.decay_init = decay_init
        self.sample_rate = sample_rate
        self.audio_channels = audio_channels
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.use_data_dependent_gating = use_data_dependent_gating

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class SubQAudioMLP(nn.Module):
    """
    Feed-Forward Network (MLP) block for SubQ transformer.
    """

    def __init__(self, config: SubQAudioConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        
        if config.hidden_act == "gelu":
            self.act_fn = nn.GELU()
        elif config.hidden_act == "silu":
            self.act_fn = nn.SiLU()
        elif config.hidden_act == "relu":
            self.act_fn = nn.ReLU()
        else:
            raise ValueError(f"Unsupported hidden_act {config.hidden_act!r}; expected 'gelu', 'silu' or 'relu'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act_fn(self.fc1(x)))


class SubQAudioBlock(nn.Module):
    """
    Transformer block with Pre-LayerNorm, Sub-Quadratic Associative Attention, and MLP.
    """

    def __init__(self, config: SubQAudioConfig):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        use_gating = getattr(config, "use_data_dependent_gating", True)
        self.self_attn = SubQLinearAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            decay_init=config.decay_init,
            bias=False,
            use_data_dependent_gating=use_gating,
        )
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SubQAudioMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_state: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-LayerNorm Attention with residual
        normed = self.input_layernorm(hidden_states)
        attn_out, next_state = self.self_attn(
            normed, past_state=past_state, attention_mask=attention_mask, use_cache=use_cache
        )
        hidden_states = hidden_states + attn_out

        # Pre-LayerNorm MLP with residual
        normed_mlp = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(normed_mlp)
        hidden_states = hidden_states + mlp_out

        return hidden_states, next_state


class SubQAudioPreTrainedModel(PreTrainedModel):
    """
    Base PreTrainedModel class for SubQ Audio models.
    """
    config_class = SubQAudioConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        """Sub-Quadratic models use linear recurrent state matrix tuples for O(1) memory."""
        return False

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=std)
            if hasattr(module, "bias") and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


class SubQAudioModel(SubQAudioPreTrainedModel):
    """
    Backbone transformer model without LM head.
    """

    def __init__(self, config: SubQAudioConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.audio_frontend = nn.Sequential(
            nn.Conv1d(
                config.audio_channels,
                config.hidden_size,
                kernel_size=16,
                stride=4,
                padding=6,
            ),
            nn.GELU(),
            nn.Conv1d(
                config.hidden_size,
                config.hidden_size,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )
        self.layers = nn.ModuleList([SubQAudioBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def stream(
        self,
        chunks: Iterable[torch.Tensor],
        kind: str = "input_values",
    ) -> Iterator[torch.Tensor]:
        """Runs the backbone over an iterable of chunks and yields hidden states per chunk.

        Activation memory is bounded by the chunk size: the waveform frontend is evaluated
        incrementally and every layer carries its recurrent state from one chunk to the next.
        The concatenated output equals a single forward pass. `kind` is "input_values"
        (waveform [B, samples]), "input_ids" or "inputs_embeds".
        """
        if kind not in ("input_values", "input_ids", "inputs_embeds"):
            raise ValueError(f"Unsupported stream kind {kind!r}")
        states: List[Optional[torch.Tensor]] = [None] * len(self.layers)
        convs = [m for m in self.audio_frontend if isinstance(m, nn.Conv1d)]
        stages = [_StreamingConv1d(c) for c in convs]
        act = self.audio_frontend[1]

        def run_layers(hidden: torch.Tensor) -> torch.Tensor:
            for i, layer in enumerate(self.layers):
                hidden, states[i] = layer(hidden, past_state=states[i], use_cache=True)
            return self.norm(hidden)

        def frontend(chunk: Optional[torch.Tensor]) -> torch.Tensor:
            first, second = stages
            if chunk is not None:
                if chunk.ndim == 2:
                    chunk = chunk.unsqueeze(1)
                y = act(first.feed(chunk))
                z = second.feed(y)
            else:
                y_tail = first.finish()
                z = second.feed(act(y_tail)) if y_tail is not None else None
                tail = second.finish()
                z = tail if z is None else torch.cat([z, tail], dim=-1) if tail is not None else z
            return z

        with torch.no_grad():
            for chunk in chunks:
                if kind == "input_values":
                    frames = frontend(chunk).transpose(1, 2)
                elif kind == "input_ids":
                    frames = self.embed_tokens(chunk)
                else:
                    frames = chunk
                if frames.shape[1] > 0:
                    yield run_layers(frames)
            if kind == "input_values":
                frames = frontend(None)
                if frames is not None and frames.shape[-1] > 0:
                    yield run_layers(frames.transpose(1, 2))

    def _frame_mask(self, sample_mask: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Maps a per-sample mask to frontend frames, assuming right padding."""
        if sample_mask.ndim != 2:
            raise ValueError("attention_mask for input_values must be 2-D [batch, samples]")
        lengths = (sample_mask != 0).sum(dim=-1)
        for conv in (m for m in self.audio_frontend if isinstance(m, nn.Conv1d)):
            k, st, pad = conv.kernel_size[0], conv.stride[0], conv.padding[0]
            lengths = torch.div(lengths + 2 * pad - k, st, rounding_mode="floor") + 1
        lengths = lengths.clamp(min=0, max=num_frames)
        return (torch.arange(num_frames, device=sample_mask.device)[None, :] < lengths[:, None]).long()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_values: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        inputs_specified = sum(x is not None for x in [input_ids, inputs_embeds, input_values])
        if inputs_specified > 1:
            raise ValueError("You cannot specify more than one of input_ids, inputs_embeds, and input_values")
        elif input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        elif inputs_embeds is not None:
            hidden_states = inputs_embeds
        elif input_values is not None:
            if input_values.ndim == 2:
                input_values = input_values.unsqueeze(1)
            hidden_states = self.audio_frontend(input_values).transpose(1, 2)
            if attention_mask is not None and attention_mask.shape[-1] != hidden_states.shape[1]:
                attention_mask = self._frame_mask(attention_mask, hidden_states.shape[1])
        else:
            raise ValueError("You have to specify either input_ids, inputs_embeds, or input_values")

        all_hidden_states = () if output_hidden_states else None
        next_decoder_cache = () if use_cache else None

        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            layer_past = past_key_values[idx] if past_key_values is not None else None
            hidden_states, next_state = layer(
                hidden_states, past_state=layer_past, attention_mask=attention_mask, use_cache=use_cache
            )
            if use_cache:
                next_decoder_cache += (next_state,)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, next_decoder_cache, all_hidden_states] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_decoder_cache,
            hidden_states=all_hidden_states,
        )


class SubQAudioForCausalLM(SubQAudioPreTrainedModel, GenerationMixin):
    """
    Hugging Face PreTrainedModel for Causal Language and Audio Generation.
    Full compatibility with GenerationMixin (.generate()), DPO, GRPO, and TRL.
    """

    def __init__(self, config: SubQAudioConfig):
        super().__init__(config)
        self.model = SubQAudioModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            input_values=input_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (logits, outputs.past_key_values) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )

    def stream(self, chunks: Iterable[torch.Tensor], kind: str = "input_values") -> Iterator[torch.Tensor]:
        """Yields logits per chunk; see SubQAudioModel.stream for the memory and equality guarantees."""
        for hidden in self.model.stream(chunks, kind=kind):
            yield self.lm_head(hidden)

    def prepare_inputs_for_generation(
        self, input_ids: torch.LongTensor, past_key_values=None, **kwargs
    ) -> dict:
        attention_mask = kwargs.get("attention_mask")
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
            if attention_mask is not None:
                # The recurrent state already holds the masked prefix; only the new token's flag is needed.
                attention_mask = attention_mask[:, -input_ids.shape[1]:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
        }
