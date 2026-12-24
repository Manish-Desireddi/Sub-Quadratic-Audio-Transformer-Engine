# 
# Copyright (c) 2026 Manish. All rights reserved.
# 
# This work is licensed under the terms of the MIT license.  
# For a copy, see <https://opensource.org/licenses/MIT>.
# 

import math
from typing import Optional, Tuple, Union, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


def feature_map(x: torch.Tensor) -> torch.Tensor:
    """
    ELU+1 feature map: phi(x) = ELU(x) + 1.
    Guarantees non-negativity and positive-definite kernel evaluations.
    """
    return F.elu(x) + 1.0


def feature_map_prime(x: torch.Tensor) -> torch.Tensor:
    """
    Derivative of ELU+1 feature map:
    phi'(x) = 1.0 if x > 0 else exp(x).
    """
    return torch.where(x > 0.0, torch.ones_like(x), torch.exp(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input tensor."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies Rotary Position Embedding (RoPE) to the query and key tensors.
    Supports (B, L, D), (1, L, D), or (B, H, L, D) cos/sin representations.
    """
    if cos.ndim == 3 and q.ndim == 4:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _normalize_attention_mask(
    attention_mask: Optional[torch.Tensor],
    target_dtype: torch.dtype,
    target_len: int,
) -> Optional[torch.Tensor]:
    """
    Normalizes arbitrary 2D, 3D, or 4D attention masks into an active-token boolean/float
    indicator mask of shape [B, 1, T, 1].
    """
    if attention_mask is None:
        return None

    if attention_mask.dtype == torch.bool:
        valid_mask = attention_mask.to(dtype=target_dtype)
    elif torch.is_floating_point(attention_mask):
        if (attention_mask < -1.0).any():
            valid_mask = (attention_mask >= -1.0).to(dtype=target_dtype)
        else:
            valid_mask = (attention_mask > 0.0).to(dtype=target_dtype)
    else:
        valid_mask = (attention_mask != 0).to(dtype=target_dtype)

    # Normalize to [B, 1, T, 1]
    if valid_mask.ndim == 2:  # [B, T]
        valid_mask = valid_mask.unsqueeze(1).unsqueeze(-1)
    elif valid_mask.ndim == 3:  # [B, 1, T] or [B, T, 1]
        if valid_mask.shape[1] == 1 and valid_mask.shape[2] == target_len:
            valid_mask = valid_mask.unsqueeze(-1)
        elif valid_mask.shape[2] == 1 and valid_mask.shape[1] == target_len:
            valid_mask = valid_mask.unsqueeze(1)
        else:
            valid_mask = (valid_mask.sum(dim=-1, keepdim=True) > 0).to(dtype=target_dtype)
            if valid_mask.shape[1] == target_len:
                valid_mask = valid_mask.unsqueeze(1)
    elif valid_mask.ndim == 4:  # [B, 1, L, S] or [B, H, L, S]
        if valid_mask.shape[-2] != valid_mask.shape[-1]:
            raise ValueError(
                f"4D attention_mask must be square [B, 1|H, T, T]; got {tuple(valid_mask.shape)}"
            )
        # A token is active only if it is a live query (row has any visible key)
        # AND a live key (column is visible to some query). The column test is what
        # catches key-padding masks of shape [B, 1, T, T].
        active_query = valid_mask.sum(dim=-1) > 0  # [B, H', T]
        active_key = valid_mask.sum(dim=-2) > 0    # [B, H', T]
        valid_mask = (active_query & active_key).to(dtype=target_dtype).unsqueeze(-1)
        if valid_mask.shape[1] > 1:
            valid_mask = valid_mask[:, :1, :, :]

    return valid_mask


def _raw_chunkwise_scan(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    v: torch.Tensor,
    log_gamma: torch.Tensor,
    past_state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Primitive kernelized associative scan over chunk blocks.
    Computes FLA recurrence for arbitrary value dimension Dv (e.g. D for numerator, 1 for denominator).
    """
    B, H, T, D = phi_q.shape
    Dv = v.shape[-1]

    S = (
        past_state.clone()
        if past_state is not None
        else torch.zeros((B, H, D, Dv), dtype=phi_q.dtype, device=phi_q.device)
    )

    pad_len = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_len > 0:
        phi_q = F.pad(phi_q, (0, 0, 0, pad_len))
        phi_k = F.pad(phi_k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        log_gamma = F.pad(log_gamma, (0, pad_len), value=0.0)

    T_padded = phi_q.shape[2]
    num_chunks = T_padded // chunk_size

    phi_q_c = phi_q.view(B, H, num_chunks, chunk_size, D)
    phi_k_c = phi_k.view(B, H, num_chunks, chunk_size, D)
    v_c = v.view(B, H, num_chunks, chunk_size, Dv)
    log_gamma_c = log_gamma.view(B, H, num_chunks, chunk_size)

    z = torch.cumsum(log_gamma_c, dim=-1)
    z_diff = z.unsqueeze(-1) - z.unsqueeze(-2)
    causal_mask = torch.tril(torch.ones((chunk_size, chunk_size), device=phi_q.device, dtype=torch.bool))
    z_diff = z_diff.masked_fill(~causal_mask, float("-inf"))
    M = torch.exp(z_diff).to(phi_q.dtype)

    qk = torch.matmul(phi_q_c, phi_k_c.transpose(-1, -2)) * M
    out_intra = torch.matmul(qk, v_c)

    z_end = z[:, :, :, -1:]
    chunk_decay = torch.exp(z_end).unsqueeze(-1).to(phi_q.dtype)
    k_decay = torch.exp(z_end - z).unsqueeze(-1).to(phi_q.dtype)
    kv_chunks = torch.matmul((phi_k_c * k_decay).transpose(-1, -2), v_c)
    q_decay = torch.exp(z).unsqueeze(-1).to(phi_q.dtype)

    out_chunks = []
    for c in range(num_chunks):
        out_inter_c = torch.matmul(phi_q_c[:, :, c] * q_decay[:, :, c], S)
        out_chunks.append(out_intra[:, :, c] + out_inter_c)
        S = chunk_decay[:, :, c] * S + kv_chunks[:, :, c]

    out = torch.stack(out_chunks, dim=2).reshape(B, H, T_padded, Dv)
    if pad_len > 0:
        out = out[:, :, :T, :]

    return out.contiguous(), S


def _raw_chunkwise_backward(
    phi_q: torch.Tensor,
    phi_k: torch.Tensor,
    v: torch.Tensor,
    log_gamma: torch.Tensor,
    dO: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reverse adjoint scan for primitive chunkwise associative block.
    """
    B, H, T, D = phi_q.shape
    Dv = v.shape[-1]

    pad_len = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_len > 0:
        phi_q = F.pad(phi_q, (0, 0, 0, pad_len))
        phi_k = F.pad(phi_k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        dO = F.pad(dO, (0, 0, 0, pad_len))
        log_gamma = F.pad(log_gamma, (0, pad_len), value=0.0)

    T_padded = phi_q.shape[2]
    num_chunks = T_padded // chunk_size

    phi_q_c = phi_q.view(B, H, num_chunks, chunk_size, D)
    phi_k_c = phi_k.view(B, H, num_chunks, chunk_size, D)
    v_c = v.view(B, H, num_chunks, chunk_size, Dv)
    dO_c = dO.view(B, H, num_chunks, chunk_size, Dv)
    log_gamma_c = log_gamma.view(B, H, num_chunks, chunk_size)

    z = torch.cumsum(log_gamma_c, dim=-1)
    z_diff = z.unsqueeze(-1) - z.unsqueeze(-2)
    causal_mask = torch.tril(torch.ones((chunk_size, chunk_size), device=phi_q.device, dtype=torch.bool))
    z_diff = z_diff.masked_fill(~causal_mask, float("-inf"))
    M = torch.exp(z_diff).to(phi_q.dtype)

    qk_unmasked = torch.matmul(phi_q_c, phi_k_c.transpose(-1, -2))

    z_end = z[:, :, :, -1:]
    chunk_decay = torch.exp(z_end).unsqueeze(-1).to(phi_q.dtype)
    k_decay = torch.exp(z_end - z).unsqueeze(-1).to(phi_q.dtype)
    kv_chunks = torch.matmul((phi_k_c * k_decay).transpose(-1, -2), v_c)
    q_decay = torch.exp(z).unsqueeze(-1).to(phi_q.dtype)

    # Pass 1: Forward checkpoints
    S_starts = []
    S_curr = torch.zeros((B, H, D, Dv), dtype=phi_q.dtype, device=phi_q.device)
    for c in range(num_chunks):
        S_starts.append(S_curr)
        S_curr = chunk_decay[:, :, c] * S_curr + kv_chunks[:, :, c]

    # Pass 2: Reverse adjoint scan
    dphi_q = torch.zeros_like(phi_q)
    dphi_k = torch.zeros_like(phi_k)
    dv = torch.zeros_like(v)
    dS_next = torch.zeros((B, H, D, Dv), dtype=phi_q.dtype, device=phi_q.device)
    dlog_gamma = torch.zeros_like(log_gamma_c)

    for c in range(num_chunks - 1, -1, -1):
        dO_chunk = dO_c[:, :, c]
        v_chunk = v_c[:, :, c]
        pq_chunk = phi_q_c[:, :, c]
        pk_chunk = phi_k_c[:, :, c]
        M_chunk = M[:, :, c]
        qk_u = qk_unmasked[:, :, c]

        A_chunk = qk_u * M_chunk
        dv_intra = torch.matmul(A_chunk.transpose(-1, -2), dO_chunk)
        dA_chunk = torch.matmul(dO_chunk, v_chunk.transpose(-1, -2))
        dScore = dA_chunk * M_chunk
        dpq_intra = torch.matmul(dScore, pk_chunk)
        dpk_intra = torch.matmul(dScore.transpose(-1, -2), pq_chunk)

        dM_score = dA_chunk * qk_u * M_chunk
        dM_score = torch.where(causal_mask, dM_score, torch.zeros_like(dM_score))
        dz_intra = dM_score.sum(dim=-1) - dM_score.sum(dim=-2)

        Sc = S_starts[c]
        qd = q_decay[:, :, c]
        kd = k_decay[:, :, c]
        cd = chunk_decay[:, :, c]

        dpq_inter = torch.matmul(dO_chunk, Sc.transpose(-1, -2)) * qd
        out_inter_c_val = torch.matmul(pq_chunk, Sc)
        dz_q = (dO_chunk * out_inter_c_val * qd).sum(dim=-1)

        dKV = dS_next
        dpk_inter = torch.matmul(v_chunk, dKV.transpose(-1, -2)) * kd
        dv_inter = torch.matmul(pk_chunk * kd, dKV)

        vk_term = (torch.matmul(v_chunk, dKV.transpose(-1, -2)) * pk_chunk).sum(dim=-1)
        dz_k = -vk_term * kd.squeeze(-1)
        dz_end_k = (vk_term * kd.squeeze(-1)).sum(dim=-1, keepdim=True)

        dcd = (dS_next * Sc).sum(dim=(-1, -2), keepdim=True)
        dz_end_cd = (dcd * cd).squeeze(-1)

        dz_c = dz_intra + dz_q + dz_k
        dz_c[:, :, -1:] += (dz_end_k + dz_end_cd)
        dlog_gamma[:, :, c] = torch.flip(torch.cumsum(torch.flip(dz_c, dims=[-1]), dim=-1), dims=[-1])

        dS_from_O = torch.matmul((pq_chunk * qd).transpose(-1, -2), dO_chunk)
        dS_next = dS_from_O + cd * dS_next

        dphi_q[:, :, c * chunk_size : (c + 1) * chunk_size] = dpq_intra + dpq_inter
        dphi_k[:, :, c * chunk_size : (c + 1) * chunk_size] = dpk_intra + dpk_inter
        dv[:, :, c * chunk_size : (c + 1) * chunk_size] = dv_intra + dv_inter

    if pad_len > 0:
        dphi_q = dphi_q[:, :, :T, :]
        dphi_k = dphi_k[:, :, :T, :]
        dv = dv[:, :, :T, :]
        dlog_gamma = dlog_gamma.view(B, H, T_padded)[:, :, :T]
    else:
        dlog_gamma = dlog_gamma.view(B, H, T)

    return dphi_q, dphi_k, dv, dlog_gamma


# Tokens handed to the scan at once when no gradient is needed. The scan's intermediates grow
# with this value, not with the sequence length, so inference memory stays flat.
DEFAULT_INFERENCE_SEGMENT = 2048


def _expand_decay(decay_w: torch.Tensor, B: int, H: int, T: int) -> torch.Tensor:
    """Decay logits broadcast to [B, H, T] from the supported layouts."""
    if decay_w.ndim == 0:
        decay_w = decay_w.view(1, 1, 1)
    elif decay_w.ndim == 1:
        decay_w = decay_w.view(1, H, 1) if decay_w.shape[0] == H else decay_w.view(1, 1, -1)
    elif decay_w.ndim == 2:
        decay_w = decay_w.view(B, 1, T) if decay_w.shape[1] == T else decay_w.view(B, H, 1)
    return decay_w.expand(B, H, T)


def _expand_log_gamma(decay_w: torch.Tensor, B: int, H: int, T: int) -> torch.Tensor:
    """log(sigmoid(w)) broadcast to [B, H, T] from the supported decay layouts."""
    return -F.softplus(-_expand_decay(decay_w, B, H, T))


def _single_direction_causal_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_w: torch.Tensor,
    past_state: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    chunk_size: int = 64,
    valid_mask: Optional[torch.Tensor] = None,
    segment_size: Optional[int] = None,
    normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Core causal chunkwise scan engine with D^{-0.5} query scaling and running denominator normalizer Z_t.
    Ensures unit-scale output activations bounded as convex combinations of V.

    The numerator and the denominator are one scan over [V | 1]. Without a gradient the sequence
    is processed in segments of `segment_size` tokens (default DEFAULT_INFERENCE_SEGMENT, 0 for a
    single pass) with the state carried between them.

    With `normalize=False` the raw [numerator | denominator] is returned in the accumulation dtype,
    so the bidirectional mode can add both directions before dividing.
    """
    B, H, T, D = q.shape
    Dv = v.shape[-1]
    scale = 1.0 / math.sqrt(D)

    # Half-precision activations are read as is, but the recurrence accumulates in float32:
    # in fp16 the state saturates at 65504 and loses small contributions on long sequences.
    cdt = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype

    if not isinstance(decay_w, torch.Tensor):
        decay_w_t = torch.tensor(decay_w, dtype=cdt, device=q.device)
    else:
        decay_w_t = decay_w.to(dtype=cdt, device=q.device)
    log_gamma = _expand_log_gamma(decay_w_t, B, H, T)

    # Parse past state
    S_past = None
    Z_past = None
    if isinstance(past_state, tuple):
        S_past = past_state[0]
        if len(past_state) > 1:
            Z_past = past_state[1]
    elif isinstance(past_state, torch.Tensor):
        S_past = past_state
        Z_past = getattr(past_state, "Z", None)
        # The normalizer rides along as a Python attribute, which clone(), to(), index_select()
        # and serialization drop. Restarting it at zero beside a carried numerator gives wrong
        # outputs without any error, so refuse unless the state is genuinely empty.
        if Z_past is None and bool(past_state.any()):
            raise ValueError(
                "past_state has lost its normalizer; pass the state object returned by the "
                "previous call or the pair (state, state.Z)"
            )

    state = None
    if S_past is not None:
        if Z_past is None:
            Z_past = torch.zeros(S_past.shape[:-1] + (1,), dtype=S_past.dtype, device=S_past.device)
        state = torch.cat([S_past.to(cdt), Z_past.to(cdt)], dim=-1)

    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, decay_w_t)
    )
    seg = DEFAULT_INFERENCE_SEGMENT if segment_size is None else segment_size
    if needs_grad or seg <= 0 or seg >= T:
        seg = T
    else:
        seg = max(chunk_size, (seg // chunk_size) * chunk_size)

    out = None
    for start in range(0, T, seg):
        end = min(start + seg, T)
        q_s = q[:, :, start:end].to(cdt)
        k_s = k[:, :, start:end].to(cdt)
        v_s = v[:, :, start:end].to(cdt)
        lg_s = log_gamma[:, :, start:end]
        phi_q = feature_map(q_s) * scale
        phi_k = feature_map(k_s)
        ones = torch.ones((B, H, end - start, 1), dtype=cdt, device=q.device)

        vm = None
        if valid_mask is not None:
            vm = valid_mask[:, :, start:end].expand(B, H, end - start, 1).to(cdt)
            phi_k = phi_k * vm
            v_s = v_s * vm
            ones = ones * vm
            lg_s = torch.where(vm.squeeze(-1) > 0, lg_s, torch.zeros_like(lg_s))

        scanned, state = _raw_chunkwise_scan(
            phi_q, phi_k, torch.cat([v_s, ones], dim=-1), lg_s, past_state=state, chunk_size=chunk_size
        )
        if normalize:
            seg_out = scanned[..., :Dv] / torch.clamp(scanned[..., Dv:], min=1e-5)
            if vm is not None:
                seg_out = seg_out * vm
            seg_out = seg_out.to(q.dtype)
        else:
            seg_out = scanned

        if seg == T:
            out = seg_out
        else:
            if out is None:
                out = torch.empty((B, H, T, seg_out.shape[-1]), dtype=seg_out.dtype, device=seg_out.device)
            out[:, :, start:end] = seg_out

    S_next = state[..., :Dv].contiguous()
    # Attach normalizer state Z to matrix state S for seamless O(1) caching
    setattr(S_next, "Z", state[..., Dv:].contiguous())

    return out.contiguous(), S_next


def _bidirectional_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_w: Union[torch.Tensor, float],
    past_state: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    chunk_size: int = 64,
    valid_mask: Optional[torch.Tensor] = None,
    segment_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Non-causal attention as one normalised average over past and future:
    (N_fwd + N_bwd - N_self) / (Z_fwd + Z_bwd - Z_self).

    Both scans include the current token, so its term is removed once from each sum. Normalising
    the directions separately and subtracting v instead gives the token a weight near -1.
    """
    B, H, T, D = q.shape
    cdt = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    decay = _expand_decay(torch.as_tensor(decay_w, dtype=cdt, device=q.device), B, H, T)

    fwd, next_state = _single_direction_causal_scan(
        q, k, v, decay, past_state=past_state, chunk_size=chunk_size, valid_mask=valid_mask,
        segment_size=segment_size, normalize=False,
    )
    bwd, _ = _single_direction_causal_scan(
        q.flip(2), k.flip(2), v.flip(2), decay.flip(2), chunk_size=chunk_size,
        valid_mask=valid_mask.flip(2) if valid_mask is not None else None,
        segment_size=segment_size, normalize=False,
    )
    total = fwd + bwd.flip(2)

    z_self = (feature_map(q.to(cdt)) * feature_map(k.to(cdt))).sum(-1, keepdim=True) / math.sqrt(D)
    if valid_mask is not None:
        z_self = z_self * valid_mask.to(cdt)
    out = (total[..., :-1] - z_self * v.to(cdt)) / torch.clamp(total[..., -1:] - z_self, min=1e-5)
    if valid_mask is not None:
        out = out * valid_mask.to(cdt)
    return out.to(q.dtype), next_state


def chunkwise_flash_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_w: torch.Tensor,
    past_state: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    chunk_size: int = 64,
    attention_mask: Optional[torch.Tensor] = None,
    is_causal: bool = True,
    segment_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized Chunkwise Parallel Flash Linear Attention.
    Supports causal autoregressive recurrence and bidirectional non-causal encoder scans,
    Grouped-Query Attention expansion, running denominator normalization, and padding mask state protection.
    """
    is_3d = (q.ndim == 3)
    if is_3d:
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)

    B, H, T, D = q.shape
    valid_mask = _normalize_attention_mask(attention_mask, q.dtype, T)

    if is_causal:
        out, next_state = _single_direction_causal_scan(
            q, k, v, decay_w, past_state=past_state, chunk_size=chunk_size, valid_mask=valid_mask,
            segment_size=segment_size,
        )
    else:
        # Encoder blocks (e.g. WhisperEncoder, BertModel)
        out, next_state = _bidirectional_scan(
            q, k, v, decay_w, past_state=past_state, chunk_size=chunk_size, valid_mask=valid_mask,
            segment_size=segment_size,
        )

    if is_3d:
        out = out.squeeze(1)

    return out.contiguous(), next_state


def _attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_w: torch.Tensor,
    grad_output: torch.Tensor,
    chunk_size: int = 64,
    valid_mask: Optional[torch.Tensor] = None,
    is_causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Analytic adjoint of the normalised attention, causal or bidirectional. The quotient rule is
    applied once to the full numerator and denominator, then each scan direction is reversed.
    """
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)

    phi_q = feature_map(q) * scale
    phi_k = feature_map(k)
    log_gamma = _expand_log_gamma(decay_w, B, H, T)
    ones = torch.ones((B, H, T, 1), dtype=q.dtype, device=q.device)
    if valid_mask is not None:
        vm = valid_mask.expand(B, H, T, 1)
        phi_k = phi_k * vm
        v = v * vm
        ones = ones * vm
        log_gamma = torch.where(vm.squeeze(-1) > 0, log_gamma, torch.zeros_like(log_gamma))
        grad_output = grad_output * vm

    # Numerator and denominator share one scan over [V | 1], as in the forward pass.
    v1 = torch.cat([v, ones], dim=-1)
    total, _ = _raw_chunkwise_scan(phi_q, phi_k, v1, log_gamma, chunk_size=chunk_size)
    if not is_causal:
        reverse = (phi_q.flip(2), phi_k.flip(2), v1.flip(2), log_gamma.flip(2))
        bwd, _ = _raw_chunkwise_scan(*reverse, chunk_size=chunk_size)
        z_self = (phi_q * phi_k).sum(-1, keepdim=True)
        total = total + bwd.flip(2) - z_self * v1

    N = total[..., :-1]
    Z = torch.clamp(total[..., -1:], min=1e-5)
    dN = grad_output / Z
    dZ = -(grad_output * N).sum(dim=-1, keepdim=True) / (Z * Z)
    d_total = torch.cat([dN, dZ], dim=-1)

    dphi_q, dphi_k, dv1, dlog_gamma = _raw_chunkwise_backward(
        phi_q, phi_k, v1, log_gamma, d_total, chunk_size=chunk_size
    )
    if not is_causal:
        rev_q, rev_k, rev_v1, rev_lg = _raw_chunkwise_backward(
            *reverse, d_total.flip(2), chunk_size=chunk_size
        )
        dz_self = (d_total * v1).sum(-1, keepdim=True)
        dphi_q = dphi_q + rev_q.flip(2) - dz_self * phi_k
        dphi_k = dphi_k + rev_k.flip(2) - dz_self * phi_q
        dv1 = dv1 + rev_v1.flip(2) - z_self * d_total
        dlog_gamma = dlog_gamma + rev_lg.flip(2)

    dQ = dphi_q * scale * feature_map_prime(q)
    dK = dphi_k * feature_map_prime(k)
    dV = dv1[..., :-1]
    if valid_mask is not None:
        dQ, dK, dV = dQ * vm, dK * vm, dV * vm
        dlog_gamma = torch.where(vm.squeeze(-1) > 0, dlog_gamma, torch.zeros_like(dlog_gamma))

    # Reduce to the caller's decay layout: the adjoint of broadcasting is a sum.
    with torch.enable_grad():
        w = decay_w.detach().requires_grad_(True)
        expanded = _expand_log_gamma(w, B, H, T)
    dw, = torch.autograd.grad(expanded, w, dlog_gamma)
    return dQ, dK, dV, dw


class SubQAttentionFunction(torch.autograd.Function):
    """
    Exact analytical autograd bridge for Sub-Quadratic Associative Linear Attention.
    Implements Flash Linear Attention with vectorized chunkwise operations, running normalizer Z_t,
    padding mask protection, bidirectional support, and O(1) intermediate boundary state checkpoints.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay_w: torch.Tensor,
        chunk_size: int = 64,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError(f"Shape mismatch: Q:{q.shape}, K:{k.shape}, V:{v.shape}")

        out, _ = chunkwise_flash_linear_attention(
            q, k, v, decay_w, chunk_size=chunk_size, attention_mask=attention_mask, is_causal=is_causal
        )
        ctx.save_for_backward(
            q,
            k,
            v,
            decay_w if isinstance(decay_w, torch.Tensor) else torch.tensor(decay_w, dtype=q.dtype, device=q.device),
        )
        ctx.chunk_size = chunk_size
        ctx.is_3d = (q.ndim == 3)
        ctx.is_causal = is_causal
        if attention_mask is not None:
            ctx.valid_mask = _normalize_attention_mask(attention_mask, q.dtype, q.shape[-2 if q.ndim >= 3 else 1])
        else:
            ctx.valid_mask = None
        return out

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        q, k, v, decay_w = ctx.saved_tensors
        chunk_size = getattr(ctx, "chunk_size", 64)
        is_3d = getattr(ctx, "is_3d", False)
        is_causal = getattr(ctx, "is_causal", True)
        valid_mask = getattr(ctx, "valid_mask", None)

        if is_3d:
            q = q.unsqueeze(1)
            k = k.unsqueeze(1)
            v = v.unsqueeze(1)
            grad_output = grad_output.unsqueeze(1)

        dQ, dK, dV, dw = _attention_backward(
            q, k, v, decay_w, grad_output, chunk_size=chunk_size, valid_mask=valid_mask, is_causal=is_causal
        )

        if is_3d:
            dQ = dQ.squeeze(1)
            dK = dK.squeeze(1)
            dV = dV.squeeze(1)

        grad_q = dQ.contiguous()
        grad_k = dK.contiguous()
        grad_v = dV.contiguous()
        grad_w = dw.contiguous()

        grads = (grad_q, grad_k, grad_v, grad_w)
        if len(ctx.needs_input_grad) > 4:
            return grads + (None,) * (len(ctx.needs_input_grad) - 4)
        return grads


class SubQLinearAttention(nn.Module):
    """
    Sub-Quadratic Associative Linear Attention layer.
    Features:
    - Grouped-Query Attention (GQA) & Multi-Query Attention (MQA) support
    - Causal decoding and bidirectional encoder scanning modes
    - D^{-0.5} scaling & running denominator normalizer Z_t
    - Per-head RMSNorm stabilization
    - Rotary Position Embedding (RoPE) support
    - Padding mask state protection (attention_mask)
    - Learnable base temporal decay with optional dynamic input-dependent gating
    - Pre-LayerNorm and Hugging Face Transformer compatibility
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 1,
        num_key_value_heads: Optional[int] = None,
        decay_init: float = 0.99,
        bias: bool = False,
        use_data_dependent_gating: bool = True,
        is_causal: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_heads
        self.head_dim = hidden_size // num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.use_data_dependent_gating = use_data_dependent_gating
        self.is_causal = is_causal

        if self.head_dim * num_heads != hidden_size:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}")
        if self.num_heads % self.num_key_value_heads != 0:
            raise ValueError(f"num_heads {num_heads} must be divisible by num_key_value_heads {self.num_key_value_heads}")

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        # Per-head RMSNorm stabilization to maintain unit-scale activations
        if hasattr(nn, "RMSNorm"):
            self.head_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        else:
            self.head_norm = None

        decay_init_clamped = min(max(decay_init, 1e-4), 1.0 - 1e-4)
        init_w = math.log(decay_init_clamped / (1.0 - decay_init_clamped))
        self.raw_decay = nn.Parameter(torch.full((num_heads,), init_w, dtype=torch.float32))

        if self.use_data_dependent_gating:
            self.gate_proj = nn.Linear(hidden_size, num_heads, bias=bias)
        else:
            self.gate_proj = None

    @property
    def decay_factor(self) -> torch.Tensor:
        """Returns bounded base decay factor gamma = sigmoid(raw_decay) in (0, 1)."""
        return torch.sigmoid(self.raw_decay)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_state: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = hidden_states.shape

        Q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, D]
        K = self.k_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [B, KV_H, L, D]
        V = self.v_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [B, KV_H, L, D]

        # Apply Rotary Position Embeddings (RoPE) if provided
        if position_embeddings is not None:
            cos, sin = position_embeddings
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        if self.num_key_value_groups > 1:
            K = K.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, L, D]
            V = V.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, L, D]

        if self.use_data_dependent_gating and self.gate_proj is not None:
            gate = self.gate_proj(hidden_states).transpose(1, 2)  # [B, H, L]
            decay_w = self.raw_decay.view(1, self.num_heads, 1) + gate  # [B, H, L]
        else:
            decay_w = self.raw_decay

        # The recurrent state S accumulates phi(K)^T V over the whole sequence; in fp16 it overflows
        # on utterance-length inputs (observed as NaN under autocast), so the scan runs in fp32.
        io_dtype = Q.dtype
        if io_dtype in (torch.float16, torch.bfloat16):
            Q, K, V = Q.float(), K.float(), V.float()
            decay_w = decay_w.float()
            if isinstance(past_state, torch.Tensor):
                past_state = past_state.float()
        with torch.autocast(device_type=Q.device.type, enabled=False):
            out, next_state = chunkwise_flash_linear_attention(
                Q, K, V, decay_w,
                past_state=past_state,
                attention_mask=attention_mask,
                is_causal=self.is_causal,
            )
        out = out.to(io_dtype)

        # Apply per-head RMSNorm
        if self.head_norm is not None:
            out = self.head_norm(out)
        else:
            out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-5)

        out = out.transpose(1, 2).contiguous().view(B, L, self.hidden_size)
        projected = self.out_proj(out)

        return projected, (next_state if use_cache else None)


# Backward compatibility alias
SubQuadraticAttention = SubQLinearAttention
