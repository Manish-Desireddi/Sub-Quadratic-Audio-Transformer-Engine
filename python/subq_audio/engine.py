"""
High-level engine lifecycle and polymorphic tensor execution wrapper for Sub-Quadratic Audio Transformer.
"""

from typing import Any, Dict, Optional, Tuple, Union
import math
import os
import numpy as np
import numpy.typing as npt

from . import _C

TensorLike = Union[np.ndarray, Any]

# Single source of truth for the decay clamp used when converting gamma to logit space.
DECAY_CLAMP_EPS: float = _C.DECAY_CLAMP_EPS


class AudioTransformerEngine:
    """
    Production wrapper for Sub-Quadratic Audio Transformer Engine.
    Supports polymorphic execution with zero-copy NumPy arrays and PyTorch tensors.
    """
    def __init__(
        self,
        vram_capacity: int = 32 * 1024 * 1024,
        device_id: int = 0,
    ) -> None:
        self._vram_capacity = vram_capacity
        self._device_id = device_id
        self._engine = _C.SubQEngine(vram_capacity, device_id)

    @property
    def device_id(self) -> int:
        """Physical GPU device index for isolated VRAM arena."""
        return self._device_id

    def load_weights(self, filepath: str) -> None:
        """Validates and parses a safetensors file into the memory arena.

        The C++ engine runs the attention kernels only; it has no projection, MLP or norm layers,
        so the loaded tensors are not consumed by `forward` (ADR-0007). For a trained model use
        `subq_audio.model.SubQAudioModel`.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model weight file not found: {filepath}")
        self._engine.load(filepath)

    @property
    def device_info(self) -> Dict[str, Any]:
        """Returns hardware execution and telemetry info."""
        return _C.get_device_info()

    def _check_raw_inputs(self, *tensors: Any) -> None:
        """Validates tensors before their raw pointers reach the kernels."""
        import torch

        ref = tensors[0]
        for t in tensors:
            if t.dtype != torch.float32:
                raise TypeError(f"Raw device path requires float32 tensors, got {t.dtype}")
            if t.ndim != 3:
                raise ValueError(f"Expected 3D (batch, seq_len, d_model) tensors, got {tuple(t.shape)}")
            if t.shape != ref.shape:
                raise ValueError(f"Tensor shape mismatch: {tuple(t.shape)} vs {tuple(ref.shape)}")
        for t in tensors:
            if not t.is_cuda:
                raise ValueError("Raw device path requires every tensor to be on the GPU")
            if t.device.index != self._device_id:
                raise ValueError(
                    f"Tensor is on {t.device} but the engine is bound to cuda:{self._device_id}"
                )

    def _check_state_tensor(self, state: Any, batch: int, num_heads: int, d_model: int) -> None:
        """The state pointer is written by the kernels, so shape, dtype and device must be exact."""
        import torch

        head_dim = d_model // num_heads
        expected = (batch * num_heads, head_dim, head_dim)
        if state.dtype != torch.float32 or not state.is_cuda or not state.is_contiguous():
            raise ValueError("state must be a contiguous float32 CUDA tensor")
        if tuple(state.shape) != expected:
            raise ValueError(f"state must have shape {expected}, got {tuple(state.shape)}")
        if state.device.index != self._device_id:
            raise ValueError(f"state is on {state.device} but the engine is bound to cuda:{self._device_id}")

    def forward(
        self,
        Q: TensorLike,
        K: TensorLike,
        V: TensorLike,
        decay_factor: float = 0.99,
        state: Optional[TensorLike] = None,
        num_heads: int = 1,
        head_decay: Optional[TensorLike] = None,
    ) -> TensorLike:
        """
        Executes forward attention pass over [batch, seq_len, num_heads * head_dim] tensors.
        Dispatches automatically to zero-copy GPU pointer or CPU buffer protocol.

        `state` ([batch * num_heads, head_dim, head_dim], float32) is the initial recurrence state
        and is updated in place, so a stream can be fed in pieces without losing context.
        `head_decay` ([num_heads]) gives each head its own decay. Both apply to the C++ engine
        paths (NumPy arrays and float32 CUDA tensors); the torch fallback uses the separate
        normalised operator and does not take them.
        """
        # PyTorch Tensor Dispatch
        if hasattr(Q, "is_cuda"):
            import torch
            if not isinstance(Q, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor, got {type(Q)}")

            orig_dtype = Q.dtype
            if orig_dtype != torch.float32 or not Q.is_cuda or str(Q.device).startswith(("cpu", "mps")):
                if state is not None or head_decay is not None or num_heads != 1:
                    raise ValueError(
                        "state, head_decay and num_heads are supported by the C++ engine paths only "
                        "(NumPy arrays or float32 CUDA tensors)"
                    )
                from .autograd import chunkwise_flash_linear_attention
                gamma = min(max(float(decay_factor), DECAY_CLAMP_EPS), 1.0 - DECAY_CLAMP_EPS)
                logit_w = math.log(gamma / (1.0 - gamma))
                decay_w_t = torch.tensor(logit_w, dtype=orig_dtype, device=Q.device)
                O, _ = chunkwise_flash_linear_attention(Q, K, V, decay_w=decay_w_t)
                return O.to(dtype=orig_dtype)

            if Q.is_cuda and hasattr(K, "is_cuda") and K.is_cuda and hasattr(V, "is_cuda") and V.is_cuda:
                # GPU Zero-Copy Direct Device Execution
                self._check_raw_inputs(Q, K, V)
                Q_c = Q.contiguous()
                K_c = K.contiguous()
                V_c = V.contiguous()
                O = torch.empty_like(Q_c)
                batch, seq_len, d_model = Q_c.shape
                state_ptr = 0
                if state is not None:
                    self._check_state_tensor(state, batch, num_heads, d_model)
                    state_ptr = state.data_ptr()
                decay_ptr = 0
                if head_decay is not None:
                    if not (head_decay.is_cuda and head_decay.dtype == torch.float32
                            and head_decay.is_contiguous() and head_decay.numel() == num_heads):
                        raise ValueError("head_decay must be a contiguous float32 CUDA tensor of num_heads values")
                    decay_ptr = head_decay.data_ptr()
                self._engine.forward_raw(
                    Q_c.data_ptr(), K_c.data_ptr(), V_c.data_ptr(), O.data_ptr(),
                    int(batch), int(seq_len), int(d_model), float(decay_factor),
                    int(state_ptr), int(num_heads), int(decay_ptr),
                )
                return O

        # NumPy Array Dispatch
        Q_np = np.ascontiguousarray(Q, dtype=np.float32)
        K_np = np.ascontiguousarray(K, dtype=np.float32)
        V_np = np.ascontiguousarray(V, dtype=np.float32)
        decay_np = None if head_decay is None else np.ascontiguousarray(head_decay, dtype=np.float32)
        return self._engine.forward(Q_np, K_np, V_np, float(decay_factor), state, int(num_heads), decay_np)

    def backward(
        self,
        dO: TensorLike,
        Q: TensorLike,
        K: TensorLike,
        V: TensorLike,
        decay_factor: float = 0.99,
    ) -> Tuple[TensorLike, TensorLike, TensorLike, float]:
        """
        Executes analytical backward attention pass.
        """
        if hasattr(Q, "is_cuda"):
            import torch
            orig_dtype = Q.dtype
            if orig_dtype != torch.float32 or not Q.is_cuda or str(Q.device).startswith(("cpu", "mps")):
                from .autograd import SubQAttentionFunction
                q_req = Q.detach().clone().requires_grad_(True)
                k_req = K.detach().clone().requires_grad_(True)
                v_req = V.detach().clone().requires_grad_(True)
                gamma = min(max(float(decay_factor), DECAY_CLAMP_EPS), 1.0 - DECAY_CLAMP_EPS)
                logit_w = math.log(gamma / (1.0 - gamma))
                decay_t = torch.tensor(logit_w, dtype=orig_dtype, device=Q.device, requires_grad=True)
                out = SubQAttentionFunction.apply(q_req, k_req, v_req, decay_t)
                loss = (out * dO).sum()
                loss.backward()
                dw = float(decay_t.grad.item() if decay_t.grad is not None else 0.0)
                d_gamma = dw / (gamma * (1.0 - gamma))
                return (
                    q_req.grad.contiguous().to(dtype=orig_dtype),
                    k_req.grad.contiguous().to(dtype=orig_dtype),
                    v_req.grad.contiguous().to(dtype=orig_dtype),
                    float(d_gamma),
                )

            if Q.is_cuda and hasattr(dO, "is_cuda") and dO.is_cuda:
                self._check_raw_inputs(dO, Q, K, V)
                dO_c = dO.contiguous()
                Q_c = Q.contiguous()
                K_c = K.contiguous()
                V_c = V.contiguous()
                dQ = torch.empty_like(Q_c)
                dK = torch.empty_like(K_c)
                dV = torch.empty_like(V_c)
                batch, seq_len, d_model = Q_c.shape

                d_decay = self._engine.backward_raw(
                    dO_c.data_ptr(), Q_c.data_ptr(), K_c.data_ptr(), V_c.data_ptr(),
                    dQ.data_ptr(), dK.data_ptr(), dV.data_ptr(),
                    int(batch), int(seq_len), int(d_model), float(decay_factor)
                )
                return dQ, dK, dV, float(d_decay)

        dO_np = np.ascontiguousarray(dO, dtype=np.float32)
        Q_np = np.ascontiguousarray(Q, dtype=np.float32)
        K_np = np.ascontiguousarray(K, dtype=np.float32)
        V_np = np.ascontiguousarray(V, dtype=np.float32)
        return self._engine.backward(dO_np, Q_np, K_np, V_np, float(decay_factor))


def setup_distributed(
    backend: Optional[str] = None,
    init_method: Optional[str] = None,
) -> Tuple[int, int, int]:
    """
    Initializes PyTorch Distributed Data Parallel (DDP) process group.
    
    Reads RANK, LOCAL_RANK, and WORLD_SIZE from the execution environment.
    Automatically binds the current process to its assigned physical GPU
    via torch.cuda.set_device(local_rank) when running with NCCL.
    
    Returns:
        Tuple of (rank, local_rank, world_size)
    """
    import torch
    import torch.distributed as dist

    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        return rank, local_rank, world_size

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if backend is None:
        if torch.cuda.is_available() and dist.is_nccl_available():
            backend = "nccl"
        else:
            backend = "gloo"

    if torch.cuda.is_available() and backend == "nccl":
        torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )

    return rank, local_rank, world_size


def cleanup_distributed() -> None:
    """Destroys active PyTorch Distributed Data Parallel (DDP) process group."""
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_ddp(
    model: Any,
    device_id: Optional[int] = None,
    find_unused_parameters: bool = False,
    bucket_cap_mb: int = 25,
    gradient_as_bucket_view: bool = False,
) -> Any:
    """
    Wraps an nn.Module with DistributedDataParallel for multi-GPU training.
    
    Args:
        model: PyTorch model to distribute.
        device_id: Target GPU device index (None for CPU/Gloo backend).
        find_unused_parameters: Flag for models with conditional execution branches.
        bucket_cap_mb: Bucket size in megabytes for AllReduce gradient coalescence (default: 25MB).
        gradient_as_bucket_view: Memory saving flag utilizing bucket views for gradients.
        
    Returns:
        DistributedDataParallel wrapped model.
    """
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    device_ids = None
    output_device = None
    if torch.cuda.is_available() and device_id is not None:
        device_ids = [device_id]
        output_device = device_id

    return DDP(
        model,
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
        bucket_cap_mb=bucket_cap_mb,
        gradient_as_bucket_view=gradient_as_bucket_view,
    )


def create_distributed_dataloader(
    dataset: Any,
    batch_size: int,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Creates a DataLoader with DistributedSampler for multi-GPU batch partitioning.
    """
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        drop_last=drop_last,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(pin_memory and torch.cuda.is_available()),
        **kwargs,
    )
