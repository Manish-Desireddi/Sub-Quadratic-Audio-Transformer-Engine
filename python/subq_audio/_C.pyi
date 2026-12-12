"""
Type stub file for subq_audio._C pybind11 extension module.
PEP 561 / PEP 484 compliant.
"""

from typing import Any, Dict, Tuple
import numpy as np
import numpy.typing as npt

def get_device_info() -> Dict[str, Any]:
    """
    Returns hardware execution environment and telemetry information.
    
    Returns:
        Dict containing keys:
            - 'backend': str ('CUDA', 'HIP', or 'CPU')
            - 'architecture': str ('SM 8.0', 'gfx1100', 'Host', etc.)
            - 'memory_size': int (Total VRAM bytes, 0 for CPU)
            - 'bfloat16_supported': bool (hardware capability only)
            - 'compute_precision': str (always 'FP32')
    """
    ...

class SubQEngine:
    """
    Core C++ execution engine managing the aligned hardware MemoryArena
    and causal associative scan linear attention kernels.
    """
    def __init__(self, vram_capacity: int = 33554432, device_id: int = 0) -> None:
        """
        Initialize the Sub-Quadratic Engine.
        
        Args:
            vram_capacity: Total MemoryArena capacity in bytes (default: 256MB).
            device_id: Physical GPU device index (default: 0).
        """
        ...

    @property
    def device_id(self) -> int:
        """Physical GPU device ID for isolated VRAM arena."""
        ...

    def load(self, filepath: str) -> None:
        """
        Load model weights from a safetensors file directly into the memory arena.
        
        Args:
            filepath: Absolute or relative path to .safetensors file.
        
        Raises:
            RuntimeError: If file loading or tensor parsing fails.
        """
        ...

    def forward(
        self,
        Q: npt.NDArray[np.float32],
        K: npt.NDArray[np.float32],
        V: npt.NDArray[np.float32],
        decay_factor: float = 0.99,
        state: npt.NDArray[np.float32] | None = None,
        num_heads: int = 1,
        head_decay: npt.NDArray[np.float32] | None = None,
    ) -> npt.NDArray[np.float32]:
        """
        Execute forward causal linear associative scan on CPU NumPy arrays.

        `state` [Batch * num_heads, head_dim, head_dim] (float32, C-contiguous) is the initial
        recurrence state and is updated in place; `head_decay` [num_heads] overrides decay_factor.
        
        Args:
            Q: Query tensor array [Batch, SeqLen, DModel], float32.
            K: Key tensor array [Batch, SeqLen, DModel], float32.
            V: Value tensor array [Batch, SeqLen, DModel], float32.
            decay_factor: Temporal associative scan decay parameter (0.0 < gamma <= 1.0).
            
        Returns:
            Output tensor array [Batch, SeqLen, DModel], float32.
        """
        ...

    def forward_raw(
        self,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        o_ptr: int,
        batch: int,
        seq_len: int,
        d_model: int,
        decay_factor: float = 0.99,
        state_ptr: int = 0,
        num_heads: int = 1,
        head_decay_ptr: int = 0,
    ) -> None:
        """
        Zero-copy device pointer forward pass for PyTorch GPU CUDA/HIP tensors.
        Executes directly on device memory pointers without host memory roundtrips.
        
        Args:
            q_ptr: Raw device memory address (uintptr_t) of Q tensor.
            k_ptr: Raw device memory address (uintptr_t) of K tensor.
            v_ptr: Raw device memory address (uintptr_t) of V tensor.
            o_ptr: Raw device memory address (uintptr_t) of destination O tensor.
            batch: Batch size dimension.
            seq_len: Sequence length dimension.
            d_model: Feature dimension.
            decay_factor: Temporal decay factor.
        """
        ...

    def backward(
        self,
        dO: npt.NDArray[np.float32],
        Q: npt.NDArray[np.float32],
        K: npt.NDArray[np.float32],
        V: npt.NDArray[np.float32],
        decay_factor: float = 0.99,
    ) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32], float]:
        """
        Execute analytical backward pass on CPU NumPy arrays.
        
        Args:
            dO: Incoming output gradient [Batch, SeqLen, DModel], float32.
            Q: Forward Query tensor array [Batch, SeqLen, DModel], float32.
            K: Forward Key tensor array [Batch, SeqLen, DModel], float32.
            V: Forward Value tensor array [Batch, SeqLen, DModel], float32.
            decay_factor: Temporal decay factor.
            
        Returns:
            Tuple of (dQ, dK, dV, d_decay):
                - dQ: Gradient wrt Q [Batch, SeqLen, DModel]
                - dK: Gradient wrt K [Batch, SeqLen, DModel]
                - dV: Gradient wrt V [Batch, SeqLen, DModel]
                - d_decay: Gradient wrt decay factor (float)
        """
        ...

    def backward_raw(
        self,
        do_ptr: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        dq_ptr: int,
        dk_ptr: int,
        dv_ptr: int,
        batch: int,
        seq_len: int,
        d_model: int,
        decay_factor: float = 0.99,
    ) -> float:
        """
        Zero-copy device pointer backward pass for PyTorch GPU CUDA/HIP tensors.
        
        Args:
            do_ptr: Raw device address of dO gradient tensor.
            q_ptr: Raw device address of Q tensor.
            k_ptr: Raw device address of K tensor.
            v_ptr: Raw device address of V tensor.
            dq_ptr: Raw device address of destination dQ tensor.
            dk_ptr: Raw device address of destination dK tensor.
            dv_ptr: Raw device address of destination dV tensor.
            batch: Batch size dimension.
            seq_len: Sequence length dimension.
            d_model: Feature dimension.
            decay_factor: Temporal decay factor.
            
        Returns:
            Analytical gradient wrt decay factor (float).
        """
        ...


class AudioStreamBuffer:
    """Thread-safe lock-free SPSC ring buffer for streaming audio ingestion."""
    def __init__(self, max_chunks: int = 1024) -> None: ...
    def push_samples(self, samples: npt.NDArray[np.float32], timestamp: int = 0) -> bool: ...
    def pop_samples(self, block: bool = False) -> Optional[Tuple[int, npt.NDArray[np.float32]]]: ...
    def stop(self) -> None: ...
    def capacity(self) -> int: ...
    def is_stopped(self) -> bool: ...
    def size(self) -> int: ...
    def empty(self) -> bool: ...
