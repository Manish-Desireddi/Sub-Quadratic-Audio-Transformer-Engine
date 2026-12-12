# ADR-0003: Bump-pointer arena as the tensor allocator

Status: proposed (reconstructed). Date: 2026-12-02. Present since 7054c73 (2026-07-15);
the overflow guards on `allocate` were added in 60435f4 (2026-09-30).

## Observed
- `MemoryArena` reserves one block with `gpuMalloc` at construction, hands out 256-byte aligned
  slices by advancing an offset, and supports checkpoint/rewind via `get_offset`/`set_offset`
  (`src/arena.cpp`). Tensors loaded from safetensors are copied into it and never freed
  individually.
- `Architecture.md` section 3 says the offset is an *atomic* pointer and calls allocation
  lock-free. The code uses a plain `size_t offset` (`include/arena.hpp:73`), so the arena is
  not thread-safe.
- `Architecture.md` section 4 describes mapping weights into pinned host memory for a single
  DMA. `gpuHostAlloc` macros exist in `include/gpu_macros.hpp` but nothing in `src/` calls them;
  weights are copied from the pageable mapping.

## Inferred intent (not confirmed)
Avoid `cudaMalloc` in the hot path and make per-chunk scratch space free via rewind.

## Decision
Keep the single-threaded bump arena. Document it as such. `SafetensorLoader::load` is
transactional: it restores the arena offset when a file is rejected.

## Consequences
- Callers must not allocate from multiple threads.
- No individual free; capacity is fixed at construction, and exceeding it throws.
- Zero-size allocations return a pointer that aliases the next allocation.

## Owner to confirm
`Architecture.md` and `README.md` were corrected on 2026-12-02 to describe the code as it is
(plain offset, single-threaded, pageable single-copy upload) rather than implement the original
claims. Confirm that direction, or reopen if pinned-memory DMA is a goal (register row G-036).
