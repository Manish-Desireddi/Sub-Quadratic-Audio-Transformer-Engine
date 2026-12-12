# Architecture Decision Records

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-subq-wire-protocol.md) | SUBQ wire protocol, little-endian only | proposed (reconstructed) |
| [0002](0002-audio-ring-buffer.md) | Drop-oldest lock-free ring with serialized producers | proposed (reconstructed) |
| [0003](0003-bump-pointer-arena.md) | Bump-pointer arena as the tensor allocator | proposed (reconstructed) |
| [0004](0004-dependency-pinning.md) | Dependency pinning and fetched-source patching | proposed (reconstructed) |
| [0005](0005-ingest-security-posture.md) | Secure-by-default network ingest | proposed |
| [0006](0006-attention-recurrence-invariants.md) | Linear-attention recurrence semantics and kernel invariants | proposed (reconstructed) |
| [0007](0007-engine-scope-and-streaming.md) | Engine scope, streaming state and GPU scan | proposed |

ADRs 0001-0004 and 0006 were written on 2026-12-02 during a brownfield retrospective. The original
decisions predate these records; each separates what the code and history show from what is
inferred about intent. None is accepted until the project owner confirms it.
ADR-0005 records decisions made during that retrospective and is not reconstructed.
ADR-0007 records decisions made during the inference-scaling audit and is not reconstructed.
