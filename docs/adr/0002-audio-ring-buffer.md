# ADR-0002: Drop-oldest lock-free ring with serialized producers

Status: proposed (reconstructed). Date: 2026-12-02. The ring dates from 7054c73 (2026-07-15);
the drop-oldest overflow policy is in that first commit and the CAS in `pop` was added in
60435f4 (2026-09-30).

## Observed
- `AudioStreamBuffer` (`include/audio_stream.hpp`) is a power-of-two ring of fixed-size
  `AudioChunk`s with atomic head and tail. `Architecture.md` describes it as SPSC.
- When full, `push` advances `head_` with a CAS to overwrite the oldest chunk; `pop` uses a CAS
  so a concurrent frame drop is detected.
- The network receiver runs one IXWebSocket thread per client, and each called `push`
  concurrently, which violated the single-producer assumption.

## Inferred intent (not confirmed)
Real-time audio prefers fresh data over completeness, so the producer never blocks and the
oldest audio is sacrificed under overload.

## Decision
Keep the lock-free single-consumer ring and drop-oldest overflow. Serialize producers with a
mutex in the receiver (`push_mutex_`), leaving the consumer lock-free. Payloads that need more
chunks than the ring can hold are rejected rather than allowed to evict queued audio.
Chunk copies move only the live samples, and the blocking `pop` backs off to sleeping instead
of spinning.

## Consequences
- Overflow is silent: evictions are not counted in `NetworkIngestStats`.
- The producer mutex is uncontended for one client and cheap for a few.
- Windows sleep granularity can add up to ~15 ms of wake latency when the ring is idle.

## Owner to confirm
Should evictions be counted and exposed? Is a single ingest client the intended deployment?
