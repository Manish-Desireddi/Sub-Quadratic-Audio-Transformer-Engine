# ADR-0001: SUBQ wire protocol, little-endian only

Status: proposed (reconstructed). Date: 2026-12-02. The decision predates this record
(first appears in 60435f4, 2026-09-30).

## Observed
- Each WebSocket binary frame is a packed 36-byte `NetworkAudioHeader` (magic `0x53554251`,
  stream_id, seq_no, timestamp_us, sample_rate, channels, format, payload_bytes) followed by
  PCM (`include/network_ingest.hpp`). A `static_assert` pins the size.
- Float32 and Int16 payloads, mono or stereo, are downmixed to mono float.
- Until this retro the receiver also accepted a byte-swapped magic (`0x51425553`) but never
  swapped any other field, and a header comment claimed host-endian behaviour.
- Frames without the magic could be decoded as raw PCM by default.

## Inferred intent (not confirmed)
A minimal, self-describing frame so a capture client can stream without a negotiation step;
the swapped-magic constant suggests cross-endian clients were considered but never implemented.

## Decision
Fields are little-endian on the wire. Frames with the swapped magic are rejected as malformed.
Sample rate must equal the receiver's configured rate (no resampler). Unheadered raw PCM is
accepted only when `raw_pcm_fallback` is explicitly enabled.

## Consequences
- Big-endian clients must convert before sending; they previously got silent corruption.
- A rate mismatch is an error, not a pitch shift.
- The format has no version field; any change needs a new magic.

## Owner to confirm
Is cross-endian support wanted? If yes, it needs real field swapping and tests, not the old
magic check.
