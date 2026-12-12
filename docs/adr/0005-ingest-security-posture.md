# ADR-0005: Secure-by-default network ingest

Status: proposed. Date: 2026-12-02. Decided during the brownfield retrospective, not
reconstructed; implemented on branch `branch/audio-transformer-production-readiness-094792`.

## Context
The receiver listened on all interfaces, accepted any peer, silently fell back to plaintext
when TLS was misconfigured, and decoded unvalidated raw PCM by default (audit rows G-001,
G-002, G-029, G-033).

## Decision
- Listen on `127.0.0.1` by default; exposing the port is an explicit choice.
- TLS requested but unusable (missing or unreadable cert/key, or TLS compiled out) is a hard
  `start()` failure, never a plaintext fallback.
- Optional shared-token auth (`Authorization: Bearer <token>`, constant-time compare). The CLI
  reads the token from `SUBQ_WS_TOKEN` so it stays out of the process list, and warns when it
  is used over `ws://` on a non-loopback address.
- Connection cap (default 16) and idle timeout (default 30 s).
- Raw unheadered PCM is opt-in (`--ws-raw-pcm`).
- Untrusted parsers (safetensors header, wire frames) validate before they allocate and are
  fuzzed in CI.

## Consequences
- Existing deployments relying on a wide bind, raw PCM or an unauthenticated peer must opt in.
- Auth over plaintext still exposes the token; use `wss://` off loopback.
- Idle detection counts data frames only, not pings.

## Owner to confirm
The defaults above, in particular raw PCM off and the 30 s idle timeout.
