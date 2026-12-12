# ADR-0004: Dependency pinning and fetched-source patching

Status: proposed (reconstructed). Date: 2026-12-02. Dependencies are fetched with CMake
`FetchContent` (`CMakeLists.txt`); no earlier record exists.

## Observed
- pybind11 (v2.12.0), IXWebSocket (v12.0.1) and Catch2 (v3.5.3) are pinned by git tag;
  nlohmann_json by release URL (v3.11.3) with no `URL_HASH`. Tags can move; URLs are not
  verified.
- IXWebSocket was built with `USE_TLS` forced OFF while the receiver advertised TLS options.
- IXWebSocket sets `SO_REUSEADDR` on its listener, which on Windows lets another process share
  a live port.

## Inferred intent (not confirmed)
Reproducible source builds with no system package requirements.

## Decision
Keep fetching dependencies from source. Where upstream behaviour is unsafe, apply a small
idempotent patch step that fails the build if upstream layout changes
(`cmake/patch_ixwebsocket.cmake`, using `SO_EXCLUSIVEADDRUSE` on Windows). TLS is an explicit
opt-in (`SUBQ_ENABLE_TLS`); a TLS listener refuses to start in a build without it.

## Consequences
- The patch must be re-validated on every IXWebSocket upgrade.
- Existing build directories keep unpatched sources until reconfigured from scratch.
- Tag pins still trust upstream not to retag.

## Owner to confirm
Pin to commit hashes and add `URL_HASH` for nlohmann (register row G-025), or accept tag
pinning.
