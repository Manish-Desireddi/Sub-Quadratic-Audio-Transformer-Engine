## What and why

<!-- One paragraph. Link the issue or experiment this belongs to. -->

## Type

- [ ] Fix
- [ ] Feature
- [ ] Performance
- [ ] Research result (experiment, benchmark, ablation)
- [ ] Docs / CI / packaging

## Evidence

<!-- Required. A behaviour change needs a test that failed before the change.
     A performance or quality claim needs the command, hardware, and raw numbers. -->

- Test that failed before: 
- Command and hardware for any measurement: 

## Checklist

- [ ] CI is green (Python 3.10 and 3.12, ASan/UBSan, Windows, wheels)
- [ ] README, Architecture or an ADR updated if a claim, default or design decision changed
- [ ] No mocked or synthetic data presented as a result
- [ ] CHANGELOG `Unreleased` updated
- [ ] No tool workspaces or binaries committed (`.claude/`, `.agents/`, `*.pyd`, `*.so`, weights, audio)
