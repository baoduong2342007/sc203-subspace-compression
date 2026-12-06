# First-week tasks

These can be copied into GitHub issues once a remote is available. The detailed plans in `phan_cong/` retain the randomly assigned numbers.

| Owner | First bounded task | Acceptance |
|---|---|---|
| Minh (1) | Review `method_spec.md`, fill the closest-work rows, propose protocol v1 | Bảo can implement decisions without guessing; claims have source locations |
| Huy (2) | Install image extras and run one pretrained MVTec category | Manifest/cache/config/logs allow a teammate to rerun; note differences from upstream |
| Bảo (3) | Audit real-cache candidate feasibility and artifact accounting | Every accepted model reloads under B; caps/unused budget and failures are visible |
| Dương (4) | Cross-check metrics/map alignment and produce the first category report | Reference agreement or explained discrepancy; report clearly identifies pilot results |

Use separate branches such as `minh/protocol-v1`, `huy/mvtec-pilot`, `bao/accounting-audit`, `duong/metric-validation`. Ask one other teammate to review each change before merging.

## Progress after the assisted pilot on 2026-11-05

The [three-category pilot](pilot_v2_findings.md) now supplies pretrained
caches/runs, byte/feasibility audits, external metric and mask-geometry checks,
source-bounded related work, and paired reports. This records work performed
with coding assistance; it does not imply that individual teammates have
reviewed or signed off on it.

Next ownership: Minh reviews the narrower contribution and final-study scope;
Huy reproduces a recorded run and plans the separate upstream reference;
Bảo investigates the normal-loss mismatch without using pilot test-best settings
as a final selection rule; Dương checks paired tables, seed variation and failure
examples. The current preset joint selector does not beat fixed-D64 in this pilot.
