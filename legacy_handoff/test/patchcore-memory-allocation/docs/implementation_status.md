# Implementation status

This repository is an executable research foundation, not a completed study.

| Item | Status |
|---|---|
| CPU synthetic demo and fixed-grid cache workflow | Implemented and locally checked |
| Exact serialized storage ceiling | Implemented; roundtrip and boundary tests |
| PCA, regularized whitening, coreset/random bank | Implemented |
| Normal-only joint/single-loss selection and simple baselines | Implemented |
| Test-independent selection persistence | Implemented and checked with test-open sentinel |
| Image/pixel AUROC and AUPRO | Synthetic references and official MVTec numerical checks pass on matched cropped maps; full-resolution/upstream pipeline equivalence is not claimed |
| Seed sweeps and per-dataset reports | Implemented |
| MVTec manifest and optional Torchvision extraction | Implemented; see validation for installed-environment checks |
| Numerical reproduction of official PatchCore | Not performed; local embedding pipeline differs |
| Official streaming MH-PatchCore | Not integrated; local whitening is an ablation only |
| Real-dataset benchmark results | Three-category, three-seed exploratory pilot completed; [findings](pilot_v2_findings.md); final benchmark not established |
| Final protocol and novelty verification | Team research tasks |
| All-candidate test oracle / N–D analysis | Opt-in persisted-candidate evaluation and isolated metric-specific oracle/paired analysis implemented; see pilot v2 plan |
| AUPIMO / low-FPR localization | Planned |
| PQ/OPQ, ASO, VisA and BTAD adapters | Planned |
| Out-of-core extraction/PCA and large-scale search acceleration | Planned |
| Isolated per-method RAM/VRAM and full image latency | Planned; current measurements have narrower scope |

The pilot provides 126 selected-model and 180 candidate evaluations. The current
joint selector underperforms fixed-D64 on macro AUPRO at both budgets; do not
claim superiority. External metric and geometry checks pass within the stated
cropped-view scope. See the recorded limitations before extending the study.

PR #2 adds exact budget counts/binding diagnostics, shared-prefix bank ordering,
normal-only storage audit and a reconstruction-based oracle command. New oracle
runs require pre-test config/candidate hashes and verify all candidate model
hashes before test. The recorded pilot remains pinned to commit 70ce159 with
strict ties; the newer default relative tie tolerance is not retroactively applied.

Do not turn missing work into claimed results. When improving a component, update this table, the protocol and the affected validation record.
