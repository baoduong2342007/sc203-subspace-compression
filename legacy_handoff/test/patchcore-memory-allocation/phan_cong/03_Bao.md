# Person 3 — Bảo: Byte allocation and the N–D selector

## Shared objective

Study N stored patch descriptors versus D dimensions under a fixed byte budget B, then select a useful allocation using only separate normal calibration data. P denotes the original descriptor dimension. Build data fits the transformations and banks; test data only evaluates the locked method.

The reconstruction/coverage combination is a hypothesis, not a demonstrated improvement. Every chosen configuration must be traceable to N, D, actual bytes and calibration evidence.

## Team and ownership

| Number | Person | Responsibility |
|---|---|---|
| 1 | [Minh](01_Minh.md) | Method specification and protocol |
| 2 | [Huy](02_Huy.md) | Data, encoder and feature caches |
| 3 | **Bảo** | Projection, byte allocation, bank construction and selection |
| 4 | [Dương](04_Duong.md) | Metrics and result analysis |

**Your outcome:** a normal-only selector that emits a reloadable model within B and explains its decision without reading test data or defect labels.

## Work already available

Review [method specification](../docs/method_spec.md), `projection.py`, `model.py`, `numerics.py` and `selection.py` under `src/patchcore_budget/`. The starter already implements the core path and seven variants. Your first task is to audit and improve it on real caches, not rebuild it blindly.

## Tasks

### 1. Validate transformations and interfaces

- [ ] Agree on cache shape/dtype/grid metadata with Huy.
- [ ] Ensure PCA/mean/whitening fit only build data and have explicit dimensional limits.
- [ ] Review dense SVD cost, fit subsampling and numerical behavior with large P or few patches.
- [ ] Check calibration reconstruction and coverage on a shared original-feature scale with Minh.
- [ ] Verify whitening parameters and fused projection storage; identify any additional inference state if the implementation changes.

### 2. Audit exact storage accounting

- [ ] Confirm the whole deployed `model.npz` is ≤ B after saving and reloading.
- [ ] Charge bank, mean, projection, version/container overhead and future index/codebook state.
- [ ] Confirm identity models do not store unnecessary transforms.
- [ ] Select the largest feasible N up to available build-pool size; report underfilled budgets.
- [ ] Reject infeasible candidates with a reason; do not silently reduce baseline dimensions.
- [ ] If adding an index, count real duplicated bank storage without counting shared references twice.

The current implementation fuses whitening into the projection and needs no separate covariance at inference. The encoder is common and outside B; RAM/VRAM and research caches are separate costs.

### 3. Audit selection and direct controls

- [ ] Review all important decisions with Minh: candidate D, normalization, α, caps, tie-breaking and exceptions.
- [ ] Preserve the raw, fixed-D, variance-only and joint selectors under the same pipeline.
- [ ] Preserve reconstruction-only and coverage-only ablations.
- [ ] Keep random versus coreset sampling controlled and seeded; record source-pool caps.
- [ ] Check hand-computed small examples, tiny budgets, constant features, ties and reproducibility.
- [ ] Deliver selected configurations before Dương opens final test results.
- [ ] Add all-candidate post-hoc oracle evaluation as a separate analysis path; never feed it back into selection.

### 4. Extend method comparisons carefully

- [ ] Keep `whitened_joint` labeled as a local whitening/allocation ablation.
- [ ] Coordinate an official MH-PatchCore reference or budget-adapted variant with Huy/Minh.
- [ ] Separate effects of whitening, allocation and streaming when designing controls.
- [ ] Add ASO, PQ/OPQ or full streaming only after the core protocol is stable and their overhead is accounted for.

### 5. Deliver traceable cost and method documentation

- [ ] Record PCA fit, every candidate's build/calibration time and total search/selection cost.
- [ ] Preserve all candidate losses, feasible/infeasible status, N/D, bytes, config and seed.
- [ ] Help Dương audit storage and latency interpretation.
- [ ] Co-write Method with Minh and keep equations, implementation and result column names consistent.

## Deliverables

| Artifact | Current location / output | Recipient |
|---|---|---|
| Projection, accounting and selector code | `src/patchcore_budget/` relevant modules | Huy, Dương |
| Versioned method/config choices | `docs/method_spec.md`, `configs/` | Minh, Dương |
| Candidate trace | Each run's `candidates.csv` | Dương |
| Chosen configs and models | `selected_configs.json`, `models/*.npz` | Dương |
| Full selection costs | `selection_timing.json` and trace | Dương, Minh |
| New comparison/ablation documentation | Protocol and implementation status | Everyone |

## Suggested four-week sequence

| Week | Output |
|---|---|
| 1 | Audit toy examples, byte accounting and method spec; agree on Huy's cache interface |
| 2 | Validate real-cache selector/ablations, assess feasibility/caps and freeze with the team |
| 3 | Run agreed MVTec configurations and support post-hoc analysis |
| 4 | Agreed MH-PatchCore/extensions and complete Method/artifact documentation |

**Start now:** run the existing budget/selection tests, inspect candidate traces from the demo and review formulas with Minh while waiting for Huy's pretrained cache.

## Completion criteria

- [ ] Every decision has calibration evidence and complete N/D/byte provenance.
- [ ] Accepted saved artifacts reload within B; no hidden state is needed for scoring.
- [ ] Fit/build and selection respect normal-only split boundaries.
- [ ] Baselines, ablations and method adaptations have explicit fair-comparison rules.
- [ ] Dương can run/evaluate your artifacts and Minh can describe the implementation accurately.

Read [PCA](https://doi.org/10.1098/rsta.2015.0202), [ASO](https://www.scitepress.org/PublishedPapers/2026/144451/), [MH-PatchCore paper](https://arxiv.org/abs/2605.27748) and [code](https://github.com/NickF93/MH-PatchCore).
