# Experiment protocol

Status: **DRAFT / PILOT**. Owner: Minh; reviewed by Huy, Bảo and Dương. Freeze a version and Git commit before the final evaluation.

The three-category exploratory follow-up is specified in
[pilot v2](pilot_plan_v2.md), recorded before the new category outcomes.
It uses 256/512 KiB and an 8192-patch pool, with AUPRO as the primary pilot
outcome. The original config below remains preserved as pilot v1.

## Pilot scope

Start with a few MVTec AD categories. The supplied MVTec config proposes D = 16/32/64/128 and B = 0.5/1/4 MiB. These are starting values requiring feasibility/runtime checks. With P = 1536, the original pool cap of 2048 makes most PCA cells pool-bound; `configs/mvtec_pilot_v2.json` raises it to 65 536. One-factor sensitivity configs are in `configs/sensitivity/`. The post-hoc `oracle` command may only be run after selections are final. The normal split initially uses 80% build and 20% calibration by image. Test stays untouched.

Fit mean/PCA/whitening on build. Build banks from build. Select using separate normal calibration. Retain image IDs, split seed and cache signatures. Do not merge calibration back into build after selection without a separately documented protocol.

## Shared controlled conditions

Lock encoder, weight identifier, feature layers/aggregation, image transformations, source pool cap, sampling algorithm, image scoring, map resizing/smoothing and evaluator. Keep random versus coreset sampling a separate controlled comparison. Report method-specific geometry changes such as whitening.

B is a shared storage ceiling, not a guarantee every method uses exactly the same bytes. Report actual use and unused bytes. Infeasible settings remain visible. The current budget covers a complete reloadable feature-to-score NPZ artifact; encoder size and feature cache size are separate.

## Comparisons

1. Raw-feature PatchCore-style bank with N limited by B.
2. PCA fixed-D baseline with N limited by B.
3. PCA explained-variance baseline with N limited by B; no silent fallback if the chosen D is infeasible.
4. Joint normal-only reconstruction/coverage selector.
5. Reconstruction-only and coverage-only selectors.
6. Local whitening/allocation ablation, clearly named `whitened_joint`.

Official MH-PatchCore reproduction, full streaming, ASO adaptation and PQ/OPQ are later extensions. Do not label the local whitening branch as an official-method reproduction.

## Metrics and repeats

Record image AUROC, pixel AUROC and AUPRO normalized over FPR [0, 0.3], using 8-connected regions within each image. Undefined metrics are null and excluded with explicit counts. Validate evaluator conventions against the chosen reference before a final comparison to papers.

AUPRO integrates the piecewise-linear threshold curve while preserving zero-width
vertical segments, including at FPR=0 and exactly at the cutoff. A vertical rise
at the cutoff contributes no area. The boundary fix and independent synthetic
checks are documented in [metric validation](metric_validation.md). Reevaluate
saved predictions produced with the earlier boundary behavior before comparing
results across evaluator versions; preserve their original metrics and logs.

Use the same algorithm seeds across methods. `sweep` repeats algorithm sampling against a fixed cached image split. Split-seed variation requires separate manifests/caches. Report per-category seed means and sample standard deviations, then equal-category dataset means. Do not pool all dataset pixels into one cross-dataset headline metric. Specify any confidence-interval method before using one.

Measure batch-1 cached-feature latency under the same hardware/thread conditions. Current latency includes transformation, search and map postprocessing, with one warm-up image, and excludes the encoder/disk I/O. Selection timing includes every candidate, not just the winner. Process RSS is cumulative; isolated per-method memory and end-to-end image latency need dedicated future measurement.

With `--evaluate-all-candidates`, all feasible candidate models and their
normal-only metadata are persisted and hashed before test access. Candidate
metrics are separate post-hoc outputs. The oracle uses the original selector
dimension grid and the same geometry; baseline-only helper dimensions do not
enlarge that grid. Each metric has its own oracle. This estimates selection
regret, not deployable test-guided tuning.

Pilot paired contrasts require matching category/seed/budget coverage. Report
within-category paired differences and sample seed SDs, then equal-category
means. For three deliberately selected categories, show category ranges without
population confidence intervals or significance tests. Preserve all seeds.
Pilot cached-feature timings are descriptive; a dedicated isolated run is
required for a strong latency or memory comparison.

## Freeze checklist

- [ ] Dataset/category scope, split manifests and seeds locked.
- [ ] Feature extractor, weights and cache signatures locked.
- [ ] Budgets, D candidates, pool/fit/calibration caps and baseline rules locked.
- [ ] Selector losses, α, whitening regularization, tie rules/tolerance and `include_raw_in_joint` locked.
- [ ] `audit` passes for every pilot run; pool-bound cells are listed and either removed or explained.
- [ ] Primary metric, secondary metrics, repeats and aggregation locked.
- [ ] Evaluation fairness and byte accounting reviewed by another teammate.
- [ ] Protocol/config Git commit recorded before final test evaluation.

After test review, any redesign is exploratory. Record its motivation and affected runs, and avoid presenting an optimized exploratory result as an untouched final evaluation.
