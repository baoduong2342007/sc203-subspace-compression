# Local validation record

Validated on **2026-11-03**, Windows x64, Python 3.12.14.

## Environment used

| Package | Version |
|---|---|
| NumPy | 2.5.4 |
| Torch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| Pillow | 13.0.0 |
| Ruff | 0.17.3 |
| setuptools | 78.1.0 |
| build | 1.6.1 |

These are the locally tested versions, not a universal platform lock. Project dependency ranges are in `pyproject.toml`. Install a compatible Torch/Torchvision pair for the target hardware; the local test used CPU wheels.

## Checks performed

- Editable installation in a local `.venv`: passed.
- Ruff lint and formatting: passed.
- `python -m unittest discover -s tests -v`: **42 tests passed, no skips** with image extras installed.
- Synthetic demo: 14 selected models evaluated across two byte budgets; reports/predictions/artifacts generated.
- Algorithm-seed sweep 0/1/2 over one fixed synthetic image split: completed and aggregated.
- Source distribution and wheel build: passed locally.
- Built wheel installed in a separate environment with only the core dependency: synthetic CLI demo passed.

The checks cover blockwise distances against brute force, tied-score AUROC, region-weighted AUPRO, PCA geometry, repeated-point coreset behavior, serialized budget boundaries, model roundtrip, config validation, split/signature/category mismatch rejection, selection persistence before test-open, result preservation and reporting.

The optional image test generates a tiny MVTec-style directory, extracts ResNet18 features using **random weights without downloading pretrained weights**, then runs the cache pipeline. This verifies integration only. It does not validate pretrained feature quality, real MVTec performance, large-cache resource requirements or numerical reproduction of upstream papers.

## Remaining validation

### 2026-11-04 CPU metric follow-up

An independent SciPy/sklearn tool identified and reproduced excess AUPRO area
when PRO rises vertically at the exact FPR limit. The evaluator now retains all
curve points at the cutoff. Regression tests include a hand-calculated minimal
case, 66 analytic step-curve cases across six cutoffs, and tied-score boundary
behavior. The 186-check independent synthetic suite passes after the fix.
See [metric validation](metric_validation.md) for the environment, commands,
historical discrepancy and current validation record. This follow-up does not
certify official-reference agreement or real-image performance.

Real-image pretrained category pilots, metric comparison with the team's selected external evaluator, official-method reproduction, GPU/device behavior and final scientific conclusions remain team tasks. CI files include Linux/Windows checks, but local Windows results do not by themselves establish remote CI success.

### 2026-11-05 pilot preparation and external evaluator audit

- All 53 tests pass with image/reference dependencies installed, including
  unchanged normal-only selections with candidate evaluation enabled and
  candidate artifacts persisted before test opens.
- Pretrained ResNet18 caches exist for bottle, carpet and hazelnut.
- `scripts/audit_mvtec.py` compared the local AUPRO and image AUROC against
  MVTec AD evaluation code v1.0, downloaded from the official dataset page.
  Pixel AUROC is independently checked against sklearn.
- Initial fixture plus saved-bottle audit: 175 defined metric checks pass,
  maximum absolute discrepancy 1.1715e-8 (tolerance 1e-6, allowing the official
  PRO implementation's float32 FPR coordinates). Undefined cases are not
  passed to upstream functions that do not define them.
- All 310 test masks across the three categories exactly match independently
  implemented PIL nearest-neighbor resize and center crop; no anomalous image
  loses all foreground after cropping. Source image/mask sizes also match.
- The audit plots the highest-scoring normal and lowest-scoring anomalous
  images with ground-truth boundaries and maps. This verifies the stated cropped
  view, not equivalence to upstream PatchCore's embedding/map pipeline.

The official evaluator source remains unchanged and ignored in
`artifacts/mvtec_ad_evaluation`; the download archive and individual source
hashes are retained. This is a numerical comparison on the same cropped maps
and masks, not execution of the official full-original-resolution TIFF CLI.
The upstream detector source reference is recorded in [upstream reference](upstream_reference.md).

The completed pilot contains nine runs, 126 selected-model and 180 candidate
evaluations. Final external audit includes three fixed seed-0 joint predictions,
one per category: **181 defined checks pass**, maximum error 1.1715e-8.
All **306 serialized selected/candidate artifacts** pass hash, reload, N/D,
ceiling and maximal-bank-size checks. No pool saturation remains at these
budgets. See the [small numerical review bundle](../results/pilot_v2_summary_20261105/README.md).
After adding the explicitly exploratory alpha-counterfactual check, the final
suite had 54 passing tests with no skips. A release-evidence checksum test brings
the final suite to **55 passing tests** and verifies hashes after cross-platform
Git checkout. The original alpha=0.5 deployed
selector and its nine recorded runs remain unchanged.

## Allocation optimization integration

PR #2 was reviewed at 4069bca, then fixed at e663002 before merging. The original
oracle accepted a changed post-test dimension grid if selected models stayed
unchanged (4 original candidates became 6). Config/candidate CSV and every
candidate model are now hashed before test and checked before oracle test access.
Regression checks cover changed config, candidate metadata, missing legacy
provenance, and changed unselected models. Demo, audit, oracle and build pass.

All 42 selected seed-0 model hashes from bottle/carpet/hazelnut reproduce with
the optimized selector using normal build/calibration caches only. This checks
real-cache compatibility; no test cache was opened for this comparison. The
65,536-patch proposal has not been benchmarked. Its author-recorded synthetic
P=1536, pool=8192, two-core timing changes from 90.3 s to 45.4 s are a separate
environment measurement, not a speed claim for this pilot's shared machine.

After integration, **79 tests pass locally with no skips**. Reanalysis of all
nine original runs exactly reproduces the published paired macro differences,
oracle gaps and alpha sensitivity results. The ResNet18 reproduction config
explicitly sets strict ties and raw exclusion; the large-pool proposal and new
default near-tie tolerance remain separately versioned.
