# MVTec allocation pilot v2 — review bundle

**Exploratory results; not a final benchmark.** See
[findings and decisions](../../docs/pilot_v2_findings.md) and the
[pre-run plan](../../docs/pilot_plan_v2.md).

Scope: bottle, carpet, hazelnut; image split seed 0; algorithm seeds 0/1/2;
ResNet18 IMAGENET1K_V1; budgets 256/512 KiB; candidate dimensions 16/32/64/128;
8192 source patches, 4096 PCA-fit/calibration patches; coreset sampling.
Code used for all nine runs: `70ce159b7a191d2aa37bf9c8f48a040dc7fc2051`.

- `selected_report/`: absolute metric tables, seed SDs and macro means.
- `analysis/`: paired differences, seed/category summaries, oracle gaps and figures.
- `runs/`: configs, source environment, normal-only selections, candidate manifests,
  all numerical metrics, status and provenance. Pre-test hashes remain verifiable.
- `manifests/`, `extraction/`: image split identities and extractor metadata.
- `audit/`: external metric-reference comparisons and artifact checks.
- `result_summary.json`: compact counts, budget utilization and primary contrasts.

The bundle contains metadata and numerical results. Images, model banks,
prediction archives, downloaded weights and feature caches remain outside Git.
Absolute paths in provenance identify the original machine; portable commands
below use paths relative to the repository root.

## Reproduce

Obtain MVTec AD separately. Install core/image extras into the experiment
environment and `requirements-analysis.txt` into a separate analysis environment.
Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 4 for this pilot.
Use new output directories and preserve previous attempts.

For each category in bottle/carpet/hazelnut:

```powershell
python -m patchcore_budget prepare-mvtec --root data/mvtec_ad --category bottle --seed 0 --out artifacts/new-manifests/bottle.json
python -m patchcore_budget extract --root data/mvtec_ad --manifest artifacts/new-manifests/bottle.json --out artifacts/new-cache/bottle --backbone resnet18 --device cpu
python -m patchcore_budget sweep --cache artifacts/new-cache/bottle --config configs/mvtec_resnet18_pilot_v2.json --seeds 0 1 2 --evaluate-all-candidates --out results/new-pilot/bottle
```

Pass all nine `seed_0/seed_1/seed_2` directories to `scripts/analyze_pilot.py
--runs ... --out results/new-analysis --plots` and `scripts/audit_artifacts.py
--runs ... --out artifacts/new-artifact-audit`. The study analysis verifies
matching configurations, image splits, feature signatures, code versions and
pre-test persistence hashes.

Download the [official MVTec evaluation code](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
separately, then use `scripts/audit_mvtec.py --reference ... --root data/mvtec_ad
--caches ... --predictions ... --out artifacts/new-metric-audit`. This audit uses
the same cropped masks/maps for numerical comparison; it does not reproduce the
upstream full-original-resolution TIFF evaluation command or detector.
