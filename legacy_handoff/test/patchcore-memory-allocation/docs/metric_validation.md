# Dương's local CPU metric validation

Status: **AUPRO boundary discrepancy corrected and cross-checked** (2026-11-04).
This is synthetic validation, not real-dataset evidence or certification against
the official MVTec evaluator. The production evaluator now preserves vertical
curve segments at the integration cutoff; public APIs and output schemas are unchanged.

## Isolation and environment

Local branch: `duong/metric-validation`, starting at
`472af1ecfb3bf0a32a6ccf94e2f2cf05a8381b07`.
The original task document outside the clone is preserved. The initial preparation
was local only; the subsequent user request authorizes fixing and pushing this
branch. Shared dependencies, CI, configs, data pipeline and selector are unchanged.
The changes include the evaluator fix, regression/reference-tool tests, the
validation script and evaluation documentation. Merge to main still requires
teammate review under the contribution guide.

The local `.venv` uses Python 3.12.14 on Windows x64. Installed versions include
NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, Ruff 0.17.3 and build 1.6.1.
Torch, Torchvision, datasets and pretrained weights were not installed.
Full package versions and installation logs are under `artifacts/duong/setup/`.

## Reproduce

From the repository root in PowerShell, create an isolated environment with a
Python 3.12 interpreter. On the original machine the interpreter is:

```powershell
& 'C:\Users\ASUS\AppData\Roaming\uv\python\cpython-3.12.14-windows-x86_64-none\python.exe' -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[dev]' scikit-learn scipy
& .\.venv\Scripts\python.exe -m ruff check .
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m build
& .\.venv\Scripts\python.exe -m patchcore_budget demo --out artifacts/duong/demo-NEW --config configs/synthetic.json
& .\.venv\Scripts\python.exe scripts/validate_metrics.py --out artifacts/duong/validation-NEW
```

Use a fresh output directory each time. The last command now exits **0** with all
186 checks passing. The original failing artifacts are preserved locally; no
fixtures or tolerance were relaxed to obtain agreement.

To check one saved prediction archive as well as the fixtures:

```powershell
& .\.venv\Scripts\python.exe scripts/validate_metrics.py --out artifacts/duong/prediction-NEW --predictions artifacts/duong/demo-01/run/predictions/raw__b4096.npz
& .\.venv\Scripts\python.exe -m patchcore_budget evaluate --predictions artifacts/duong/demo-01/run/predictions/raw__b4096.npz
```

`--out` is required; `--predictions` accepts one small NPZ. Archives load with
`allow_pickle=False`. The script checks unique nonempty image IDs, array shapes,
binary labels/masks, finite scores/maps, and empty masks for normal images.
Expected fields are `image_ids`, `image_scores`, `maps`, `labels`, `masks`.
It does not establish real-image crop/alignment correctness from an NPZ alone.

Outputs are `comparisons.csv`, `comparisons.json`, and `summary.json`; undefined
metrics remain JSON null (empty CSV cells). Summary records Python/library
versions, Git commit, script SHA-256, seed, tolerance, invocation, and optional
prediction hash. Metric mismatches also save replayable `failure_<case>.npz`.
Exit codes: 0 for agreement, 1 for mismatch/invalid prediction input, 2 for
argument errors or an occupied output directory. Previous outputs are preserved.

## Independent reference and observations

AUROC is compared with scikit-learn's `roc_auc_score`, using label 1 for anomaly
and larger scores for stronger anomalies. Single-class inputs are explicitly
mapped to null before calling the reference.

AUPRO uses a separate exhaustive implementation: SciPy labels 8-connected regions
within each image; each distinct score threshold produces binary decisions; PRO
is the equally weighted mean overlap across regions, while FPR counts all
background pixels. Each curve segment is integrated directly, clipped at 0.3,
and divided by 0.3. No production curve/region helpers are reused. This is a
small-array mathematical cross-check, not the official MVTec implementation.
Its exhaustive runtime is unsuitable for full-resolution dataset evaluation.

The suite contains 50 random fixtures (seed 2627), named edge cases, manual
AUROC/AUPRO answers and a hand-calculated bilinear resize. It covers ties,
single-class inputs, unequal region sizes, diagonal connectivity, regions across
images, negative scores and FPR clipping. All defined comparisons use absolute
tolerance `1e-10`.

| Check | Recorded result |
|---|---|
| Ruff | Passed |
| Unittest suite after fix | 49 run: 48 passed, 1 image test skipped (optional dependencies absent) |
| Source/wheel build | Passed |
| Synthetic demo | 14 models generated with reports, metadata and predictions |
| Saved prediction CLI reevaluation | All 14 models match their saved metrics |
| Demo independent references | 42 metric comparisons passed |
| Old/new saved-model follow-up | 28 models: 84 reference checks passed; reevaluation matches all saved metrics |
| Fixture validation before fix | 186 checks: 184 passed, 2 AUPRO discrepancies |
| Fixture validation after fix | 186 checks passed |
| Invalid prediction contracts | 7 malformed cases rejected |
| Failure behavior | Injected mismatch saved; invalid CLI input exits 1; occupied output exits 2 without overwriting |

The local audit helper and logs are in `artifacts/duong/setup/`; demo audit
outputs are in `artifacts/duong/demo-audit-01/`. Its deliberately injected
mismatch and invalid input are labeled test artifacts, not additional discovered
production failures. Final fixture outputs are in
`artifacts/duong/validation-fixtures-02/`. The earlier `validation-fixtures-01/`
preserves the initial discovery before the minimal regression case was added.
Post-fix results are in `artifacts/duong/validation-fixed-final/`; final core-check
logs are `artifacts/duong/setup/*-fixed.log`, a fresh demo is in
`artifacts/duong/demo-fixed/`, and old/new model comparisons are in
`artifacts/duong/saved-models-fixed/`.
Artifacts are ignored by Git; teammates can regenerate them with the commands
above. Optional script tests skip without SciPy/sklearn, while the production
AUPRO regression tests always run with the core dependency NumPy alone.

## AUPRO boundary discrepancy and correction

The smallest recorded case has one foreground pixel and ten background pixels:

```text
mask:   [0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
score:  [10, 9, 8, 6, 5, 4, 3, 2, 1, 0, 7]
```

Three background pixels rank above the foreground pixel. PRO stays zero until
FPR=0.3, then rises vertically at exactly 0.3. The area up to 0.3 is **0**.
The original evaluator reported **0.16666666666666663**; the corrected evaluator
returns **0**. The final fixture
`vertical_at_fpr_limit` and its saved NPZ reproduce this independently of RNG.
Random fixture `random_22` also differs: production 0.2059259259259259 versus
reference 0.20546296296296296.

Inspection of the original evaluator identified the boundary mechanism: it kept
only points strictly below the FPR limit, then interpolates the endpoint with
`np.interp`. With multiple points at FPR=0.3, interpolation selects the value
after the vertical rise, creating a diagonal segment from the previous FPR and
adding area. The reference integrates the zero-width vertical segment directly.

The fix retains curve points exactly at the cutoff instead of discarding them.
This preserves vertical segments and prevents the extra diagonal area; clipping
between distinct FPR values and tied-score linear interpolation remain intact.
The random case now agrees with the reference at 0.20546296296296296.
Regression tests additionally compare a single-region unit-step curve to its
analytic area for eleven ranks and six integration limits, including 1.0.

Previously saved predictions can be reevaluated without rerunning selection or
inference. Store corrected metrics in a separate output and identify the evaluator
commit; do not overwrite historical records. The old synthetic demo agrees on
all 14 selected models, but this does not guarantee other runs are unaffected.
Real pilot map/crop alignment with Huy,
final metric/reference agreement with Minh, and byte accounting with Bảo remain
the subsequent coordinated work.

References: [scikit-learn AUROC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html),
[MVTec official evaluation resources](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
