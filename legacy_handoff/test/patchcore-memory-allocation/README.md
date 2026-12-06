# PatchCore Memory Allocation

A working research starter for **choosing the number of stored patch descriptors N and their dimension D under a fixed storage budget**, using only normal calibration images.

Team: **1 — Minh · 2 — Huy · 3 — Bảo · 4 — Dương**. Repository code and documentation are in English.

The CPU/cache pipeline runs now. A pretrained MVTec pilot covers three categories and three algorithm seeds; [results and limitations](docs/pilot_v2_findings.md) are recorded. A final benchmark has not been established. The included synthetic example checks the software and must not be cited as evidence of detection performance.

## Quick start

Python 3.11 or newer is required. The core workflow needs only NumPy.

```bash
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m patchcore_budget demo --out artifacts/demo --config configs/synthetic.json
.venv/Scripts/python -m unittest discover -s tests -v
```

On Linux/macOS, replace `.venv/Scripts/python` with `.venv/bin/python`. Once the environment is activated, `pcbudget` is also available as a command.

Open `artifacts/demo/report/report.md`. The run also saves model artifacts, selected configurations, every candidate's calibration losses, metrics, predictions, input hashes and environment metadata. Use a new output directory for each run; existing results are preserved.

## What is implemented

| Component | Current behavior |
|---|---|
| Data splitting | Seeded image-level normal build/calibration split; untouched MVTec AD test |
| Feature extraction | Optional frozen ResNet18 or Wide-ResNet50-2 layer2/layer3 extractor |
| Memory bank | Seeded farthest-first coreset or random sampling from a recorded build-only pool |
| Projection | Build-only PCA; regularized PCA whitening as a separate ablation |
| Byte accounting | Entire uncompressed `model.npz`, including bank, mean, projection and archive overhead |
| Allocation | Raw-feature budget baseline, fixed-D, variance-only, joint selector and two single-loss ablations; one prefix-consistent bank order per variant shared across budgets |
| Audit and post-hoc oracle | `audit` reloads every selected model against B and reports pool- versus budget-bound cells; `oracle` evaluates every feasible candidate after selection, isolated from it |
| Scoring | Exact blockwise Euclidean 1-NN; max patch distance for image score |
| Evaluation | Image/pixel AUROC, 8-connected AUPRO normalized over FPR [0, 0.3] |
| Reporting | Per-category seed summaries, dataset macro averages, Markdown and SVG |
| Reproducibility | Explicit config, split manifest, cache signature, hashes, saved predictions, CI and tests |

The image descriptor and scoring pipeline is a documented **PatchCore-style implementation**. It differs from the official embedding pipeline and is not a numerical reproduction of published PatchCore results. `whitened_joint` is a local whitening/allocation ablation; it does not implement the full streaming MH-PatchCore method. See [implementation status](docs/implementation_status.md) and [upstream references](docs/references.md).

## Run on MVTec AD

Obtain the dataset separately and retain its standard category layout. Images, weights and large caches stay outside Git.

```bash
python -m pip install -e ".[images]"
python -m patchcore_budget prepare-mvtec --root data/mvtec_ad --category bottle --out artifacts/manifests/bottle.json
python -m patchcore_budget extract --root data/mvtec_ad --manifest artifacts/manifests/bottle.json --out artifacts/cache/bottle --device cpu
python -m patchcore_budget run --cache artifacts/cache/bottle --config configs/mvtec_pilot.json --out results/bottle_seed0
python -m patchcore_budget report --runs results/bottle_seed0 --out results/bottle_report
```

Install a matching Torch/Torchvision CPU or CUDA pair for your hardware using the [official PyTorch installer](https://pytorch.org/get-started/locally/). The first pretrained extraction may download weights. `--weights none` is only for software smoke tests; it is recorded in the cache metadata and is not a pretrained baseline.

The pilot configuration is a starting point, **not a frozen final experiment**. With Wide-ResNet50-2 features, `configs/mvtec_pilot.json` (pool 2048) leaves most PCA cells limited by the pool rather than by B; `configs/mvtec_pilot_v2.json` raises the pool so B binds, and `configs/sensitivity/` varies one setting at a time. See [allocation implementation](docs/allocation_implementation.md). The PCA fit sample and bank pool are capped and recorded. Dense SVD and farthest-first selection can be slow at large dimensions; start with a small category or `--backbone resnet18`. See [data instructions](docs/data.md).

## Repeated seeds and saved predictions

```bash
python -m patchcore_budget sweep --cache artifacts/cache/bottle --config configs/mvtec_pilot.json --seeds 0 1 2 --out results/bottle_sweep
python -m patchcore_budget evaluate --predictions results/bottle_seed0/predictions/joint__b524288.npz
python -m patchcore_budget audit --run results/bottle_seed0
# Post-hoc only, after the protocol is frozen:
python -m patchcore_budget oracle --run results/bottle_seed0 --cache artifacts/cache/bottle
python -m patchcore_budget --help
```

`sweep` varies algorithm sampling seeds while retaining the image split already stored in the cache. To study split variability, prepare/extract separate manifests and caches, and report that experiment separately.

For the exploratory three-category study, use [pilot v2's recorded plan](docs/pilot_plan_v2.md)
and `configs/mvtec_resnet18_pilot_v2.json`. Add `--evaluate-all-candidates` to `run` or `sweep`
to persist every feasible candidate before test access and evaluate the grid post-hoc.
`scripts/analyze_pilot.py` builds paired category/seed differences and metric-specific
oracle gaps; baseline helper dimensions are excluded from the selector oracle.
The core workflow still requires only NumPy. Plots and `scripts/audit_mvtec.py`
use optional scientific/image packages installed separately.

For example, install `requirements-analysis.txt` into a separate environment,
then run the following after the three category sweeps complete:

```powershell
python scripts/analyze_pilot.py --runs results/pilot_v2/bottle/seed_0 results/pilot_v2/bottle/seed_1 results/pilot_v2/bottle/seed_2 results/pilot_v2/carpet/seed_0 results/pilot_v2/carpet/seed_1 results/pilot_v2/carpet/seed_2 results/pilot_v2/hazelnut/seed_0 results/pilot_v2/hazelnut/seed_1 results/pilot_v2/hazelnut/seed_2 --out results/pilot_v2/analysis --plots
```

The optional `Independent metric references` CI job runs the SciPy/sklearn
fixture checks explicitly; production metric tests remain in the NumPy-only core job.

## Repository map and ownership

```text
src/patchcore_budget/   # executable library and CLI
configs/               # synthetic and MVTec pilot configurations
tests/                 # numerical, budget, leakage, metric and workflow checks
docs/                  # method, protocol, data contract, roadmap and research notes
phan_cong/             # four individual task plans (English)
scripts/               # environment setup and local check helpers
.github/               # CI, optional image smoke workflow and collaboration templates
results/examples/      # generated synthetic report, explicitly marked as synthetic
data/                  # dataset instructions; no images committed
artifacts/             # ignored caches, weights and local models
```

| Person | Ownership | Detailed plan |
|---|---|---|
| Minh | Research questions, related work, method and protocol | [Person 1](phan_cong/01_Minh.md) |
| Huy | Dataset manifests, extraction, baseline, environment | [Person 2](phan_cong/02_Huy.md) |
| Bảo | Projection, byte accounting, coreset and selector | [Person 3](phan_cong/03_Bao.md) |
| Dương | Metrics, experiments, reports and failure analysis | [Person 4](phan_cong/04_Duong.md) |

Start with the [first-week tasks](docs/first_week.md), [contribution guide](CONTRIBUTING.md), [GitHub setup](docs/github.md) and [research protocol](docs/experiment_protocol.md). Each code change should link to a bounded task and receive one teammate's review.

## Validation

```bash
python -m ruff check .
python -m unittest discover -s tests -v
python -m patchcore_budget demo --out artifacts/check-demo
python -m build
```

The optional image test skips when Torch/Torchvision/Pillow are unavailable. A separate manually triggered CI workflow exercises the image path with random weights and tiny generated images. Local verification and limitations are recorded in [validation](docs/validation.md).

## Research boundaries

- Normal build data fits transformations and banks; normal calibration selects configurations. Selection is saved before test is opened.
- B covers the deployable feature-to-score `model.npz`. The common backbone, feature caches, research logs and evaluator are outside B and must be reported separately.
- Timing is feature-to-score latency, excluding image encoding. Peak RSS is a process-lifetime peak, not a per-method measurement.
- Dataset results, official-method reproduction, low-FPR/AUPIMO, full streaming and PQ/OPQ remain work for the team. See [roadmap](docs/roadmap.md).
- Novelty and improvements are hypotheses until the literature and controlled experiments support them.

License: [MIT](LICENSE) for this repository's original code. External code, weights and datasets retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
