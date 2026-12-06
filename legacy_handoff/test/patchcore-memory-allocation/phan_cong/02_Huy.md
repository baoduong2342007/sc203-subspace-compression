# Person 2 — Huy: Data, features and baseline pipeline

## Shared objective

At a fixed deployable byte budget B, study the tradeoff between N stored patch descriptors and D dimensions, then test selection using only separate normal calibration images. N counts patches, not images.

Build fits transformations/banks; calibration chooses configurations; test evaluates the locked method. Real-dataset performance and official-method reproduction are not established by the synthetic example.

## Team and ownership

| Number | Person | Responsibility |
|---|---|---|
| 1 | [Minh](01_Minh.md) | Research design and specification |
| 2 | **Huy** | Data, features and baseline pipeline |
| 3 | [Bảo](03_Bao.md) | PCA, byte allocation and selector |
| 4 | [Dương](04_Duong.md) | Evaluation and analysis |

**Your outcome:** a teammate can run the shared image-to-feature-to-score pipeline and reproduce the baseline using your manifests, configuration and instructions.

## Work already available

The package includes MVTec manifest preparation, an optional Torchvision extractor, cache validation and a runnable synthetic baseline. Start with the [README](../README.md) and [data contract](../docs/data.md). The local descriptor differs from official PatchCore; investigate this before claiming reproduction.

## Tasks

### 1. Establish the development environment

- [ ] Install the project and optional image dependencies with a matching Torch/Torchvision pair.
- [ ] Run the demo, core tests and optional image smoke test.
- [ ] Record software versions, hardware and upstream commits used for comparisons.
- [ ] Keep datasets, weights and feature caches outside Git; preserve source/license information.
- [ ] Review setup instructions by having another teammate follow them.

### 2. Prepare trustworthy data

- [ ] Start with a few MVTec AD categories before the full dataset.
- [ ] Check images, labels, mask paths, dimensions and category counts.
- [ ] Split normal training by image before extracting patches; review the initial 80/20 pilot split with Minh.
- [ ] Retain ID/path/split/seed manifests and verify no cross-split overlap.
- [ ] Keep normal test images in test; do not move them into calibration.
- [ ] Inspect mask alignment after resize/crop with Dương.

### 3. Validate the shared feature pipeline

- [ ] Agree with Minh on backbone, explicit weights, layers, image transforms and scoring.
- [ ] Run a pretrained image-to-prediction category pilot and retain all logs.
- [ ] Quantify or explain differences from the official PatchCore embedding/scoring implementation.
- [ ] Establish an official reference run if the protocol requires numerical reproduction.
- [ ] Collaborate with Bảo on the raw-feature bank limited by B; keep any unconstrained baseline separate.
- [ ] Record extraction time, cache size and practical memory limits; the starter extractor accumulates one split in RAM.

### 4. Deliver reusable feature caches

- [ ] Preserve separate build/calibration/test files, unique image IDs and patch-grid mapping.
- [ ] Include shape/dtype, original P, extractor signature and manifest hash.
- [ ] Give Bảo build/calibration features and Dương test prediction/evaluation inputs.
- [ ] Provide a tiny example before extracting the full dataset so both can develop independently.
- [ ] Version caches when preprocessing/encoder changes; do not silently reuse old cache names.
- [ ] Add sharded/memmap extraction if full split caches exceed available resources.

### 5. Support comparisons and reporting

- [ ] Work with Bảo on an upstream MH-PatchCore adapter and document deviations if added.
- [ ] Fix loader/extraction/cache issues found during experiments and record affected runs.
- [ ] Add VisA/BTAD adapters only after the MVTec pipeline is validated and the team agrees on scope.
- [ ] Write Datasets, Implementation Details and reproduction instructions.

## Code ownership and handoffs

| Artifact | Current location | Recipient |
|---|---|---|
| Data preparation and extraction | `src/patchcore_budget/datasets.py`, `features.py` | Bảo, Dương |
| Feature cache contract | `src/patchcore_budget/cache.py`, `docs/data.md` | Everyone |
| Installation and extraction instructions | `README.md`, `scripts/`, `pyproject.toml` | Everyone |
| Manifests/cache/logs | Ignored local artifacts with provenance | Bảo, Dương |
| Validated reference and baseline inputs | Configs and reproducible commands | Minh, Dương |

## Suggested four-week sequence

| Week | Output |
|---|---|
| 1 | Environment, pilot manifest, complete category path and tiny cache sample |
| 2 | Shared pretrained caches and reviewed baseline settings |
| 3 | Support full agreed MVTec runs and reproducibility checks |
| 4 | Agreed dataset extensions and complete implementation documentation |

**Start now:** run the synthetic demo, install image extras, then run one pretrained category. Send Bảo the cache schema and Dương a matching prediction/mask example early.

## Completion criteria

- [ ] Another teammate can reproduce a category from the documented commands.
- [ ] Splits are disjoint by image and caches have complete feature provenance.
- [ ] Bảo can use the caches without rewriting the encoder; Dương can evaluate outputs correctly.
- [ ] Official-reference differences are documented rather than hidden behind a method name.

Read [PatchCore](https://github.com/amazon-science/patchcore-inspection), [MH-PatchCore](https://github.com/NickF93/MH-PatchCore) and [incremental dimension reduction](https://openaccess.thecvf.com/content/CVPR2023W/VAND/papers/Lee_Memory-Efficient_and_GPU-Oriented_Visual_Anomaly_Detection_With_Incremental_Dimension_Reduction_CVPRW_2023_paper.pdf).
