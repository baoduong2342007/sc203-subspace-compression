# Recorded upstream PatchCore reference

Inspected 2026-11-05. Repository:
[amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection).
Commit: `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`.
The local checkout is ignored under `artifacts/upstream-patchcore`; upstream
code is not redistributed in this project.

The IM224 detection command in `sample_training.sh` specifies WideResNet50,
layer2/layer3, embedding dimensions 1024 to 1024, patch size 3, one neighbor,
approximate greedy coreset fraction 0.1, seed 0, resize 256 and crop 224.
Its reported scores are upstream claims, not reproduced results of this repo.

## Differences requiring a separate reference run

| Component | Pinned upstream code | This pilot |
|---|---|---|
| Backbone/descriptor | WR50 example; patchify plus per-layer adaptive pooling and aggregation (`common.py:MeanMapper/Aggregator`) | ResNet18, avg-pooled layer2/layer3 concatenation, P=384 |
| Bank selection | Approximate greedy coreset, with a temporary selection-space projection | Exact farthest-first within a capped build-only source pool |
| Budget | Sampling fraction in example; FAISS index/parameter artifacts | Full uncompressed reloadable NPZ bytes, including transformation |
| Retrieval | FAISS flat L2 squared-distance scores (`common.py:FaissNN`) | Float64 blockwise Euclidean distances, returned after square root |
| Localization | Torch bilinear map resizing and SciPy Gaussian filtering (`RescaleSegmentor`) | Explicit align-corners resizing and local Gaussian filter |
| Image score | Max patch-score reduction in reference pipeline | Max raw patch distance before map processing |

Rank invariance of square versus square root does not establish equivalence of
smoothed localization maps. These pipelines cannot support direct comparison
to published headline metrics without a separate controlled reference run.

## Reference-run gate

Use a separate environment for upstream's FAISS/Torch dependencies, retain this
commit and the complete command, weights and output provenance, and first run
the recorded upstream recipe on an agreed category. Keep the original full-pool
recipe separate from a budget-adapted variant. Compare our shared evaluator on
its maps with explicitly matched crop/label conventions. Do not rename the local
raw bank or whitening ablation as an official reproduction.

This task records a source reference and differences; it does not report a
numerical reproduction of upstream PatchCore.
