# Sub-Megabyte PatchCore Memory Optimization Models

This repository provides the 100%-English reference implementation for our sub-megabyte PatchCore memory-bank compression and multi-scale CNN–ViT anomaly detection models, including **Hybrid Mid**, **Hybrid Agreement Compact**, **Mix-DINO**, **Mix-All**, and **Mix-Fine**.

By replacing aggressive PCA dimensionality reduction or severe coreset pruning with per-channel 4-bit quantization (`UINT4`/`INT4`), channel-major bit-plane LZMA coding (`lzma-planes3`), local-contrast scoring, normal-calibrated spatial normalization, and coreset + EMA `e-means` centroid mixing, these models reduce per-category bank storage by **93× to 204×** (332–583 KiB/class) while improving small-defect localization (`Small AU-PRO@5%`) by **+15.0 to +17.6 percentage points** over 10% FP32 PatchCore.

---

## Standardized Model Zoo

| Model Identifier | Display Name | Banks | Prototype / Centroid Composition | Compression & Quantization | MVTec AD Bank (KiB) | Peak VRAM (MiB) |
|---|---|---|---|---|---:|---:|
| `hybrid-mid` | **Hybrid Mid** | 2 (`fine`, `mid`) | 740 WRN fine + 1,024 DINO mid (70% Block 6 / 30% Block 12) | Affine `UINT4`/`INT4` + LZMA | 332.73 | 112.17 |
| `hybrid-agreement-compact` | **Hybrid Agreement Compact** | 4 (`fine`, `coarse`, `mid`, `deep`) | Pure farthest-first coreset (740 WRN / 1,024 DINO per branch) | `lzma-planes3` + 32-ch tiled WRN interp. | 582.82 | 97.79 |
| `mix-dino` | **Mix-DINO** | 4 (`fine`, `coarse`, `mid`, `deep`) | Pure WRN coreset + 512 coreset / 256 `e-means` per DINO branch | `lzma-planes3` + `UINT4`/`INT4` | 506.63 | 97.04 |
| `mix-all` | **Mix-All** | 4 (`fine`, `coarse`, `mid`, `deep`) | 384 coreset / 128 `e-means` (WRN) + 512 coreset / 256 `e-means` (DINO) | `lzma-planes3` + `UINT4`/`INT4` | 415.02 | 97.36 |
| `mix-fine` | **Mix-Fine** | 4 (`fine`, `coarse`, `mid`, `deep`) | 384 coreset / 128 `e-means` on WRN `fine` + pure coreset on remaining heads | `lzma-planes3` + `UINT4`/`INT4` | 535.25 | 98.58 |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for complete multi-dataset results (MVTec AD, KolektorSDD2, and Magnetic Tile Defect) and the 5-seed `Hybrid Mid` ablation study.

---

## Repository Structure

```text
models/
├── config.json                  # Default Hybrid Agreement Compact hyperparameters
├── predict.py                   # CLI for model inspection and single-image inference
├── optimize_banks.py            # Channel-major bit-plane LZMA lossless bank repacker
├── benchmark_compact.py         # Exact parity & resource profiler for Hybrid Agreement Compact
├── benchmark_ensemble.py        # Coreset + e-means Mix-* builder, evaluator, and profiler
├── benchmark_kolektor.py        # KolektorSDD2 split preparation and transfer evaluation
├── benchmark_magnetic.py        # Magnetic Tile Defect transfer evaluation
├── prepare_magnetic.py          # SHA1-verified Magnetic Tile split builder
├── foundation_heads.py          # Optional DINOv2 rank-48 PCA residual & spatial retrieval heads
├── search_50.py                 # 50-configuration scoring policy grid evaluation
├── optimize_execution.py        # Packed INT4 GPU execution profiler
├── docs/
│   └── BENCHMARKS.md            # Cross-dataset results and protocol documentation
├── checkpoints/                 # Runtime folder for exported encoders/ and bank .zip files
└── src/
    ├── models/                  # Unified model registry (MODEL_SPECS, list_models, get_model_spec)
    ├── advanced/                # Hybrid predictors, FP16 encoder packaging, DINOv2 scoring
    ├── comparison/              # Truncated WRN50-2 extraction and INT4/UINT4 patch Scorer
    ├── core/                    # Bank quantization, bit-plane LZMA, e-means, AU-PRO, profiling
    └── patchcore_budget/        # Manifest, split auditing, and metric utilities
```

---

## Installation

Python 3.12+ and an NVIDIA CUDA GPU are recommended (benchmarked on PyTorch `2.7.1+cu128`).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Usage

### 1. Inspect Registered Models

```powershell
python predict.py --list-models
```

### 2. Export Shared FP16 Encoders (Optional)

Exports truncated `WideResNet50-2` (`layer1` + `layer2`, 7.91 MiB) and `DINOv2-S/14` (42.08 MiB) in `safetensors` FP16 format into `checkpoints/encoders/`:

```powershell
python src/advanced/encoder_package.py --output checkpoints/encoders
```

If `checkpoints/encoders/encoders.json` is absent, inference automatically falls back to loading pretrained weights via Torchvision and `timm`.

### 3. Single-Image Inference

Place fitted category `.zip` archives and `manifest.json` / `compact-manifest.json` under `checkpoints/` (or pass `--bank-file` directly):

```powershell
python predict.py --model hybrid-agreement-compact --compact --category screw --image path/to/image.png --output outputs/screw.npy
```

Or run a specific `Mix-*` bank archive directly:

```powershell
python predict.py --model mix-dino --bank-file path/to/mix-dino/screw.zip --image path/to/image.png --output outputs/screw_mix_dino.npy
```

The command prints the image-level anomaly score as JSON and saves the `224x224` float32 anomaly heatmap to `--output`.

### 4. Repack Banks Losslessly

```powershell
python optimize_banks.py --checkpoints checkpoints
```

### 5. Reproduce Benchmarks

- **MVTec AD Compact Parity & Profiling:**
  ```powershell
  python benchmark_compact.py --data path/to/mvtec_ad --cache path/to/cache --output outputs/compact-validation
  ```
- **MVTec AD `Mix-*` Coreset–Centroid Ensemble:**
  ```powershell
  python benchmark_ensemble.py --data path/to/mvtec_ad --cache path/to/cache --output outputs/ensemble
  python benchmark_ensemble.py --data path/to/mvtec_ad --cache path/to/cache --output outputs/ensemble --phase compose
  ```
- **KolektorSDD2 Cross-Dataset Transfer:**
  ```powershell
  python benchmark_kolektor.py --archive path/to/KolektorSDD2.zip --data data/kolektor-sdd2 --output outputs/kolektor-sdd2 --phase transfer
  ```
- **Magnetic Tile Defect Cross-Dataset Transfer:**
  ```powershell
  python prepare_magnetic.py --download path/to/magnetic-download --output data/magnetic-tile
  python benchmark_magnetic.py --data data/magnetic-tile --output outputs/magnetic-transfer --phase quality
  ```

---

## License & Notices

Code authored for this project is released under the [MIT License](LICENSE). Third-party pretrained backbones, upstream reference codebases, and dataset terms are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
