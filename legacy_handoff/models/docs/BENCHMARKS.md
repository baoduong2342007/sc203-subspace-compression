# Benchmark Results & Evaluation Protocol

All evaluations follow a locked, SHA-256-verified protocol with an **80% build / 20% normal calibration / locked official test** split. Localization is reported using 8-connected per-region overlap (`AU-PRO@30%`, `AU-PRO@5%`) and **`Small AU-PRO@5%`**, which evaluates strictly on the lowest 25% defect-area quartile per category.

Resource measurements run in isolated processes at **batch size = 1** on an NVIDIA GeForce RTX 5070 Laptop GPU (`PyTorch 2.7.1+cu128`), recording true on-disk per-class archive bytes (`Bank KiB`), peak PyTorch allocated CUDA memory (`Peak VRAM`), and end-to-end synchronized `p50` latency.

---

## 1. MVTec AD (15 Categories, 1,725 Test Images)

| Model | Seeds | Small PRO@5 | PRO@5 | PRO@30 | I-AUROC | Bank / Class (KiB) | Peak VRAM (MiB) | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PatchCore Original (Amazon FP32 10%) | 1 | 62.82% | 70.53% | 92.87% | 98.88% | 60,690.7 | 484.9 | 593.0 |
| PatchCore-Lite (Product Quantization) | 1 | 43.23% | 47.63% | 77.05% | 90.68% | 317.9 | 1,066.7 | 477.8 |
| AnomalyDINO (Full-shot DINOv2-S/14) | 1 | 68.54% | 73.23% | 92.70% | 99.20% | 227,596.7 | 411.6 | 285.8 |
| **Hybrid Mid** | 5 | **78.44%** | 79.46% | 94.00% | 98.36% | **332.7** | 112.2 | **48.0** |
| **Hybrid Agreement Compact** | 1 | 77.82% | 79.95% | **95.07%** | **99.37%** | 582.8 | 97.8 | 76.6 |
| **Mix-DINO** | 1 | 78.29% | **80.06%** | 95.05% | 99.26% | 506.6 | **97.0** | 147.4 |
| **Mix-All** | 1 | 77.42% | 79.22% | 94.91% | 99.01% | 415.0 | 97.4 | 137.3 |

### 5-Seed Ablation Study on Hybrid Mid (75 Runs / Variant, 95% Bootstrap CI)

| Variant | Small PRO@5 | Delta Small [95% CI] | I-AUROC | Bank (KiB) |
|---|---:|---:|---:|---:|
| **Full Hybrid Mid** | **78.44%** | Reference (0.00) | **98.36%** | **332.7** |
| `without-wrn` (remove 56×56 CNN branch) | 71.65% | -6.79 [-10.44, -3.63] | 98.36% | 159.2 |
| `without-dino` (remove DINOv2 branch) | 71.82% | -6.62 [-10.35, -3.49] | 93.19% | 173.8 |
| `block6-only` (intermediate ViT tokens only) | 77.34% | -1.10 | 97.18% | 329.2 |
| `block12-only` (deep ViT tokens only) | 77.13% | -1.31 | 98.85% | 338.2 |
| `fp16-bank` (FP16 instead of INT4 DINO bank) | 78.44% | -0.005 [-0.06, +0.05] | 98.36% | 877.7 |

---

## 2. KolektorSDD2 (256 Build / 64 Calibration / 1,004 Test Images, Seed 0)

| Model | Small PRO@5 | PRO@5 | PRO@30 | I-AUROC | Bank (KiB) | Peak VRAM (MiB) | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore Original (Amazon FP32 10%) | 75.63% | 87.63% | 95.99% | 96.67% | 80,280.3 | 516.0 | 182.4 |
| PatchCore-Lite (Product Quantization) | 29.63% | 36.87% | 67.73% | 91.77% | 317.9 | 1,066.7 | 308.3 |
| AnomalyDINO (Full-shot DINOv2-S/14) | 65.85% | 85.84% | 96.47% | 97.08% | 301,057.5 | 509.6 | 56.3 |
| **Hybrid Mid** | 90.32% | 92.73% | 97.88% | 97.31% | **334.2** | 112.2 | **44.7** |
| **Hybrid Agreement Compact** | 91.26% | 94.49% | 98.87% | 97.23% | 568.2 | 97.8 | 58.3 |
| **Mix-DINO** | **92.70%** | **95.03%** | **99.06%** | 97.38% | 487.9 | **97.0** | 62.5 |
| **Mix-All** | 92.24% | 94.75% | 99.00% | **97.49%** | 393.9 | 97.4 | 56.1 |

---

## 3. Magnetic Tile Defect (610 Build / 152 Calibration / 582 Test Images, Seed 0)

| Model | Small PRO@5 | PRO@30 | I-AUROC | Bank (KiB) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| WRN50-2 FP32 (740 prototypes reference) | 32.99% | 66.67% | 88.77% | 878.3 | 52.9 |
| **Hybrid Mid** | 37.77% | 74.88% | 92.78% | **327.2** | 112.2 |
| **Hybrid Agreement Compact** | 46.15% | 78.44% | **95.24%** | 573.8 | 97.8 |
| **Mix-DINO** | 44.09% | 79.17% | 94.55% | 492.0 | **97.0** |
| **Mix-All** | 44.90% | **80.02%** | 94.25% | 399.9 | 97.4 |
| **Mix-Fine** | **47.50%** | 79.64% | **95.24%** | 526.5 | 98.6 |
