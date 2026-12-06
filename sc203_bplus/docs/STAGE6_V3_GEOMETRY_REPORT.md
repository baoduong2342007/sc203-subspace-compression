# STAGE 6 — SC203 v3 Subspace Geometry, Spectral Leakage & Allocation Report (Post-Blind Dev-27)

> **Protocol Note:** Strictly additive post-Blind Dev analysis (`15 MVTec AD + 12 VisA`). Zero edits to locked core files or `stage4_lock_manifest.json`. Existing Blind numbers remain exclusively attributed to locked `B+` / `v3`.

- **Stage 1 Locked Parity Check:** `{'checked': True, 'n_pairs': 54, 'byte_mismatches': 0, 'max_aupro_diff_pp': 0.0, 'passed': True}`
- **Max Build Spectral-Leakage Identity Residual (across 27 classes × 2 scales):** `7.064e-09`

## 1. Main Table — 2×2 DCT Rotation Ablation & Basis Geometry (Dev-27 Equal-Dataset Macro)
| Budget | Arm | Raw KiB | Peak/L2 Max | RMS $\sin\theta$ | Max $\sin\theta$ | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | Dev Pixel AP |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | `fp32_matched` | 1219.4 | 0.9548 | 0.0000 | 0.0000 | 81.83% | 86.30% | **84.07%** | 56.02% |
| `full` | `int8` | 307.8 | 0.9548 | 0.0126 | 0.0526 | 81.83% | 86.30% | **84.06%** | 56.02% |
| `full` | `int4_raw` | 156.1 | 0.9548 | 0.1730 | 0.4734 | 80.96% | 84.50% | **82.73%** | 54.61% |
| `full` | `int4_dct_left` | 156.1 | 0.1690 | 0.1178 | 0.1973 | 81.60% | 85.77% | **83.69%** | 55.52% |
| `full` | `int4_dct_right` | 156.1 | 0.2313 | 0.1458 | 0.2575 | 81.32% | 85.66% | **83.49%** | 55.26% |
| `full` | `int4_dct_2d` | 156.1 | 0.1695 | 0.1185 | 0.1983 | 81.60% | 85.72% | **83.66%** | 55.72% |
| `full` | `int4_haar_left` | 156.1 | 0.1683 | 0.1182 | 0.1967 | 81.51% | 85.86% | **83.69%** | 55.61% |
| `128k` | `fp32_matched` | 980.0 | 0.9548 | 0.0000 | 0.0000 | 81.80% | 86.04% | **83.92%** | 56.09% |
| `128k` | `int4_raw` | 126.0 | 0.9548 | 0.1876 | 0.4855 | 80.75% | 83.59% | **82.17%** | 54.36% |
| `128k` | `int4_dct_left` | 126.0 | 0.1680 | 0.1216 | 0.1958 | 81.55% | 85.49% | **83.52%** | 55.60% |
| `128k` | `int4_dct_right` | 126.0 | 0.2490 | 0.1620 | 0.2763 | 81.33% | 85.27% | **83.30%** | 55.48% |
| `128k` | `int4_dct_2d` | 126.0 | 0.1697 | 0.1226 | 0.1975 | 81.62% | 85.51% | **83.56%** | 55.58% |
| `64k` | `fp32_matched` | 486.0 | 0.9548 | 0.0000 | 0.0000 | 81.78% | 84.93% | **83.35%** | 56.61% |
| `64k` | `int4_raw` | 64.0 | 0.9548 | 0.2432 | 0.5104 | 77.48% | 77.02% | **77.25%** | 50.41% |
| `64k` | `int4_dct_left` | 64.0 | 0.1603 | 0.1280 | 0.1868 | 81.30% | 83.93% | **82.62%** | 55.85% |
| `64k` | `int4_dct_right` | 64.0 | 0.3329 | 0.2332 | 0.3628 | 79.40% | 80.27% | **79.84%** | 53.21% |
| `64k` | `int4_dct_2d` | 64.0 | 0.1642 | 0.1304 | 0.1897 | 81.49% | 83.89% | **82.69%** | 55.84% |
| `64k` | `int4_haar_left` | 64.0 | 0.1639 | 0.1302 | 0.1900 | 81.41% | 83.96% | **82.68%** | 56.01% |

## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin ±0.50 pp)
| Contrast | Status | Dev Δ (pp) | 95% CI (pp) | MVTec Δ | VisA Δ | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `PRIMARY_64k_dct2d_vs_dct_left` | `primary_prespecified` | +0.068 | [-0.153, +0.294] | +0.184 | -0.049 | **EQUIVALENT (within +-0.50 pp)** |
| `PRIMARY_full_dct2d_vs_dct_left` | `primary_prespecified` | -0.026 | [-0.117, +0.066] | -0.001 | -0.051 | **EQUIVALENT (within +-0.50 pp)** |
| `FACTORIAL_64k_dct_left_vs_raw` | `descriptive_factorial` | +5.366 | [+4.840, +5.888] | +3.826 | +6.907 | **WIN (> +0.50 pp)** |
| `FACTORIAL_64k_dct_right_vs_raw` | `descriptive_factorial` | +2.573 | [+2.084, +3.070] | +1.916 | +3.231 | **WIN (> +0.50 pp)** |
| `FACTORIAL_64k_dct2d_vs_raw` | `descriptive_factorial` | +5.434 | [+4.900, +5.978] | +4.010 | +6.858 | **WIN (> +0.50 pp)** |
| `CONTROL_64k_dct2d_vs_haar_left` | `rotation_control` | +0.009 | [-0.180, +0.200] | +0.078 | -0.060 | **EQUIVALENT (within +-0.50 pp)** |
| `CONTROL_64k_dct_left_vs_haar_left` | `rotation_control` | -0.059 | [-0.257, +0.137] | -0.106 | -0.011 | **EQUIVALENT (within +-0.50 pp)** |
| `FACTORIAL_full_dct2d_vs_raw` | `descriptive_factorial` | +0.931 | [+0.714, +1.151] | +0.644 | +1.218 | **WIN (> +0.50 pp)** |
| `CONTROL_full_dct2d_vs_haar_left` | `rotation_control` | -0.024 | [-0.117, +0.070] | +0.083 | -0.132 | **EQUIVALENT (within +-0.50 pp)** |
| `EXPLORATORY_64k_spectral_opt_vs_50_50` | `exploratory_dev` | +0.411 | [+0.072, +0.745] | +0.151 | +0.672 | **INCONCLUSIVE** |
| `EXPLORATORY_64k_strided_vs_contiguous` | `exploratory_dev` | +0.555 | [+0.280, +0.825] | -0.298 | +1.409 | **INCONCLUSIVE** |
| `EXPLORATORY_128k_spectral_opt_vs_50_50` | `exploratory_dev` | +0.014 | [-0.128, +0.156] | +0.082 | -0.055 | **EQUIVALENT (within +-0.50 pp)** |
| `EXPLORATORY_128k_strided_vs_contiguous` | `exploratory_dev` | +0.073 | [-0.066, +0.216] | -0.056 | +0.203 | **EQUIVALENT (within +-0.50 pp)** |

## 3. Supplement Table — Cross-Scale Budget Allocation & Minor Selection (64 & 128 KiB)
| Budget | Family | Allocation | Minor Strategy | Mean Cols (392/784) | Raw KiB | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | Dev Pixel AP |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64k` | `v3_dct4` | `equal_50_50` | `contiguous` | 80.0 / 80.0 | 64.0 | 81.49% | 83.89% | **82.69%** | 55.84% |
| `64k` | `v3_dct4` | `fusion_40_60` | `contiguous` | 64.0 / 96.0 | 64.0 | 81.50% | 84.28% | **82.89%** | 55.71% |
| `64k` | `v3_dct4` | `rank_proportional` | `contiguous` | 74.5 / 84.5 | 63.6 | 81.31% | 84.11% | **82.71%** | 55.90% |
| `64k` | `v3_dct4` | `spectral_optimal` | `contiguous` | 0.3 / 159.7 | 64.0 | 81.67% | 84.59% | **83.13%** | 54.33% |
| `64k` | `v3_dct4` | `equal_50_50` | `strided` | 80.0 / 80.0 | 64.0 | 81.19% | 85.32% | **83.26%** | 54.95% |
| `64k` | `bplus_int8` | `equal_50_50` | `contiguous` | 40.0 / 40.0 | 63.8 | 80.59% | 82.58% | **81.59%** | 55.98% |
| `64k` | `bplus_int8` | `equal_50_50` | `strided` | 40.0 / 40.0 | 63.8 | 80.71% | 83.97% | **82.34%** | 54.60% |
| `128k` | `v3_dct4` | `equal_50_50` | `contiguous` | 160.8 / 163.5 | 126.0 | 81.62% | 85.51% | **83.56%** | 55.58% |
| `128k` | `v3_dct4` | `fusion_40_60` | `contiguous` | 134.6 / 192.4 | 127.0 | 81.74% | 85.85% | **83.80%** | 55.79% |
| `128k` | `v3_dct4` | `rank_proportional` | `contiguous` | 153.0 / 173.8 | 126.9 | 81.66% | 85.56% | **83.61%** | 55.66% |
| `128k` | `v3_dct4` | `spectral_optimal` | `contiguous` | 112.7 / 214.3 | 127.0 | 81.71% | 85.46% | **83.58%** | 55.76% |
| `128k` | `v3_dct4` | `equal_50_50` | `strided` | 160.8 / 163.5 | 126.0 | 81.56% | 85.71% | **83.64%** | 55.68% |
| `128k` | `bplus_int8` | `equal_50_50` | `contiguous` | 82.0 / 82.0 | 127.0 | 81.73% | 84.97% | **83.35%** | 56.56% |
| `128k` | `bplus_int8` | `equal_50_50` | `strided` | 82.0 / 82.0 | 127.0 | 81.47% | 85.71% | **83.59%** | 55.44% |
