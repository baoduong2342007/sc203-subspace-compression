# STAGE 1 & STAGE 2 — SCIENTIFIC CHECKPOINT REPORT (Dev: MVTec AD 15 + VisA 12)

## 1. H1 & H4 Full-Rank Codec Shootout (tau=0.99, Same Features blocks 5..8)
| Variant | Raw KiB (MVTec / VisA) | Basis KiB Max | sin(theta_max) | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1714.5 / 1687.2 | 1882.5 | 0.0003 | 61.28% | 86.30% | **73.79%** |
| `top_int8_full` | 861.4 / 847.6 | 941.2 | 0.0148 | 61.27% | 86.30% | **73.79%** |
| `adaptive_int8_full` | 300.9 / 314.6 | 372.8 | 0.0526 | 61.26% | 86.30% | **73.78%** |
| `adaptive_int4_raw_full` | 152.7 / 159.6 | 186.4 | 0.4734 | 59.87% | 84.50% | **72.18%** |
| `adaptive_int4_dct_full` | 152.7 / 159.6 | 186.4 | 0.1983 | 60.85% | 85.72% | **73.28%** |

- **H1 Raw Byte Reduction (`adaptive-INT8` vs `top-INT8`):** `64.10%` (Gate >= 10%: **PASS**)
- **H4 Raw Byte Reduction (`v3 DCT-INT4` vs `top-FP16` / `top-INT8`):** `90.85%` vs FP16 | `81.79%` vs `top-INT8`

## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin +-0.50 pp)
| Comparison | Dev Delta (pp) | 95% CI (pp) | MVTec Delta | VisA Delta | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `H1_adaptive_int8_vs_top_int8_full` | -0.002 | [-0.015, +0.009] | -0.008 | +0.003 | **EQUIVALENT (within +-0.50 pp)** |
| `H1_adaptive_int8_vs_top_fp16_full` | -0.008 | [-0.017, +0.001] | -0.014 | -0.001 | **EQUIVALENT (within +-0.50 pp)** |
| `H4_dct_int4_vs_top_fp16_full` | -0.439 | [-0.579, -0.215] | -0.395 | -0.483 | **INCONCLUSIVE** |
| `H4_dct_int4_vs_raw_int4_full` | +1.006 | [+0.661, +1.278] | +0.911 | +1.102 | **WIN (> +0.50 pp)** |
| `H4_dct_int4_vs_adaptive_int8_full` | -0.431 | [-0.571, -0.208] | -0.381 | -0.482 | **INCONCLUSIVE** |
| `H2_256k_adaptive_int8_vs_top_int8` | +0.976 | [+0.563, +1.291] | +1.175 | +0.777 | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_top_int8` | +2.416 | [+2.008, +2.781] | +2.006 | +2.826 | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_raw_int4` | +1.458 | [+1.053, +1.789] | +1.140 | +1.776 | **WIN (> +0.50 pp)** |
| `H4_256k_dct_int4_vs_top_int8` | +0.585 | [+0.281, +0.830] | +0.622 | +0.547 | **INCONCLUSIVE** |
| `H2_64k_adaptive_int8_vs_top_int8` | +4.533 | [+3.671, +5.283] | +4.553 | +4.514 | **WIN (> +0.50 pp)** |
| `H2_512k_adaptive_int8_vs_top_int8` | +0.198 | [-0.057, +0.388] | +0.434 | -0.038 | **EQUIVALENT (within +-0.50 pp)** |

## 3. Stage 2 Full Ablation M5 on v3 (2D-DCT-INT4 + QR)
| M5 Variant | Blocks | Raw KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro | Dev I-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M5_core_raw_nocal_noctx_blur` | `5..8` | 156.1 | 60.85% | 85.72% | **73.28%** | 97.37% |
| `M5_core_raw_nocal_noctx_noblur` | `5..8` | 156.1 | 60.51% | 85.65% | **73.08%** | 97.37% |
| `M5_alpha0.0_ctx0` | `5..8` | 156.2 | 60.88% | 85.66% | **73.27%** | 97.32% |
| `M5_alpha0.0_ctx1` | `5..8` | 288.8 | 61.25% | 86.30% | **73.77%** | 97.64% |
| `M5_alpha0.16_ctx0` | `5..8` | 157.8 | 60.90% | 85.41% | **73.16%** | 97.25% |
| `M5_alpha0.16_ctx1` | `5..8` | 291.9 | 61.22% | 86.00% | **73.61%** | 97.51% |
| `M5_core_global_deep` | `5..8` | 180.4 | 60.85% | 85.72% | **73.28%** | 97.47% |
| `M5_core_global_deep_early` | `5..8` | 198.6 | 60.85% | 85.72% | **73.28%** | 97.65% |
| `M5_blocks5to9_core` | `5..9` | 169.7 | 62.25% | 86.83% | **74.54%** | 97.83% |
| `M5_blocks5to9_alpha0.0_ctx0` | `5..9` | 169.8 | 62.24% | 86.69% | **74.46%** | 97.71% |
