# STAGE 1 & STAGE 2 — SCIENTIFIC CHECKPOINT REPORT (Dev: MVTec AD 15 + VisA 12)

## 1. H1 & H4 Full-Rank Codec Shootout (tau=0.99, Same Features blocks 5..8)
| Variant | Raw KiB (MVTec / VisA) | Basis KiB Max | sin(theta_max) | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1714.5 / 1687.2 | 1882.5 | 0.0003 | 81.83% | 86.30% | **84.07%** |
| `top_int8_full` | 861.4 / 847.6 | 941.2 | 0.0148 | 81.83% | 86.30% | **84.06%** |
| `adaptive_int8_full` | 300.9 / 314.6 | 372.8 | 0.0526 | 81.82% | 86.30% | **84.06%** |
| `adaptive_int4_raw_full` | 152.7 / 159.6 | 186.4 | 0.4734 | 80.96% | 84.50% | **82.73%** |
| `adaptive_int4_dct_full` | 152.7 / 159.6 | 186.4 | 0.1983 | 81.60% | 85.72% | **83.66%** |

- **H1 Raw Byte Reduction (`adaptive-INT8` vs `top-INT8`):** `64.10%` (Gate >= 10%: **PASS**)
- **H4 Raw Byte Reduction (`v3 DCT-INT4` vs `top-FP16` / `top-INT8`):** `90.85%` vs FP16 | `81.79%` vs `top-INT8`

## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin +-0.50 pp)
| Comparison | Dev Delta (pp) | 95% CI (pp) | MVTec Delta | VisA Delta | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `H1_adaptive_int8_vs_top_int8_full` | -0.001 | [-0.009, +0.007] | -0.004 | +0.002 | **EQUIVALENT (within +-0.50 pp)** |
| `H1_adaptive_int8_vs_top_fp16_full` | -0.004 | [-0.009, +0.001] | -0.007 | -0.001 | **EQUIVALENT (within +-0.50 pp)** |
| `H4_dct_int4_vs_top_fp16_full` | -0.413 | [-0.501, -0.328] | -0.236 | -0.590 | **INCONCLUSIVE** |
| `H4_dct_int4_vs_raw_int4_full` | +0.931 | [+0.714, +1.151] | +0.644 | +1.218 | **WIN (> +0.50 pp)** |
| `H4_dct_int4_vs_adaptive_int8_full` | -0.409 | [-0.496, -0.324] | -0.229 | -0.589 | **EQUIVALENT (within +-0.50 pp)** |
| `H2_256k_adaptive_int8_vs_top_int8` | +0.836 | [+0.611, +1.062] | +0.728 | +0.943 | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_top_int8` | +2.212 | [+1.891, +2.531] | +1.487 | +2.937 | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_raw_int4` | +1.391 | [+1.125, +1.664] | +0.871 | +1.912 | **WIN (> +0.50 pp)** |
| `H4_256k_dct_int4_vs_top_int8` | +0.558 | [+0.361, +0.751] | +0.534 | +0.582 | **INCONCLUSIVE** |
| `H2_64k_adaptive_int8_vs_top_int8` | +3.889 | [+3.211, +4.564] | +2.871 | +4.908 | **WIN (> +0.50 pp)** |
| `H2_512k_adaptive_int8_vs_top_int8` | +0.248 | [+0.117, +0.382] | +0.446 | +0.050 | **EQUIVALENT (within +-0.50 pp)** |

## 3. Stage 2 Full Ablation M5 on v3 (2D-DCT-INT4 + QR)
| M5 Variant | Blocks | Raw KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro | Dev I-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M5_core_raw_nocal_noctx_blur` | `5..8` | 156.1 | 81.60% | 85.72% | **83.66%** | 97.37% |
| `M5_core_raw_nocal_noctx_noblur` | `5..8` | 156.1 | 81.60% | 85.65% | **83.63%** | 97.37% |
| `M5_alpha0.0_ctx0` | `5..8` | 156.2 | 81.86% | 85.66% | **83.76%** | 97.32% |
| `M5_alpha0.0_ctx1` | `5..8` | 288.8 | 82.30% | 86.30% | **84.30%** | 97.64% |
| `M5_alpha0.16_ctx0` | `5..8` | 157.8 | 81.82% | 85.41% | **83.62%** | 97.25% |
| `M5_alpha0.16_ctx1` | `5..8` | 291.9 | 82.22% | 86.00% | **84.11%** | 97.51% |
| `M5_core_global_deep` | `5..8` | 180.4 | 81.60% | 85.72% | **83.66%** | 97.47% |
| `M5_core_global_deep_early` | `5..8` | 198.6 | 81.60% | 85.72% | **83.66%** | 97.65% |
| `M5_blocks5to9_core` | `5..9` | 169.7 | 82.21% | 86.83% | **84.52%** | 97.83% |
| `M5_blocks5to9_alpha0.0_ctx0` | `5..9` | 169.8 | 82.46% | 86.69% | **84.57%** | 97.71% |
