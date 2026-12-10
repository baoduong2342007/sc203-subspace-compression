# STAGE 3 & STAGE 4 — FINAL BLIND & ROBUSTNESS SUMMARY

> [!NOTE]
> **Snapshot Stage 3 & Stage 4 (hậu bản vá `5e811ba`):** Báo cáo này lưu nguyên trạng kết quả Stage 3C (`DINOv2-S/14`) và Stage 4 (`BTAD`, `MPDD`, `MVTec LOCO`, `MVTec AD 2 test_public`). Các kết quả mở rộng cho bản khóa cuối **`S2`** (`Left-DCT + GPTQ INT4`), đối chứng Bảng 8 ngoài (`RP-PCA Tight`, `Coreset-PQ/INT8`, `KolektorSDD2`), điểm server **MVTec AD 2 Private** và kiểm toán `ClassF1` được tổng hợp tại **[`STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md)** và **[`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)**.

## Stage 3C — Secondary Backbone DINOv2-S/14 (Equal-Dataset Macro: 0.5*MVTec + 0.5*VisA)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 443.5 / 482.0 | 27/27 | **81.77%** | 52.85% | 96.36% |
| `top_int8_full` | 224.0 / 243.4 | 27/27 | **81.75%** | 52.84% | 96.36% |
| `adaptive_int8_full` | 69.8 / 89.6 | 0/27 | **81.75%** | 52.85% | 96.36% |
| `adaptive_int4_raw_full` | 36.1 / 46.1 | 0/27 | **80.28%** | 51.24% | 96.31% |
| `adaptive_int4_dct_full` | 36.1 / 46.1 | 0/27 | **81.05%** | 51.94% | 96.24% |
| `top_int8_256k` | 224.0 / 243.4 | 27/27 | **81.75%** | 52.84% | 96.36% |
| `adaptive_int8_256k` | 69.8 / 89.6 | 0/27 | **81.75%** | 52.85% | 96.36% |
| `adaptive_int4_dct_256k` | 36.1 / 46.1 | 0/27 | **81.05%** | 51.94% | 96.24% |
| `top_int8_128k` | 127.3 / 127.3 | 27/27 | **81.71%** | 52.29% | 96.19% |
| `adaptive_int8_128k` | 69.8 / 89.6 | 0/27 | **81.75%** | 52.85% | 96.36% |
| `adaptive_int4_raw_128k` | 36.1 / 46.1 | 0/27 | **80.28%** | 51.24% | 96.31% |
| `adaptive_int4_dct_128k` | 36.1 / 46.1 | 0/27 | **81.05%** | 51.94% | 96.24% |
| `top_int8_64k` | 64.0 / 64.0 | 27/27 | **80.57%** | 50.22% | 95.50% |
| `adaptive_int8_64k` | 62.1 / 64.0 | 0/27 | **81.70%** | 52.88% | 96.35% |
| `adaptive_int4_raw_64k` | 36.1 / 46.1 | 0/27 | **80.28%** | 51.24% | 96.31% |
| `adaptive_int4_dct_64k` | 36.1 / 46.1 | 0/27 | **81.05%** | 51.94% | 96.24% |

## Stage 4A — BTAD Re-Check (3 classes, incl. v1)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_btad` | 449.4 / 449.4 | — | **65.46%** | 71.56% | 97.42% |
| `top_fp16_full` | 1557.5 / 1707.5 | 3/3 | **65.37%** | 73.02% | 97.48% |
| `top_int8_full` | 782.7 / 857.9 | 3/3 | **65.37%** | 73.01% | 97.51% |
| `adaptive_int8_full` | 379.6 / 475.1 | 0/3 | **65.38%** | 73.04% | 97.48% |
| `adaptive_int4_raw_full` | 192.1 / 240.0 | 0/3 | **65.75%** | 71.86% | 97.47% |
| `adaptive_int4_dct_full` | 192.1 / 240.0 | 0/3 | **65.56%** | 72.61% | 97.49% |
| `top_int8_256k` | 254.8 / 254.8 | 3/3 | **65.54%** | 68.58% | 97.53% |
| `adaptive_int8_256k` | 254.8 / 254.8 | 0/3 | **65.21%** | 73.12% | 97.47% |
| `adaptive_int4_dct_256k` | 192.1 / 240.0 | 0/3 | **65.56%** | 72.61% | 97.49% |
| `top_int8_128k` | 127.0 / 127.0 | 3/3 | **66.26%** | 65.67% | 97.71% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/3 | **64.81%** | 72.98% | 97.46% |
| `adaptive_int4_raw_128k` | 127.3 / 127.3 | 0/3 | **65.84%** | 71.48% | 97.08% |
| `adaptive_int4_dct_128k` | 127.3 / 127.3 | 0/3 | **65.56%** | 72.89% | 97.65% |
| `top_int8_64k` | 63.8 / 63.8 | 3/3 | **66.23%** | 62.11% | 97.39% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/3 | **64.96%** | 71.87% | 97.64% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/3 | **61.83%** | 67.06% | 96.40% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/3 | **65.26%** | 72.55% | 97.20% |

## Stage 4B — Blind Holdout MPDD (6 metal classes)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1745.3 / 1821.5 | 6/6 | **87.88%** | 51.17% | 91.85% |
| `top_int8_full` | 876.8 / 915.0 | 6/6 | **87.89%** | 51.21% | 91.84% |
| `adaptive_int8_full` | 285.5 / 302.2 | 0/6 | **87.87%** | 51.12% | 91.85% |
| `adaptive_int4_raw_full` | 145.0 / 153.3 | 0/6 | **84.57%** | 49.15% | 89.96% |
| `adaptive_int4_dct_full` | 145.0 / 153.3 | 0/6 | **87.04%** | 50.94% | 91.46% |
| `top_int8_256k` | 254.8 / 254.8 | 6/6 | **82.49%** | 43.22% | 85.11% |
| `adaptive_int8_256k` | 253.2 / 254.8 | 0/6 | **88.07%** | 51.03% | 92.06% |
| `adaptive_int4_dct_256k` | 145.0 / 153.3 | 0/6 | **87.04%** | 50.94% | 91.46% |
| `top_int8_128k` | 127.0 / 127.0 | 6/6 | **77.70%** | 37.62% | 80.98% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/6 | **87.90%** | 50.29% | 92.00% |
| `adaptive_int4_raw_128k` | 126.7 / 127.3 | 0/6 | **84.44%** | 48.78% | 89.56% |
| `adaptive_int4_dct_128k` | 126.7 / 127.3 | 0/6 | **87.00%** | 50.52% | 91.55% |
| `top_int8_64k` | 63.8 / 63.8 | 6/6 | **71.23%** | 31.35% | 73.75% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/6 | **86.02%** | 45.86% | 91.41% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/6 | **79.18%** | 44.03% | 85.81% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/6 | **86.00%** | 48.08% | 90.83% |

## Stage 4C — Blind Holdout MVTec LOCO AD (All)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1735.7 / 1875.5 | 5/5 | **42.20%** | 27.31% | 74.78% |
| `top_int8_full` | 872.0 / 942.1 | 5/5 | **42.21%** | 27.30% | 74.77% |
| `adaptive_int8_full` | 290.3 / 367.6 | 0/5 | **42.16%** | 27.30% | 74.75% |
| `adaptive_int4_raw_full` | 147.4 / 186.1 | 0/5 | **41.50%** | 23.46% | 73.22% |
| `adaptive_int4_dct_full` | 147.4 / 186.1 | 0/5 | **42.11%** | 25.97% | 74.75% |
| `top_int8_256k` | 254.8 / 254.8 | 5/5 | **40.00%** | 23.72% | 71.70% |
| `adaptive_int8_256k` | 246.5 / 254.8 | 0/5 | **42.31%** | 27.60% | 75.03% |
| `adaptive_int4_dct_256k` | 147.4 / 186.1 | 0/5 | **42.11%** | 25.97% | 74.75% |
| `top_int8_128k` | 127.0 / 127.0 | 5/5 | **37.64%** | 20.82% | 67.38% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/5 | **42.53%** | 28.20% | 76.32% |
| `adaptive_int4_raw_128k` | 123.8 / 127.3 | 0/5 | **41.66%** | 23.09% | 73.10% |
| `adaptive_int4_dct_128k` | 123.8 / 127.3 | 0/5 | **42.18%** | 26.24% | 74.93% |
| `top_int8_64k` | 63.8 / 63.8 | 5/5 | **33.49%** | 17.26% | 63.01% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/5 | **42.51%** | 29.60% | 77.01% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/5 | **35.29%** | 18.14% | 70.60% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/5 | **42.05%** | 25.82% | 76.17% |

## Stage 4C — Blind Holdout MVTec LOCO AD (Structural)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1735.7 / 1875.5 | 5/5 | **78.39%** | 45.74% | 88.77% |
| `top_int8_full` | 872.0 / 942.1 | 5/5 | **78.38%** | 45.71% | 88.74% |
| `adaptive_int8_full` | 290.3 / 367.6 | 0/5 | **78.36%** | 45.71% | 88.73% |
| `adaptive_int4_raw_full` | 147.4 / 186.1 | 0/5 | **75.00%** | 42.55% | 88.05% |
| `adaptive_int4_dct_full` | 147.4 / 186.1 | 0/5 | **76.99%** | 44.35% | 88.72% |
| `top_int8_256k` | 254.8 / 254.8 | 5/5 | **74.91%** | 40.22% | 86.32% |
| `adaptive_int8_256k` | 246.5 / 254.8 | 0/5 | **78.60%** | 45.99% | 88.88% |
| `adaptive_int4_dct_256k` | 147.4 / 186.1 | 0/5 | **76.99%** | 44.35% | 88.72% |
| `top_int8_128k` | 127.0 / 127.0 | 5/5 | **70.88%** | 32.00% | 81.26% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/5 | **78.41%** | 46.43% | 89.17% |
| `adaptive_int4_raw_128k` | 123.8 / 127.3 | 0/5 | **74.55%** | 41.96% | 88.18% |
| `adaptive_int4_dct_128k` | 123.8 / 127.3 | 0/5 | **77.51%** | 44.63% | 89.17% |
| `top_int8_64k` | 63.8 / 63.8 | 5/5 | **64.21%** | 21.70% | 74.71% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/5 | **76.68%** | 45.13% | 89.49% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/5 | **65.33%** | 34.97% | 83.03% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/5 | **76.76%** | 43.92% | 88.75% |

## Stage 4C — Blind Holdout MVTec LOCO AD (Logical)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1735.7 / 1875.5 | 5/5 | **28.34%** | 29.27% | 64.03% |
| `top_int8_full` | 872.0 / 942.1 | 5/5 | **28.36%** | 29.27% | 64.04% |
| `adaptive_int8_full` | 290.3 / 367.6 | 0/5 | **28.31%** | 29.26% | 64.02% |
| `adaptive_int4_raw_full` | 147.4 / 186.1 | 0/5 | **27.98%** | 24.92% | 61.81% |
| `adaptive_int4_dct_full` | 147.4 / 186.1 | 0/5 | **28.54%** | 27.80% | 63.98% |
| `top_int8_256k` | 254.8 / 254.8 | 5/5 | **26.04%** | 25.33% | 60.54% |
| `adaptive_int8_256k` | 246.5 / 254.8 | 0/5 | **28.52%** | 29.63% | 64.40% |
| `adaptive_int4_dct_256k` | 147.4 / 186.1 | 0/5 | **28.54%** | 27.80% | 63.98% |
| `top_int8_128k` | 127.0 / 127.0 | 5/5 | **23.80%** | 22.42% | 56.83% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/5 | **29.14%** | 30.27% | 66.52% |
| `adaptive_int4_raw_128k` | 123.8 / 127.3 | 0/5 | **28.26%** | 24.49% | 61.54% |
| `adaptive_int4_dct_128k` | 123.8 / 127.3 | 0/5 | **28.47%** | 28.11% | 63.90% |
| `top_int8_64k` | 63.8 / 63.8 | 5/5 | **20.12%** | 18.89% | 54.16% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/5 | **29.98%** | 32.02% | 67.53% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/5 | **22.71%** | 19.18% | 61.52% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/5 | **28.77%** | 27.65% | 66.55% |

## Stage 4D — Primary Blind MVTec AD 2 (test_public, 8 classes)
| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1763.8 / 1839.5 | 8/8 | **42.94%** | 24.96% | 70.07% |
| `top_int8_full` | 886.1 / 924.0 | 8/8 | **42.94%** | 24.96% | 70.09% |
| `adaptive_int8_full` | 276.2 / 336.8 | 0/8 | **42.92%** | 24.93% | 70.06% |
| `adaptive_int4_raw_full` | 140.3 / 170.7 | 0/8 | **42.85%** | 23.20% | 70.65% |
| `adaptive_int4_dct_full` | 140.3 / 170.7 | 0/8 | **42.61%** | 24.58% | 69.99% |
| `top_int8_256k` | 254.8 / 254.8 | 8/8 | **45.03%** | 22.58% | 68.78% |
| `adaptive_int8_256k` | 248.9 / 254.8 | 0/8 | **42.50%** | 25.19% | 69.79% |
| `adaptive_int4_dct_256k` | 140.3 / 170.7 | 0/8 | **42.61%** | 24.58% | 69.99% |
| `top_int8_128k` | 127.0 / 127.0 | 8/8 | **44.81%** | 21.30% | 68.66% |
| `adaptive_int8_128k` | 127.0 / 127.0 | 0/8 | **40.27%** | 26.72% | 70.43% |
| `adaptive_int4_raw_128k` | 125.0 / 127.3 | 0/8 | **42.01%** | 23.25% | 70.54% |
| `adaptive_int4_dct_128k` | 125.0 / 127.3 | 0/8 | **42.58%** | 24.99% | 69.20% |
| `top_int8_64k` | 63.8 / 63.8 | 8/8 | **44.93%** | 19.79% | 68.52% |
| `adaptive_int8_64k` | 63.8 / 63.8 | 0/8 | **37.19%** | 26.84% | 68.95% |
| `adaptive_int4_raw_64k` | 64.0 / 64.0 | 0/8 | **36.36%** | 22.62% | 70.08% |
| `adaptive_int4_dct_64k` | 64.0 / 64.0 | 0/8 | **39.05%** | 26.68% | 69.88% |

## Blind Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin +-0.50 pp)
| Dataset | Subset | Contrast | Delta (pp) | 95% CI (pp) | Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `mpdd` | `all` | `H1_adaptive_int8_vs_top_int8_full` | -0.017 | [-0.038, +0.005] | **EQUIVALENT (within +-0.50 pp)** |
| `mpdd` | `all` | `H1_adaptive_int8_vs_top_fp16_full` | -0.014 | [-0.028, -0.000] | **EQUIVALENT (within +-0.50 pp)** |
| `mpdd` | `all` | `H2_256k_adaptive_int8_vs_top_int8` | +5.556 | [+4.792, +6.351] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H2_128k_adaptive_int8_vs_top_int8` | +10.155 | [+8.880, +11.442] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H2_64k_adaptive_int8_vs_top_int8` | +14.785 | [+13.010, +16.590] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H4_full_dct_int4_vs_raw_int4` | +2.462 | [+1.929, +3.024] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H4_full_dct_int4_vs_top_fp16` | -0.842 | [-1.078, -0.612] | **LOSS (< -0.50 pp)** |
| `mpdd` | `all` | `H4_128k_dct_int4_vs_top_int8` | +9.259 | [+8.189, +10.323] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H4_128k_dct_int4_vs_raw_int4` | +2.542 | [+1.844, +3.276] | **WIN (> +0.50 pp)** |
| `mpdd` | `all` | `H4_64k_dct_int4_vs_adaptive_int8` | -0.040 | [-0.888, +0.791] | **INCONCLUSIVE** |
| `mpdd` | `all` | `H4_64k_dct_int4_vs_raw_int4` | +6.775 | [+5.488, +8.109] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `all` | `H1_adaptive_int8_vs_top_int8_full` | -0.045 | [-0.068, -0.022] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `all` | `H1_adaptive_int8_vs_top_fp16_full` | -0.031 | [-0.047, -0.014] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `all` | `H2_256k_adaptive_int8_vs_top_int8` | +2.318 | [+1.508, +3.102] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `all` | `H2_128k_adaptive_int8_vs_top_int8` | +4.877 | [+3.480, +6.175] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `all` | `H2_64k_adaptive_int8_vs_top_int8` | +8.978 | [+6.895, +10.895] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `all` | `H4_full_dct_int4_vs_raw_int4` | +0.615 | [+0.148, +1.088] | **INCONCLUSIVE** |
| `mvtec_loco` | `all` | `H4_full_dct_int4_vs_top_fp16` | -0.095 | [-0.378, +0.189] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `all` | `H4_128k_dct_int4_vs_top_int8` | +4.523 | [+3.620, +5.399] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `all` | `H4_128k_dct_int4_vs_raw_int4` | +0.526 | [-0.010, +1.066] | **INCONCLUSIVE** |
| `mvtec_loco` | `all` | `H4_64k_dct_int4_vs_adaptive_int8` | -0.455 | [-1.354, +0.541] | **INCONCLUSIVE** |
| `mvtec_loco` | `all` | `H4_64k_dct_int4_vs_raw_int4` | +6.745 | [+5.421, +8.051] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H1_adaptive_int8_vs_top_int8_full` | -0.014 | [-0.039, +0.010] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `structural` | `H1_adaptive_int8_vs_top_fp16_full` | -0.027 | [-0.043, -0.011] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `structural` | `H2_256k_adaptive_int8_vs_top_int8` | +3.690 | [+2.963, +4.473] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H2_128k_adaptive_int8_vs_top_int8` | +7.508 | [+6.448, +8.599] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H2_64k_adaptive_int8_vs_top_int8` | +12.436 | [+10.846, +14.075] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H4_full_dct_int4_vs_raw_int4` | +1.999 | [+1.432, +2.582] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H4_full_dct_int4_vs_top_fp16` | -1.395 | [-1.724, -1.073] | **LOSS (< -0.50 pp)** |
| `mvtec_loco` | `structural` | `H4_128k_dct_int4_vs_top_int8` | +6.613 | [+5.649, +7.596] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H4_128k_dct_int4_vs_raw_int4` | +2.965 | [+2.266, +3.657] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `structural` | `H4_64k_dct_int4_vs_adaptive_int8` | +0.069 | [-0.753, +0.919] | **INCONCLUSIVE** |
| `mvtec_loco` | `structural` | `H4_64k_dct_int4_vs_raw_int4` | +11.423 | [+9.976, +12.904] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `logical` | `H1_adaptive_int8_vs_top_int8_full` | -0.051 | [-0.081, -0.022] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `logical` | `H1_adaptive_int8_vs_top_fp16_full` | -0.027 | [-0.048, -0.006] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco` | `logical` | `H2_256k_adaptive_int8_vs_top_int8` | +2.502 | [+1.427, +3.573] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `logical` | `H2_128k_adaptive_int8_vs_top_int8` | +5.360 | [+3.673, +7.042] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `logical` | `H2_64k_adaptive_int8_vs_top_int8` | +9.859 | [+7.650, +12.104] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `logical` | `H4_full_dct_int4_vs_raw_int4` | +0.576 | [-0.013, +1.183] | **INCONCLUSIVE** |
| `mvtec_loco` | `logical` | `H4_full_dct_int4_vs_top_fp16` | +0.198 | [-0.178, +0.560] | **INCONCLUSIVE** |
| `mvtec_loco` | `logical` | `H4_128k_dct_int4_vs_top_int8` | +4.670 | [+3.512, +5.825] | **WIN (> +0.50 pp)** |
| `mvtec_loco` | `logical` | `H4_128k_dct_int4_vs_raw_int4` | +0.219 | [-0.477, +0.925] | **INCONCLUSIVE** |
| `mvtec_loco` | `logical` | `H4_64k_dct_int4_vs_adaptive_int8` | -1.215 | [-2.187, -0.228] | **INCONCLUSIVE** |
| `mvtec_loco` | `logical` | `H4_64k_dct_int4_vs_raw_int4` | +6.070 | [+4.338, +7.818] | **WIN (> +0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H1_adaptive_int8_vs_top_int8_full` | -0.026 | [-0.052, -0.001] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H1_adaptive_int8_vs_top_fp16_full` | -0.025 | [-0.051, -0.000] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H2_256k_adaptive_int8_vs_top_int8` | -2.503 | [-3.117, -1.905] | **LOSS (< -0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H2_128k_adaptive_int8_vs_top_int8` | -4.497 | [-5.406, -3.597] | **LOSS (< -0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H2_64k_adaptive_int8_vs_top_int8` | -7.706 | [-9.219, -6.240] | **LOSS (< -0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H4_full_dct_int4_vs_raw_int4` | -0.226 | [-0.652, +0.191] | **INCONCLUSIVE** |
| `mvtec_ad2` | `test_public` | `H4_full_dct_int4_vs_top_fp16` | -0.318 | [-0.578, -0.063] | **INCONCLUSIVE** |
| `mvtec_ad2` | `test_public` | `H4_128k_dct_int4_vs_top_int8` | -2.222 | [-2.952, -1.504] | **LOSS (< -0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H4_128k_dct_int4_vs_raw_int4` | +0.561 | [+0.073, +1.044] | **INCONCLUSIVE** |
| `mvtec_ad2` | `test_public` | `H4_64k_dct_int4_vs_adaptive_int8` | +1.860 | [+1.133, +2.585] | **WIN (> +0.50 pp)** |
| `mvtec_ad2` | `test_public` | `H4_64k_dct_int4_vs_raw_int4` | +2.669 | [+1.778, +3.585] | **WIN (> +0.50 pp)** |

