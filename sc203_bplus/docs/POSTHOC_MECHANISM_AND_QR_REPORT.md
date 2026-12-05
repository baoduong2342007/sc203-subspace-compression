# STAGE 5 (POST-HOC) — AD 2 MECHANISM AUDIT, LOAD-TIME QR ABLATION & FIDELITY CIs

## 1. Post-Hoc Compression Fidelity Paired Bootstrap CIs (vs Uncompressed `top_fp16_full`)
| Dataset | Contrast | Delta Mean (pp) | 95% CI (pp) | Verdict (±0.50 pp) |
| :--- | :--- | :---: | :---: | :---: |
| `dev_mvtec_visa` | `posthoc_dev_Bplus256_vs_FP16full` | -0.029 | [-0.103, +0.042] | **EQUIVALENT (within +-0.50 pp)** |
| `dev_mvtec_visa` | `posthoc_dev_top8_256_vs_FP16full` | -1.176 | [-1.404, -0.953] | **LOSS (< -0.50 pp)** |
| `mpdd__all` | `posthoc_Bplus256_vs_FP16full` | +0.185 | [+0.039, +0.331] | **EQUIVALENT (within +-0.50 pp)** |
| `mpdd__all` | `posthoc_top8_256_vs_FP16full` | -5.372 | [-6.077, -4.676] | **LOSS (< -0.50 pp)** |
| `mpdd__all` | `posthoc_DCT4full_vs_FP16full` | -0.842 | [-1.078, -0.612] | **LOSS (< -0.50 pp)** |
| `mvtec_loco__all` | `posthoc_Bplus256_vs_FP16full` | +0.118 | [+0.008, +0.231] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco__all` | `posthoc_top8_256_vs_FP16full` | -2.200 | [-2.945, -1.419] | **LOSS (< -0.50 pp)** |
| `mvtec_loco__all` | `posthoc_DCT4full_vs_FP16full` | -0.095 | [-0.378, +0.189] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco__structural` | `posthoc_Bplus256_vs_FP16full` | +0.217 | [+0.094, +0.336] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco__structural` | `posthoc_top8_256_vs_FP16full` | -3.473 | [-4.238, -2.752] | **LOSS (< -0.50 pp)** |
| `mvtec_loco__structural` | `posthoc_DCT4full_vs_FP16full` | -1.395 | [-1.724, -1.073] | **LOSS (< -0.50 pp)** |
| `mvtec_loco__logical` | `posthoc_Bplus256_vs_FP16full` | +0.186 | [+0.037, +0.333] | **EQUIVALENT (within +-0.50 pp)** |
| `mvtec_loco__logical` | `posthoc_top8_256_vs_FP16full` | -2.316 | [-3.340, -1.292] | **LOSS (< -0.50 pp)** |
| `mvtec_loco__logical` | `posthoc_DCT4full_vs_FP16full` | +0.198 | [-0.178, +0.560] | **INCONCLUSIVE** |
| `mvtec_ad2__test_public` | `posthoc_Bplus256_vs_FP16full` | -0.427 | [-0.557, -0.300] | **INCONCLUSIVE** |
| `mvtec_ad2__test_public` | `posthoc_top8_256_vs_FP16full` | +2.076 | [+1.535, +2.631] | **WIN (> +0.50 pp)** |
| `mvtec_ad2__test_public` | `posthoc_DCT4full_vs_FP16full` | -0.318 | [-0.578, -0.063] | **INCONCLUSIVE** |

## 2. MVTec AD 2 `test_public` Exact 3-Quantity Mechanism Decomposition (Fused 0.4/0.6, 8 classes)
| Variant | AUPRO@5 (All) | Small (<0.2%) | Med (0.2–1%) | Large (>=1%) | IntPixRec@5 | Recall@5%FPR | Pixel AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp32_s0_full` | **42.94%** | 43.08% | 65.34% | 57.00% | **46.34%** | 57.47% | **24.96%** |
| `fp32_sT_top256` | **45.03%** | 45.19% | 66.40% | 56.36% | **46.59%** | 60.03% | **22.58%** |
| `fp32_sM_minor256` | **42.52%** | 42.40% | 64.69% | 57.27% | **46.42%** | 57.68% | **25.22%** |
| `real_top_int8_256k` | **45.03%** | 45.18% | 66.40% | 56.36% | **46.59%** | 60.08% | **22.58%** |
| `real_adaptive_int8_256k` | **42.50%** | 42.38% | 64.73% | 57.24% | **46.39%** | 57.63% | **25.19%** |
| `real_adaptive_int8_full` | **42.92%** | 43.06% | 65.38% | 56.96% | **46.31%** | 57.42% | **24.93%** |
| `real_adaptive_int4_dct_full` | **42.61%** | 42.87% | 66.07% | 56.07% | **45.74%** | 56.90% | **24.58%** |

## 3. Load-Time QR Ablation (`use_qr=True` vs `use_qr=False`)
| Dataset | Side / Codec | Budget | `use_qr` | Orthonorm Err | `sin(theta_max)` | AUPRO@5 | Pixel AP | I-AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mvtec_ad2` | `top_int8` | `full` | `1` | 0.0000 | 0.0152 | **42.94%** | 24.96% | 70.09% |
| `mvtec_ad2` | `top_int8` | `full` | `0` | 0.2617 | 0.0152 | **42.93%** | 24.96% | 70.08% |
| `mvtec_ad2` | `top_int8` | `256k` | `1` | 0.0000 | 0.0234 | **45.03%** | 22.58% | 68.78% |
| `mvtec_ad2` | `top_int8` | `256k` | `0` | 0.0824 | 0.0234 | **45.03%** | 22.58% | 68.78% |
| `mvtec_ad2` | `top_int8` | `64k` | `1` | 0.0000 | 0.0254 | **44.93%** | 19.79% | 68.52% |
| `mvtec_ad2` | `top_int8` | `64k` | `0` | 0.0259 | 0.0254 | **44.93%** | 19.79% | 68.52% |
| `mvtec_ad2` | `adaptive_int8` | `full` | `1` | 0.0000 | 0.0542 | **42.92%** | 24.93% | 70.06% |
| `mvtec_ad2` | `adaptive_int8` | `full` | `0` | 0.1474 | 0.0542 | **42.92%** | 24.93% | 70.05% |
| `mvtec_ad2` | `adaptive_int8` | `256k` | `1` | 0.0000 | 0.0548 | **42.50%** | 25.19% | 69.79% |
| `mvtec_ad2` | `adaptive_int8` | `256k` | `0` | 0.1337 | 0.0548 | **42.50%** | 25.19% | 69.79% |
| `mvtec_ad2` | `adaptive_int8` | `64k` | `1` | 0.0000 | 0.0595 | **37.19%** | 26.84% | 68.95% |
| `mvtec_ad2` | `adaptive_int8` | `64k` | `0` | 0.0584 | 0.0595 | **37.18%** | 26.84% | 68.94% |
| `mvtec_ad2` | `adaptive_int4_raw` | `full` | `1` | 0.0000 | 0.4765 | **42.85%** | 23.20% | 70.65% |
| `mvtec_ad2` | `adaptive_int4_raw` | `full` | `0` | 2.2048 | 0.4765 | **42.73%** | 23.64% | 70.68% |
| `mvtec_ad2` | `adaptive_int4_raw` | `256k` | `1` | 0.0000 | 0.4765 | **42.85%** | 23.20% | 70.65% |
| `mvtec_ad2` | `adaptive_int4_raw` | `256k` | `0` | 2.2048 | 0.4765 | **42.73%** | 23.64% | 70.68% |
| `mvtec_ad2` | `adaptive_int4_raw` | `64k` | `1` | 0.0000 | 0.5034 | **36.36%** | 22.62% | 70.08% |
| `mvtec_ad2` | `adaptive_int4_raw` | `64k` | `0` | 1.3944 | 0.5034 | **36.90%** | 23.40% | 70.79% |
| `mvtec_ad2` | `adaptive_int4_dct` | `full` | `1` | 0.0000 | 0.1971 | **42.61%** | 24.58% | 69.99% |
| `mvtec_ad2` | `adaptive_int4_dct` | `full` | `0` | 1.4263 | 0.1971 | **42.62%** | 24.61% | 70.00% |
| `mvtec_ad2` | `adaptive_int4_dct` | `256k` | `1` | 0.0000 | 0.1971 | **42.61%** | 24.58% | 69.99% |
| `mvtec_ad2` | `adaptive_int4_dct` | `256k` | `0` | 1.4263 | 0.1971 | **42.62%** | 24.61% | 70.00% |
| `mvtec_ad2` | `adaptive_int4_dct` | `64k` | `1` | 0.0000 | 0.1901 | **39.05%** | 26.68% | 69.88% |
| `mvtec_ad2` | `adaptive_int4_dct` | `64k` | `0` | 0.6061 | 0.1901 | **39.01%** | 26.69% | 69.86% |

