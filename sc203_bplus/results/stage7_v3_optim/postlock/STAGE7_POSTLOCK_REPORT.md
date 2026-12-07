# STAGE 7 — Post-Lock Re-Evaluation Report (NOT BLIND)

> **Protocol Label:** `POST_LOCK_RE_EVALUATION_NOT_BLIND`. MPDD, MVTec LOCO, and MVTec AD 2 `test_public` were opened in Stage 4.
- **Frozen Manifest SHA-256:** `2245729ee2a5370d88f9d8d5dd1b5fa98a7ba6f5e42e0984c8a91ddf1de68526`
- **Evaluated Arm:** `S2` (vs `C0` and `top_fp16_full`)

## Dataset Summary (Equal-Category Mean)
| Dataset | Subset | Budget | Arm | Raw KiB Mean (Max) | AUPRO@5 | Pixel AP | I-AUROC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `mpdd` | `all` | `full` | `S2` | 144.96 (153.31) | **87.64%** | 50.93% | 91.66% |
| `mpdd` | `all` | `128k` | `S2` | 126.67 (127.30) | **87.81%** | 50.74% | 91.72% |
| `mpdd` | `all` | `64k` | `S2` | 63.97 (63.97) | **87.47%** | 49.31% | 91.91% |
| `mpdd` | `all` | `full` | `C0` | 144.96 (153.31) | **87.04%** | 50.94% | 91.46% |
| `mpdd` | `all` | `128k` | `C0` | 126.67 (127.30) | **87.00%** | 50.52% | 91.55% |
| `mpdd` | `all` | `64k` | `C0` | 63.97 (63.97) | **86.00%** | 48.08% | 90.83% |
| `mpdd` | `all` | `full` | `top_fp16_full` | 1745.29 (1821.54) | **87.88%** | 51.17% | 91.85% |
| `mvtec_loco` | `all` | `full` | `S2` | 147.36 (186.11) | **42.08%** | 27.13% | 74.53% |
| `mvtec_loco` | `structural` | `full` | `S2` | 147.36 (186.11) | **78.14%** | 45.46% | 88.67% |
| `mvtec_loco` | `logical` | `full` | `S2` | 147.36 (186.11) | **28.24%** | 29.08% | 63.67% |
| `mvtec_loco` | `all` | `128k` | `S2` | 123.83 (127.30) | **42.32%** | 27.45% | 74.89% |
| `mvtec_loco` | `structural` | `128k` | `S2` | 123.83 (127.30) | **78.46%** | 45.83% | 88.95% |
| `mvtec_loco` | `logical` | `128k` | `S2` | 123.83 (127.30) | **28.52%** | 29.45% | 64.09% |
| `mvtec_loco` | `all` | `64k` | `S2` | 63.97 (63.97) | **42.28%** | 27.94% | 75.99% |
| `mvtec_loco` | `structural` | `64k` | `S2` | 63.97 (63.97) | **78.29%** | 46.17% | 89.18% |
| `mvtec_loco` | `logical` | `64k` | `S2` | 63.97 (63.97) | **28.74%** | 29.99% | 65.92% |
| `mvtec_loco` | `all` | `full` | `C0` | 147.36 (186.11) | **42.11%** | 25.97% | 74.75% |
| `mvtec_loco` | `structural` | `full` | `C0` | 147.36 (186.11) | **76.99%** | 44.35% | 88.72% |
| `mvtec_loco` | `logical` | `full` | `C0` | 147.36 (186.11) | **28.54%** | 27.80% | 63.98% |
| `mvtec_loco` | `all` | `128k` | `C0` | 123.83 (127.30) | **42.18%** | 26.24% | 74.93% |
| `mvtec_loco` | `structural` | `128k` | `C0` | 123.83 (127.30) | **77.51%** | 44.63% | 89.17% |
| `mvtec_loco` | `logical` | `128k` | `C0` | 123.83 (127.30) | **28.47%** | 28.11% | 63.90% |
| `mvtec_loco` | `all` | `64k` | `C0` | 63.97 (63.97) | **42.05%** | 25.82% | 76.17% |
| `mvtec_loco` | `structural` | `64k` | `C0` | 63.97 (63.97) | **76.76%** | 43.92% | 88.75% |
| `mvtec_loco` | `logical` | `64k` | `C0` | 63.97 (63.97) | **28.77%** | 27.65% | 66.55% |
| `mvtec_loco` | `all` | `full` | `top_fp16_full` | 1735.74 (1875.54) | **42.20%** | 27.31% | 74.78% |
| `mvtec_loco` | `structural` | `full` | `top_fp16_full` | 1735.74 (1875.54) | **78.39%** | 45.74% | 88.77% |
| `mvtec_loco` | `logical` | `full` | `top_fp16_full` | 1735.74 (1875.54) | **28.34%** | 29.27% | 64.03% |
| `mvtec_ad2` | `test_public` | `full` | `S2` | 140.31 (170.65) | **42.90%** | 24.91% | 69.88% |
| `mvtec_ad2` | `test_public` | `128k` | `S2` | 124.99 (127.30) | **42.34%** | 25.19% | 69.64% |
| `mvtec_ad2` | `test_public` | `64k` | `S2` | 63.97 (63.97) | **40.13%** | 26.99% | 70.54% |
| `mvtec_ad2` | `test_public` | `full` | `C0` | 140.31 (170.65) | **42.61%** | 24.58% | 69.99% |
| `mvtec_ad2` | `test_public` | `128k` | `C0` | 124.99 (127.30) | **42.58%** | 24.99% | 69.20% |
| `mvtec_ad2` | `test_public` | `64k` | `C0` | 63.97 (63.97) | **39.05%** | 26.68% | 69.88% |
| `mvtec_ad2` | `test_public` | `full` | `top_fp16_full` | 1763.79 (1839.54) | **42.94%** | 24.96% | 70.07% |

## Post-Lock Paired Bootstrap Summary
| Dataset | Subset | Contrast | Boot Mean (pp) | 95% CI (pp) | Finite Reps |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `mpdd` | `all` | `POSTLOCK_full_S2_vs_C0` | +0.589 | [+0.351, +0.837] | 10000 |
| `mpdd` | `all` | `POSTLOCK_128k_S2_vs_C0` | +0.808 | [+0.534, +1.094] | 10000 |
| `mpdd` | `all` | `POSTLOCK_64k_S2_vs_C0` | +1.466 | [+1.068, +1.879] | 10000 |
| `mpdd` | `all` | `POSTLOCK_full_S2_vs_top_fp16_full` | -0.254 | [-0.320, -0.190] | 10000 |
| `mvtec_loco` | `all` | `POSTLOCK_full_S2_vs_C0` | -0.018 | [-0.288, +0.263] | 10000 |
| `mvtec_loco` | `all` | `POSTLOCK_128k_S2_vs_C0` | +0.145 | [-0.162, +0.439] | 10000 |
| `mvtec_loco` | `all` | `POSTLOCK_64k_S2_vs_C0` | +0.244 | [-0.175, +0.660] | 10000 |
| `mvtec_loco` | `all` | `POSTLOCK_full_S2_vs_top_fp16_full` | -0.114 | [-0.191, -0.040] | 10000 |
| `mvtec_loco` | `structural` | `POSTLOCK_full_S2_vs_C0` | +1.154 | [+0.822, +1.509] | 10000 |
| `mvtec_loco` | `structural` | `POSTLOCK_128k_S2_vs_C0` | +0.956 | [+0.636, +1.286] | 10000 |
| `mvtec_loco` | `structural` | `POSTLOCK_64k_S2_vs_C0` | +1.544 | [+1.034, +2.050] | 10000 |
| `mvtec_loco` | `structural` | `POSTLOCK_full_S2_vs_top_fp16_full` | -0.246 | [-0.343, -0.153] | 10000 |
| `mvtec_loco` | `logical` | `POSTLOCK_full_S2_vs_C0` | -0.303 | [-0.650, +0.055] | 10000 |
| `mvtec_loco` | `logical` | `POSTLOCK_128k_S2_vs_C0` | +0.059 | [-0.344, +0.456] | 10000 |
| `mvtec_loco` | `logical` | `POSTLOCK_64k_S2_vs_C0` | -0.015 | [-0.543, +0.521] | 10000 |
| `mvtec_loco` | `logical` | `POSTLOCK_full_S2_vs_top_fp16_full` | -0.101 | [-0.199, -0.002] | 10000 |
| `mvtec_ad2` | `test_public` | `POSTLOCK_full_S2_vs_C0` | +0.276 | [+0.028, +0.520] | 10000 |
| `mvtec_ad2` | `test_public` | `POSTLOCK_128k_S2_vs_C0` | -0.241 | [-0.464, -0.029] | 10000 |
| `mvtec_ad2` | `test_public` | `POSTLOCK_64k_S2_vs_C0` | +1.068 | [+0.593, +1.537] | 10000 |
| `mvtec_ad2` | `test_public` | `POSTLOCK_full_S2_vs_top_fp16_full` | -0.041 | [-0.133, +0.050] | 10000 |
