# Table 3a — 64 KiB ablation & few-shot sensitivity

| Group | Variant | Budget | Raw KiB (unw27) | Macro @5 | Δ vs S2@64k | MVTec @5 | VisA @5 | I-AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | FP32 minor, same cols | 64k | 486.0 | 83.35 | +0.18 | 81.78 | 84.93 | 97.41 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | SC203 S2 (GPTQ INT4) | 64k | 64.0 | 83.17 | +0.00 | 81.57 | 84.77 | 97.35 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | S1 clip INT4 | 64k | 64.0 | 82.90 | -0.27 | 81.43 | 84.38 | 97.41 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | C1 left-DCT INT4 | 64k | 64.0 | 82.62 | -0.56 | 81.30 | 83.93 | 97.39 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | SC203 v3 C0 (2D-DCT INT4) | 64k | 64.0 | 82.69 | -0.48 | 81.49 | 83.89 | 97.54 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | Haar-left INT4 | 64k | 64.0 | 82.68 | -0.49 | 81.41 | 83.96 | 97.48 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | SC203 B+ (INT8) | 64k | 63.8 | 81.59 | -1.59 | 80.59 | 82.58 | 97.01 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | Raw INT4 (minor) | 64k | 64.0 | 77.25 | -5.92 | 77.48 | 77.02 | 95.62 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | Top INT8 | 64k | 63.8 | 77.75 | -5.42 | 77.75 | 77.74 | 93.13 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | Eigen-weighted minor | 64k | 63.7 | 83.26 | +0.09 | 81.70 | 84.82 | 97.34 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | S2 784-only | 64k | 63.5 | 83.78 | +0.60 | 82.18 | 85.37 | 97.11 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | S2 392-only | 64k | 62.5 | 79.32 | -3.86 | 78.10 | 80.53 | 97.17 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | Top + S2 (fair top) | 64k | 64.0 | 80.86 | -2.31 | 79.83 | 81.90 | 95.40 |
| A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison) | k-means kNN (INT8) | 64k | 63.4 | 75.55 | -7.62 | 76.27 | 74.83 | 93.15 |
| B. Other sizes (no Δ: different byte budget) | Top FP16 (reference) | full | 1702.4 | 84.07 | — | 81.83 | 86.30 | 97.43 |
| B. Other sizes (no Δ: different byte budget) | B+ strided minor | 128k | 127.0 | 83.59 | — | 81.47 | 85.71 | 97.33 |
| B. Other sizes (no Δ: different byte budget) | Diagonal Gaussian | fixed | 6.3 | 31.45 | — | 33.65 | 29.25 | 56.47 |
| B. Other sizes (no Δ: different byte budget) | Mean-only ||x-mu||^2 | fixed | 3.2 | 36.81 | — | 37.77 | 35.85 | 58.10 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=16 | full | 333.4 | 83.07 | — | 81.28 | 84.86 | 96.29 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=64 | full | 312.9 | 83.76 | — | 81.75 | 85.76 | 97.11 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=128 | full | 309.3 | 83.95 | — | 81.80 | 86.09 | 97.24 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=16 | 256k | 254.0 | 82.86 | — | 81.25 | 84.48 | 96.28 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=128 | 256k | 251.7 | 83.78 | — | 81.77 | 85.78 | 97.28 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | Top INT8 N_build=16 | 256k | 254.8 | 82.51 | — | 80.64 | 84.37 | 95.70 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | Top INT8 N_build=128 | 256k | 254.8 | 83.04 | — | 81.01 | 85.06 | 96.24 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=16 | 64k | 63.8 | 80.74 | — | 80.38 | 81.09 | 96.01 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 B+ (INT8) N_build=128 | 64k | 63.8 | 81.53 | — | 80.63 | 82.43 | 96.93 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 v3 C0 (2D-DCT INT4) N_build=16 | 64k | 64.0 | 81.79 | — | 81.03 | 82.55 | 96.31 |
| C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ) | SC203 v3 C0 (2D-DCT INT4) N_build=128 | 64k | 64.0 | 82.56 | — | 81.36 | 83.75 | 97.22 |

- Only group A rows share the 64 KiB cap; Δ is shown only for them. Groups B/C sit at other sizes and are context, not head-to-head.
- Group C: Stage-3 N_build study, each value is the mean of 3 seeds per class, then equal-macro. Byte columns: unw27 mean.
