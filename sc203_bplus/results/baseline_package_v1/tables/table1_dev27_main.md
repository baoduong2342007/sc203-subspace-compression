# Table 1 — Dev-27 main benchmark

| Group | Method | Budget | Raw KiB (unw27) | Zip KiB | Zstd KiB | ms/img | MVTec @5 | VisA @5 | Macro @5 | Δ vs FP16 [img CI] verdict | SP5-Q25 | AUPRO@30 | PixelAP | I-AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference / ceilings | Top FP16 (reference) | full | 1702.4 | 1572.6 | 1567.8 | — | 81.83 | 86.30 | 84.07 | +0.000 | 83.18 | 95.87 | 56.02 | 97.43 |
| Reference / ceilings | Mahalanobis (LW, full) | fixed | 2310.4 | 2149.3 | 2146.8 | 3.7 | 81.66 | 85.45 | 83.56 | -0.511 | 82.89 | 95.53 | 54.71 | 96.74 |
| Reference / ceilings | Coreset 1% kNN | fixed | 21409.4 | — | — | 16.9 | 83.99 | 84.92 | 84.46 | +0.391 | 81.28 | 95.37 | 60.81 | 98.77 |
| Reference / ceilings | Random 10% kNN | fixed | 214076.8 | — | — | 144.5 | 83.80 | 86.28 | 85.04 | +0.968 | 83.31 | 96.01 | 59.85 | 98.13 |
| Floors | Mean-only ||x-mu||^2 | fixed | 3.2 | 3.0 | 3.0 | 2.9 | 37.77 | 35.85 | 36.81 | -47.259 | 38.42 | 73.59 | 12.15 | 58.10 |
| Floors | Diagonal Gaussian | fixed | 6.3 | 5.6 | 5.6 | 3.1 | 33.65 | 29.25 | 31.45 | -52.616 | 33.54 | 70.38 | 11.38 | 56.47 |
| Matched-byte controls | Top INT8 | 256k | 254.8 | 228.9 | — | — | 81.07 | 85.15 | 83.11 | -0.958 [-1.174, -0.764] LOSS | 82.52 | 95.41 | 52.96 | 96.35 |
| Matched-byte controls | Top INT8 | 128k | 127.0 | 112.6 | — | — | 80.14 | 82.58 | 81.36 | -2.708 | 80.75 | 94.76 | 50.49 | 95.44 |
| Matched-byte controls | Top INT8 | 64k | 63.8 | 55.7 | — | — | 77.75 | 77.74 | 77.75 | -6.320 | 76.58 | 93.48 | 44.99 | 93.13 |
| Matched-byte controls | Top + S2 (fair top) | 128k | 127.3 | 103.3 | 102.7 | 2.9 | 80.79 | 84.56 | 82.67 | -1.394 | 82.02 | 95.22 | 52.49 | 96.39 |
| Matched-byte controls | Top + S2 (fair top) | 64k | 64.0 | 52.5 | 52.2 | 2.9 | 79.83 | 81.90 | 80.86 | -3.206 [-3.576, -2.858] LOSS | 80.14 | 94.56 | 49.90 | 95.40 |
| Matched-byte controls | k-means kNN (INT8) | 128k | 126.6 | 97.8 | 96.6 | 3.9 | 78.96 | 79.03 | 79.00 | -5.071 | 76.89 | 93.50 | 49.09 | 95.23 |
| Matched-byte controls | k-means kNN (INT8) | 64k | 63.4 | 48.8 | 48.1 | 3.9 | 76.27 | 74.83 | 75.55 | -8.518 [-9.223, -7.875] LOSS | 74.09 | 92.12 | 43.48 | 93.15 |
| Matched-byte controls | Eigen-weighted minor | 64k | 63.7 | 52.9 | 52.6 | 2.9 | 81.70 | 84.82 | 83.26 | -0.804 | 81.73 | 95.66 | 56.54 | 97.34 |
| Matched-byte controls | Raw INT4 (minor) | 64k | 64.0 | 40.6 | — | — | 77.48 | 77.02 | 77.25 | -6.821 | 74.25 | 93.07 | 50.40 | 95.62 |
| Matched-byte controls | S/14 B+ (INT8) | 64k | 61.9 | 55.9 | — | — | 80.12 | 83.29 | 81.70 | -2.367 | — | 95.15 | 52.88 | 96.35 |
| Matched-byte controls | S/14 + S2 | 64k | 36.1 | 30.4 | 30.2 | 1.4 | 80.02 | 83.25 | 81.64 | -2.432 | 80.31 | 95.11 | 52.71 | 96.29 |
| SC203 | SC203 B+ (INT8) | full | 307.0 | 271.9 | 271.3 | — | 81.82 | 86.30 | 84.06 | -0.004 [-0.009, +0.001] EQUIV | 83.18 | 95.87 | 56.02 | 97.43 |
| SC203 | SC203 B+ (INT8) | 256k | 251.4 | 220.8 | — | — | 81.79 | 86.08 | 83.93 | -0.136 [-0.199, -0.071] EQUIV | 82.80 | 95.84 | 56.09 | 97.47 |
| SC203 | SC203 B+ (INT8) | 128k | 127.0 | 107.0 | 105.8 | — | 81.73 | 84.97 | 83.35 | -0.721 | 81.77 | 95.71 | 56.56 | 97.40 |
| SC203 | SC203 B+ (INT8) | 64k | 63.8 | 48.7 | 47.0 | — | 80.59 | 82.58 | 81.59 | -2.483 | 78.82 | 95.27 | 55.98 | 97.01 |
| SC203 | SC203 v3 C0 (2D-DCT INT4) | full | 155.7 | 126.1 | 125.3 | — | 81.60 | 85.72 | 83.66 | -0.409 [-0.501, -0.328] INCONCLUSIVE | 82.59 | 95.63 | 55.72 | 97.37 |
| SC203 | SC203 v3 C0 (2D-DCT INT4) | 128k | 125.9 | 102.1 | 101.6 | — | 81.62 | 85.51 | 83.56 | -0.504 | 82.45 | 95.64 | 55.58 | 97.46 |
| SC203 | SC203 v3 C0 (2D-DCT INT4) | 64k | 64.0 | 52.5 | 52.2 | — | 81.49 | 83.89 | 82.69 | -1.379 | 80.77 | 95.32 | 55.84 | 97.54 |
| SC203 | SC203 S2 (GPTQ INT4) | full | 155.7 | 126.8 | 126.1 | — | 81.71 | 86.25 | 83.98 | -0.087 [-0.119, -0.056] EQUIV | 83.03 | 95.82 | 55.88 | 97.38 |
| SC203 | SC203 S2 (GPTQ INT4) | 128k | 125.9 | 102.8 | 102.3 | — | 81.69 | 85.99 | 83.84 | -0.227 | 82.68 | 95.80 | 55.94 | 97.44 |
| SC203 | SC203 S2 (GPTQ INT4) | 64k | 64.0 | 53.0 | 52.8 | — | 81.57 | 84.77 | 83.17 | -0.897 [-0.982, -0.583] LOSS | 81.50 | 95.63 | 56.34 | 97.35 |
| SC203 | SC203 S2 (GPTQ INT4) | 32k | 31.5 | 26.9 | 26.8 | 2.9 | 80.39 | 82.27 | 81.33 | -2.734 | 78.60 | 95.10 | 55.50 | 96.97 |
| SC203 | SC203 S2 (GPTQ INT4) | 16k | 15.7 | 13.8 | 13.8 | 2.9 | 76.56 | 77.10 | 76.83 | -7.238 | 72.86 | 93.55 | 50.96 | 95.47 |
| SC203 | FP32 minor, same cols | 128k | 978.9 | — | — | — | 81.80 | 86.04 | 83.92 | -0.150 | — | 95.84 | 56.08 | 97.46 |
| SC203 | FP32 minor, same cols | 64k | 486.0 | — | — | — | 81.78 | 84.93 | 83.35 | -0.717 | — | 95.71 | 56.61 | 97.41 |

- CROSS-GPU: Stage-8 arms were computed on NVIDIA GeForce RTX 5050 Laptop GPU (OTHER), SC203 rows come from the L4 Stage 1/7 CSVs. Re-scoring the published arms on NVIDIA GeForce RTX 5050 Laptop GPU (OTHER) moved macro AUPRO@0.05 by at most 0.104 pp (worst class 1.050 pp); paired bootstrap CIs in stage8_dev27_bootstrap.json compare arms from the SAME run.
- Quality columns: equal-dataset macro 0.5·MVTec-15 + 0.5·VisA-12 (locked Stage-0 rule).
- Byte columns (Raw / Zip / Zstd KiB): UNWEIGHTED mean over the 27 classes (unw27, same convention as the Stage-7 report); TONG_KET reports equal-macro bytes, which differ by <= ~3 KiB (e.g. S2 full 155.74 unw27 vs 156.12 equal-macro).
- Δ vs FP16 = observed CSV macro difference (3 decimals); [..] = published paired image-cluster bootstrap 95% CI (centred on the bootstrap mean, so it can be shifted by 0.001–0.05 pp); the verdict is decided on unrounded bounds (C0 full: lower bound −0.5006 → INCONCLUSIVE).
- SP5-Q25 = AUPRO@0.05 restricted to the smallest 25% of defect regions.
- S2 encoding is an offline one-off cost (p50 274–303 ms/class, 56–63× C0); same SC3B container and decoder as C0, no extra online operation.
- 'pending' rows are Stage-8 GPU arms (run notebooks/cell9_stage8_baselines.py on Colab L4/T4, then re-run this script).
