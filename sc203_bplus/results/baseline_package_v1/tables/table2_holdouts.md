# Table 2 — Holdout transfer (cells: AUPRO@0.05 / Pixel AP, equal-category mean)

| Method | Budget | Eval tag | Dev-27 @5 / AP | MPDD | LOCO-S | LOCO-L | LOCO-all | AD2-pub | BTAD* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Top FP16 (reference) | full | blind_s4 (BTAD*: recheck) | 84.07 / 56.02 | 87.88 / 51.17 | 78.39 / 45.74 | 28.34 / 29.27 | 42.20 / 27.31 | 42.94 / 24.96 | 65.37 / 73.02 |
| SC203 B+ (INT8) | full | blind_s4 (BTAD*: recheck) | 84.06 / 56.02 | 87.87 / 51.12 | 78.36 / 45.71 | 28.31 / 29.26 | 42.16 / 27.30 | 42.92 / 24.93 | 65.38 / 73.04 |
| SC203 B+ (INT8) | 256k | blind_s4 (BTAD*: recheck) | 83.93 / 56.09 | 88.07 / 51.03 | 78.60 / 45.99 | 28.52 / 29.63 | 42.31 / 27.60 | 42.50 / 25.19 | 65.21 / 73.12 |
| Top INT8 | 256k | blind_s4 (BTAD*: recheck) | 83.11 / 52.96 | 82.49 / 43.22 | 74.91 / 40.22 | 26.04 / 25.33 | 40.00 / 23.72 | 45.03 / 22.58 | 65.54 / 68.58 |
| SC203 B+ (INT8) | 64k | blind_s4 (BTAD*: recheck) | 81.59 / 55.98 | 86.02 / 45.86 | 76.68 / 45.13 | 29.98 / 32.02 | 42.51 / 29.60 | 37.19 / 26.84 | 64.96 / 71.87 |
| Top INT8 | 64k | blind_s4 (BTAD*: recheck) | 77.75 / 44.99 | 71.23 / 31.35 | 64.21 / 21.70 | 20.12 / 18.89 | 33.49 / 17.26 | 44.93 / 19.79 | 66.23 / 62.11 |
| SC203 v3 C0 (2D-DCT INT4) | full | blind_s4 (BTAD*: recheck) | 83.66 / 55.72 | 87.04 / 50.94 | 76.99 / 44.35 | 28.54 / 27.80 | 42.11 / 25.97 | 42.61 / 24.58 | 65.56 / 72.61 |
| SC203 v3 C0 (2D-DCT INT4) | 128k | blind_s4 (BTAD*: recheck) | 83.56 / 55.58 | 87.00 / 50.52 | 77.51 / 44.63 | 28.47 / 28.11 | 42.18 / 26.24 | 42.58 / 24.99 | 65.56 / 72.89 |
| SC203 v3 C0 (2D-DCT INT4) | 64k | blind_s4 (BTAD*: recheck) | 82.69 / 55.84 | 86.00 / 48.08 | 76.76 / 43.92 | 28.77 / 27.65 | 42.05 / 25.82 | 39.05 / 26.68 | 65.26 / 72.55 |
| Raw INT4 (minor) | 64k | blind_s4 (BTAD*: recheck) | 77.25 / 50.40 | 79.18 / 44.03 | 65.33 / 34.97 | 22.71 / 19.18 | 35.29 / 18.14 | 36.36 / 22.62 | 61.83 / 67.06 |
| SC203 S2 (GPTQ INT4) | full | postlock_s7_not_blind | 83.98 / 55.88 | 87.64 / 50.93 | 78.14 / 45.46 | 28.24 / 29.08 | 42.08 / 27.13 | 42.90 / 24.91 | — |
| SC203 S2 (GPTQ INT4) | 128k | postlock_s7_not_blind | 83.84 / 55.94 | 87.81 / 50.74 | 78.46 / 45.83 | 28.52 / 29.45 | 42.32 / 27.45 | 42.34 / 25.19 | — |
| SC203 S2 (GPTQ INT4) | 64k | postlock_s7_not_blind | 83.17 / 56.34 | 87.47 / 49.31 | 78.29 / 46.17 | 28.74 / 29.99 | 42.28 / 27.94 | 40.13 / 26.99 | — |
| Mean-only ||x-mu||^2 | fixed | pending | 36.81 / 12.15 | — | — | — | — | — | — |
| Top + S2 (fair top) | 64k | pending | 80.86 / 49.90 | — | — | — | — | — | — |
| k-means kNN (INT8) | 64k | pending | 75.55 / 43.48 | — | — | — | — | — | — |
| Coreset 1% kNN | fixed | pending | 84.46 / 60.81 | — | — | — | — | — | — |

- blind_s4 = MPDD / LOCO / AD2-pub opened once in Stage 4; BTAD* = 3-class descriptive re-check (no bootstrap). postlock_* = re-evaluation after those sets were opened (NOT blind); Stage 7 post-lock did not run BTAD (—).
- MVTec AD 2: H2 @256k B+ vs top-INT8 is a formal LOSS on AUPRO@0.05 (−2.53 pp CSV / −2.50 pp boot); top@256 gains only in <0.2% regions while losing Pixel AP (Stage-5 detector shift).
- MVTec AD 2 post-lock @128k: S2 − C0 = −0.235 pp obs (−0.241 boot, CI95 [−0.464, −0.029]) — a real negative result; report it next to the 64k/full gains.
- LOCO: report structural, logical and all together (structural gains do not carry to logical).
