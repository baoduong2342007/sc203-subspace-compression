# Experiment report

**SYNTHETIC SOFTWARE DEMO — not benchmark evidence.**

Aggregation: mean across seeds within each category, then equal-weight category mean per dataset.
Missing/undefined metrics are excluded and their category counts are reported in CSV.
Compare methods only when their category and seed coverage match. Seed standard deviations are descriptive, not confidence intervals.

| Dataset | Method | Budget (bytes) | Categories | Image AUROC | Pixel AUROC | AUPRO @ 0.3 |
|---|---|---:|---:|---:|---:|---:|
| synthetic | coverage | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | coverage | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | fixed | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | fixed | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | joint | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | joint | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | raw | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | raw | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | reconstruction | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | reconstruction | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | variance | 4096 | 1 | 0.9948 | 0.9998 | 0.9994 |
| synthetic | variance | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | whitened_joint | 4096 | 1 | 1.0000 | 1.0000 | 1.0000 |
| synthetic | whitened_joint | 8192 | 1 | 1.0000 | 1.0000 | 1.0000 |

![synthetic quality versus budget](quality_memory_0.svg)

## Interpretation limits

The whitening variant is a local PCA-whitening ablation, not a reproduction of streaming MH-PatchCore.
Feature-only latency excludes the encoder. Peak process memory is cumulative within each run.
Test-best configurations must only be used for post-hoc oracle analysis; never retune the selector using test labels.
