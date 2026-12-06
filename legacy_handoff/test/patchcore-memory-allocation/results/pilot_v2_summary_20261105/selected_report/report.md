# Experiment report

Results from the supplied completed runs; inspect coverage and protocol before drawing conclusions.

Aggregation: mean across seeds within each category, then equal-weight category mean per dataset.
Missing/undefined metrics are excluded and their category counts are reported in CSV.
Compare methods only when their category and seed coverage match. Seed standard deviations are descriptive, not confidence intervals.

| Dataset | Method | Budget (bytes) | Categories | Image AUROC | Pixel AUROC | AUPRO @ 0.3 |
|---|---|---:|---:|---:|---:|---:|
| mvtec_ad | coverage | 262144 | 3 | 0.9529 | 0.9662 | 0.8768 |
| mvtec_ad | coverage | 524288 | 3 | 0.9519 | 0.9666 | 0.8777 |
| mvtec_ad | fixed | 262144 | 3 | 0.9891 | 0.9780 | 0.9181 |
| mvtec_ad | fixed | 524288 | 3 | 0.9913 | 0.9806 | 0.9238 |
| mvtec_ad | joint | 262144 | 3 | 0.9715 | 0.9735 | 0.9012 |
| mvtec_ad | joint | 524288 | 3 | 0.9708 | 0.9755 | 0.9048 |
| mvtec_ad | raw | 262144 | 3 | 0.9931 | 0.9783 | 0.9151 |
| mvtec_ad | raw | 524288 | 3 | 0.9936 | 0.9801 | 0.9235 |
| mvtec_ad | reconstruction | 262144 | 3 | 0.9822 | 0.9704 | 0.8962 |
| mvtec_ad | reconstruction | 524288 | 3 | 0.9916 | 0.9806 | 0.9242 |
| mvtec_ad | variance | 262144 | 3 | 0.9812 | 0.9713 | 0.9007 |
| mvtec_ad | variance | 524288 | 3 | 0.9914 | 0.9793 | 0.9222 |
| mvtec_ad | whitened_joint | 262144 | 3 | 0.9077 | 0.9569 | 0.8492 |
| mvtec_ad | whitened_joint | 524288 | 3 | 0.9273 | 0.9643 | 0.8733 |

![mvtec_ad quality versus budget](quality_memory_0.svg)

## Interpretation limits

The whitening variant is a local PCA-whitening ablation, not a reproduction of streaming MH-PatchCore.
Feature-only latency excludes the encoder. Peak process memory is cumulative within each run.
Test-best configurations must only be used for post-hoc oracle analysis; never retune the selector using test labels.
