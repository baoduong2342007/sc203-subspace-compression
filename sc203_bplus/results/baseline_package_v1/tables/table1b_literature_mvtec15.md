# Table 1b — Reference methods on MVTec-15 only (different backbones/resolutions; NOT on the equal-feature Pareto)

| Method (MVTec-15 only) | Provenance | Backbone | Bank KiB | AUPRO@5 | AUPRO@30 | I-AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| PatchCore Original · Amazon FP32 10% | upstream method, team re-run | WideResNet50-2 (L2+3) | 60690.7 | 70.53 | 92.87 | 98.88 |
| PatchCore Original · Amazon FP32 1% | upstream method, team re-run | WideResNet50-2 (L2+3) | 6067.7 | 69.70 | 91.77 | 98.93 |
| AnomalyDINO · Full-shot S/14 | upstream method, team re-run | DINOv2-S/14 | 227596.7 | 73.23 | 92.70 | 99.20 |
| dino-two | internal prior prototype (Repo 2) | DINOv2-S/14 | 323.5 | 77.39 | 94.45 | 99.04 |
| hybrid-agreement | internal prior prototype (Repo 2) | WRN50-2 + DINOv2-S/14 | 655.5 | 79.89 | 95.00 | 99.38 |

- Copied from patchcore_control/results/patchcore_vs_sc203_mvtec15.csv. AUPRO@0.30 is the metric most papers report; AUPRO@0.05 is SC203's primary endpoint and is much lower for every method.
- SC203 MVTec AD uses the 5e811ba center-crop mask alignment; upstream protocols may differ in preprocessing.
