# Allocation pilot analysis

**Exploratory pilot; not a final benchmark.**

Differences are joint minus reference, in percentage points. Average seeds within category,
then give categories equal weight. Category ranges are descriptive, not confidence intervals.

| Dataset | Budget (KiB) | Reference | Categories | Delta AUPRO | Category range | Delta image AUROC |
|---|---:|---|---:|---:|---|---:|
| mvtec_ad | 256 | coverage | 3 | +2.446 | +0.000 to +6.869 | +1.861 |
| mvtec_ad | 256 | fixed | 3 | -1.688 | -3.586 to -0.722 | -1.756 |
| mvtec_ad | 256 | raw | 3 | -1.383 | -3.396 to -0.015 | -2.164 |
| mvtec_ad | 256 | reconstruction | 3 | +0.503 | -2.694 to +3.739 | -1.069 |
| mvtec_ad | 256 | variance | 3 | +0.053 | -3.020 to +3.737 | -0.968 |
| mvtec_ad | 256 | whitened_joint | 3 | +5.207 | +0.335 to +8.071 | +6.381 |
| mvtec_ad | 512 | coverage | 3 | +2.703 | +0.000 to +6.826 | +1.898 |
| mvtec_ad | 512 | fixed | 3 | -1.906 | -4.156 to +0.000 | -2.048 |
| mvtec_ad | 512 | raw | 3 | -1.874 | -3.804 to +0.370 | -2.276 |
| mvtec_ad | 512 | reconstruction | 3 | -1.943 | -3.863 to -0.112 | -2.074 |
| mvtec_ad | 512 | variance | 3 | -1.742 | -3.934 to +0.167 | -2.055 |
| mvtec_ad | 512 | whitened_joint | 3 | +3.141 | +0.008 to +8.528 | +4.351 |

## Exploratory alpha sensitivity

Counterfactual choices minimize the same normal losses on the saved PCA grid.
This post-hoc sensitivity does not replace the preset selector or choose a final test-best alpha.

| Dataset | Budget (KiB) | Alpha | Macro AUPRO |
|---|---:|---:|---:|
| mvtec_ad | 256 | 0 | 0.8768 |
| mvtec_ad | 256 | 0.25 | 0.8784 |
| mvtec_ad | 256 | 0.5 | 0.9012 |
| mvtec_ad | 256 | 0.75 | 0.9181 |
| mvtec_ad | 256 | 1 | 0.8962 |
| mvtec_ad | 512 | 0 | 0.8777 |
| mvtec_ad | 512 | 0.25 | 0.8793 |
| mvtec_ad | 512 | 0.5 | 0.9048 |
| mvtec_ad | 512 | 0.75 | 0.9242 |
| mvtec_ad | 512 | 1 | 0.9242 |

## Coverage and interpretation

Runs: 9; categories: 3; algorithm seeds: [0, 1, 2].
Feasible candidates evaluated: 180; pool-saturated candidates: 0.
Seeds repeat one cached image split; pixels and seeds are not independent category replications.
Oracle gaps are metric-specific post-hoc diagnostics within the original selector grid/geometry.
Baseline helper dimensions are excluded. Test oracles never change persisted normal-only selections.
See paired category/seed tables and oracle_gaps.csv before interpreting macro differences.
