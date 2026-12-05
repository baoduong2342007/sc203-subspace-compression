# STAGE 1 BOOTSTRAP RE-AUDIT (Fixed Multi-Zone Quantile Evaluator vs Old Artifact)

> Reason for evaluator update prior to Blind lock: original `_fast_aupro_curve_per_image` stopped at `fpr_cap * 1.15` (5.75% FPR), causing tail truncation on skewed resamples (up to 0.354 pp drift at H2-64k). Fixed evaluator covers `[0, 15%]` densely, `[15%, 40%]` at medium density, and down to `min(score)` (`fpr=1.0`), verified against an all-unique-threshold reference evaluator.

| Contrast | Exact CSV Δ (pp) | Old CI95 (pp) | New Boot Δ (pp) | New CI95 (pp) | Old Verdict | **New Verdict** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1_adaptive_int8_vs_top_int8_full` | -0.001 | [-0.015, +0.009] | -0.002 | [-0.010, +0.007] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H1_adaptive_int8_vs_top_fp16_full` | -0.007 | [-0.017, +0.001] | -0.007 | [-0.013, -0.001] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H4_dct_int4_vs_top_fp16_full` | -0.506 | [-0.579, -0.215] | -0.512 | [-0.607, -0.419] | INCONCLUSIVE | **INCONCLUSIVE** |
| `H4_dct_int4_vs_raw_int4_full` | +1.100 | [+0.661, +1.278] | +1.103 | [+0.882, +1.330] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_dct_int4_vs_adaptive_int8_full` | -0.499 | [-0.571, -0.208] | -0.505 | [-0.600, -0.412] | INCONCLUSIVE | **INCONCLUSIVE** |
| `H2_256k_adaptive_int8_vs_top_int8` | +1.128 | [+0.563, +1.291] | +1.147 | [+0.890, +1.402] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H2_128k_adaptive_int8_vs_top_int8` | +2.746 | *(new)* | +2.775 | [+2.317, +3.225] | *(new)* | **WIN (> +0.50 pp)** |
| `H2_64k_adaptive_int8_vs_top_int8` | +4.887 | [+3.671, +5.283] | +4.947 | [+4.211, +5.700] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H2_512k_adaptive_int8_vs_top_int8` | +0.286 | [-0.057, +0.388] | +0.295 | [+0.146, +0.444] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H4_128k_dct_int4_vs_top_int8` | +2.548 | [+2.008, +2.781] | +2.560 | [+2.226, +2.891] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_raw_int4` | +1.571 | [+1.053, +1.789] | +1.573 | [+1.302, +1.852] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_256k_dct_int4_vs_top_int8` | +0.652 | [+0.281, +0.830] | +0.664 | [+0.452, +0.878] | INCONCLUSIVE | **INCONCLUSIVE** |
| `H4_64k_dct_int4_vs_adaptive_int8` | +0.645 | *(new)* | +0.600 | [+0.191, +1.011] | *(new)* | **INCONCLUSIVE** |
| `H4_64k_dct_int4_vs_raw_int4` | +5.626 | *(new)* | +5.633 | [+5.092, +6.187] | *(new)* | **WIN (> +0.50 pp)** |

## Dev-Only Matched `blocks 5..9` Control Table (Zero Confounder, Head-Free)
| Variant | Raw KiB (Mean) | `sin(theta_max)` | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Macro** | Dev I-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b59_top_fp16_full` | 1647.0 | 0.0003 | 62.67% | 87.20% | **74.93%** | 97.79% |
| `b59_top_int8_full` | 827.5 | 0.0149 | 62.67% | 87.21% | **74.94%** | 97.79% |
| `b59_adaptive_int8_full` | 334.8 | 0.0535 | 62.66% | 87.20% | **74.93%** | 97.79% |
| `b59_adaptive_int4_raw_full` | 169.7 | 0.4771 | 61.72% | 86.45% | **74.09%** | 97.75% |
| `b59_adaptive_int4_dct_full` | 169.7 | 0.1991 | 62.25% | 86.83% | **74.54%** | 97.83% |
| `b59_top_int8_256k` | 254.8 | 0.0210 | 61.76% | 85.87% | **73.82%** | 96.96% |
| `b59_adaptive_int8_256k` | 253.5 | 0.0557 | 62.76% | 87.03% | **74.90%** | 97.86% |
| `b59_adaptive_int4_dct_256k` | 169.7 | 0.1991 | 62.25% | 86.83% | **74.54%** | 97.83% |
