# STAGE 1 BOOTSTRAP RE-AUDIT (Fixed Multi-Zone Quantile Evaluator & Aligned MVTec Mask Geometry vs Old Backup)

> Reason for re-audit: (1) original `_fast_aupro_curve_per_image` stopped at `fpr_cap * 1.15` (5.75% FPR), causing tail truncation on skewed resamples; fixed evaluator covers `[0, 15%]` densely, `[15%, 40%]` at medium density, and down to `min(score)` (`fpr=1.0`); (2) `mvtec_ad` masks now match `center-crop` (`8/7x -> crop`) image geometry with `valid_loc` empty-mask filtering. `Old CI95` / `Old Verdict` come from `stage1_bootstrap_verdicts_v1_old.json` (pre-fix backup).

| Contrast | Exact CSV Δ (pp) | Old CI95 (pp) | New Boot Δ (pp) | New CI95 (pp) | Old Verdict | **New Verdict** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1_adaptive_int8_vs_top_int8_full` | -0.001 | [-0.015, +0.009] | -0.001 | [-0.009, +0.007] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H1_adaptive_int8_vs_top_fp16_full` | -0.004 | [-0.017, +0.001] | -0.004 | [-0.009, +0.001] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H4_dct_int4_vs_top_fp16_full` | -0.409 | [-0.579, -0.215] | -0.413 | [-0.501, -0.328] | INCONCLUSIVE | **INCONCLUSIVE** |
| `H4_dct_int4_vs_raw_int4_full` | +0.931 | [+0.661, +1.278] | +0.931 | [+0.714, +1.151] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_dct_int4_vs_adaptive_int8_full` | -0.405 | [-0.571, -0.208] | -0.409 | [-0.496, -0.324] | INCONCLUSIVE | **EQUIVALENT (within +-0.50 pp)** |
| `H2_256k_adaptive_int8_vs_top_int8` | +0.822 | [+0.563, +1.291] | +0.836 | [+0.611, +1.062] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H2_128k_adaptive_int8_vs_top_int8` | +1.987 | *(new)* | +2.014 | [+1.592, +2.437] | *(new)* | **WIN (> +0.50 pp)** |
| `H2_64k_adaptive_int8_vs_top_int8` | +3.837 | [+3.671, +5.283] | +3.889 | [+3.211, +4.564] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H2_512k_adaptive_int8_vs_top_int8` | +0.241 | [-0.057, +0.388] | +0.248 | [+0.117, +0.382] | EQUIVALENT (within +-0.50 pp) | **EQUIVALENT (within +-0.50 pp)** |
| `H4_128k_dct_int4_vs_top_int8` | +2.204 | [+2.008, +2.781] | +2.212 | [+1.891, +2.531] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_128k_dct_int4_vs_raw_int4` | +1.394 | [+1.053, +1.789] | +1.391 | [+1.125, +1.664] | WIN (> +0.50 pp) | **WIN (> +0.50 pp)** |
| `H4_256k_dct_int4_vs_top_int8` | +0.549 | [+0.281, +0.830] | +0.558 | [+0.361, +0.751] | INCONCLUSIVE | **INCONCLUSIVE** |
| `H4_64k_dct_int4_vs_adaptive_int8` | +1.104 | *(new)* | +1.063 | [+0.690, +1.443] | *(new)* | **WIN (> +0.50 pp)** |
| `H4_64k_dct_int4_vs_raw_int4` | +5.442 | *(new)* | +5.434 | [+4.900, +5.978] | *(new)* | **WIN (> +0.50 pp)** |

## Dev-Only Matched `blocks 5..9` Control Table (Zero Confounder, Head-Free)
| Variant | Raw KiB (Mean) | `sin(theta_max)` | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Macro** | Dev I-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b59_top_fp16_full` | 1647.0 | 0.0003 | 82.44% | 87.20% | **84.82%** | 97.79% |
| `b59_top_int8_full` | 827.5 | 0.0149 | 82.45% | 87.21% | **84.83%** | 97.79% |
| `b59_adaptive_int8_full` | 334.8 | 0.0535 | 82.44% | 87.20% | **84.82%** | 97.79% |
| `b59_adaptive_int4_raw_full` | 169.7 | 0.4771 | 81.72% | 86.45% | **84.09%** | 97.75% |
| `b59_adaptive_int4_dct_full` | 169.7 | 0.1991 | 82.21% | 86.83% | **84.52%** | 97.83% |
| `b59_top_int8_256k` | 254.8 | 0.0210 | 81.70% | 85.87% | **83.78%** | 96.96% |
| `b59_adaptive_int8_256k` | 253.5 | 0.0557 | 82.36% | 87.03% | **84.70%** | 97.86% |
| `b59_adaptive_int4_dct_256k` | 169.7 | 0.1991 | 82.21% | 86.83% | **84.52%** | 97.83% |
