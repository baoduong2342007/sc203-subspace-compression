# SC203 Final Optimization Report (V8 → V14, Dev-27 development result)

> **Protocol Compliance:** 100% training-free, strictly normal-only (`build` for PCA/GPTQ/Coreset/Prototypes, separate `calibration` split for quantiles & gates). **Settings were chosen with test labels:** 61 arms were scored on the 10 `pilot10` classes in V8–V14, and the `w55` arm was picked on Dev-27 itself, so these are development numbers, not held-out ones. No blind dataset has been run for V14. Raw uncompressed `SC3B <= budget_kib`, `mvtec_ad = center-crop`, `visa = full-frame`, Equal-Dataset Macro (`0.5 * MVTec + 0.5 * VisA`), **27/27 classes feasible**, **0 rank-deficient heads**, compared with a **10,000-resample paired image-cluster bootstrap**. Audit tables: [`audit_v14/`](audit_v14/).

---

## 1. Final Dev-27 Benchmark Summary (`27/27` Classes: 15 MVTec AD + 12 VisA)

Verified from [`outputs_v14_final_dev27/macro_summary.csv`](outputs_v14_final_dev27/macro_summary.csv), [`outputs_v7_dev27/macro_summary.csv`](outputs_v7_dev27/macro_summary.csv), and SOTA reference benchmarks.

| Method / Model | Bank Size (encoders not included) | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev-27 AUPRO@5** | **SmallPRO@5** | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *INP-Former-B14* (local rerun, seed 0) | 261 MiB trained weights, FP32 | — | — | 79.47% | — | 56.70% | 98.20% |
| *Dinomaly-B14* (local rerun, seed 0) | 234 MiB trained weights, FP32 | — | — | 80.46% | — | 56.35% | 98.41% |
| *RAD-DINOv3-B16* (local rerun, seed 0) | 891–2658 MiB | — | — | 81.32% | — | 60.52% | 97.82% |
| *multiscale-subspace-v2-dual* (ref) | 560–580 KiB | — | — | 84.29% | — | 64.60% | 98.34% |
| `V4_b59_int8_256k` | 255.55 KiB | 82.663% | 87.208% | 84.935% | 84.190% | 56.976% | 97.802% |
| `V6_dual_l2_w25_256k` | 252.39 KiB | 82.631% | 87.338% | 84.984% | 82.934% | 60.471% | 97.717% |
| `V7_dual_v3b59_896_w45_256k` | 255.41 KiB | 84.199% | 88.168% | 86.183% | 84.923% | 61.108% | 97.926% |
| `V14_final_singlepass_256k` *(0 TTA)* | 255.79 KiB | 86.353% | 88.416% | 87.384% | 85.918% | 64.100% | 98.714% |
| `V14_final_autohflip_256k` (`w=0.48`) | 255.79 KiB | 86.389% | 88.416% | 87.403% | 85.937% | **64.139%** | 98.719% |
| **`V14_final_w55_autohflip_256k` (CHAMPION)** | **255.79 KiB** | **86.428%** | **88.431%** | **87.430%** | **85.969%** | 64.098% | **98.722%** |
| `V14_final_autohflip_128k` *(2× smaller)* | 127.97 KiB | 85.826% | 87.569% | 86.697% | 85.308% | 62.973% | 98.308% |
| `V7_dual_v3b59_896_w35_64k` *(prior 64 KiB)* | 63.53 KiB | 84.034% | 87.430% | 85.732% | 84.112% | 61.156% | 97.929% |
| `V14_final_autohflip_64k` *(4× smaller)* | 63.77 KiB | 84.936% | 86.738% | 85.837% | 84.151% | 61.689% | 97.960% |

**Encoder cost (not in the bank size; counted on the timm/torchvision architectures, one image):**

| Configuration | Encoder weights FP16 | GMAC per image |
|---|---:|---:|
| B+ / v3 (DINOv2, 9 blocks, 392+784) | 124.6 MiB | 397 |
| V7 (DINOv2 + DINOv3, 392+784+896) | 301.5 MiB | 817 |
| V14 single-pass (+ DINOv3 @448 + WRN50 L1–L2) | 309.3 MiB | 916 |
| V14 on classes where Auto-HFlip is on | 309.3 MiB | 1752 |

**Small defects (`SmallPRO@5`), V14 minus V7 at the same budget (10,000-resample paired image-cluster bootstrap in [`bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json)):**

| Budget | MVTec Δ (95% CI) | VisA Δ (95% CI) | EqMacro Δ (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 256 KiB (`w55` vs `V7_w45`) | `+2.747 [+2.062, +3.452]` | `-0.733 [-1.391, -0.090]` | **`+1.007 [+0.545, +1.482]`** | WIN (VisA INCONCLUSIVE) |
| 128 KiB (vs `V7_w35`) | `+2.281 [+1.605, +2.958]` | `-0.708 [-1.216, -0.185]` | **`+0.787 [+0.365, +1.212]`** | INCONCLUSIVE (MVTec WIN, VisA INCONCLUSIVE) |
| 64 KiB (vs `V7_w35`) | `+1.574 [+0.960, +2.223]` | `-1.548 [-2.145, -0.932]` | `+0.013 [-0.420, +0.454]` | EQUIV (MVTec WIN, VisA LOSS) |

At 256 KiB `hazelnut` gives +12.95 pp on SmallPRO@5; `toothbrush` improved from 81.99% → 85.26% AUPRO@5 (SmallPRO@5 73.67% → 79.64%, now −1.98 pp vs V7) after adding the finite-sample `N_cal >= 24` guard to `MaxCal PosHead`.

**Classes used for tuning vs the rest (`w55` vs `V7_w45`, AUPRO@5, EqMacro):** `pilot10` +2.02 pp; other 17 classes +0.85 pp, class-level bootstrap 95% CI [+0.35, +1.31].

---

## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Dev-27 AUPRO@5)

Verdicts follow `protocol_v3.json`: WIN if the CI is above +0.5 pp, LOSS if below −0.5 pp, EQUIV if inside ±0.5 pp, otherwise INCONCLUSIVE. No correction for multiple comparisons. All 11 paired contrasts (with both `aupro_05` and `small_aupro_05` CIs) are stored in [`bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json) and tabulated in [`audit_v14/verdicts.csv`](audit_v14/verdicts.csv).

Verified from [`outputs_v14_final_dev27/bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json):

| Contrast | MVTec Δ (95% CI) | VisA Δ (95% CI) | **EqMacro Δ (95% CI)** | Verdict |
|---|---:|---:|---:|---|
| `V14_w55_256k` vs `V7_w45_256k` | `+2.217 pp [+1.906, +2.544]` | `+0.246 pp [-0.046, +0.532]` | **`+1.232 pp [+1.019, +1.451]`** | WIN (VisA INCONCLUSIVE) |
| `V14_autohflip_256k` vs `V7_w45_256k` | `+2.179 pp [+1.875, +2.498]` | `+0.231 pp [-0.059, +0.516]` | **`+1.205 pp [+0.996, +1.421]`** | WIN (VisA INCONCLUSIVE) |
| `V14_singlepass_256k` vs `V7_w45_256k` | `+2.143 pp [+1.846, +2.451]` | `+0.231 pp [-0.059, +0.516]` | **`+1.187 pp [+0.980, +1.401]`** | WIN (VisA INCONCLUSIVE) |
| `V14_autohflip_256k` vs `top_fp16_full` | `+4.541 pp [+4.144, +4.959]` | `+2.108 pp [+1.587, +2.644]` | **`+3.324 pp [+2.989, +3.666]`** | WIN |
| `V14_autohflip_256k` vs `B0_int8_256k` | `+4.582 pp [+4.173, +5.007]` | `+2.337 pp [+1.791, +2.896]` | **`+3.460 pp [+3.110, +3.814]`** | WIN |
| `V14_autohflip_256k` vs `V14_singlepass_256k` | `+0.036 pp [+0.006, +0.068]` | `0.000 pp` | **`+0.018 pp [+0.003, +0.034]`** | EQUIV |
| `V14_w55_256k` vs `V14_autohflip_256k` | `+0.038 pp [+0.024, +0.053]` | `+0.015 pp [+0.006, +0.023]` | **`+0.026 pp [+0.018, +0.035]`** | EQUIV |
| `V14_128k` vs `V7_128k` | `+1.664 pp [+1.383, +1.944]` | `-0.270 pp [-0.497, -0.043]` | **`+0.697 pp [+0.520, +0.877]`** | **WIN** (MVTec WIN, VisA **EQUIV**) |
| `V14_128k` vs `V7_w45_256k` | `+1.613 pp [+1.308, +1.925]` | `-0.615 pp [-0.895, -0.340]` | `+0.499 pp [+0.293, +0.705]` | INCONCLUSIVE (MVTec WIN, VisA INCONCLUSIVE) |
| `V14_64k` vs `V7_w45_256k` | `+0.723 pp [+0.393, +1.048]` | `-1.448 pp [-1.809, -1.093]` | `-0.362 pp [-0.603, -0.121]` | INCONCLUSIVE (VisA LOSS) |
| `V14_64k` vs `V7_64k` | `+0.859 pp [+0.624, +1.098]` | `-0.658 pp [-0.916, -0.402]` | `+0.101 pp [-0.077, +0.274]` | EQUIV (MVTec WIN, VisA INCONCLUSIVE) |

---

## 3. Winning Architecture (`V14_final_w55_autohflip_256k` — `255.79 KiB` max raw `SC3B`)

1. **Tri-Hybrid ViT + CNN Feature Representation:**
   - `DINOv2-B/14 reg4` mid-layers `b[5..9]` at `392 px` (`28×28`, coarse-only `3×3` smoothed `0.6*self + 0.4*nb` for context) and `784 px` (`56×56`, razor-sharp).
   - `DINOv3-B/16` mid-layers `b[5..9]` at `896 px` (`56×56`, scale-matched to `DINOv2 @ 784`).
   - `WideResNet50` `layer1 + layer2` (`1:1` L2-balanced, `768-D` at `56×56` on `448 px`) eliminating ViT patch-grid aliasing on surface/texture/micro-edge defects.
2. **Orthogonal Dual-Channel Subspace Bank (`S_minor` + `S_top` Coreset) with Lossless Budget Packing:**
   - `S_minor`: Left-DCT GPTQ INT4 basis (`66/110/134/55` cols when `pos_head` active, `70/118/145/59` when omitted) with regularized minor whitening (`beta=0.5, alpha=0.5`, `use_qr=False`), `sqrt` residual, lossless `ctx_mu`/`pos_mu_a` deduplication, conditional `pos_head` storage, and exact greedy slack top-up.
   - `S_top`: Greedy Farthest-Point Coreset + K-Means (`K=512`, `ctx_dims=32`, packed INT4 at 256 KiB; coarse-only `K=256, ctx_dims=16` at 128 KiB; omitted at 64 KiB so `U_minor` retains high rank) with per-cluster normal radius normalization (`radnorm`) and scale-adaptive `ctx_w`.
3. **0-Byte All-4 Normal-Only Heavy-Tail Calibration (`fit_tail_aware_qcal`):**
   - Pooled normal calibration `spread = max(q90 - q50, (q99.5 - q50) / 2.5)` on held-out `calibration` split — suppresses heavy-tailed metallic/solder specular spikes while leaving thin-tailed texture manifolds untouched.
4. **Tight Pure ViT-Agreement Gated CNN Sharpening (`galpha=0.0, t=1.7, s=0.40, w_cnn=0.55`):**
   - `heatmap = z_vit + w_cnn * sigmoid((z_vit - t)/s) * relu(z_cnn)` — suppresses normal background CNN noise by >97% while delivering full pixel-accurate edge sharpening on defects (`tile 80.51%`, `wood 89.75%`, `carpet 92.94%`, `leather 95.86%`, `cashew 95.02%`, `macaroni1 95.13%`).
5. **Shift-Tolerant `14×14` `MaxCal` Positional Prototype Head (`3×3` window, `pos_mult=1.00, pos_w=0.65`, `N_cal >= 24` finite-sample guard):**
   - Automatically activates via normal-only `r2_shift` gate on rigidly aligned categories (`transistor`, `cable`, `pcb`) with `N_cal >= 24` (preventing small-sample per-cell `max_c` under-estimation on low-shot classes like `toothbrush` `N_cal=12`), and is omitted from the SC3B bank (`0` bytes) when inactive.
6. **Dual-Backbone `GlobalHeadV3` (`v2_deep + v2_early + v3_deep` INT4 PCA residuals; `(12, 8, 12)` @256 KiB, compact `(4, 0, 4)` @128 KiB):**
   - Drives **Dev-27 Image AUROC to `98.722%`** (6/15 MVTec classes at exact **100.0% I-AUROC**).
7. **0-Byte Calibration-Gated Auto-Symmetry H-Flip TTA (`thresh=0.14`):**
   - Strictly normal-only symmetry test on held-out `calibration` plus geometric `pos_gate < 0.25` (computed even when `pos_head` is not stored at 64 KiB); activates consistently on `tile`, `screw`, `wood` ONLY across all 3 budgets (256/128/64 KiB). The gain is `+0.018 pp` `[+0.003, +0.034]` (EQUIV) and it adds a second encoder pass.

---

## 4. Per-Category Highlights (`V14_final_w55_autohflip_256k`, Dev-27)

- **MVTec AD (15 classes — `86.428%` AUPRO@5):**
  - `leather` `95.86%` (I-AUC `100.0%`), `hazelnut` `94.00%` (I-AUC `100.0%`), `pill` `93.01%` (`99.45%`), `carpet` `92.94%` (`99.96%`), `grid` `92.15%` (`99.83%`), `wood` `89.75%` (`99.39%`), `zipper` `89.75%` (`99.87%`), `screw` `87.70%` (`95.45%`), `metal_nut` `86.32%` (`100.0%`), `bottle` `85.76%` (`100.0%`), `capsule` `85.34%` (`96.05%`), `toothbrush` `85.26%` (`100.0%`), `tile` `80.51%` (`100.0%`), `cable` `78.66%` (`96.59%`), `transistor` `59.40%` (`99.46%`).
- **VisA (12 classes — `88.431%` AUPRO@5):**
  - `macaroni1` `95.13%` (`98.29%`), `cashew` `95.02%` (`99.94%`), `candle` `94.98%` (`97.65%`), `macaroni2` `94.84%` (`92.83%`), `capsules` `94.79%` (`99.02%`), `pipe_fryum` `92.95%` (`99.80%`), `pcb1` `91.15%` (`98.14%`), `fryum` `84.57%` (`99.70%`), `chewinggum` `83.81%` (`99.78%`), `pcb3` `82.79%` (`98.05%`), `pcb2` `81.65%` (`98.12%`, AP `49.54%`), `pcb4` `69.49%` (`99.17%`).

---

## 5. Key Artifacts & Reproducibility

- Full iterative lab log (7 iterations + all bugs/fixes): [`ITERATION_LOG.md`](ITERATION_LOG.md)
- Final Dev-27 runner: [`run_v14_dev27_final.py`](run_v14_dev27_final.py)
- Final Dev-27 metrics & bootstrap:
  - [`outputs_v14_final_dev27/macro_summary.csv`](outputs_v14_final_dev27/macro_summary.csv)
  - [`outputs_v14_final_dev27/per_category.csv`](outputs_v14_final_dev27/per_category.csv)
  - [`outputs_v14_final_dev27/bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json)
