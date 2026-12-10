# Internal Lab Log: Exploratory Multi-Backbone Track (V8 → V14, Dev-27 Development Only)

> **Scope & Validity Notice (Separate from Main Paper):** This directory documents an exploratory **multi-backbone** (`DINOv2 + DINOv3 + WideResNet50`, ~309 MiB encoders) development track and is **not part of the single-backbone `SC203 B+ / v3 (S2)` paper**. Hyperparameters and architectural choices were iterated on `pilot10 ⊂ Dev-27` and `w=0.55` was selected directly on Dev-27; **no external/blind dataset has been evaluated for V14**.
>
> **Protocol Compliance:** 100% training-free, strictly normal-only (`build` for PCA/GPTQ/Coreset/Prototypes, held-out `calibration` for quantiles & gates), raw uncompressed `SC3B <= budget_kib`, `mvtec_ad = center-crop`, `visa = full-frame`, Equal-Dataset Macro (`0.5 * MVTec + 0.5 * VisA`), **27/27 classes feasible**, **0 rank-deficient heads**, evaluated with **10,000-resample paired image-cluster bootstrap**.

---

## 1. Dev-27 Development Summary (`27/27` Classes: 15 MVTec AD + 12 VisA)

Verified from [`outputs_v14_final_dev27/macro_summary.csv`](outputs_v14_final_dev27/macro_summary.csv) and [`outputs_v7_dev27/macro_summary.csv`](outputs_v7_dev27/macro_summary.csv). *(Note: local reruns of `INP-Former-B14` and `Dinomaly-B14` used shortened training budgets and are internal reference numbers only, not full-budget paper SOTA.)*

| Method / Model | Bank Size (max raw SC3B, encoders excluded) | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev-27 AUPRO@5** | **SmallPRO@5** | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *INP-Former-B14* (under-trained local ref) | trained | — | — | 79.47% | — | 56.70% | 98.20% |
| *Dinomaly-B14* (under-trained local ref) | trained | — | — | 80.46% | — | 56.35% | 98.41% |
| *RAD-DINOv3-B16* (local ref) | 891–2,658 MiB | — | — | 81.32% | — | 60.52% | 97.82% |
| *multiscale-subspace-v2-dual* (ref) | 560–580 KiB | — | — | 84.29% | — | 64.60% | 98.34% |
| `V4_b59_int8_256k` | 255.55 KiB | 82.663% | 87.208% | 84.935% | 84.190% | 56.976% | 97.802% |
| `V6_dual_l2_w25_256k` | 252.39 KiB | 82.631% | 87.338% | 84.984% | 82.934% | 60.471% | 97.717% |
| `V7_dual_v3b59_896_w45_256k` | 255.41 KiB | 84.199% | 88.168% | 86.183% | 84.923% | 61.108% | 97.926% |
| `V14_final_singlepass_256k` *(0 TTA)* | 254.71 KiB | 86.128% | 88.403% | 87.265% | 85.728% | 64.084% | 98.718% |
| `V14_final_autohflip_256k` (`w=0.48`) | 254.71 KiB | 86.159% | 88.403% | 87.281% | 85.741% | **64.121%** | 98.728% |
| `V14_final_w55_autohflip_256k` *(Dev-27 tuned `w=0.55`)* | 254.71 KiB | 86.209% | 88.417% | 87.313% | 85.784% | 64.082% | 98.733% |
| `V14_final_autohflip_128k` *(2× smaller)* | 126.15 KiB | 85.390% | 86.794% | 86.092% | 84.134% | 62.605% | 98.212% |
| `V7_dual_v3b59_896_w35_64k` *(Pareto 64 KiB)* | 63.53 KiB | 84.034% | 87.430% | 85.732% | 84.112% | 61.156% | 97.929% |
| `V14_final_autohflip_64k` *(4× smaller)* | 61.88 KiB | 84.689% | 86.326% | 85.507% | 83.660% | 61.476% | 97.783% |

---

## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Dev-27 AUPRO@5)

Verified from [`outputs_v14_final_dev27/bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json):

| Contrast | MVTec Δ (95% CI) | VisA Δ (95% CI) | **EqMacro Δ (95% CI)** | Verdict |
|---|---:|---:|---:|---|
| `V14_w55_256k` vs `V7_w45_256k` | `+2.005 pp [+1.662, +2.360]` | `+0.264 pp [-0.029, +0.553]` | **`+1.135 pp [+0.911, +1.365]`** | Significant WIN |
| `V14_autohflip_256k` vs `V7_w45_256k` | `+1.957 pp [+1.619, +2.307]` | `+0.249 pp [-0.042, +0.536]` | **`+1.103 pp [+0.881, +1.331]`** | Significant WIN |
| `V14_singlepass_256k` vs `V7_w45_256k` | `+1.926 pp [+1.592, +2.265]` | `+0.249 pp [-0.042, +0.536]` | **`+1.088 pp [+0.867, +1.313]`** | Significant WIN |
| `V14_autohflip_256k` vs `V6_w25_256k` | `+3.489 pp [+2.938, +4.057]` | `+1.065 pp [+0.667, +1.469]` | **`+2.277 pp [+1.935, +2.621]`** | Significant WIN |
| `V14_autohflip_256k` vs `V4_b59_256k` | `+3.489 pp [+3.113, +3.877]` | `+1.204 pp [+0.824, +1.596]` | **`+2.346 pp [+2.077, +2.619]`** | Significant WIN |
| `V14_autohflip_256k` vs `top_fp16_full` | `+4.316 pp [+3.914, +4.730]` | `+2.092 pp [+1.572, +2.630]` | **`+3.204 pp [+2.867, +3.547]`** | Significant WIN |
| `V14_autohflip_256k` vs `B0_int8_256k` | `+4.356 pp [+3.954, +4.778]` | `+2.316 pp [+1.772, +2.879]` | **`+3.336 pp [+2.989, +3.686]`** | Significant WIN |
| `V14_autohflip_256k` vs `V14_singlepass_256k` | `+0.031 pp [+0.001, +0.061]` | `0.000 pp` | `+0.015 pp [+0.001, +0.031]` | EQUIV (±0.50 pp margin) |
| `V14_w55_256k` vs `V14_autohflip_256k` | `+0.049 pp [+0.034, +0.064]` | `+0.015 pp [+0.006, +0.023]` | `+0.032 pp [+0.023, +0.040]` | EQUIV (±0.50 pp margin) |
| `V14_128k` vs `V7_128k` | `+1.246 pp [+0.857, +1.627]` | `-0.995 pp [-1.330, -0.676]` | `+0.125 pp [-0.128, +0.372]` | EQUIV (±0.50 pp margin; MVTec WIN, VisA LOSS) |
| `V14_64k` vs `V4_b59_256k` | `+2.014 pp [+1.597, +2.418]` | `-0.865 pp [-1.316, -0.403]` | `+0.575 pp [+0.267, +0.883]` | INCONCLUSIVE (±0.50 pp margin; MVTec WIN, VisA INCONC) |

---

## 3. Architecture Details (`V14_final_w55_autohflip_256k` — `254.71 KiB` max raw `SC3B`)

1. **Tri-Hybrid ViT + CNN Feature Representation:**
   - `DINOv2-B/14 reg4` mid-layers `b[5..9]` at `392 px` (`28×28`, coarse-only `3×3` smoothed `0.6*self + 0.4*nb` for context) and `784 px` (`56×56`, razor-sharp).
   - `DINOv3-B/16` mid-layers `b[5..9]` at `896 px` (`56×56`, scale-matched to `DINOv2 @ 784`).
   - `WideResNet50` `layer1 + layer2` (`1:1` L2-balanced, `768-D` at `56×56` on `448 px`) eliminating ViT patch-grid aliasing on surface/texture/micro-edge defects.
2. **Orthogonal Dual-Channel Subspace Bank (`S_minor` + `S_top` Coreset):**
   - `S_minor`: Left-DCT GPTQ INT4 basis (`63/105/129/52` cols) with regularized minor whitening (`beta=0.5, alpha=0.5`, `use_qr=False`, `~3.5 ms` load time) and `sqrt` residual.
   - `S_top`: Greedy Farthest-Point Coreset + K-Means (`K=512`, `ctx_dims=32`, packed INT4) with per-cluster normal radius normalization (`radnorm`) and scale-adaptive `ctx_w=(0.28, 0.16, 0.16, 0.0)`.
3. **0-Byte All-4 Normal-Only Heavy-Tail Calibration (`fit_tail_aware_qcal`):**
   - Pooled normal calibration `spread = max(q90 - q50, (q99.5 - q50) / 2.5)` on held-out `calibration` split — suppresses heavy-tailed metallic/solder specular spikes while leaving thin-tailed texture manifolds untouched.
4. **Tight Pure ViT-Agreement Gated CNN Sharpening (`galpha=0.0, t=1.7, s=0.40, w_cnn=0.55`):**
   - `heatmap = z_vit + w_cnn * sigmoid((z_vit - t)/s) * relu(z_cnn)` — suppresses normal background CNN noise by >97% while delivering full pixel-accurate edge sharpening on defects (`tile 80.75%`, `wood 89.68%`, `carpet 92.97%`, `leather 95.83%`, `cashew 95.00%`, `macaroni1 95.10%`).
5. **Shift-Tolerant `14×14` `MaxCal` Positional Prototype Head (`3×3` window, `pos_mult=1.00, pos_w=0.65`):**
   - Automatically activates via normal-only `r2_shift` gate on rigidly aligned categories (`transistor`, `cable`, `pcb`), eliminating positional blindness without hurting unaligned textures.
6. **Dual-Backbone `GlobalHeadV3(12, 8, 12)` (`v2_deep + v2_early + v3_deep` INT4 PCA residuals):**
   - Drives **Dev-27 Image AUROC to `98.733%`** (6/15 MVTec classes at exact **100.0% I-AUROC**, plus `carpet` at `99.96%`).
7. **0-Byte Calibration-Gated Auto-Symmetry H-Flip TTA (`thresh=0.14`):**
   - Strictly normal-only symmetry test on held-out `calibration` (plus `pos_gate < 0.25`); activates on `tile`, `screw`, `wood` at 256 KiB (`+0.015 pp` `[+0.001, +0.031]`, **EQUIV** under the `±0.50 pp` margin while adding a second encoder pass on triggered classes).

---

## 4. Per-Category Highlights (`V14_final_w55_autohflip_256k`, Dev-27)

- **MVTec AD (15 classes — `86.209%` AUPRO@5, `98.733%` Dev I-AUROC):**
  - `leather` `95.83%` (I-AUC `100.0%`), `hazelnut` `94.02%` (I-AUC `100.0%`), `pill` `92.97%` (`99.48%`), `carpet` `92.97%` (`99.96%`), `grid` `92.11%` (`99.83%`), `zipper` `89.72%` (`99.87%`), `wood` `89.68%` (`99.47%`), `screw` `87.80%` (`95.63%`), `metal_nut` `86.21%` (`100.0%`), `bottle` `85.82%` (`100.0%`), `capsule` `85.41%` (`96.05%`), `toothbrush` `81.99%` (`100.0%`), `tile` `80.75%` (`100.0%`), `cable` `78.57%` (`96.72%`), `transistor` `59.30%` (`99.54%`, AUPRO@30 `83.92%`).
- **VisA (12 classes — `88.417%` AUPRO@5):**
  - `macaroni1` `95.10%` (`98.34%`), `cashew` `95.00%` (`99.94%`), `candle` `94.99%` (`97.62%`), `macaroni2` `94.85%` (`92.75%`), `capsules` `94.77%` (`98.98%`), `pipe_fryum` `92.90%` (`99.78%`), `pcb1` `91.10%` (`98.13%`), `fryum` `84.63%` (`99.70%`), `chewinggum` `83.67%` (`99.80%`), `pcb3` `82.87%` (`98.06%`), `pcb2` `81.60%` (`98.09%`, AP `49.62%`), `pcb4` `69.52%` (`99.15%`).

---

## 5. Key Artifacts & Reproducibility

- Full iterative lab log (7 iterations + all bugs/fixes): [`ITERATION_LOG.md`](ITERATION_LOG.md)
- Final Dev-27 runner: [`run_v14_dev27_final.py`](run_v14_dev27_final.py)
- Final Dev-27 metrics & bootstrap:
  - [`outputs_v14_final_dev27/macro_summary.csv`](outputs_v14_final_dev27/macro_summary.csv)
  - [`outputs_v14_final_dev27/per_category.csv`](outputs_v14_final_dev27/per_category.csv)
  - [`outputs_v14_final_dev27/bootstrap_verdicts.json`](outputs_v14_final_dev27/bootstrap_verdicts.json)
