# SC203 V4 → V14 Exploratory Multi-Backbone Experiments (`SC203-TriHybrid`)

> [!WARNING]
> **Phân tầng Registry: `Tầng 2A [TEAM-SEPARATE]` — `SC203-TriHybrid` (`V4 → V14`, chủ sở hữu: `MikaelVo639`)**
> - **Tách biệt hoàn toàn khỏi bài báo chính 1-backbone (`SC203-INT4 (S2)` & `SC203-INT8 (B+)` trong [`sc203_bplus/`](../sc203_bplus/README.md)).**
> - **Cảnh báo phạm vi:** Ghép 3 backbone (`DINOv2 + DINOv3 + WideResNet50`, tổng ~309 MiB encoder), chỉnh siêu tham số trên `pilot10 ⊂ Dev-27` và chọn `w=0.55` trên Dev-27; **CHƯA đánh giá bất kỳ tập holdout ngoài nào**. Xem [`../MODEL_REGISTRY.md`](../MODEL_REGISTRY.md).

> **Scope Notice:** Dev-27 exploratory multi-backbone track (`DINOv2 + DINOv3 + WideResNet50`), separate from the single-backbone `SC203 B+ / v3 (S2)` main paper. Hyperparameters were iterated on `pilot10 ⊂ Dev-27`, `w=0.55` was selected on Dev-27, and **no external holdout has been evaluated yet**.

Complete iterative optimization series (V4 → V14) strictly under the SC203 training-free, normal-only (`build` + held-out `calibration`), raw uncompressed `SC3B <= 256 KiB` budget protocol.

## Key Documents
- **Final Dev-27 Report (27/27 classes + 10k bootstrap):** [`RESULTS_FINAL_OPTIMIZED.md`](RESULTS_FINAL_OPTIMIZED.md)
- **Full 7-Iteration Lab Log (V8 → V14 + all bugs/fixes):** [`ITERATION_LOG.md`](ITERATION_LOG.md)
- **Prior Milestones:** [`RESULTS_V7_FINAL.md`](RESULTS_V7_FINAL.md), [`RESULTS_V6_FINAL.md`](RESULTS_V6_FINAL.md), [`RESULTS_DIR1_DIR2.md`](RESULTS_DIR1_DIR2.md)

## Final Dev-27 Headline (`V14_final_w55_autohflip_256k`, `254.71 KiB` max raw SC3B, `27/27` feasible, `0` rank_def)
- **Dev-27 Equal-Dataset Macro AUPRO@5:** **`87.313%`** (`MVTec 86.209%`, `VisA 88.417%`)
  - **`+1.135 pp`** `95% CI [+0.911, +1.365]` vs `V7_dual_v3b59_896_w45_256k` (`86.183%`)
  - **`+2.346 pp`** `95% CI [+2.077, +2.619]` vs `V4_b59_int8_256k` (`84.935%`, for `autohflip_256k` `87.281%`)
  - **`+3.204 pp`** `95% CI [+2.867, +3.547]` vs `top_fp16_full` (`84.069%`, ~1–2 MiB uncompressed)
- **Dev-27 SmallPRO@5:** **`85.784%`** (`+0.86 pp` vs V7, `+1.59 pp` vs V4)
- **Dev-27 Pixel AP:** **`64.082%`** (`64.121%` for `V14_final_autohflip_256k` at `w=0.48`, `+2.97 / +3.01 pp` vs V7, `+7.11 / +7.15 pp` vs V4)
- **Dev-27 Image AUROC:** **`98.733%`** (`+0.81 pp` vs V7; 6/15 MVTec classes at `100.0%`, plus `carpet` at `99.96%`)

## Reproducing Locally
Run from the repository root (`sc203-subspace-compression/`) so `sc203_bplus` is imported directly from the official root package:
```powershell
$env:PYTHONPATH = ".;sc203_v3_v4_experiments"
python sc203_v3_v4_experiments/test_v14_dev27.py
python sc203_v3_v4_experiments/run_v14_dev27_final.py --scope dev27 --batch-size 4
```
*(Requires `timm` + `safetensors`, offline encoder weights `dinov2-base-reg4-block10-fp16.safetensors`, `dinov3-base-block12-fp16.safetensors`, `wide-resnet50-layer1-layer2-fp16.safetensors`, raw MVTec AD / VisA datasets, and the 30 locked split manifests from `legacy_handoff/`. Note: running `pytest sc203_v3_v4_experiments/` locally without `timm` will fail collection on test modules importing `sc203_bplus.features`.)*
