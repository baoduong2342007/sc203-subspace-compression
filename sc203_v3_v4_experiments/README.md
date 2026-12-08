# SC203 V4 → V14 Breakthrough Experiments (Tri-Hybrid ViT+CNN, Dual-Channel Coreset, Heavy-Tail QCal)

Complete iterative optimization series (V4 → V14) with training-free banks fitted on normal images (`build` + `calibration`) and raw uncompressed `SC3B <= 256 KiB`. Settings were chosen on Dev test labels; V14 has not been run on a blind dataset.

## Key Documents
- **Audit tables recomputed from the committed files:** [`audit_v14/`](audit_v14/) (`exp_audit_v14.py`)
- **Final Dev-27 Report (27/27 classes + 10k bootstrap):** [`RESULTS_FINAL_OPTIMIZED.md`](RESULTS_FINAL_OPTIMIZED.md)
- **Full 7-Iteration Lab Log (V8 → V14 + all bugs/fixes):** [`ITERATION_LOG.md`](ITERATION_LOG.md)
- **Prior Milestones:** [`RESULTS_V7_FINAL.md`](RESULTS_V7_FINAL.md), [`RESULTS_V6_FINAL.md`](RESULTS_V6_FINAL.md), [`RESULTS_DIR1_DIR2.md`](RESULTS_DIR1_DIR2.md)

## Final Dev-27 Headline (`V14_final_w55_autohflip_256k`, `254.71 KiB` max raw SC3B, `27/27` feasible, `0` rank_def)
- **Dev-27 Equal-Dataset Macro AUPRO@5:** **`87.313%`** (`MVTec 86.209%`, `VisA 88.417%`)
  - **`+1.135 pp`** `95% CI [+0.911, +1.365]` vs `V7_dual_v3b59_896_w45_256k` (`86.183%`)
  - **`+2.346 pp`** `95% CI [+2.077, +2.619]` vs `V4_b59_int8_256k` (`84.935%`, for `autohflip_256k` `87.281%`)
  - **`+3.204 pp`** `95% CI [+2.867, +3.547]` vs `top_fp16_full` (`84.069%`, ~1–2 MiB uncompressed; for `autohflip_256k`)
- **Dev-27 SmallPRO@5:** **`85.784%`** (`+0.86 pp` vs V7: MVTec `+2.45`, VisA `−0.73`; at 64 KiB V14 is below V7 by `0.45 pp`)
- **Dev-27 Pixel AP:** **`64.121%`** (`V14_final_autohflip_256k`, `+3.01 pp` vs V7, `+7.15 pp` vs V4)
- **Dev-27 Image AUROC:** **`98.733%`** (`+0.81 pp` vs V7; 7/15 MVTec classes at `100.0%`)

## Reproducing Locally
Run from the repository root (`sc203-subspace-compression/`) so `sc203_bplus` is imported directly from the official root package:
```powershell
$env:PYTHONPATH = ".;sc203_v3_v4_experiments"
python sc203_v3_v4_experiments/test_v14_dev27.py
python sc203_v3_v4_experiments/run_v14_dev27_final.py --scope dev27 --batch-size 4
```
Other machines: set `SC203_MVTEC_ROOT`, `SC203_VISA_ROOT`, `SC203_DINOV2_PATH`, `SC203_DINOV3_PATH`, `SC203_WRN50_PATH`. Manifests are read from `legacy_handoff/` and checked against `protocol_v3.json`.

Small-defect bootstrap on saved maps (CPU):
```powershell
python sc203_v3_v4_experiments/exp_small_bootstrap.py V14_final_autohflip_64k sc203_v3_v4_experiments/outputs_v14_final_dev27/maps_cache V7_dual_v3b59_896_w35_64k sc203_v3_v4_experiments/outputs_v7_dev27/maps_cache --out sc203_v3_v4_experiments/audit_v14/small_64k.json
```
*(Requires offline encoder weights `dinov2-base-reg4-block10-fp16.safetensors`, `dinov3-base-block12-fp16.safetensors`, `wide-resnet50-layer1-layer2-fp16.safetensors`, raw MVTec AD / VisA datasets, and the 30 locked split manifests from `legacy_handoff/`.)*
