# Báo cáo Kết quả Thực nghiệm V6.1 trên Dev-27 (SC203 B+ / v3–v6)

- **Phạm vi đánh giá:** Toàn bộ **Dev-27** (`15` lớp `MVTec AD` tiền xử lý `center-crop` + `12` lớp `VisA` tiền xử lý `full-frame`), fitting thuần normal-only (`build` / `calibration`), zero data leakage.
- **Phần cứng & môi trường:** NVIDIA RTX 5070 Laptop GPU (8 GiB VRAM), venv `D:\APCS\year 2\sc203 Scientific Method\test\cg-mix-experiment\.venv\Scripts\python.exe`, offline weights (`dinov2-base-reg4-block10-fp16.safetensors`, `dinov3-base-block12-fp16.safetensors`).
- **Tệp dữ liệu kiểm chứng:**
  - [outputs_v6_dev27/macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v6_dev27/macro_summary.csv)
  - [outputs_v6_dev27/per_category.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v6_dev27/per_category.csv)
  - [outputs_v6_dev27/bootstrap_verdicts.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v6_dev27/bootstrap_verdicts.json)
  - Báo cáo Hướng 1 & Hướng 2 trước đó: [RESULTS_DIR1_DIR2.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/RESULTS_DIR1_DIR2.md)

---

## 1. Kiểm chứng Tính hợp lệ (Feasibility & Budget) — `outputs_v6_dev27`

Tất cả **6/6 cấu hình V6.1** đều đạt **100% tiêu chuẩn kỹ thuật** trên toàn bộ Dev-27:
- `n_cats = 27` (`15 MVTec AD + 12 VisA`)
- `feasible_ok = 27 / 27`
- `rank_def_cnt = 0` (không có lớp nào bị thiếu hạng ma trận)
- `raw_kib_max <= budget_kib` trên mọi cấu hình có giới hạn bộ nhớ (`<= 256 KiB` và `<= 64 KiB`)

---

## 2. Bảng Tổng hợp Kết quả V6.1 trên Dev-27 (Equal-Dataset Macro `0.5*MVTec + 0.5*VisA`)

| Cấu hình | Budget (KiB) | Raw KiB Eq | Raw KiB Max | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V4_b59_int8_256k` | 256 | 253.15 | 255.55 | 82.663% | 87.208% | 84.935% | **84.190%** | 56.976% | 97.802% |
| `V6_l2norm_s2_full` | ∞ | 168.32 | 210.99 | 82.356% | 87.100% | 84.728% | 83.407% | 57.605% | 97.623% |
| `V6_l2norm_s2_64k` | **64** | **63.97** | **63.97** | **82.699%** | 86.642% | 84.670% | 83.234% | 58.070% | 97.712% |
| `V6_dual_l2_w15_256k` | 256 | 205.51 | 236.93 | 82.624% | 87.208% | 84.916% | 83.386% | 58.536% | 97.651% |
| **`V6_dual_l2_w25_256k`** | 256 | 226.81 | 252.39 | 82.631% | **87.338%** | **84.984%** | 82.934% | 60.471% | 97.717% |
| `V6_dual_l2_w45_256k` | 256 | 250.16 | 255.41 | 79.508% | 86.915% | 83.211% | 79.433% | **63.887%** | **97.983%** |

---

## 3. Tiến trình Phát triển Đầy đủ trên Dev-27 (Từ Baseline tới V6.1)

| Mốc tiến hóa | Budget / Raw Eq | Dev AUPRO@5 | Ghi chú chính |
|---|---|---:|---|
| `top_fp16_full` (Upper-bound `b5..8` FP16) | Unconstrained | 84.069% | Mốc trần FP16 của core `blocks 5..8` |
| `B0_int8_256k` (v3 baseline) | 256 KiB | 83.936% | Baseline int8 256 KiB |
| `S2_gptq_64k` (Hướng 1 — Left-DCT + GPTQ) | 64 KiB | 83.303% | Vượt `+0.597 pp` vs `C1` và `+0.861 pp` vs `C0` |
| `S2W_4060_64k` (Hướng 1 — `S2` + 40/60 split) | 64 KiB (`63.63`) | 83.664% | Vượt `+1.214 pp` vs `C0` tại 64 KiB |
| `S2_gptq_full` (Hướng 1 — `S2` full rank) | Full (`156.14`) | 84.001% | `-0.071 pp` `[-0.105, -0.037]` vs `top_fp16_full` (`EQUIVALENT`) |
| `V4_b59_int8_256k` (Hướng 2 — `blocks 5..9` + 40/60) | 256 KiB (`253.15`) | 84.935% | `+0.990 pp` `[+0.774, +1.208]` vs `B0_int8_256k`; `Pixel AP 56.976%` |
| **`V6_l2norm_s2_64k`** (V6.1 — DINOv2 L2-norm + `S2`) | **64 KiB** (`63.97`) | **84.670%** | Tăng **+1.006 pp** vs `S2W_4060_64k`, thắng cả `V4_b59` trên `MVTec` (`82.699%` vs `82.663%`) với **1/4 dung lượng** |
| **`V6_dual_l2_w25_256k`** (V6.1 — Dual DINOv2+DINOv3) | 256 KiB (`226.81`) | **84.984%** | **Cao nhất toàn bộ về Dev AUPRO@5 (`84.984%`) & VisA (`87.338%`)**, **`Pixel AP` tăng `+3.495 pp` (`60.471%`)**, nhẹ hơn ~26 KiB so với `V4_b59` |
| `V6_dual_l2_w45_256k` (V6.1 — Dual DINOv3 trọng số cao) | 256 KiB (`250.16`) | 83.211% | **`Pixel AP 63.887%`** (`+6.911 pp` vs `V4_b59`) và **`I-AUROC 97.983%`** cao nhất, nhưng bị phạt `MVTec AUPRO@5` ở ảnh mịn (`tile`, `wood`, `transistor`) |

---

## 4. Kết quả Kiểm định Paired Image-Cluster Bootstrap (10,000 lần)

Từ [bootstrap_verdicts.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v6_dev27/bootstrap_verdicts.json) (đơn vị: `pp` trên `AUPRO@5`):

| Phép so sánh | Eq-Macro Δ (pp) | 95% CI (pp) | MVTec Δ (pp) [95% CI] | VisA Δ (pp) [95% CI] | Kết luận AUPRO@5 |
|---|---:|---|---|---|---|
| `V6_dual_l2_w25_256k` vs `top_fp16_full` | **+0.925** | **[+0.600, +1.257]** | +0.820 [+0.288, +1.340] | +1.030 [+0.637, +1.435] | **Vượt rõ trên cả 2 bộ** |
| `V6_dual_l2_w25_256k` vs `V4_b59_int8_256k` | **+0.066** | [-0.215, +0.335] | -0.005 [-0.509, +0.473] | +0.138 [-0.101, +0.376] | Hòa AUPRO@5, thắng mạnh Pixel AP (+3.50 pp) |
| `V6_dual_l2_w15_256k` vs `top_fp16_full` | **+0.847** | **[+0.604, +1.100]** | +0.794 [+0.477, +1.114] | +0.900 [+0.520, +1.295] | **Vượt rõ trên cả 2 bộ** |
| `V6_dual_l2_w15_256k` vs `V4_b59_int8_256k` | -0.012 | [-0.182, +0.154] | -0.032 [-0.271, +0.211] | +0.008 [-0.226, +0.236] | Hòa AUPRO@5, Pixel AP +1.56 pp |
| `V6_l2norm_s2_64k` vs `top_fp16_full` | **+0.600** | **[+0.352, +0.859]** | +0.863 [+0.525, +1.196] | +0.338 [-0.032, +0.725] | **64 KiB vượt cả trần FP16!** |
| `V6_l2norm_s2_64k` vs `V4_b59_int8_256k` | -0.258 | [-0.442, -0.072] | +0.038 [-0.220, +0.287] | -0.554 [-0.824, -0.291] | Hòa trên MVTec, thấp hơn nhẹ trên VisA với 1/4 bộ nhớ |
| `V6_l2norm_s2_full` vs `B0_int8_256k` | **+0.789** | **[+0.537, +1.048]** | +0.565 [+0.263, +0.872] | +1.013 [+0.603, +1.433] | **Vượt rõ trên cả 2 bộ** |
| `V6_l2norm_s2_full` vs `top_fp16_full` | **+0.658** | **[+0.422, +0.905]** | +0.525 [+0.229, +0.829] | +0.790 [+0.415, +1.179] | **Vượt rõ trên cả 2 bộ** |
| `V6_l2norm_s2_full` vs `V4_b59_int8_256k` | -0.201 | [-0.360, -0.046] | -0.300 [-0.501, -0.096] | -0.101 [-0.339, +0.130] | Thấp hơn nhẹ (~0.20 pp), nhưng nhẹ hơn ~85 KiB Eq |
| `V6_dual_l2_w45_256k` vs `V4_b59_int8_256k` | -1.624 | [-2.393, -0.864] | -2.971 [-4.465, -1.499] | -0.277 [-0.716, +0.152] | Không dùng trực tiếp cho AUPRO@5 |

---

## 5. Điểm nổi bật theo Lớp (từ `per_category.csv`)

- **Tại ngân sách siêu nhẹ `64 KiB` (`V6_l2norm_s2_64k`):**
  - `tile`: AUPRO@5 `66.12%` (vs `63.58%` của `V4_b59_256k`, **+2.54 pp**), Pixel AP `73.51%` (**+5.40 pp**).
  - `pill`: AUPRO@5 `91.59%`, Pixel AP `66.25%` (**+3.93 pp** vs `62.32%`).
  - `hazelnut`: AUPRO@5 `89.84%`, Pixel AP `84.71%` (**+4.26 pp** vs `80.45%`).
  - `pcb1`: AUPRO@5 `89.87%`, Pixel AP `83.40%` (**+9.44 pp** vs `73.96%`!).
- **Cấu hình Dual cân bằng `V6_dual_l2_w25_256k`:**
  - Cải thiện mạnh trên các lớp khó của `VisA` & `MVTec`: `pcb4` AUPRO@5 `71.81%` (vs `68.48%`, **+3.33 pp**), `pcb1` `90.17%` (**+1.06 pp**, Pixel AP `82.15%` **+8.19 pp**), `pcb3` `79.67%` (**+0.89 pp**), `macaroni2` `95.45%` (**+1.15 pp**), `screw` `87.79%` (**+1.23 pp**, Pixel AP **+3.97 pp**), `metal_nut` `82.90%` (**+1.27 pp**), `toothbrush` `86.13%` (**+1.20 pp**).
- **Lý do `w45` giảm MVTec AUPRO@5:** `DINOv3-B/16 @ 768` (`48x48` grid) có độ phân giải không gian thô hơn `DINOv2-B/14 @ 784` (`56x56`), nên khi trọng số DINOv3 đạt `0.45`, các lỗi mảnh/cạnh sắc trên `wood` (`61.59%` vs `83.41%`), `transistor` (`48.74%` vs `55.54%`), `tile` (`60.57%` vs `63.58%`), `cable` (`71.71%` vs `75.32%`) bị mất đuôi SmallPRO/AUPRO dù Pixel AP & I-AUROC tăng rất mạnh (`cashew` AP `87.56%` vs `63.66%`, `candle` AP `47.08%` vs `31.75%`, `pcb1` AP `89.43%` vs `73.96%`).

---

## 6. Checkpoint Tạm dừng & Hướng Tiếp theo Khi Về Nhà

Toàn bộ anomaly maps của Dev-27 đã được cache đầy đủ trên đĩa:
- `d:\APCS\year 2\sc203 Scientific Method\test\sc203_v3_v4_experiments\outputs_dev27\maps_cache`
- `d:\APCS\year 2\sc203 Scientific Method\test\sc203_v3_v4_experiments\outputs_v6_dev27\maps_cache`

Các hướng có thể chạy tiếp ngay khi bạn về nhà (không cần trích xuất lại feature cho các thử nghiệm fusion từ cache):
1. **Score Calibration & Fusion trên cache (CPU/rất nhanh):** Thử chuẩn hóa phân phối per-scale (z-score / robust quantile theo normal calibration hoặc log-sum-exp / power-mean) trước khi trộn `DINOv2` + `DINOv3` để giữ nguyên **AUPRO@5 >= 85%** mà vẫn lấy thêm phần lớn mức tăng **`Pixel AP` (+5–7 pp)** và **`I-AUROC`** của `DINOv3`.
2. **Thử `DINOv3 @ 896` (`56x56` tokens, khớp lưới `56x56` của `DINOv2 @ 784`)** nếu muốn loại bỏ độ trễ phân giải không gian giữa `48x48` và `56x56`.
3. **Chốt cấu hình thắng cuộc & chạy Held-out Test** sau khi đóng băng siêu tham số trên Dev-27 (chọn cặp vô địch `<= 256 KiB` = `V6_dual_l2_w25_256k` hoặc fusion cải tiến, và `<= 64 KiB` = `V6_l2norm_s2_64k`).
