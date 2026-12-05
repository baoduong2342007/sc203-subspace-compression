# `visa_v2_fg_lab` — Khử False Positive Nền Bẩn & Hiệu Chuẩn Có Chặn trên VisA (v2)

Thư mục thí nghiệm độc lập phát triển tiếp từ chẩn đoán `visa_fp_lab` (đặc biệt từ phát hiện `GOOD #81` trên `pcb2`): giữ nguyên khả năng xóa nền sáng giả trên thân vật thể bình thường, đồng thời chặn khuếch đại nhiễu bụi/xước trên mặt bàn nền và kiểm toán minh bạch tỉ lệ mất vùng lỗi GT.

## Các ý tưởng chính (4 Cell thí nghiệm gọn sạch)
1. **Cell 1 — Baseline `SC203 B+` & Cache Memmap:** Hỗ trợ chạy nhanh `pcb2_fast` (1 lớp), `pilot4` (`pcb2, pcb4, macaroni2, candle`) hoặc `full12` (đủ 12 lớp VisA), tái sử dụng cache FP16 `/content/visa_cache`.
2. **Cell 2 — Bounded Conditional Calibration:** So sánh trực diện trên cùng 1 Global PCA giữa `Unfloored` vs **`Floored (alpha=0.5)`** vs **`Shift-Only (p95)`**, kèm truy vết tọa độ thực `56×56` cho `GOOD #81`.
3. **Cell 3 — Unsupervised DINOv2 Foreground Mask + Kiểm toán GT:** Kết hợp `PC1-Otsu` + `Border-Route` + `PCB Occupancy`, so sánh `NoMask (gamma=1.0)` vs `SoftFG (gamma=0.2)` vs `HardFG (gamma=0.0)` trên phần dương `max(M, 0)` sau blur; kiểm toán tỉ lệ FP nằm ở nền và số vùng lỗi GT bị lọt ngoài mask.
4. **Cell 4 (Tùy chọn) — Heavyweight Challengers:** `3×3`-Pooled Multi-Scale INT8 Coreset kNN (`4,096` / `16,384`) + `Floored Cal` + `SoftFG` + Position-Aware PCB + True Gaussian (`k=13, sigma=2`) + Hybrid PCA+Coreset.

## Cấu trúc thư mục
- `VisA_Foreground_FP_Lab.ipynb`: Notebook chạy trên Google Colab (L4/T4 GPU).
- `foreground.py`, `calibration.py`, `detectors.py`, `features.py`, `metrics.py`, `diagnostics.py`, `pipeline.py`: Mã nguồn mô hình & pipeline.
- `manifests/visa/*.json`: 12 manifest khóa gốc của VisA.
- `tests/test_visa_v2_fg_lab.py`: Bộ unit test kiểm chứng calibration, foreground mask và coreset kNN.
- `build_v2_bundle.py`: Script đóng gói `visa_v2_fg_lab_bundle.zip` cho Colab.

## Chạy Unit Test & Đóng gói Bundle

```powershell
py -m pytest -v visa_v2_fg_lab/tests/test_visa_v2_fg_lab.py
py visa_v2_fg_lab/build_v2_bundle.py
```
