# SC203 — Training-Free Subspace Compression & Anomaly Localization

Kho mã nguồn và kết quả thực nghiệm của dự án **SC203**, tập trung vào nén bộ nhớ tham chiếu cho các bộ dò bất thường công nghiệp *training-free* (không huấn luyện lại mạng nơ-ron) trên backbone **DINOv2** đóng băng, kèm các nhánh thí nghiệm hiệu chuẩn và giảm False Positive.

## Cấu trúc thư mục chính

| Thư mục | Mô tả | Tài liệu / Nhận xét đi kèm |
| :--- | :--- | :--- |
| **`sc203_bplus/`** | **Mô hình chính:** `SC203 B+` (`adaptive-INT8`) & bản siêu nén `v3` (`2D-DCT-INT4`), đầy đủ Stage 0 → Stage 5 (49 lớp / 6 bộ dữ liệu) + kết quả định lượng CSV/JSON trong `sc203_bplus/results/`. | [`sc203_bplus/README.md`](sc203_bplus/README.md), [`BAO_CAO_DE_HIEU_SC203.md`](sc203_bplus/docs/BAO_CAO_DE_HIEU_SC203.md), [`TONG_KET_SC203_BPLUS_FINAL.md`](sc203_bplus/docs/TONG_KET_SC203_BPLUS_FINAL.md), báo cáo từng Stage trong `sc203_bplus/docs/`. |
| **`sc203_cal_lab/`** | **Nhánh thí nghiệm Hướng 1:** Compact Shrinkage-Reanchored Conditional Calibration trên Dev-27 (15 MVTec AD + 12 VisA), giữ nguyên chuẩn parity `SC203 B+` dưới trần `≤ 256 KiB`. | [`sc203_cal_lab/README_SC203_CAL_LAB.md`](sc203_cal_lab/README_SC203_CAL_LAB.md) |
| **`visa_fp_lab/`** | **Nhánh thí nghiệm VisA FP v1:** Chẩn đoán 5 nguyên nhân gốc gây False Positive trên VisA và thử nghiệm hiệu chuẩn điều kiện / Local Mixture PCA / Stratified Coreset kNN. | [`visa_fp_lab/README_VISA_FP_LAB.md`](visa_fp_lab/README_VISA_FP_LAB.md) |
| **`visa_v2_fg_lab/`** | **Nhánh thí nghiệm VisA FP v2:** Hiệu chuẩn có chặn (`Floored` / `Shift-Only`) + Unsupervised DINOv2 Foreground Mask (`SoftFG` / `HardFG`) kèm kiểm toán vùng GT. | [`visa_v2_fg_lab/README_VISA_V2_FG_LAB.md`](visa_v2_fg_lab/README_VISA_V2_FG_LAB.md) |
| **`legacy_handoff/`** | **Lưu trữ các chặng tiền nhiệm (Chặng 0–3):** PatchCore nén, Hybrid CNN–ViT (`models/`), Multiscale-Subspace `v1/v2`, tài liệu PDF và 30 manifest khóa gốc dùng chung. | [`THAM_DINH_KHOA_HOC_VA_KHA_NANG_CONG_BO_SC203.md`](legacy_handoff/THAM_DINH_KHOA_HOC_VA_KHA_NANG_CONG_BO_SC203.md), [`REVIEW_KET_QUA_VA_BAO_CAO.md`](legacy_handoff/REVIEW_KET_QUA_VA_BAO_CAO.md), [`HANDOFF_CHO_TEAMMATE.md`](legacy_handoff/HANDOFF_CHO_TEAMMATE.md) |

## Chạy toàn bộ Unit Tests

```powershell
py -m pytest -v sc203_bplus/tests sc203_cal_lab/tests visa_fp_lab/tests visa_v2_fg_lab/tests
```

## Lưu ý về dữ liệu cục bộ không push lên Git
- Toàn bộ ảnh kết quả `.png` (bao gồm biểu đồ trong `results/figures/` và hơn 10.000 ảnh heatmap định tính trong `sc203_bplus/results/qualitative_maps/`), các file mảng nặng `.npz` / `.npy`, và các gói `.zip` đóng gói cho Colab đều được cấu hình bỏ qua trong `.gitignore` để giữ repo nhẹ và gọn.
