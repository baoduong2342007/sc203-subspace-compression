# Kiểm toán Công bố & Đối chứng SOTA (`Multiscale-Subspace v2` · 5 Bộ Dữ liệu × 5 Seeds · Đồng chuẩn FP16)

Bản kiểm toán tổng hợp kết quả thử nghiệm đầy đủ **4 phương án cải tiến (`PA 1`, `PA 2`, `PA 3a/3b`, `PA 4`)**, khóa mô hình thắng **`Multiscale-Subspace v2`** (`480 / 480` bank `v2` trên **5 bộ dữ liệu × 5 seeds × 3 bậc**), mở rộng sang bộ dữ liệu mù thứ 5 (**BTAD — 19 mô hình**), hoàn tất **audit hội tụ `SuperSimpleNet-WRN50` & `RD4AD-200ep`**, **kiểm toán mask gốc `512×512` VisA**, **profiling đồng chuẩn FP16 (`3 trials`)**, và đóng gói thư viện độc lập [multiscale-subspace-public](05_MULTISCALE_SUBSPACE_PUBLIC_README_EN.md).

Chi tiết đầy đủ xem tại [MULTISCALE_SUBSPACE.md](03_MULTISCALE_SUBSPACE_V2_CHI_TIET.md) và [REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md](02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md) *(thư mục `models` nguyên vẹn 100%)*.

![Biên Pareto Hiệu năng vs Tài nguyên FP16 trên VisA](assets/multiscale-pareto.png)

---

## 1. Kết luận Chọn Phương án Tốt nhất (`PA 1 + PA 2 + PA 3a`, Kiểm chứng theo `PA 4`)

- **Loại bỏ `PA 3b` (`ROI-Zoom K=2`):** Dù nhanh hơn `~2×` (`21,4–30,4 ms`), nhưng `Small-AUPRO@0.05` giảm mạnh **`-13,80 pp`** đến **`-15,03 pp`** (`81,84% -> 66,81%` VisA; `84,91% -> 71,11%` MVTec) vì lỗi `1 px` không lộ đỉnh trên bản đồ thô `392 px`.
- **Tổ hợp thắng `Multiscale-Subspace v2 = PA 1 + PA 2 + PA 3a` (`0 B` trọng số encoder thêm):**
  1. **`PA 1`:** Trung bình dày 5 block `V2_BLOCKS = (5,6,7,8,9)` + hiệu chỉnh co cụm `alpha = 0,16` + làm mượt tách biến `0,75·raw + 0,25·blur(k=3, σ=2.0)`.
  2. **`PA 2`:** Rút thêm 2 block nông `(1,3)` (`mean+std`) + sâu `(5..9)` (`prefix+patch`) trong cùng 1 pass `392 px`, 2 PCA `INT8` (`k_deep=14, k_early=10`) + đa phân vị (`0,2%/1%/3%`) + `softplus` upper-tail.
  3. **`PA 3a`:** Chiếu subspace bằng **FP16 TensorCore GEMM** + khai triển chuẩn bình phương thay `torch.cdist`.
- **Hiệu quả trên 5 bộ dữ liệu × 5 seeds (`v2`):**
  - **`v2-B/14`** *(flagship cân bằng, `364–468 KiB/lớp`, `248,3 MiB` VRAM)*: **`81,98%`** SmallPRO@5 VisA (`12/12` thắng `Dinomaly-B/14`, `Holm p = 0,00293`; `I-AUROC` **`96,89%`**), **`85,06%`** SmallPRO@5 MVTec (`99,13%` I-AUROC), **`93,35%`** KolektorSDD2 mù, **`54,79%`** Magnetic Tile mù, và **#1 SmallPRO@5 (`53,16%`) / #1 PRO@30 (`86,23%`)** trên **BTAD mù** (`+9,11 pp` SP5 trước `Dinomaly-B/14`, `+3,12 pp` trước `RAD-DINOv3`).
  - **`v2-S/14`** *(siêu nhẹ, `35,31 MiB` encoder, `131–174 KiB/lớp`, `107,4 MiB` VRAM)*: **`79,67%`** SmallPRO@5 VisA (`95,77%`), **`82,46%`** MVTec (`98,39%`), **#1 `I-AUROC` (`97,73%`)** trên BTAD mù.
  - **`v2-Dual`** *(tối ưu `Pixel AP`, `489–595 KiB/lớp`)*: **`56,66%` `Pixel AP` (`97,24%` I-AUROC)** trên VisA và **#1 `Pixel AP` (`73,11%`)** trên BTAD mù.

---

## 2. Kiểm chứng Bổ sung (`512×512` VisA · `SuperSimpleNet` & `RD4AD-200ep`)

1. **Mask `512×512` VisA ([visa_highres_mask_512.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/visa_highres_mask_512.csv)):** `v2-B/14` đạt **`83,44%` SmallPRO@5 · `96,94%` PRO@30 · `47,67%` Pixel AP**, thắng `Dinomaly-B/14` (`75,83% / 95,36% / 47,11%`) và `SubspaceAD-B/14` (`75,47%`) trên cả 4 chỉ số.
2. **Audit `SuperSimpleNet` & `RD4AD-200ep` ([full_budget_cnn_audit.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/full_budget_cnn_audit.csv)):** Khi train đủ `1.000–1.200` steps trên `bottle`, `screw`, `kolektor`, `candle`, `RD4AD-200ep` vẫn kém `v2-B/14` từ `5,8` tới `29,4 pp` ở `SmallPRO@5` và nặng **`122,55 MiB/lớp`**.

---

## 3. Liên kết Tệp Kiểm chứng (`0` `NaN` toàn hệ thống)

- [multiscale-subspace-public/README.md](05_MULTISCALE_SUBSPACE_PUBLIC_README_EN.md) · [REPORT_VI.md](04_MULTISCALE_SUBSPACE_PUBLIC_REPORT_VI.md)
- [MULTISCALE_SUBSPACE.md](03_MULTISCALE_SUBSPACE_V2_CHI_TIET.md) · [REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md](02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md)
- [v1_vs_v2_5seed_comparison.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/v1_vs_v2_5seed_comparison.csv) · [btad_macro_summary.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/btad_macro_summary.csv) · [full_budget_cnn_audit.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/full_budget_cnn_audit.csv) · [resource_profile_summary.csv](../KET_QUA_CHAY/01_bang_tong_hop_chinh/resource_profile_summary.csv)
