# Báo cáo Kết quả Đột phá V7 trên Toàn bộ Dev-27 (SC203 B+ / v3–v7)

- **Phạm vi đánh giá:** Toàn bộ **Dev-27** (`15` lớp `MVTec AD` tiền xử lý `center-crop` + `12` lớp `VisA` tiền xử lý `full-frame`), fitting thuần normal-only (`build` split), không dùng test images/masks trong bất kỳ khâu fit hay quantization nào.
- **Môi trường & trọng số:** NVIDIA RTX 5070 Laptop GPU (8 GiB VRAM), venv `D:\APCS\year 2\sc203 Scientific Method\test\cg-mix-experiment\.venv\Scripts\python.exe`, trọng số offline `dinov2-base-reg4-block10-fp16.safetensors` và `dinov3-base-block12-fp16.safetensors`.
- **Tệp dữ liệu kiểm chứng:**
  - Pilot 10 lớp V7: [outputs_v7_pilot10/macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_pilot10/macro_summary.csv), [outputs_v7_pilot10/per_category.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_pilot10/per_category.csv)
  - Dev-27 V7 chính thức: [outputs_v7_dev27/macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_dev27/macro_summary.csv), [outputs_v7_dev27/per_category.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_dev27/per_category.csv), [outputs_v7_dev27/bootstrap_verdicts.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_dev27/bootstrap_verdicts.json)
  - Các báo cáo giai đoạn trước: [RESULTS_DIR1_DIR2.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/RESULTS_DIR1_DIR2.md), [RESULTS_V6_FINAL.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/RESULTS_V6_FINAL.md)

---

## 1. Ý tưởng Cốt lõi của V7 (Kết hợp 3 Cải tiến & Kết quả Ablation trên Pilot-10)

Từ phân tích thất bại của `V6_dual_l2_w45` (khi `DINOv3-B/16` dùng `blocks [5, 8, 11] @ 768 px` — tức lưới `48×48` bị pha trộn ngữ nghĩa ở `block 11` và lệch pha không gian với lưới `56×56` của `DINOv2 @ 784 px`), **V7** được kiểm chứng trên `pilot10` (`5 MVTec AD + 5 VisA` khó) với 3 thay đổi trong [run_v7_breakthrough.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/run_v7_breakthrough.py):
1. **DINOv3-B/16 Mid-Layers `b5..9 @ 896 px` + `matched_minor` scaling:** Dùng `blocks [5, 6, 7, 8, 9]` tại `896 px` cho lưới `56×56 = 3,136` tokens khớp **1:1** với `DINOv2-B/14 @ 784 px`, và chuẩn hóa phương sai dư phân tích theo đúng `m` vector riêng giữ lại (`sp.evals[dim - m : dim].sum()`). Trên `pilot10`, thay đổi này nâng `Dev AUPRO@5` từ `77.016%` (V6.1) lên **`78.771%`** (`+1.860 pp` so với `V4_b59_int8_256k` `76.912%`, riêng `tile +7.06 pp`, `wood +3.06 pp`, `pcb3 +3.04 pp`, `pcb4 +2.28 pp`, `pcb2 +1.97 pp`, `cable +1.94 pp`).
2. **Regularized Minor Whitening (`beta=0.5, alpha=0.5`, `use_qr=False`):** Nạp trọng số Shrinkage Mahalanobis `(lam_j + 0.5*mean(lam_m))^(-0.5)` vào `SC3B` `extra_arrays`, bỏ bước QR lúc load để giữ đúng thứ tự vector riêng khớp trị riêng.
3. **Held-out Calibration Z-Fusion (`zcal` / `zmax`):** Thử trên `pilot10` cho thấy ~hòa (`78.50–78.52%`) so với `matched_minor` scaling thuần túy (`78.50–78.77%`), nên được loại bỏ khi lên Dev-27 để giữ pipeline đơn giản, 0 tham số cal và encode nhanh hơn.

---

## 2. Kiểm chứng Hợp lệ Toàn diện trên Dev-27 (`outputs_v7_dev27`)

Tất cả **9/9 cấu hình** trong [macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_dev27/macro_summary.csv) đạt chuẩn:
- `n_cats = 27` (`15 MVTec AD + 12 VisA`)
- `feasible_ok = 27 / 27`
- `rank_def_cnt = 0`
- `raw_kib_max <= budget_kib` ở mọi ngân sách (`<= 256 KiB`, `<= 128 KiB`, `<= 64 KiB`)

---

## 3. Bảng Kết quả Đầy đủ 9 Cấu hình V7 trên Dev-27 (Equal-Dataset Macro `0.5*MVTec + 0.5*VisA`)

| Cấu hình | Budget | Raw KiB Eq | Raw KiB Max | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V4_b59_int8_256k` | 256 KiB | 253.15 | 255.55 | 82.663% | 87.208% | 84.935% | 84.190% | 56.976% | 97.802% |
| `V7_v3b59_896_only_256k` | 256 KiB | 102.94 | 128.56 | 83.169% | 86.239% | 84.704% | 82.988% | 60.446% | 97.519% |
| `V7_dual_v3b59_896_w25_256k` | 256 KiB | 226.81 | 252.39 | 83.804% | 88.059% | 85.932% | 84.638% | 60.308% | 97.878% |
| `V7_dual_v3b59_896_w35_256k` | 256 KiB | 240.52 | 255.41 | 84.021% | **88.209%** | 86.115% | 84.916% | 60.781% | 97.909% |
| `V7_dual_v3b59_whiten_w35_256k` | 256 KiB | 241.01 | 255.73 | 84.112% | 88.185% | 86.149% | 84.888% | 61.010% | 97.941% |
| **`V7_dual_v3b59_896_w45_256k`** | **256 KiB** | **237.74** | **255.41** | **84.199%** | 88.168% | **86.183%** | **84.923%** | **61.108%** | 97.926% |
| `V7_dual_v3b59_896_w35_128k` | 128 KiB | 127.62 | 127.62 | 84.149% | 87.806% | 85.977% | 84.450% | 60.974% | **98.014%** |
| **`V7_dual_v3b59_896_w35_64k`** | **64 KiB** | **63.53** | **63.53** | 84.034% | 87.430% | **85.732%** | 84.112% | **61.156%** | 97.929% |
| `V7_dual_v3b59_whiten_w35_64k` | 64 KiB | 62.20 | 62.85 | 83.975% | 87.329% | 85.652% | 83.979% | 61.251% | 97.900% |

---

## 4. Tiến trình Cải tiến Tổng thể trên Dev-27 (v3 Baseline -> V7)

| Giai đoạn | Cấu hình đại diện | Raw KiB Eq | **Dev AUPRO@5** | Pixel AP | I-AUROC |
|---|---|---:|---:|---:|---:|
| Upper-bound core cũ (`b5..8`) | `top_fp16_full` | Full FP16 | 84.069% | — | — |
| v3 baseline (`256 KiB`) | `B0_int8_256k` | ≤ 256 KiB | 83.936% | — | — |
| Hướng 1 (`64 KiB`) | `S2W_4060_64k` | 63.63 KiB | 83.664% | — | — |
| Hướng 1 (`Full`) | `S2_gptq_full` | 156.14 KiB | 84.001% | — | — |
| Hướng 2 (`v4`, `b5..9`) | `V4_b59_int8_256k` | 253.15 KiB | 84.935% | 56.976% | 97.802% |
| V6.1 Dual (`768 px b5/8/11`) | `V6_dual_l2_w25_256k` | 226.81 KiB | 84.984% | 60.471% | 97.717% |
| V6.1 `64 KiB` Single DINOv2 | `V6_l2norm_s2_64k` | 63.97 KiB | 84.670% | 58.070% | 97.712% |
| **V7 `64 KiB` (1/4 bộ nhớ)** | **`V7_dual_v3b59_896_w35_64k`** | **63.53 KiB** | **85.732%** | **61.156%** | **97.929%** |
| **V7 `128 KiB` (1/2 bộ nhớ)** | **`V7_dual_v3b59_896_w35_128k`** | **127.62 KiB** | **85.977%** | 60.974% | **98.014%** |
| **V7 `256 KiB` Vô địch** | **`V7_dual_v3b59_896_w45_256k`** | **237.74 KiB** | **86.183%** | **61.108%** | **97.926%** |

---

## 5. Kiểm định Paired Image-Cluster Bootstrap (10,000 lần) trên Dev-27

Từ [bootstrap_verdicts.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/outputs_v7_dev27/bootstrap_verdicts.json) (đơn vị `pp` trên `AUPRO@5`):

| Phép so sánh | Eq-Macro Δ (pp) | 95% CI (pp) | MVTec Δ [95% CI] | VisA Δ [95% CI] | Kết luận |
|---|---:|---|---|---|---|
| `V7_w45_256k` vs `V4_b59_int8_256k` | **+1.242** | **[+1.022, +1.466]** | +1.530 [+1.232, +1.828] | +0.954 [+0.629, +1.287] | **Vượt rất rõ trên cả 2 bộ** |
| `V7_w45_256k` vs `top_fp16_full` | **+2.098** | **[+1.803, +2.409]** | +2.354 [+2.035, +2.692] | +1.841 [+1.333, +2.357] | **Vượt trần FP16 > +2.0 pp** |
| `V7_w45_256k` vs `V7_w35_256k` | **+0.068** | **[+0.014, +0.122]** | +0.177 [+0.123, +0.233] | -0.041 [-0.133, +0.051] | Vượt nhẹ có ý nghĩa (MVTec cao hơn) |
| `V7_whiten_w35_256k` vs `V7_w35_256k` | **+0.035** | **[+0.012, +0.057]** | +0.092 [+0.061, +0.124] | -0.023 [-0.054, +0.009] | Whitening cải thiện có ý nghĩa & bỏ QR |
| `V7_whiten_w35_256k` vs `V4_b59_int8_256k` | **+1.209** | **[+1.017, +1.405]** | +1.445 [+1.178, +1.712] | +0.972 [+0.693, +1.255] | **Vượt rất rõ trên cả 2 bộ** |
| `V7_w35_256k` vs `V6_dual_l2_w25_256k` | **+1.107** | **[+0.860, +1.360]** | +1.354 [+0.934, +1.809] | +0.859 [+0.622, +1.103] | **Vượt V6.1 > +1.1 pp** |
| `V7_w35_256k` vs `B0_int8_256k` | **+2.161** | **[+1.866, +2.471]** | +2.217 [+1.905, +2.547] | +2.105 [+1.607, +2.612] | **Vượt baseline v3 > +2.16 pp** |
| `V7_w35_128k` vs `V4_b59_int8_256k` | **+1.042** | **[+0.830, +1.253]** | +1.483 [+1.208, +1.765] | +0.600 [+0.295, +0.911] | **1/2 dung lượng vẫn vượt > +1.0 pp** |
| `V7_w35_64k` vs `V4_b59_int8_256k` | **+0.797** | **[+0.561, +1.024]** | +1.367 [+1.022, +1.697] | +0.227 [-0.089, +0.546] | **1/4 dung lượng vẫn vượt V4 256K!** |
| `V7_w35_64k` vs `V6_l2norm_s2_64k` | **+1.054** | **[+0.880, +1.229]** | +1.327 [+1.091, +1.561] | +0.781 [+0.522, +1.050] | **Vượt V6 64 KiB > +1.05 pp** |
| `V7_w35_64k` vs `top_fp16_full` | **+1.653** | **[+1.366, +1.942]** | +2.192 [+1.824, +2.561] | +1.114 [+0.677, +1.566] | **64 KiB vượt trần FP16 > +1.65 pp** |
| `V7_v3b59_896_only_256k` vs `V4_256k` | -0.243 | [-0.663, +0.177] | +0.488 [-0.086, +1.056] | -0.975 [-1.595, -0.375] | Chứng minh tính bổ trợ thật của Dual V2+V3 |

---

## 6. Kết luận Kiến trúc Khuyến nghị

1. **Cấu hình Vô địch Chính (`<= 256 KiB`):** `V7_dual_v3b59_896_w45_256k` (hoặc kết hợp thêm `whiten_beta=0.5` như `V7_dual_v3b59_whiten_w35_256k`) — đạt **`86.183%` Dev AUPRO@5**, **`84.923%` SmallPRO@5**, **`61.108%` Pixel AP**, **`97.926%` I-AUROC** với **`237.74 KiB` Eq** (vượt `V4_b59` `+1.242 pp` và vượt `B0_int8_256k` `> +2.16 pp`).
2. **Cấu hình Siêu nhẹ Tốt nhất (`<= 64 KiB`):** `V7_dual_v3b59_896_w35_64k` — chỉ **`63.53 KiB`**, đạt **`85.732%` Dev AUPRO@5**, **`61.156%` Pixel AP**, **`97.929%` I-AUROC**, vượt `V4_b59_int8_256k` (256 KiB) tới `+0.797 pp` và vượt `top_fp16_full` tới `+1.653 pp`.
