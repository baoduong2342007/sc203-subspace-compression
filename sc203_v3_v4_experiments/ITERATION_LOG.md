# SC203 Iterative Optimization & Bug/Insight Log

Mục tiêu: Phân tích tận gốc vì sao điểm benchmark còn chưa cao, lặp lại chu trình **Chẩn đoán -> Giả thuyết mới -> Cài đặt -> Benchmark -> Ghi nhận bug/cải thiện** cho đến khi cạn ý tưởng mới có ích, sau đó kiểm chứng cuối cùng trên toàn bộ **Dev-27 (`15 MVTec AD + 12 VisA`) + 10,000 lần paired image-cluster bootstrap** (thuần normal-only, raw uncompressed `SC3B <= 256 KiB`).

---

## Kiểm toán Gốc (Baseline V7 `outputs_v7_dev27` vs SOTA References)

### Bảng so sánh bối cảnh hiện tại (Dev-27 Equal-Dataset Macro `0.5*MVTec + 0.5*VisA`)
- **Trainable SOTA (`234–261 MiB`):**
  - `Dinomaly-B14-reg4`: `MVTec AUPRO@5 = 78.92%`, `VisA = 82.00%` -> **Dev AUPRO@5 = `80.46%`**, `Pixel AP = 56.35%`, `I-AUROC = 98.41%`.
  - `INP-Former-B14-reg4`: `MVTec = 79.51%`, `VisA = 79.43%` -> **Dev AUPRO@5 = `79.47%`**, `Pixel AP = 56.70%`, `I-AUROC = 98.20%`.
- **Training-Free Memory-Bank SOTA (`891–2,658 MiB`):**
  - `RAD-DINOv3-B16`: `MVTec = 83.39%` (`AP 73.36%`, `I-AUC 99.45%`), `VisA = 79.25%` (`AP 47.68%`, `I-AUC 96.19%`) -> **Dev AUPRO@5 = `81.32%`**, `Pixel AP = 60.52%`, `I-AUROC = 97.82%`.
- **Prior Compact Subspace (`560–580 KiB`):**
  - `multiscale-subspace-v2-dual`: `MVTec = 82.10%` (`AP 72.71%`, `I-AUC 99.34%`), `VisA = 86.47%` (`AP 56.50%`, `I-AUC 97.33%`) -> **Dev AUPRO@5 = `84.29%`**, **`Pixel AP = 64.60%`**, **`I-AUROC = 98.34%`**.
- **Hiện tại của chúng ta — `V7_dual_v3b59_896_w45_256k` (`237.74 KiB` Eq):**
  - `MVTec AUPRO@5 = 84.199%`, `VisA = 88.168%` -> **Dev AUPRO@5 = `86.183%`** (đang #1 về AUPRO@5), nhưng **`Pixel AP = 61.108%`** (kém `multiscale-subspace-v2-dual` `-3.49 pp`, kém riêng MVTec AP tới ~`-11 pp`!) và **`I-AUROC = 97.926%`** (kém `98.34–98.41%`).

### 6 Điểm Nghẽn / Bug Cốt lõi Được Phát hiện từ Dữ liệu `per_category.csv` & Code Audit
1. **Bỏ phí hoàn toàn không gian con chính $\mathcal{S}_{\text{top}}$ (~95%+ năng lượng tín hiệu):** V1–V7 chỉ chấm phần dư tuyến tính ở $\mathcal{S}_{\text{minor}}$ (`||z Q_minor||^2`). Các lỗi đa mode / lỗi bộ phận nằm *trong* linear span của các cụm normal (đặc biệt trên `transistor 55.32%`, `pcb4 69.43%`, `tile 72.34%`, `cable 77.24%`, `pcb2 81.20%`, `pcb3 81.88%`) bị chiếu mất một phần lớn.
2. **Thiếu chuẩn hóa phân vị bền vững theo không gian (`q50/q90` `14×14` spatial-pooled blend):** Không có bản đồ nền normal `(q50(y,x), q90(y,x))`, các biên/chân linh kiện/nền có residual tĩnh cao gây tăng FPR nặng và làm sụt `Pixel AP` mạnh (chỉ `61.11%`).
3. **Bình phương dư (`||z Q||^2`) thay vì chuẩn L2 (`sqrt(mean((z Q)^2))`):** Bình phương làm đuôi phân phối lệch cực mạnh (quadratic outlier dominance), kém hài hòa khi kết hợp đa kênh / đa thang đo.
4. **Hàm chấm điểm ảnh `mtop1p_score(frac=0.01)` pha loãng lỗi nhỏ & thiếu Global/Early Image Head:** Lấy trung bình `top-501` pixel trên ảnh `224×224` làm pha loãng lỗi nhỏ `20–100 px` (làm `macaroni2` dù `AUPRO@5 = 94.95%` nhưng `I-AUROC` chỉ `90.13%`; `screw` `I-AUROC = 93.42%`; `pcb2` `94.56%`; `cable` `94.88%`).
5. **Bug/Quirk lọc làm mịn `gaussian_blur_separable(k_size=3, sigma=4.0)`:** Với `k_size=3` và `sigma=4.0`, trọng số kernel bị cắt cụt thành `[0.97, 1.0, 0.97]` (gần như box filter 3×3 cứng, bán kính chỉ 1 px).
6. **Mù hoàn toàn với lỗi vị trí / thiếu linh kiện / đảo vị trí (`transistor 55.32%`, `cable 77.24%`, `pcb4 69.43%`):** Mô hình hoàn toàn bất biến vị trí không thể phát hiện trường hợp một vùng normal (nền hoặc pad xanh) xuất hiện tại nơi đáng ra phải có linh kiện.

---

## Lần lặp 1 (V8 — Unified Orthogonal Dual-Channel `S_minor` + `S_top` Context k-NN + Spatial `q50/q90` Calibration + Multi-Quantile & Global/Image-Cal Head under `<= 256 KiB`)

- **Mục tiêu:** Giải quyết trực tiếp điểm nghẽn #1, #2, #3, #4, #5 trong đúng ngân sách `<= 256 KiB` uncompressed `SC3B` bằng cách nén `S_minor` + `S_top (c=48)` bằng `S2` INT4 Left-DCT, nén `K=256` K-Means centers bằng `INT8`, cộng chuẩn hóa `q50/q90` không gian `14×14` trên held-out `calibration`, và `multi_quantile` / `imgcal` / `GlobalHeadV2` (blocks `1,3` + `5..9`).
- **Tập sàng lọc nhanh (`pilot10`):** `5` lớp `MVTec AD` khó (`transistor`, `tile`, `cable`, `screw`, `wood`) + `5` lớp `VisA` khó (`pcb4`, `pcb3`, `pcb2`, `chewinggum`, `cashew`).
- **Trạng thái:** Đang triển khai [run_v8_unified.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sc203_v3_v4_experiments/run_v8_unified.py).

### Kết quả Benchmark Lần lặp 1 (V8 `pilot10`, `outputs_v8_pilot10/macro_summary.csv`)
- Kiểm tra hợp lệ: **9/9 arms** đạt `n_cats = 10`, `feasible_ok = 10/10`, `rank_def_cnt = 0`, `raw_kib_max <= 255.49 KiB <= 256 KiB`.

| Cấu hình | Raw Eq (KiB) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V7_w45_ref_256k` (mốc V7) | 224.57 | 75.475% | 82.309% | 78.892% | 78.790% | 62.519% | 97.290% |
| `V8_sqrt_qcal_256k` | 226.53 | 75.727% | **82.329%** | 79.028% | **79.024%** | 62.528% | 97.607% |
| `V8_dualch_qcal_256k` | 255.29 | 76.238% | 81.810% | 79.024% | 78.522% | 63.164% | 97.793% |
| `V8_dualch_qcal_ctx30_256k` | 255.29 | **76.466%** | 81.572% | 79.019% | 78.456% | 63.210% | 97.887% |
| `V8_dualch_whiten_qcal_256k` | 255.15 | 76.283% | 81.787% | **79.035%** | 78.464% | 63.464% | 97.811% |
| `V8_dualch_qcal_imgcal_256k` | 255.45 | 76.238% | 81.810% | 79.024% | 78.522% | 63.164% | 96.829% |
| `V8_dualch_qcal_ghead_256k` | 255.26 | 76.293% | 81.731% | 79.012% | 78.489% | 63.408% | **98.086%** |
| `V8_dualch_full_256k` | 254.90 | 76.308% | 81.624% | 78.966% | 78.243% | **63.723%** | 98.083% |
| `V8_dualch_full_a05_256k` | 254.90 | 76.023% | 80.585% | 78.304% | 77.453% | 62.345% | 97.771% |

### Bug & Điểm Nghẽn Phát hiện Sau Lần lặp 1 (V8)
1. **Điểm thắng lớn của V8:**
   - `MVTec AUPRO@5` tăng **`+0.99 pp`** (`75.48% -> 76.47%`: `tile +2.25 pp`, `screw +1.80 pp`, `cable +1.70 pp`).
   - `Pixel AP` tăng **`+1.20 pp`** (`62.52% -> 63.72%`: `cable +2.80 pp`, `chewinggum +2.38 pp`, `screw +2.05 pp`, `pcb4 +1.77 pp`).
   - `I-AUROC` nhảy vọt **`+0.80 pp`** nhờ `GlobalHeadV2` (`97.29% -> 98.09%`: `screw +3.95 pp`, `transistor +2.00 pp`, `pcb3 +1.29 pp`, `pcb2 +0.83 pp`, `cashew +0.84 pp` lên `99.88%`).
2. **Bug/Điểm nghẽn #1 — K-Means khởi tạo ngẫu nhiên (`randperm`, `K=256`) + ăn quá nhiều byte (`91 KiB`) làm sụt `pcb4` `-2.15 pp`:** Trên `V8_sqrt_qcal_256k`, `pcb4` tăng mạnh lên `71.86%` (`+2.18 pp` vs V7), nhưng khi thêm `ctx_knn` (`K=256` random init) bị cắt cột `U_minor` từ `131/223/263` xuống `81/143/184` và 256 tâm ngẫu nhiên bỏ sót linh kiện hiếm trên PCB -> `pcb4` tụt lại `69.71%` (`SmallPRO -5.36 pp`).
3. **Bug/Điểm nghẽn #2 — Nhiễu mẫu hữu hạn của `qcal` không gian (`cal_alpha = 0.25 / 0.50`) trên tập `calibration` nhỏ (~40–60 ảnh):** Khi tăng `cal_alpha` lên `0.50`, `pcb3` sụt `-3.02 pp`, `pcb2` sụt `-1.20 pp`, `transistor` sụt `-1.15 pp`. Ngay cả ở `0.25`, `wood` tụt `-1.0 pp` và `pcb2`/`pcb3` tụt `-0.7 pp`. Cần thử `cal_alpha = 0.0` (pooled quantile thuần, 0 nhiễu không gian và tiết kiệm `4.7 KiB`).
4. **Bug/Điểm nghẽn #3 — `fit_image_cal` (`imgcal`) bị overfit trên tập `calibration` nhỏ:** Làm `I-AUROC` rớt `-0.96 pp` (`97.79% -> 96.83%`). Loại bỏ `imgcal`, giữ `GlobalHeadV2`.
5. **Bug/Điểm nghẽn #4 — `transistor` vẫn kẹt `55.68%` AUPRO@5 dù `I-AUROC` đã đạt `98.79%`:** Bản đồ pixel vẫn bất biến vị trí nên chưa định vị được lỗi thiếu/lệch vị trí linh kiện.
6. **Bug hạ tầng (đã sửa):** Pipe `@'...'@ | & { ... python - }` trong PowerShell 5.1 gây treo stdin (deadlock). Đã chuyển hẳn sang chạy file `.py` trực tiếp kèm `NotificationTimeoutSeconds`.

---

## Lần lặp 2 (V9 — Coreset/K-Means++ `K=512` INT4 Context + Pure Pooled `qcal` + Dual-Depth `DINOv3 b[8,9,11]` Semantic Context + Shift-Tolerant `14×14` Positional Prototype Head + Proper Gaussian Blur)

- **Mục tiêu:** Sửa triệt để cả 4 bug của V8:
  1. Nén `ctx_dims=32`, **`K=512` tâm khởi tạo Greedy Farthest-Point Coreset + K-Means** bằng **INT4** (`~20 KiB/scale`, tiết kiệm `~31 KiB` trả lại cho `U_minor` trong khi gấp đôi mật độ cụm để phủ kín linh kiện PCB hiếm!).
  2. Chuyển sang **`cal_alpha = 0.0`** (pooled `q50/q90` thuần) xóa sạch nhiễu spatial quantile trên `wood`, `pcb2`, `pcb3`, `chewinggum`.
  3. Khai thác miễn phí **`DINOv3 b[8,9,11] @ 896`** trong cùng lượt forward `896 px` cho kênh `Context k-NN` & `GlobalHead` (đẩy mạnh `Pixel AP` + `I-AUROC` trong khi giữ `b5..9` cho `S_minor` sắc nét).
  4. Thêm **Shift-Tolerant `14×14` `3×3`-window Positional Prototype Head (`~9 KiB`)** có cổng **hinge `relu(z_pos - tau)`** + trọng số tự động theo độ dự đoán vị trí trên `calibration` (`R^2_shift`) để tấn công trực diện `transistor` (`55%`) và `cable` (`78%`) mà không tăng FPR trên các lớp còn lại.
  5. Kiểm chứng lọc mịn Gaussian đúng bán kính (`k_size=9, sigma=2.0`) khắc phục kernel `k_size=3` bị cắt cụt.

### Kết quả Benchmark Lần lặp 2 (V9 `pilot10`, `outputs_v9_pilot10/macro_summary.csv`)
- Kiểm tra hợp lệ: **9/9 arms** đạt `n_cats = 10`, `feasible_ok = 10/10`, `rank_def_cnt = 0`, `raw_kib_max <= 255.49 KiB <= 256 KiB`.

| Cấu hình | Raw Eq (KiB) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V7_w45_ref_256k` (mốc V7) | 224.57 | 75.475% | 82.309% | 78.892% | 78.790% | 62.519% | 97.290% |
| `V9_pooled_qcal_256k` | 239.24 | 75.596% | 82.372% | 78.984% | 78.816% | 63.088% | 97.790% |
| **`V9_coreset512_qcal0_256k`** | **255.31** | **76.606%** | **82.573%** | **79.590%** | 79.111% | **64.563%** | **98.263%** |
| `V9_coreset512_k3_256k` | 255.31 | 76.556% | 82.508% | 79.532% | **79.242%** | 64.180% | 98.155% |
| `V9_coreset512_sem_256k` | 255.31 | 76.720% | 81.948% | 79.334% | 78.583% | 64.929% | 98.241% |
| `V9_coreset512_pos_256k` | 255.30 | 76.931% | 81.663% | 79.297% | 78.363% | 64.846% | 98.187% |
| `V9_coreset512_pos_t15_256k` | 255.30 | **77.436%** | 81.052% | 79.244% | 78.065% | 64.308% | 97.986% |
| `V9_coreset512_pos_whiten_256k` | 254.82 | 76.944% | 81.616% | 79.280% | 78.296% | 65.101% | 98.207% |
| `V9_coreset512_pos_blur9_256k` | 254.82 | 76.893% | 81.468% | 79.181% | 77.833% | **65.384%** | 98.202% |

### Bug & Điểm Nghẽn Phát hiện Sau Lần lặp 2 (V9)
1. **Bước nhảy lớn của `V9_coreset512_qcal0_256k`:**
   - So với V7 (`78.892%`): **`Pilot10 AUPRO@5` nhảy `+0.698 pp` lên `79.590%`** (cả MVTec `+1.131 pp` lẫn VisA `+0.265 pp` đều tăng mạnh!), **`Pixel AP` tăng `+2.044 pp` lên `64.563%`**, **`I-AUROC` tăng `+0.973 pp` lên `98.263%`**!
   - Chi tiết lớp khó: `screw +2.26 pp` (`87.58%`, `SmallPRO +5.09 pp`), `cable +1.60 pp` (`78.88%`, AP `+3.27 pp`), `tile +1.40 pp` (`73.70%`), `transistor +1.05 pp` (I-AUC `98.75%`), `pcb4 +0.85 pp` (`70.53%`, AP `+3.28 pp`), `pcb3 +0.80 pp` (`82.74%`, I-AUC `98.23%`), `pcb2 +0.43 pp` (AP `+3.81 pp`, I-AUC `+1.84 pp`).
   - Xác nhận hoàn toàn 2 giả thuyết: (i) Farthest-Point Coreset `K=512` INT4 phủ kín linh kiện PCB hiếm, khắc phục triệt để lỗ hổng Voronoi của V8; (ii) `cal_alpha=0.0` (pooled quantile) xóa sạch nhiễu không gian của V8.
2. **Đột phá khổng lồ trên `transistor` & `cable` ở `V9_coreset512_pos_t15_256k`:**
   - `transistor` vọt **`55.37% -> 59.98%` AUPRO@5 (`+4.60 pp`!)**, **`AUPRO@30` `72.12% -> 84.21%` (`+12.09 pp`!)**, **`Pixel AP` `54.96% -> 66.64%` (`+11.68 pp`!)**, **`I-AUROC` `99.13%`**!
   - `cable` vọt lên **`79.15%`** (`Pixel AP 73.24%`), đẩy **MVTec AUPRO@5 lên tới `77.436%` (`+1.961 pp` vs V7!)**.
   - Cổng `pos_gate` tắt chuẩn `0.0` cho `tile`, `screw`, `wood` (`pos_r2 = 0.44–0.45`).
3. **2 Bug khiến `V9_coreset512_pos` bị kéo tụt VisA (`82.57% -> 81.05%`):**
   - **Bug A (Ghép chồng lên `sem` `b[8,9,11]` thay vì `mid` `b5..9`):** Riêng việc bật `use_sem=True` đã làm `pcb3` tụt `-1.79 pp`, `pcb4` `-0.75 pp`, `pcb2` `-0.48 pp` trước cả khi cộng `pos_head`!
   - **Bug B (Dùng `q50/q90` pooled toàn ảnh cho `pos_head`):** Trên `chewinggum`, `cashew`, `pcb2/3/4`, vùng biên ngoài là nền đen/xanh phẳng (`d_pos ≈ 0`), làm `q50/q90` pooled quá nhỏ -> phần vật thể dịch chuyển nhẹ ở giữa ảnh bị `z_pos` cao giả (`pcb2` AP tụt `43.63 -> 32.69%`, `chewinggum` tụt `83.50 -> 82.68%`). **Cách sửa:** chuẩn hóa `d_pos(y, x)` theo **phân vị riêng từng ô `(q50(y,x), q95(y,x))` trên tập `calibration`** (`+784 bytes`) -> mọi ô có biến thiên dịch chuyển tự nhiên (PCB/chewinggum/cashew) đều có ngưỡng cao tự động (0 false positive!), chỉ ô cố định bị thiếu/lệch mạnh (`transistor`, `cable`) mới nổ điểm!
4. **Ghi nhận thêm về `blur9` (`k_size=9, sigma=2.0`):** Đẩy `Pixel AP` lên cao nhất (`65.384%`, riêng `pcb4` AP `42.46%` và AUPRO@5 tăng `+0.82 pp` lên `69.98%`), nhưng làm hơi mờ lỗi 1px trên `chewinggum` (`-0.80 pp`).

---

## Lần lặp 3 (V10 — Per-Cluster Radius-Normalized Coreset k-NN + PatchCore `3×3` Context Aggregation + Per-Cell `q95(y,x)` Positional Head + 4-Scale `DINOv3 @ 448` + Dual-Backbone `GlobalHeadV3`)

- **Mục tiêu:** Sửa sạch Bug A & Bug B của V9 (giữ `mid b5..9` không dùng `sem`, đổi `pos_head` sang chuẩn hóa **per-cell `q95(y,x)`**) để giữ nguyên bước nhảy `+4.6 pp` `transistor` & `+1.9 pp` `cable` mà **không mất điểm trên `VisA`**, đồng thời thử 3 cải tiến mới hoàn toàn:
  1. **Per-Cluster Normal Radius Normalization (`d_1 / (r_c + 0.5*mean(r))`, `+1 KiB/scale`):** Triệt tiêu false positive ở cụm texture phức tạp (`pcb2/3/4`, `screw`) và khuếch đại lỗi tinh trên nền phẳng.
  2. **PatchCore Center-Weighted `3×3` Context Aggregation (`0.6*center + 0.4*avg3x3`) chỉ trên kênh `S_top` Context** (giữ `S_minor` 100% sắc nét cho lỗi 1px).
  3. **Bổ sung thang đo thô `DINOv3-B/16 b5..9 @ 448 px` (`28×28`, 4-scale) + `GlobalHeadV3` (Dual-Backbone `DINOv2 + DINOv3` global descriptors)** nhằm đẩy `AUPRO@5`, `Pixel AP` và `I-AUROC` lên đồng đều.

### Kết quả Benchmark Lần lặp 3 (V10 `pilot10`, `outputs_v10_pilot10/macro_summary.csv`)
- Kiểm tra hợp lệ: **9/9 arms** đạt `n_cats = 10`, `feasible_ok = 10/10`, `rank_def_cnt = 0`, `raw_kib_max <= 255.59 KiB <= 256 KiB`.

| Cấu hình | Raw Eq (KiB) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V9_coreset512_qcal0_ref_256k` (mốc V9) | 255.33 | 76.606% | **82.573%** | 79.590% | **79.111%** | 64.563% | 98.263% |
| `V10_radnorm_256k` | 255.11 | 76.558% | 82.572% | 79.565% | 78.911% | 64.771% | 98.300% |
| `V10_ctx3x3_radnorm_256k` | 255.11 | 76.729% | 82.319% | 79.524% | 78.686% | 65.122% | 98.425% |
| `V10_v3_448_4scale_256k` | 255.59 | 76.656% | 82.387% | 79.522% | 78.677% | 65.175% | 98.445% |
| `V10_percell_pos_256k` | 255.55 | 77.251% | 82.278% | 79.764% | 78.772% | 64.971% | 98.219% |
| `V10_percell_pos_r0_256k` | 255.55 | 76.939% | 82.062% | 79.501% | 78.261% | 65.061% | 98.331% |
| `V10_percell_pos_whiten_256k` | 254.94 | 77.301% | 82.192% | 79.746% | 78.621% | 65.308% | 98.327% |
| `V10_full_4scale_pos_256k` | 254.38 | 77.514% | 81.712% | 79.613% | 78.260% | 65.735% | 98.417% |
| **`V10_full_3scale_ctx25_256k`** | **254.94** | **77.982%** | 81.653% | **79.818%** | 78.244% | **65.818%** | **98.553%** |

### Bug & Điểm Nghẽn Phát hiện Sau Lần lặp 3 (V10)
1. **Kỷ lục mới trên mọi trục ở `V10_full_3scale_ctx25_256k`:**
   - **`Pilot10 AUPRO@5 = 79.818%`** (`+2.91 pp` vs V4, `+0.93 pp` vs V7, `+0.23 pp` vs V9).
   - **`MVTec AUPRO@5` vọt lên `77.982%`** (`+5.10 pp` vs V4, `+2.51 pp` vs V7!): `transistor` lên **`61.00%`** (`+5.63 pp` vs V7, `AUPRO@30 85.58%`, `Pixel AP 67.45%`, `I-AUC 99.29%`!), `cable` lên **`79.87%`** (`AP 74.73%`, `I-AUC 97.62%`), `tile` lên **`74.64%`** (`4-scale` `75.00%`), `screw` lên **`87.76%`** (`I-AUC 96.02%`).
   - **`Pixel AP = 65.818%`** (`+7.11 pp` vs V4, `+3.30 pp` vs V7; riêng `pcb4` AP vọt lên `44.65%` `+7.35 pp`!).
   - **`I-AUROC = 98.553%`** (`+1.47 pp` vs V4, `+1.26 pp` vs V7; `pcb2` nhảy lên `97.22%`, `cable 97.62%`, `transistor 99.29%`).
   - `GlobalHeadV3` (V2+V3 global) và `radnorm` đều tăng ổn định `Pixel AP` và `I-AUROC` (`pcb4` `+0.46 pp` AUPRO@5, `+0.73 pp` AP khi bật `radnorm`).
2. **2 Điểm nghẽn chính khiến `VisA` bị mất `-0.92 pp` (`82.57% -> 81.65%`) so với `V9_coreset512_qcal0`:**
   - **Điểm nghẽn #1 — Áp `ctx3x3` ở độ phân giải mịn `56×56` (`v2_784`, `v3_896`):** Làm mờ lỗi cực nhỏ trên `pcb3` (`-0.56 pp`) và `pcb2` (`-0.71 pp`), trong khi lại giúp `transistor`/`cable`/`tile` ở thang thô. **Cách sửa:** chỉ áp `ctx3x3` cho thang thô `v2_392` (`28×28`), giữ nguyên `56×56` sắc nét!
   - **Điểm nghẽn #2 — `percell_pos` dùng `q95(y,x)` trên tập `calibration` nhỏ (~40 ảnh) vẫn rò 5% đuôi normal trên `pcb2`:** Làm `pcb2` tụt `Pixel AP` (`45.49 -> 38.20%`) và `pcb3`/`chewinggum` tụt `-0.4 pp`. **Cách sửa:** đổi ngưỡng bản lề sang **`max_cal(y, x)`** (giá trị trần normal tuyệt đối trên `calibration`, 0% rò đuôi normal trên `pcb2/3/4` & `chewinggum`, trong khi lỗi thiếu/lệch `transistor`/`cable` vẫn vượt `max_cal` gấp 2–5 lần!).
   - **Điểm nghẽn #3 — `ctx_w=0.25` đồng nhất ở cả 3 thang đo + cắt giảm cột `U_minor` (`73/127/164`):** Thang thô `392` cần `ctx_w` cao (`0.28`), còn thang mịn `784/896` cần giữ `ctx_w` vừa (`0.16`) để `S_minor` bắt lỗi mảnh VisA. Đồng thời rút gọn `GlobalHeadV3` từ `k=12/8/10` xuống `k=8/6/8` trả thêm `+16` cột `U_minor`.

---

## Lần lặp 4 (V11 — Tri-Hybrid ViT+CNN `WideResNet50` + Surgical `max_cal` Positional Head + Coarse-Only `ctx3x3` + Scale-Adaptive `ctx_w` + Max-Agreement Fusion)

- **Mục tiêu:** Vừa lấy lại toàn bộ `+0.92 pp` của `VisA` (`~82.6%+`) vừa giữ/đẩy tiếp `MVTec` (`>= 78.0%`) để đưa `Pilot10 AUPRO@5` vượt **`80.3%+`**, đồng thời thử nghiệm đột phá mới: **Tri-Hybrid ViT (`DINOv2` + `DINOv3`) + CNN (`WideResNet50 layer1+layer2 @ 448`, `56×56`, `768`-D, không có hiệu ứng lưới patch ViT)** dưới đúng `<= 256 KiB` uncompressed `SC3B`.


### Kết quả thực nghiệm V11 (`pilot10` — `outputs_v11_pilot10/macro_summary.csv`, `10/10` feasible, `0` rank_def, `<= 255.47 KiB`)
| Tag (`256 KiB` raw SC3B) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| `V10_full_3scale_ctx25_256k` (V10 best) | 77.982% | 81.653% | 79.818% | 78.244% | 65.818% | **98.553%** |
| `V11_surgical_nopos_256k` | 76.789% | **82.462%** | 79.625% | 78.807% | 65.315% | 98.382% |
| `V11_surgical_base_256k` (`pos_mult=1.05`) | 77.329% | 82.282% | 79.806% | 78.848% | 65.742% | 98.337% |
| `V11_maxcal_pos_strong_256k` (`pos_mult=1.00`) | 77.743% | 82.124% | 79.933% | 78.816% | 65.726% | 98.299% |
| `V11_dual_pos_256k` | 77.552% | 82.034% | 79.793% | 78.646% | 66.023% | 98.311% |
| `V11_softk2_256k` | 77.756% | 82.073% | 79.915% | 78.879% | 65.637% | 98.270% |
| `V11_cnn_wrn50_only_256k` (control) | 48.478% | 65.090% | 56.784% | 50.296% | 34.518% | 84.629% |
| **`V11_trihybrid_cnn12_256k` (KỶ LỤC MỚI!)** | **78.614%** | 82.212% | **80.413%** | **79.144%** | **66.435%** | 98.359% |
| `V11_trihybrid_cnn20_full_256k` | 78.122% | 82.078% | 80.100% | 79.093% | 66.196% | 98.338% |

- **Đột phá lớn:** `V11_trihybrid_cnn12_256k` chính thức phá mốc **80% AUPRO@5** trên `pilot10` (**80.413%**, `+0.595 pp` so với V10, `+1.521 pp` so với V7), đồng thời phá kỷ lục **SmallPRO@5 (`79.144%`)** và **Pixel AP (`66.435%`, `+0.62 pp` so với V10, `+3.92 pp` so với V7)**!
  - Các cú nhảy cực lớn nhờ `WideResNet50`: `tile` **`+3.81 pp`** (`74.63% → 78.44%`, AP `81.59%`), `wood` **`+2.29 pp`** (`86.54% → 88.83%`, SmallPRO `92.59%`, AP `81.44%`), `chewinggum` **`+0.70 pp`** (`83.45%`, AP `82.31%`), `pcb2` **`+0.68 pp`** (`81.44%`, AP `44.32%`), `cashew` **`+0.45 pp`** (`94.73%`), `pcb3` **`+0.40 pp`** (`82.44%`, và `82.79%` / AP `58.40%` ở `cnn20`).
  - Các bản sửa lỗi phẫu thuật không dùng CNN (`V11_maxcal_pos_strong`) cũng vượt V10 (`79.933%`, VisA hồi `+0.47 pp`).
- **4 Bug / Điểm nghẽn mới phát hiện ở V11:**
  1. **Bug #1 — `WRN50Layer12` cho `layer1` (raw RGB/edge noise) 50% năng lượng (`cat([norm(l1), norm(l2)])`) + không làm mượt `3×3` + tốn `768-D`:** Chiếm mất 32 cột của `DINOv3_896` (`169 → 137`) và 20 cột của `DINOv2_784` (`131 → 111`), đồng thời tạo nhiễu cạnh kim loại/mối hàn.
  2. **Bug #2 — Cộng mù `0.12 * z_cnn` không có ViT-Agreement Gating:** Trên 3 lớp dị thường cấu trúc/kim loại (`pcb4`, `transistor`, `cable`), `z_cnn` bắn gai false-positive ở vùng nền bình thường nơi `z_vit <= 0`, kéo tụt `pcb4` (`-1.78 pp`), `transistor` (`-0.92 pp`), và `cable` (`-0.64 pp`, I-AUROC `-0.66 pp`).
  3. **Bug #3 — Thu gọn `GlobalHeadV3` từ `(16,12,16)` xuống `(8,6,8)`:** Làm `I-AUROC` giảm `-0.20 pp` (`98.553% → 98.359%`, chủ yếu ở `screw` `-0.90 pp` và `cable`).
  4. **Bug #4 — `pos_mult=1.00` quá sát trần `max_cal`:** Còn rò nhẹ trên `pcb2` AP (`46.15% → 41.23%`) và `chewinggum` (`-0.64 pp`).

---

## Lần lặp 5 (V12 — ViT-Gated Tri-Hybrid CNN + `WRN50 layer2`-Only `512-D` + 0-Byte Half-Patch Shift TTA + Restored `GlobalHeadV3`)

- **Giả thuyết:**
  1. **ViT-Agreement Gating cho CNN (`gate = alpha + (1 - alpha) * sigmoid((z_vit - 1.0) / 0.40)`):** Dập tắt 80% gai false-positive của CNN ở nền bình thường (`z_vit <= 0`) trên `pcb4`/`transistor`/`cable` trong khi giữ trọn 100% độ sắc nét pixel của CNN trên `tile`/`wood`/`chewinggum`/`pcb2`/`pcb3`/`cashew`. Thử cả 2 dạng: Linear-Gated (`gate * z_cnn`) và Additive Positive-Boost (`z_vit + w * gate * relu(z_cnn)`).
  2. **`WRN50 layer2`-Only (`512-D @ 56×56`) & `3×3` PatchCore smoothing & `0.4*L1 + 1.0*L2`:** Giảm nhiễu cạnh `layer1`, tiết kiệm 33% byte mỗi cột CNN để trả lại cột cho `DINOv2`/`DINOv3` và khôi phục `GlobalHeadV3` `(16,12,16)`. Thử thêm nhánh `WRN50 L2` có `S_top` Coreset nhỏ (`K=256, d=24`, ~9.5 KiB).
  3. **0-Byte Half-Patch Shift TTA (`+7 px` cho `v2_784`, `+8 px` cho `v3_896`, un-shift bằng bilinear `grid_sample` và trung bình trên cả `cal` và `test`):** Khử patch-boundary aliasing (tăng gấp đôi tần số Nyquist không gian hiệu dụng lên `112×112`) với **0 byte phát sinh trong `SC3B`** và hoàn toàn bất biến với tính bất đối xứng của đối tượng (`pcb`, `transistor`, `cable`).
  4. **Biên an toàn `pos_mult = 1.08–1.10`** để bảo vệ `pcb2`/`chewinggum` mà vẫn giữ cú nhảy `+4–5 pp` ở `transistor`.


### Kết quả thực nghiệm V12 (`pilot10` — `outputs_v12_pilot10/macro_summary.csv`, `10/10` feasible, `0` rank_def, `<= 255.04 KiB`)
| Tag (`256 KiB` raw SC3B) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| `V11_trihybrid_cnn12_256k` (V11 best) | **78.614%** | 82.212% | **80.413%** | 79.144% | 66.435% | 98.359% |
| `V12_l2only_ungated_256k` | 77.777% | 82.122% | 79.949% | 78.771% | 65.978% | 98.535% |
| `V12_l2nb3x3_ungated_256k` | 77.808% | 82.209% | 80.009% | 78.848% | 66.039% | 98.553% |
| `V12_l2_gated_lin_256k` | 77.800% | 82.216% | 80.008% | 78.892% | 65.930% | 98.557% |
| `V12_l2_gated_posboost_256k` | 77.666% | 82.239% | 79.953% | 78.885% | 65.928% | 98.577% |
| `V12_l12w04_posboost_256k` | 78.009% | 82.198% | 80.103% | 78.971% | 66.385% | **98.640%** |
| **`V12_l12w10_posboost_256k` (3 KỶ LỤC MỚI!)** | 78.364% | **82.304%** | 80.334% | **79.161%** | **66.587%** | 98.616% |
| `V12_l2_dualch_posboost_256k` | 77.675% | 82.167% | 79.921% | 78.851% | 65.940% | 98.531% |
| `V12_l12w10_posboost_tta_256k` *(có bug viền replicate!)* | 78.145% | 76.450% | 77.298% | 73.920% | 64.804% | 97.653% |
| `V12_l2_posboost_tta_dualpos_256k` *(có bug viền replicate!)* | 77.056% | 75.848% | 76.452% | 73.013% | 64.136% | 97.408% |

- **3 Kỷ lục mới trên `pilot10`:** `V12_l12w10_posboost_256k` lập kỷ lục **SmallPRO@5 (`79.161%`)**, **Pixel AP (`66.587%`, `+4.07 pp` vs V7)**, và **I-AUROC (`98.616%`, `98.640%` ở `l12w04`, `+1.35 pp` vs V7)**, đồng thời thắng V11 trên 7/10 lớp (`tile 78.75%`, `screw 87.86%`, `pcb4 69.37%`, `pcb3 82.69%`, `cashew 94.83%`, `pcb2 AP 47.09% +2.77 pp`, `VisA 82.304%`).
- **4 Phát hiện / Bug quan trọng ở V12:**
  1. **Phát hiện cốt lõi:** `WRN50 layer1` là thành phần THIẾT YẾU (`L2-only` mất `-2.88 pp` trên `tile` và `-0.81 pp` trên `wood` so với `L1+L2 1:1`).
  2. **Bug #1 (`pos_mult=1.08, pos_w=0.60`):** Nâng ngưỡng dead-zone làm cắt mất **`-1.51 pp` ở `transistor`** (`59.62% → 58.11%`) và `-0.44 pp` ở `cable` — đây là nguyên nhân chính làm AUPRO@5 tổng thấp hơn V11 `-0.079 pp`.
  3. **Bug #2 (`gh_ks=(16,12,16)` chiếm thêm `16.9 KiB`):** Cướp mất `44` cột `U_minor` (`66/111/137/55 → 58/98/124/45`). Giảm xuống `(12,8,12)` tiết kiệm `~9 KiB` (~24 cột trả lại `U_minor`) mà vẫn giữ `I-AUROC ~98.60%`.
  4. **Bug #3 (`galpha=0.15, gt=1.0` vẫn rò 21% gai CNN nền):** Ở `z_vit=0`, cổng vẫn mở `0.21` nên `pcb4` chỉ hồi `+0.36 pp` (`69.01 → 69.37%`). Siết cổng xuống `galpha=0.0..0.05, gt=1.2, gs=0.35` giảm rò nền xuống `3%` (~7x sạch hơn).
  5. **Bug #4 (CRITICAL — `mode="replicate"` trong `shift_image_half_patch`):** Tạo dải sọc kéo giãn nhân tạo 7–8 px dọc viền trên/trái, gây gai false-positive khổng lồ dọc viền trên các ảnh nền đồng nhất (`cashew -14.88 pp`, `pcb2 -6.54 pp`, `chewinggum -5.18 pp`), dù bên trong ảnh tín hiệu thực sự tăng rất mạnh (`wood 89.06%`, SmallPRO `+0.88 pp`; `pcb4` AP `+1.51 pp`; `pcb3` AP `58.53%`; `transistor` I-AUC `99.71%`). Sửa bằng `mode="reflect"` + **chỉ pha trộn vùng nội tâm `[1:-1, 1:-1]`** (giữ nguyên `m_orig` ở viền ngoài 1 ô).

---

## Lần lặp 6 (V13 — Tight ViT-Gated Tri-Hybrid `L1+L2` + Restored `pos_mult=1.00` & Lean `GlobalHeadV3(12,8,12)` + Bug-Free Interior Reflect TTA + Calibration-Gated Auto-Symmetry H-Flip TTA)

- **Mục tiêu:** Vượt dứt khoát kỷ lục `80.413%` của V11 lên **`80.7%–81.0%+`** trên `pilot10`, đồng thời giữ/đẩy tiếp kỷ lục **SmallPRO@5 (`> 79.3%`)**, **Pixel AP (`> 66.8%`)**, và **I-AUROC (`>= 98.60%`)** dưới đúng `<= 256 KiB` raw `SC3B`.


### Kết quả thực nghiệm V13 (`pilot10` — `outputs_v13_pilot10/macro_summary.csv`, `10/10` feasible, `0` rank_def, `<= 254.71 KiB`)
| Tag (`256 KiB` raw SC3B) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| `V11_trihybrid_cnn12_256k` (kỷ lục cũ V11) | 78.614% | 82.212% | 80.413% | 79.144% | 66.435% | 98.359% |
| `V13_v12fix_a15_p100_256k` | 78.607% | 82.308% | 80.457% | 79.275% | 66.573% | **98.560%** |
| `V13_tight_a05_t12_256k` | 78.734% | 82.374% | 80.554% | 79.353% | 66.646% | 98.551% |
| `V13_tight_a00_t12_256k` | 78.749% | 82.378% | 80.563% | 79.361% | 66.660% | 98.555% |
| **`V13_tight_a00_w28_256k` (KỶ LỤC MỚI!)** | 78.839% | **82.438%** | **80.639%** | **79.412%** | 66.668% | 98.551% |
| `V13_tight_a05_dualpos_256k` | 78.593% | 82.298% | 80.445% | 79.244% | 66.943% | 98.551% |
| `V13_tight_a00_inttta_256k` *(đã sửa sạch bug viền!)* | **78.918%** | 82.192% | 80.555% | 78.689% | **67.305%** | 98.477% |
| `V13_tight_a05_autohflip_256k` *(chỉ bật `tile`, `screw`)* | 78.782% | 82.374% | 80.578% | 79.373% | 66.681% | 98.555% |

- **Toàn bộ 8/8 cấu hình V13 đều vượt kỷ lục cũ V11 (`80.413%`)!**
  - **`V13_tight_a00_w28_256k` (single-pass, không cần TTA)** lập kỷ lục mới toàn diện: **Pilot10 AUPRO@5 = `80.639%`** (`+0.226 pp` vs V11, `+1.747 pp` vs V7), **SmallPRO@5 = `79.412%`**, **Pixel AP = `66.668%`** (`+4.15 pp` vs V7), **I-AUROC = `98.551%`** (`+1.26 pp` vs V7). Đáng chú ý: `tile 79.87%` (`+5.24 pp` vs V10!), `wood 89.19%` (`+2.55 pp`), `cashew 94.90%`, `chewinggum 83.59%`, `pcb3 82.75%`, `pcb2 81.46%` (AP `47.44%`).
  - **Auto-Symmetry H-Flip TTA (`0 byte`):** Tự bật chính xác chỉ trên `tile` (`+0.18 pp` → `79.46%`) và `screw` (`+0.06 pp` → `87.82%`), tắt 100% trên 8 lớp còn lại — tăng đồng loạt cả 4 chỉ số với **0 suy giảm** trên bất kỳ lớp nào.
  - **Interior-Only Reflect Half-Shift TTA (`0 byte`):** Sửa triệt để bug viền V12 (`VisA 76.45% → 82.19%`), đẩy **`pcb4` `+1.50 pp` lên `71.04%`** và **Pixel AP lên `67.305%`** (`+0.64 pp`), nhưng phép nội suy bilinear làm mờ nhẹ lỗi siêu nhỏ trên `pcb3`/`chewinggum`/`cashew` (`SmallPRO -0.67 pp`) → nên bản single-pass (+ Auto-HFlip) vượt trội hơn cả về điểm lẫn tốc độ 2×.
- **2 Điểm nghẽn cuối cùng phát hiện ở V13 (dù `a=0.0, t=1.3` vẫn đang tăng đơn điệu chưa tới đỉnh!):**
  1. **Heavy-Tail Specular Spikes của CNN ở vùng đuôi top-3% (`z_vit = 1.5..2.0`, đúng nơi `AUPRO@5` đo!):** `fit_pooled_qcal` chỉ chia cho `(q90 - q50)`. Trên `tile`/`wood` đuôi normal mỏng (`(q99.5-q50)/(q90-q50) ≈ 2.2`), nhưng trên bề mặt kim loại/mối hàn (`pcb4`, `cable`, `transistor`) đuôi CNN nặng gấp 2–3× (`z_cnn = +6..+12` trên mối hàn bình thường), nên vẫn kéo `pcb4` (`69.49%` vs `70.8%`), `cable`, `transistor` xuống nhẹ.
  2. **Ngân sách cột CNN (`aw_cnn=0.15`, `52` cột `768-D` = `20 KiB`):** Cắt `DINOv3_896` từ `169 → 129` cột và `DINOv2_784` từ `132 → 105` cột. Giảm `aw_cnn` xuống `0.08` (~28 cột) trả lại `~10 KiB` (~25 cột) cho ViT mà vẫn đủ sắc nét cho CNN.

---

## Lần lặp 7 (V14 — 0-Byte Heavy-Tail Calibration + Smooth Spike Cap + Lean CNN Budget `aw=0.08` + Higher Gated `w_cnn` + Auto-HFlip)

- **Mục tiêu:** Giải phóng hoàn toàn tiềm năng của đường cong đơn điệu `a=0.0, w_cnn=0.28 → 0.38/0.48` bằng chuẩn hóa đuôi nặng **0-byte** `spread = max(q90 - q50, (q99.5 - q50) / 2.5)` trên tập `calibration`, kiểm chứng trả lại cột cho ViT (`aw_cnn=0.08`) và kết hợp `Auto-HFlip`, hướng tới **`80.8%–81.0%+`** trên `pilot10` trước khi chốt nhà vô địch cuối cùng lên toàn bộ **Dev-27 (27/27 lớp + 10.000 bootstrap)**.


### Kết quả thực nghiệm V14 (`pilot10` — `outputs_v14_pilot10/macro_summary.csv`, `10/10` feasible, `0` rank_def, `<= 254.71 KiB`)
| Tag (`256 KiB` raw SC3B) | MVTec AUPRO@5 | VisA AUPRO@5 | **Pilot10 AUPRO@5** | SmallPRO@5 | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| `V13_tight_a00_w28_256k` (kỷ lục cũ V13) | 78.839% | 82.438% | 80.639% | 79.412% | 66.668% | 98.551% |
| `V14_tailcal_w28_256k` | 78.703% | 82.377% | 80.540% | 79.346% | 66.726% | 98.569% |
| `V14_tailcal_w38_t14_256k` | 78.832% | 82.453% | 80.642% | 79.422% | 66.728% | 98.577% |
| **`V14_tailcal_w48_t16_256k` (KỶ LỤC MỚI!)** | **78.979%** | **82.493%** | **80.736%** | **79.495%** | 66.767% | **98.607%** |
| `V14_tailcal_leancnn_w38_256k` (`aw=0.08`, 28 cols) | 78.675% | 82.285% | 80.480% | 79.190% | 66.445% | 98.601% |
| `V14_tailcal_scap6_w38_256k` (`softcap=6`) | 78.581% | 82.459% | 80.520% | 79.331% | 66.598% | 98.595% |
| `V14_tailcal_all4_w38_256k` *(All-4 Heavy-Tail!)* | 78.913% | 82.474% | 80.694% | 79.472% | 66.770% | 98.581% |
| `V14_tailcal_w38_autohflip_256k` *(Auto-HFlip!)* | 78.915% | 82.453% | 80.684% | 79.457% | **66.827%** | 98.594% |
| `V14_tailcal_lean_scap6_hflip_256k` | 78.506% | 82.318% | 80.412% | 79.225% | 66.468% | 98.598% |

- **Lập kỷ lục mới toàn diện trên cả 4 chỉ số (`V14_tailcal_w48_t16_256k`, single-pass):**
  - **Pilot10 AUPRO@5 = `80.736%`** (`+0.097 pp` vs V13, `+0.323 pp` vs V11, **`+1.844 pp` vs V7 `78.892%`**). `tile` chính thức vượt **80% (`80.04%`)**, `wood 89.27%`, `cashew 94.96%`, `pcb3 82.86%`, `pcb2 81.59%` (**AP `49.22%`, `+10.38 pp` so với V10!**).
  - **SmallPRO@5 = `79.495%`**, **Pixel AP = `66.767%`** (`66.827%` với Auto-HFlip), **I-AUROC = `98.607%`**.
- **2 Cải tiến 0-byte cộng dồn hoàn toàn sạch (`0/10` lớp bị tụt!):**
  1. **All-4 Heavy-Tail Calibration** (`all4` vs `cnn-only`): `+0.051 pp` AUPRO@5 (`80.642 → 80.694%`), `+0.050 pp` SmallPRO, `+0.043 pp` AP, **0 lớp tụt**.
  2. **Calibration-Gated Auto-Symmetry H-Flip (`thresh=0.14`)**: tự bật chính xác trên `tile` (`+0.08 pp`), `screw` (`+0.06 pp`, AP `+0.50 pp`), `wood` (`+0.28 pp` → `89.42%`, AP `+0.46 pp` → `82.05%`), tắt 100% trên 7 lớp còn lại — cộng thêm `+0.042 pp` AUPRO@5, `+0.100 pp` Pixel AP, **0 lớp tụt**.
- **2 Giả thuyết bị bác bỏ rõ ràng:** `leancnn` (`28` cột CNN, tụt `-0.16 pp`) và `softcap=6` (cắt đỉnh thật của `tile`/`wood`, tụt `-0.12 pp`).

---

## Xác nhận cuối cùng trên toàn bộ Dev-27 (27/27 lớp: 15 MVTec AD + 12 VisA + 10.000 Paired Image-Cluster Bootstrap)

- Kết hợp 3 thắng lợi cộng dồn sạch nhất từ V14 (`w48_t16` + `All-4 Heavy-Tail QCal` + `0-Byte Auto-HFlip`) chạy kiểm định toàn diện trên **Dev-27** (`run_v14_dev27_final.py`) ở 3 mức ngân sách raw `SC3B`: **`256 KiB`** (single-pass & auto-HFlip), **`128 KiB`**, và **`64 KiB`**, kèm 10.000 paired bootstrap so với `V4_b59_int8_256k`, `V6_dual_l2_w25_256k`, `V7_dual_v3b59_896_w45_256k`, `V7_128k`, `V7_64k`, `B0_int8_256k`, và `top_fp16_full`.


### Kết quả xác nhận cuối cùng trên toàn bộ **Dev-27 (27/27 lớp + 10.000 Paired Image-Cluster Bootstrap)**
Nguồn kiểm chứng: `outputs_v14_final_dev27/macro_summary.csv`, `outputs_v14_final_dev27/per_category.csv`, `outputs_v14_final_dev27/bootstrap_verdicts.json`. Toàn bộ 5 cấu hình đạt `27/27` feasible, `0` rank_def.

| Cấu hình (`SC3B` raw uncompressed) | Max KiB | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev-27 AUPRO@5** | **SmallPRO@5** | **Pixel AP** | **I-AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `top_fp16_full` (uncompressed FP16) | ~1–2 MiB | 81.83% | 86.31% | 84.07% | — | — | — |
| `V4_b59_int8_256k` | 255.55 | 82.663% | 87.208% | 84.935% | 84.190% | 56.976% | 97.802% |
| `V6_dual_l2_w25_256k` | 252.39 | 82.63% | 87.34% | 84.984% | — | 60.471% | 97.717% |
| `V7_dual_v3b59_896_w45_256k` (vô địch cũ) | 255.41 | 84.199% | 88.168% | 86.183% | 84.923% | 61.108% | 97.926% |
| `V14_final_singlepass_256k` (single-pass) | 255.79 | 86.353% | 88.416% | 87.384% | 85.918% | 64.100% | 98.714% |
| `V14_final_autohflip_256k` (`w=0.48, t=1.6`) | 255.79 | 86.389% | 88.416% | 87.403% | 85.937% | **64.139%** | 98.719% |
| **`V14_final_w55_autohflip_256k` (VÔ ĐỊCH CUỐI!)** | **255.79** | **86.428%** | **88.431%** | **87.430%** | **85.969%** | 64.098% | **98.722%** |
| `V14_final_autohflip_128k` (2× nhỏ hơn) | 127.97 | 85.826% | 87.569% | 86.697% | 85.308% | 62.973% | 98.308% |
| `V14_final_autohflip_64k` (4× nhỏ hơn) | 63.77 | 84.936% | 86.738% | 85.837% | 84.151% | 61.689% | 97.960% |

- **10.000 Paired Image-Cluster Bootstrap (Dev-27 Equal-Dataset Macro AUPRO@5, hậu bản vá kiểm toán PR #1):**
  - `V14_w55_autohflip_256k` vs `V7_w45_256k`: **`+1.232 pp`** `95% CI [+1.019, +1.451]` (**WIN**; MVTec **`+2.217 pp`** `[+1.906, +2.544]`, VisA `+0.246 pp` INCONCLUSIVE; `SmallPRO@5` **`+1.007 pp`** `[+0.545, +1.482]` **WIN**)
  - `V14_autohflip_256k` vs `top_fp16_full`: **`+3.324 pp`** `95% CI [+2.989, +3.666]` (**WIN**)
  - `V14_autohflip_256k` vs `B0_int8_256k`: **`+3.460 pp`** `95% CI [+3.110, +3.814]` (**WIN**)
  - `V14_128k` vs `V7_128k`: **`+0.697 pp`** `95% CI [+0.520, +0.877]` (**WIN**; MVTec `+1.664 pp` **WIN**, VisA `−0.270 pp` **EQUIV**, thoát `LOSS`)
  - `V14_64k` vs `V7_64k`: **`+0.101 pp`** `95% CI [-0.077, +0.274]` (**EQUIV**; MVTec `+0.859 pp` **WIN**, VisA `−0.658 pp` INCONCLUSIVE, thoát `LOSS`)
  - `V14_autohflip_256k` vs `V14_singlepass_256k`: **`+0.018 pp`** `95% CI [+0.003, +0.034]` (CI > 0 nhưng EQUIV theo biên ±0.5 pp)
  - `V14_w55_256k` vs `V14_autohflip_256k`: **`+0.026 pp`** `95% CI [+0.018, +0.035]` (CI > 0 nhưng EQUIV theo biên ±0.5 pp)
- **Báo cáo tổng kết đầy đủ:** `RESULTS_FINAL_OPTIMIZED.md`.
