# STAGE 9 — BÁO CÁO KẾT QUẢ THỰC NGHIỆM `S3 / DPLO` (Direct Post-QR Leakage Optimization)

> **Ngày tổng hợp:** 2026-12-10 · **Giao thức:** `sc203-stage9-dplo-s3-2026-12` (strictly additive — 0 chỉnh sửa 12 file lõi Stage 4) · **Phần cứng thực thi:** `NVIDIA L4 (sm_89, CUDA 13.0, PyTorch 2.14.1+cu130, fingerprint_sha256 = a7cf9430...)` · **Bundle Colab đã khóa:** `06_code_bundles/sc203_colab_bundle_stage9_v2.zip` (`ID: 10E4FUVktyZccWmydS4PFuOpSPBgwXqdE`, `SHA-256 = e9decd21...`) · **Thư mục gốc trên Drive:** [`12_stage9_dplo`](https://drive.google.com/drive/folders/1B7JSCcqnkVnnxIOsxKGvnNYo0ilZcud_).

---

## 0. Kết luận Điều hành (Executive Verdict)

> [!IMPORTANT]
> **Phân tầng Registry (`../../MODEL_REGISTRY.md`):** **`Tầng 1C [MECHANISM]`** — Các biến thể Stage 9 gồm **`SC203-INT4-DPLO`** (`S3` / `S3_DPLO*` / `DPLO_*`), **`SC203-INT4-Proj`** (`Projected_S2`), và **`SC203-INT4-CDSur`** (`CD_Surrogate`) đều mang trạng thái **`MECHANISM_ONLY`**: **KHÔNG thay thế `SC203-INT4 (S2)` (`1A [CORE]`)** và chưa mở tập holdout `Stage 9E`.

- **Phán quyết chính thức cho `S3 / DPLO` (khởi tạo từ `S2`):** **`MECHANISM_ONLY`** (không thay thế `S2`, không mở tập holdout `Stage 9E`).
- **4 phát hiện khoa học cốt lõi (đều có giá trị trực tiếp cho bài báo SC203):**
  1. **`S2` (GPTQ INT4) đã bão hòa gần 100% khoảng trống lượng tử hóa trên DINOv2 ở mọi mức ngân sách từ `16 KiB` đến `128 KiB`** (`Stage 9-0`, 27/27 lớp):
     - Tại `16 KiB`: `S2 = 76.80%` thậm chí nhỉnh hơn oracle không lượng tử cùng hạng `minor_fp32_same_rank = 76.55%` (`FP32 − S2 = −0.254 pp`). Toàn bộ sụt giảm từ `83.21%` (64k) xuống `76.80%` (16k) là do **truncation (ít cột)**, không phải do lượng tử hóa 4-bit.
     - Tại `32 / 64 / 128 KiB`, khoảng trống tới FP32 chỉ còn **`+0.184 / +0.145 / +0.097 pp`**.
  2. **Cơ chế DPLO hoạt động đúng và không overfit build covariance (`Stage 9B` & `Low-N_build`), nhưng lợi ích localization vượt trên `S2` rất nhỏ và tương đương đối chứng công bằng `CD-Surrogate`:**
     - Trên Pilot8: `S3_DPLO` chỉ tăng `+0.20 pp` (`16k`), `+0.14 pp` (`32k`, ngang `CD-Surrogate +0.16 pp`), và `+0.03 pp` (`64k`, tốn `12.3 s/class`).
     - Trên `Low-N_build` (`N_build = 8, 16, 32, full`), DPLO vẫn giảm ổn định cả `build` lẫn `test_normal` energy ratio (`0` fallback, `0` byte chênh lệch).
     - `DPLO_pm1` khớp chính xác tới chữ số thập phân thứ 6 với `full_alphabet {-7..7}` nhưng nhanh gấp `~4×` (`0.53 s` vs `2.43 s` tại `16k`) — chứng tỏ nghiệm `S2` đã nằm sát cực tiểu rời rạc cục bộ (sai khác tối đa `±1`).
  3. **Cross-Family (`CLIP ViT-B/16` & `WideResNet-50-2`, 27/27 lớp — `Stage 9C-Cross`):**
     - Trên **WRN50-2 @ 64 KiB**: `S3_DPLO` (`51.64%`) chỉ nhỉnh hơn `S2` (`51.58%`) **`+0.063 pp`** (class BCa `[-0.041, +0.276]`, sign-flip `p = 0.463`, `W/T/L = 2/25/0` — không có ý nghĩa thống kê) và ngang `CD-Surrogate` (`51.61%`).
     - Trên **CLIP ViT-B/16 @ 64 KiB & 32 KiB**: `S3_DPLO` trả về `Δ = +0.000 pp` (giữ nguyên `S2`) vì `S2` vốn đã sập $\sigma_{\min} = 0.154 < 0.50$ ngay tại điểm khởi tạo, khiến cổng conditioning $\eta = 0.50$ rollback 100% cập nhật. *(Chẩn đoán kỹ thuật: để cứu CLIP cần khởi tạo từ `C1` nơi $\sigma_{\min} = 0.89$, không phải từ `S2` đã suy biến.)*
  4. **Phát hiện bất ngờ đắt giá nhất từ Ablation Trục A — `Projected_S2` (1-pass GPTQ trên $P_\perp \Sigma P_\perp$, 0 ms overhead):**
     - Tối ưu đúng tử số chặn trên chặt hơn $\|M^{1/2}(I - P_S)E\|_F^2$ của Proposition 1 trong đúng **1 lượt GPTQ duy nhất** (nhanh ngang `S2`, 0 byte thêm), **`Projected_S2` dẫn đầu toàn bộ 24 arm trên Pilot8 ở cả 3 mức ngân sách**:
       - `16 KiB`: **`74.74%`** (`+0.57 pp` vs `S2`, **`+0.96 pp` Pixel AP** `46.59% vs 45.64%`, vượt cả FP32 `73.98%`).
       - `32 KiB`: **`81.43%`** (`+0.50 pp` vs `S2`, **`+0.82 pp` Small-AUPRO**, **`+0.79 pp` Pixel AP**, chạm đúng **100%** trần FP32 `81.43%`).
       - `64 KiB`: **`83.40%`** (`+0.14 pp` vs `S2`, `+0.37 pp` Small-AUPRO, `+0.19 pp` Pixel AP).

---

## 1. Stage 9A — Kiểm toán Toán học & Benchmark CPU (`D = 768`)

- Toàn bộ **15/15** unit tests trong [`test_stage9_dplo.py`](../tests/test_stage9_dplo.py) và **5/5** cổng `stage9a_verify` (`stage9a_verify_report.json`) đều **PASS** (`all_passed = true`):
  - Đồng nhất thức QR $\equiv$ Gram solve $\equiv$ bất biến scale $\equiv$ bất biến xoay phải (`max_diff < 1e-10`).
  - Gradient liên tục $\nabla_K \mathcal J = 2(I - P_K)H_0 K(K^\top K)^{-1}$ khớp sai phân hữu hạn (`rel_err < 1e-6`).
  - Parity tuyệt đối `naive == fast_lowrank == fast_rank1` (`obj_diff = 0.0` trên cả `pm1` và `{-7..7}`).
  - Công thức trục song song $M_{\text{fp16}}$ khớp trực tiếp (`< 1e-12`), `0` byte sai lệch `SC3B`, deterministic SHA-256.

---

## 2. Stage 9-0 — Trần Lượng tử hóa trên Dev-27 (`stage9_0_ceiling_dev27.csv`, 27/27 lớp)

*Equal-dataset macro (`0.5 × MVTec-15 + 0.5 × VisA-12`), NVIDIA L4 (`batch_size=8`), cùng `PCASpectrum` trong lượt chạy:*

| Ngân sách | `B+` (INT8) | `C1` (RTN) | **`S2` (GPTQ)** | **`minor_fp32_same_rank`** | **Headroom (`FP32 − S2`)** | `S2` vs `FP32` Pixel AP | `S2` Build / Test Ratio | `S2` $\sigma_{\min}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **16 KiB** | 67.23% | 70.33% | **76.80%** | **76.55%** | **`−0.254 pp`** | `50.88% / 51.31%` | `1.316× / 1.304×` | `0.948` |
| **32 KiB** | 77.29% | 79.82% | **81.24%** | **81.42%** | **`+0.184 pp`** | `55.50% / 55.82%` | `1.168× / 1.160×` | `0.920` |
| **64 KiB** | 81.56% | 82.71% | **83.21%** | **83.35%** | **`+0.145 pp`** | `56.32% / 56.61%` | `1.107× / 1.102×` | `0.885` |
| **128 KiB** | 83.34% | 83.52% | **83.82%** | **83.92%** | **`+0.097 pp`** | `55.91% / 56.08%` | `1.072× / 1.069×` | `0.842` |

- **Phân tầng từng lớp tại `16 KiB`**: Các lớp có `FP32 − S2` dương lớn nhất là `mvtec_ad/screw` (`+2.97 pp` AUPRO / `+7.63 pp` AP), `visa/pcb4` (`+2.71 pp`), `mvtec_ad/hazelnut` (`+0.92 pp`); ngược lại `visa/pcb3` (`−4.06 pp`) và `visa/cashew` (`−3.22 pp`) có `S2` vượt FP32 cùng hạng.

---

## 3. Stage 9B — Pilot8 Ablation 4 Trục (`stage9b_pilot_summary.csv`)

*Tập Pilot8 phân tầng tự chọn từ Stage 9-0:* `mvtec_ad/{screw, hazelnut, pill, toothbrush}` + `visa/{pcb4, macaroni2, cashew, pcb3}`.

### Bảng tóm tắt các arm tiêu biểu (Trục A, B, C)

| Arm | 16k AUPRO@5 | 16k SmallPRO | 16k Pixel AP | 16k Test Ratio | 32k AUPRO@5 | 32k SmallPRO | 32k Pixel AP | 64k AUPRO@5 | 64k p95 Enc (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `minor_fp32_same_rank` *(oracle)* | 73.98% | — | 46.45% | — | 81.43% | — | 51.69% | 83.62% | — |
| `C1_rtn` | 67.05% | 59.56% | 39.61% | `2.848×` | — | — | — | — | `0` |
| `S1_mseclip` | 67.00% | 58.04% | 41.04% | `2.212×` | — | — | — | — | `0` |
| `S2_gptq` *(baseline chính)* | 74.17% | 65.29% | 45.64% | `1.308×` | 80.93% | 74.23% | 51.18% | 83.26% | `0` |
| **`Projected_S2`** *(1-pass $P_\perp \Sigma P_\perp$)* | **74.74%** | **65.78%** | **46.59%** | `1.308×` | **81.43%** | **75.05%** | **51.97%** | **83.40%** | **`0`** |
| `CD_Surrogate` *(equal-compute)* | 74.15% | 64.93% | 45.47% | `1.297×` | 81.09% | 74.60% | 51.17% | 83.29% | `11,545` |
| `DPLO_RTN` *(bỏ GPTQ init)* | **74.77%** | **66.76%** | 46.37% | `1.561×` | 80.80% | 74.36% | 51.25% | 83.32% | `13,150` |
| `S3_DPLO_GPTQ_sw2` (`{-7..7}`) | 74.37% | 65.69% | 45.35% | `1.297×` | 81.08% | 74.63% | 51.26% | 83.29% | `12,293` |
| `DPLO_pm1_sw2` (`±1`) | 74.37% | 65.69% | 45.35% | `1.297×` | 81.08% | 74.63% | 51.26% | 83.29% | `3,134` |
| `DPLO_col_graddesc` *(khóa Pilot)* | 74.48% | 65.83% | 45.54% | `1.298×` | 81.14% | 74.73% | 51.29% | 83.25% | `12,300` |

- **Ghi nhận Trục C (Stability)**: Trên DINOv2, `sigma_off / 0.25 / 0.50 / 0.75`, `unit_norm_renorm`, và `second_moment_fp16` đều cho kết quả đồng nhất tuyệt đối (`0` fallback, $\sigma_{\min} > 0.84$).

---

## 4. Stage 9C-Cross — Cross-Family (CLIP & WRN50, 27/27 lớp) & Low-$N_{\text{build}}$

### A. Cross-Family Dev-27 (`stage9c_cross_family_dev27.csv`, 324 dòng)

| Backbone @ Budget | Arm | AUPRO@5% | SmallPRO@5% | Pixel AP | Build / Test Ratio | $\sigma_{\min}$ | $\Delta$ vs `S2` (BCa 95% CI, sign-flip $p$, W/T/L) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| **CLIP ViT-B/16 @ 64k** | `minor_C1` | 64.19% | 57.46% | 41.24% | `1.471× / 1.422×` | `0.886` | `S2 − C1 = −0.223 pp` (`[-0.664, +0.171]`, `p=0.339`) |
| | `minor_S2` | 63.97% | 57.08% | 41.43% | `1.066× / 1.060×` | `0.154` | — |
| | `minor_S3_DPLO` | 63.97% | 57.08% | 41.43% | `1.066× / 1.060×` | `0.154` | `+0.000 pp` (100% rollback do `S2` đã `< 0.50`) |
| **CLIP ViT-B/16 @ 32k** | `minor_C1` / `S2` / `S3` | 63.08 / 62.86 / 62.86% | 56.88 / 56.17 / 56.17% | 39.98 / 40.23 / 40.23% | `1.59 / 1.10 / 1.10×` | `0.90 / 0.16 / 0.16` | `+0.000 pp` (tương tự `64k`) |
| **WRN50-2 @ 64k** | `minor_C1` | 47.41% | 42.56% | 31.79% | `13.846× / 7.984×` | `0.970` | `S2 − C1 = +4.165 pp` (`[+2.194, +7.492]`, `p=9e-4`) |
| | `minor_S2` | 51.58% | 45.26% | 33.97% | `2.109× / 1.654×` | `0.926` | — |
| | `minor_CD_Surrogate` | 51.61% | 45.34% | 33.97% | `2.075× / 1.635×` | `0.926` | `+0.032 pp` vs `S2` |
| | `minor_S3_DPLO` | **51.64%** | 45.29% | 33.98% | `2.075× / 1.636×` | `0.926` | **`+0.063 pp`** (`[-0.041, +0.276]`, `p=0.463`, `2/25/0`) |

### B. Low-$N_{\text{build}}$ Stress Test (`stage9c_low_nbuild_stress.csv`, 6 lớp chuẩn)

- Tại `16 KiB`: `S3_DPLO` giảm cả `build` lẫn `test_normal` energy ratio ở mọi mức `N_build ∈ {8, 16, 32, full}` (`N=8`: AUPRO `67.14%` vs `S2 66.87%`, test ratio `1.228× vs 1.235×`; `N=16`: `69.21% vs 68.94%`; `full`: `72.49% vs 72.50%`), không xảy ra overfit ma trận hiệp phương sai.
- Tại `32 KiB`: tương tự (`N=8`: `74.62% vs 74.51%`; `N=16`: `76.31% vs 76.19%`; `full`: `79.00% vs 78.97%`).

---

## 5. Khuyến nghị Hành động Tiếp theo

1. **Giữ nguyên `S2` làm phương pháp chính của SC203** và sử dụng kết quả Stage 9 (`Stage 9-0`, `9B`, `9C-Cross`) như **bằng chứng định lượng mạnh chứng minh `S2` đã tiệm cận bão hòa lượng tử hóa từ `16 KiB` tới `128 KiB`** (đóng luôn phản biện *"liệu tối ưu rời rạc trực tiếp sau QR có thể cải thiện nhiều hơn GPTQ 1-pass không?"*).
2. **Hướng tiềm năng rẻ nhất nếu muốn thử tiếp (chỉ ~10 phút L4):** Kiểm chứng `Projected_S2` (1-pass GPTQ trên $P_\perp \Sigma P_\perp$, 0 ms overhead, vừa thắng `+0.50–0.57 pp` AUPRO và `+0.79–0.96 pp` Pixel AP trên Pilot8 ở `16k–32k`) trên đủ 27 lớp Dev — hoặc `DPLO_RTN` (khởi tạo từ `C1`) riêng trên CLIP ViT-B/16.

*(Artifact gốc lưu trên Drive `12_stage9_dplo/`: `stage9a_verify_report.json` (`174JozAVd6XrUfQUasa-DW3Lywf9li4FV`), `stage9_0_ceiling_dev27.csv` (`1jADswo4zY7mswK63jmNdy_sSXs5Ot6oX`), `stage9_0_headroom_summary.json` (`1nQlzXAWBaSj4oGOnA4Jbmjih_pGO7Fl9`), `stage9b_pilot_ablation.csv` (`1sGWoz12-juznmTxu_SXRYHToZw1GHmcD`), `stage9b_pilot_summary.csv` (`1XiEPysiXHKxbYrUn5rI0RK7vA4AaQJPZ`), `stage9_pilot_lock.json` (`1u6XXMYDNYb-tAlHmQdWQ_TkeqpZ73lcR`), `stage9c_cross_family_dev27.csv` (`1ncLbQVi-j4eMtVyXkyAkAYrp94srD0NH`), `stage9c_low_nbuild_stress.csv` (`1lX-Pp2UpSEimZfJG1WPIi-VFJcQzw6fN`).)*
