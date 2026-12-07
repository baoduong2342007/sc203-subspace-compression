# Báo cáo Kết quả Thực nghiệm Hướng 1 (`B+/v3`) & Hướng 2 (`v4`) trên Dev-27

**Ngày:** 07/12/2026 · **Phần cứng:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GiB VRAM) · **PyTorch:** `2.7.1+cu128`  
**Phạm vi dữ liệu:** Toàn bộ **27 lớp Dev** (`15 MVTec AD` dùng mask center-crop chuẩn sau vá `5e811ba` + `12 VisA` dùng full-frame), chia tập khóa SHA-256 từ `manifests/`.  
**Thư mục kết quả gốc:** [outputs_dev27/](outputs_dev27/) ([macro_summary.csv](outputs_dev27/macro_summary.csv), [per_category.csv](outputs_dev27/per_category.csv), [bootstrap_verdicts.json](outputs_dev27/bootstrap_verdicts.json), [parity_check.csv](outputs_dev27/parity_check.csv)) và [outputs_pilot6/load_latency.json](outputs_pilot6/load_latency.json).

> **Lưu ý kiểm toán & parity (`216/216` phép kiểm):**
> - `top_fp16_full` và `B0` (`B+ INT8`) khớp Stage 1 (`stage1_h1_h2.csv`) với **`max_byte_diff = 0`**, chênh lệch AUPRO trên `top_fp16_full` chỉ `~0.0002–0.005 pp`.
> - `C0` (`2D-DCT INT4`) khớp **`max_byte_diff = 0`**, sai khác nhỏ cục bộ tối đa `1.63 pp` so với bảng L4 cũ do đổi dấu vector riêng (`eigh`) ở các trị riêng gần nhau giữa GPU L4 và RTX 5070 (Blackwell) khi nhân phải $C_m^\top$. Trong thực nghiệm này, mọi arm cùng dùng chung `PCASpectrum` sinh trên RTX 5070 nên đối chứng ghép cặp hoàn toàn công bằng 100%.
> - Toàn bộ **33 arm × 27 lớp** đạt `feasible = 27/27`, `rank_deficient = 0/27`, và `raw_kib_max <= budget_kib` tuyệt đối.

---

## 1. Kết quả Hướng 1: Tối ưu trong khuôn khổ lõi khóa `SC203 B+ / v3`

*(Giữ nguyên: `DINOv2-B/14-reg4`, `blocks 5..8`, `EV = 0.99`, phía `minor`, trộn `0.4 / 0.6`, không thêm mạng/head, giữ nguyên định dạng `SC3B` và decoder.)*

### 1.1. Bảng tổng hợp Equal-Dataset Macro (`0.5 × MVTec-15 + 0.5 × VisA-12`)

| Nhóm / Ngân sách | Arm | Raw KiB `Eq (Max)` | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | SmallPRO@5 | Pixel AP | I-AUROC | `leak_top` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `REF` Full | `top_fp16_full` | 1700.85 (1886.04) | 81.83% | 86.31% | **84.07%** | 83.19% | 56.02% | 97.43% | 0.0000 |
| `B0` Full | `B0_int8_full` (QR ON) | 307.78 (377.37) | 81.82% | 86.31% | **84.07%** | 83.18% | 56.02% | 97.43% | 0.0033 |
| `B0` 256k | `B0_int8_256k` (QR ON) | 251.77 (254.80) | 81.79% | 86.08% | **83.94%** | 82.80% | 56.08% | 97.47% | 0.0031 |
| `B1` 256k | `B1_noqr_256k` (**QR OFF**) | 251.77 (254.80) | 81.79% | 86.08% | **83.94%** | 82.80% | 56.08% | 97.47% | 0.0031 |
| `B0` 64k | `B0_int8_64k` (QR ON) | 63.80 (63.80) | 80.56% | 82.59% | **81.57%** | 78.79% | 55.98% | 97.00% | 0.0024 |
| `B1` 64k | `B1_noqr_64k` (**QR OFF**) | 63.80 (63.80) | 80.56% | 82.59% | **81.57%** | 78.79% | 55.97% | 97.00% | 0.0024 |
| `C0` Full | `C0_dct2d_full` (v3 gốc) | 156.12 (191.01) | 81.60% | 85.67% | **83.64%** | 82.63% | 55.68% | 97.39% | 0.3007 |
| `C1` Full | `C1_dctL_full` (chỉ DCT trái) | 156.14 (191.03) | 81.61% | 85.74% | **83.68%** | 82.64% | 55.59% | 97.40% | 0.2940 |
| `S1` Full | `S1_mseclip_full` | 156.14 (191.03) | 81.65% | 86.11% | **83.88%** | 83.10% | 55.76% | 97.42% | 0.1993 |
| **`S2` Full** | **`S2_gptq_full` (GPTQ)** | **156.14 (191.03)** | **81.78%** | **86.23%** | **84.00%** | **83.22%** | 55.79% | 97.38% | **0.0478** |
| `C0` 128k | `C0_dct2d_128k` | 126.05 (127.30) | 81.43% | 85.51% | **83.47%** | 82.22% | 55.63% | 97.49% | 0.2374 |
| `C1` 128k | `C1_dctL_128k` | 126.06 (127.32) | 81.56% | 85.47% | **83.52%** | 82.27% | 55.61% | 97.50% | 0.2326 |
| `S1` 128k | `S1_mseclip_128k` | 126.06 (127.32) | 81.62% | 85.81% | **83.72%** | 82.68% | 55.83% | 97.48% | 0.1577 |
| **`S2` 128k** | **`S2_gptq_128k`** | 126.06 (127.32) | 81.76% | 85.95% | **83.86%** | 82.82% | 55.87% | 97.41% | **0.0388** |
| **`S2W` 128k** | **`S2W_4060_128k` (GPTQ + 40/60)** | **125.50 (127.34)** | **81.99%** | **86.20%** | **84.10%** | **83.34%** | **56.05%** | 97.35% | **0.0388** |
| `C0` 64k | `C0_dct2d_64k` (v3 gốc) | 63.97 (63.97) | 81.33% | 83.56% | **82.44%** | 80.50% | 55.91% | 97.47% | 0.1173 |
| `C1` 64k | `C1_dctL_64k` | 63.99 (63.99) | 81.34% | 84.07% | **82.71%** | 80.89% | 55.92% | 97.39% | 0.1127 |
| `S1` 64k | `S1_mseclip_64k` | 63.99 (63.99) | 81.44% | 84.55% | **83.00%** | 81.41% | 56.23% | 97.44% | 0.0767 |
| **`S2` 64k** | **`S2_gptq_64k` (GPTQ)** | **63.99 (63.99)** | **81.75%** | **84.86%** | **83.30%** | **81.90%** | **56.39%** | 97.34% | **0.0188** |
| **`S2W` 64k** | **`S2W_4060_64k` (GPTQ + 40/60)** | **63.63 (63.63)** | **82.12%** | **85.21%** | **83.66%** | **82.58%** | **56.58%** | 97.29% | **0.0183** |

### 1.2. Kiểm định Paired Image-Cluster Bootstrap (10.000 lần) — Hướng 1

| Contrast | MVTec Δ (pp) | VisA Δ (pp) | **Eq-Macro Δ (pp)** | **95% CI (pp)** | Đánh giá theo tiêu chí `SC203_OPTIMIZATION_PLAN` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `C1_vs_C0_64k` | +0.016 | +0.511 | **+0.264** | `[+0.080, +0.453]` | Tương đương trong biên `±0.50 pp` (đơn giản hóa bỏ DCT phải) |
| `S1_vs_C1_64k` | +0.098 | +0.478 | **+0.288** | `[+0.095, +0.474]` | Trượt sát ngưỡng `+0.30 pp` (chênh `0.012 pp`) |
| **`S2_vs_C1_64k`** | **+0.408** | **+0.786** | **+0.597** | **`[+0.434, +0.765]`** | **PASS ĐẠT CHUẨN** (`≥ +0.30 pp` và `CI_low > 0`; giảm 6× rò phổ) |
| **`S2_vs_C0_64k`** | **+0.423** | **+1.298** | **+0.861** | **`[+0.675, +1.050]`** | **THẮNG LỚN** (kéo cả `SmallPRO@5 +1.41 pp`, `AP +0.47 pp`) |
| **`S2W_vs_C0_64k`** | **+0.789** | **+1.640** | **+1.214** | **`[+1.017, +1.417]`** | **THẮNG ĐỘT PHÁ** (63.6 KiB chạm `83.66%`, ngang `C0_full` 156 KiB!) |
| **`S2W_vs_C0_128k`** | **+0.560** | **+0.688** | **+0.624** | **`[+0.513, +0.739]`** | **Vượt `top_fp16_full`** (`84.10% vs 84.07%`) ở `125.5 KiB` |
| **`S2_vs_C1_full`** | **+0.166** | **+0.487** | **+0.326** | **`[+0.240, +0.411]`** | **WIN có ý nghĩa thống kê** ở cả chế độ full-rank |
| **`S2_full_vs_FP16`** | **-0.060** | **-0.082** | **-0.071** | **`[-0.105, -0.037]`** | **EQUIVALENT với FP16** (`-0.105 pp` vs ngưỡng `-0.50 pp` — giải quyết dứt điểm lỗi `INCONCLUSIVE -0.5006 pp` của `v3` cũ!) |
| `C0_full_vs_FP16` | -0.237 | -0.635 | **-0.436** | `[-0.532, -0.338]` | `INCONCLUSIVE` (lặp lại đúng hiện tượng trượt biên của `v3` cũ) |
| `B1_vs_B0_256k` | +0.001 | -0.002 | **-0.001** | `[-0.002, +0.001]` | **EQUIVALENT hoàn toàn**, tốc độ nạp **nhanh hơn ~2.2×–2.6×** |

**Đo độ trễ nạp (Load Latency) `B0` vs `B1` (`outputs_pilot6/load_latency.json` & `Dev-27 mean`):**
- `256 KiB`: `p50` giảm từ **`3.02 ms -> 1.14 ms` (`-62.4%`)**, `p95` giảm từ **`3.79 ms -> 1.63 ms` (`-57.1%`)**; trung bình Dev-27 giảm `3.62 -> 1.62 ms`.
- `64 KiB`: `p50` giảm từ **`1.00 ms -> 0.40 ms` (`-59.5%`)**, `p95` giảm từ **`1.59 ms -> 0.71 ms` (`-55.0%`)**; trung bình Dev-27 giảm `1.70 -> 0.85 ms`.

---

## 2. Kết quả Hướng 2: Kiến trúc Kế nhiệm `v4` (`blocks 5..9` + Soft-Spectral + Sharp Blend + Global/Layout)

*(Tất cả đều dùng chung 1 pass trích đặc trưng, không đổi encoder, không training.)*

| Ngân sách | Arm `v4` | Raw KiB `Eq (Max)` | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | **SmallPRO@5** | Pixel AP | I-AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `REF` | `top_fp16_full` (`b58`) | 1700.85 (1886.04) | 81.83% | 86.31% | **84.07%** | 83.19% | 56.02% | 97.43% |
| `REF` | `V4_b59_fp16_full` (`b59`) | 664.11 (831.54) | 82.44% | 87.20% | **84.82%** | 83.96% | 56.55% | 97.79% |
| **256k** | **`V4_b59_int8_256k`** (`INT8 + 40/60`) | 253.18 (255.59) | **82.66%** | 87.21% | **84.94%** | 84.19% | **56.98%** | **97.80%** |
| **256k** | **`V4_soft_s2_256k`** (`Soft 0.975 + GPTQ`) | **247.88 (255.78)** | 82.45% | **87.34%** | **84.90%** | **84.54%** | 56.24% | 97.60% |
| **256k** | **`V4_soft_blend_256k`** (`+ Sharp Blend`) | **247.88 (255.78)** | 82.44% | 87.28% | **84.86%** | **84.61%** | 55.95% | 97.60% |
| **256k** | **`V4_global_256k`** (`+ Global & 4×4 Layout`) | 255.07 (255.58) | 82.55% | 87.27% | **84.91%** | **84.60%** | 56.13% | **97.74%** |
| **64k** | **`V4_b59_s2_64k`** (`b59 + GPTQ + 40/60`) | **63.63 (63.63)** | 82.55% | **86.54%** | **84.54%** | 83.59% | 56.87% | **97.78%** |
| **64k** | **`V4_soft_s2_64k`** (`Soft + GPTQ + 40/60`) | **63.67 (63.67)** | **82.61%** | 86.53% | **84.57%** | 83.61% | **56.99%** | 97.76% |
| **64k** | `V4_soft_blend_64k` | 63.67 (63.67) | **82.61%** | 86.46% | **84.53%** | **83.66%** | 56.81% | 97.77% |
| Full | `V4_b59_s2_full` | 169.70 (211.78) | 82.43% | 87.17% | **84.80%** | 84.00% | 56.47% | 97.76% |
| Full | `V4_soft_s2_full` | 287.03 (340.28) | 82.24% | 87.19% | **84.71%** | 84.17% | 56.00% | 97.60% |
| Full | `V4_global_full` | 334.19 (387.44) | 82.24% | 87.17% | **84.70%** | 84.27% | 55.77% | 97.67% |

**Kiểm định Bootstrap (10.000 lần) — Hướng 2:**
- `V4_b59_int8_256k` vs `B0_int8_256k`: **`+0.990 pp`** `95% CI [+0.774, +1.208]` (**WIN**).
- `V4_soft_s2_256k` vs `B0_int8_256k`: **`+0.947 pp`** `95% CI [+0.702, +1.196]` (**WIN**), `SmallPRO@5` tăng **`+1.74 pp`** (`82.80% -> 84.54%`).
- `V4_soft_blend_256k` vs `top_fp16_full` (1.701 KiB): **`+0.780 pp`** `95% CI [+0.548, +1.014]` (**WIN vượt cả baseline không nén gấp 7× bộ nhớ!**), `SmallPRO@5` đạt **`84.61%`** (**#1 toàn bảng**, `+1.43 pp` vs `top_fp16_full`).
- `V4_b59_s2_64k` (`63.6 KiB`) vs `C0_dct2d_64k` (`64.0 KiB`): **`+2.092 pp`** `95% CI [+1.782, +2.420]` (**WIN**), đồng thời vượt luôn `top_fp16_full` (`1,701 KiB`) **`+0.47 pp`** với dung lượng nhỏ hơn **`26.7×`**.

---

## 3. Kết luận & Khuyến nghị hành động

1. **Cho bài báo `SC203 B+ / v3` hiện tại (Hướng 1 — không đổi lõi, có thể khóa `lock v2`):**
   - **`S2` (`Left-DCT + GPTQ`, `γ=0.01`)** đạt trọn vẹn mọi tiêu chí chấp nhận: **+0.597 pp** `[+0.434, +0.765]` so với `C1` ở `64 KiB`, và ở chế độ `full` đưa độ lệch so với `FP16` về **`-0.071 pp [-0.105, -0.037]`** (chính thức đạt **`EQUIVALENT`** thay cho `INCONCLUSIVE`).
   - Kết hợp thêm **`40/60` (`S2W_4060`)**: ở **`63.6 KiB`** đạt **`83.66%`** (**+1.214 pp** vs `C0@64k`), và ở **`125.5 KiB`** đạt **`84.10%`** (vượt mốc `FP16` gốc!).
   - **`B1` (`use_qr=False` cho `B+ INT8`)** tương đương tuyệt đối (`-0.001 pp`) và giảm thời gian nạp **`~60%`**.
2. **Cho nhánh kế nhiệm `v4` (Hướng 2 — bứt phá điểm số tuyệt đối):**
   - **`V4_b59_int8_256k` (`253.2 KiB`)** là cấu hình cân bằng mạnh nhất tổng thể (`84.94%` Dev AUPRO@5, `56.98%` Pixel AP, `97.80%` I-AUROC).
   - **`V4_soft_s2_256k` / `V4_soft_blend_256k` (`247.9 KiB`)** mạnh nhất về định vị lỗi nhỏ (`SmallPRO@5 = 84.54%–84.61%`, VisA `87.34%`).
   - **`V4_soft_s2_64k` (`63.7 KiB`)** đạt **`84.57%` AUPRO@5 · `56.99%` Pixel AP · `97.76%` I-AUROC**, vượt `top_fp16_full` tới `+0.50 pp` chỉ trong chưa đầy **64 KiB**.
3. **Thất bại đã loại trừ rõ ràng trên Pilot6 (không đưa vào bản cuối):** chuẩn hóa không gian `14×14` + `Local Contrast 15×15` làm tụt `-2.15 pp` AUPRO@5 do phá vỡ tỷ lệ hai thang `392/784` và làm mờ lỗi diện rộng trên `carpet`/`screw`/`chewinggum`.
