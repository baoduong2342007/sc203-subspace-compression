# STAGE 8 — BÁO CÁO TỔNG HỢP & KHÉP KÍN BÀI BÁO SC203 (`Paper Closure Suite` + `Stage 8B Cross-Family` + `Stage 8C Patch`)

> **Ngày tổng hợp & cập nhật:** 2026-12-08 (Stage 8 + 8B) · **2026-12-09 (Stage 8C Patch + Kết quả Server MVTec AD 2 Private: `SC203-BPlus-256KiB` & `SC203_S2_64`)** · **Giao thức:** `sc203-stage8-paper-closure-2026-12`, `sc203-stage8b-cross-family-blocks-2026-12` & `sc203-stage8c-rppca-tight-ext-fp16-2026-12` · **Phần cứng thực thi:** `NVIDIA L4 (sm_89, CUDA 13.0, PyTorch 2.14.1+cu130)` · **Phiên đồng thẩm định Codex (Stage 8 + 8B + 8C):** `sc203_stage8_closure_review_v2` (`gpt-6.2-astra`, 4 lượt — *signed off*).
>
> **Notebook Colab đã chạy trên Drive:** [`SC203_Stage8_Paper_Closure_Colab.ipynb`](https://colab.research.google.com/drive/16xbnZVkaosiByPcOyrjze9oZc8ksU6ZS) (`SHA-256 = 5f1c093ec4925298a513e2193b434913bf9f072cd07985fe6879926e2ff2c104`, đã chạy đủ Cell 9–11) · **Thư mục kết quả gốc trên Drive:** [`10_stage8_paper_closure`](https://drive.google.com/drive/folders/1ACW8Q-m8XIxMzNTN0rf5i4bOUZstTguW) · **Bảng kiểm toàn vẹn local:** [`MANIFEST.csv`](../results/stage8_paper_closure/MANIFEST.csv) (**53/53 file CSV/JSON**: 41 file Stage 8+8B + 9 file Stage 8C Patch + 2 snapshot bảng xếp hạng MVTec AD 2 Private + 1 file kiểm toán `ad2_public_classf1_audit.json`).

---

## 0. Tóm tắt Điều hành cho Cả nhóm (Executive Summary)

**Stage 8** hoàn tất toàn bộ thực nghiệm đối chứng công bằng (Bảng 8), chứng minh cơ chế toán học của `S2` (Định lý M1/M3), kiểm tra độ bền siêu tham số & tiền xử lý, mở rộng liên-họ backbone (**WideResNet-50-2**, **CLIP ViT-B/16**) và cắt lớp block **DINOv2**, đối chứng ngoài trên **MPDD / MVTec LOCO / MVTec AD 2**, đánh giá khóa trước trên **KolektorSDD2**, đóng gói nộp private **MVTec AD 2 (`S2_64k`)**, và đo chi phí thực thi **L4 GPU / x86_64 CPU** cùng dung lượng **1 → 5,000 SKU**.

### 0.1. Các kết luận cốt lõi (Lead Takeaways)

1. **Đánh bại toàn diện các đối thủ cùng đặc trưng DINOv2-B/14 dưới trần 64 KiB & 256 KiB (Dev-27):**
   - Dưới trần **64 KiB** (`<= 65,536 B`, 0 lớp vượt trần): **`S2` (`83.27%` AUPRO@5%, `95.64%` AUPRO@30%, `81.66%` Small-AUPRO@5%, `56.41%` Pixel AP, `97.44%` I-AUROC)** bám sát oracle FP32 cùng hạng (`83.35%`, chỉ cách `0.086 pp`) và vượt:
     - `C1` (Left-DCT + RTN INT4): **`+0.598 pp` obs / `+0.600 pp` boot** (class-level BCa `[+0.279, +0.994]`, sign-flip `p = 0.0024`).
     - `B+` (INT8): **`+1.703 pp` obs** (class BCa `[+1.052, +2.615]`, `p = 1e-4`).
     - **Các baseline phía top 4-bit công bằng (A5):** `top_left_dct_s1` (`81.10%`), `top_left_dct_rtn` (`81.06%`), `top_left_dct_s2` (`80.85%`), và kể cả `top_fp32_same_rank` (`81.24%`) — `S2` thắng cả 4 từ **`+2.03` đến `+2.42 pp` obs** (image-boot **WIN**, class BCa toàn bộ `> 0`, `p <= 0.021`).
     - **Các baseline ngoài dưới trần 64 KiB:** `RP-PCA Tight FP16` (*Stage 8C binary-search*, **`63.47 KiB`**, **`82.52%`** AUPRO@5%, `52.87%` AP — `S2` cao hơn **`+0.751 pp` obs / `+0.768 pp` boot**, image CI `[+0.447, +1.093] > 0`, và thắng áp đảo **Pixel AP `+3.55 pp`**, class BCa `[+2.13, +5.76]`, `p = 5.0e-4`), `RP-PCA FP16` gốc (`28.88 KiB`, `80.79%`, `S2 +2.48 pp` **WIN**), `Coreset-PQ (K=16)` (`66.17%`, **`+17.10 pp` obs WIN**), `Coreset-INT8` (`60.62%`, **`+22.65 pp` obs WIN**), `Mean-Only` (`36.81%`), `Diag-LW` (`31.45%`).
   - Tại ngân sách **siêu thấp 16 KiB & 32 KiB**, khoảng cách của `S2` nới rộng rõ rệt: **`32 KiB`: `81.30%`** vs `C1 79.76%` (`+1.54 pp`) vs `B+ 77.28%`; **`16 KiB`: `76.71%`** vs `C1 70.25%` (**`+6.46 pp`**) vs `B+ 67.16%`.
   - Tại **256 KiB**, `B+` (`83.93%`, `251.77 KiB`) thắng `Coreset-INT8` (`74.24%`, `+9.70 pp` **WIN**), `Coreset-PQ (K=64)` (`80.51%`, `+3.42 pp` **WIN**), `RP-PCA FP16` gốc (`83.12%`, `+0.81 pp` **WIN**), và **tương đương trên AUPRO@5%** với `RP-PCA Tight FP16` (`83.76%`, `254.73 KiB`, `+0.169 pp` `[+0.032, +0.314]` **EQUIV**) trong khi vẫn thắng có ý nghĩa về **Pixel AP (`56.08%` vs `55.25%`, `+0.834 pp`, `p = 0.0041`)**.
   - Tại **full-rank (`156.12 KiB`)**, `S2` (`83.97%`) tương đương `top_fp16` (`84.07%`, `1,700.85 KiB`, `W/T/L = 0/27/0` trong biên `±0.50 pp`) và nhỉnh hơn `Full Mahalanobis LW` (`83.55%`, `1,156.85 KiB` = `1.13 MiB`, nhỏ hơn `7.4×`).
2. **Xác nhận trên tập giữ ngoài khóa trước (`KolektorSDD2`) & 3 tập ngoài cố định (`MPDD`, `MVTec LOCO`, `MVTec AD 2`):**
   - Trên **KolektorSDD2** (`N_build=128`, `N_test=1004`, pre-lock & post-lock SHA-256), **`S2_64k` đạt `94.62%` AUPRO@5%** (`92.27%` SP5 vs `top_fp16` `91.67%`, `68.28%` AP, `96.33%` I-AUROC), vượt qua **3/3 đối chứng xác nhận khóa trước** (Bonferroni $K=3$): vs `C1` **`+0.492 pp`** `[+0.143, +0.929]`, vs `Coreset-INT8` **`+9.547 pp`** `[+6.042, +13.891]`, vs `Coreset-PQ` **`+4.839 pp`** `[+2.806, +7.398]`; đồng thời vượt `single_784_S2` (`+1.473 pp`), `top_s1` (`+0.948 pp`), và trong bản vá thăm dò Stage 8C vượt `RP-PCA Tight` (`93.92%`, `63.37 KiB`: **`+0.694 pp`**, CI95 `[+0.145, +1.276]`, Pixel AP **`+4.92 pp`**).
   - Trên **MPDD (6L)** và **MVTec LOCO (5L)** dưới trần 64 KiB, `S2` dẫn đầu tuyệt đối mọi baseline **kể cả `RP-PCA Tight` (`63.6 KiB`)**: `MPDD 87.47%` vs `single_784 85.85%` / **`RP-PCA Tight 84.17%` (`+3.29 pp` WIN)** / `RP-PCA orig 81.01%` / `top_s1 77.32%` / `Coreset-PQ 66.37%`; `LOCO-all 42.28%` vs **`RP-PCA Tight 39.56%` (`+2.72 pp` WIN)** và `LOCO-struct 78.29%` vs **`RP-PCA Tight 74.44%` (`+3.85 pp` WIN, Small-AUPRO `+4.44 pp` WIN)**. Đồng thời Stage 8C bổ sung mốc không nén **`top_fp16` full Small-AUPRO@5%** xác nhận `S2_full` giữ **EQUIV** trên cả MPDD (`−0.15 pp`), LOCO-all (`−0.09 pp`), LOCO-logical (`+0.10 pp`) và AD2 public (`+0.05 pp`).
3. **Chứng minh cơ chế toán học & xác định rõ ranh giới hoạt động (Mechanisms & Boundaries):**
   - **Định lý M3** (chặn trên rò rỉ năng lượng sau QR) đúng **1,296 / 1,296 trường hợp (`100%`)** trên mọi backbone và nhóm block (`id_res_max <= 1.32e-8`). Tỷ số năng lượng nền sau QR trên Dev-27 @64k giảm đơn điệu `raw_rtn 4.44 → C1 1.75 → S1_diagH 1.50 → H_0.5 1.17 → S2 1.11` (trên tập test-normal: `4.22 → 1.70 → 1.47 → 1.16 → 1.10`).
   - **Mở rộng sang CNN & CLIP cho thấy ranh giới trung thực rất giá trị:**
     - Trên **WideResNet-50-2** (`D=1536`), `S2` cải thiện mạnh lượng tử hóa nhánh minor (**`+4.858 pp` obs / `+4.914 pp` boot**, Holm `p = 0.0008`; tỷ số rò giảm `14.68 → 2.19`), nhưng ở trần 64 KiB nhánh `top_s1` (`57.12%`) vẫn thắng `minor_S2` (`51.90%`) vì `k_minor = 680` quá lớn khiến 64 KiB chỉ giữ được `m = 80` cột (`11.8%` không gian minor).
     - Trên **CLIP ViT-B/16** (`D=768`), `minor_S2` (`63.93%`) **không vượt** `minor_C1` (`64.29%`, `−0.363 pp` obs, Holm `p = 0.086`, **INCONCLUSIVE**) và thua `top_s1/s2` (`65.00% / 65.27%`). Chẩn đoán giải thích nhất quán: DCT trái không triệt được ngoại lai của CLIP (`peak_to_l2_max`: `0.9668 → 0.9759`) và `S2` làm tụt `decoded_sigma_min` xuống `0.1549` (so với `0.887` trên DINOv2 và `0.925` trên WRN50).
4. **Hiệu quả triển khai thực tế:** Ở quy mô **5,000 SKU** (dùng chung backbone `124.58 MiB`), tổng dung lượng **`S2_64k` chỉ `436.93 MiB`** so với `top_fp16` **`8,429.51 MiB`** (**giảm `19.29×` tổng / `26.6×` riêng bank**). Trên **CPU x86_64** (6 lớp), `S2_64k` nạp bank trung vị **`5.73 ms`** (đã gồm QR `2.69 ms`) và chấm điểm từ đặc trưng đã trích xuất **`5.12 ms`** so với `top_fp16` (`26.32 ms` / `17.51 ms` — nhanh hơn **`4.6×` nạp và `3.4×` chấm điểm**).

### 0.2. Ranh giới phát biểu bắt buộc giữ khi viết bài báo (Antigravity × Codex Guardrails)

| Vấn đề | Quy tắc diễn đạt bắt buộc (KHÔNG được phóng đại) |
| :--- | :--- |
| **Dual-scale vs Single-scale 784 @64k** | Ghi nhận trung thực: trên **Dev-27 @64k**, `single_784_S2` đạt **`83.71%`** vs `dual-scale S2` **`83.27%`** (`Δ_obs = −0.444 pp`; image-cluster boot `−0.412 pp` `[-0.692, -0.130]` nghiêng về single-784, trong khi class-level BCa `[-1.339, +0.220]`, `p = 0.294` là **INCONCLUSIVE** — không tuyên bố tương đương). Trên dữ liệu ngoài @64k, dual-scale `S2` cao hơn trên **MPDD** (`87.47 vs 85.85%`), **LOCO** (`all 42.28 vs 40.00%`, `struct 78.29 vs 76.05%`) và **KolektorSDD2** (`94.62 vs 93.14%`, **`+1.473 pp`**), trong khi single-784 cao hơn trên **AD2 public** (`43.62 vs 40.13%`). |
| **Cross-family (WRN50 & CLIP)** | Tách bạch **2 câu hỏi**: (1) *`S2` có cải thiện lượng tử hóa minor-subspace so với `C1` không?* → Có rõ rệt trên **WRN50** (`+4.858 pp` obs, Holm `p = 0.0008`) và mọi nhóm block DINOv2 (`+0.69` đến `+8.00 pp`), nhưng **INCONCLUSIVE** trên **CLIP B/16** (`−0.363 pp` obs, Holm `p = 0.086`). (2) *Minor-subspace có tối ưu ở 64 KiB không?* → Nhánh `top` thắng trên cả WRN50 và CLIP ở 64 KiB. Diễn đạt nguyên nhân chẩn đoán bằng *"nhất quán với (`consistent with`)"* (năng lực 80 cột của WRN50; ngoại lai bền và `sigma_min = 0.1549` trên CLIP) thay vì khẳng định nhân quả tuyệt đối. |
| **Số chuẩn Stage 7 vs Stage 8 (`batch_size=4 vs 8`)** | Dùng **`83.27%` (`83.267%`)** trong Abstract, Bảng 8 và mọi so sánh Dev-27 cùng lượt chạy Stage 8 (`batch_size=8`). Dùng **`83.171%`** khi trích dẫn lịch sử Stage 7 (`batch_size=4`). Trong mục Tái lập, ghi rõ cả hai giá trị (**`83.171% → 83.267%`, `+0.096 pp`**) là độ nhạy quan sát của codec 4-bit giữa hai cấu hình batch (FP16 chỉ lệch `+0.0002 pp`; 29 dòng external khớp `0.0000 pp`), và dẫn chiếu chéo quan sát tương tự trên RTX 5050 (`+0.10 pp`) ở `11_baseline_package_v1`. Mọi đối chứng luôn tính ghép cặp **trong cùng một lượt chạy**. |
| **Provenance KolektorSDD2** | **Không** gọi là *"dataset chưa từng thấy tuyệt đối"*. Ghi chuẩn: *"KolektorSDD2 từng được dùng trong nhánh tiền nhiệm SC203 v2; tuy nhiên giao thức `S2` & Bảng 8 cùng 3 đối chứng xác nhận (`C1`, `Coreset-INT8`, `Coreset-PQ`) được khóa bằng SHA-256 trước lần đánh giá đầu tiên của chúng trên tập này."* Tách `single_784` và `top_s1` khỏi họ xác nhận $K=3$. |
| **RP-PCA (Orig vs Tight 8C) & AD2 Private Server** | Báo cáo **cả hai** biến thể `RP-PCA`: bản khóa gốc (`28.88 KiB` @64k) và bản vá Stage 8C **Tight Binary-Search (`63.47 / 127.21 / 254.73 KiB`)** để loại bỏ hoàn toàn phản biện under-spending. Diễn đạt trung thực: trên **Dev-27 @64k**, `S2` cao hơn `RP-PCA Tight` **`+0.751 pp`** AUPRO@5% (image CI `[+0.447, +1.093] > 0`, `INCONC` dưới biên `±0.50`; class BCa `[-0.315, +1.347]`, `p = 0.074`) và thắng áp đảo **Pixel AP (`+3.55 pp`, `p = 5.0e-4`)**; ở **256 KiB**, `B+` **EQUIV** `RP-PCA Tight` trên AUPRO@5% (`+0.169 pp` `[+0.032, +0.314]`) và thắng Pixel AP (`+0.83 pp`, `p = 0.0041`). Trên dữ liệu ngoài @64k, `S2` **WIN** rõ rệt trên **MPDD (`+3.29 pp`)** và **LOCO (`+2.72 pp` all / `+3.85 pp` struct)**, thắng thăm dò **KolektorSDD2 (`+0.69 pp`, AP `+4.92 pp`)**, còn trên **AD2 public** `RP-PCA Tight` lặp lại hiện tượng detector-shift (AUPRO cao hơn `+2.35 pp` nhưng Pixel AP thấp hơn `−4.51 pp`). Với **MVTec AD 2 private**, đã có **điểm chấm chính thức trên server `www.benchmark.mvtec.com`** cho cả **`SC203-BPlus-256KiB`** (`06.12.26`, `56.08%` / `47.35%`) lẫn **`SC203_S2_64`** (`09.12.26`, `54.55%` / `45.83%`); giữ ghi chú minh bạch rằng `S2_64k` là cấu hình dual-scale khóa từ Dev-27 và trường `Runtime/Memory` trên leaderboard của `SC203_S2_64` hiện để `n/a`. |
| **AD2 128k FP32 control** | Chỉ kết luận hẹp đúng bằng chứng: ở `128 KiB` trên AD2 public, `S2` (`42.34%`) bám sát bộ dò **FP32 cùng hạng** (`42.38%`) trong `0.04 pp`; kết quả này giải thích chênh lệch `S2 vs C0` ở 128k nhưng không giải thích toàn bộ khoảng cách AD2 nói chung. |

---

## 1. Bảng Đóng các Mục `[PENDING]` của Bản thảo Bài báo (`Manuscript Closure Ledger`)

Tham chiếu trực tiếp tới bản thảo làm việc tiền-Stage 7/8 lưu tại [`drafts/sc203_paper_pre_stage7_draft.pdf`](drafts/sc203_paper_pre_stage7_draft.pdf) (`352,509 B`, `SHA-256 = fe18959d068629cf0f33e62d8613e7f76fcd7f6c0a0a74734e0d507d5bba81f7`, *historical working draft, predates Stages 7 and 8*).

| Vị trí trong bản thảo (`Anchor`) | Nội dung `[PENDING]` / Threat cũ | Hướng xử lý & Số liệu chuẩn để dán vào bài báo | File kết quả gốc & khóa dòng | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| **Table 8 / Sec. 5.7** (tr. 10) | `[PENDING: External comparison]` (`Single-scale`, `kNN coreset+INT8/PQ`, `PatchCore WRN50`) | **Thay bằng Bảng 8 đầy đủ (gồm Stage 8C Tight RP-PCA)** (Mục 2.1 bên dưới): `S2_64k = 83.27%` vs `Coreset-INT8 60.62%`, `Coreset-PQ(K=16) 66.17%`, `RP-PCA orig 80.79% (28.88 KiB)`, **`RP-PCA Tight 82.52% (63.47 KiB, AP 52.87% vs 56.41%)`**, `top_s1 81.10%`, `single_784_S2 83.71%`; `B+_256k = 83.93%` vs `Coreset-PQ(K=64) 80.51%`, `Coreset-INT8 74.24%`, `RP-PCA Tight 83.76% (254.73 KiB)`; kèm mốc không giới hạn `Coreset-FP16 85.53% (46.39 MiB)`, `Full Mahal LW 83.55% (1.13 MiB)` và PatchCore WRN50 trong `patchcore_control/`. | `session1_table8_dev27/stage8_table8_dev27.csv`, `stage8_dev27_bootstrap.json`, `stage8_dev27_class_stats.json`, `session3_blind_and_external/external_frozen_table8/stage8_external_frozen_table8.csv`, **`session5_stage8c_patch/stage8c_*.{csv,json}`** | **ĐÃ ĐÓNG** |
| **Sec. 5.2** (tr. 6–7) | `[PENDING: Small-AUPRO@5% and Small-frac AUPRO@5% on MPDD, LOCO, AD2]` | **Điền đầy đủ cả mốc không nén `top_fp16` full (Stage 8C) lẫn các arm nén + paired bootstrap 10,000 lần:** `top_fp16` full vs `S2_full` vs `S2_64k`: **MPDD** `SP5 = 88.55 / 88.40 (EQUIV) / 88.10%` (`SFrac = 86.66 / 86.38 / 85.40%`), **LOCO-all** `61.26 / 61.17 (EQUIV) / 59.98%` (`struct 78.95 / 78.51 / 78.41%`), **AD2 public** `40.84 / 40.90 (EQUIV) / 37.04%`, **KolektorSDD2** `91.67 / — / 92.27%`. (Xem Bảng 3.1.A & 3.1.D). | `session3_blind_and_external/external_frozen_table8/stage8_external_frozen_table8.csv`, `kolektorsdd2_prelocked/kolektorsdd2_results.csv`, **`session5_stage8c_patch/stage8c_external_patch.csv` & `stage8c_external_small_aupro_bootstrap.json`** | **ĐÃ ĐÓNG** |
| **Sec. 5.6** (tr. 9) | `[PENDING: CPU and embedded-GPU timing on more classes, breakdown]` | **Điền số đo 6 lớp (L4 GPU + x86_64 CPU) & 5,000-SKU footprint:** L4: `S2_64k` load `2.58 ms` (QR `0.82 ms`), score (precomputed features) `4.81 ms`, Q-VRAM `486 KiB`. CPU x86_64: `S2_64k` load `5.73 ms` (QR `2.69 ms`), score `5.12 ms` vs `top_fp16` `26.32 / 17.51 ms`. *(Ghi chú: không có Jetson/embedded-GPU vật lý; nêu rõ phần cứng thực đo là NVIDIA L4 + x86_64 CPU).* | `session4_mvtec_ff_viz_profile/stage8_multiclass_gpu_cpu_profile.csv`, `stage8_multi_sku_footprint.csv` | **ĐÃ ĐÓNG** *(L4 + CPU)* |
| **Sec. 5.4** (tr. 8) | `[PENDING: reconcile +2.096 pp decomposition vs 2.51 pp FP32 point diff on AD2]` | **Bổ sung giải trình từ Stage 5 + kiểm chứng mới AD2 128k:** Độ lệch `+2.096` vs `+2.51 pp` ở Stage 5 đến từ khác biệt lưới tích phân theo bin kích thước vs AUPRO chuẩn; đồng thời Stage 8 xác nhận `AD2 @128k`: `S2 = 42.34%` bám sát `fp32_same_rank = 42.38%` (`C0 = 42.58%`, AP thấp hơn). | `session2_s2_mechanism_dev27/stage8_ad2_128k_fp32_control.csv` + `results/posthoc_ad2_pr_bins.csv` | **ĐÃ ĐÓNG** |
| **Sec. 6 — Threats to validity** (tr. 10) | `τ=0.99`, `blocks 5–8`, `scale weights / post-processing`, `only DINOv2`, `no multiple-comparison / class-level stats`, `MVTec center-crop` | **Đóng toàn bộ 6 threats:** (1) `τ` sweep đạt đỉnh tại `0.99`; (2) `mid 5..8` vượt `early 1..4` (`+15.3 pp`) & `late 8..11` (`+1.57 pp` FP16); (3) micro-controls ổn định; (4) mở rộng sang **WRN50** & **CLIP B/16** kèm ranh giới minh bạch; (5) bổ sung **BCa + sign-flip + Holm/Bonferroni**; (6) **MVTec Full-Frame** giữ nguyên toàn bộ kết luận (`S2_64k 83.40%` vs `FP16 83.50%`) + kiểm toán mất mát GT do center-crop. | `session2_s2_mechanism_dev27/*.csv`, `session2_cross_family_and_blocks/**`, `session4_mvtec_ff_viz_profile/mvtec_fullframe_results.csv` | **ĐÃ ĐÓNG** |
| **Sec. 5.1 / Sec. 6** (tr. 5, 10) | *v3 full miss margin by 0.0006 pp (`C0 = −0.413`, CI `[-0.5006, -0.328]`)* | **Cập nhật bằng Stage 7 + Stage 8 (`S2`):** `S2_full` (`156.1 KiB`) đạt **`83.97%`** (`−0.098 pp` obs vs `top_fp16`, BCa `[-0.161, -0.041]`, `W/T/L = 0/27/0`, lớp tệ nhất `pcb3 −0.46 pp`) → **lọt gọn biên tương đương `±0.50 pp`**! | `session1_table8_dev27/stage8_table8_dev27.csv`, `stage8_dev27_class_stats.json`, `stage7_v3_optim/` | **ĐÃ ĐÓNG** |
| **AD2 Private Benchmark** | Chưa có điểm chính thức trên server | **Đã có điểm chính thức trên `www.benchmark.mvtec.com` cho cả 2 bản nộp:**<br>• **`SC203-BPlus-256KiB`** (`06.12.26`, `248.9 KiB`, `58 ms`, `234 MB`): `test_private` **`56.08%` AU-PRO@0.05 / `25.17%` SegF1** (`77.91%` ClassF1*); `test_private_mixed` **`47.35%` / `15.51%`** (`78.02%` ClassF1*).<br>• **`SC203_S2_64`** (`09.12.26`, `64.0 KiB`, nhỏ hơn `3.89×`): `test_private` **`54.55%` AU-PRO@0.05 (`−1.53 pp`) / `25.07%` SegF1 (`−0.10 pp`)** (`78.02%` ClassF1*); `test_private_mixed` **`45.83%` (`−1.52 pp`) / `15.22%` (`−0.29 pp`)** (`77.92%` ClassF1*). *(`*` Kiểm toán trên `test_public` cho thấy ngưỡng pixel `99.5%` gắn cờ `379/379` (`100.0%`) ảnh normal ở `B+@256k` và `376/379` (`99.21%` gộp ảnh / `98.13%` macro 8 lớp) ở `S2@64k`, đưa macro `ClassF1` sát mức flag-all `79.42%`; không dùng `ClassF1` làm thước đo đánh giá.)* | `results/stage4_ad2_private_leaderboard_bplus_256k.json`, `session3_blind_and_external/mvtec_ad2_private_s2/stage8_ad2_private_leaderboard_s2_64k.json`, `mvtec_ad2_private_leaderboard_comparison.csv` | **ĐÃ ĐÓNG (`B+@256k` & `S2@64k`)** |
| **Header & Declarations** (tr. 1, 11) | `[PENDING: authors, affiliations, CRediT, funding, repo URL, AI policy]` | Nhóm tự điền thông tin tác giả, link repo GitHub và tuyên bố sử dụng công cụ AI theo quy định hội nghị mục tiêu. | — | **NHÓM TỰ ĐIỀN** |

---

## 2. Kết quả Chính thức & Quy ước Suy luận Thống kê (`Canonical Results & Inference Rules`)

### 2.1. Bảng 8 Chính thức — Đối chứng Dưới Trần Ngân sách trên Dev-27

*Quy ước:* Equal-dataset macro (`0.5 × MVTec AD-15 + 0.5 × VisA-12`), cùng đặc trưng đóng băng **DINOv2-B/14-reg4** (`392+784`, blocks `5..8`), cùng manifest, cùng evaluator và hậu xử lý (`bilinear 224 → Gaussian k=3, σ=4 → 0.4/0.6 → mtop1p`), thực thi trên **NVIDIA L4** (`stage8_table8_dev27.csv`, `batch_size=8`, **2,430 dòng**, `0` NaN, `0` vượt trần). Cột `KiB` là trung bình equal-macro của kích thước file tuần tự hóa đầy đủ (gồm header + mean + scale + payload).

| Trần ngân sách | Phương pháp (`arm`) | KiB thực tế | AUPRO@5% (EqMac) | MVTec-15 | VisA-12 | AUPRO@30% | Small-AUPRO@5% | Pixel AP | Img AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unbudgeted / Full** | `coreset_fp16` (1-NN full, đối chứng) | 47,499.02 | 85.53 | 84.75 | 86.30 | 96.35 | 83.03 | 61.05 | 98.52 |
| | `top_fp16` (mốc PCA FP16) | 1,700.85 | **84.07** | 81.83 | 86.30 | 95.87 | 83.18 | 56.02 | 97.43 |
| | `full_mahalanobis_lw` (Ledoit–Wolf FP32) | 1,156.85 | 83.55 | 81.66 | 85.45 | 95.53 | 82.89 | 54.71 | 96.74 |
| | **`Bplus_int8` (SC203 B+ full)** | **307.78** | **84.07** | 81.82 | 86.31 | 95.87 | 83.19 | 56.02 | 97.42 |
| | **`S2_gptq_int4` (SC203 v3/S2 full)** | **156.12** | **83.97** | 81.76 | 86.18 | 95.83 | 83.05 | 55.90 | 97.39 |
| | `S2_weighted_minor_lw` (A4 full) | 156.91 | 84.11 | 82.09 | 86.12 | 95.85 | 83.12 | 56.51 | 97.37 |
| | `C1_left_dct_rtn` (full) | 156.12 | 83.66 | 81.60 | 85.72 | 95.70 | 82.59 | 55.55 | 97.44 |
| **≤ 256 KiB** | **`Bplus_int8` (SC203 B+)** | **251.77** | **83.93** | 81.79 | 86.08 | 95.84 | 82.81 | 56.08 | 97.47 |
| | `rp_pca_tight_fp16` *(8C binary-search, $d_{\text{rp}}\in[505,637]$)* | 254.73 | 83.76 | 81.58 | 85.95 | 95.75 | 82.87 | 55.25 | 97.25 |
| | `rp_pca_fp16` *(gốc, $d_{\text{rp}}=417$)* | 123.57 | 83.12 | 80.85 | 85.39 | 95.51 | 82.22 | 53.74 | 96.83 |
| | `coreset_pq_K64` (1-NN ADC) | 255.95 | 80.51 | 79.51 | 81.51 | 93.57 | 77.61 | 54.75 | 98.19 |
| | `coreset_int8` (1-NN INT8) | 255.42 | 74.24 | 77.23 | 71.25 | 88.68 | 70.42 | 51.10 | 96.33 |
| **≤ 128 KiB** | **`S2_gptq_int4` (SC203 v3/S2)** | **126.05** | **83.84** | 81.72 | 85.95 | 95.80 | 82.68 | 55.96 | 97.46 |
| | `rp_pca_tight_fp16` *(8C binary-search, $d_{\text{rp}}\in[386,491]$)* | 127.21 | 83.53 | 81.27 | 85.79 | 95.66 | 82.71 | 54.42 | 97.03 |
| | `C1_left_dct_rtn` | 126.05 | 83.50 | 81.56 | 85.44 | 95.67 | 82.23 | 55.63 | 97.54 |
| | `Bplus_int8` | 126.96 | 83.35 | 81.73 | 84.96 | 95.71 | 81.77 | 56.58 | 97.40 |
| | `rp_pca_fp16` *(gốc, $d_{\text{rp}}=311$)* | 57.92 | 82.01 | 79.86 | 84.16 | 95.16 | 80.24 | 53.08 | 96.69 |
| | `coreset_pq_K32` | 127.97 | 74.95 | 74.39 | 75.51 | 90.97 | 70.98 | 49.08 | 96.80 |
| | `coreset_int8` | 127.58 | 67.96 | 72.48 | 63.45 | 85.55 | 62.30 | 45.23 | 93.46 |
| **≤ 64 KiB** *(Chính)* | `single_784_S2` *(đơn thang 784, đối chứng)* | 63.56 | 83.71 | 82.11 | 85.31 | 95.50 | 83.22 | 55.27 | 97.11 |
| | `minor_fp32_same_rank` *(oracle không lượng tử)* | — | 83.35 | 81.78 | 84.93 | 95.71 | 81.74 | 56.61 | 97.41 |
| | `S2_weighted_minor_lw` (A4) | 63.52 | 83.35 | 81.90 | 84.80 | 95.64 | 81.67 | 56.80 | 97.28 |
| | **`S2_gptq_int4` (SC203 v3/S2, dual-scale)** | **63.97** | **83.27** | 81.72 | 84.81 | 95.64 | 81.66 | 56.41 | 97.44 |
| | `C1_left_dct_rtn` | 63.97 | 82.67 | 81.33 | 84.00 | 95.36 | 80.83 | 55.90 | 97.41 |
| | `rp_pca_tight_fp16` *(8C binary-search, $d_{\text{rp}}\in[295,378]$)* | 63.47 | 82.52 | 80.54 | 84.49 | 95.31 | 81.41 | 52.87 | 96.70 |
| | `Bplus_int8` | 63.80 | 81.56 | 80.56 | 82.57 | 95.26 | 78.78 | 55.98 | 97.00 |
| | `top_fp32_same_rank` *(oracle phía top)* | — | 81.24 | 80.07 | 82.42 | 94.71 | 80.61 | 50.36 | 95.38 |
| | `top_left_dct_s1` (A5 công bằng phía top) | 63.96 | 81.10 | 79.95 | 82.25 | 94.66 | 80.43 | 50.25 | 95.37 |
| | `top_left_dct_rtn` (A5) | 63.96 | 81.06 | 79.91 | 82.22 | 94.63 | 80.39 | 50.16 | 95.43 |
| | `top_left_dct_s2` (A5) | 63.96 | 80.85 | 79.81 | 81.89 | 94.55 | 80.12 | 49.91 | 95.40 |
| | `rp_pca_fp16` *(gốc, $d_{\text{rp}}=236$)* | 28.88 | 80.79 | 79.26 | 82.32 | 94.74 | 79.54 | 50.35 | 96.25 |
| | `single_392_S2` *(đơn thang 392)* | 62.63 | 79.36 | 78.10 | 80.62 | 94.75 | 75.78 | 51.15 | 97.22 |
| | `coreset_pq_K16` (1-NN ADC) | 63.96 | 66.17 | 65.94 | 66.39 | 86.27 | 62.16 | 39.75 | 93.34 |
| | `coreset_int8` (1-NN INT8) | 63.66 | 60.62 | 65.53 | 55.71 | 82.24 | 56.54 | 36.41 | 88.29 |
| **≤ 32 KiB** | **`S2_gptq_int4`** / `C1` / `B+` / `top_s1` | 31.55 | **81.30** / 79.76 / 77.28 / 77.12 | 80.46 | 82.14 | 95.09 | 78.36 | 55.58 | 96.98 |
| **≤ 16 KiB** | **`S2_gptq_int4`** / `C1` / `B+` / `top_s1` | 15.71 | **76.71** / 70.25 / 67.16 / 68.67 | 76.41 | 77.01 | 93.52 | 72.48 | 51.01 | 95.60 |
| **Floor (A1/A2)** | `mean_only` (`3.21 KiB`) / `diag_lw` (`6.36 KiB`) | 3.21 / 6.36 | 36.81 / 31.45 | 37.77 / 33.65 | 35.85 / 29.25 | 73.59 / 70.38 | 38.42 / 33.54 | 12.15 / 11.39 | 58.11 / 56.47 |

> [!IMPORTANT]
> **4 Giả định Triển khai Bắt buộc Ghi chú cho Các Đối thủ `Tầng 3A [EXT-FAIR]` trong Bảng 8 (xem [`../../MODEL_REGISTRY.md`](../../MODEL_REGISTRY.md)):**
> 1. **`SubspaceAD-FP16` (`top_fp16`):** Là bản *adapted 2-scale `392+784`* trên DINOv2-B/14-reg4 (blocks `5..8`), không phải số copy nguyên văn từ bài báo gốc.
> 2. **`RP-PCA-FP16` Tight (`rp_pca_tight_fp16`, Stage 8C):** Đã vá triệt để lỗi under-spending ngân sách của bản gốc (`28.88 → 63.47 KiB` @64k) bằng binary search $d_{\text{rp}}$, và được hưởng ké `adaptive_side` + QR.
> 3. **`Full-Mahalanobis-LW` (`full_mahalanobis_lw`):** Là *global patch Mahalanobis* với co cụm Ledoit–Wolf trên toàn patch (`1.13 MiB`/lớp) — **KHÔNG gọi là PaDiM spatial gốc**.
> 4. **`Coreset-FP16 / INT8 / PQ` (`coreset_*`):** Chạy **1-NN thuần** trên cùng đặc trưng DINOv2 (không dùng *b=9 re-weighting* của PatchCore), `max_pool=131,072` token, và PQ cố định `M=32`, codebook **FP16** (`K ∈ {16,32,64}`).

### 2.2. Đối chiếu Hai tầng Suy luận Thống kê (Image-Cluster Bootstrap vs Class-Level BCa & Sign-Flip)

*Quy ước:* Dấu trừ luôn là `A − B` (đơn vị: điểm phần trăm `pp`). Cột `Δ_obs` là chênh lệch trực tiếp từ CSV equal-macro; `Δ_boot` là trung bình 10,000 lần image-cluster bootstrap; `Shift = Δ_boot − Δ_obs` là độ dịch bootstrap quan sát (gồm sai số hữu hạn mẫu của tỷ số AUPRO và nhiễu Monte Carlo). Biên tương đương `±0.50 pp`. `W/T/L` đếm số lớp trong 27 lớp thắng (`> +0.50`), hòa (`[-0.50, +0.50]`), thua (`< −0.50`).

| Đối chứng (`A − B`) | $\Delta_{\text{obs}}$ (CSV) | $\Delta_{\text{boot}}$ (10k) | Shift | Image-Cluster 95% CI | Verdict (±0.50) | Class-Level BCa 95% CI | Sign-flip $p$ | W / T / L (27L) | Lớp tệ nhất |
| :--- | ---: | ---: | ---: | :--- | :---: | :--- | ---: | :---: | :--- |
| `64k: S2 − Coreset-INT8` | **+22.648** | +22.650 | +0.002 | `[+21.669, +23.628]` | **WIN** | `[+18.179, +27.219]` | `1.0e-4` | 26/0/1 | `grid (−1.72)` |
| `64k: S2 − Coreset-PQ(K16)` | **+17.102** | +17.094 | −0.008 | `[+16.225, +17.957]` | **WIN** | `[+12.460, +22.052]` | `1.0e-4` | 25/0/2 | `chewinggum (−4.01)` |
| `64k: S2 − RP-PCA(FP16 gốc)` | **+2.475** | +2.487 | +0.012 | `[+2.108, +2.864]` | **WIN** | `[+1.432, +3.508]` | `2.0e-4` | 23/1/3 | `chewinggum (−3.99)` |
| `64k: S2 − RP-PCA-Tight (8C)` | **+0.751** | +0.768 | +0.017 | `[+0.447, +1.093]` | INCONC† | `[-0.315, +1.347]` | `0.0743` | 17/6/4 | `chewinggum (−6.84)` |
| `64k: S2 − Top-S2` | **+2.419** | +2.445 | +0.026 | `[+2.018, +2.877]` | **WIN** | `[+0.607, +4.200]` | `0.0143` | 17/4/6 | `chewinggum (−9.43)` |
| `64k: S2 − Top-C1` | **+2.203** | +2.230 | +0.027 | `[+1.819, +2.647]` | **WIN** | `[+0.515, +3.825]` | `0.0154` | 18/3/6 | `chewinggum (−9.22)` |
| `64k: S2 − Top-S1` | **+2.166** | +2.188 | +0.022 | `[+1.771, +2.607]` | **WIN** | `[+0.429, +3.777]` | `0.0138` | 17/4/6 | `chewinggum (−9.09)` |
| `64k: S2 − Top-FP32(same-rank)` | **+2.026** | +2.051 | +0.025 | `[+1.641, +2.466]` | **WIN** | `[+0.381, +3.523]` | `0.0209` | 17/4/6 | `chewinggum (−9.03)` |
| `64k: S2 − Bplus(INT8)` | **+1.703** | — | — | *(Stage 7: WIN)* | **WIN** | `[+1.052, +2.615]` | `1.0e-4` | 19/5/3 | `wood (−1.04)` |
| `64k: S2 − C1(Left-DCT RTN)` | **+0.598** | +0.600 | +0.002 | `[+0.438, +0.758]` | INCONC* | `[+0.279, +0.994]` | `0.0024` | 11/14/2 | `zipper (−1.00)` |
| `64k: S2 − WMinor-LW (A4)` | **−0.082** | −0.080 | +0.002 | `[-0.162, +0.011]` | **EQUIV** | `[-0.280, +0.106]` | `0.4460` | 2/22/3 | `tile (−1.90)` |
| `64k: S2 − Full-Mahal-LW` | **−0.287** | −0.261 | +0.026 | `[-0.550, +0.015]` | INCONC | `[-1.309, +0.234]` | `0.5416` | 8/8/11 | `chewinggum (−7.48)` |
| `64k: S2(dual) − Single-784(S2)` | **−0.444** | −0.412 | +0.032 | `[-0.692, -0.130]` | INCONC | `[-1.339, +0.220]` | `0.2936` | 6/8/13 | `chewinggum (−6.49)` |
| `128k: S2 − RP-PCA-Tight (8C)` | **+0.303** | +0.316 | +0.012 | `[+0.131, +0.502]` | INCONC† | `[-0.101, +0.564]` | `0.0865` | 12/12/3 | `chewinggum (−2.39)` |
| `256k: B+ − Coreset-INT8` | **+9.697** | +9.678 | −0.019 | `[+8.888, +10.456]` | **WIN** | `[+7.426, +11.967]` | `1.0e-4` | 24/1/2 | `grid (−2.64)` |
| `256k: B+ − Coreset-PQ(K64)` | **+3.420** | +3.407 | −0.013 | `[+2.863, +3.960]` | **WIN** | `[+2.088, +5.084]` | `3.0e-4` | 20/2/5 | `grid (−3.03)` |
| `256k: B+ − RP-PCA(FP16 gốc)` | **+0.811** | +0.818 | +0.007 | `[+0.621, +1.020]` | **WIN** | — | — | — | — |
| `256k: B+ − RP-PCA-Tight (8C)` | **+0.169** | +0.176 | +0.006 | `[+0.032, +0.314]` | **EQUIV**† | `[-0.031, +0.373]` | `0.1264` | 6/19/2 | `chewinggum (−1.11)` |
| `full: S2 − top_fp16` | **−0.098** | *(S7: −0.087)* | — | *(S7: `[-0.119, -0.056]`)* | **EQUIV** | `[-0.161, -0.041]` | `0.0042` | **0/27/0** | `pcb3 (−0.46)` |
| `full: S2 − Full-Mahal-LW` | **+0.417** | +0.429 | +0.012 | `[+0.282, +0.578]` | INCONC | `[-0.135, +1.037]` | `0.2062` | 12/8/7 | `chewinggum (−2.74)` |
| `full: B+ − top_fp16` | **−0.000** | *(S1: −0.004)* | — | *(S1: `[-0.009, +0.001]`)* | **EQUIV** | `[-0.007, +0.008]` | `0.9189` | **0/27/0** | `cable (−0.05)` |

> *Ghi chú `S2 − C1 @64k`:* Cận dưới CI95 image-cluster là `+0.438 pp` (vượt `0` nhưng dưới ngưỡng tương đương `±0.50 pp` nên mang nhãn `INCONC` ở quy tắc `±0.50`, trong khi vượt xa cổng promote `+0.30 pp` của Stage 7 và đạt ý nghĩa thống kê ở cả hai tầng: image-cluster CI `> 0` và class-level BCa `[+0.279, +0.994]`, `p = 0.0024`).
>
> *Ghi chú `†` (`Stage 8C Tight RP-PCA` trên Dev-27):* Cả ba mức ngân sách (`64k / 128k / 256k`) đều có image-cluster CI95 **dương hoàn toàn (`> 0`)** nghiêng về SC203 (`+0.751 / +0.303 / +0.169 pp` AUPRO@5%, parity `162/162 = 0.00000000` với Session 1), nhưng bị một lớp ngoại lai (`visa/chewinggum`) kéo rộng class-level BCa trên AUPRO@5%; ngược lại trên **Pixel AP**, SC203 thắng mạnh có ý nghĩa ở cả 3 mức: **`64k: +3.548 pp`** (BCa `[+2.125, +5.763]`, `p = 5.0e-4`, `W/T/L = 22/2/3`), **`128k: +1.542 pp`** (BCa `[+0.733, +2.278]`, `p = 9.0e-4`, `18/6/3`), **`256k: +0.834 pp`** (BCa `[+0.362, +1.438]`, `p = 0.0041`, `14/8/5`). So với `rp_pca_fp16` gốc, bản Tight tăng `+1.724 / +1.524 / +0.642 pp` AUPRO@5% (`p <= 0.0025`).

### 2.3. Đối chiếu Độ nhạy Số học giữa Stage 7 (`batch_size=4`) và Stage 8 (`batch_size=8`)

Cùng phần cứng `NVIDIA L4`, `PyTorch 2.14.1+cu130` (`fingerprint_sha256 = a7cf9430...`), nhưng Dev-27 của Stage 7 trích đặc trưng với `batch_size=4` (khớp Stage 1), còn Stage 8 dùng `batch_size=8`:

| Cấu hình (Dev-27) | Stage 7 (`bs=4`) | Stage 8 (`bs=8`) | Chênh lệch (`S8 − S7`) | MAE theo lớp | Lớp lệch lớn nhất |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `top_fp16` (`full`) | 84.0683% | 84.0685% | `+0.0002 pp` | `0.0014 pp` | `visa/pcb3 (−0.0047)` |
| `B+ INT8` (`full / 128k / 64k`) | 84.064 / 83.348 / 81.586% | 84.068 / 83.348 / 81.564% | `+0.004 / +0.001 / −0.022 pp` | `0.012–0.047 pp` | `chewinggum (−0.170)` |
| `S2 INT4` (`full / 128k / 64k`) | 83.981 / 83.841 / **83.171%** | 83.971 / 83.835 / **83.267%** | `−0.010 / −0.006 / +0.096 pp` | `0.103–0.217 pp` | `visa/pcb4 (+0.937)` |
| `C1 / C0` (`64k`) | 82.616 / 82.690% | 82.669 / 82.602% | `+0.053 / −0.087 pp` | `0.170 / 0.384 pp` | `metal_nut (+1.536)` |
| **External 29 dòng (`S2 @64k, @128k`)** | Khớp 29/29 | Khớp 29/29 | **`0.0000 pp`** | **`0.0000 pp`** | **`+0.0000 pp`** |

*Nhận định:* Lượng tử hóa 4-bit (`[-7, 7]`) nhạy với nhiễu làm tròn 1-ULP ở ranh giới bước nhảy khi đổi batch GEMM hoặc kiến trúc GPU (độc lập khớp với ghi nhận `+0.10 pp` khi chạy trên RTX 5050 trong gói đồng hành [`11_baseline_package_v1`](https://drive.google.com/drive/folders/1SxDKgMfynoSplDHVAI9yiY1AFdFvvLaB)). Do đó mọi so sánh trong Stage 8 đều dùng ghép cặp nội-lượt (*within-run paired*).

---

## 3. Bằng chứng theo Từng Nhóm Phản biện (`Reviewer Evidence by Claim`)

### 3.1. Đối chứng Ngoài Cố định (`External Frozen Table 8`) & Tập Khóa trước `KolektorSDD2`

#### A. Ba tập ngoài cố định (khóa cấu hình PQ-$K$ & single-scale từ Dev-27, không tinh chỉnh ngoài; bổ sung `top_fp16` full & `RP-PCA Tight` từ Stage 8C)

| Tập dữ liệu (Số lớp) | Chỉ số @64 KiB | `top_fp16` (full, 8C) | `S2` (ours) | `single_784_S2` | `RP-PCA Tight` (8C) | `RP-PCA` (gốc) | `top_s1` | `Coreset-PQ (K16)` | `Coreset-INT8` | `Full Mahal LW` (1.13 MiB) | `B+ @256k` | `RP-PCA Tight @256k` | `Coreset-PQ @256k` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MPDD (6L)** | AUPRO@5% | 87.88 | **87.47** | 85.85 | 84.17 | 81.01 | 77.32 | 66.37 | 58.29 | 84.70 | **88.07** | 86.91 | 84.72 |
| | Small-AUPRO@5% / SFrac* | 88.55 / 86.66 | **88.10 / 85.40** | 87.32 / 84.56 | 84.65 / 82.02 | 82.85 / 80.45 | 78.77 / 81.01 | 69.51 / 70.30 | 60.86 / 60.44 | — | 88.60 / 85.81 | 87.71 / 85.20 | 87.93 / 86.88 |
| | Pixel AP / I-AUROC | 51.17 / 91.85 | **49.31 / 91.91** | 49.60 / 90.88 | 46.23 / 87.46 | 42.85 / 86.12 | 36.96 / 80.82 | 32.09 / 94.66 | 30.03 / 83.87 | 46.94 / 88.84 | 51.03 / 92.06 | 49.57 / 90.91 | 48.22 / 96.28 |
| **MVTec LOCO all (5L)** | AUPRO@5% | 42.20 | **42.28** | 40.00 | 39.56 | 37.41 | 37.49 | 19.77 | 17.69 | 40.73 | **42.31** | 41.50 | 33.93 |
| *(subset `structural`)* | AUPRO@5% (`struct`) | 78.39 | **78.29** | 76.05 | 74.44 | 71.20 | 70.46 | 47.95 | 43.88 | 75.66 | **78.60** | 77.79 | 71.38 |
| *(subset `logical`)* | AUPRO@5% (`logical`) | 28.34 | **28.74** | 25.73 | 25.79 | 23.90 | 23.70 | 8.41 | 7.06 | 26.83 | **28.52** | 27.47 | 19.20 |
| | Small-AUPRO@5% (`all/str`) | 61.26 / 78.95 | **59.98 / 78.41** | 59.86 / 76.74 | 58.44 / 73.97 | 56.70 / 72.60 | 57.16 / 70.20 | 32.92 / 50.86 | 31.37 / 47.18 | — | 61.16 / 78.86 | 60.95 / 77.84 | 49.34 / 70.92 |
| **MVTec AD 2 public (8L)** | AUPRO@5% | 42.94 | 40.13 | 43.62 | 42.47 | 43.69 | 44.86 | 24.16 | 21.89 | 44.88 | **42.50** | 42.92 | 38.60 |
| | Small-AUPRO@5% / SFrac | 40.84 / 43.82 | 37.04 / 40.88 | 42.13 / 44.77 | 41.17 / 43.50 | 42.26 / 44.45 | 41.82 / 45.97 | 21.81 / 23.38 | 15.36 / 21.22 | — | 40.10 / 43.30 | 40.57 / 43.83 | 36.65 / 38.91 |
| | Pixel AP / I-AUROC | 24.96 / 70.07 | **26.99 / 70.54** | 24.56 / 69.90 | 22.48 / 69.02 | 22.74 / 67.36 | 21.10 / 68.75 | 9.58 / 61.19 | 11.43 / 60.06 | 23.70 / 69.41 | **25.19 / 69.79** | 24.11 / 69.60 | 15.80 / 62.21 |

> *Ghi chú `SFrac*` trên MPDD:* Trung bình trên 5/6 lớp vì `mpdd/connector` có 0 vùng lỗi `<0.5%` diện tích ảnh (gây ra đúng 23 giá trị NaN hợp lệ trong `stage8_external_frozen_table8.csv` và 9 giá trị NaN hợp lệ trong `stage8c_external_patch.csv`). Toàn bộ 87 dòng giao nhau giữa Stage 8C (`stage8c_external_patch.csv`) và Session 3 (`stage8_external_frozen_table8.csv`) khớp bit-đối-bit (`max_abs_diff = 0.00000000`).

#### B. Tập giữ ngoài khóa trước `KolektorSDD2` (`N_build = 128`, `N_test = 1,004`)

- **Provenance & Khóa mật mã:** `stage8_blind_lock_manifest.json` (`SHA-256 = d8ed16f3...`) và `kolektor_pre_inference_lock.json` (`split_digest = 8f9f2f30...`) khóa trước 3 đối chứng xác nhận ($K=3$ Bonferroni) trước khi suy luận; toàn bộ bản đồ dự đoán được băm vào `kolektor_post_inference_lock.json` (`SHA-256 = 339a17bb...`) trước khi mở nhãn chấm điểm. *(Lưu ý minh bạch: nhánh tiền nhiệm SC203 v2 từng chạy trên KolektorSDD2; `S2` và các baseline Bảng 8 chưa bao giờ tinh chỉnh hay đánh giá trên tập này trước lượt chạy khóa này.)*
- **Điểm tuyệt đối (`kolektorsdd2_results.csv` & `stage8c_kolektor_rp_pca_tight.csv`, parity `4/4 = 0.00000000`):** `top_fp16` (`1,838.04 KiB`) = **`94.35%`** (`SP5 = 91.67%`, `SFrac = 91.74%`) · `S2_full` (`121.65 KiB`) = **`94.41%`** · **`S2_64k` (`63.97 KiB`) = `94.62%`** (`SP5 = 92.27%`, `AP = 68.28%`, `I-AUROC = 96.33%`) · `B+_64k` = `94.38%` · `C1_64k` = `94.13%` · `RP-PCA Tight 64k` (`63.37 KiB`, `d_rp=362`, 8C) = `93.92%` (`SP5 = 91.07%`, `AP = 63.37%`) · `top_s1_64k` = `93.67%` · `single_784_S2_64k` = `93.14%` · `RP-PCA orig 64k` (`21.18 KiB`) = `91.54%` · `Coreset-PQ_64k` = `89.78%` · `Coreset-INT8_64k` = `85.09%`.
- **Kết quả kiểm định (`kolektorsdd2_bootstrap.json` & `stage8c_kolektor_rp_pca_bootstrap.json`, 10,000 lần):**
  - **Họ xác nhận khóa trước ($K=3$ Bonferroni — ĐẠT 3/3):**
    1. `S2_64k − C1_64k`: `Δ_obs = +0.491 pp` / `Δ_boot = +0.492 pp`, **Bonf $K=3$ CI `[+0.143, +0.929]`** (**PASS**).
    2. `S2_64k − Coreset-INT8_64k`: `Δ_obs = +9.529 pp` / `Δ_boot = +9.547 pp`, **Bonf $K=3$ CI `[+6.042, +13.891]`** (**PASS**).
    3. `S2_64k − Coreset-PQ_64k`: `Δ_obs = +4.842 pp` / `Δ_boot = +4.839 pp`, **Bonf $K=3$ CI `[+2.806, +7.398]`** (**PASS**).
  - **Đối chứng bổ sung (ngoài họ xác nhận $K=3$):** `S2_64k − single_784_64k = +1.477 pp obs (+1.473 boot, CI95 [+0.570, +2.687])`, `S2_64k − top_s1_64k = +0.947 pp obs (+0.948 boot, CI95 [+0.459, +1.512])`, `S2_64k − RP-PCA_orig_64k = +3.084 pp obs (+3.103 boot, CI95 [+1.729, +4.783])`, `S2_full − top_fp16 = +0.054 pp ([-0.015, +0.128] EQUIV)`.
  - **Bản vá thăm dò Stage 8C (`exploratory_patch`, ngoài họ $K=3$):** `S2_64k − RP-PCA_Tight_64k = +0.694 pp obs (+0.691 boot, CI95 [+0.145, +1.276], Pixel AP +4.92 pp)`, `S2_128k − RP-PCA_Tight_128k = +0.440 pp obs (+0.435 boot, CI95 [+0.026, +0.883], Pixel AP +3.25 pp)`, `B+_256k − RP-PCA_Tight_256k = +0.024 pp ([-0.221, +0.263] EQUIV)`, và Small-AUPRO@5% `S2_64k − top_fp16 = +0.594 pp obs (+0.576 boot, CI95 [-0.243, +1.437], 30 vùng nhỏ q25)`.

#### C. Kết quả Chính thức MVTec AD 2 Private (`SC203-BPlus-256KiB` & `SC203_S2_64`)

Quét toàn bộ API chính thức `https://www.benchmark.mvtec.com/v1/leaderboard` tại `2026-12-09T08:45:06Z` (**`1,138` bài nộp** trên toàn bộ bảng xếp hạng) xác nhận có đúng **2 bài nộp chính thức** của dự án SC203 (đều trỏ tới `https://github.com/baoduong2342007/sc203-subspace-compression`):

| Bài nộp (Method Name) | Arm & Dung lượng bank | Ngày nộp | Archive & SHA-256 | Runtime / RAM khai báo | `test_private` (`AUPRO / SegF1 / ClassF1*`) | `test_private_mixed` (`AUPRO / SegF1 / ClassF1*`) | Snapshot lưu trong repo |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`SC203-BPlus-256KiB`** | `adaptive_int8_256k` (`248.9 KiB`/lớp) | `06.12.26` | `mvtec_ad2_submission_adaptive_int8_256k.tar.gz` (`12b74796...`) | `58 ms` / `234 MB` | **56.08%** / 25.17% / 77.91%* | **47.35%** / 15.51% / 78.02%* | [`stage4_ad2_private_leaderboard_bplus_256k.json`](../results/stage4_ad2_private_leaderboard_bplus_256k.json) |
| **`SC203_S2_64`** | `S2_gptq_int4_64k` (**`63.97 KiB`** = `65,503 B`/lớp, nhỏ hơn **`3.89×`**) | `09.12.26` | `mvtec_ad2_submission_S2_64k.tar.gz` (`15.61 GB / 14.54 GiB`, `e1e8b6c8...`) | `n/a` / `n/a` | **54.55%** / 25.07% / 78.02%* | **45.83%** / 15.22% / 77.92%* | [`stage8_ad2_private_leaderboard_s2_64k.json`](../results/stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/stage8_ad2_private_leaderboard_s2_64k.json) |

*(Bảng tổng hợp phẳng đủ 36 dòng cho cả 2 bài nộp lưu tại [`mvtec_ad2_private_leaderboard_comparison.csv`](../results/stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/mvtec_ad2_private_leaderboard_comparison.csv). Dấu `*`: kiểm toán trên `test_public` cho thấy quy tắc ngưỡng pixel `99.5%` gắn cờ `379/379` (`100.0%`) ảnh normal ở `B+@256k` (`ClassF1 = 79.42% = flag-all`) và `376/379` (`99.21%` gộp ảnh / `98.13%` macro 8 lớp) ở `S2@64k` (`ClassF1 = 79.65%`); nhất quán với mức `ClassF1` tương đồng của hai bản nộp private dù tỷ lệ FP private chưa biết. Không sử dụng `ClassF1` làm luận điểm hiệu năng.)*

**1. Chi tiết từng loại sản phẩm trên `test_private` (8 lớp):**

| Bài nộp | Chỉ số | **Trung bình (8L)** | `can` | `fabric` | `fruit_jelly` | `rice` | `sheet_metal` | `vial` | `wallplugs` | `walnuts` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SC203-BPlus-256KiB`** (`248.9 KiB`) | **AU-PRO@0.05** | **56.08** | 25.48 | 65.52 | 75.13 | 58.03 | 45.95 | 75.37 | 23.76 | 79.36 |
| | **ClassF1** | **77.91** | 69.87 | 72.50 | 84.40 | 79.03 | 85.48 | 83.54 | 74.11 | 74.38 |
| | **SegF1** | **25.17** | 1.00 | 25.32 | 39.06 | 26.26 | 20.54 | 41.17 | 1.59 | 46.44 |
| **`SC203_S2_64`** (`63.97 KiB`) | **AU-PRO@0.05** | **54.55** | 23.55 | 63.68 | 72.70 | 57.47 | 44.51 | 74.50 | 21.90 | 78.09 |
| | **ClassF1** | **78.02** | 69.70 | 72.76 | 84.79 | 79.03 | 85.48 | 83.72 | 74.11 | 74.58 |
| | **SegF1** | **25.07** | 1.02 | 23.98 | 41.05 | 25.92 | 20.09 | 40.77 | 1.51 | 46.24 |
| **`Δ (S2_64 − BPlus_256)`** | **Δ AU-PRO@0.05** | **`−1.53`** | `−1.93` | `−1.84` | `−2.43` | `−0.56` | `−1.44` | `−0.87` | `−1.86` | `−1.27` |
| | **Δ ClassF1** | **`+0.11`** | `−0.17` | `+0.26` | `+0.39` | `0.00` | `0.00` | `+0.18` | `0.00` | `+0.20` |
| | **Δ SegF1** | **`−0.10`** | `+0.02` | `−1.34` | `+1.99` | `−0.34` | `−0.45` | `−0.40` | `−0.08` | `−0.20` |

**2. Chi tiết từng loại sản phẩm trên `test_private_mixed` (8 lớp, biến đổi ánh sáng mạnh):**

| Bài nộp | Chỉ số | **Trung bình (8L)** | `can` | `fabric` | `fruit_jelly` | `rice` | `sheet_metal` | `vial` | `wallplugs` | `walnuts` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SC203-BPlus-256KiB`** (`248.9 KiB`) | **AU-PRO@0.05** | **47.35** | 17.75 | 61.41 | 74.95 | 55.20 | 38.03 | 68.15 | 2.20 | 61.08 |
| | **ClassF1** | **78.02** | 70.46 | 73.13 | 84.21 | 79.03 | 85.48 | 83.54 | 73.91 | 74.38 |
| | **SegF1** | **15.51** | 0.33 | 8.75 | 38.74 | 9.25 | 4.67 | 37.09 | 0.26 | 25.01 |
| **`SC203_S2_64`** (`63.97 KiB`) | **AU-PRO@0.05** | **45.83** | 17.38 | 60.07 | 72.95 | 52.16 | 35.48 | 67.15 | 2.10 | 59.36 |
| | **ClassF1** | **77.92** | 69.67 | 73.13 | 84.21 | 79.03 | 85.48 | 83.54 | 73.91 | 74.38 |
| | **SegF1** | **15.22** | 0.30 | 7.80 | 40.83 | 7.32 | 4.30 | 36.81 | 0.25 | 24.19 |
| **`Δ (S2_64 − BPlus_256)`** | **Δ AU-PRO@0.05** | **`−1.52`** | `−0.37` | `−1.34` | `−2.00` | `−3.04` | `−2.55` | `−1.00` | `−0.10` | `−1.72` |
| | **Δ ClassF1** | **`−0.10`** | `−0.79` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |
| | **Δ SegF1** | **`−0.29`** | `−0.03` | `−0.95` | `+2.09` | `−1.93` | `−0.37` | `−0.28` | `−0.01` | `−0.82` |

- **Nhận xét tổng hợp trên tập mù hoàn toàn MVTec AD 2:**
  1. Cả hai cấu hình đều đạt điểm thực trên `test_private` cao hơn rõ rệt so với `test_public` (`B+@256k`: `56.08%` vs `42.50%`; `S2@64k`: `54.55%` vs `40.13%`), nổi bật ở các lớp `walnuts` (`79.36 / 78.09%`), `vial` (`75.37 / 74.50%`), `fruit_jelly` (`75.13 / 72.70%`), `fabric` (`65.52 / 63.68%`), và `rice` (`58.03 / 57.47%`).
  2. Khi nén thêm **`3.89×`** từ `B+@256 KiB` (`248.9 KiB`) xuống **`S2@64 KiB` (`63.97 KiB`, nhỏ hơn `27.6×` so với `top_fp16` `1,763.79 KiB`)**, mức giảm AU-PRO@0.05 trên private chỉ là **`−1.53 pp` (`test_private`) / `−1.52 pp` (`test_private_mixed`)** — nhỏ hơn cả chênh lệch `−2.37 pp` quan sát trên `test_public`.
  3. **Phân đoạn nhị phân (`SegF1`) và kết quả kiểm toán `ClassF1`:** `SC203_S2_64` giữ sát `SegF1` của `B+@256k` (`25.07%` vs `25.17%`, `−0.10 pp` trên `test_private`; `15.22%` vs `15.51%`, `−0.29 pp` trên `test_private_mixed`). Với `ClassF1`, kiểm toán trực tiếp trên tập có nhãn `test_public` bằng [`runners/audit_ad2_public_classf1.py`](../runners/audit_ad2_public_classf1.py) (kết quả tại [`ad2_public_classf1_audit.json`](../results/stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/ad2_public_classf1_audit.json), chi tiết tại [`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)) cho thấy quy tắc ngưỡng pixel `99.5%` gắn cờ **`379/379` (`100.0%`) ảnh bình thường ở `B+@256k` (`8/8` lớp, macro `ClassF1 = 79.42%` = đúng bằng `flag-all`)** và **`376/379` (`99.21%` gộp ảnh / `98.13%` macro 8 lớp) ở `S2@64k` (`7/8` lớp `100%`, `3/20` ảnh normal `fruit_jelly` không bị gắn cờ; macro `ClassF1 = 79.65%`, `Δ = +0.23 pp` vs `flag-all`)**, trong khi `SegF1` ở độ phân giải gốc vẫn thực sự phân biệt lỗi (`17.97%` / `18.11%`). Quan sát trên `test_public` này **nhất quán với** việc hai bài nộp private có `ClassF1` tương đồng (`77.9–78.0%`, 7/8 lớp trùng `0.00 pp` trên `test_private_mixed`), dù tỷ lệ FP thực trên `test_private` không quan sát trực tiếp được. Do đó bài báo **loại trừ `ClassF1` khỏi các kết luận hiệu năng** và chỉ đánh giá MVTec AD 2 bằng `AU-PRO@0.05` và `SegF1`.
  4. *Ghi chú minh bạch:* `S2_64k` nộp lên server là cấu hình **dual-scale khóa cố định từ Dev-27** (không chọn theo `test_public` dù `single_784_S2` cao hơn trên `test_public`: `43.62%` vs `40.13%`). Trên giao diện leaderboard, `SC203_S2_64` chưa khai báo `Runtime/Memory` (`n/a`), trong khi số đo thực tế trên L4/CPU đã được báo cáo ở Mục 3.5 (`2.58 ms` load / `4.81 ms` score trên L4; `5.73 ms` / `5.12 ms` trên CPU).

#### D. Kiểm định Paired Bootstrap Stage 8C trên Các Tập Ngoài (`top_fp16` Small-AUPRO & `RP-PCA Tight`, 10,000 lần)

*Nguồn:* `session5_stage8c_patch/stage8c_external_small_aupro_bootstrap.json` & `stage8c_external_patch.csv` (`batch_size=4`, 261 dòng, `0` vượt trần).

| Tập dữ liệu (vùng nhỏ q25) | Chỉ số | `S2_full − top_fp16` (140–147 KiB vs 1.7 MiB) | `S2_64k − top_fp16` | `S2_64k − RP-PCA Tight 64k` | `B+_256k − RP-PCA Tight 256k` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MPDD (6L, 135 q25)** | AUPRO@5% | `−0.248` (`[-0.320, -0.187]` **EQUIV**) | `−0.418` (`[-0.797, -0.045]` INCONC) | **`+3.292` (`[+2.479, +4.151]` WIN)** | **`+1.159` (`[+0.780, +1.577]` WIN)** |
| | Small-AUPRO@5% | `−0.152` (`[-0.278, -0.038]` **EQUIV**) | `−0.453` (`[-1.169, +0.278]` INCONC) | **`+3.452` (`[+2.008, +5.015]` WIN)** | `+0.885` (`[+0.254, +1.551]` INCONC) |
| **LOCO all (5L, 480 q25)** | AUPRO@5% | `−0.114` (`[-0.191, -0.038]` **EQUIV**) | `+0.084` (`[-0.510, +0.615]` INCONC) | **`+2.722` (`[+1.574, +3.775]` WIN)** | `+0.813` (`[+0.459, +1.148]` INCONC) |
| | Small-AUPRO@5% | `−0.089` (`[-0.269, +0.099]` **EQUIV**) | `−1.279` (`[-2.249, -0.365]` INCONC) | `+1.537` (`[-0.216, +3.232]` INCONC) | `+0.208` (`[-0.562, +1.019]` INCONC) |
| **LOCO struct (5L, 133 q25)** | AUPRO@5% | `−0.247` (`[-0.341, -0.153]` **EQUIV**) | **`−0.099` (`[-0.473, +0.279]` EQUIV)** | **`+3.849` (`[+2.940, +4.828]` WIN)** | `+0.819` (`[+0.407, +1.239]` INCONC) |
| | Small-AUPRO@5% | `−0.437` (`[-0.734, -0.158]` INCONC) | `−0.541` (`[-1.616, +0.549]` INCONC) | **`+4.443` (`[+1.981, +7.621]` WIN)** | `+1.019` (`[-0.247, +2.490]` INCONC) |
| **LOCO logical (5L, 352 q25)** | AUPRO@5% | `−0.099` (`[-0.202, -0.004]` **EQUIV**) | `+0.402` (`[-0.221, +1.034]` INCONC) | **`+2.945` (`[+1.649, +4.255]` WIN)** | **`+1.052` (`[+0.646, +1.476]` WIN)** |
| | Small-AUPRO@5% | `+0.098` (`[-0.176, +0.382]` **EQUIV**) | `−1.191` (`[-2.446, +0.074]` INCONC) | `−0.106` (`[-2.401, +2.128]` INCONC) | `+0.312` (`[-0.617, +1.176]` INCONC) |
| **AD2 public (8L, 1,093 q25)** | AUPRO@5% | `−0.040` (`[-0.131, +0.050]` **EQUIV**) | `−2.810` (`[-3.342, -2.267]` LOSS) | `−2.345` (`[-3.005, -1.685]` LOSS)* | `−0.417` (`[-0.738, -0.067]` INCONC) |
| | Small-AUPRO@5% | `+0.053` (`[-0.176, +0.243]` **EQUIV**) | `−3.800` (`[-5.030, -2.645]` LOSS) | `−4.131` (`[-5.374, -2.935]` LOSS)* | `−0.469` (`[-0.945, +0.078]` INCONC) |

> *Ghi chú AD2 public (`*`):* Dù `RP-PCA Tight 64k` cao hơn trên AUPRO@5% / Small-AUPRO@5% do hiện tượng detector-shift đã giải mã ở Stage 5, `S2_64k` vẫn thắng rõ rệt về **Pixel AP (`26.99%` vs `22.48%`, `+4.51 pp`)** và **I-AUROC (`70.54%` vs `69.02%`, `+1.52 pp`)**, còn `S2_full` tái tạo **`top_fp16` full** với nhãn **EQUIV** trên cả AUPRO@5% (`−0.040 pp`) lẫn Small-AUPRO@5% (`+0.053 pp`).

---

### 3.2. Cơ chế Toán học `S2`, Định lý M1/M3 & Đối chứng AD2 `128k` FP32

- **Định lý M1 (Dead-zone INT4):** Xoay DCT trái giảm tỷ lệ năng lượng rơi vào vùng chết lượng tử `ρ_dead` trên Dev-27 @64k hơn **12.5×** (`raw_rtn: mean 0.0438, max 0.2955` → `DCT: mean 0.00349, max 0.0134`).
- **Định lý M3 (Post-QR Leakage Identity & Upper Bound):** Chặn trên lý thuyết đúng **1,296 / 1,296 cặp `(lớp × scale × arm)` (`100.0%`)** trên toàn bộ Dev-27 (`648/648`), CLIP (`81/81`), WRN50 (`81/81`) và DINOv2 blocks (`486/486`), với phần dư đồng nhất thức `<= 1.32e-8`.
- **Thang giải phẫu Hessian & Solver trên Dev-27 @64k (`stage8_s2_mechanism_dev27.csv`, `stage8_postqr_leakage_dev27.csv`):**

| Arm (`@64 KiB`) | AUPRO@5% | Pixel AP | Build Energy Ratio (post-QR) | Test-Normal Energy Ratio (post-QR) | $\min \sigma_{\min}$ (pre-QR) | Ghi chú cơ chế |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `raw_rtn` (không xoay) | 77.41 | 50.48 | 4.437 | 4.223 | 0.724 | Ngoại lai tạo dead-zone lớn (`ρ_dead max = 0.296`) |
| `raw_gptq` (GPTQ không xoay) | 82.21 | 54.72 | — | — | — | GPTQ cứu được `+4.80 pp` nhưng vẫn kém `S2 −1.05 pp` |
| `dct2d_rtn_C0` (Stage 1/6 v3) | 82.60 | 55.91 | 1.769 | 1.722 | 0.942 | DCT xóa dead-zone (`ρ_dead = 0.0035`) nhưng còn rò phổ |
| `H_lambda_0.0_C1` (Left-DCT RTN) | 82.67 | 55.90 | 1.751 | 1.702 | 0.945 | Xác nhận cổng bitwise $H_0 \equiv I \equiv \text{RTN}$ |
| `S1_mse_clip` (MSE clipping) | 82.97 | 56.21 | — | — | — | Giảm lỗi lượng tử đẳng hướng |
| `S1_diagH_clip` (diag-H clipping) | 83.08 | 56.25 | 1.505 | 1.472 | 0.941 | Nhận thức phương sai nhưng thiếu bù chéo (`S2 − S1_diagH = +0.192 pp` boot `[+0.068, +0.322]`) |
| `H_lambda_0.5` (nửa Hessian) | 83.20 | 56.32 | 1.174 | 1.165 | 0.933 | Chuyển tiếp đơn điệu giữa `C1` và `S2` |
| **`H_lambda_1.0_S2` (SC203 S2 khóa)** | **83.27** | **56.41** | **1.107** | **1.101** | **0.875** | **Triệt ~85.8% rò rỉ vượt nền `1.0` trên cả build & test-normal!** |
| `S1_plus_S2` (ghép clip + GPTQ) | 83.31 | 56.52 | — | — | — | **EQUIV** với `S2` (`+0.041 pp`, CI `[-0.044, +0.122]`) |
| `dct2d_gptq` (2D-DCT + GPTQ) | 83.37 | 56.49 | — | — | — | **EQUIV** với `S2` (`+0.101 pp`, CI `[+0.012, +0.188]`) |

- **Đối chứng AD2 `128k` FP32 cùng hạng (`stage8_ad2_128k_fp32_control.csv`, 8 lớp AD2 public):**
  - `fp32_same_rank_128k`: AUPRO@5% **`42.38%`**, Pixel AP **`25.25%`**, I-AUROC **`69.83%`**.
  - `S2_128k`: AUPRO@5% **`42.34%`** (`−0.04 pp` so với FP32 cùng hạng), Pixel AP **`25.19%`**, I-AUROC **`69.64%`**.
  - `C0_128k`: AUPRO@5% `42.58%` (`+0.20 pp` so với FP32 cùng hạng), nhưng Pixel AP tụt xuống `24.99%` và I-AUROC tụt xuống `69.20%`.
  - *Kết luận hẹp:* Ở `128 KiB` trên AD2 public, `S2` tái tạo trung thực bộ dò FP32 cùng hạng trong `0.04 pp`.

---

### 3.3. Độ bền Siêu tham số, Tiền xử lý, Backbone nhỏ & Nén Lossless

- **Damping `gamma`** (`{0, 1e-4, 1e-3, 1e-2, 0.1, 1.0}`): `S2@64k` dao động cực phẳng **`83.18–83.34%`** (`full`: `83.92–84.04%`), `gamma = 0.01` khóa trước (`83.27% / 83.97%`) hoàn toàn không cần tinh chỉnh.
- **Thứ tự `actorder`:** `asc = 83.30%`, `desc` (khóa) `= 83.27%`, `natural = 83.22%` (@64k) — sai khác `0.08 pp` (`max 0.083 pp`).
- **Ngưỡng phương sai `τ`** (`{0.90, 0.95, 0.98, 0.99, 0.995}`): Mốc `top_fp16` đạt đỉnh đúng tại **`τ = 0.99` (`84.07%`)** (`0.90: 82.96%`, `0.95: 83.78%`, `0.98: 84.03%`, `0.995: 83.87%`); `S2@64k` đạt đỉnh tại `0.99 / 0.995` (**`83.27%`**, vs `0.95: 80.74%`, `0.98: 83.12%`).
- **Số ảnh build `N_build`** (`3` seed cho `16 / 64 / 128` + `all`): `S2@64k` thắng `C1@64k` ở mọi chế độ ít dữ liệu: `N=16`: `82.63 ± 0.37%` vs `82.10 ± 0.30%`; `N=64`: `83.20 ± 0.05%` vs `82.57 ± 0.11%`; `N=128`: `83.24 ± 0.07%` vs `82.70 ± 0.21%`; `N=all`: `83.42%` vs `82.90%`.
- **Độ phân giải `392+518` (thay cho `392+784`):** `top_fp16 82.30%`, `S2_full 82.25%`, `S2_64k 81.58%` vs `C1_64k 80.90%` (**`+0.69 pp`**) — lợi thế `S2` chuyển giao trọn vẹn.
- **Backbone nhỏ `DINOv2-S/14` (`D=384`):** `top_fp16` (`443 KiB`) `81.77%`, `B+_full` (`69.8 KiB`) `81.75%`, **`S2_full` (`36.1 KiB`) `81.68%`**, **`S2_32k` (`31.2 KiB`) `81.60%`** vs `C1_32k` `81.11%` (`+0.49 pp`).
- **Micro-controls hậu xử lý (`S2@64k`):** Blur `k3_s4` (`83.27%`) ≈ `box3` (`83.27%`) ≈ `none` (`83.29%`), trong khi blur mạnh `k25_s4` làm tụt mạnh xuống `80.87%` (SP5 `77.01%`); trọng số `0.4/0.6` (`83.27%`) tốt hơn `0.5/0.5` (`82.88%`); `mtop` `0.5% / 1% / 2%` giữ nguyên AUPRO (`I-AUROC = 97.27 / 97.44 / 97.36%`).
- **Nén không mất dữ liệu (`stage8_entropy_coding_dev27.csv`, 27 lớp):** `zstd` nén thêm `S2_64k` xuống **`52.74 KiB`** (`0.825×`, giải nén `0.073 ms`), `S2_full` xuống **`126.35 KiB`** eq-macro (`126.05 KiB` unw27, `0.810×`), `B+_64k` xuống **`47.06 KiB`** (`0.738×`), trong khi `Coreset-PQ` gần như không nén thêm được (`0.955×`).

---

### 3.4. Mở rộng Liên-họ Backbone (`Stage 8B`: WRN50, CLIP B/16) & Cắt lớp Block DINOv2

#### A. Nhóm Block DINOv2-B/14 (cố định 4 block/nhóm, cổng parity `mid_5_8` đạt `max_abs_diff = 0.0`)

| Nhóm block | `top_fp16` full | `S2_full` | `S2_64k` | `C1_64k` | `minor_raw_rtn 64k` | `top_s1 64k` | $\Delta_{\text{obs}} / \Delta_{\text{boot}}$ (`S2 − C1 @64k`) | Class BCa (`S2 − C1`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`early_1_4`** | 68.17 | 67.70 | **67.95** | 59.95 | 46.60 | 57.59 | **`+8.002 / +8.006 pp` WIN** | `[+5.951, +11.334]`, `W/T/L=24/3/0` |
| **`mid_5_8`** *(chính)* | **84.07** | **84.00** | **83.28** | 82.59 | 77.31 | 81.10 | **`+0.692 / +0.692 pp` WIN** | `[+0.363, +1.161]`, `W/T/L=9/18/0` |
| **`late_8_11`** | 82.48 | 82.45 | **82.63** | 81.87 | 75.47 | 80.43 | **`+0.760 / +0.765 pp` WIN** | `[+0.309, +1.337]`, `W/T/L=13/10/4` |

- `mid_5_8` vượt `early_1_4` **`+15.33 pp` obs** (`S2@64k`) / **`+15.90 pp` obs** (`FP16`, **WIN**), và vượt `late_8_11` **`+1.59 pp` obs** (`FP16`, **WIN**) / `+0.65 pp` obs (`S2@64k`, MVTec `+1.69`, VisA `−0.41`; class BCa `[-0.69, +1.79]`).
- `S2` thắng `C1` ở **cả 3/3 nhóm tầng** của DINOv2 (rò rỉ sau QR giảm mạnh nhất ở `early_1_4`: `2.10 → 1.15`, `late_8_11`: `2.36 → 1.13`, `mid_5_8`: `1.75 → 1.11`).

#### B. Liên-họ Backbone: WideResNet-50-2 (CNN) & CLIP ViT-B/16 (Dev-27 @64 KiB)

| Backbone (`D`, `k_top / k_minor`, route adaptive) | `top_fp16` full | `minor_S2` 64k | `minor_C1` 64k | `minor_raw_rtn` 64k | `top_s1` 64k | `top_s2` 64k | `minor_S2 − minor_C1` (`obs / boot`, Holm $p$) | Chẩn đoán hình học (`peak/L2 raw→dct`, `σ_min S2`, `post-QR C1→S2`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **WideResNet-50-2** (`D=1536`, `856 / 680`, `19m / 8t`) | 58.19 | **51.90** *(adapt: 53.99)* | 47.05 *(adapt: 50.44)* | 38.57 | **57.12** | 53.28 | **`+4.858 / +4.914 pp` WIN**, BCa `[+2.73, +8.12]`, `p_holm = 0.0008` | `1.000 → 0.1025`, `σ_min = 0.925`, `14.68 → 2.19` *(test: `8.24 → 1.69`)* |
| **CLIP ViT-B/16** (`D=768`, `588 / 180`, `27m / 0t`) | 63.92 | 63.93 | 64.29 | 64.27 | 65.00 | **65.27** | **`−0.363 / −0.358 pp` INCONC**, BCa `[-0.75, -0.06]`, `p_holm = 0.086` | **`0.9668 → 0.9759`** *(DCT không dàn đều)*, **`σ_min = 0.1549`**, `1.48 → 1.07` |

*Ý nghĩa khoa học (2 câu hỏi tách bạch):*
1. **Hiệu quả của `S2` trên lượng tử hóa nhánh minor:** Chuyển giao mạnh sang CNN (**WRN50 `+4.858 pp` obs**, `adaptive_S2 − adaptive_C1 = +3.546 pp` obs), nhưng **không chuyển giao** sang CLIP B/16 (`p_holm = 0.086`), nhất quán với hiện tượng vector riêng minor của CLIP có thành phần tiệm cận hằng/DC nên DCT trái không giảm được `peak/L2` (`0.9759`) và làm `decoded_sigma_min` tụt xuống `0.1549`.
2. **Đánh đổi `minor` vs `top` ở trần 64 KiB:** Trên cả WRN50 (`minor_S2 − top_s1 = −5.216 pp` **LOSS**) và CLIP (`−1.070 pp` **LOSS**), nhánh `top` 4-bit thắng nhánh `minor` ở 64 KiB (với WRN50, `D=1536` và `k_minor=680` khiến trần 64 KiB chỉ chứa `m=80` cột minor = `11.8%` không gian bù). Đây là ranh giới quan trọng: **lợi thế kết hợp `minor + DCT + S2` ở 64 KiB phụ thuộc vào cấu trúc phổ & độ phẳng ngoại lai của đặc trưng backbone**, mạnh nhất trên DINOv2.

---

### 3.5. Kiểm toán MVTec Full-Frame, Mất mát GT & Hiệu năng Triển khai

1. **Mất mát GT do Center-Crop 8/7 trên MVTec AD (`mvtec_center_crop_gt_loss_audit.csv`):** Center-crop cắt mất một phần diện tích GT ở 14/15 lớp, nặng nhất tại `tile` (`9.92%` diện tích, 51/84 ảnh bị cắt một phần), `wood` (`9.59%`, mất hẳn 2 vùng lỗi), `grid` (`7.69%`, mất hẳn **11 vùng lỗi và 1 ảnh lỗi hoàn toàn**), và `zipper` (`4.35%`, mất 1 vùng).
2. **MVTec-15 Full-Frame (`mvtec_fullframe_results.csv`):** Không dùng center-crop, toàn bộ phân cấp SC203 giữ nguyên và thậm chí sắc nét hơn:
   - `top_fp16` (`full`): **`83.50%`** (`AP 63.67%`, `I-AUROC 98.34%`) · `B+_full`: **`83.49%`** · `B+@256k`: **`83.48%`** (`AP 63.80%`) · `S2_full`: **`83.44%`** · **`S2@64k`: `83.40%`** (`AP 64.47%`, `I-AUROC 98.38%`) — vượt `C0@64k` (`82.93%`, `+0.47 pp`) và vượt cả `top_int8@256k` (`82.78%`, `+0.62 pp`, `AP 61.39%`).
3. **Dung lượng Multi-SKU (`stage8_multi_sku_footprint.csv`, tính toán với shared backbone DINOv2-B/14 FP16 = `124.58 MiB`):**

| Quy mô triển khai | `top_fp16` full | `B+` full | `B+ @256k` | `S2` full | **`S2 @64k`** | Tỷ lệ nén tổng (vs `top_fp16`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1 SKU** | 126.24 MiB | 124.88 MiB | 124.82 MiB | 124.73 MiB | **124.64 MiB** | 1.01× |
| **100 SKU** | 290.67 MiB | 154.63 MiB | 149.16 MiB | 139.82 MiB | **130.82 MiB** | 2.22× |
| **1,000 SKU** | 1,785.56 MiB | 425.14 MiB | 370.45 MiB | 277.04 MiB | **187.05 MiB** | **9.55×** |
| **5,000 SKU** | 8,429.51 MiB | 1,627.41 MiB | 1,353.92 MiB | 886.88 MiB | **436.93 MiB** | **19.29×** *(riêng bank: **26.6×**)* |

4. **Đo thời gian 6 lớp trên NVIDIA L4 GPU & x86_64 CPU (`stage8_multiclass_gpu_cpu_profile.csv`):**
   - *6 lớp đo:* `mvtec_ad/{bottle, cable, screw}` + `visa/{candle, macaroni2, pcb3}` (trung bình của p50 qua 15 lượt sau 3 lượt warmup).
   - *Định nghĩa bộ đếm:* `load_p50` đo toàn bộ `load_class_bank` (**đã bao gồm `qr_p50`** — không cộng trùng QR lần thứ hai); `score_p50` đo `score_multiscale_bank` **trên đặc trưng đã trích xuất sẵn** (chiếu + upsample 224 + blur k=3 + trộn 0.4/0.6 + mtop1p, **không bao gồm** forward pass của backbone).

| Thiết bị | Arm | Bank thô (KiB) | Q VRAM (KiB) | Median Bank Load (`load_p50`, gồm QR) | Trong đó QR (`qr_p50`) | Median Scoring (`score_p50`, precomputed features) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **NVIDIA L4 GPU** | `top_fp16_full` | 1,663.8 | 3,326.5 | 6.96 ms | 5.06 ms | 5.05 ms |
| | `Bplus_256k` | 249.9 | 988.5 | 2.58 ms | 1.58 ms | 4.73 ms |
| | `S2_full` | 165.4 | 1,293.5 | 3.91 ms | 2.06 ms | 4.83 ms |
| | **`S2_64k`** | **64.0** | **486.0** | **2.58 ms** | **0.82 ms** | **4.81 ms** |
| **CPU (`x86_64`)** | `top_fp16_full` | 1,663.8 | 3,326.5 | 26.32 ms | 25.39 ms | 17.51 ms |
| | `Bplus_256k` | 249.9 | 988.5 | 8.76 ms | 8.27 ms | 6.28 ms |
| | `S2_full` | 165.4 | 1,293.5 | 17.82 ms | 13.71 ms | 7.21 ms |
| | **`S2_64k`** | **64.0** | **486.0** | **5.73 ms** | **2.69 ms** | **5.12 ms** |

---

## 4. Toàn vẹn, Provenance & Mục lục Phát hành (`Reproduction & Release Index`)

| Hạng mục kiểm toán | Trạng thái / Giá trị xác minh |
| :--- | :--- |
| **Runner Stage 8 (Cell 9)** | [`runners/stage8_paper_closure.py`](../runners/stage8_paper_closure.py) · `SHA-256 = b4fdec2e74d0ecefab9c0dd9e2f03294c143d944ceffca93c7f6e13c4e3a2e1a` — **khớp 100% bit-đối-bit** `EXPECTED_RUNNER_SHA256` trong `cell9` & Colab L4 (`sc203_colab_bundle_stage8_v4.zip`, `SHA-256 = 0fffedcf59b1...`). |
| **Runner Stage 8B (Cell 10)** | [`runners/stage8_cross_family.py`](../runners/stage8_cross_family.py) · `SHA-256 = 530b4fe7e9ea864f05612fefee012c866cb2bbc1047c2667d65c090b960b4d90` — **khớp 100% bit-đối-bit** `EXPECTED_RUNNER_SHA256` trong `cell10` & Colab L4 (`sc203_colab_bundle_stage8_v3.zip`, `SHA-256 = e0067e4820c9...`). |
| **Runner Stage 8C Patch (Cell 11)** | [`runners/stage8c_patch.py`](../runners/stage8c_patch.py) · `SHA-256 = 6b9c9f3fca43e602b3913d4ddfd4f40409d5156133f1df0928816dec96c6a6dc` — **khớp 100% bit-đối-bit** `EXPECTED_RUNNER_SHA256` trong `cell11` & Colab L4 (`sc203_colab_bundle_stage8c_v7.zip`, `SHA-256 = a580bdef9a72...`); parity `162/162` Dev-27, `4/4` Kolektor & `87/87` External = **`0.00000000`**. |
| **12 file lõi Stage 4 khóa** | **12/12 MATCH** với `stage4_lock_manifest.json` (`SHA-256 = 57c27b71b6e8100f722928c16c2a76b7089a7765a4991646788e98b91546b7ac`) cả trước và sau toàn bộ lượt chạy Stage 8, 8B & 8C. |
| **Unit tests** | **52/52 PASS** Stage 6–8C trên Colab L4 (`7.74s`) & Windows CPU (`5/5` `test_stage8c_patch.py`, `15/15` `test_stage8_paper_closure.py`, `5/5` `test_stage8_cross_family.py`, `19/19` `test_stage7_v3_optim.py`, `8/8` `test_stage6_v3_geometry.py`), cộng `11/13` `test_sc203_bplus.py` (**63/65 local CPU**; 2 test còn lại cần `timm` và chạy xanh trên Colab). |
| **Notebook nguồn vs Notebook đã chạy** | Bản nguồn trong repo: [`notebooks/SC203_Stage8_Paper_Closure_Colab.ipynb`](../notebooks/SC203_Stage8_Paper_Closure_Colab.ipynb) (6 cell, đã xóa output, khớp 100% `cell9`, `cell10` & `cell11`). Bản lưu vết đã chạy trên Drive: ID `16xbnZVkaosiByPcOyrjze9oZc8ksU6ZS`, `SHA-256 = 5f1c093ec4925298a513e2193b434913bf9f072cd07985fe6879926e2ff2c104` (đã chạy đủ Cell 9–11, Cell 11 `exec=2` hoàn tất & verified). |
| **Tệp kết quả phát hành & Tệp bị lược bỏ** | **53/53 file CSV/JSON** (41 file Stage 8+8B + 9 file Stage 8C `session5_stage8c_patch/` + 3 file MVTec AD 2 Private & ClassF1 Audit trong `session3_blind_and_external/mvtec_ad2_private_s2/`) ghi SHA-256 đầy đủ trong [`results/stage8_paper_closure/MANIFEST.csv`](../results/stage8_paper_closure/MANIFEST.csv) (kèm `results/stage4_ad2_private_leaderboard_bplus_256k.json` cho `SC203-BPlus-256KiB`). Tệp `session0_pilot_audit/blind_small_aupro_from_cache.csv` (`0 B` trên Drive do `07_caches_and_checkpoints/blind_maps_cache` không tồn tại) được **lược bỏ có chủ đích** khỏi bản phát hành vì đã được thay thế hoàn toàn bởi cột `small_aupro_05_pct` và `small_frac_aupro_05_pct` tính mới trong `stage8_external_frozen_table8.csv` và `stage8c_external_patch.csv`. Toàn bộ 32 giá trị NaN duy nhất trong 50 file thực nghiệm (`23` ở Session 3 + `9` ở Session 5) là `small_frac_aupro_05_pct` của `mpdd/connector` (0 vùng lỗi `<0.5%` ảnh). |
| **Tài nguyên nặng giữ trên Drive** | (1) `mvtec_ad2_submission_S2_64k.tar.gz` (`15.61 GB / 14.54 GiB`, `SHA-256 = e1e8b6c8...`); (2) 6 heatmap trực quan (`session4_mvtec_ff_viz_profile/heatmaps/*.png`); (3) các cache `.npz` bản đồ & vector bootstrap (`dev27_maps_cache/`, `maps_clip_b16/`, `maps_wrn50/`, `maps_blocks/`, `session5_stage8c_patch/{dev27_maps_cache,external_boot_vecs}/`) và thư mục `checkpoints/`. |
| **Gói baseline đồng hành (RTX 5050)** | [`11_baseline_package_v1`](https://drive.google.com/drive/folders/1SxDKgMfynoSplDHVAI9yiY1AFdFvvLaB) trên Drive (`README.md`, `AUDIT_GEMINI.md`, `checks.json`, `raw_csv/stage8_baselines_rtx5050/`): chạy độc lập bởi thành viên trên RTX 5050, đóng dứt điểm diff provenance Stage 7 (`4abbeee8` vs `9992eac1`, chỉ khác 5 hàm runtime/T4) và xác nhận độc lập độ nhạy `+0.10 pp` của codec INT4 khi đổi GPU. |
