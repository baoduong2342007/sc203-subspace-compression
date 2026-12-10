# BÁO CÁO KIỂM TOÁN & TỔNG HỢP TOÀN DIỆN `SC203_FINAL_MODEL` (GOOGLE DRIVE $\leftrightarrow$ `sc203_bplus/` $\leftrightarrow$ CODEX REVIEW)

> [!NOTE]
> **Snapshot kiểm toán Stage 0–6 (2026-12-06):** Tài liệu này lưu nguyên trạng biên bản kiểm toán thời điểm chốt Stage 0–6 (`8` thư mục Drive, `42` artifact, bundle `v6`). Hiện kho đã mở rộng sang **11 thư mục Drive / 111 artifact duy nhất** (43 Stage 0–6 + 15 Stage 7 + 53 Stage 8/8B/8C/AD2), với kiểm toán & kết quả bài báo mới nhất tại [`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md), **[`STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md)** và **[`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)** (kiểm chứng tự động bằng `py sc203_bplus/verify_repo_integrity.py`).

> **Ngày kiểm toán:** 2026-12-06 | **Kho Google Drive:** [`SC203_FINAL_MODEL`](https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN) (`8` thư mục) | **Kho Local đối chiếu:** [`sc203_bplus/`](../README.md) (hậu commit `13ca0a2`) | **Phiên phản biện Codex:** `sc203_final_model_drive_audit` (`gpt-6.2-astra`, 2 lượt thảo luận).

---

## 1. Tóm tắt Điều hành & Phán quyết Kiểm toán (Executive Verdict)

Toàn bộ kết quả thực nghiệm của mô hình chính **`SC203 B+` (`adaptive-INT8`)** và nhánh siêu nén **`SC203 v3` (`adaptive-2D-DCT-INT4`)** đã được kiểm toán độc lập từ nguồn Google Drive `SC203_FINAL_MODEL`, tái tính toàn bộ từ 19 file CSV và 7 file JSON gốc trong [`sc203_bplus/results/`](../results/MANIFEST.csv), đồng thời phản biện chéo hai vòng với Codex (`gpt-6.2-astra`).

### Phán quyết tách đôi (Khoa học vs Đóng gói)

1. **Phán quyết Khoa học — ĐẠT CHUẨN BẢO VỆ (Với giới hạn phạm vi tường minh):**
   - **Tính toàn vẹn dữ liệu:** 100% file CSV/JSON không chứa ô `NaN/Inf` bất thường *(ngoại trừ ô trống hợp lệ ở `aupro_med_pct`/`aupro_large_pct` cho các lớp MVTec AD 2 không có vùng lỗi kích thước trung bình hoặc lớn)*. Toàn bộ **165 cặp `.DONE` + `.json`** (`330` file checkpoint) trên Drive đầy đủ không sót lớp nào.
   - **Giả thuyết `H1` (Full-rank `adaptive-INT8` vs `top-FP16` / `top-INT8`):** **PASS & TƯƠNG ĐƯƠNG (`EQUIVALENT`, biên $\pm 0.50\text{ pp}$)** trên Dev-27 và cả 3 tập Blind holdout mới (`MPDD`, `MVTec LOCO`, `MVTec AD 2 test_public`). Giảm **`63.98%`** byte theo `equal-dataset macro` (**`64.10%`** theo trung bình 27 lớp) so với `top-INT8`, và **`81.90%` / `81.97%`** so với `top-FP16`.
   - **Giả thuyết `H2` (Ngân sách cứng `256 / 128 / 64 KiB`):** **KHÔNG PHỔ QUÁT — phụ thuộc tập dữ liệu và ngân sách.** `B+` thắng `top-INT8` ở cả 3 mức trên Dev-27 (`+0.836`, `+2.014`, `+3.889 pp` boot) và thắng lớn ở `@256 KiB` trên **MPDD** (`+5.556 pp`) & **MVTec LOCO** (`+2.318 pp`), nhưng **LOSS** trên **MVTec AD 2 `test_public`** (`−2.503 pp` boot / `−2.531 pp` CSV), nơi đối chứng FP32 và phân tích PR-bin Stage 5 cho thấy `top@256` tăng AUPRO nhờ vùng siêu nhỏ `<0.2%` trong khi mất `−2.379 pp` Pixel AP. Trên BTAD (`3` lớp, mô tả chưa chạy bootstrap), `B+@256` đạt `65.21%` vs `top@256` `65.54%` (`−0.33 pp`), nhưng giữ Pixel AP cao hơn `+4.53 pp`.
   - **Giả thuyết `H4` (`v3 2D-DCT-INT4`):** **THẮNG (`WIN`)** `Raw-INT4` ở cả `full` (`+0.931 pp`) và `@64 KiB` (`+5.434 pp`), đồng thời **WIN** cả `B+ INT8` ở `@64 KiB` (`+1.063 pp` boot / `+1.104 pp` CSV). Tuy nhiên, so với `top-FP16` full-rank, `v3` full-rank đạt CI95 `[-0.5006, -0.3281]` nên giữ nguyên nhãn **`INCONCLUSIVE`** (không tuyên bố tương đương `FP16`).
   - **Cơ chế Stage 6:** Xác nhận parity `54/54` (`0.0 pp`), đồng nhất thức rò rỉ phổ có dấu 3 thành phần (`max residual = 7.064e-09`), và chứng minh phép xoay trái $C_D$ (`dct_left`, tương đương ngẫu nhiên `haar_left`) đóng góp gần như toàn bộ hiệu năng của `2D-DCT` ở `INT4`.
2. **Phán quyết Đóng gói & Đồng bộ Drive $\leftrightarrow$ Local (Đã xử lý các tồn tại kiểm toán):**
   - Toàn bộ dữ liệu số liệu (`03_results/`, `04_stage6_v3_geometry/`, `02_figures/`, 5 báo cáo chi tiết) đã xác nhận khớp chính xác giữa Drive và local.
   - Bốn tồn tại housekeeping phát hiện trong đợt kiểm toán đầu — (i) thiếu 2 báo cáo tổng hợp tiếng Việt trong `01_reports/` trên Drive; (ii) `06_code_bundles/` trên Drive mới giữ `v5` (45 file) còn local `sc203_colab_bundle.zip` là 47 file; (iii) `MANIFEST.csv` ghi nhầm `scope` của `stage1_v1_v2_fixed.csv` là `15` lớp; và (iv) `3` số làm tròn `0.01 pp` / trộn đơn vị `unw27` vs `equal-macro` + thiếu 2 bảng Stage 6 trong `TONG_KET` — đã được xử lý đồng bộ trong đợt vá hậu kiểm toán (`v6`).

---

## 2. Kiểm toán Kho Google Drive `SC203_FINAL_MODEL` $\leftrightarrow$ Local `sc203_bplus/`

### 2.1. Phân cấp Bằng chứng Xác minh (Verification Tiers — Không cộng gộp chồng chéo)

Để đảm bảo kỷ luật kiểm toán, báo cáo tách rạch ròi 3 cấp độ bằng chứng thay vì gộp chung thành một con số duy nhất:

| Cấp xác minh | Phạm vi đối tượng | Phương pháp kiểm chứng trực tiếp | Kết quả |
| :--- | :--- | :--- | :--- |
| **Cấp 1 — SHA-256 trực tiếp từ nội dung tải về từ Drive** | 4 báo cáo trong `01_reports/`, `STAGE6_V3_GEOMETRY_REPORT.md`, `stage6_v3_geometry_ablation.py`, `sc203_colab_bundle_v5_mvtec_fix.zip` (45 thành viên), và mẫu checkpoint `dev__mvtec_ad__bottle.json` | Tải trực tiếp qua `gdrive readonly download` về thư mục tạm và so khớp SHA-256 với bản local / kiểm cấu trúc JSON | **100% khớp bit-đối-bit** (5/5 báo cáo + script Stage 6 + 45/45 thành viên trong `v5.zip`; checkpoint `bottle` xác nhận `mask_crop_audit`) |
| **Cấp 2 — SHA-256 local + khớp `(drive_id, size_bytes)` trên Drive** | Toàn bộ **42 artifact** trong [`MANIFEST.csv`](../results/MANIFEST.csv) (4 figures, 24 file Stage 0–5, 11 artifact Stage 6, 1 JSON SHA-256 AD 2, 2 legacy snapshots) | Kiểm SHA-256 + byte size toàn bộ 42 file local & đối chiếu khớp từng `drive_id`, `size_bytes` với danh sách Drive API | **42/42 khớp** (`0` missing, `0` mismatch SHA-256 local) |
| **Cấp 3 — Khớp metadata Drive `(name, size_bytes)` + kiểm kê cây thư mục** | 4 gói `.tar.gz` MVTec AD 2 (`58.8537 GB`), `330` file checkpoint, `137` cache `.npz`, `6` manifest MPDD, `35` file backup tiền-`5e811ba`, `3` zip cũ trong `archive/` | Đối chiếu `size_bytes` với [`stage4_ad2_submissions_sha256.json`](../results/stage4_ad2_submissions_sha256.json) và phân tích cây Drive đầy đủ *(không tải lại 58.85 GB tarballs)* | **Đầy đủ 100%**, `0` cặp `.DONE`/`.json` bị thiếu hoặc mồ côi |

### 2.2. Kiểm kê Chi tiết 8 Thư mục trong `SC203_FINAL_MODEL` (Ảnh chụp tại thời điểm kiểm toán: `564` file)

| Thư mục Drive (`ID`) | Số file Drive *(tại kiểm toán)* | Trạng thái thời gian (`5e811ba` = `2026-12-05T19:32Z`) | Đối chiếu Local `sc203_bplus/` & Ghi chú |
| :--- | :---: | :--- | :--- |
| **`01_reports/`** (`1svsny...`) | 4 *(+3 đồng bộ mới)* | Hậu-`5e811ba` (`2026-12-06T03:38–04:42Z`) | 4 báo cáo `STAGE1`–`POSTHOC` khớp SHA-256 4/4 với `docs/`. Đợt hậu kiểm toán bổ sung upload `TONG_KET_SC203_BPLUS_FINAL.md`, `BAO_CAO_DE_HIEU_SC203.md` & `AUDIT_REPORT_SC203_FINAL_MODEL.md`. |
| **`02_figures/`** (`1SqRca...`) | 4 | 3 hình hậu-`5e811ba` (`03:38–04:28Z`), `fig2_ad2_mechanism.png` (`2026-12-05T02:16Z`, full-frame bất biến) | Khớp `drive_id` & `size_bytes` 4/4 với `results/figures/` (gitignored). *(Chưa đối chiếu SHA-256 file tải trực tiếp từ Drive cho 4 PNG).* |
| **`03_results/`** (`1G0eYJ...`) | 24 | Stage 0 (`12-04T09:10Z`), Stage 3 L4 (`12-04T12:56Z`), Stage 4 Blind (`12-04T14:55–17:24Z`, full-frame bất biến), Stage 5 mechanism/QR (`12-05T02:16Z`), toàn bộ Dev/Stage1/2/3/5-fidelity hậu-`5e811ba` (`12-06T03:27–04:42Z`) | Khớp `42/42` SHA-256 local trong `MANIFEST.csv`. `stage3_l4_profile.csv` giữ timestamp cũ nhưng xác nhận `raw_kib`, `q_vram_kib`, `cols` khớp 100% với `stage1_h1_h2.csv` mới. |
| **`04_stage6_v3_geometry/`** (`1uVrOj...`) | 67 | Post-Blind Dev (`2026-12-06T04:55–05:55Z`) | Gồm 9 CSV/JSON + 2 hình (`.png`, `.pdf`) + `STAGE6_V3_GEOMETRY_REPORT.md` + `stage6_v3_geometry_ablation.py` + `27` `maps_cache/*.npz` + `27` `spectra_cache/*.npz`. Report & script xác nhận **SHA-256 khớp 100%**. |
| **`05_submissions_mvtec_ad2/`** (`1udBjJ...`) | 5 | `2026-12-04T15:45–17:24Z` | 4 gói `.tar.gz` (`15,268,466,168` + `14,568,673,307` + `14,521,100,740` + `14,495,440,413` = **`58,853,680,628 B`** = `58.8537 GB` / `54.81 GiB`) + `stage4_ad2_submissions_sha256.json` (`807 B`). |
| **`06_code_bundles/`** (`1Af83Z...`) | 4 *(+1 bản `v6`)* | `v5` (`2026-12-06T02:36Z`) + 3 file trong `archive/` | `sc203_colab_bundle_v5_mvtec_fix.zip` (`220,830 B`, 45 file) khớp SHA-256 **45/45** với local [`sc203_colab_bundle.zip`](../sc203_colab_bundle.zip) (`244,595 B`, 47 file). Local có thêm đúng **2 file Stage 6**: `runners/stage6_v3_geometry_ablation.py` (`76,451 B`) và `tests/test_stage6_v3_geometry.py` (`13,213 B`) — được đóng gói upload thành `sc203_colab_bundle_v6_stage6.zip` trong đợt hậu kiểm toán. |
| **`07_caches_and_checkpoints/`** (`1zD4Zo...`) | 419 | Toàn bộ chạy xong không sót | `checkpoints/`: **330 file = 165 cặp `.DONE`/`.json`** (`dev` 27, `stage2_b59_control` 27, `stage3_nbuild_v2` 27, `stage3_s14_v2` 27, `stage4_mpdd_v2` 6, `stage4_loco_v2` 5, `stage4_ad2_v2` 8, `stage4_btad_v2` 3, `stage5_ad2_mech_qr` 8, `stage6_v3_geom` 27). `maps_cache`: 27; `maps_cache_64k`: 27; `blind_maps_cache`: 29 (`6` MPDD + `8` AD2 + `15` LOCO; không cache BTAD); `manifests_blind`: 6 MPDD. |
| **`08_backups_and_legacy/`** (`1cJexz...`) | 37 | Tiền-`5e811ba` (`12-04`) | `backup_prefixed_mvtec_v1/` (35 file backup trước `5e811ba`) + `stage1_bootstrap_verdicts_v1_old.json` (`5,974 B`) + `stage4_lock_manifest_v1_pre_blind.json` (`3,039 B`). |

> [!NOTE]
> **Ghi chú về My Drive Root & Notebook ngoài thư mục:** Ở thư mục gốc `My Drive` chỉ có 4 thư mục (`Colab Notebooks`, `SC203_CAL_LAB`, `SC203_FINAL_MODEL`, `SC203_VISA_FP_LAB`). Trong `Colab Notebooks/` có `MVTec_AD_Fix_Rerun_Colab.ipynb` (`66,834 B`), `FINAL_MODEL` (`39,411 B`), `SC203_Cal_Lab.ipynb`, `VisA_FP_Improvement_Lab.ipynb`, `UPDATE_VISA`. Hai nhánh thí nghiệm phụ (`SC203_CAL_LAB`, `SC203_VISA_FP_LAB`) đã dừng và tách khỏi working tree của repo chính.

---

## 3. Kiểm toán Định lượng Chi tiết Stage 0 $\rightarrow$ Stage 6 (Tái tính từ CSV/JSON gốc)

> **Quy ước kiểm toán số liệu:**
> - **Dev-27 (15 MVTec AD + 12 VisA):** Tất cả chỉ số chính được tính theo **Equal-Dataset Macro** (`0.5 × MVTec-15 + 0.5 × VisA-12`); giá trị trung bình không trọng số trên 27 lớp (`unw27`) được ghi riêng khi cần đối chiếu % giảm dung lượng.
> - **Phân tách `Δ quan sát CSV` vs `Boot Mean Δ`:** Theo [`metrics.py`](../metrics.py#L312-L495), giá trị CSV tính trực tiếp trên tập ảnh gốc với toàn bộ ngưỡng chính xác (`ExtendedLocalization`), còn `Boot Mean Δ` là trung bình qua 10,000 lượt resample multinomial theo cụm ảnh trên lưới quantile `512+128+64` (`paired_image_bootstrap`). Do hai phép tính thay đổi đồng thời cả mẫu ảnh lẫn lưới ngưỡng trên phiếm hàm tỉ số phi tuyến AUPRO@0.05, xuất hiện độ dịch mẫu hữu hạn `shift = Boot Mean Δ − Δ quan sát` cỡ `~0.001–0.05 pp`.

### 3.1. Stage 0 — Giao thức Khóa & Lịch sử Provenance Mã nguồn

- **[`protocol_v3.json`](../results/protocol_v3.json)** (khóa `2026-12-04T09:10:55Z`): Phần cứng **NVIDIA L4** (`22.03 GiB` VRAM), metric chính **`aupro_05_all_regions`**, `10,000` resamples `paired_image_cluster_within_category`, biên tương đương **$\pm 0.50\text{ pp}$**. [`stage0_verified.json`](../results/stage0_verified.json): `PASS`, xác nhận SHA-256 `27/27` Dev manifest.
- **Lịch sử khóa mã nguồn trước và sau Blind:**
  - Từ `protocol_v3.json` (`09:10Z`) $\rightarrow$ [`stage4_lock_manifest_v1_pre_blind.json`](../results/legacy_snapshots/stage4_lock_manifest_v1_pre_blind.json) (`13:19Z`): cập nhật `metrics.py` (vá lưới quantile đuôi FPR), `subspace_codec.py`, `runners/stage2_reaudit_and_b59.py`, `runners/stage3_stage4_blind.py`.
  - Từ `v1_pre_blind` (`13:19Z`) $\rightarrow$ [`stage4_lock_manifest.json`](../results/stage4_lock_manifest.json) (`14:55:01Z`, `lock_manifest_sha256 = 293cae01...`): chỉ thay đổi `datasets_extra.py` và `runners/stage3_stage4_blind.py` trước khi chạy Blind (`14:55:13Z+`); toàn bộ lõi trích xuất đặc trưng và codec (`features.py`, `subspace_codec.py`, `ablation_heads.py`, `metrics.py`) **giữ nguyên hash**.
  - **Đính chính metadata tên backbone:** `stage4_lock_manifest.json` ghi chuỗi `"vit_base_patch14_dinov2.lvd142m"`, trong khi [`features.py`](../features.py#L19-L22) (SHA-256 `ef78573275d58369ee9efff8c26208b9186c5981f45f44da333306898fbb7ea9`, **bất biến từ Stage 0 $\rightarrow$ Blind lock $\rightarrow$ HEAD**) nạp cứng `BACKBONES["b14"] = "vit_base_patch14_reg4_dinov2.lvd142m"`. Đây là **lỗi định danh trong trường mô tả** của JSON lock, không làm thay đổi mã thực thi đã khóa.
  - **Tác động bản vá [`5e811ba`](../datasets_extra.py):** Sửa căn chỉnh mask `resize 8/7x + center-crop` riêng cho MVTec AD (VisA và 4 tập Blind dùng `full-frame` ngay từ đầu nên bất biến). Kiểm tra tại `bottle` từ checkpoint trên Drive cho thấy `mask_crop_audit`: `63` mask lỗi, `4/63` bị cắt một phần bởi crop, `0/63` bị rỗng hoàn toàn. Trên MVTec-15, `top_fp16_full` tăng từ **`61.278%`** (commit tiền vá `59704f0`, Dev Equal-Macro `73.791%`) lên **`81.832%`** (Dev Equal-Macro **`84.068%`**).

### 3.2. Stage 1 — Dev-27 Shootout (`H1`, `H2`, `H4`)

*(Nguồn: [`stage1_h1_h2.csv`](../results/stage1_h1_h2.csv) [864 dòng], [`stage1_h4_codecs.csv`](../results/stage1_h4_codecs.csv) [513 dòng], [`stage1_bootstrap_verdicts_v2_fixed.json`](../results/stage1_bootstrap_verdicts_v2_fixed.json))*

#### Bảng 3.2A — Kết quả Tổng hợp Stage 1 (Dev-27 Equal-Macro)

| Mô hình (`tag`) | Raw KiB (`M / V / Eq`) | $\sin\theta_{\max}$ (`M / V`) | MVTec-15 AUPRO@5 | VisA-12 AUPRO@5 | **Dev Equal-Macro** (`unw27`) | Dev Pixel AP | Dev I-AUROC | Chọn `minor` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `top_fp16_full` | 1714.54 / 1687.16 / **1700.85** | 0.000 / 0.000 | 81.832% | 86.304% | **84.068%** *(83.820%)* | 56.021% | 97.429% | 0/27 |
| `top_int8_full` | 861.37 / 847.65 / **854.51** | 0.015 / 0.015 | 81.829% | 86.300% | **84.065%** *(83.816%)* | 56.015% | 97.428% | 0/27 |
| **`adaptive_int8_full` (B+)** | 300.92 / 314.64 / **307.78** | 0.054 / 0.052 | 81.825% | 86.304% | **84.064%** *(83.815%)* | 56.021% | 97.429% | **27/27** |
| `adaptive_int4_raw_full` | 152.68 / 159.56 / **156.12** | 0.469 / 0.477 | 80.960% | 84.497% | **82.729%** *(82.532%)* | 54.613% | 97.173% | **27/27** |
| **`adaptive_int4_dct_full` (v3)** | 152.68 / 159.56 / **156.12** | **0.198 / 0.199** | 81.599% | 85.719% | **83.659%** *(83.430%)* | 55.724% | 97.374% | **27/27** |
| `top_int8_512k` / `adaptive_int8_512k` | 511.96 / **307.78** (Eq) | 0.019 / 0.053 | 81.379 / 81.825 | 86.267 / 86.304 | **83.823% / 84.064%** | 54.68 / 56.02 | 97.07 / 97.43 | 0/27 vs 27/27 |
| `top_int8_256k` / **`B+@256k`** | 254.79 / **251.77** (Eq) | 0.022 / 0.054 | 81.072 / 81.788 | 85.148 / 86.078 | **83.110% / 83.933%** | 52.96 / 56.09 | 96.35 / 97.47 | 0/27 vs 27/27 |
| `top_int8_128k` / **`B+@128k`** | 126.95 / **126.96** (Eq) | 0.023 / 0.058 | 80.144 / 81.729 | 82.576 / 84.966 | **81.360% / 83.348%** | 50.49 / 56.56 | 95.44 / 97.40 | 0/27 vs 27/27 |
| **`v3 DCT4 @128k`** / `Raw4 @128k` | **126.05** (Eq) | 0.197 / 0.486 | 81.621 / 80.752 | 85.508 / 83.588 | **83.564% / 82.170%** | 55.58 / 54.36 | 97.46 / 97.11 | 27/27 |
| `top_int8_64k` / `B+@64k` | 63.79 / 63.80 (Eq) | 0.024 / 0.059 | 77.752 / 80.587 | 77.745 / 82.584 | **77.749% / 81.586%** | 44.99 / 55.98 | 93.13 / 97.01 | 0/27 vs 27/27 |
| **`v3 DCT4 @64k`** / `Raw4 @64k` | **63.97** (Eq) | 0.190 / 0.510 | 81.490 / 77.479 | 83.889 / 77.016 | **82.690% / 77.248%** | 55.84 / 50.41 | 97.54 / 95.62 | 27/27 |

- **Tỷ lệ giảm byte chính xác:**
  - `B+ full` vs `top-INT8`: **`63.98%`** theo Equal-Macro (`307.78` vs `854.51 KiB`), **`64.10%`** theo `unw27` (`307.01` vs `855.27 KiB`), **`63.76%`** trung bình giảm từng lớp. So với `top-FP16`: **`81.90%`** (Eq) / **`81.97%`** (`unw27`).
  - `v3 DCT-INT4 full` vs `top-FP16`: **`90.82%`** (Eq) / **`90.85%`** (`unw27`). So với `top-INT8`: **`81.73%`** (Eq) / **`81.79%`** (`unw27`).

#### Bảng 3.2B — Kiểm định Bootstrap Stage 1 (Tách rõ $\Delta$ Quan sát vs Bootstrap) & Phân bố Thắng/Thua từng Lớp

| Contrast | $\Delta$ quan sát CSV (pp) | Boot Mean $\Delta$ (pp) | Shift | 95% CI Bootstrap (pp) | Verdict ($\pm 0.50\text{ pp}$) | Số lớp thắng (Dev-27) & Outliers |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `H1_adaptive_int8_vs_top_int8_full` | −0.0006 | −0.0009 | −0.0003 | `[-0.0093, +0.0073]` | **EQUIVALENT** | ~0 chênh lệch |
| `H1_adaptive_int8_vs_top_fp16_full` | −0.0042 | −0.0040 | +0.0002 | `[-0.0090, +0.0009]` | **EQUIVALENT** | ~0 chênh lệch |
| `H4_dct_int4_vs_top_fp16_full` | −0.4093 | −0.4130 | −0.0037 | `[-0.5006, -0.3281]` | **INCONCLUSIVE** | Trượt biên dưới `0.0006 pp` |
| `H4_dct_int4_vs_raw_int4_full` | +0.9305 | +0.9308 | +0.0003 | `[+0.7137, +1.1512]` | **WIN** | **16/27** (`pcb4 +6.22`, `cable +5.62`; `chewinggum −1.24`) |
| `H4_dct_int4_vs_adaptive_int8_full` | −0.4051 | −0.4090 | −0.0039 | `[-0.4959, -0.3245]` | **EQUIVALENT** | *(Old pre-fix `v1_old` từng INCONCLUSIVE)* |
| `H2_512k_adaptive_int8_vs_top_int8` | +0.2412 | +0.2481 | +0.0069 | `[+0.1168, +0.3815]` | **EQUIVALENT** | Saturation của `B+` dưới 512 KiB |
| `H2_256k_adaptive_int8_vs_top_int8` | +0.8224 | +0.8358 | +0.0134 | `[+0.6113, +1.0619]` | **WIN** | **19/27** (`pcb3 +5.26`, `metal_nut +3.74`; `chewinggum −4.56`) |
| `H2_128k_adaptive_int8_vs_top_int8` | +1.9874 | +2.0138 | +0.0264 | `[+1.5921, +2.4366]` | **WIN** | **17/27** (`pcb3 +11.36`, `pcb4 +9.22`; `chewinggum −9.42`) |
| `H2_64k_adaptive_int8_vs_top_int8` | +3.8372 | +3.8893 | +0.0521 | `[+3.2112, +4.5640]` | **WIN** | **20/27** (`pcb3 +21.86`, `screw +14.71`; `chewinggum −17.41`) |
| `H4_256k_dct_int4_vs_top_int8` | +0.5487 | +0.5580 | +0.0093 | `[+0.3605, +0.7507]` | **INCONCLUSIVE** | Cận dưới `+0.361 < +0.50` |
| `H4_128k_dct_int4_vs_top_int8` | +2.2040 | +2.2122 | +0.0082 | `[+1.8914, +2.5311]` | **WIN** | Vượt ngưỡng `+0.50` trên cả MVTec & VisA |
| `H4_128k_dct_int4_vs_raw_int4` | +1.3941 | +1.3911 | −0.0030 | `[+1.1246, +1.6639]` | **WIN** | — |
| `H4_64k_dct_int4_vs_adaptive_int8` | +1.1038 | +1.0631 | −0.0407 | `[+0.6899, +1.4427]` | **WIN** | **21/27** (`chewinggum +8.47`, `transistor +4.43`; `pcb4 −2.20`) |
| `H4_64k_dct_int4_vs_raw_int4` | +5.4417 | +5.4342 | −0.0075 | `[+4.8995, +5.9785]` | **WIN** | **23/27** (`pcb3 +23.67`, `cable +16.38`; `chewinggum −3.39`) |

*(Lưu ý: `stage1_bootstrap_verdicts.json` [11 cặp] khớp chính xác `100%` với 11 cặp đầu của `stage1_bootstrap_verdicts_v2_fixed.json` [14 cặp].)*

### 3.3. Stage 2 — Đối chứng Kiến trúc (`v1/v2`, `blocks 5..9`, `M0–M5`, `VisA small-region`)

- **[`stage1_v1_v2_fixed.csv`](../results/stage1_v1_v2_fixed.csv) (81 dòng = 27 lớp Dev: 15 MVTec + 12 VisA):**
  - `v1_nested128_fixed` (`442.30 / 449.42 KiB`): MVTec `82.605%`, VisA `86.551%`, Equal-Macro **`84.578%`** (AP `56.485%`, I-AUROC `97.751%`).
  - `v2_nested128_fixed` (`443.74 / 449.56 KiB`): MVTec `82.947%`, VisA `86.683%`, Equal-Macro **`84.815%`** (AP `57.647%`, I-AUROC `97.892%`).
  - `v2_nested256_fixed` (`443.44 / 449.56 KiB`): MVTec `82.898%`, VisA `86.846%`, Equal-Macro **`84.872%`** (AP `57.645%`, I-AUROC `98.044%`).
- **Track sạch `blocks 5..9` head-free ([`stage2_dev_blocks5to9_matched.csv`](../results/stage2_dev_blocks5to9_matched.csv), 216 dòng):**
  - `b59_top_fp16_full` (`1646.97 KiB`): **`84.821%`**; `b59_adaptive_int8_full` (`334.79 KiB`): **`84.819%`**; `b59_adaptive_int8_256k` (`253.52 KiB`): **`84.697%`** (AP `56.633%`, I `97.864%`) thắng `b59_top_int8_256k` (`83.784%`, AP `53.544%`, I `96.965%`) **`+0.913 pp`** (thắng `18/27` lớp). `b59_adaptive_int4_dct_256k/full` (`169.66 KiB`): **`84.516%`**.
- **Ablation `v2` & `M0–M5` (`stage2_v2_ablation.csv`, `stage2_v3_ablation_M0_M5.csv`):**
  - Head-free `M5_core_raw_nocal_noctx_blur` (`156.12 KiB`) = **`83.659%`** (tắt blur giảm nhẹ còn `83.626%`); thêm context head `M5_alpha0.0_ctx1` tăng lên `84.296%` nhưng đội dung lượng lên `288.83 KiB`; `M5_blocks5to9_alpha0.0_ctx0` đạt **`84.575%`** (`84.57%`).
- **Kiểm toán vùng lỗi nhỏ VisA ([`stage2_visa_small_audit.csv`](../results/stage2_visa_small_audit.csv), 180 dòng = 12 lớp × 5 models × 3 ngưỡng `min_small_area` $\in \{0, 4, 16\}$):** TB `379.1` vùng / `270.1` đủ điều kiện / `72.8` vùng `small_q25` / `248.9` vùng `small_frac05`. `adaptive_int8_full` khớp sít `top_fp16_full` ở cả `all` (`86.438% vs 86.435%`), `small_q25` (`85.026% vs 85.011%`), và `small_frac05` (`87.304% vs 87.302%`).

### 3.4. Stage 3 — Robustness (`DINOv2-S/14`, `N_build`) & Profiling Trên NVIDIA L4

- **Backbone thứ cấp `DINOv2-S/14` ([`stage3_s14.csv`](../results/stage3_s14.csv), 432 dòng):**
  - `top_fp16_full` (`443.49 KiB` Eq / max `482.04 KiB`): **`81.766%`** (M `80.084%`, V `83.448%`, AP `52.852%`, I `96.355%`).
  - `adaptive_int8_full` (`69.77 KiB` Eq / max `89.60 KiB`, **giảm 84.3% vs FP16, 68.9% vs `top-INT8` `224.01 KiB`**, `0/27` chọn `top`): **`81.753%`** (M `80.074%`, V `83.433%`, AP `52.852%`, I `96.360%`).
  - `adaptive_int4_dct_full` (`36.14 KiB` Eq / max `46.11 KiB`): **`81.045%`** (vs `Raw-INT4` `80.281%`).
  - Tại `64 KiB`: `adaptive_int8_64k` (`62.06 KiB`) đạt **`81.701%`** vs `top_int8_64k` (`63.95 KiB`) **`80.574%`** (**`+1.127 pp`**).
- **Độ nhạy `N_build` ([`stage3_nbuild.csv`](../results/stage3_nbuild.csv), 1,701 dòng = 27 lớp × 3 $N$ × 3 seeds × 7 models):**
  - **$N=16$:** `B+ full` (`334.05 KiB`) = **`83.070%`** (sample std `0.249 pp`) vs `top_int8_full` (`828.24 KiB`) = **`83.075%`** (`0.244 pp`); `B+@256k` **`82.865%`** (`0.197 pp`) vs `top@256k` **`82.507%`** (`0.249 pp`).
  - **$N=64$:** `B+ full` **`83.756%`** (`0.145 pp`); `B+@256k` **`83.577%`** (`0.114 pp`) vs `top@256k` **`82.955%`** (`0.070 pp`).
  - **$N=128$:** `B+ full` **`83.947%`** (`0.047 pp`); `B+@256k` **`83.778%`** (sample std **`0.057 pp`**, pop std **`0.047 pp`**) vs `top@256k` **`83.036%`** (`0.025 pp`); `v3 DCT4 @64k` **`82.557%`** (`0.175 pp`).
- **Profiling NVIDIA L4 ([`stage3_l4_profile.csv`](../results/stage3_l4_profile.csv), 14 dòng):**
  - Đã kiểm chứng `raw_kib`, `q_vram_kib` trên `mvtec_ad/bottle` và `visa/candle` khớp **100.00%** với `stage1_h1_h2.csv` hậu-`5e811ba` *(vì `5e811ba` chỉ đổi mask GT, không đổi ảnh đầu vào hay PCA bank)*.
  - `B+@256k` (`254.80 KiB` disk $\rightarrow$ `1008.0 KiB` Q VRAM): load **`2.544–2.551 ms`** (QR `1.653–1.679 ms`), inference p50 **`58.14 ms`** (`bottle`) / **`45.70 ms`** (`candle`), peak VRAM **`234.26 MiB`**. `v3 DCT4 @64k` (`63.97 KiB` $\rightarrow$ `486.0 KiB` Q VRAM): load **`2.417–2.713 ms`** (QR `0.890–0.919 ms`), p50 **`58.37 / 43.89 ms`**, peak VRAM **`233.24 MiB`**, `all_finite = 1` cho `14/14` dòng.

### 3.5. Stage 4 — Blind Holdouts (MPDD, LOCO, AD 2) & BTAD Re-Check (Full-Frame)

#### Kiểm chứng quy tắc chọn phía `adaptive` (`152/152` cặp `(lớp × thang)`)
Tái kiểm trực tiếp từ toàn bộ file CSV full-rank của DINOv2-B/14 và S/14 cho thấy **`152/152` (100%)** cặp `(lớp × thang)` tự động chọn phía `minor`: Dev-27 B/14 (`54/54`), Dev-27 S/14 (`54/54`), MPDD (`12/12`), LOCO (`10/10`), AD 2 (`16/16`), BTAD (`6/6`). Trên B/14, `k_top` nằm trong khoảng **`[449, 638]`** (Dev-27 mean `578.9` @392 và `553.7` @784), luôn vượt nửa chiều $384$. Do đó, trên mọi tập dữ liệu đã thử nghiệm, quy tắc `adaptive` cho kết quả trùng hoàn toàn với `always-minor`.

#### Bảng 3.5A — Kết quả Blind & BTAD (Tách rõ $\Delta$ Quan sát CSV vs Bootstrap Mean & CI95)

| Bộ dữ liệu (`n` lớp) | Contrast (`A vs B`) | CSV `A / B` (%) | $\Delta$ CSV (pp) | Boot Mean $\Delta$ (pp) | 95% CI (pp) | Verdict ($\pm 0.50\text{ pp}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **MPDD** *(6)* | `H1: B+ full vs top-FP16` | 87.875 / 87.884 | −0.009 | −0.0141 | `[-0.0284, -0.0000]` | **EQUIVALENT** |
| **MPDD** *(6)* | `H2@256k: B+ vs top-INT8` | 88.068 / 82.494 | +5.574 | **+5.5564** | `[+4.7921, +6.3507]` | **WIN** *(6/6 lớp thắng cả AUPRO & AP)* |
| **MPDD** *(6)* | `Fidelity@256k: B+ vs FP16` | 88.068 / 87.884 | +0.184 | +0.1846 | `[+0.0394, +0.3307]` | **EQUIVALENT** |
| **MPDD** *(6)* | `H4@64k: DCT4 vs Raw4` | 86.002 / 79.183 | +6.819 | **+6.7753** | `[+5.4877, +8.1090]` | **WIN** |
| **MPDD** *(6)* | `H4@64k: DCT4 vs B+ INT8` | 86.002 / 86.018 | −0.016 | −0.0399 | `[-0.8883, +0.7909]` | **INCONCLUSIVE** |
| **LOCO All** *(5)* | `H1: B+ full vs top-FP16` | 42.165 / 42.197 | −0.032 | −0.0306 | `[-0.0468, -0.0140]` | **EQUIVALENT** |
| **LOCO All** *(5)* | `H2@256k: B+ vs top-INT8` | 42.314 / 39.997 | +2.317 | **+2.3180** | `[+1.5080, +3.1015]` | **WIN** |
| **LOCO All** *(5)* | `Fidelity@256k: B+ vs FP16` | 42.314 / 42.197 | +0.117 | +0.1182 | `[+0.0082, +0.2312]` | **EQUIVALENT** |
| **LOCO All** *(5)* | `H4@64k: DCT4 vs Raw4` | 42.046 / 35.291 | +6.755 | **+6.7448** | `[+5.4210, +8.0509]` | **WIN** |
| **LOCO Struct** *(5)* | `H2@256k: B+ vs top-INT8` | 78.604 / 74.907 | +3.697 | **+3.6899** | `[+2.9631, +4.4725]` | **WIN** *(DCT4@64 vs Raw4: `+11.423 pp`)* |
| **LOCO Logic** *(5)* | `H2@256k: B+ vs top-INT8` | 28.521 / 26.041 | +2.481 | **+2.5025** | `[+1.4271, +3.5729]` | **WIN** *(DCT4@64 vs B+: `−1.215 pp` INCONC)* |
| **AD 2 `public`** *(8)* | `H1: B+ full vs top-FP16` | 42.915 / 42.939 | −0.024 | −0.0248 | `[-0.0509, -0.0004]` | **EQUIVALENT** |
| **AD 2 `public`** *(8)* | `H2@256k: B+ vs top-INT8` | 42.502 / 45.032 | **−2.531** | **−2.5032** | `[-3.1168, -1.9049]` | **LOSS** *(shift `+0.0275 pp`; nhưng AP `25.19% vs 22.58%`)* |
| **AD 2 `public`** *(8)* | `Fidelity@256k: B+ vs FP16` | 42.502 / 42.939 | −0.437 | −0.4275 | `[-0.5574, -0.3001]` | **INCONCLUSIVE** |
| **AD 2 `public`** *(8)* | `H4@64k: DCT4 vs Raw4` | 39.046 / 36.361 | +2.685 | **+2.6694** | `[+1.7783, +3.5854]` | **WIN** |
| **AD 2 `public`** *(8)* | `H4@64k: DCT4 vs B+ INT8` | 39.046 / 37.186 | +1.860 | **+1.8603** | `[+1.1329, +2.5849]` | **WIN** |
| **BTAD** *(3, mô tả)* | `H2@256k: B+ vs top-INT8` | 65.206 / 65.537 | **−0.331** | *(no boot)* | — | **Mô tả** *(AP `73.118% vs 68.585%` [`+4.53 pp`]; lớp `02` `top` mất `−7.29 pp` AP)* |

- **Điểm nổi bật theo từng lớp trên Blind:**
  - **MPDD (`6/6` WIN ở `@256k`):** `connector` (`+9.55 pp` AUPRO / `+16.25 pp` AP), `bracket_white` (`+9.10 / +9.23`), `metal_plate` (`+5.31 / +4.06`), `bracket_brown` (`+4.46 / +6.61`), `bracket_black` (`+4.12 / +9.43`), `tubes` (`+0.90 / +1.29`).
  - **MVTec LOCO (`3/5` thắng lớn, `2/5` xấp xỉ):** `juice_bottle` (`+8.86 / +10.80`), `breakfast_box` (`+2.01 / +5.52`), `pushpins` (`+1.86 / +1.51`), `screw_bag` (`−0.30 / +0.09`), `splicing_connectors` (`−0.84 / +1.48`).
  - **MVTec AD 2 `test_public`:** `B+@256k` hơn `top@256k` ở `fruit_jelly` (`+4.43` AUPRO / `+18.88` AP) và `vial` (`+1.21 / +2.81`), nhưng thua AUPRO ở 6 lớp còn lại (`walnuts −7.87`, `fabric −5.97`, `wallplugs −4.79`, `sheet_metal −3.09`, `can −2.18`, `rice −1.99`).

### 3.6. Stage 5 — Giải mã Cơ chế Đảo chiều MVTec AD 2 & QR Ablation

*(Nguồn: [`posthoc_ad2_mechanism.csv`](../results/posthoc_ad2_mechanism.csv), [`posthoc_ad2_pr_bins.csv`](../results/posthoc_ad2_pr_bins.csv), [`posthoc_qr_ablation.csv`](../results/posthoc_qr_ablation.csv), [`posthoc_fidelity_bootstrap_256k.json`](../results/posthoc_fidelity_bootstrap_256k.json))*

1. **Đối chứng FP32 cùng hạng (`scale = fused`):**
   - `fp32_s0_full`: AUPRO **`42.939%`**, Pixel AP **`24.960%`**, IntPixRec@5 **`46.34%`**, Recall@5%FPR **`57.47%`**.
   - `fp32_sT_top256`: AUPRO **`45.035%`**, Pixel AP **`22.580%`** — khớp gần như tuyệt đối với `real_top_int8_256k` (`45.032% / 22.582%`).
   - `fp32_sM_minor256`: AUPRO **`42.524%`**, Pixel AP **`25.215%`** — khớp sát với `real_adaptive_int8_256k` (`42.502% / 25.189%`).
   $\Rightarrow$ Hiệu ứng đảo chiều trên AD 2 đến từ **bản chất phép cắt hạng `top`**, không phải sai số lượng tử INT8 hay QR.
2. **Phân rã theo kích thước vùng (`fp32_sT_top256 − fp32_s0_full`, trung bình 8 lớp):**
   - Tổng $\Delta\text{AUPRO@0.05} = +2.0960\text{ pp}$ = vùng nhỏ `<0.2%`: **`+2.0777 pp` (`99.13%` tổng tăng)** + vùng vừa `0.2–1%`: **`+0.0213 pp` (`1.02%`)** + vùng lớn `>=1%`: **`−0.0030 pp` (`−0.14%`)**.
3. **Phân rã Precision–Recall 10 bin (`fp32_sT_top256 − fp32_s0_full`):**
   - Mean $\Delta\text{AP}$ trên cả 8 lớp = **`−2.3792 pp`**, tập trung nặng nhất ở `fruit_jelly` (`−16.695 pp`), `vial` (`−2.564 pp`), `sheet_metal` (`−1.231 pp`), `fabric` (`−0.807 pp`); ngay khi **loại trừ `fruit_jelly`**, 7 lớp còn lại vẫn giảm trung bình **`−0.3341 pp`**.
   - Theo 10 bin recall (`b0..b9`), tổn thất tập trung ở nửa đầu recall (`b0..b5`: `−0.465, −0.472, −0.415, −0.373, −0.327, −0.239`). Trên 8 lớp, `sT_top256` hạ tỷ lệ tín hiệu foreground/background trung bình $\Delta_{\text{top}}$ (`dt_fg_bg_ratio = 2.244`) thấp hơn phần bù `minor` (`dm_fg_bg_ratio = 2.631`) và gốc `s0` (`2.898`).
4. **QR Ablation (24 cấu hình trên AD 2):** Bật `use_qr=True` đưa `orthonorm_err_max` về **`0.0000`** (từ `0.134–0.262` ở INT8 và `0.606–2.205` ở INT4), nhưng `AUPRO@0.05` của INT8 thay đổi **$\le 0.01\text{ pp}$** (`42.504% -> 42.502%` @256k), còn `raw-INT4 @64k` giảm nhẹ **`36.901% -> 36.361%`**.

### 3.7. Stage 6 — Hình học `v3`, Rò rỉ Phổ & Bảng Bổ sung Từ CSV

*(Nguồn: [`stage6_v3_geometry/`](../results/stage6_v3_geometry/stage6_main_table_rotation.csv) — 9 file CSV/JSON)*

- **Parity & Đồng nhất thức:** [`stage6_parity_check.json`](../results/stage6_v3_geometry/stage6_parity_check.json) kiểm đủ `54` cặp (`byte_mismatches = 0`, `max_aupro_diff_pp = 0.0`). Sai số đồng nhất thức rò rỉ phổ có dấu 3 thành phần (`build_identity_residual`) tối đa là **`7.064e-09`** trên 594 dòng; tương quan giữa `build_pred_delta` và `test_normal_mean_delta` đạt **`r = 0.9943–0.9995`** trên mọi cấu hình INT4.
- **Xoay trực giao 2×2 & Đối chứng Haar (`stage6_main_table_rotation.csv`, `stage6_bootstrap_verdicts.json`):**
  - `@full` (`156.1 KiB`): `int4_raw` `82.729%` (`Peak/L2 = 0.9548`) vs `int4_dct_left` **`83.69%`** (`0.1690`) vs `int4_dct_right` `83.49%` (`0.2313`) vs `int4_dct_2d` **`83.659%`** (`0.1695`) vs `int4_haar_left` **`83.69%`** (`0.1683`). Bootstrap `dct_2d` vs `dct_left`: `−0.026 pp [-0.117, +0.066]` (**EQUIV**); `dct_2d` vs `haar_left`: `−0.024 pp [-0.117, +0.070]` (**EQUIV**).
  - `@64k` (`64.0 KiB`): `int4_raw` **`77.248%`** $\rightarrow$ `dct_right` **`79.84%`** $\rightarrow$ `dct_left` **`82.62%`** (`+5.366 pp` vs raw, **WIN**) $\rightarrow$ `dct_2d` **`82.690%`** (`+5.434 pp` vs raw, **WIN**) $\leftrightarrow$ `haar_left` **`82.68%`**. Bootstrap `dct_2d` vs `dct_left`: `+0.068 pp [-0.153, +0.294]` (**EQUIV**); `dct_2d` vs `haar_left`: `+0.009 pp [-0.180, +0.200]` (**EQUIV**); `dct_left` vs `haar_left`: `−0.059 pp [-0.257, +0.137]` (**EQUIV**).

#### Bảng 3.7A — So sánh `top` vs `minor` ở `INT4 Full-Rank` ([`stage6_m1_top_vs_minor_int4_full.csv`](../results/stage6_v3_geometry/stage6_m1_top_vs_minor_int4_full.csv))

| Phía (`side`) | Arm | Raw KiB (Eq) | RMS / Max $\sin\theta$ | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Equal-Macro** | Dev AP | Paired MAE vs FP32 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `minor` | `fp32_full` | 1219.38 | 0.0000 / 0.0000 | 81.832% | 86.304% | **84.068%** | 56.022% | 0.0000 |
| `minor` | `int4_raw` | 156.12 | 0.1730 / 0.4734 | 80.960% | 84.497% | **82.729%** | 54.613% | 0.7299 |
| `minor` | **`int4_dct_2d`** | **156.12** | 0.1185 / 0.1983 | 81.599% | 85.719% | **83.659%** | 55.724% | 0.2900 |
| `top` | `fp32_full` | 3400.62 | 0.0000 / 0.0000 | 81.832% | 86.304% | **84.068%** | 56.022% | 0.0000 |
| `top` | `int4_raw` | 430.19 | 0.0779 / 0.2610 | 80.321% | 84.541% | **82.431%** | 54.647% | 0.8406 |
| `top` | `int4_dct_2d` | **430.19** | 0.0711 / 0.1925 | 81.644% | 85.641% | **83.642%** | 55.729% | 0.2939 |

> **Ý nghĩa:** 2D-DCT cứu lượng tử 4-bit trên **cả phía `top`** (`82.431% -> 83.642%`), trong khi phía `minor` đạt điểm gần sát (`83.659%`) nhưng chỉ tốn **`156.12 KiB`** (tiết kiệm **`2.76×`** dung lượng so với `top-DCT` `430.19 KiB`). Sai số đối ngẫu FP32 tối đa trên 27 lớp chỉ **`3.76e-06`**.

#### Bảng 3.7B — AUPRO FP32 tại hạng của từng cấu hình INT8 theo ngân sách tham chiếu ([`stage6_m2_truncation_fp32_per_cat.csv`](../results/stage6_v3_geometry/stage6_m2_truncation_fp32_per_cat.csv))

| Ngân sách tham chiếu (Mean Cols `392/784` khớp `0/27` lệch vs INT8) | `fp32_sM_minor` AUPRO@5 (AP) | `fp32_sT_top` AUPRO@5 (AP) | $\Delta$ `minor − top` (pp) | So sánh với bản `INT8` thật (`stage1_h1_h2.csv`) |
| :--- | :---: | :---: | :---: | :--- |
| **`full`** (`189.1 / 214.3` minor) | **84.068%** (`56.022%`) | — | `0.000` | `B+ INT8`: `84.064%` (`−0.004 pp`) |
| **`256k` ref** (`M: 163.1/166.4`, `T: 167.0/167.0`) | **83.935%** (`56.086%`) | **83.111%** (`52.962%`) | **+0.824 pp** | `B+ INT8`: `83.933%` vs `top INT8`: `83.110%` (`+0.822 pp`) |
| **`128k` ref** (`M & T: 82.0/82.0`) | **83.354%** (`56.572%`) | **81.361%** (`50.491%`) | **+1.993 pp** | `B+ INT8`: `83.348%` vs `top INT8`: `81.360%` (`+1.987 pp`) |
| **`64k` ref** (`M & T: 40.0/40.0`) | **81.602%** (`56.027%`) | **77.753%** (`44.998%`) | **+3.850 pp** | `B+ INT8`: `81.586%` vs `top INT8`: `77.749%` (`+3.837 pp`) |

> **Ý nghĩa:** Lợi thế của `minor` trên Dev-27 **tái hiện đầy đủ ngay khi loại bỏ hoàn toàn lượng tử hóa (chạy FP32)** và giữ nguyên cách phân bổ hạng của từng cấu hình INT8. *(Ghi chú: ở `@256k`, số cột của `minor` và `top` không hoàn toàn bằng nhau do một số lớp đã bão hòa đủ hạng `minor` dưới trần 256 KiB).*

---

## 4. Sổ Đối soát Sai lệch & Trạng thái Xử lý (Discrepancy Ledger)

| Mức độ | Đối tượng | Sai lệch phát hiện lúc kiểm toán | Bằng chứng thực tế | Trạng thái xử lý hậu kiểm toán |
| :---: | :--- | :--- | :--- | :--- |
| **Critical** *(nếu overclaim)* | Tách số liệu `CSV` vs `Boot Mean Δ` | Một số chỗ trong `TONG_KET` & `README` trộn `Δ CSV` với `Boot Mean Δ`. | `metrics.py` & `stage1_bootstrap_verdicts_v2_fixed.json` | **Đã vá:** Tách rõ `Δ CSV` / `Boot Mean Δ` / `95% CI` trong `TONG_KET` & `README`. |
| **Critical** *(nếu overclaim)* | Phạm vi `H4` (`v3` vs `FP16`) & `H2` trên Blind | Không được diễn giải `−0.5006 pp` thành `EQUIV` hoặc gọi `H2` thắng phổ quát khi AD 2 `LOSS` và BTAD là 3 lớp mô tả. | `stage1_bootstrap_verdicts_v2_fixed.json`, `stage4_blind_bootstrap_verdicts.json` | **Đã khóa red-lines:** Giữ `INCONCLUSIVE` cho `v3 vs FP16` và đặt AD 2 cạnh MPDD/LOCO. |
| **Moderate** | Metadata backbone trong `stage4_lock_manifest.json` | Trường `"backbone"` ghi `"vit_base_patch14_dinov2.lvd142m"`, còn `features.py` nạp `vit_base_patch14_reg4_dinov2.lvd142m`. | `features.py` (SHA-256 `ef78573275...` bất biến từ Stage 0 $\rightarrow$ HEAD) | **Đã đính chính metadata** rõ ràng trong `TONG_KET` (giữ nguyên JSON lock lịch sử). |
| **Moderate** | `01_reports/` trên Drive vs `README.md` | Drive `01_reports/` trước đó mới có 4 file (`STAGE1`–`POSTHOC`), thiếu 2 báo cáo tổng hợp tiếng Việt. | Drive folder `1svsnyUAZqDzhbkVUpBXIwQeeoF2ctEGD` | **Đã đồng bộ:** Upload `TONG_KET_SC203_BPLUS_FINAL.md`, `BAO_CAO_DE_HIEU_SC203.md` & bản báo cáo kiểm toán này lên Drive `01_reports/`. |
| **Moderate** | `06_code_bundles/` trên Drive vs `sc203_colab_bundle.zip` | Drive trước đó chỉ giữ `v5` (`220,830 B`, 45 file), còn local là `244,595 B` (47 file, thêm Stage 6). | `step1_sync_and_tree_audit.py` (`45/45` thành viên chung khớp SHA-256) | **Đã đồng bộ:** Upload `sc203_colab_bundle_v6_stage6.zip` (`244,595 B`) lên Drive `06_code_bundles/` và cập nhật `README.md`. |
| **Moderate** | `MANIFEST.csv` (dòng 21) | `stage1_v1_v2_fixed.csv` bị ghi nhầm `scope = "Dev MVTec AD (15)"`. | File thực tế có `81` dòng = **27 lớp** (`15 MVTec + 12 VisA`) | **Đã vá:** Sửa thành `Dev-27 (15 MVTec + 12 VisA)` (giữ nguyên SHA-256 `MANIFEST`). |
| **Moderate** | Thiếu 2 bảng Stage 6 trong docs & trộn `unw27` / `equal-macro` | `stage6_m1_top_vs_minor_int4_full.csv` và `stage6_m2_truncation_fp32_per_cat.csv` chưa lên report; % giảm byte dùng `unw27` lẫn trong bảng `equal-macro`. | `audit_summary.txt` | **Đã vá:** Bổ sung Bảng 3.7A/3.7B và ghi rõ song song `equal-macro` (`63.98%` / `90.82%`) với `unw27` (`64.10%` / `90.85%`) trong `TONG_KET`, `BAO_CAO_DE_HIEU` & `README`. |
| **Moderate** | `pytest` local `19/21` pass | 2 test trong `test_sc203_bplus.py` fail trên Windows local do thiếu `timm`. | `py -m pytest -v sc203_bplus/tests` | **Giữ nguyên ghi chú trung thực:** Ghi rõ điều kiện chạy đủ `21/21` trên Colab có `timm`. |
| **Cosmetic** | Sai số làm tròn `0.01 pp` trong `TONG_KET` & timestamp `stage3_l4_profile.csv` | `top_int8_full` `84.07%` (đúng `84.06%`), `adaptive_int8_full` MVTec `81.83%` (`81.82%`), `M5_blocks5to9_alpha0.0_ctx0` `84.58%` (`84.57%`); L4 profile mang timestamp `12-04T12:56Z`. | `step3_verify_anomalies.py` | **Đã vá** 3 số làm tròn trong `TONG_KET`; giữ timestamp L4 kèm chú thích khớp 100% `raw_kib`/`q_vram_kib`/`cols`. |

---

## 5. Tổng hợp Thảo luận & Phản biện Chéo với Codex (`sc203_final_model_drive_audit`)

Cuộc trao đổi hai lượt với Codex (`gpt-6.2-astra`) đạt đồng thuận hoàn toàn trên mọi phát hiện kiểm toán và chốt bộ ranh giới bảo vệ đồ án như sau:

1. **Điều chỉnh quan trọng sau phản biện vòng 1 $\rightarrow$ vòng 2:**
   - Ở vòng 1, Codex cảnh báo nghi vấn "ghép nhầm phép tổng hợp" giữa hiệu hai điểm macro và Δ bootstrap (`+1.1039 vs +1.0631 pp` trên Dev `@64k`; `−2.53 vs −2.503 pp` trên AD 2). Sau khi đối soát trực tiếp `metrics.py` và `stage4_blind_bootstrap_verdicts.json`, cả hai bên xác nhận **không có lỗi ghép sai** — chênh lệch là `shift` từ bootstrap resample ảnh + lưới quantile trên phiếm hàm phi tuyến AUPRO (`+0.0275 pp` trên AD 2). Đồng thời thống nhất giới hạn diễn giải: không quy 100% độ dịch này cho tính phi tuyến mà nêu rõ cả hai yếu tố (mẫu ảnh + lưới ngưỡng).
   - Codex cũng xác nhận hạ lỗi tên backbone trong `stage4_lock_manifest.json` xuống mức đính chính metadata sau khi kiểm chứng SHA-256 bất biến của `features.py`, và đề xuất đặt tên chuẩn cho bảng FP32 Stage 6 là *"AUPRO FP32 tại hạng của từng cấu hình INT8 theo ngân sách tham chiếu"* thay vì nói khái quát *"H2 thuần do hình học"*.
2. **Ba Red-Lines Tuyệt đối (Không tuyên bố vượt chứng cứ):**
   - **Không tuyên bố bộ chọn `adaptive` tự chứng minh giá trị tăng thêm so với `always-minor`:** Trên `152/152` cặp `(lớp × thang)` quan sát, bộ chọn luôn chọn `minor`; kết quả chứng minh ưu thế của biểu diễn `minor` trên phổ DINOv2 phẳng, chưa chứng minh phần chọn `top` khi $k_{\text{top}} < D/2$.
   - **Không tuyên bố `2D-DCT` là phép xoay tối ưu duy nhất:** Stage 6 chứng minh xoay trái $C_D$ (`dct_left`) và ma trận trực giao ngẫu nhiên `haar_left` đạt hiệu năng tương đương `2D-DCT` ở `INT4`.
   - **Không tuyên bố `v3` tương đương `FP16` full-rank hoặc `H2` thắng phổ quát:** Giữ nguyên `INCONCLUSIVE` cho `v3 vs FP16` full-rank (`[-0.5006, -0.3281]`) và `LOSS` cho `H2@256k` trên MVTec AD 2 `test_public` (`−2.503 pp` boot).
3. **Bộ Q&A Ngắn gọn cho Bảo vệ Đồ án (*Scientific Method*):**
   - *"Tại sao MVTec AD dùng center-crop còn 5 tập kia dùng full-frame?"* $\rightarrow$ So sánh ghép cặp *trong cùng tập* luôn công bằng vì mọi arm/head dùng chung đầu vào; so sánh *chéo tập* chịu ảnh hưởng của cả dữ liệu lẫn giao thức tiền xử lý, và bước nhảy `+20.55 pp` sau `5e811ba` là sửa lỗi đánh giá GT mask, không được quy công cho thuật toán `B+`.
   - *"AD 2 `LOSS` có bác bỏ H2 không?"* $\rightarrow$ Có bác bỏ mệnh đề *"B+ luôn thắng ở `@256 KiB` trên mọi phân phối"*, nhưng đối chứng FP32 cùng hạng + phân rã PR-bin + kết quả thắng trên Dev/MPDD/LOCO cho thấy trên AD 2 xảy ra *detector shift* ở phía `top` (`99.1%` mức tăng AUPRO của `top` đến từ vùng `<0.2%`, đổi lại mất `−2.38 pp` Pixel AP), còn `B+` bám sát hành vi detector gốc.
   - *"Tại sao 152/152 đều chọn minor?"* $\rightarrow$ Vì phổ trị riêng của DINOv2 ở $\tau = 0.99$ rất phẳng (`k_top` $\in [449, 638] / 768$), nên phần bù `minor` luôn gọn hơn; điều này khẳng định tính nhất quán thực nghiệm của giả thuyết phổ phẳng trên các lớp công nghiệp đã kiểm.

---

## 6. Trạng thái Đồng bộ & Đóng gói Cuối cùng (2026-12-06)

- [x] **Housekeeping local (`sc203_bplus/` & `README.md`):** Sửa `scope` của `stage1_v1_v2_fixed.csv` trong `MANIFEST.csv` (`15` $\rightarrow$ `27`), bổ sung Bảng 3.7A & 3.7B vào `TONG_KET_SC203_BPLUS_FINAL.md`, chỉnh `3` số làm tròn `0.01 pp`, tách rõ `Δ CSV / Boot Mean Δ / 95% CI` và chuẩn hóa `equal-macro` (`63.98%` / `90.82%`) song hành cùng `unw27` (`64.10%` / `90.85%`).
- [x] **Đồng bộ Drive (`01_reports/` & `06_code_bundles/`):** Upload `TONG_KET_SC203_BPLUS_FINAL.md`, `BAO_CAO_DE_HIEU_SC203.md`, `AUDIT_REPORT_SC203_FINAL_MODEL.md` lên `01_reports/` và upload `sc203_colab_bundle_v6_stage6.zip` (`244,595 B`, 47 file — khớp bit-đối-bit `sc203_colab_bundle.zip`) lên `06_code_bundles/`.
- [ ] **Kiểm chứng test full (nếu mở lại môi trường Colab có `timm`):** Chạy `pytest -v sc203_bplus/tests` để ghi nhận `21/21` pass trên GPU/Colab (local Windows không có `timm` pass `19/21`).
