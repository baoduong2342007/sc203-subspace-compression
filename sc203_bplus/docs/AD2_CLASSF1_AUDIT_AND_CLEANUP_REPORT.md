# Báo cáo Kiểm toán `ClassF1` MVTec AD 2 & Đồng bộ Tài liệu Công khai (`SC203 v3`)

> **Ngày hoàn tất:** 2026-12-10 · **Đồng thẩm định:** Antigravity × Codex (`gpt-6.2-astra`, phiên `sc203_final_report_review`)  
> **Script kiểm toán:** [`sc203_bplus/runners/audit_ad2_public_classf1.py`](../runners/audit_ad2_public_classf1.py)  
> **Artifact kết quả gốc:** [`ad2_public_classf1_audit.json`](../results/stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/ad2_public_classf1_audit.json) (`15,014 B`, `SHA-256 = 7c93dc32fb1ff81c8adf58b3aeb8cd8ee08bccdc5e483f329ba7bb50b6ccab82`, đã đăng ký trong [`MANIFEST.csv`](../results/stage8_paper_closure/MANIFEST.csv) — **53/53 artifact**).

---

## 1. Bối cảnh & Mục tiêu Kiểm toán

Trên bảng xếp hạng chính thức MVTec AD 2 (`www.benchmark.mvtec.com`), hai bài nộp của dự án (`SC203-BPlus-256KiB` và `SC203_S2_64`) đều ghi nhận `ClassF1 ≈ 77.9–78.0%`, trong đó `7/8` lớp trên `test_private_mixed` có `Δ ClassF1 = 0.00 pp` kể cả ở những lớp có `AU-PRO@0.05` và `SegF1` rất thấp (ví dụ `wallplugs`: `AU-PRO = 2.10%`, `SegF1 = 0.25%`, nhưng `ClassF1 = 73.91%`).

Do cả hai bài nộp đều tạo mặt nạ nhị phân bằng ngưỡng phân vị **pixel** `99.5%` trên `validation/good` (`up >= val_thr_995` sau khi nội suy bilinear về kích thước gốc `(orig_h, orig_w)`), trong khi quy tắc đánh giá ảnh của MVTec AD 2 gắn nhãn bất thường nếu mặt nạ có ≥ 1 pixel dương, kiểm toán này chạy trực tiếp trên tập có nhãn **`MVTec AD 2 test_public`** (`8` lớp, `379` ảnh bình thường + `705` ảnh bất thường = `1,084` ảnh) để đo:
1. Tỷ lệ ảnh bình thường bị gắn cờ nhầm (`good_flagged_rate`), `TP / FP / TN / FN`.
2. So sánh `ClassF1` thực tế với bộ phân loại tầm thường gắn cờ toàn bộ ảnh (*flag-everything baseline*).
3. `SegF1` thực tế ở độ phân giải gốc (`native`) và đối chiếu khớp ngưỡng `val_thr_995` với các artifact đã khóa.

---

## 2. Kết quả Kiểm toán Thực nghiệm (`MVTec AD 2 test_public`, 8 lớp)

### 2.1. Tổng hợp Macro & Gộp ảnh

| Arm (tái dựng trên Colab) | Ảnh bình thường bị gắn cờ *(gộp ảnh)* | Tỷ lệ gắn cờ ảnh normal *(macro 8 lớp)* | Ảnh lỗi bị gắn cờ | `ClassF1` *(macro 8 lớp)* | `Flag-All F1` *(macro 8 lớp)* | `Δ vs Flag-All` | `SegF1` native *(macro 8 lớp)* | `max \|Δ val_thr_995\|` vs ref |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`B+@256k`** (`adaptive_int8_256k`) | **`379 / 379` (`100.00%`)** | **100.00%** | `705 / 705` (`100%`) | **79.42%** | 79.42% | **`0.00 pp`** | 17.97% | `1.02 × 10⁻³` |
| **`S2@64k`** (`S2_gptq_int4_64k`) | **`376 / 379` (`99.21%`)** | **98.13%** | `705 / 705` (`100%`) | **79.65%** | 79.42% | **`+0.23 pp`** | 18.11% | `3.70 × 10⁻³` |

### 2.2. Chi tiết từng lớp (`B+@256k` và `S2@64k`)

| Lớp (`n_good / n_bad`) | Arm | `TN / n_good` | Normal flagged | `ClassF1` | `Flag-All F1` | `Δ vs Flag-All` | `SegF1` native | `\|Δ val_thr_995\|` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `can` (`72 / 90`) | `B+@256k` / `S2@64k` | `0/72` · `0/72` | `100.0%` · `100.0%` | `71.43%` · `71.43%` | `71.43%` | `0.00` · `0.00` | `0.06%` · `0.04%` | `1.5e-4` · `3.0e-4` |
| `fabric` (`66 / 90`) | `B+@256k` / `S2@64k` | `0/66` · `0/66` | `100.0%` · `100.0%` | `73.17%` · `73.17%` | `73.17%` | `0.00` · `0.00` | `15.35%` · `14.23%` | `1.8e-4` · `1.7e-4` |
| `fruit_jelly` (`20 / 60`) | `B+@256k` / `S2@64k` | `0/20` · **`3/20`** | `100.0%` · **`85.0%`** | `85.71%` · **`87.59%`** | `85.71%` | `0.00` · **`+1.88`** | `45.80%` · `51.62%` | `1.0e-4` · `3.7e-3` |
| `rice` (`42 / 90`) | `B+@256k` / `S2@64k` | `0/42` · `0/42` | `100.0%` · `100.0%` | `81.08%` · `81.08%` | `81.08%` | `0.00` · `0.00` | `9.91%` · `7.71%` | `2.9e-4` · `1.5e-4` |
| `sheet_metal` (`24 / 90`) | `B+@256k` / `S2@64k` | `0/24` · `0/24` | `100.0%` · `100.0%` | `88.24%` · `88.24%` | `88.24%` | `0.00` · `0.00` | `6.83%` · `6.33%` | `2.6e-4` · `3.5e-4` |
| `vial` (`35 / 105`) | `B+@256k` / `S2@64k` | `0/35` · `0/35` | `100.0%` · `100.0%` | `85.71%` · `85.71%` | `85.71%` | `0.00` · `0.00` | `35.05%` · `35.01%` | `1.0e-3` · `1.4e-3` |
| `wallplugs` (`60 / 90`) | `B+@256k` / `S2@64k` | `0/60` · `0/60` | `100.0%` · `100.0%` | `75.00%` · `75.00%` | `75.00%` | `0.00` · `0.00` | `0.57%` · `0.52%` | `3.2e-4` · `1.6e-3` |
| `walnuts` (`60 / 90`) | `B+@256k` / `S2@64k` | `0/60` · `0/60` | `100.0%` · `100.0%` | `75.00%` · `75.00%` | `75.00%` | `0.00` · `0.00` | `30.16%` · `29.40%` | `2.0e-4` · `1.2e-4` |

---

## 3. Ranh giới Bằng chứng Bắt buộc Ghi rõ

1. **Giới hạn Public vs Private:** Kết luận gắn cờ gần toàn bộ ảnh (`379/379` ở `B+@256k` và `376/379` ở `S2@64k`) được đo **trực tiếp trên `test_public`** (có nhãn thật). Quan sát này **nhất quán với** việc hai bài nộp `test_private` / `test_private_mixed` có `ClassF1` gần giống hệt nhau (`77.9–78.0%`, `7/8` lớp chênh `0.00 pp` trên `test_private_mixed`), nhưng tỷ lệ FP thực sự trên `test_private` vẫn không quan sát được do nhãn ẩn.
2. **Đối chiếu `bank_sha256` & `val_thr_995`:** Cả `8/8` bank `S2@64k` tái dựng trong lượt kiểm toán này đều khớp kích thước `65,503 B` và có `|Δ val_thr_995|` nằm trong khoảng `1.18 × 10⁻⁴ – 3.70 × 10⁻³` so với manifest gốc (`ad2_private_s2_submission_manifest.json`), nhưng **`0/8` bank trùng byte-for-byte `SHA-256`** (khác biệt số học trong trích xuất đặc trưng, tính PCA hoặc làm tròn INT4 giữa các phiên chạy là các nguyên nhân khả dĩ; JSON kiểm toán không cô lập nguyên nhân cụ thể). Do đó kết luận flag-all áp dụng trực tiếp cho **các bank tái dựng trên `test_public`**.
3. **Không ảnh hưởng tới `AU-PRO@0.05` và `Pixel AP`:** `AU-PRO@0.05`, `Pixel AP` và `I-AUROC` là các chỉ số không phụ thuộc ngưỡng (*threshold-free*), chấm trực tiếp trên bản đồ điểm liên tục; chỉ `ClassF1` và `SegF1` phụ thuộc vào ngưỡng nhị phân hóa `val_thr_995`.

---

## 4. Đoạn Tiếng Anh Đề xuất cho Bản thảo Bài báo (`rev-2`)

*(Đoạn dưới đây đã được đồng rà soát cùng Codex để đưa thẳng vào mục đánh giá MVTec AD 2 / Threats to Validity của bản thảo):*

> On the labeled MVTec AD 2 public test split, the reconstructed B+ (256 KiB) and S2 (64 KiB) detectors flagged all 705 anomalous images and 379/379 and 376/379 normal images, respectively. Their category-macro image-level F1 scores were 79.42% and 79.65%, compared with 79.42% for a classifier that flags every image. This public result is consistent with the similar ClassF1 scores of the two private submissions, although their private false-positive rates remain unknown. We therefore report AU-PRO@0.05 and pixel-level SegF1 as our MVTec AD 2 performance measures.

---

## 5. Danh mục Đồng bộ Tài liệu Công khai trong Repo

Để bảo đảm toàn bộ kho mã nguồn công khai (được liên kết từ leaderboard MVTec AD 2) nhất quán tuyệt đối với bản thảo `rev-2` của bài báo 1-backbone:

| Tệp đã cập nhật | Nội dung đồng bộ chính |
| :--- | :--- |
| [`README.md`](../../README.md) | Gỡ thứ hạng leaderboard `#523 / #542 / #280`, bổ sung chú thích kiểm toán `ClassF1` với mẫu số rõ ràng (`379/379` và `376/379`), tách rõ `sc203_v3_v4_experiments/` là nhánh mở rộng đa backbone (chỉ Dev-27, tách biệt khỏi bài báo chính), cập nhật tổng artifact Stage 8 lên `53`. |
| [`sc203_bplus/README.md`](../README.md) | Cập nhật mô tả codec khóa `S2` thành `Left-DCT + Leakage-aware GPTQ Packed INT4 + QR`, thêm liên kết tới `audit_ad2_public_classf1.py` và báo cáo này, cập nhật `53` artifact. |
| [`sc203_bplus/docs/STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md) | Thay các cột thứ hạng leaderboard bằng điểm thực `AU-PRO / SegF1 / ClassF1*`, gỡ tuyên bố bảo toàn `ClassF1` / hạng `#280`, ghi rõ kết quả kiểm toán `test_public` và ranh giới public vs private, cập nhật `53/53` artifact. |
| [`sc203_v3_v4_experiments/README.md`](../../sc203_v3_v4_experiments/README.md), [`RESULTS_FINAL_OPTIMIZED.md`](../../sc203_v3_v4_experiments/RESULTS_FINAL_OPTIMIZED.md), [`ITERATION_LOG.md`](../../sc203_v3_v4_experiments/ITERATION_LOG.md) | Gắn nhãn rõ *Dev-27 Exploratory / Internal Lab Log* (đa backbone, `w55` chọn trên Dev-27, chưa có external holdout); gỡ `"SOTA / CHAMPION / Winning Architecture"`; chuẩn hóa các nhãn verdict theo biên `±0.50 pp` (`EQUIV` / `INCONCLUSIVE`). |
| [`.gitignore`](../../.gitignore) | Bỏ qua thư mục backup cục bộ `part1_v3_cleanup/` để giữ repo công khai gọn sạch. |

## 6. Kiểm chứng Toàn vẹn Sau Cập nhật

- **Stage 0–6 SHA-256 (`sc203_bplus/results/MANIFEST.csv`):** `43/43 MATCH` (gồm `stage4_ad2_private_leaderboard_bplus_256k.json`).
- **Stage 7 SHA-256 (`sc203_bplus/results/stage7_v3_optim/MANIFEST.csv`):** `15/15 MATCH` (kèm khóa kép `stage7_lock_v2_manifest.json`).
- **Stage 8+8B+8C+AD2 SHA-256 (`sc203_bplus/results/stage8_paper_closure/MANIFEST.csv`):** `53/53 MATCH` (gồm `ad2_public_classf1_audit.json`).
- **Kiểm toàn vẹn hợp nhất (`py sc203_bplus/verify_repo_integrity.py`):** `111/111` artifact duy nhất, `12/12` khóa Stage 4, đối chiếu số liệu & `0` link hỏng (`PASS`).
- **Runner self-test (`audit_ad2_public_classf1.py --self-test`):** `PASS` (xác minh import lõi + `8/8` mốc tham chiếu `B+` & `S2` + công thức `ClassF1/FlagAll/SegF1`).
- **Unit tests Stage 6–8C:** `52/52 PASS`.
