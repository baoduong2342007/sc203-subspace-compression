# SC203 Model Registry & 3-Tier Provenance Map

> **Single Source of Truth:** Đồng bộ máy-đọc tại [`sc203_bplus/model_registry.json`](sc203_bplus/model_registry.json) và CLI tra cứu/kiểm toán [`sc203_bplus/model_registry.py`](sc203_bplus/model_registry.py). Tài liệu này là bản chuẩn đồng bộ cả trên repo GitHub và thư mục gốc Google Drive `SC203_FINAL_MODEL`.

---

## 0. Đọc trong 30 giây (Executive Quick-Check)

- **Chỉ cần nhớ đúng 2 mô hình `[CORE]` đề xuất chính thức cho bài báo 1-backbone DINOv2-B/14:**
  1. **`SC203-INT4`** *(tên mã cũ: `S2`, `S2_gptq_int4`, `SC203_S2_64` — `≤ 64–156 KiB`)*: `Left-DCT + Leakage-aware GPTQ Packed INT4 + QR`, bản khóa `lock_v2` Stage 7/8 và bài nộp chính thức MVTec AD 2 Private `SC203_S2_64`.
  2. **`SC203-INT8`** *(tên mã cũ: `SC203 B+`, `B+`, `B0`, `SC203-BPlus-256KiB` — `≤ 256 KiB`)*: `Adaptive Complement Duality INT8 + QR`, chuẩn khóa Stage 4 (`12/12` file lõi SHA-256) và bài nộp `SC203-BPlus-256KiB`.
- **Những nhóm TUYỆT ĐỐI KHÔNG được trộn vào claim chính 1-backbone hoặc trích dẫn như SOTA chuẩn gốc:**
  - **`Tầng 3C [RED-FLAG / DO-NOT-CITE]`** (`Dinomaly`, `INP-Former`, `RD4AD`, `SuperSimpleNet`, `RAD-DINOv3` trong `legacy_handoff/test/sota-competitors-benchmark/`): chạy cắt ngân sách / lỗi sụp cấu hình (vd. `SuperSimpleNet` sụp `mvtec/screw = 46.34%` I-AUROC).
  - **`Tầng 2A [TEAM-SEPARATE]`** (`SC203-TriHybrid`: chuỗi `V4 → V14`, `MikaelVo639`): ghép 3 backbone (`DINOv2 + DINOv3 + WRN50`, ~309 MiB encoder), tinh chỉnh trên Dev-27, **chưa chạy holdout ngoài**.
  - **`Tầng 1C [MECHANISM]`** (`SC203-INT4-DPLO`, `SC203-INT4-Proj`, `SC203-INT4-CDSur`): `MECHANISM_ONLY` Stage 9, không thay thế `SC203-INT4 (S2)` và chưa mở holdout.

### Quy ước Nhãn Trạng thái (Status Badges)

- **`[CORE]` (Xanh — Đề xuất chính bài báo):** Mô hình 1-backbone đề xuất chính thức, đã qua kiểm toán đa vòng & khóa SHA-256.
- **`[ABLATION]` (Vàng — Nội bộ bài báo):** Tiền thân hoặc nhánh ablation nội bộ, chỉ dùng để chứng minh từng thành phần thiết kế.
- **`[MECHANISM]` (Vàng — Cơ chế Stage 9):** Chạy kiểm chứng cơ chế hậu QR (Stage 9); `MECHANISM_ONLY`, không thay thế mô hình `CORE`.
- **`[TEAM-SEPARATE]` (Cam — Nhánh phụ / Tiền nhiệm nhóm):** Mô hình của đồng đội hoặc thế hệ cũ trong dự án SC203, **tách khỏi bài báo chính 1-backbone**.
- **`[EXT-FAIR]` (Xanh dương — Đối thủ ngoài cùng đặc trưng):** Re-implementation chuẩn công thức trên cùng đặc trưng DINOv2; **dùng được trong Bảng 8 chính**, bắt buộc ghi chú đúng giả định triển khai.
- **`[EXT-REF-ONLY]` (Tím — Tham chiếu hệ thống khác hệ):** Chạy từ code thượng nguồn nhưng **khác backbone/độ phân giải**; chỉ dùng làm bảng tham chiếu bối cảnh, không tuyên bố thắng nhờ nén.
- **`[RED-FLAG / DO-NOT-CITE]` (Đỏ — CẢNH BÁO KHÔNG CHUẨN GỐC):** Chạy cắt ngân sách huấn luyện / có lỗi sụp cấu hình; **TUYỆT ĐỐI KHÔNG dùng để claim trong bài báo chính**.

---

## 1. Sơ đồ Phân tầng 3 Lớp & Cảnh báo (Repo ↔ Google Drive)

```mermaid
flowchart TD
    Root["SC203 Repo & Google Drive SC203_FINAL_MODEL"] --> Reg["MODEL_REGISTRY.md + sc203_bplus/model_registry.json"]

    Root --> T1["Tầng 1: Bài báo chính 1-backbone (Của bạn)"]
    Root --> T2["Tầng 2: Nhánh phụ & Tiền nhiệm Nhóm / Đồng đội"]
    Root --> T3["Tầng 3: Đối thủ & Baseline Ngoài (Của người ta)"]

    T1 --> T1A["1A [CORE]: SC203-INT4 (S2) & SC203-INT8 (B+)"]
    T1 --> T1B["1B [ABLATION]: SC203-INT4-RTN (v3/C0/C1), Raw, S1, A4/A5/A8"]
    T1 --> T1C["1C [MECHANISM]: SC203-INT4-DPLO (S3), Projected_S2 (Stage 9)"]

    T2 --> T2A["2A [TEAM-SEPARATE]: SC203-TriHybrid (V4-V14, MikaelVo639, Dev-27 only)"]
    T2 --> T2B["2B [TEAM-SEPARATE]: SC203-Companion-RTX5050 (PR #2, simble2k)"]
    T2 --> T2C["2C [TEAM-SEPARATE]: Gen 0-2 Legacy (Alloc v2, Hybrid HAC, Multiscale v1/v2)"]

    T3 --> T3A["3A [EXT-FAIR]: Equal-Feature DINOv2 (SubspaceAD-FP16, RP-PCA Tight, Mahal-LW, Coreset/PQ)"]
    T3 --> T3B["3B [EXT-REF-ONLY]: Upstream PatchCore (10 bản) & AnomalyDINO (Khác backbone/res)"]
    T3 --> T3C["3C [RED-FLAG / DO-NOT-CITE]: Dinomaly, INP-Former, RD4AD, SuperSimpleNet (legacy_handoff)"]
```

---

## 2. Tầng 1 — Bài báo chính 1-Backbone (`sc203_bplus/`)

| Tầng & Nhóm | Cờ Trạng thái | Tên Chuẩn (`Canonical Name`) | Mã thí nghiệm cũ (CSV / Code / Server) | Chủ sở hữu & Vị trí (Repo ↔ Drive) | Đánh giá Độ chuẩn Code & Cảnh báo Bắt buộc |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **1A** *(Đề xuất chính)* | **`[CORE]`** | **`SC203-INT4`** *(Flagship, ≤64–156 KiB)* | `S2`, `S2_gptq_int4`, `S2_gptq_int4_64k`, `S2_gptq4`, `S2_gptq`, `S2_64k`, `S2_128k`, `S2_full`, `H_lambda_1.0_S2`, `SC203_S2_64`, `SC203 S2 (GPTQ INT4)`, `minor_S2`, `adaptive_S2` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `09_stage7_v3_optim/`, `10_stage8_paper_closure/` | **Chuẩn khóa chính thức (`lock_v2: S2`).** Lưu ý độ nhạy số học 4-bit theo batch/GPU: `83.27%` (Stage 8 `bs=8`) vs `83.17%` (Stage 7 `bs=4`, `+0.096 pp`); MVTec AD 2 private chỉ đánh giá `AU-PRO@0.05` & `SegF1` (không dùng `ClassF1`). |
| **1A** *(Đề xuất chính)* | **`[CORE]`** | **`SC203-INT8`** *(High-fidelity, ≤256 KiB)* | `SC203 B+`, `B+`, `B0`, `Bplus_int8`, `Bplus_256k`, `Bplus_64k`, `Bplus_full`, `int8`, `adaptive_int8_*`, `SC203-BPlus-256KiB`, `SC203 B+ (INT8)` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `03_results/`, `05_submissions_mvtec_ad2/`, `10_stage8_paper_closure/` | **Chuẩn khóa Stage 4 (`12/12` file lõi SHA-256).** Ghi chú trung thực ngoại lệ MVTec AD 2 `test_public` (`H2@256`: detector-shift của `top@256` tăng AUPRO ở vùng `<0.2%` nhưng tụt Pixel AP). |
| **1B** *(Tiền thân)* | **`[ABLATION]`** | **`SC203-INT4-RTN`** *(2D-DCT)* | `SC203 v3`, `C0`, `C0_dct4`, `C0_2ddct_int4`, `dct2d_rtn_C0`, `int4_dct_2d`, `adaptive_int4_dct_*`, `SC203 v3 C0 (2D-DCT INT4)` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `03_results/`, `04_stage6_v3_geometry/`, `09_stage7_v3_optim/` | Bản 4-bit tiền nhiệm (2D-DCT + RTN, trước Left-DCT & GPTQ). Mốc chứng minh đóng góp xoay trái và tối ưu GPTQ (`S2 > C1 > C0`). |
| **1B** *(Tiền thân)* | **`[ABLATION]`** | **`SC203-INT4-LeftRTN`** *(Left-DCT)* | `C1`, `C1_left_dct_rtn`, `C1_dctL4`, `C1_rtn`, `H_lambda_0.0_C1`, `minor_C1`, `adaptive_C1`, `int4_dct_left`, `C1 left-DCT INT4` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `04_stage6_v3_geometry/`, `09_stage7_v3_optim/`, `10_stage8_paper_closure/` | Xoay trái Left-DCT + RTN INT4; bước đệm hình học trước GPTQ (`S2`). |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-INT4-Raw`** | `Raw4`, `int4_raw`, `raw_rtn`, `raw_gptq`, `minor_raw_rtn`, `Raw INT4 (minor)`, `adaptive_int4_raw_*` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `03_results/`, `04_stage6_v3_geometry/`, `10_stage8_paper_closure/` | Ablation 4-bit không xoay chứng minh vai trò dàn đều ngoại lai của phép xoay trực giao trái. |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-INT4-MSEClip`** | `S1`, `S1_clip4`, `S1_mse_clip`, `S1_diagH_clip`, `S1_plus_S2`, `H_lambda_0.5`, `dct2d_gptq`, `S1 clip INT4` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `09_stage7_v3_optim/`, `10_stage8_paper_closure/` | Tách biệt đóng góp của bước clip thang lượng tử so với lan truyền lỗi bù GPTQ đầy đủ (`S2`). |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-INT4-WeightedLW`** | `S2_weighted_minor_lw`, `lw_minor`, `lw_minor_64k`, `lw_minor_full`, `Eigen-weighted minor` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Biến thể A4 trọng số hóa phổ Ledoit–Wolf; tương đương AUPRO với `SC203-INT4 (S2)` trên Dev-27 @64k (`-0.082 pp` EQUIV). |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-INT4-Single784/392`** | `single_784_S2`, `single_392_S2`, `single_{392,784}_{Bplus,top_fp16,top_int8}`, `S2_784only`, `S2_392only` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | **Guardrail:** `single_784_S2` nhỉnh hơn dual-scale trên Dev-27 @64k (`83.71%` vs `83.27%`, class `p=0.294` INCONC) nhưng thua trên MPDD (`85.85% vs 87.47%`), LOCO (`40.00% vs 42.28%`) & KolektorSDD2 (`93.14% vs 94.62%`). |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-Top-INT4`** *(nhánh `SC203-Top-INT4-*`)* | `top_left_dct_{rtn,s1,s2}`, `top_S2*`, `Top + S2 (fair top)`, `top_int4_{dct,raw}*` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Áp dụng công bằng Left-DCT + S1/S2 lên phía `top` (`A5`). Thua `minor` trên DINOv2-B/14 @64k, nhưng trên WRN50 & CLIP ở 64k nhánh `top` thắng `minor`. |
| **1B** *(Ablation)* | **`[ABLATION]`** | **`SC203-S14`** *(nhánh `SC203-*-S14`)* | `s14_*`, `S/14 + S2`, `S/14 B+ (INT8)` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `03_results/`, `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Kiểm chứng co giãn sang backbone nhỏ `DINOv2-S/14-reg4` (`D=384`). |
| **1B** *(Controls)* | **`[ABLATION]`** | **`SC203-Internal-Controls`** | `B1`, `M0–M5`, `haar_left4`, `int4_dct_right`, `Bplus_strided`, `minor_fp32_same_rank`, `fp32_matched`, `S2_gamma_*`, `S2_order_*` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/`<br>Drive: `03_results/`, `04_stage6_v3_geometry/`, `10_stage8_paper_closure/` | Nhóm đối chứng nội bộ: no-QR (`B1`), `M0–M5`, Haar-left, oracle FP32 cùng hạng, strided, gamma/actorder/micro-controls. |
| **1C** *(Stage 9)* | **`[MECHANISM]`** | **`SC203-INT4-DPLO`** | `S3`, `S3_DPLO`, `S3_DPLO_GPTQ_sw2`, `DPLO_pm1_sw2`, `DPLO_RTN`, `DPLO_col_graddesc`, `minor_S3_DPLO` | **Truong Quang Bao Duong**<br>Repo: [`sc203_bplus/stage9_dplo.py`](sc203_bplus/stage9_dplo.py), [`sc203_bplus/runners/stage9_dplo_suite.py`](sc203_bplus/runners/stage9_dplo_suite.py), [`STAGE9_DPLO_REPORT.md`](sc203_bplus/docs/STAGE9_DPLO_REPORT.md)<br>Drive: `12_stage9_dplo/` | **`MECHANISM_ONLY` — KHÔNG thay thế `SC203-INT4 (S2)`** và chưa mở holdout `Stage 9E`. Chứng minh `S2` tiệm cận bão hòa lượng tử hóa (`16–128 KiB`). |
| **1C** *(Stage 9)* | **`[MECHANISM]`** | **`SC203-INT4-Proj`** | `Projected_S2` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/stage9_dplo.py`, `STAGE9_DPLO_REPORT.md`<br>Drive: `12_stage9_dplo/stage9b_pilot/` | **`MECHANISM_ONLY`** — 1-pass GPTQ trên $P_\perp \Sigma P_\perp$ (0 ms overhead); mới chạy Pilot8 (`+0.57 pp` @16k, `+0.50 pp` @32k). |
| **1C** *(Stage 9)* | **`[MECHANISM]`** | **`SC203-INT4-CDSur`** | `CD_Surrogate`, `minor_CD_Surrogate` | **Truong Quang Bao Duong**<br>Repo: `sc203_bplus/stage9_dplo.py`, `STAGE9_DPLO_REPORT.md`<br>Drive: `12_stage9_dplo/` | **`MECHANISM_ONLY`** — Đối chứng công bằng equal-compute coordinate descent (`CD_Surrogate`). |

---

## 3. Tầng 2 — Nhánh phụ & Tiền nhiệm Nhóm / Đồng đội

| Tầng & Nhóm | Cờ Trạng thái | Tên Chuẩn (`Canonical Name`) | Mã thí nghiệm cũ | Chủ sở hữu & Vị trí | Cảnh báo Phạm vi & Lưu ý Kiểm toán |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **2A** *(Mở rộng đồng đội)* | **`[TEAM-SEPARATE]`** | **`SC203-TriHybrid`** | `V14_final_w55_autohflip_256k`, `V14_final_*`, chuỗi `V4 → V13` | **Đồng đội (`MikaelVo639`)**<br>Repo: [`sc203_v3_v4_experiments/README.md`](sc203_v3_v4_experiments/README.md)<br>Drive: *(không nằm trong `SC203_FINAL_MODEL`)* | **CẢNH BÁO PHẠM VI:** Ghép 3 backbone (`DINOv2 + DINOv3 + WRN50`, ~309 MiB encoder), chỉnh siêu tham số trên `pilot10` & `w=0.55` trên Dev-27, **CHƯA chạy tập holdout ngoài**. Tuyệt đối tách khỏi bài báo chính 1-backbone. |
| **2B** *(Tái lập đồng hành)* | **`[TEAM-SEPARATE]`** | **`SC203-Companion-RTX5050`** | `baseline_package_v1`, `stage8_baselines_rtx5050` (PR #2) | **Đồng đội (`simble2k`)**<br>Repo: [`sc203_bplus/results/baseline_package_v1/README.md`](sc203_bplus/results/baseline_package_v1/README.md)<br>Drive: `11_baseline_package_v1/` | **Đã qua 2 vòng audit Gemini (18/18 sửa).** Lưu ý **Cross-GPU**: arm chạy trên RTX 5050 lệch nhẹ so với L4 (`+0.10 pp` ở `S2@64k`); chỉ dùng CI ghép cặp cùng lượt chạy. |
| **2C** *(Tiền nhiệm Gen 0)* | **`[TEAM-SEPARATE]`** | **`SC203-Gen0-Alloc`** | `Pilot v2` (`joint`, `fixed`, `raw`, `whitened_joint` @ `256/512 KiB`) | **Nhóm / `MikaelVo639`**<br>Repo: [`legacy_handoff/README.md`](legacy_handoff/README.md), [`patchcore_control/PATCHCORE_CONTROL_REPORT.md`](patchcore_control/PATCHCORE_CONTROL_REPORT.md)<br>Drive: `08_backups_and_legacy/` | **CẢNH BÁO LỊCH SỬ:** Repo 1 (`patchcore-memory-allocation@657a6bd`, ResNet18), tiền bản vá center-crop `5e811ba`; chỉ giữ làm bằng chứng âm tính có kiểm soát. |
| **2C** *(Tiền nhiệm Gen 1)* | **`[TEAM-SEPARATE]`** | **`SC203-Gen1-Hybrid`** | `HAC`, `Hybrid Mid/Deep/Wide`, `Mix-*`, `CG-Mix`, `dino-two`, `hybrid-agreement`, `hybrid-compact-*`, `standard:11:0.0 · top-16` | **Nhóm / `MikaelVo639`**<br>Repo: `legacy_handoff/`, `patchcore_control/`<br>Drive: `08_backups_and_legacy/` | **CẢNH BÁO LỊCH SỬ:** Tiền bản vá `5e811ba`; `hybrid-agreement` từng chọn tham số trên tập test MVTec AD (chỉ mang tính thăm dò). |
| **2C** *(Tiền nhiệm Gen 2)* | **`[TEAM-SEPARATE]`** | **`SC203-Gen2-Multiscale`** | `Multiscale-Subspace v1/v2`, `PA1–PA4`, `v1_btad`, `v1/v2_nested*`, `v2_noblur` | **Nhóm SC203**<br>Repo: `legacy_handoff/`<br>Drive: `03_results/`, `08_backups_and_legacy/` | Tiền nhiệm trước `sc203_bplus`; **tuyệt đối giữ nguyên `legacy_handoff/test/`** vì chứa **30 manifest khóa gốc**. |

---

## 4. Tầng 3 — Đối thủ & Baseline Ngoài (`Của người ta`)

| Tầng & Nhóm | Cờ Trạng thái | Tên Chuẩn (`Canonical Name`) | Mã thí nghiệm cũ | Nguồn & Vị trí | Đánh giá Độ chuẩn Code & Cảnh báo Bắt buộc |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`SubspaceAD-FP16`** | `top_fp16`, `twoscale_fp16_top`, `Top FP16 (reference)`, `SC203 B+ Ref` | Tự cài lại trên cùng đặc trưng DINOv2<br>Repo: `stage8_baselines.py` · Drive: `03_results/`, `10_stage8_paper_closure/`, `11_baseline_package_v1/` | **DÙNG ĐƯỢC CHO BẢNG 8 CHÍNH:** Là bản *adapted 2-scale `392+784`* trên DINOv2-B/14, không phải số copy từ paper gốc. |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`Top-PCA-INT8`** | `top_int8*`, `Top INT8` | Tự cài lại trên DINOv2<br>Repo: `subspace_codec.py` · Drive: `03_results/`, `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Đối chứng trực tiếp `H1` / `H2` cho nén phía `top` bằng INT8. |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`RP-PCA-FP16`** | `rp_pca_fp16` *(gốc)* & `rp_pca_tight_fp16` *(8C)* | Tự cài lại trên DINOv2<br>Repo: `stage8_baselines.py`, `runners/stage8c_patch.py` · Drive: `10_stage8_paper_closure/` | Báo cáo **cả hai** biến thể: `RP-PCA Tight (8C)` đã vá triệt để lỗi under-spending (`28.88 → 63.47 KiB`) và được hưởng ké `adaptive_side` + QR. |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`Full-Mahalanobis-LW`** | `full_mahalanobis_lw`, `maha_lw`, `Mahalanobis (LW, full)` | Tự cài lại trên DINOv2<br>Repo: `stage8_baselines.py` · Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Là *global patch Mahalanobis* (`1.13 MiB`/lớp, Ledoit–Wolf FP32) — **KHÔNG gọi là PaDiM spatial gốc**. |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`Diag-Gaussian-LW`** | `diag_lw`, `diag_gauss`, `Diagonal Gaussian` | Tự cài lại trên DINOv2<br>Repo: `stage8_baselines.py` · Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Mức sàn đường chéo (`A2`, `6.36 KiB`, bỏ tương quan liên chiều). |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`Mean-Only`** | `mean_only`, `Mean-only \|\|x-mu\|\|^2` | Tự cài lại trên DINOv2<br>Repo: `stage8_baselines.py` · Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Mức sàn tối giản (`A1`, `3.21 KiB`, chỉ lưu `mu`). |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`Coreset-FP16 / INT8 / PQ`** | `coreset_fp16`, `coreset_int8`, `coreset_pq_K{16,32,64}`, `coreset1pct_knn`, `rand10pct_knn` | Tự cài lại trên DINOv2<br>Repo: `stage8_baselines.py`, `runners/stage8_baselines.py` · Drive: `10_stage8_paper_closure/`, `11_baseline_package_v1/` | Bắt buộc ghi rõ: dùng **1-NN thuần** (không có *b=9 re-weighting* của PatchCore), `max_pool=131,072` token, và PQ cố định `M=32`, codebook **FP16** (`K ∈ {16,32,64}`). |
| **3A** *(Same-feature)* | **`[EXT-FAIR]`** | **`KMeans-INT8-1NN`** | `kmeans_knn*`, `k-means kNN (INT8)` | Tự cài lại trên DINOv2<br>Repo: `runners/stage8_baselines.py` · Drive: `11_baseline_package_v1/` | Memory-bank k-means INT8 chấm bằng 1-NN thuần trên cùng đặc trưng DINOv2. |
| **3B** *(Upstream Ref)* | **`[EXT-REF-ONLY]`** | **`PatchCore`** *(10 biến thể)* | `PatchCore Original 10%/1%`, `Anomalib 2.7.0`, `Lite PCA32`, `Streaming Mahal`, `SoftPatch`, `MobileNetV3-Small`, `ASO`, `PQ` | Code tác giả / Anomalib 2.7.0<br>Repo: [`patchcore_control/PATCHCORE_CONTROL_REPORT.md`](patchcore_control/PATCHCORE_CONTROL_REPORT.md) | **CHỈ DÙNG LÀM BẢNG THAM CHIẾU HỆ THỐNG:** Khác hoàn toàn backbone & độ phân giải (`WRN50/MobileNet @ 224` vs `DINOv2-B/14 @ 392+784`). Không dùng để claim mức chênh AUPRO đến từ thuật toán nén. |
| **3B** *(Upstream Ref)* | **`[EXT-REF-ONLY]`** | **`AnomalyDINO`** | `AnomalyDINO · Full-shot S/14` | Code tác giả<br>Repo: `patchcore_control/`, `baseline_package_v1/tables/table1b_literature_mvtec15.csv` | **CHỈ DÙNG LÀM BẢNG THAM CHIẾU HỆ THỐNG:** Chạy trên `DINOv2-S/14 @ 392` (`227.6 MiB` bank), khác backbone/độ phân giải. |
| **3C** *(Cắt ngân sách)* | **`[RED-FLAG]`** | **`Dinomaly`** | `Dinomaly`, `dinomaly` | `legacy_handoff/test/sota-competitors-benchmark/run_trainable_sota.py` | **CẢNH BÁO ĐỎ — CẤM TRÍCH VÀO BÀI BÁO CHÍNH:** Cắt VisA còn `max_per_cat=300`, chỉ train `3,500 steps` trên cache `bfloat16` **không có augmentation**. |
| **3C** *(Cắt ngân sách)* | **`[RED-FLAG]`** | **`INP-Former`** | `INP-Former`, `inp_former` | `legacy_handoff/test/sota-competitors-benchmark/run_trainable_sota.py` | **CẢNH BÁO ĐỎ — CẤM TRÍCH VÀO BÀI BÁO CHÍNH:** Cắt VisA còn `max_per_cat=300`, chỉ train `3,500 steps` trên cache `bfloat16` **không có augmentation**. |
| **3C** *(Cắt ngân sách)* | **`[RED-FLAG]`** | **`RD4AD`** | `RD4AD`, `rd4ad` | `legacy_handoff/test/sota-competitors-benchmark/run_trainable_sota.py` | **CẢNH BÁO ĐỎ — CẤM TRÍCH VÀO BÀI BÁO CHÍNH:** Cắt chỉ còn `60 ep / 400 steps` trên VisA. |
| **3C** *(Sụp cấu hình)* | **`[RED-FLAG]`** | **`SuperSimpleNet`** | `SuperSimpleNet`, `supersimplenet` | `legacy_handoff/test/sota-competitors-benchmark/run_trainable_sota.py` | **CẢNH BÁO ĐỎ — CẤM TRÍCH VÀO BÀI BÁO CHÍNH:** Vòng train tự viết `80 ep / cap 1,000 steps`, `adapt_cls_features=False` → **sụp hoàn toàn** trên `mvtec/screw` (`46.34%` I-AUROC). |
| **3C** *(Chặng cũ)* | **`[RED-FLAG]`** | **`RAD-DINOv3`** | `RAD-DINOv3`, `rad_dinov3` | `legacy_handoff/test/sota-competitors-benchmark/run_training_free_sota.py` | **CẢNH BÁO ĐỎ — CẤM TRÍCH VÀO BÀI BÁO CHÍNH:** Chạy trong script đối chứng chặng cũ tiền bản vá `5e811ba`. |

---

## 5. Từ điển Dịch ngược A–Z & Lệnh Tra cứu CLI

| Mật mã cũ | Tên chuẩn (`Canonical`) & Tầng | Giải nghĩa kỹ thuật ngắn gọn |
| :--- | :--- | :--- |
| **`A1–A9`** | `Mean-Only`, `Diag-Gaussian-LW`, `SC203-INT4-*`, `SC203-Top-INT4` (`3A` / `1B`) | Các trục ablation Stage 8: `A1` (`mean_only`), `A2` (`diag_lw`), `A4` (`S2_weighted_minor_lw`), `A5` (`top_left_dct_{rtn,s1,s2}`), `A8` (`single_{392,784}_S2`). |
| **`B0 / B1 / B+`** | `SC203-INT8` (`1A`) / `SC203-Internal-Controls` (`1B`) | `B0`/`B+` = Adaptive Complement INT8 + QR (Stage 4 lock); `B1` = biến thể no-QR kiểm tra độ ổn định Stage 7. |
| **`C0 / C1`** | `SC203-INT4-RTN` (`1B`) / `SC203-INT4-LeftRTN` (`1B`) | `C0` (`SC203 v3`) = 2D-DCT + RTN INT4; `C1` = Left-DCT + RTN INT4. |
| **`DPLO`** | `SC203-INT4-DPLO` (`1C`) | Direct Post-QR Leakage Optimization (Stage 9, `S3`, `MECHANISM_ONLY`). |
| **`H1–H4`** | Thuộc giao thức `SC203-INT8` & `SC203-INT4-RTN` (`1A`/`1B`) | 4 giả thuyết khóa Stage 0–4: `H1` (full-rank parity), `H2` (ngân sách 256/128/64 KiB), `H3` (scale/N_build), `H4` (4-bit DCT). |
| **`M0–M5`** | `SC203-Internal-Controls` (`1B`) | Ablation kiến trúc Stage 2 chứng minh pipeline head-free (`M5` tối giản) thắng các head context/alpha/global phức tạp. |
| **`PA1–PA4`** | `SC203-Gen2-Multiscale` (`2C`) | 4 phương án tiền nhiệm trong `Multiscale-Subspace v1/v2` (`legacy_handoff/`). |
| **`Projected_S2`** | `SC203-INT4-Proj` (`1C`) | Stage 9 Axis-A: 1-pass GPTQ trên $P_\perp \Sigma P_\perp$ (0 ms overhead, Pilot8 only). |
| **`Raw4`** | `SC203-INT4-Raw` (`1B`) | Lượng tử hóa 4-bit trực tiếp không xoay (`adaptive_int4_raw` / `raw_rtn` / `raw_gptq`). |
| **`S1 / S2 / S3`** | `SC203-INT4-MSEClip` (`1B`) / `SC203-INT4` (`1A`) / `SC203-INT4-DPLO` (`1C`) | `S1` = Left-DCT + MSE Clip INT4; **`S2` = Left-DCT + Leakage-aware GPTQ INT4 (CORE)**; `S3` = DPLO sau QR (`MECHANISM_ONLY`). |
| **`V4–V14`** | `SC203-TriHybrid` (`2A`) | Chuỗi mở rộng 3 backbone (`DINOv2 + DINOv3 + WRN50`) của đồng đội `MikaelVo639` trên Dev-27 (`sc203_v3_v4_experiments/`). |

```powershell
# Tra cứu nhanh một mã thí nghiệm bất kỳ
py -m sc203_bplus.model_registry --lookup SC203_S2_64
py -m sc203_bplus.model_registry --lookup SuperSimpleNet

# Kiểm toán 100% độ phủ trên toàn bộ CSV kết quả & liệt kê cảnh báo
py -m sc203_bplus.model_registry --audit
py -m sc203_bplus.model_registry --warnings
```

---

## 6. Bản đồ 12 Thư mục Google Drive `SC203_FINAL_MODEL`

| Thư mục Google Drive | Drive Folder ID | Tầng & Cờ Trạng thái | Đồng bộ trong Repo `LAST_DANCE` |
| :--- | :--- | :---: | :--- |
| **`SC203_FINAL_MODEL` (Gốc)** | `1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN` | **Tổng mục lục** | [`README.md`](README.md), [`MODEL_REGISTRY.md`](MODEL_REGISTRY.md), [`sc203_bplus/model_registry.json`](sc203_bplus/model_registry.json) |
| `01_reports/` | `1svsnyUAZqDzhbkVUpBXIwQeeoF2ctEGD` | **1A / 1B / 1C / 3A** | `sc203_bplus/docs/` (**13/13** báo cáo kỹ thuật khớp byte-đối-byte) |
| `02_figures/` | `1SqRcay36dvjVnSOkmY657Z4-W7XqPjpB` | **1A / 1B** `[CORE / ABLATION]` | `sc203_bplus/results/figures/` *(4 PNG Stage 1–5 gitignored)* |
| `03_results/` | `1G0eYJQprfSIKX15Is6HDJgn9RZgS16Dn` | **1A / 1B / 2C / 3A** | `sc203_bplus/results/*.{csv,json}` + [`MANIFEST.csv`](sc203_bplus/results/MANIFEST.csv) (**43 artifact**) |
| `04_stage6_v3_geometry/` | `1uVrOjNhv30FkmTDhZWQlyRYiNMgNuHpG` | **1B** `[ABLATION]` | `sc203_bplus/results/stage6_v3_geometry/` (9 CSV/JSON) + `figures/stage6_fig_*` |
| `05_submissions_mvtec_ad2/` | `1udBjJbrIxxGy5XhOTv8PPEIucV6HCEyX` | **1A / 3A** `[CORE / EXT-FAIR]` | Checksum tại [`stage4_ad2_submissions_sha256.json`](sc203_bplus/results/stage4_ad2_submissions_sha256.json) (4 gói `.tar.gz` trên Drive) |
| `06_code_bundles/` | `1Af83ZNb-JVArfE9FiAmYJ8TFyWD85bKD` | **1A / 1B / 1C** | 10+ gói `.zip` Colab (`sc203_colab_bundle_stage8c_v7.zip` ↔ `sc203_bplus/sc203_colab_bundle.zip`) |
| `07_caches_and_checkpoints/` | `1zD4ZoMZbMud0PaKDW1oBEWsIYSpDvkog` | **Hạ tầng thực nghiệm** | Cache `.npz` & atomic checkpoints giữ ngoài Git |
| `08_backups_and_legacy/` | `1cJexz5StoH0kfalocMWWadbORWt8Go6r` | **2C** `[TEAM-SEPARATE]` | `sc203_bplus/results/legacy_snapshots/` & bản sao lịch sử |
| `09_stage7_v3_optim/` | `1ZN5wOb3lYy7mtD0DUaKN7eGNoiQ2BhDN` | **1A / 1B** `[CORE / ABLATION]` | `sc203_bplus/results/stage7_v3_optim/` (**15 file** + [`MANIFEST.csv`](sc203_bplus/results/stage7_v3_optim/MANIFEST.csv)) |
| `10_stage8_paper_closure/` | `1ACW8Q-m8XIxMzNTN0rf5i4bOUZstTguW` | **1A / 1B / 3A** `[CORE / EXT-FAIR]` | `sc203_bplus/results/stage8_paper_closure/` (**53 CSV/JSON** + [`MANIFEST.csv`](sc203_bplus/results/stage8_paper_closure/MANIFEST.csv)) |
| `11_baseline_package_v1/` | `1SxDKgMfynoSplDHVAI9yiY1AFdFvvLaB` | **2B / 3A** `[TEAM-SEPARATE / EXT-FAIR]` | [`sc203_bplus/results/baseline_package_v1/`](sc203_bplus/results/baseline_package_v1/README.md) (**24 file** + [`MANIFEST.csv`](sc203_bplus/results/baseline_package_v1/MANIFEST.csv)) |
| `12_stage9_dplo/` | `1B7JSCcqnkVnnxIOsxKGvnNYo0ilZcud_` | **1C** `[MECHANISM]` | Code & báo cáo trong [`sc203_bplus/stage9_dplo.py`](sc203_bplus/stage9_dplo.py), [`STAGE9_DPLO_REPORT.md`](sc203_bplus/docs/STAGE9_DPLO_REPORT.md) *(artifact nặng giữ trên Drive)* |
