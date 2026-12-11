# `sc203_bplus` — `SC203-INT4 (S2)` & `SC203-INT8 (B+)` (`1A [CORE]` 1-Backbone Models)

> **Hệ thống Danh pháp & Phân tầng:** Xem [`../MODEL_REGISTRY.md`](../MODEL_REGISTRY.md) và [`model_registry.json`](model_registry.json). Nhánh `sc203_bplus/` chứa hai mô hình **`1A [CORE]`**: **`SC203-INT8`** (`SC203 B+`, `adaptive-INT8`) và **`SC203-INT4`** (`S2`, `Left-DCT + GPTQ INT4 + QR`), cùng các ablation **`1B [ABLATION]`**, cơ chế Stage 9 **`1C [MECHANISM]`** (`SC203-INT4-DPLO`), và các baseline công bằng **`3A [EXT-FAIR]`**.

Mô hình chính của dự án SC203: nén bộ nhớ tham chiếu PCA cố định ngưỡng phương sai ($\tau = 0.99$) trên backbone **DINOv2-B/14-reg4** đóng băng (`392×392` + `784×784`, blocks `5..8`, head-free) bằng đối ngẫu không gian bù thích nghi (`adaptive top/minor`), lượng tử hóa **INT8** (`SC203-INT8` / `SC203 B+`) hoặc bản khóa **`SC203-INT4` / `S2` (`Left-DCT + Leakage-aware GPTQ Packed INT4`, nâng cấp từ `SC203-INT4-RTN` / `v3` `2D-DCT-INT4` ban đầu)**, và tái trực chuẩn QR lúc nạp lên GPU.

- **Google Drive lưu trữ toàn bộ kết quả, cache, figures & submissions:** https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN (`SC203_FINAL_MODEL`)

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
| :--- | :--- |
| `features.py`, `subspace_codec.py`, `ablation_heads.py`, `datasets_extra.py`, `metrics.py`, `checkpointing.py`, `visualization.py`, `stage8_baselines.py`, `stage8_mechanisms.py`, `stage9_dplo.py`, `model_registry.py`, `model_registry.json` | Mã nguồn lõi của pipeline `SC203-INT8 (B+)`, `SC203-INT4 (S2)`, các baseline Bảng 8 (`coreset/PQ/RP-PCA/Mahalanobis/A1–A5`), công cụ chứng minh cơ chế Stage 8 & Stage 9 (`stage9_dplo.py`, `MECHANISM_ONLY`), và single-source-of-truth registry 3 tầng (`model_registry.{json,py}`) *(bao gồm bản vá căn chỉnh center-crop MVTec AD `5e811ba`)*. |
| `baselines/` | Thống kê theo lớp không phụ thuộc SciPy (`stats.py`: BCa & sign-flip) và bộ dựng bảng/hình tái lập CPU (`tier0_tables_figs.py`) cho gói baseline đồng hành. |
| `runners/` | Các script điều phối thực nghiệm Stage 0 $\rightarrow$ **Stage 9 (`stage9_dplo_suite.py`)**, Stage 8, 8B, 8C Patch, Stage 8 Companion Baselines & AD2 ClassF1 Audit (`stage0_setup.py` $\rightarrow$ `stage7_v3_optim.py`, `stage8_paper_closure.py`, `stage8_cross_family.py`, `stage8c_patch.py`, `stage8_baselines.py`, `audit_ad2_public_classf1.py`, `stage9_dplo_suite.py`). |
| `tests/` | `test_sc203_bplus.py`, `test_stage6_v3_geometry.py`, `test_stage7_v3_optim.py`, `test_stage8_paper_closure.py`, `test_stage8_cross_family.py`, `test_stage8c_patch.py`, `test_stage8_baselines.py`, `test_stage9_dplo.py` & `test_model_registry.py` — suite unit test toán học, căn chỉnh mask, lock guard, Stage 6–9, Tight RP-PCA, gói baseline đồng hành & độ phủ 3-tầng. |
| `notebooks/` | `SC203_Colab_Setup.ipynb`, `MVTec_AD_Fix_Rerun_Colab.ipynb`, `SC203_Stage7_V3_1_Colab.ipynb`, `SC203_Stage8_Paper_Closure_Colab.ipynb`, `SC203_Stage8_Baselines_Colab.ipynb`, `cell7_stage6_v3_geometry.py`, `cell8_stage7_v3_optim.py`, `cell9_stage8_paper_closure.py`, `cell9_stage8_baselines.py`, `cell10_stage8_cross_family.py`, `cell11_stage8c_patch.py`, `run_stage8_local.py` (không đóng gói vào bundle code). |
| `build_colab_bundle.py` | Script đóng gói `sc203_colab_bundle.zip` giữ chuẩn đuôi dòng LF/CRLF khớp 12/12 hash lõi Stage 4 (mặc định `--profile stage8c` giữ đúng 57 file Stage 8C v7; `--profile stage8-baselines` kèm 5 file gói baseline đồng hành). |
| `verify_repo_integrity.py` | Script kiểm toán toàn vẹn 5 cổng trong 1 lệnh: xác minh **111/111** SHA-256 chính thức (3 MANIFEST: 43 + 15 + 53) + **24/24** payload gói baseline đồng hành RTX 5050 (`baseline_package_v1/MANIFEST.csv`), 12/12 khóa Stage 4, khóa kép Stage 7 `lock_v2`, đối chiếu tự động các số headline từ CSV/JSON gốc, 0 link Markdown nội bộ hỏng, và **100% độ phủ `model_registry.json` ↔ `MODEL_REGISTRY.md` (0 mã CSV mồ côi)**. |
| `docs/` | Toàn bộ **13 báo cáo kỹ thuật** hậu bản vá `5e811ba`, Stage 6, **Stage 7 (`lock_v2: S2`)**, **Stage 8 Paper Closure**, và **Stage 9 (`S3/DPLO MECHANISM_ONLY`)**: |
| ├── **[`docs/STAGE9_DPLO_REPORT.md`](docs/STAGE9_DPLO_REPORT.md)** | **Báo cáo Stage 9 (`SC203-INT4-DPLO / S3` — `1C [MECHANISM]` `MECHANISM_ONLY`):** chứng minh `S2` tiệm cận bão hòa lượng tử hóa (`16–128 KiB`), Pilot8 (`Projected_S2`), Cross-Family CLIP/WRN50 & Low-$N_{\text{build}}$. |
| ├── **[`docs/STAGE8_PAPER_CLOSURE_REPORT.md`](docs/STAGE8_PAPER_CLOSURE_REPORT.md)** | **Báo cáo tổng hợp & khép kín bài báo Stage 8 + 8B + 8C Patch (Antigravity × Codex): Bảng đóng `[PENDING]`, Bảng 8 Dev-27 + External + KolektorSDD2 (gồm Tight RP-PCA & mốc `top_fp16` Small-AUPRO), cơ chế M1/M3, WRN50 & CLIP, MVTec-FF & profiling L4/CPU.** |
| ├── **[`docs/AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](docs/AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)** | **Báo cáo kiểm toán `ClassF1` trên MVTec AD 2 `test_public` (`B+@256k` & `S2@64k`) & nhật ký đồng bộ tài liệu công khai (Antigravity × Codex).** |
| ├── [`docs/drafts/sc203_paper_pre_stage7_draft.pdf`](docs/drafts/sc203_paper_pre_stage7_draft.pdf) | Bản thảo làm việc tiền-Stage 7/8 (`SHA-256 = fe18959d...`) lưu tham chiếu đối chiếu các thẻ `[PENDING]`. |
| ├── [`docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md) | **Nhận xét đồng thẩm định (Antigravity × Codex) & kiểm toán độc lập Stage 7 (`lock_v2: S2`), parity `305/305`, provenance & giới hạn công bố.** |
| ├── [`docs/BAO_CAO_DE_HIEU_SC203.md`](docs/BAO_CAO_DE_HIEU_SC203.md) | Báo cáo tóm tắt dễ hiểu (bài toán, `H1–H4`, cơ chế Stage 6, kết quả chuẩn). |
| ├── [`docs/TONG_KET_SC203_BPLUS_FINAL.md`](docs/TONG_KET_SC203_BPLUS_FINAL.md) | Báo cáo kỹ thuật tổng hợp đầy đủ (Stage 0 $\rightarrow$ Stage 6). |
| ├── [`docs/AUDIT_REPORT_SC203_FINAL_MODEL.md`](docs/AUDIT_REPORT_SC203_FINAL_MODEL.md) | Báo cáo kiểm toán Drive `SC203_FINAL_MODEL`, tái tính độc lập Stage 0–6 & phản biện chéo Codex. |
| ├── [`docs/STAGE1_BOOTSTRAP_REAUDIT.md`](docs/STAGE1_BOOTSTRAP_REAUDIT.md) | Kiểm định bootstrap Stage 1 & đối chứng `blocks 5..9`. |
| ├── [`docs/STAGE2_CHECKPOINT_REPORT.md`](docs/STAGE2_CHECKPOINT_REPORT.md) | Báo cáo ablation Stage 1/2 & `M0–M5`. |
| ├── [`docs/STAGE3_STAGE4_FINAL_REPORT.md`](docs/STAGE3_STAGE4_FINAL_REPORT.md) | Báo cáo Stage 3C (`S/14`) & Stage 4 (Blind Holdouts + BTAD). |
| ├── [`docs/POSTHOC_MECHANISM_AND_QR_REPORT.md`](docs/POSTHOC_MECHANISM_AND_QR_REPORT.md) | Giải mã cơ chế đảo chiều MVTec AD 2, fidelity CIs & QR ablation (Stage 5). |
| ├── [`docs/RA_SOAT_STAGE7_VA_DE_XUAT.md`](docs/RA_SOAT_STAGE7_VA_DE_XUAT.md) | Rà soát Stage 0–7 & đề xuất hạ trần bộ nhớ dẫn tới gói baseline đồng hành Stage 8. |
| └── [`docs/STAGE6_V3_GEOMETRY_REPORT.md`](docs/STAGE6_V3_GEOMETRY_REPORT.md) | Phân tích hình học xoay `v3`, rò rỉ phổ có dấu & phân bổ ngân sách (Stage 6). |
| `results/` | Toàn bộ kết quả CSV/JSON chính thức đồng bộ từ Google Drive (**111 artifact duy nhất** trong 3 MANIFEST) + **24 artifact gói baseline đồng hành RTX 5050**: |
| ├── [`results/MANIFEST.csv`](results/MANIFEST.csv) | Bảng danh mục SHA-256, dung lượng, trạng thái & đường dẫn Drive của **43 artifact** Stage 0–6 (37 CSV/JSON tracked gồm `stage4_ad2_private_leaderboard_bplus_256k.json` + 6 hình gitignored). |
| ├── `results/stage6_v3_geometry/` | 9 file CSV/JSON của Stage 6 (`stage6_main_table_rotation.csv`, `stage6_bootstrap_verdicts.json`, ...). |
| ├── `results/stage7_v3_optim/` | **15 file** CSV/JSON/MD của **Stage 7** (`preflight.json`, `pilot/`, `dev27/`, `stage7_lock_v2_manifest.json` + `.sha256`, `postlock/`) + [`MANIFEST.csv`](results/stage7_v3_optim/MANIFEST.csv). |
| ├── `results/stage8_paper_closure/` | **53 file CSV/JSON** của **Stage 8, Stage 8B, Stage 8C Patch, MVTec AD 2 Private Leaderboard & ClassF1 Audit** (`session0`–`session5_stage8c_patch/`, `session2_cross_family_and_blocks/`, `mvtec_ad2_private_s2/`) + [`MANIFEST.csv`](results/stage8_paper_closure/MANIFEST.csv) ghi SHA-256 đầy đủ. |
| ├── `results/baseline_package_v1/` | **24 file** gói baseline đồng hành chạy độc lập trên RTX 5050 (`README.md`, `AUDIT_GEMINI.md`, `checks.json`, diff provenance Stage 7 `4abbeee8` vs `9992eac1`, bảng & raw CSV) + [`MANIFEST.csv`](results/baseline_package_v1/MANIFEST.csv). |
| ├── `results/legacy_snapshots/` | 2 bản lưu lịch sử đã thay thế / bằng chứng khóa (`v1_old`, `v1_pre_blind`). |
| └── `results/figures/` | 6 file hình `.png`/`.pdf` tải từ Drive (gitignored để giữ repo gọn nhẹ). |

## Kiểm chứng SHA-256, Unit Test & Đóng gói Bundle

```powershell
# 1) Kiểm toàn vẹn toàn bộ 111/111 artifact (43 + 15 + 53), khóa Stage 4/7, số liệu headline & link nội bộ
py sc203_bplus/verify_repo_integrity.py

# 2) Chạy Unit Test, kiểm toán Registry & đóng gói Colab bundle
py -m sc203_bplus.model_registry --audit
py -m pytest -v sc203_bplus/tests/test_model_registry.py sc203_bplus/tests/test_stage9_dplo.py sc203_bplus/tests/test_stage8c_patch.py sc203_bplus/tests/test_stage8_paper_closure.py sc203_bplus/tests/test_stage8_cross_family.py sc203_bplus/tests/test_stage7_v3_optim.py sc203_bplus/tests/test_stage6_v3_geometry.py
py sc203_bplus/build_colab_bundle.py
```

> *Lưu ý môi trường local:* Trong `test_sc203_bplus.py`, 2 test kiểm tra `build_transform` và `run_stage4_blind` import `timm`; nếu máy local chưa cài `timm`, 2 test đó báo `ModuleNotFoundError` trong khi toàn bộ **63/65** test còn lại (gồm **5/5** `test_stage8c_patch.py`, **15/15** `test_stage8_paper_closure.py`, **5/5** `test_stage8_cross_family.py`, **19/19** `test_stage7_v3_optim.py`, **8/8** `test_stage6_v3_geometry.py` và **11/13** `test_sc203_bplus.py`) pass trên CPU. Đủ **65/65** test chạy xanh trong môi trường Colab có `timm`.
