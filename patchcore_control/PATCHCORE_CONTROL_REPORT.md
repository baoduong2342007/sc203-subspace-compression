# Báo cáo Bảo chứng Mã nguồn & Đối chứng Hướng PatchCore (`patchcore_control/`)

> [!NOTE]
> **Mốc đối chiếu SC203 trong Bảng 3:** Các dòng `SC203 Subspace` trong bảng đối chứng dưới đây trích từ Stage 1 & Stage 3 (`B+` và `v3` gốc `2D-DCT-INT4`, MVTec-15 center-crop: `81.49%` @64 KiB, `81.60%` full). Với bản khóa cuối **`S2`** (`Left-DCT + GPTQ INT4`, Stage 7/8), MVTec-15 đạt `81.72%` @64 KiB / `81.76%` full (center-crop, `bs=8`) và `83.40%` @64 KiB (full-frame) — xem chi tiết tại [`../sc203_bplus/docs/STAGE8_PAPER_CLOSURE_REPORT.md`](../sc203_bplus/docs/STAGE8_PAPER_CLOSURE_REPORT.md).

Tài liệu này ghi nhận kết quả thẩm định mã nguồn từ hai repository đối chứng hướng PatchCore (`MikaelVo639/patchcore-memory-allocation` và `MikaelVo639/patchcore-hybrid-agreement`), quá trình tích hợp và tái kiểm toán độc lập trên CPU trong repo chính `sc203-subspace-compression`, cùng bảng đối chứng trực diện giữa nhánh **PatchCore / Hybrid Agreement** và nhánh **SC203 Subspace (`B+` & `v3`)** trên cùng **15 lớp MVTec AD (1,725 ảnh test)**.

---

## 1. Bản đồ mã nguồn bảo chứng của 2 repo GitHub

| Thành phần nguồn (GitHub) | Commit khóa | Vai trò bảo chứng khoa học & kỹ thuật | Trạng thái trong repo hiện tại |
| :--- | :--- | :--- | :--- |
| **`MikaelVo639/patchcore-memory-allocation`**<br>([Repo 1](https://github.com/MikaelVo639/patchcore-memory-allocation)) | `657a6bd` | - `src/patchcore_budget/` (19 module): chia `build/cal/test` khóa rò rỉ, hạch toán byte đầy đủ tệp `model.npz`, selector `joint` / `fixed` / `raw` / `whitened_joint` / `variance` / `coverage` / `reconstruction`, `audit` kiểm tra dung lượng & `oracle` tách biệt hậu kiểm.<br>- `tests/` (**79 unit test** thuần NumPy, gồm `test_evidence_bundle.py` kiểm SHA-256 pre-test của gói Pilot v2).<br>- `scripts/` (`analyze_pilot.py`, `audit_artifacts.py`, `audit_mvtec.py`, `validate_metrics.py`): đối chiếu công thức AUPRO/AUROC với evaluator chuẩn MVTec v1.0 & sklearn.<br>- `results/pilot_v2_summary_20261105/`: bằng chứng thực nghiệm Pilot v2 (3 lớp × 3 seed, 126 selected + 180 candidate evals). | **Mới tích hợp đầy đủ** vào [`legacy_handoff/test/patchcore-memory-allocation/`](../legacy_handoff/test/patchcore-memory-allocation/) *(trước đây thiếu hoàn toàn `tests/`, `scripts/`, `configs/`, `docs/` và `results/pilot_v2_summary_20261105/`).* |
| **`MikaelVo639/patchcore-hybrid-agreement`**<br>([Repo 2](https://github.com/MikaelVo639/patchcore-hybrid-agreement)) | `f9bacbe` | - `src/core/compression.py`, `src/core/lossless_bank.py`: lượng tử hóa `INT4`/`UINT4`, đóng gói 3 mặt phẳng bit (`deflate-planes3` / `lzma-planes3`), giải mã & 1-NN chính xác.<br>- `src/core/benchmark.py`, `src/core/score_tuning.py`, `src/core/summarize.py`, `src/comparison/experiment.py`, `src/advanced/advanced.py`: toàn bộ harness nén bank WRN50-2, kết hợp DINOv2-S/14 (`hybrid-agreement`) và bootstrap bắt cặp.<br>- `reports/results/` (`all-configurations.csv`, `all-quality.csv`, `all-resources.csv`): 271 cấu hình trên 15 lớp MVTec AD (10,553 dòng chất lượng, 4,796 dòng tài nguyên).<br>- `models/manifest.json` & `models/encoders/encoders.json`: SHA-256 của 15 bank seed 0 & 2 encoder FP16. | - Mã nguồn tiến hóa mới hơn đã có sẵn tại [`legacy_handoff/test/patchcore-hybrid-agreement/`](../legacy_handoff/test/patchcore-hybrid-agreement/) (giữ nguyên không ghi đè).<br>- CSV thô đã đồng bộ sẵn tại [`legacy_handoff/test/KET_QUA_CHAY/04_hybrid_reports_results/`](../legacy_handoff/test/KET_QUA_CHAY/04_hybrid_reports_results/).<br>- **Mới bổ sung** [`release_provenance/`](../legacy_handoff/test/patchcore-hybrid-agreement/release_provenance/) (`models_manifest.json`, `encoders.json`, `upstream_provenance.json`).<br>*(Binary `.zip` / `.safetensors` giữ ngoài Git theo `.gitignore`.)* |

**Nhận xét về phạm vi bảo chứng:**
- `src/patchcore_budget/` (19 file) giống nhau bit-đối-bit ở cả Repo 1, Repo 2, `legacy_handoff/test/patchcore-hybrid-agreement/src/patchcore_budget/` và `legacy_handoff/models/src/patchcore_budget/`.
- Repo 1 bảo chứng trực tiếp cho **Pilot v2 (`bottle`, `carpet`, `hazelnut`, ResNet18)** với bằng chứng **âm tính có kiểm soát** (selector `joint` thua `fixed-D64` −1.688 / −1.906 pp AUPRO@0.3 ở 256 / 512 KiB).
- Repo 2 bảo chứng trực tiếp cho **271 cấu hình PatchCore nén & Hybrid Agreement** trên **15 lớp MVTec AD** (chứng minh nhánh WRN50 thuần nén mạnh bị sụt, còn nhánh ghép WRN50 + DINOv2-S/14 + hiệu chỉnh không gian địa phương đạt `78.03%–78.44%` SmallPRO@5 và `79.46%–79.89%` AUPRO@5 ở mức ~`333–655 KiB/lớp`).
- **Lưu ý ranh giới tái chạy:** Cả hai repo không lưu ảnh MVTec AD gốc và feature cache cục bộ trong Git; do đó trên CPU có thể kiểm chứng **100% toàn vẹn provenance, tổng hợp số liệu từ log gốc từng lớp/seed, công thức metric, và codec/1-NN parity**, còn tái trích đặc trưng end-to-end trên GPU đòi hỏi bộ ảnh MVTec AD ngoài Git.

---

## 2. Kết quả kiểm toán & bảo chứng tự động (chạy trên CPU)

Mọi kiểm tra dưới đây được thực thi bởi [`verify_patchcore_control.py`](verify_patchcore_control.py) và bộ test [`test_patchcore_control.py`](tests/test_patchcore_control.py), ghi nhận chi tiết trong [`results/patchcore_verification_report.json`](results/patchcore_verification_report.json):

| Hạng mục kiểm toán | Phạm vi kiểm tra | Kết quả thực tế |
| :--- | :--- | :--- |
| **Repo 1 Unit & Evidence Tests** | Toàn bộ `legacy_handoff/test/patchcore-memory-allocation/tests` | **79/79 passed (`OK`)**, bao gồm kiểm SHA-256 pre-test & metric trên checkout |
| **Repo 1 Provenance & Re-analysis** | 9 lượt chạy (`bottle`, `carpet`, `hazelnut` × seed `0,1,2`), gọi lại `patchcore_budget.analysis.build_study_report` | **18/18** pre-test SHA-256 khớp, **18/18** metric SHA-256 khớp, tái tạo 4 bảng JSON tổng hợp khớp **sai số `< 1e-12`** |
| **Đồng nhất Manifest MVTec AD** | So SHA-256 giữa `legacy_handoff/test/patchcore-compression/cache/*.json` với Repo 1 (`3` lớp) và Repo 2 (`all-quality.csv`, `10,553` dòng) | **3/3** (Repo 1) và **15/15** (Repo 2) **khớp tuyệt đối bit-đối-bit** (dùng chung 1 manifest test `1,725` ảnh với `sc203_bplus`) |
| **Repo 2 Tổng hợp 271 cấu hình** | Tính lại toàn bộ `all-configurations.csv` (271 dòng) từ `all-quality.csv` (`10,553` dòng) trên `small_aupro_05`, `aupro_05`, `aupro_30`, `image_auroc` | **271/271** cấu hình khớp, sai lệch tuyệt đối lớn nhất **`1.11e-16`** |
| **Repo 2 Release & Verification** | `models_manifest.json` & `reports/inference-verification.json` | Đủ **15** bank `.zip`, **2** encoder `.safetensors`, **15/15** lớp verify shape `[224, 224]` hữu hạn |
| **Codec INT4 & 1-NN Parity (CPU)** | `fit_bank(..., bits=4, budget=4096)` + `transcode(..., 'deflate-planes3' / 'lzma-planes3')` + `Bank.score` vs `PreparedBank.score` (`N=128, D=64`) | Signed INT4 raw `4,092 B` (`<= 4,096 B`) → `deflate-planes3` **`3,114 B`**, `lzma-planes3` **`3,133 B`**; giải mã **khớp bit 100%**, sai lệch 1-NN **`0.0`** (`< 1e-5`) |

### Tái tạo kết quả đối chứng Pilot v2 (`ResNet18`, `bottle/carpet/hazelnut`, seeds `0,1,2`)

Trích từ [`results/pilot_v2_allocation_repro.csv`](results/pilot_v2_allocation_repro.csv) (tái tạo từ `build_study_report`, metric `AUPRO@0.30`):

| Lớp / Macro | Ngân sách | $\Delta$ `AUPRO@0.30` (`joint − fixed_d64`) (pp) | Seed SD (pp) | $\Delta$ `I-AUROC` (pp) | $\Delta$ `Pixel AUROC` (pp) | `joint` Oracle Regret (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bottle` | 256 KiB | -0.722 | 0.236 | 0.000 | -0.245 | 0.722 |
| `bottle` | 512 KiB | 0.000 | 0.000 | 0.000 | 0.000 | 0.125 |
| `carpet` | 256 KiB | -3.586 | 0.544 | -4.053 | -0.776 | 3.586 |
| `carpet` | 512 KiB | -4.156 | 0.257 | -4.548 | -0.845 | 4.234 |
| `hazelnut` | 256 KiB | -0.757 | 1.097 | -1.214 | -0.337 | 0.757 |
| `hazelnut` | 512 KiB | -1.560 | 0.616 | -1.595 | -0.670 | 1.853 |
| **Equal 3-cat Macro** | **256 KiB** | **-1.688** | — | **-1.756** | **-0.453** | **1.688** |
| **Equal 3-cat Macro** | **512 KiB** | **-1.906** | — | **-2.048** | **-0.505** | **2.071** |

> *Ý nghĩa kiểm toán:* Đường hướng nén dựa trên **giảm chiều tuyến tính thuần (PCA) + chọn `N/D` bằng proxy normal calibration** trong Pilot v2 không vượt qua baseline `fixed-D64` và tạo proxy mismatch rõ rệt trên `carpet`.

---

## 3. Kết quả đối chứng chính thức trên 15 lớp MVTec AD (1,725 ảnh test)

> [!IMPORTANT]
> **Phân tầng nguồn gốc các dòng trong Bảng 3 (xem [`../MODEL_REGISTRY.md`](../MODEL_REGISTRY.md)):**
> - `Upstream PatchCore` & `Upstream Baseline` (`AnomalyDINO`) = **`Tầng 3B [EXT-REF-ONLY]`** — tái chạy code thượng nguồn trên backbone/độ phân giải khác (`WRN50/MobileNet @ 224` hoặc `DINOv2-S/14 @ 392`); **chỉ dùng làm bảng tham chiếu hệ thống**, không tuyên bố chênh lệch AUPRO hoàn toàn do thuật toán nén.
> - `Repo 1 Ext (Alloc v2)` & `Repo 2 (WRN INT4 / DINOv2 INT4 / Hybrid)` = **`Tầng 2C [TEAM-SEPARATE]`** (`SC203-Gen0-Alloc` / `SC203-Gen1-Hybrid`, tiền nhiệm nhóm trước `sc203_bplus`).
> - `SC203 Subspace` = **`Tầng 1A/1B [CORE / ABLATION]`** (`SC203-INT8`, `SC203-INT4-RTN`; bản khóa cuối **`SC203-INT4 (S2)`** lưu tại Stage 7/8).

Bảng dưới đây xuất trực tiếp từ [`results/patchcore_vs_sc203_mvtec15.csv`](results/patchcore_vs_sc203_mvtec15.csv), đặt cạnh nhau **đối chứng PatchCore thượng nguồn**, **mở rộng Allocation v2**, **nén bank WRN50 / Hybrid Agreement (Repo 2)** và **SC203 Subspace `B+` / `v3` hậu bản vá `5e811ba`** trên cùng 15 lớp MVTec AD:

| Nhánh / Track | Cấu hình | Backbone | Độ phân giải | Seeds | Bank (KiB) | Nén vs PC-10% | `SmallPRO@5` (%) | `AUPRO@5` (%) | `AUPRO@30` (%) | `I-AUROC` (%) | $\Delta$ `PRO@5` vs PC-10% (pp) |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Upstream PatchCore** | `PatchCore Original · Amazon FP32 10%` | WRN50-2 (L2+3) | 224 | 0 | 60,690.67 | 1.00× | 62.82 | 70.53 | 92.87 | 98.88 | 0.00 |
| **Upstream PatchCore** | `PatchCore Original · Amazon FP32 1%` | WRN50-2 (L2+3) | 224 | 0 | 6,067.73 | 10.00× | 62.39 | 69.70 | 91.77 | 98.93 | -0.83 |
| **Upstream PatchCore** | `Anomalib PatchCore 2.7.0` | WRN50-2 (L2+3) | 224 | 0 | 91,037.06 | 0.67× | 52.97 | 64.48 | 90.93 | 98.55 | -6.05 |
| **Upstream PatchCore** | `Lite PatchCore · Unified PCA32` | WRN50-2 (L2+3) | 224 | 0 | 28,606.73 | 2.12× | 60.79 | 67.63 | 92.29 | 98.52 | -2.90 |
| **Upstream PatchCore** | `Mahalanobis PatchCore · Streaming` | WRN50-2 (L2+3) | 224 | 42 | 8,083.18 | 7.51× | 62.44 | 69.14 | 91.98 | 98.74 | -1.39 |
| **Upstream PatchCore** | `SoftPatch · LOF, ảnh build sạch` | WRN50-2 (L2+3) | 224 | 0 | 60,750.06 | 1.00× | 63.31 | 70.19 | 92.81 | 98.06 | -0.34 |
| **Upstream PatchCore** | `Lightweight PatchCore · MobileNetV3-Small` | MobileNetV3-S | 224 | 0 | 7,586.58 | 8.00× | 54.14 | 62.54 | 89.42 | 94.86 | -7.99 |
| **Upstream Baseline** | `AnomalyDINO · Full-shot S/14` | DINOv2-S/14 | 392 | 0 | 227,596.66 | 0.27× | 68.54 | 73.23 | 92.70 | 99.20 | +2.71 |
| **Upstream PatchCore** | `ASO PatchCore · công thức bài báo` | WRN50-2 (L2+3) | 224 | 0 | 2,130.41 | 28.49× | 48.19 | 60.87 | 88.44 | 96.64 | -9.66 |
| **Upstream PatchCore** | `PatchCore-Lite · Product Quantization` | MobileNetV2 | 224 | 0 | 317.86 | 190.93× | 43.23 | 47.63 | 77.05 | 90.68 | -22.90 |
| **Repo 1 Ext (Alloc v2)** | `raw · 256 KiB` | ResNet18 (L2+3) | 224 | 0 | 256.00 | 237.07× | 51.22 | 57.31 | 84.79 | 92.61 | -13.22 |
| **Repo 1 Ext (Alloc v2)** | `fixed · 256 KiB` | ResNet18 (L2+3) | 224 | 0 | 256.00 | 237.07× | 52.36 | 58.63 | 86.31 | 91.42 | -11.90 |
| **Repo 1 Ext (Alloc v2)** | `joint · 256 KiB` | ResNet18 (L2+3) | 224 | 0 | 256.00 | 237.07× | 48.21 | 54.37 | 84.47 | 87.84 | -16.16 |
| **Repo 1 Ext (Alloc v2)** | `whitened_joint · 256 KiB` | ResNet18 (L2+3) | 224 | 0 | 256.00 | 237.07× | 44.55 | 49.87 | 81.26 | 84.13 | -20.66 |
| **Repo 1 Ext (Alloc v2)** | `raw · 512 KiB` | ResNet18 (L2+3) | 224 | 0 | 511.00 | 118.77× | 54.54 | 60.08 | 87.75 | 95.27 | -10.45 |
| **Repo 1 Ext (Alloc v2)** | `fixed · 512 KiB` | ResNet18 (L2+3) | 224 | 0 | 512.00 | 118.54× | 53.85 | 60.46 | 88.57 | 92.92 | -10.06 |
| **Repo 1 Ext (Alloc v2)** | `joint · 512 KiB` | ResNet18 (L2+3) | 224 | 0 | 512.00 | 118.54× | 49.27 | 55.77 | 85.53 | 88.60 | -14.76 |
| **Repo 1 Ext (Alloc v2)** | `whitened_joint · 512 KiB` | ResNet18 (L2+3) | 224 | 0 | 512.00 | 118.54× | 44.86 | 50.59 | 81.79 | 84.40 | -19.94 |
| **Repo 2 (WRN INT4)** | `int4-full · trần 512 KiB` | WRN50-2 (L2+3) | 224 | 0..4 | 511.96 | 118.54× | 50.10 | 61.65 | 89.44 | 96.48 | -8.88 |
| **Repo 2 (WRN INT4)** | `int4-full · trần 1024 KiB` | WRN50-2 (L2+3) | 224 | 0..4 | 1,023.46 | 59.30× | 50.92 | 62.44 | 90.29 | 96.48 | -8.09 |
| **Repo 2 (WRN INT4)** | `standard:11:0.0 · top-16` (`INT4 Robust`) | WRN50-2 (L2) | 224 | 0..4 | 190.66 | 318.32× | 67.01 | 68.09 | 88.21 | 96.48 | -2.44 |
| **Repo 2 (DINOv2 INT4)** | `dino-two` | DINOv2-S/14 | 392 | 0..4 | 323.54 | 187.58× | 73.34 | 77.39 | 94.45 | 99.04 | +6.86 |
| **Repo 2 (Hybrid)** | `hybrid-agreement` | WRN50-2 + DINOv2-S/14 | 224 + 392 | 0..4 | 655.49 | 92.59× | 78.03 | 79.89 | **95.00** | 99.38 | +9.36 |
| **Repo 2 (Hybrid)** | `hybrid-compact-mid` | WRN50-2 + DINOv2-S/14 | 224 + 392 | 0..4 | 332.73 | 182.40× | 78.44 | 79.46 | 94.00 | 98.36 | +8.93 |
| **Repo 2 (Hybrid)** | `hybrid-compact-deep` | WRN50-2 + DINOv2-S/14 | 224 + 392 | 0..4 | 337.83 | 179.65× | 78.08 | 79.27 | 94.24 | 98.97 | +8.74 |
| **Repo 2 (Hybrid)** | `hybrid-wide` | WRN50-2 + DINOv2-S/14 | 224 + 392 | 0..4 | 497.88 | 121.90× | 77.72 | 79.24 | 94.49 | **99.41** | +8.72 |
| **SC203 Subspace** | `SC203 B+ (S/14 · adaptive_int8_full)` | DINOv2-S/14-reg4 | 392 + 784 | det (`N<=128`) | 69.66 | 871.18× | — | 80.07 | 94.41 | 97.36 | +9.55 |
| **SC203 Subspace** | `SC203 B+ (S/14 · adaptive_int8_64k)` | DINOv2-S/14-reg4 | 392 + 784 | det (`N<=128`) | 61.04 | 994.22× | — | 80.12 | 94.43 | 97.34 | +9.59 |
| **SC203 Subspace** | `SC203 v3 (S/14 · adaptive_int4_dct_full)` | DINOv2-S/14-reg4 | 392 + 784 | det (`N<=128`) | **36.09** | **1,681.60×** | — | 79.53 | 94.14 | 97.05 | +9.01 |
| **SC203 Subspace** | `SC203 B+ Ref (B/14 · top_fp16_full)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 1,714.54 | 35.40× | **83.90** | **81.83** | 94.96 | 98.51 | +11.31 |
| **SC203 Subspace** | `SC203 B+ (B/14 · adaptive_int8_full)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 300.92 | 201.68× | 83.88 | 81.82 | 94.96 | 98.51 | +11.30 |
| **SC203 Subspace** | `SC203 B+ (B/14 · adaptive_int8_256k)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 248.74 | 244.00× | 83.55 | 81.79 | 94.96 | 98.55 | +11.26 |
| **SC203 Subspace** | `SC203 B+ (B/14 · adaptive_int8_128k)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 126.96 | 478.02× | 83.12 | 81.73 | 94.97 | 98.51 | +11.20 |
| **SC203 Subspace** | `SC203 B+ (B/14 · adaptive_int8_64k)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 63.80 | 951.33× | 80.92 | 80.59 | 94.69 | 98.28 | +10.06 |
| **SC203 Subspace** | `SC203 v3 (B/14 · adaptive_int4_dct_full)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 152.68 | 397.49× | 83.70 | 81.60 | 94.75 | 98.29 | +11.07 |
| **SC203 Subspace** | `SC203 v3 (B/14 · adaptive_int4_dct_64k)` | DINOv2-B/14-reg4 | 392 + 784 | det (`N<=128`) | 63.97 | 948.77× | 83.15 | 81.49 | 94.67 | 98.57 | +10.96 |

### Ghi chú minh bạch khoa học khi đọc bảng đối chứng

1. **Khác biệt backbone & độ phân giải:** Các dòng PatchCore/Allocation truyền thống chạy ở đầu vào `224×224` (`WideResNet50-2` hoặc `ResNet18`); `Hybrid Agreement` kết hợp `WRN50-2` (`224×224`) + `DINOv2-S/14` (`392×392`); còn `SC203 B+ / v3` dùng `DINOv2-S/14-reg4` hoặc `B/14-reg4` đa thang `392 + 784` (sau bản vá căn chỉnh center-crop mask MVTec AD `5e811ba`). Mọi so sánh cần đọc kèm cột backbone và độ phân giải.
2. **Định nghĩa dung lượng & seed:** `bank_kib` của PatchCore / Hybrid Agreement là kích thước file bank nén trên đĩa ngoài encoder (`artifact_bytes / 1024`), còn `SC203 B+ / v3` dùng `raw_kib` của container nhị phân `SC3B` (không nén ZIP/LZMA). Trên 15 lớp MVTec AD, `stage3_s14.csv` không ghi cột `small_aupro_05_pct` (để `—`), và `SC203` dùng tất định tối đa `N_build <= 128` ảnh build trong cùng tập train theo manifest chung.
3. **Ý nghĩa đối chứng tổng thể:**
   - **Định vị (Localization):** `SC203 B+ (B/14)` ở `300.92 KiB` đạt `81.82%` `AUPRO@5` và `83.88%` `SmallPRO@5` — vượt **+11.30 pp** `AUPRO@5` và **+21.06 pp** `SmallPRO@5` so với `PatchCore Original 10%` (`60,690.67 KiB`, nhẹ hơn **201.7×**), và vượt **+1.93 pp** `AUPRO@5` / **+5.85 pp** `SmallPRO@5` so với `hybrid-agreement` (`655.49 KiB`).
   - **Siêu nén cùng họ `S/14`:** `SC203 B+ (S/14 · 64 KiB)` chỉ tốn **`61.04 KiB`** (`994×` nhẹ hơn PatchCore-10%, `10.7×` nhẹ hơn `hybrid-agreement` và `5.3×` nhẹ hơn `dino-two` vốn cũng dùng DINOv2-S/14), đạt `80.12%` `AUPRO@5` (cao hơn cả `hybrid-agreement` `79.89%`). Bản `SC203 v3 (B/14 @ 64 KiB)` đạt `81.49%` `AUPRO@5` và `83.15%` `SmallPRO@5`.
   - **Phân loại cấp ảnh (`I-AUROC`):** Dòng **`Hybrid Agreement` (`WRN50-2 + DINOv2-S/14`) vẫn giữ `I-AUROC` cao nhất (`99.38%–99.41%`)** nhờ ghép tín hiệu CNN `layer2` và phân tán không gian, nhỉnh hơn `SC203 B+ (B/14)` (`98.51%–98.57%`) và `PatchCore Original 10%` (`98.88%`). Tuy nhiên, báo cáo cũ của dòng Hybrid ghi nhận `hybrid-agreement` đã chọn tham số trên cùng tập test MVTec AD nên mang tính thăm dò, trong khi `SC203 B+ / v3` khóa giao thức trước khi mở 3 tập mù ngoài (`MPDD`, `MVTec LOCO`, `MVTec AD 2`).

---

## 4. Lệnh tái kiểm chứng trên máy local (PowerShell)

```powershell
# 1) Chạy toàn bộ 79 unit test của Repo 1 (patchcore-memory-allocation)
$env:PYTHONPATH = "legacy_handoff\test\patchcore-memory-allocation\src"
py -m unittest discover -s legacy_handoff\test\patchcore-memory-allocation\tests -v

# 2) Chạy script bảo chứng liên repo & xuất 3 artifact đối chứng
py patchcore_control/verify_patchcore_control.py

# 3) Chạy unit test cho suite đối chứng patchcore_control
py -m pytest -v patchcore_control/tests

# 4) Kiểm tra toàn vẹn hợp nhất sc203_bplus (111/111 SHA-256, khóa Stage 4/7, số liệu & links) và unit tests Stage 6-8C
py sc203_bplus/verify_repo_integrity.py
py -m pytest -v sc203_bplus/tests/test_stage8c_patch.py sc203_bplus/tests/test_stage8_paper_closure.py sc203_bplus/tests/test_stage8_cross_family.py sc203_bplus/tests/test_stage7_v3_optim.py sc203_bplus/tests/test_stage6_v3_geometry.py
```
