# SC203 — Training-Free Subspace Compression & Anomaly Localization

Kho mã nguồn và kết quả thực nghiệm chính thức của dự án **SC203**: nén bộ nhớ tham chiếu cho bộ dò bất thường công nghiệp *training-free* trên backbone **DINOv2** đóng băng bằng **Adaptive Complement Duality** (`SC203 B+`, INT8) và **Xoay trực giao 2D-DCT + Packed INT4** (`SC203 v3`).

> **Trạng thái repo:** Tập trung hoàn toàn vào mô hình chính `sc203_bplus/` (Stage 0 $\rightarrow$ **Stage 7 `lock_v2: S2`** hoàn chỉnh, hậu bản vá căn chỉnh mask MVTec AD `5e811ba`) và kho lưu trữ tiền nhiệm `legacy_handoff/`. *(Các nhánh thí nghiệm phụ giảm False Positive trên VisA đã dừng sau kết quả âm ở Pilot-4 / Canary-4 và được tách khỏi working tree; vẫn lưu nguyên vẹn trong lịch sử Git `5e811ba` và trên Google Drive.)*

---

## 1. Cấu trúc Thư mục Chính

| Thư mục | Vai trò | Tài liệu & Dữ liệu chính |
| :--- | :--- | :--- |
| **[`sc203_bplus/`](sc203_bplus/README.md)** | **Mô hình chính (`SC203 B+` & `v3`):** đầy đủ Stage 0 $\rightarrow$ **Stage 7 (`lock_v2: S2`)** (49 lớp / 6 bộ dữ liệu), toàn bộ CSV/JSON hậu bản vá đồng bộ từ Google Drive. | [`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](sc203_bplus/docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md), [`stage7_lock_v2_manifest.json`](sc203_bplus/results/stage7_v3_optim/stage7_lock_v2_manifest.json), [`TONG_KET_SC203_BPLUS_FINAL.md`](sc203_bplus/docs/TONG_KET_SC203_BPLUS_FINAL.md), [`AUDIT_REPORT_SC203_FINAL_MODEL.md`](sc203_bplus/docs/AUDIT_REPORT_SC203_FINAL_MODEL.md), [`STAGE6_V3_GEOMETRY_REPORT.md`](sc203_bplus/docs/STAGE6_V3_GEOMETRY_REPORT.md), [`MANIFEST.csv`](sc203_bplus/results/MANIFEST.csv) |
| **[`sc203_v3_v4_experiments/`](sc203_v3_v4_experiments/README.md)** | **Chuỗi đột phá V4 → V14 (Tri-Hybrid ViT+CNN, Dual-Channel Coreset-512 INT4, Heavy-Tail QCal, MaxCal PosHead, GlobalHeadV3, Auto-HFlip):** toàn bộ mã nguồn, unit tests, nhật ký 7 vòng lặp và kết quả **phát triển trên Dev-27** (chọn cấu hình bằng nhãn test Dev, chưa chạy blind): arm `w55` `87.430%` AUPRO@5, `64.098%` Pixel AP, `98.722%` I-AUROC @ `255.8 KiB`. | [`RESULTS_FINAL_OPTIMIZED.md`](sc203_v3_v4_experiments/RESULTS_FINAL_OPTIMIZED.md), [`ITERATION_LOG.md`](sc203_v3_v4_experiments/ITERATION_LOG.md), [`outputs_v14_final_dev27/macro_summary.csv`](sc203_v3_v4_experiments/outputs_v14_final_dev27/macro_summary.csv), [`outputs_v14_final_dev27/bootstrap_verdicts.json`](sc203_v3_v4_experiments/outputs_v14_final_dev27/bootstrap_verdicts.json) |
| **[`patchcore_control/`](patchcore_control/PATCHCORE_CONTROL_REPORT.md)** | **Suite bảo chứng & đối chứng hướng PatchCore:** kiểm toán provenance Repo 1 (`patchcore-memory-allocation@657a6bd`) & Repo 2 (`patchcore-hybrid-agreement@f9bacbe`), đối chiếu codec/1-NN trên CPU và bảng đối chứng chuẩn 15 lớp MVTec AD vs `SC203 B+ / v3`. | [`PATCHCORE_CONTROL_REPORT.md`](patchcore_control/PATCHCORE_CONTROL_REPORT.md), [`patchcore_vs_sc203_mvtec15.csv`](patchcore_control/results/patchcore_vs_sc203_mvtec15.csv), [`pilot_v2_allocation_repro.csv`](patchcore_control/results/pilot_v2_allocation_repro.csv), [`patchcore_verification_report.json`](patchcore_control/results/patchcore_verification_report.json) |
| **[`legacy_handoff/`](legacy_handoff/README.md)** | **Lưu trữ tiền nhiệm (Chặng 0–3, giữ nguyên cấu trúc):** đối chứng PatchCore / Coreset WRN50 / AnomalyDINO, `patchcore-memory-allocation/` (79 unit test + Pilot v2), Hybrid CNN–ViT (`models/`, `patchcore-hybrid-agreement/`), `Multiscale-Subspace v1/v2`, 6 PDF và **30 manifest khóa gốc** cho `build_colab_bundle.py`. | [`legacy_handoff/README.md`](legacy_handoff/README.md), [`00_MUC_LUC_BAO_CAO.md`](legacy_handoff/test/BAO_CAO_TONG_HOP/00_MUC_LUC_BAO_CAO.md), [`07_BAO_CAO_TONG_HOP_HYBRID.md`](legacy_handoff/test/BAO_CAO_TONG_HOP/07_BAO_CAO_TONG_HOP_HYBRID.md) |

---

## 2. Đồng bộ Toàn bộ Kết quả Google Drive (`SC203_FINAL_MODEL`) $\leftrightarrow$ Repo

Toàn bộ kết quả trên Google Drive đã được sắp xếp gọn theo 9 thư mục (`01_reports` $\rightarrow$ `09_stage7_v3_optim`) và đồng bộ đầy đủ vào `sc203_bplus/` (42 artifact Stage 0–6 trong [`sc203_bplus/results/MANIFEST.csv`](sc203_bplus/results/MANIFEST.csv) + 15 artifact Stage 7 ghi SHA-256 trong [`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](sc203_bplus/docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md)):

| Thư mục Google Drive | Link trực tiếp | Vị trí đồng bộ trong Repo |
| :--- | :--- | :--- |
| **`SC203_FINAL_MODEL` (Gốc)** | https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN | `sc203_bplus/` |
| `01_reports/` | https://drive.google.com/drive/folders/1svsnyUAZqDzhbkVUpBXIwQeeoF2ctEGD | `sc203_bplus/docs/` (`STAGE1`–`STAGE5`, `TONG_KET_SC203_BPLUS_FINAL.md`, `BAO_CAO_DE_HIEU_SC203.md`, `AUDIT_REPORT_SC203_FINAL_MODEL.md`) |
| `02_figures/` | https://drive.google.com/drive/folders/1SqRcay36dvjVnSOkmY657Z4-W7XqPjpB | `sc203_bplus/results/figures/` *(gitignored: 4 PNG)* |
| `03_results/` | https://drive.google.com/drive/folders/1G0eYJQprfSIKX15Is6HDJgn9RZgS16Dn | `sc203_bplus/results/*.{csv,json}` *(24 file Stage 0–5)* |
| `04_stage6_v3_geometry/` | https://drive.google.com/drive/folders/1uVrOjNhv30FkmTDhZWQlyRYiNMgNuHpG | `sc203_bplus/results/stage6_v3_geometry/` *(9 CSV/JSON)* + `docs/STAGE6_...` + `figures/stage6_fig_*` |
| `05_submissions_mvtec_ad2/` | https://drive.google.com/drive/folders/1udBjJbrIxxGy5XhOTv8PPEIucV6HCEyX | 4 gói `.tar.gz` (`58.85 GB`) giữ trên Drive; checksum trong `sc203_bplus/results/stage4_ad2_submissions_sha256.json` |
| `06_code_bundles/` | https://drive.google.com/drive/folders/1Af83ZNb-JVArfE9FiAmYJ8TFyWD85bKD | `sc203_colab_bundle_v6_stage6.zip` (`244,595 B`, 47 file — khớp bit-đối-bit `sc203_bplus/sc203_colab_bundle.zip`); giữ nguyên bản `v5_mvtec_fix.zip` (`45` file) để bảo toàn lịch sử |
| `07_caches_and_checkpoints/` | https://drive.google.com/drive/folders/1zD4ZoMZbMud0PaKDW1oBEWsIYSpDvkog | Cache `.npz` & atomic checkpoints giữ trên Drive (không lưu local) |
| `08_backups_and_legacy/` | https://drive.google.com/drive/folders/1cJexz5StoH0kfalocMWWadbORWt8Go6r | `sc203_bplus/results/legacy_snapshots/` (`v1_old`, `v1_pre_blind`) |
| `09_stage7_v3_optim/` | https://drive.google.com/drive/folders/1ZN5wOb3lYy7mtD0DUaKN7eGNoiQ2BhDN | `sc203_bplus/results/stage7_v3_optim/` (`preflight`, `pilot`, `dev27`, `stage7_lock_v2_manifest.json`, `postlock`) + [`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](sc203_bplus/docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md) |

---

## 3. Tóm tắt Kết quả Chính thức (Chuẩn Hậu Bản vá `5e811ba`)

*Metric chính: **AUPRO@0.05** (all regions). Kiểm định thống kê: **paired image-cluster bootstrap 10.000 lần**, biên tương đương **$\pm 0.50\text{ pp}$**. Dev dùng equal-dataset macro (`0.5 × MVTec AD + 0.5 × VisA`).*

| Giai đoạn / Tập dữ liệu | Kết quả chính (`AUPRO@0.05`) & So sánh | Ý nghĩa / Ghi chú |
| :--- | :--- | :--- |
| **Dev-27 — `H1` Full-Rank** | `top_fp16_full` (`1700.9 KiB`): **`84.07%`** (`MVTec 81.83%`, `VisA 86.30%`)<br>`B+ adaptive_int8_full` (`307.8 KiB`): **`84.06%`** (`Δ = −0.004 pp` `[-0.009, +0.001]` **EQUIV**) | Giảm **63.98%** (`eq-macro`) / **64.10%** (`unw27`) byte vs `top-INT8` (**81.90% / 81.97%** vs `FP16`), chất lượng giữ nguyên tuyệt đối. |
| **Dev-27 — `H2` Ngân sách cứng** | **`@256 KiB`:** `B+` **`83.93%`** vs `top-INT8` `83.11%` (**+0.836 pp boot / +0.822 pp CSV WIN**, thắng 19/27 lớp)<br>**`@128 KiB`:** `83.35%` vs `81.36%` (**+2.014 pp boot WIN**)<br>**`@64 KiB`:** `81.59%` vs `77.75%` (**+3.889 pp boot WIN**) | `B+@256` bám sát `FP16 full` (`−0.135 pp` **EQUIV**), còn `top@256` tụt `−0.971 pp` (**LOSS**). |
| **Dev-27 — `H4` (`v3` 2D-DCT-INT4)** | **`full` (`156.1 KiB`, giảm 90.82% `eq` / 90.85% `unw27` vs FP16):** **`83.66%`** (**+0.931 pp WIN** vs `Raw4`, **EQUIV** vs `B+`, `−0.413 pp` vs `FP16` INCONC)<br>**`@64 KiB`:** `v3` **`82.69%`** (**+5.434 pp WIN** vs `Raw4`, **+1.063 pp boot / +1.104 pp CSV WIN** vs `B+ INT8`) | Siêu nén `64 KiB` vượt cả `B+ INT8` lẫn `Raw-INT4`. |
| **Stage 3 — Robustness & L4** | **DINOv2-S/14:** `B+ full` chỉ **`69.8 KiB`** (`−84.3%` vs FP16), **`81.75%`** vs `81.77%` (`@64k`: `81.70%` vs `80.57%`)<br>**`N_build=128`:** sample std `0.057 pp` (`83.78%` vs `83.04%` @256k)<br>**NVIDIA L4:** load `B+@256` **`2.54 ms`** (QR `1.65 ms`), latency `44–58 ms`, VRAM `~234 MiB` | Hoạt động ổn định kể cả khi thiếu ảnh normal (`N=16`) và trên backbone nhỏ. |
| **Stage 4 — Blind Holdouts** *(Full-frame)* | **MPDD (6L):** `H1` **EQUIV** (`−0.014`); `H2@256` **+5.556 pp boot / +5.574 pp CSV WIN** (6/6 lớp thắng AUPRO & AP)<br>**MVTec LOCO (5L):** `H1` **EQUIV** (`−0.031`); `H2@256` **+2.318 pp WIN** (`Struct +3.690`, `Logic +2.502`)<br>**MVTec AD 2 `test_public` (8L):** `H1` **EQUIV** (`−0.025`); `H2@256` **−2.503 pp boot / −2.531 pp CSV LOSS** (`42.50%` vs `45.03%`, nhưng Pixel AP `25.19%` vs `22.58%`)<br>**BTAD (3L mô tả):** `B+@256` `65.21%` vs `top@256` `65.54%` (`−0.33 pp` CSV), Pixel AP `73.12%` vs `68.59%` (**+4.53 pp**) | `H1` **EQUIV** trên 3/3 holdout mới; `H2@256` **WIN** lớn trên MPDD & LOCO; AD 2 là trường hợp đảo chiều đặc trưng được giải mã ở Stage 5. |
| **Stage 5 — Cơ chế AD 2 & QR** | Đối chứng **FP32 cùng hạng** tái tạo khít kết quả `INT8` (`0.00–0.02 pp`); 99% mức tăng AUPRO của `top@256` đến từ vùng `<0.2%` trong khi Pixel AP mất `−2.379 pp`. QR đưa `||Q^T Q - I||_F -> 0` (AUPRO INT8 đổi $\le 0.01\text{ pp}$). | Đảo chiều AD 2 là **Detector Shift** do cắt `top`, không phải lỗi lượng tử; `B+` trung thành hơn với detector gốc. |
| **Stage 6 — Hình học `v3` & Rò rỉ phổ** | Parity `54/54` (`0.0 pp`), identity residual `7.064e-09`; `dct_2d` **EQUIV** `dct_left` & `haar_left` (`Peak/L2`: `0.955 -> ~0.165`); cắt `minor` ở FP32 bảo toàn vượt trội so với cắt `top`. | Xác nhận cơ chế `v3` đến từ xoay trái trực giao dàn đều ngoại lai theo trục chiều $D$. |
| **Stage 7 — Tối ưu `v3` (`lock_v2: S2`)** | **`S2` (Left-DCT + Leakage-aware GPTQ INT4, `+0 byte`, cùng decoder)** vượt **14/14 gate V3.1** (chỉ `S2` pass; giữ `B0` cho B+):<br>• **Dev-27 `@64 KiB`:** **`83.17%`** vs `C0 82.69%` (**`+0.482 pp` obs / `+0.488 pp` boot**, Bonf 97.5% `[+0.300, +0.680]`; `VisA +0.883`, `MVTec +0.080`; `S2−S1 = +0.272 pp`)<br>• **Dev-27 `full` (`155.7 KiB` unw27):** **`83.98%`** (`−0.087 pp` vs FP16 **EQUIV**, MAE theo lớp `0.616 -> 0.140 pp`)<br>• **Post-lock (`NOT BLIND`):** MPDD `full` `−0.248 obs / −0.254 boot` & LOCO-structural `full` `−0.247 obs / −0.246 boot` vs FP16 (thoát `LOSS`); `LOCO-all −0.018`, `AD2@128k −0.241` boot. | Parity `305/305` (`0.000 pp`) với Stage 1 & 4; tỷ số năng lượng rò sau QR giảm `1.751 -> 1.107` @64k; đóng D-05 (`B1` vs `B0`). Xem chi tiết kiểm toán & giới hạn tại [`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](sc203_bplus/docs/STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md). |
| **V4 → V14 — Tri-Hybrid ViT+CNN (`<= 256 KiB` SC3B)** | **`V14_final_w55_autohflip_256k` (`255.79 KiB` max, `27/27` feasible, `0` rank_def):**<br>• **Dev-27 AUPRO@5:** **`87.430%`** (`MVTec 86.428%`, `VisA 88.431%`) — **`+1.232 pp`** `[+1.019, +1.451]` (**WIN**) vs `V7_256k` (`86.183%`), **`+3.324 pp`** `[+2.989, +3.666]` (**WIN**) vs `top_fp16_full` (`autohflip_256k`)<br>• **VisA cùng ngân sách vs V7:** AUPRO@5 INCONCLUSIVE ở 256 KiB (`+0.246`), **EQUIV** ở 128 KiB (`−0.270`), INCONCLUSIVE ở 64 KiB (`−0.658`, thoát `LOSS`); SmallPRO@5 `−0.73/−0.71/−1.55 pp`<br>• **SmallPRO@5:** **`85.969%`** (**WIN** `+1.007 pp` `[+0.545, +1.482]` vs V7) · **Pixel AP:** **`64.139%`** (`autohflip_256k`) · **I-AUROC:** **`98.722%`**<br>• **`@128 KiB`:** **`86.697%`** (**WIN** `+0.697 pp` `[+0.520, +0.877]` vs `V7_128k`, `Pixel AP 62.97%`, `I-AUROC 98.31%`) · **`@64 KiB`:** **`85.837%`** (**EQUIV** `+0.101 pp` vs `V7_64k`) | Ghép `DINOv2` + `DINOv3` + `WideResNet50 L1+L2` với cổng ViT-Agreement chặt, `S_top` Coreset-512 INT4 + `RadNorm`, All-4 Heavy-Tail QCal, `MaxCal PosHead` (`N_cal >= 24`, lưu có điều kiện), `GlobalHeadV3`, và 0-byte `Auto-HFlip`. Chi tiết tại [`RESULTS_FINAL_OPTIMIZED.md`](sc203_v3_v4_experiments/RESULTS_FINAL_OPTIMIZED.md). |

---

## 4. Kiểm chứng Toàn vẹn & Chạy Unit Tests

```powershell
# Kiểm khớp SHA-256 của đủ 42 artifact đã đồng bộ từ Google Drive
py -c "import csv,hashlib,pathlib; R=pathlib.Path('sc203_bplus/results'); rows=list(csv.DictReader((R/'MANIFEST.csv').open())); bad=[r['local_path'] for r in rows if hashlib.sha256((R/r['local_path']).read_bytes()).hexdigest()!=r['sha256']]; assert not bad, bad; print(f'OK {len(rows)}/{len(rows)} files verified')"

# Chạy toàn bộ unit tests của sc203_bplus
py -m pytest -v sc203_bplus/tests

# Chạy kiểm toán & tái tạo kết quả đối chứng hướng PatchCore (CPU-only)
py patchcore_control/verify_patchcore_control.py
py -m pytest -v patchcore_control/tests
$env:PYTHONPATH = "legacy_handoff\test\patchcore-memory-allocation\src"
py -m unittest discover -s legacy_handoff\test\patchcore-memory-allocation\tests -v
```

> *Lưu ý môi trường local:* Trong `sc203_bplus/tests/test_sc203_bplus.py`, 2 test kiểm tra `build_transform` và `run_stage4_blind` import `timm`; trên máy Windows không cài `timm`, 2 test đó báo `ModuleNotFoundError`, còn **38/40** test còn lại (gồm **19/19** `test_stage7_v3_optim.py`, **8/8** `test_stage6_v3_geometry.py`, và **11/13** `test_sc203_bplus.py`) đều pass trên CPU. Đủ **40/40** test pass trong môi trường Colab có `timm`.
