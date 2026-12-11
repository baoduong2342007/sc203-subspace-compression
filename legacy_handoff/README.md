# `legacy_handoff/` — Lưu trữ Tiền nhiệm (Chặng 0–3) & Manifest Khóa Gốc

> [!WARNING]
> **Phân tầng Registry & Cảnh báo Độ chuẩn (`../MODEL_REGISTRY.md`):**
> - **Nhánh tiền nhiệm nhóm — `Tầng 2C [TEAM-SEPARATE]` (`SC203-Gen0-Alloc`, `SC203-Gen1-Hybrid`, `SC203-Gen2-Multiscale`):** Toàn bộ số liệu trong `legacy_handoff/` là **tiền bản vá center-crop MVTec `5e811ba`**; `hybrid-agreement` từng chọn tham số trên tập test MVTec AD (chỉ mang tính thăm dò).
> - **CẢNH BÁO ĐỎ — `Tầng 3C [RED-FLAG / DO-NOT-CITE]` đối với `test/sota-competitors-benchmark/`:** Các kết quả trainable/benchmark cũ (`Dinomaly`, `INP-Former`, `RD4AD`, `SuperSimpleNet`, `RAD-DINOv3`) **TUYỆT ĐỐI KHÔNG dùng để claim trong bài báo chính** vì chạy cắt ngân sách (`max_per_cat=300` trên VisA, `3,500` hoặc `400` steps, cached `bfloat16` không augmentation) hoặc lỗi cấu hình (`SuperSimpleNet` với `adapt_cls_features=False`, sụp hoàn toàn trên `mvtec/screw = 46.34%` I-AUROC). Xem chi tiết tại [`../MODEL_REGISTRY.md`](../MODEL_REGISTRY.md).

> **Lưu ý cấu trúc quan trọng:** Tuyệt đối giữ nguyên cấu trúc thư mục bên trong `legacy_handoff/test/` (không đổi tên hoặc di chuyển các thư mục manifest), vì [`sc203_bplus/build_colab_bundle.py`](../sc203_bplus/build_colab_bundle.py) đọc trực tiếp **30 manifest khóa gốc** (15 MVTec AD + 12 VisA + 3 BTAD) từ đây.

Thư mục này lưu giữ toàn bộ lịch sử nghiên cứu tiền nhiệm dẫn tới kiến trúc `SC203 B+ / v3` ở [`sc203_bplus/`](../sc203_bplus/README.md):
- **Chặng 0–1 (PatchCore nén & Hybrid CNN–ViT):** `Hybrid Mid`, `HAC`, `Mix-DINO`, `Mix-All`, `Mix-Fine` và mở rộng `CG-Mix`.
- **Chặng 2 (Đối chứng SOTA & Multiscale-Subspace `v1 → v2`):** Khảo sát đa thang `392 + 784`, đánh giá 4 phương án (`PA1–PA4`) và đối chứng với `SubspaceAD`, `Dinomaly`, `RAD-DINOv3`, `INP-Former`, `RD4AD`, `SuperSimpleNet`.
- **Chặng 3 (Kiểm toán phản biện & Bàn giao):** Kiểm toán độc lập để phát hiện lỗ hổng tiền xử lý/đối chứng trước khi chuyển sang nhánh thực nghiệm khóa giao thức `sc203_bplus/`.

> **Cảnh báo đồng bộ số liệu:** Các tài liệu trong `legacy_handoff/` phản ánh kết quả **tiền nhiệm (trước `sc203_bplus` và trước bản vá center-crop MVTec AD `5e811ba`)**. Mọi số liệu chuẩn hiện hành của mô hình chính nằm tại [`sc203_bplus/docs/TONG_KET_SC203_BPLUS_FINAL.md`](../sc203_bplus/docs/TONG_KET_SC203_BPLUS_FINAL.md).

## Mục lục Tài liệu & Thư mục Chính

| Đường dẫn | Nội dung |
| :--- | :--- |
| [`00_DOC_TRUOC_TONG_QUAN_CHO_NGUOI_MOI.md`](00_DOC_TRUOC_TONG_QUAN_CHO_NGUOI_MOI.md) | Tài liệu dẫn nhập tổng quan cho Chặng 0–3. |
| [`THAM_DINH_KHOA_HOC_VA_KHA_NANG_CONG_BO_SC203.md`](THAM_DINH_KHOA_HOC_VA_KHA_NANG_CONG_BO_SC203.md) | Thẩm định khoa học & phân tích hướng công bố trước bước ngoặt `sc203_bplus`. |
| [`REVIEW_KET_QUA_VA_BAO_CAO.md`](REVIEW_KET_QUA_VA_BAO_CAO.md) | Báo cáo kiểm toán độc lập chỉ ra các lỗi kỹ thuật cần vá từ chặng cũ. |
| [`HANDOFF_CHO_TEAMMATE.md`](HANDOFF_CHO_TEAMMATE.md) | Tài liệu bàn giao kỹ thuật cho giai đoạn tiếp nối. |
| [`NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md`](NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md) | Ghi chú định hướng kế hoạch tiếp theo. |
| [`models/README.md`](models/README.md) | Gói 5 mô hình Hybrid CNN–ViT đời 1 (`Hybrid Mid`, `HAC`, `Mix-*`). |
| [`test/BAO_CAO_TONG_HOP/00_MUC_LUC_BAO_CAO.md`](test/BAO_CAO_TONG_HOP/00_MUC_LUC_BAO_CAO.md) | Mục lục 15 báo cáo chi tiết (`01`–`14`) cho PatchCore nén, Hybrid, SOTA benchmark & `Multiscale-Subspace v1/v2`. |
| `test/KET_QUA_CHAY/` | Bảng kết quả CSV/JSON và log chạy của các chặng tiền nhiệm. |
| `tai_lieu_pdf/` | 6 báo cáo/slide PDF gốc (`slide-final.pdf`, `KET_QUA_PATCHCORE_5_SEED.pdf`, `PatchCore_KolektorSDD2_Transfer_Report.pdf`, `SOTA_Limitations_PatchCore.pdf`, `SC203___Nén_memory_bank_PatchCore_trên_MVTec_AD.pdf`, `25125009_25125030_25125053_25125080.pdf`). |
| `test/patchcore-memory-allocation/` | Bản tích hợp đầy đủ từ [`MikaelVo639/patchcore-memory-allocation`](https://github.com/MikaelVo639/patchcore-memory-allocation) (`657a6bd`): `src/patchcore_budget/`, 79 unit test, script kiểm toán (`audit_artifacts.py`, `audit_mvtec.py`, `validate_metrics.py`) và gói Pilot v2 (`results/pilot_v2_summary_20261105/`). |
| `test/patchcore-hybrid-agreement/release_provenance/` | Hồ sơ provenance phát hành từ [`MikaelVo639/patchcore-hybrid-agreement`](https://github.com/MikaelVo639/patchcore-hybrid-agreement) (`f9bacbe`): `models_manifest.json` (SHA-256 của 15 bank `.zip` & 2 encoder FP16), `encoders.json` và `upstream_provenance.json`. |

## Vị trí 30 Manifest Khóa Gốc Dùng Chung
- **MVTec AD (15 lớp):** `test/patchcore-compression/cache/*.json`
- **VisA (12 lớp):** `test/sota-competitors-benchmark/data/visa/manifests/*.json`
- **BTAD (3 lớp):** `test/sota-competitors-benchmark/data/btad/manifests/*.json` (trừ `manifest_summary.json`)
