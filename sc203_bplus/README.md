# `sc203_bplus` — SC203 B+ (`adaptive-INT8`) & `v3` (`2D-DCT-INT4`)

Mô hình chính của dự án SC203: nén không gian con PCA cố định ngưỡng phương sai ($\tau = 0.99$) trên backbone **DINOv2-B/14-reg4** đóng băng (`392×392` + `784×784`, blocks `5..8`, head-free) bằng đối ngẫu không gian bù thích nghi (`adaptive top/minor`), lượng tử hóa **INT8** (`SC203 B+`) hoặc xoay **2D-DCT + Packed INT4** (`v3`), và tái trực chuẩn QR lúc nạp lên GPU.

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
| :--- | :--- |
| `features.py`, `subspace_codec.py`, `ablation_heads.py`, `datasets_extra.py`, `metrics.py`, `checkpointing.py`, `visualization.py` | Mã nguồn lõi của pipeline `SC203 B+` và `v3 2D-DCT-INT4`. |
| `runners/` | Các script điều phối thực nghiệm Stage 0 → Stage 5 (`stage0_setup.py` → `stage5_posthoc_mechanism_and_qr.py`). |
| `tests/test_sc203_bplus.py` | Bộ unit test toán học và kỹ thuật (chạy CPU `< 10s`). |
| `SC203_Colab_Setup.ipynb` & `build_colab_bundle.py` | Notebook chạy trên Google Colab (L4/T4) và script đóng gói `sc203_colab_bundle.zip`. |
| `docs/` | Toàn bộ báo cáo tổng kết và nhận xét riêng của dòng `SC203 B+ / v3`: |
| ├── `docs/BAO_CAO_DE_HIEU_SC203.md` | Báo cáo tóm tắt dễ hiểu (bài toán, 4 giả thuyết `H1–H4`, kết quả). |
| ├── `docs/TONG_KET_SC203_BPLUS_FINAL.md` | Báo cáo kỹ thuật tổng hợp đầy đủ (Stage 0 → Stage 5). |
| ├── `docs/STAGE1_BOOTSTRAP_REAUDIT.md` | Báo cáo rà soát lại bộ bootstrap Stage 1. |
| ├── `docs/STAGE2_CHECKPOINT_REPORT.md` | Báo cáo ablation Stage 2 và khóa Pre-Blind. |
| ├── `docs/STAGE3_STAGE4_FINAL_REPORT.md` | Báo cáo tổng hợp Stage 3 (robustness/profiling) & Stage 4 (Blind Holdout). |
| └── `docs/POSTHOC_MECHANISM_AND_QR_REPORT.md` | Báo cáo giải mã cơ chế MVTec AD 2 & QR ablation (Stage 5). |
| `results/` | Toàn bộ kết quả định lượng chính thức (CSV/JSON) từ lượt chạy chốt (`protocol_v3.json`, `stage0`–`stage4`, `posthoc_*`). *(Các hình ảnh `.png` trong `results/figures/` và dữ liệu bản đồ định tính trong `results/qualitative_maps/` chỉ lưu cục bộ, không push lên Git.)* |

## Chạy Unit Test & Đóng gói Bundle

```powershell
py -m pytest -v sc203_bplus/tests/test_sc203_bplus.py
py sc203_bplus/build_colab_bundle.py
```
