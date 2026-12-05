# 26 cấu hình PatchCore trên Magnetic Tile Defect

**Mix-Fine là cấu hình cân bằng nhất so với Hybrid Agreement Compact trên bộ này.** Image AUROC giữ ở 95,24%, AU-PRO@5% cho lỗi nhỏ tăng **1,35 điểm phần trăm**, AU-PRO@30% tăng **1,20 điểm**, và bank giảm **8,25%**. Đỉnh VRAM cấp phát tăng 0,79 MiB.

## Kết quả nổi bật

| Cấu hình | Image AUROC (%) | Small AU-PRO@5 (%) | AU-PRO@30 (%) | Bank (KiB) | Đỉnh VRAM cấp phát (MiB) | Đỉnh RAM RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid Agreement Compact | 95,24 | 46,15 | 78,44 | 573,80 | 97,79 | 2.092,18 |
| **Mix-Fine** | 95,24 | **47,50** | 79,64 | 526,46 | 98,58 | 2.092,27 |
| Mix-WRN | 94,94 | **47,50** | 79,64 | 481,71 | 98,52 | 2.092,27 |
| **Coreset-Coarse + DINO-Consensus** | **95,36** | 45,43 | 78,22 | 534,00 | 97,73 | 2.096,84 |
| Mix-All | 94,25 | 44,90 | **80,02** | 399,87 | 97,36 | 2.092,28 |
| Mix-Fine-DINO | 94,55 | 44,90 | **80,02** | 444,61 | 97,42 | 2.092,28 |
| DINO-Deep | 93,60 | 42,75 | 73,08 | **158,10** | 84,87 | 1.808,34 |
| Fine-Context | 94,93 | 44,40 | 77,84 | 573,93 | 97,79 | 2.093,43 |
| Fine-Context + DINO bank INT4 | 94,93 | 44,40 | 77,84 | 573,96 | 95,17 | 2.095,81 |

Fine-Context đứng đầu vòng chọn trên MVTec AD. Trên Magnetic Tile, nó thấp hơn Hybrid Agreement Compact 0,31 điểm Image AUROC và 1,75 điểm AU-PRO lỗi nhỏ. Tối ưu giữ DINO bank INT4 tiếp tục giảm **2,62 MiB** VRAM cấp phát so với Fine-Context gốc. Tôi kiểm tra hai pipeline cho điểm ảnh và heatmap giống từng bit trên 10 ảnh Magnetic Tile.

[Bảng đủ 26 cấu hình, gồm độ trễ và đỉnh bộ nhớ](../KET_QUA_CHAY/04_hybrid_reports_results/magnetic-transfer.csv) · [Kết quả chất lượng](../KET_QUA_CHAY/04_hybrid_reports_results/magnetic-quality.json) · [Số đo tài nguyên](../KET_QUA_CHAY/04_hybrid_reports_results/magnetic-profile.json) · [Tối ưu và kiểm tra tương đương trên MVTec AD](11_EXECUTION_OPTIMIZATION.md).

## Dữ liệu và giao thức

- Magnetic Tile Defect lấy từ kho tác giả, revision `cc4eb530b57b9cb7225bf76023873043ffd50655`. Đã đối chiếu Git blob của 1.344 ảnh và 392 mask lỗi trước khi chuẩn bị split. Dữ liệu gồm một loại sản phẩm, với 952 ảnh bình thường và 392 ảnh lỗi thuộc năm dạng. [Kho dữ liệu của tác giả](https://github.com/abin24/Magnetic-tile-defect-datasets.).
- Split cố định seed 0 gồm **610 ảnh bình thường dựng bank**, **152 ảnh bình thường hiệu chỉnh**, và **582 ảnh test** gồm 190 ảnh bình thường cùng toàn bộ 392 ảnh lỗi. Bốn ảnh lỗi Uneven có mask trống ở nguồn được giữ cho Image AUROC. Phần localization dùng 578 ảnh. [Manifest](../KET_QUA_CHAY/04_hybrid_reports_results/magnetic-split.json).
- Các trọng số encoder giữ theo MVTec AD. Mỗi bank, centroid và PCA được fit lại từ ảnh bình thường của Magnetic Tile. Các trọng số phối hợp và số prototype của công thức được chốt từ các vòng trước. Tất cả nhận ảnh toàn khung resize về độ phân giải của encoder, và mask được resize nearest-neighbor toàn khung.
- Bộ đối chiếu có WRN FP32 với 740 prototype, hai bản WRN INT4, Dual-Fusion25, các Hybrids và DINO-only lịch sử, đủ 12 cấu hình Ensemble tính cả Compact đã có, và ba finalist vòng 50 cùng bản Fine-Context INT4. Các biến thể chia sẻ lượt trích đặc trưng để chấm chất lượng. Kích thước bank là số byte thật của mỗi archive, gồm metadata hiệu chỉnh.
- Đo riêng end-to-end trên RTX 5070 Laptop với batch 1, 3 ảnh làm nóng và 10 ảnh đo cố định cho mỗi mô hình. Giải phóng model và tài nguyên allocator giữa các lượt. VRAM là đỉnh cấp phát của PyTorch, RAM là peak RSS. File CSV có cả đỉnh giữ chỗ, VRAM tăng khi nạp bank, p50 và p95.

## Chạy lại

Chạy từ `patchcore-hybrid-agreement` với dữ liệu đã xác minh tại `data/magnetic-tile`.

```powershell
$paths = @('--data','data/magnetic-tile','--output','outputs/magnetic-transfer')
.venv/Scripts/python.exe benchmark_magnetic.py @paths --phase quality
.venv/Scripts/python.exe benchmark_magnetic.py @paths --phase profile
```

Các archive được dựng lại nằm trong `outputs/magnetic-transfer/banks`.
