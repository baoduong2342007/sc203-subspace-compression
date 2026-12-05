# Hybrid Agreement Compact trên MVTec AD

Compact giảm **11,09%** dung lượng bank và **14,24%** đỉnh VRAM cấp phát so với Hybrid Agreement. Bank giữ nguyên mọi prototype và scale sau giải nén. Nội suy WideResNet theo nhóm 32 kênh giới hạn bộ nhớ tạm của phép nội suy bilinear. Hai encoder FP16 và thông số hiệu chỉnh được dùng chung giữa hai phiên bản.

## So sánh chất lượng

| Chỉ số | Amazon PatchCore FP32 10% | Hybrid Agreement | Hybrid Agreement Compact |
|---|---:|---:|---:|
| Bank trung bình (KiB/lớp) | 60.690,67 | 655,51 | 582,82 |
| Image AUROC | 98,88% | 99,37% | 99,37% |
| AU-PRO@5% cho lỗi nhỏ | 62,82% | 77,82% | 77,82% |
| AU-PRO@5% | 70,53% | 79,95% | 79,95% |
| AU-PRO@30% | 92,87% | 95,07% | 95,07% |

Cả ba cột dùng seed 0, trung bình đều 15 lớp, trên cùng tập test 1.725 ảnh. Cột Amazon dùng kết quả trong [báo cáo đối chứng của nhóm](../KET_QUA_CHAY/04_hybrid_reports_results/all-configurations.csv). Chi phí lưu trữ ở bảng là kích thước bank và dữ liệu hiệu chỉnh, với encoder dùng chung khoảng 49,99 MiB cho mỗi cấu hình Hybrid Agreement.

Điểm từng ảnh và heatmap FP32 224 × 224 của hai cấu hình Hybrid Agreement khớp từng bit trên toàn bộ 1.725 ảnh. Mỗi lớp có một cặp kiểm tra qua hai pipeline hoàn chỉnh. Các ảnh còn lại dùng chung lượt chạy encoder sau khi đối chiếu trọng số encoder, sau đó chạy riêng khâu xử lý đặc trưng, tìm láng giềng và sinh heatmap. [Kết quả từng lớp](../KET_QUA_CHAY/04_hybrid_reports_results/compact-validation/quality.json).

## RAM, VRAM và độ trễ

| Chỉ số | Hybrid Agreement | Compact | Thay đổi |
|---|---:|---:|---:|
| Đỉnh VRAM cấp phát (MiB) | 114,47 | 98,17 | −14,24% |
| Đỉnh VRAM giữ chỗ (MiB) | 136,00 | 116,00 | −14,71% |
| Đỉnh RAM suy luận (MiB) | 1.788,00 | 1.781,10 | −0,39% |
| Đỉnh RAM khởi động (MiB) | 1.869,77 | 1.773,80 | −5,13% |
| Độ trễ p50 (ms) | 113,11 | 77,43 | −35,68 ms |
| Độ trễ p95 (ms) | 153,22 | 108,70 | −44,51 ms |

Đo cục bộ trên RTX 5070 Laptop với PyTorch 2.7.1+cu128. Suy luận dùng batch 1, 5 ảnh làm nóng và 20 ảnh cố định mỗi lớp. Bảng dùng trung vị của 15 giá trị theo lớp. Đo khởi động từ lúc nạp bank và encoder đến hết ảnh đầu tiên, trên lớp đầu tiên. RAM là peak RSS được lấy mẫu mỗi 10 ms. Độ trễ gồm đọc ảnh đến xuất heatmap trên CPU. Hai cấu hình chạy nối tiếp trong hai tiến trình độc lập, nên số độ trễ phản ánh phiên đo này. [Kết quả bản gốc](../KET_QUA_CHAY/04_hybrid_reports_results/compact-validation/original.json) · [Kết quả Compact](../KET_QUA_CHAY/04_hybrid_reports_results/compact-validation/compact.json).

## Tái lập

Chạy từ thư mục `patchcore-hybrid-agreement` với môi trường CUDA theo README và dữ liệu MVTec AD của nhóm.

```powershell
.venv/Scripts/python.exe optimize_banks.py
.venv/Scripts/python.exe benchmark_compact.py --data "../../PatchCore/data/mvtec_ad" --cache "../patchcore-compression/cache" --output "reports/results/compact-validation"
.venv/Scripts/python.exe predict.py --compact --category screw --image "../../PatchCore/data/mvtec_ad/screw/test/scratch_head/000.png" --output outputs/screw-compact.npy
```
