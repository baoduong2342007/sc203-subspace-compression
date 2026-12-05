# Fine-Context với DINO bank giữ dạng INT4

Giữ các mã INT4 và scale trên GPU, giải lượng tử hóa trước khi chấm điểm từng nhánh DINOv2. So với việc giữ cả hai ma trận bank FP32 thường trú, cách này giảm **2,62 MiB VRAM cấp phát tại đỉnh** và **76,6% VRAM thường trú của bank**.

| Chế độ | Đỉnh VRAM cấp phát (MiB) | VRAM khi nạp bank (MiB) | Đỉnh VRAM giữ chỗ (MiB) | Đỉnh RAM RSS (MiB) | p50 (ms) |
|---|---:|---:|---:|---:|---:|
| Fine-Context gốc | 97,79 | 3,42 | 116 | 1.786,08 | 54,47 |
| Nội suy 16 kênh | 97,79 | 3,42 | 116 | 1.786,11 | 59,59 |
| **Giữ DINO bank INT4** | **95,17** | **0,80** | 118 | 1.785,93 | 55,37 |
| Ghép nội suy 16 kênh và giữ INT4 | 95,17 | 0,80 | 118 | 1.785,38 | 59,21 |

Tôi chọn chế độ giữ INT4 theo đỉnh VRAM cấp phát, dùng độ trễ p50 để chọn giữa các chế độ đồng hạng. Đỉnh VRAM giữ chỗ tăng 2 MiB và p50 tăng 0,90 ms trong phiên đo này. Các số là trung vị trên 15 lớp MVTec AD, với 3 ảnh làm nóng và 8 ảnh đo mỗi lớp. [Số đo chi tiết](../KET_QUA_CHAY/04_hybrid_reports_results/execution-opt-profile.json).

Hai cấu hình Fine-Context cho điểm từng patch giống từng bit ở cả hai nhánh DINOv2 trên toàn bộ **1.725 ảnh test MVTec AD**. Pipeline hoàn chỉnh cho điểm ảnh và heatmap giống từng bit trên một ảnh kiểm tra mỗi lớp. Trọng số phối hợp, mã lượng tử và scale giữ nguyên. [Kiểm tra từng lớp](../KET_QUA_CHAY/04_hybrid_reports_results/execution-opt-verification.json).

Bank đã chọn nằm tại `outputs/execution-opt/banks`. Có thể chạy qua `predict.py --bank-file`.
