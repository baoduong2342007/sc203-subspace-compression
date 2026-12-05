# `visa_fp_lab` — Cải tiến SC203 để giảm False Positive trên VisA

Thư mục độc lập hoàn toàn với `sc203_bplus/` và `LUOT_CHAY_4/`, được thiết kế sau phiên phân tích dữ liệu định lượng (`visa__macaroni2_maps.npz` + `stage1_h1_h2.csv`) và phản biện 2 vòng cùng Codex (`gpt-6.2-astra`).

## 1. Chẩn đoán 5 nguyên nhân gốc gây False Positive rất lớn trên VisA

1. **Lệch phân bố đuôi điểm bình thường giữa nền, vật thể và chi tiết phức tạp:**
   - Trên `macaroni2`, phân vị `99.95%` của pixel bình thường (`3.154`, ~25 px/ảnh — bằng đúng kích thước cả lỗi trung vị `24 px`!) vượt luôn **trung vị của pixel lỗi thật (`3.023`)**.
   - Trên heatmap `sample_000_good.png`, toàn bộ thân mì bình thường phát sáng tím–cam (residual cao gấp 3–5× nền đen) và tạo điểm nóng giả ở đầu cong / mép ảnh.
2. **Một không gian con tuyến tính toàn cục cho đa trạng thái hình học & linh kiện PCB:**
   - Global PCA tối thiểu hóa sai số tái tạo trung bình trên toàn bộ patch (70–85% là nền đồng nhất), không có cơ chế cân bằng đuôi trên giữa đầu mì, bóng đổ, chữ in lụa PCB, mối hàn và nền.
3. **Lệch kích thước lỗi so với độ phân giải và bộ gộp điểm ảnh (`mtop1p`):**
   - Lỗi `macaroni2` trung vị chỉ `24 px` (`0.058%` ảnh `224×224`), trong khi `mtop1p` lấy trung bình **502 pixel** (gấp **21×** lỗi). Riêng đổi pooling `502 -> 100` đã đẩy `I-AUROC` từ `88.89% -> 91.09%` (`v2`: `87.07% -> 92.68%`) và giảm `FPR@95TPR` từ `40% -> 33%`.
4. **Biên độ chuẩn đặc trưng (`||u||^2`) đi thẳng vào residual:**
   - $e = \|u\|^2 \|(u/\|u\|)Q\|^2$ với `norm=False` khiến các vùng tương phản mạnh (mép vật thể, bóng lóa) tự động có điểm cao dù lệch góc rất nhỏ.
5. **Điểm nóng sát viền ảnh (border blobs):**
   - Stage 0 đo chính xác tỉ lệ tụ tập của top-k pixel bình thường ở vòng viền 1-patch trên lưới gốc (`28×28`, `56×56`) so với sau upsample/blur để xử lý đúng tầng gốc (bằng `split_border_ring` hiệu chuẩn riêng thay vì cắt mù viền).

## 2. Cấu trúc thư mục `visa_fp_lab/`

| Tệp | Vai trò |
| :--- | :--- |
| `VisA_FP_Improvement_Lab.ipynb` | Notebook Colab chạy tuần tự Stage 0 → Stage 4 (L4 / T4 GPU). |
| `features.py` | Trích xuất DINOv2-reg4 streaming ra FP16 memmap (chống OOM RAM), hỗ trợ `raw / block_ln / block_ln_l2`, `square / aspect`, và kiểm tra chống rò rỉ split (`build / calibration / test`). |
| `calibration.py` | `KMeansRouter` (lượng tử INT8, tự hiệu chuẩn nhiệt độ `T` cho soft top-3) + `ConditionalCalibrator` (`iqr`, `upper95`, `survival`, `split_border_ring`, `soft_multihead`, co cụm Empirical-Bayes theo cả số token & số ảnh phân biệt). |
| `detectors.py` | 4 họ detector: `GlobalPCADetector` (plain/whitened/relative + năng lượng song song `e_para`), `LocalMixturePCADetector` (Adaptive Duality theo từng cụm + hard/soft top-3), `StratifiedCoresetKNNDetector` (lấy mẫu phân tầng theo cụm -> chiếu 64D farthest-first -> INT8 bank 2048/4096 tìm kiếm kNN chính xác theo chunk), và `score_intra_image_self_reference`. |
| `metrics.py` | Đo chính xác `Pixel AP`, `Pixel F1-max`, `AUPRO@0.05`, `Image AUROC`, `FPR@95TPR` và quét pooling `top25/50/100/502`. |
| `diagnostics.py` | Kiểm định `border_artifact_audit`, `normal_defect_tail_audit`, `route_tail_audit`, và xuất lưới ảnh so sánh `Normal-Calibrated z` (`z=1.0 @ 1% normal FPR`). |
| `pipeline.py` | Điều phối trọn bộ Stage 0 → Stage 4, tự tách báo cáo `PILOT_4` và `NON_PILOT_8` để chống lạc quan giả. |
| `manifests/visa/*.json` | 12 manifest khóa gốc từ SC203 (đảm bảo so sánh 1:1 công bằng với `LUOT_CHAY_4`). |
| `tests/test_visa_fp_lab.py` | Bộ unit test kiểm chứng đối ngẫu `top/minor`, cân bằng đuôi hiệu chuẩn, chunked kNN vs dense, lưới chữ nhật, và chặn rò rỉ split. |
| `build_visa_lab_bundle.py` | Đóng gói `visa_fp_lab_bundle.zip` để tải lên Google Drive chạy Colab. |

## 3. Cách chạy nhanh trên Google Colab

1. Chạy `py visa_fp_lab/build_visa_lab_bundle.py` (đã tạo sẵn `visa_fp_lab/visa_fp_lab_bundle.zip`).
2. Tải `visa_fp_lab/visa_fp_lab_bundle.zip` lên Google Drive tại `/MyDrive/SC203_VISA_FP_LAB/visa_fp_lab_bundle.zip`.
3. Mở `visa_fp_lab/VisA_FP_Improvement_Lab.ipynb` trên Google Colab (chọn GPU `L4` hoặc `T4`) và chạy lần lượt **Cell 1 → Cell 7**.
