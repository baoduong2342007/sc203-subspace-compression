# Ghép coreset và centroid trong Hybrid Agreement Compact

**Mix-DINO giảm 13,07% dung lượng bank so với Compact.** AU-PRO@5% cho lỗi nhỏ tăng 0,46 điểm phần trăm và Image AUROC giảm 0,10 điểm. **Mix-All giảm 28,79% dung lượng bank**, với Image AUROC giảm 0,36 điểm và AU-PRO cho lỗi nhỏ giảm 0,40 điểm.

## Chất lượng và dung lượng lưu trữ

| Cấu hình | Bank (KiB/lớp) | Image AUROC (%) | AU-PRO@5% lỗi nhỏ (%) | AU-PRO@30% (%) |
|---|---:|---:|---:|---:|
| Amazon PatchCore FP32 10% | 60.690,67 | 98,88 | 62,82 | 92,87 |
| Compact | 582,82 | 99,37 | 77,82 | 95,07 |
| Coreset-Coarse | 541,60 | 99,30 | 77,82 | 95,07 |
| Lloyd-Coarse | 527,70 | 99,03 | 77,82 | 95,07 |
| EMeans-Coarse | 527,92 | 99,03 | 77,82 | 95,07 |
| Mix-Coarse | 538,78 | 99,13 | 77,82 | 95,07 |
| Mix-Coarse-Wide | 573,68 | 99,18 | 77,82 | 95,07 |
| Mix-Fine | 535,25 | 99,37 | 77,14 | 95,05 |
| Mix-WRN | 491,21 | 99,13 | 77,14 | 95,05 |
| Mix-DINO | 506,63 | 99,26 | 78,29 | 95,05 |
| Mix-Coarse-DINO | 462,59 | 99,01 | 78,29 | 95,05 |
| Mix-Fine-DINO | 459,05 | 99,26 | 77,42 | 94,91 |
| Mix-All | 415,02 | 99,01 | 77,42 | 94,91 |

Cả bảng dùng seed 0 và trung bình đều 15 lớp trên 1.725 ảnh test MVTec AD. Amazon là đối chứng có sẵn trong báo cáo nhóm. Bank bao gồm metadata và hiệu chỉnh theo lớp. Hai encoder FP16 dùng chung có kích thước khoảng 49,99 MiB. [Đối chứng Amazon](../KET_QUA_CHAY/04_hybrid_reports_results/all-configurations.csv) · [Kết quả từng lớp](../KET_QUA_CHAY/04_hybrid_reports_results/ensemble-quality.json).

## Các cách phối hợp

- WRN fine góp vào heatmap, WRN coarse góp vào điểm cấp ảnh, còn DINOv2 mid và deep góp vào cả hai. Coreset-Coarse giữ 512 prototype đầu bank coarse gốc. Hai đối chứng Lloyd và e-means thay chúng bằng 512 centroid fit trên cùng mẫu đặc trưng bình thường.
- Các nhánh WRN mang tên Mix dùng 384 prototype gốc và 128 centroid e-means. Mix-Coarse-Wide dùng 576 prototype gốc và 128 centroid. Mỗi nhánh DINOv2 mang tên Mix dùng 512 prototype gốc và 256 centroid e-means.
- Tất cả biến thể dùng lượng tử hóa 4 bit với scale gốc của từng nhánh và định dạng nén lossless của Compact. Trọng số phối hợp giữ theo Hybrid Agreement. Các nhánh thay đổi được hiệu chỉnh trên split calibration bình thường.
- Mỗi lớp lấy tối đa 48 ảnh từ split build bình thường và tối đa 8.192 patch mỗi nhánh để fit centroid. Mẫu này dùng chung giữa Lloyd và e-means. Bản e-means PyTorch dùng 3 epoch EMA, cosine decay, tách cụm để hồi sinh centroid ít được dùng và một lượt gán toàn bộ để chốt centroid. Lloyd dùng 4 lượt cập nhật toàn bộ. [Bài báo e-means](https://arxiv.org/abs/2611.09501v1).
- Chín cấu hình được chấm trực tiếp. Ba cấu hình Mix-Fine, Mix-Coarse-DINO và Mix-Fine-DINO dùng lại score và heatmap của các thành phần đã chấm. Các bank DINO dùng chung được kiểm tra từng byte, rồi cả điểm ảnh và heatmap của từng bản ghép được kiểm tra qua pipeline hoàn chỉnh trên một ảnh mỗi lớp.

Với 512 centroid coarse, Lloyd đạt Image AUROC 99,0305% và e-means đạt 99,0273%. Thời gian fit trung vị lần lượt là 66,4 và 157,8 ms trên bộ patch cỡ này với hai bản triển khai PyTorch.

Với Mix-DINO, bootstrap ghép cặp theo lớp với 10.000 lượt lấy mẫu cho chênh lệch Image AUROC −0,105 điểm phần trăm, khoảng 95% [−0,241, −0,016], và chênh lệch AU-PRO@5% lỗi nhỏ +0,465 điểm, khoảng 95% [+0,124, +0,809]. Các số này mô tả phép so sánh thăm dò trên một seed.

## RAM, VRAM và độ trễ suy luận

| Cấu hình | VRAM model tăng thêm khi nạp bank (MiB) | Đỉnh VRAM cấp phát (MiB) | Đỉnh RAM RSS (MiB) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Compact | 3,42 | 97,79 | 1.783,63 | 147,37 | 186,73 |
| Mix-DINO | 2,67 | 97,04 | 1.783,67 | 147,39 | 176,71 |
| Mix-All | 2,56 | 97,37 | 1.783,88 | 137,27 | 182,07 |

Đo batch 1 trên RTX 5070 Laptop, với 3 ảnh làm nóng và 10 ảnh đo mỗi lớp. Bảng là trung vị của 15 lớp. RAM là peak RSS lấy mẫu mỗi 10 ms. VRAM dùng bộ đếm cấp phát của PyTorch. Cả ba cấu hình có đỉnh giữ chỗ 116 MiB. Mix-DINO giảm 0,75 MiB VRAM khi nạp bank và 0,75 MiB ở đỉnh suy luận. Mức giảm chính nằm ở dung lượng bank trên đĩa, còn RAM của tiến trình tương đương trong phiên đo. [Số đo ba cấu hình trên 15 lớp](../KET_QUA_CHAY/04_hybrid_reports_results/ensemble-resources-finalists.json).

Đo thêm đủ 12 cấu hình trên bottle, cable, screw và wood. Đỉnh VRAM cấp phát ở lần đo này dao động 96,99–98,58 MiB, và trung vị peak RSS theo cấu hình nằm trong khoảng 1.785,64–1.786,15 MiB. [Số đo đủ 12 cấu hình](../KET_QUA_CHAY/04_hybrid_reports_results/ensemble-resources-screen.json).

## Tái lập

Chạy từ thư mục `patchcore-hybrid-agreement`. Cài môi trường CUDA theo README, rồi dùng dữ liệu MVTec AD và cache mask của nhóm.

```powershell
$paths = @('--data','../../PatchCore/data/mvtec_ad','--cache','../patchcore-compression/cache','--output','outputs/ensemble')
.venv/Scripts/python.exe benchmark_ensemble.py @paths
.venv/Scripts/python.exe benchmark_ensemble.py @paths --phase compose
.venv/Scripts/python.exe benchmark_ensemble.py @paths --phase profile --categories bottle cable screw wood --profile-name profile-screen.json
.venv/Scripts/python.exe benchmark_ensemble.py @paths --phase profile --methods compact mix-dino mix-all --profile-name profile-finalists.json
.venv/Scripts/python.exe predict.py --category screw --bank-file outputs/ensemble/banks/mix-dino/screw.zip --image ../../PatchCore/data/mvtec_ad/screw/test/scratch_head/000.png --output outputs/mix-dino-screw.npy
```
