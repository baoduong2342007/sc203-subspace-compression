# 50 cấu hình Hybrid trên MVTec AD

**Compact + Fine-Context dẫn đầu trên tập chọn và tăng hai chỉ số chính trên 859 ảnh giữ lại.** Image AUROC tăng 0,044 điểm phần trăm và AU-PRO@5% cho lỗi nhỏ tăng 0,499 điểm. AU-PRO@30% giảm 0,238 điểm. Đỉnh VRAM cấp phát trong lần đo là 97,79 MiB ở cả hai cấu hình.

## Kết quả

| Cấu hình | Bank (KiB/lớp) | Held-out I-AUROC (%) | Held-out Small AU-PRO@5 (%) | Held-out AU-PRO@30 (%) | I-AUROC / Small AU-PRO@5 trên cả 1.725 ảnh (%) |
|---|---:|---:|---:|---:|---:|
| Hybrid Agreement Compact | 582,82 | 99,278 | 75,881 | 94,809 | 99,366 / 77,824 |
| **Compact + Fine-Context** | 582,96 | **99,322** | **76,380** | 94,571 | **99,429 / 78,379** |
| Coreset-Coarse + DINO-Consensus | **541,74** | 99,131 | 76,128 | 94,757 | 99,269 / 78,139 |
| Compact + Subspace-Residual | 617,99 | 99,273 | 76,048 | **94,812** | 99,381 / 78,028 |

Bootstrap ghép cặp theo 15 lớp, 10.000 lượt lấy mẫu, cho Fine-Context trên held-out khoảng 95% **[−0,011; +0,108] điểm** ở Image AUROC và **[+0,091; +0,871] điểm** ở chỉ số lỗi nhỏ. Tín hiệu tăng rõ hơn ở định vị lỗi nhỏ. [Điểm từng lớp và đầy đủ bốn chỉ số](../KET_QUA_CHAY/04_hybrid_reports_results/search-50-evaluation.json).

## 50 phương án

Mỗi cơ chế chấm điểm được ghép với đủ 10 bank. Các bank gồm Compact, Coreset-Coarse, Lloyd-Coarse, EMeans-Coarse, Mix-Coarse, Mix-Fine, Mix-WRN, Mix-DINO, Mix-Coarse-DINO và Mix-All. Cấu hình Hybrid Agreement Compact nguyên bản được đo riêng làm mốc. Đầu ra của mốc khớp với benchmark Hybrid trước đó.

| Cơ chế | Thành phần chấm điểm |
|---|---|
| Fine-Context | Kết hợp bản đồ WRN fine với hai bản đồ DINOv2, ưu tiên WRN fine và DINO mid. Tăng tỷ trọng WRN coarse ở điểm cấp ảnh. |
| DINO-Consensus | Dùng thêm điểm đồng thuận dạng minimum giữa hai nhánh DINOv2 cho điểm ảnh và heatmap. |
| Spatial-Retrieval | Thêm truy hồi cosine trong lân cận vị trí, dùng prototype trích từ ảnh bình thường bằng DINOv2. |
| Subspace-Residual | Thêm khoảng cách tái tạo PCA rank 48 từ patch DINOv2 của ảnh bình thường. |
| Retrieval-Plus-Subspace | Dùng cùng lúc nhánh truy hồi theo vị trí và nhánh PCA residual. |

Nhánh PCA lấy ý tưởng từ SubspaceAD. Nhánh truy hồi theo vị trí lấy ý tưởng từ RAD. Hai nhánh là các triển khai thích ứng dùng DINOv2 của nhóm. Checkpoint DINOv3 chưa được dùng vì máy chủ tải bị chặn trong lần chạy này. [AnomalyDINO](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) · [SubspaceAD](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) · [RAD](https://arxiv.org/abs/2601.22763).

Nhánh bổ sung được fit bằng tối đa 48 ảnh bình thường mỗi lớp từ split build. Hệ số chuẩn hoá dùng split calibration bình thường. Tập test cũ được chia theo loại lỗi thành **866 ảnh chọn cấu hình** và **859 ảnh giữ lại**. Chỉ ba cấu hình đã chọn được mở điểm trên phần giữ lại. Bảng toàn bộ 1.725 ảnh có phần đã dùng để chọn. MVTec AD cũng đã được dùng trong các thí nghiệm trước của nhóm. [Bảng xếp hạng 50 phương án](../KET_QUA_CHAY/04_hybrid_reports_results/search-50-ranking.csv) · [Điểm trên tập chọn](../KET_QUA_CHAY/04_hybrid_reports_results/search-50-selection.json).

## RAM, VRAM và độ trễ

| Cấu hình | Đỉnh RAM RSS (MiB) | Đỉnh VRAM cấp phát (MiB) | VRAM thêm khi nạp bank (MiB) | Độ trễ p50 (ms) |
|---|---:|---:|---:|---:|
| Hybrid Agreement Compact | 1.787,34 | 97,79 | 3,42 | 76,59 |
| Compact + Fine-Context | 1.786,88 | 97,79 | 3,42 | 70,64 |
| Coreset-Coarse + DINO-Consensus | 1.786,97 | 97,74 | 3,37 | 74,48 |
| Compact + Subspace-Residual | 1.787,63 | 97,87 | 3,50 | 76,30 |

Đo end-to-end trên RTX 5070 Laptop ở batch 1, làm nóng 3 ảnh rồi đo 8 ảnh mỗi lớp. Bảng là trung vị 15 lớp. Đỉnh VRAM giữ chỗ là 116 MiB cho cả bốn. Đo bổ sung đủ 50 cấu hình trên lớp screw với 2 ảnh làm nóng và 4 ảnh đo. [Đo 15 lớp](../KET_QUA_CHAY/04_hybrid_reports_results/search-50-profile.json) · [Đo cả 50 cấu hình trên screw](../KET_QUA_CHAY/04_hybrid_reports_results/search-50-profile-screen.json).

## Tái lập

Lệnh chạy từ thư mục `patchcore-hybrid-agreement` sau khi các bank trong [thử nghiệm Ensemble](10_ENSEMBLE_BENCHMARK.md) đã được tạo.

```powershell
$common = @('--data','../../PatchCore/data/mvtec_ad','--cache','../patchcore-compression/cache','--output','outputs/search-50')
$search = $common + @('--ensemble','outputs/ensemble')
.venv/Scripts/python.exe search_50.py @search --phase cache
.venv/Scripts/python.exe foundation_heads.py @common
.venv/Scripts/python.exe search_50.py @search --phase select
.venv/Scripts/python.exe search_50.py @search --phase rank
.venv/Scripts/python.exe search_50.py @search --phase evaluate
.venv/Scripts/python.exe search_50.py @search --phase profile
.venv/Scripts/python.exe search_50.py @search --phase profile-screen --categories screw
.venv/Scripts/python.exe predict.py --category screw --bank-file outputs/search-50/final-banks/compact__fine-context/screw.zip --image ../../PatchCore/data/mvtec_ad/screw/test/scratch_head/000.png --output outputs/fine-context-screw.npy
```
