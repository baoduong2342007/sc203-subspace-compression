# PatchCore Hybrid Agreement

Khi chạy `predict.py --compact` hoặc `--bank-file`, chương trình tự dùng gói
`models/encoders-lossless` nếu có. Khi triển khai bản này, chỉ cần mang theo
thư mục encoder nén và các bank sử dụng. Hai encoder được khôi phục về đúng
trọng số FP16 khi nạp. Dùng `--encoder-dir models/encoders` để đo đối chứng.

Mô hình của nhóm kết hợp đặc trưng WideResNet50-2 và DINOv2-S/14 để phát hiện và định vị bất thường công nghiệp. Repo chứa bank seed 0 cho 15 lớp MVTec AD và hai encoder FP16 để suy luận bằng CUDA.

## Kết quả

Trung bình đều 15 lớp và 5 seed trên cùng 1.725 ảnh test MVTec AD, mô hình đạt AU-PRO@5% lỗi nhỏ 78,03%, AU-PRO@30% 95,00% và Image AUROC 99,38%. Bank trung bình 655,49 KiB/lớp, peak VRAM 114,47 MiB và peak RAM 2.041,70 MiB theo giao thức trong báo cáo. Hai encoder đóng gói dùng chung có tổng kích thước khoảng 50 MiB. Bank được đưa vào repo là seed 0, điểm tổng hợp bao gồm các seed 0–4.

Các cấu hình đã được so sánh và lựa chọn trên cùng test MVTec AD. Kết quả mang tính thăm dò. Báo cáo ghi phạm vi đo của từng cấu hình, gồm cả các lượt đo từ feature cache.

[Bảng so sánh đầy đủ](07_BAO_CAO_TONG_HOP_HYBRID.md) · [CSV tổng hợp](../KET_QUA_CHAY/04_hybrid_reports_results/all-configurations.csv) · [Điểm từng lớp và seed](../KET_QUA_CHAY/04_hybrid_reports_results/all-quality.csv) · [Đo tài nguyên](../KET_QUA_CHAY/04_hybrid_reports_results/all-resources.csv)

## Cài đặt

Dùng Python 3.12 và GPU NVIDIA có CUDA. Môi trường benchmark dùng PyTorch 2.7.1+cu128 và RTX 5070 Laptop 8 GB.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Suy luận

Clone repo để lấy các bank và encoder, rồi chạy từ thư mục repo.

```powershell
.venv/Scripts/python.exe predict.py --category screw --image "path/to/mvtec_ad/screw/test/scratch_head/000.png" --output outputs/screw.npy
```

Lệnh xuất điểm bất thường cấp ảnh ra JSON và heatmap float32 224×224 ra file NumPy. Điểm lớn hơn tương ứng mức bất thường cao hơn. Nhãn lỗi cần ngưỡng được hiệu chỉnh từ dữ liệu triển khai. Ảnh đầu vào được resize rồi crop trung tâm theo tỉ lệ 7/8.

Các lớp hỗ trợ gồm bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood và zipper. Dùng bank đúng lớp của ảnh.

Thêm `--compact` để dùng bank INT4/UINT4 nén lossless và giới hạn bộ nhớ tạm khi nội suy đặc trưng WideResNet. Phiên bản này phục hồi mã lượng tử theo đúng thứ tự gốc và nội suy theo nhóm 32 kênh.

```powershell
.venv/Scripts/python.exe predict.py --compact --category screw --image "../../PatchCore/data/mvtec_ad/screw/test/scratch_head/000.png" --output outputs/screw-compact.npy
```

Tạo lại 15 bank compact từ bank gốc bằng `.venv/Scripts/python.exe optimize_banks.py`. [Kết quả kiểm tra chất lượng, đo bộ nhớ và lệnh tái lập](09_COMPACT_BENCHMARK.md).

[Thử nghiệm 12 cấu hình ghép coreset, Lloyd và e-means](10_ENSEMBLE_BENCHMARK.md). Dùng `--bank-file` để chạy một bank đã tạo từ thử nghiệm.

[Thử nghiệm 50 cấu hình với DINOv2, PCA residual và truy hồi theo vị trí](13_SEARCH_50_BENCHMARK.md).

[Tối ưu VRAM Fine-Context bằng DINO bank INT4](11_EXECUTION_OPTIMIZATION.md).

[Đối chiếu 26 cấu hình trên Magnetic Tile Defect](12_MAGNETIC_TRANSFER_BENCHMARK.md).

## Định vị lỗi nhỏ bằng Multiscale-Subspace (`v1` & `v2`: `S/14` · `B/14` · `Dual`)

[Báo cáo đầy đủ `Multiscale-Subspace v2` trên 5 bộ dữ liệu (5 seeds VisA/MVTec, 3 tập mù Kolektor/Magnetic/BTAD, thử nghiệm 4 phương án và kiểm toán mask 512px)](03_MULTISCALE_SUBSPACE_V2_CHI_TIET.md) · **Gói phát hành MIT độc lập:** [multiscale-subspace-public](../multiscale-subspace-public/README.md)

Phiên bản khóa **`Multiscale-Subspace v2`** (`V2_BLOCKS=(5,6,7,8,9)`, `alpha=0,16` co cụm, làm mượt `0,25`, đầu ảnh đôi `GlobalHeadV2` nông `(1,3)` + sâu `(5..9)`, tăng tốc **FP16 TensorCore GEMM**, giữ nguyên **`0 B`** trọng số encoder thêm) đạt trung bình **5 seeds**:
- **`multiscale-subspace-v2-s14`** (`35,31 MiB` encoder FP16, **`131–174 KiB`** bank/lớp, `107,4 MiB` VRAM): **`79,67%`** Small-AUPRO@0.05 (`95,77%` I-AUROC) trên VisA, **`82,46%`** trên MVTec AD (`98,39%`), **`91,69%`** trên KolektorSDD2 (mù), **`48,62%`** trên Magnetic Tile (mù), và **#1 `I-AUROC` (`97,73%`)** trên BTAD (mù).
- **`multiscale-subspace-v2-b14`** (`138,11 MiB` encoder FP16, **`364–468 KiB`** bank/lớp, `248,3 MiB` VRAM): **`81,98%`** Small-AUPRO@0.05 (`96,89%` I-AUROC) trên VisA, **`85,06%`** trên MVTec AD (`99,13%`), **`93,35%`** trên KolektorSDD2 (mù), **`54,79%`** trên Magnetic Tile (mù), và **#1 SmallPRO@5 (`53,16%`) / #1 PRO@30 (`86,23%`)** trên BTAD (mù).
- **`multiscale-subspace-v2-dual`** (`301,47 MiB` encoder FP16, **`489–595 KiB`** bank/lớp): **`56,66%` Pixel AP (`97,24%` I-AUROC)** trên VisA, **`72,82%` (`99,21%`)** trên MVTec AD, và **#1 Pixel AP (`73,11%`)** trên BTAD (mù).

```powershell
$py = "../cg-mix-experiment/.venv/Scripts/python.exe"
& $py predict.py --category pcb2 --bank-file outputs/multiscale-subspace-v2-s14/seed0/pcb2/bank.zip --image ../sota-competitors-benchmark/data/visa/raw/pcb2/Data/Images/Anomaly/000.JPG --output outputs/pcb2-v2-s14.npy
& $py predict.py --category pcb2 --bank-file outputs/multiscale-subspace-v2/seed0/pcb2/bank.zip --image ../sota-competitors-benchmark/data/visa/raw/pcb2/Data/Images/Anomaly/000.JPG --output outputs/pcb2-v2-b14.npy
```

Tái lập đủ 5 seeds trên cả 5 bộ dữ liệu (kể cả `btad`), kiểm tra định vị `512×512`, và tổng hợp báo cáo:

```powershell
foreach ($arch in "s14","b14") {
    foreach ($ds in "visa","mvtec","kolektor","magnetic","btad") {
        & $py benchmark_multiscale_subspace.py --version v2 --arch $arch --dataset $ds --seed 0 1 2 3 4
    }
}
foreach ($ds in "visa","mvtec","kolektor","magnetic","btad") {
    & $py benchmark_multiscale_subspace.py --version v2 --arch b14 --with-dinov3 --dataset $ds --seed 0 1 2 3 4
}
& $py eval_v2_visa_512.py
& $py summarize_multiscale_subspace.py --all
```

## Định vị linh kiện trên VisA PCB

Trên 200 ảnh test `pcb2` ở seed 0, bank căn chỉnh ảnh mẫu tăng Small-AUPRO@0.05 từ 43,99% lên 48,43% và Pixel AP từ 25,65% lên 41,35%. Trên `pcb4`, chia vùng tăng Small-AUPRO@0.05 từ 43,10% lên 46,99% nhưng giảm Pixel AP từ 45,46% xuống 24,78%. Fine-Context có Small-AUPRO@0.05 cao nhất trong các cấu hình đã đo cho `pcb1`, `pcb3` và `candle`. [Kết quả và chi phí từng lượt đối chứng](../KET_QUA_CHAY/04_hybrid_reports_results/visa-localization.csv).

Bank `tiled.zip` dùng bốn vùng ảnh chồng lấn khoảng 22%, kết hợp heatmap từng vùng với heatmap toàn ảnh. Các vùng dùng chung hai bank DINOv2 và được hiệu chỉnh trên ảnh tốt của lớp. Để chạy, truyền đường dẫn `tiled.zip` qua `--bank-file`. Để dựng và đánh giá, dùng các pha `baseline`, `tiled` và `evaluate-tiled` của `benchmark_visa_detail.py`.

Bank `registered.zip` kết hợp hai heatmap DINOv2 với độ lệch màu sau khi căn chỉnh bảng mạch về một ảnh mẫu tốt. Khi không căn chỉnh được, mô hình dùng hai heatmap DINOv2. Mỗi lớp dùng một bank riêng. Image score vẫn dùng ba nhánh coarse, mid và deep của Fine-Context.

Chạy từ thư mục dự án với môi trường benchmark cục bộ có `opencv-python-headless==4.11.0.86`.

```powershell
$py = "../cg-mix-experiment/.venv/Scripts/python.exe"
& $py predict.py --category pcb2 --bank-file outputs/visa-detail448/pcb2/registered.zip --image ../sota-competitors-benchmark/data/visa/raw/pcb2/Data/Images/Normal/0011.JPG --output outputs/pcb2-registered.npy
```

Để tái lập trên cùng manifest và cache mask của VisA, chạy ba pha theo thứ tự. Mỗi lớp có tệp `registered-comparison.json` trong thư mục bank, chứa điểm đối chứng, điểm mới, thời gian và SHA-256.

```powershell
foreach ($phase in "baseline","registered","evaluate-registered") {
    & $py benchmark_visa_detail.py $phase pcb2 pcb3 pcb4 pcb1
    if ($LASTEXITCODE -ne 0) { break }
}
```

## Cấu hình và checkpoint

`config.json` ghi tham số của cấu hình đã huấn luyện. Recipe thực thi tương ứng nằm trong `src/advanced/advanced.py`. Thay đổi recipe cần đánh giá lại và có thể cần dựng lại bank hoặc calibration.

- Map kết hợp fine/mid/deep theo 0,45/0,25/0,30.
- Điểm ảnh kết hợp coarse/mid/deep theo 0,25/0,25/0,50.
- Bank fine dùng đặc trưng WRN layer1+layer2 với UINT4. Bank coarse dùng WRN layer2, UINT4 và calibration normal.
- Bank DINOv2 mid/deep dùng INT4, cosine exact và trộn token block 6/12.
- `models/manifest.json` lưu SHA-256 của từng bank và encoder. CLI xác minh bank và hai encoder trước khi suy luận.

`src/core`, `src/comparison` và `src/advanced` giữ các module phụ thuộc của pipeline thực nghiệm. CLI `predict.py` nạp checkpoint cục bộ. Các đường dẫn dataset và cache mặc định trong những script nghiên cứu cần được thiết lập lại nếu dùng để huấn luyện hoặc tái chạy benchmark.

## Nguồn và điều kiện sử dụng

Mã của nhóm theo MIT. Encoder pretrained và bank tạo từ MVTec AD có nguồn và điều kiện sử dụng ghi trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
