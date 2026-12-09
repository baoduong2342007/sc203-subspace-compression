# Gói baseline SC203 (`11_baseline_package_v1`)

> **Mục đích:** bổ sung các baseline còn thiếu để những kết luận của SC203 đứng vững trước phản biện. Gói gồm:
> - mức sàn (floor);
> - đối thủ dùng **cùng đặc trưng DINOv2** (kNN / coreset, Mahalanobis);
> - đối thủ phía top công bằng (cùng DCT + INT4 + S2);
> - baseline nén lossless;
> - CI theo lớp.
>
> **Trạng thái (08/12/2026):**
> - **Phần CPU đã xong**, toàn bộ dựng lại từ CSV có sẵn. 12 con số đã công bố khớp trong phạm vi ≤ 0.0044 pp; Stage 7 khớp Stage 1 tuyệt đối (0.0 pp).
> - **Phần GPU (Stage 8) đã chạy đủ 27 lớp trên NVIDIA GeForce RTX 5050 Laptop GPU** (máy local, `torch 2.14.1+cu130`):
>   - B/14 mất 1 giờ 37 phút, S/14 mất 21 phút; không còn arm nào `pending`.
>   - 12/12 file lõi đã khóa nguyên vẹn trước và sau khi chạy; không arm nào vượt trần byte, không có NaN.
>   - Kết quả nằm trong `raw_csv/stage8_baselines_rtx5050/`.
> - **Lưu ý về GPU:** các arm Stage 8 chạy trên RTX 5050, còn số SC203 lấy từ CSV Stage 1/7 đo trên L4.
>   - Khi chấm lại các arm đã công bố trên RTX 5050: top FP16 macro lệch 0,0007 pp; S2 @64k lệch +0,10 pp (lớp lệch nhiều nhất 1,05 pp); S/14 C0 @64k lệch −0,05 pp (lớp lệch nhiều nhất 1,36 pp). Nghĩa là các codec INT4 nhạy với sai số số học khi đổi GPU.
>   - Các CI bootstrap ghép cặp trong `stage8_dev27_bootstrap.json` so hai arm của cùng một lần chạy, nên không bị ảnh hưởng. Chi tiết xem `checks.json` và chú thích CROSS-GPU ở Bảng 1.
>
> **Kiểm toán:** 2 vòng với Gemini, 18 phát hiện, tất cả đã kiểm chứng và sửa. Xem [`AUDIT_GEMINI.md`](AUDIT_GEMINI.md).

---

## 1. Kết quả đã có từ phần CPU (Dev-27, equal-macro)

| Cấu hình | Raw KiB (unw27) | ZIP KiB | AUPRO@0.05 | AUPRO@0.30 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top FP16 full (mốc) | 1702.4 | 1572.6 | 84.07 | 95.87 | 56.02 | 97.43 |
| SC203 B+ full | 307.0 | 271.9 | 84.06 | 95.87 | 56.02 | 97.43 |
| SC203 S2 full | 155.7 | *(GPU)* | 83.98 | 95.82 | 55.88 | 97.38 |
| Top INT8 @256k | 254.8 | 228.9 | 83.11 | 95.41 | 52.96 | 96.35 |
| SC203 B+ @256k | 251.4 | 220.8 | 83.93 | 95.84 | 56.09 | 97.47 |
| Top INT8 @64k | 63.8 | 55.7 | 77.75 | 93.48 | 44.99 | 93.13 |
| SC203 B+ @64k | 63.8 | 48.7 | 81.59 | 95.27 | 55.98 | 97.01 |
| SC203 v3 C0 @64k | 64.0 | 52.5 | 82.69 | 95.32 | 55.84 | 97.54 |
| SC203 S2 @64k | 64.0 | *(GPU)* | 83.17 | 95.63 | 56.34 | 97.35 |

**Những điểm mới rút ra:**

1. **AUPRO@0.30** (metric mà các bài báo hay báo) của FP16, B+ và S2 full đều ≈ **95.8–95.9**, nên đối chiếu được với tài liệu. AUPRO@0.05 thấp hơn nhiều với mọi phương pháp (xem Bảng 1b).
2. **Nén lossless ZIP vẫn còn dư địa**:
   - B+ @64k giảm 24% (63.8 → 48.7 KiB).
   - C0 full giảm 19%.
   - FP16 chỉ giảm 8%.

   Vì vậy một bank 64 KiB đã nén ZIP thực chất có thể chứa nhiều cột hơn. Kích thước zstd-19 / LZMA sẽ có sau khi chạy GPU.
3. **Ở 64 KiB, top-INT8 tụt cả I-AUROC** (93.13 so với 97.01 của B+) và Pixel AP (44.99 so với 55.98). Nghĩa là khoảng cách của B+ không chỉ nằm ở AUPRO.
4. **CI theo lớp làm đổi một số kết luận** (Bảng 3b):
   - `B+@256k vs top-INT8@256k`: WIN theo ảnh nhưng **INCONCLUSIVE** theo lớp (BCa `[+0.04, +1.53]`).
   - `top-INT8@256k vs FP16`: LOSS theo ảnh nhưng INCONCLUSIVE theo lớp.
   - `B+@64k vs top-INT8@64k` và `C0@64k vs B+@64k` vẫn **WIN** ở cả hai cách tính.

   Hai loại CI trả lời hai câu hỏi khác nhau, xem chú thích của Bảng 3b.

---

## 2. Các arm Stage 8 (GPU, cùng đặc trưng DINOv2-B/14, cùng split Dev-27 đã khóa)

| ID | Arm (`method`) | Ngân sách | Định nghĩa |
| :-: | :--- | :--- | :--- |
| A0+ | `S2_gptq4`, `C0_dct4`, `Bplus_int8` | 16k, 32k | Codec SC203 ở ngân sách nhỏ mới; đo thêm ZIP / zstd-19 / LZMA-9e cho các bank cũ |
| A1 | `mean_only` | fixed (~3 KiB) | ‖x − μ‖² |
| A2 | `diag_gauss` | fixed (~6 KiB) | Σ(x − μ)² / (var + 1e-3·mean var) |
| A3 | `maha_lw` | fixed (~2.3 MiB) | zᵀPz với P = (Ledoit–Wolf Σ)⁻¹, lưu FP32 |
| A4 | `lw_minor` | 64k, full | Các cột S2 kèm trọng số 1/(λ + λ̄_minor); số byte của trọng số được tính trong trần |
| A5 | `top_S2` (+ `top_fp32_matched` làm oracle) | 16k → full | Phía top dùng cùng DCT-trái + INT4 + S2 (đối thủ công bằng cho H2) |
| A6 | `coreset1pct_knn`, `rand10pct_knn` | fixed (MiB) | Kiểu PatchCore: greedy coreset 1% (chiếu JL d = 128) hoặc lấy ngẫu nhiên 10%, khoảng cách 1-NN |
| A7 | `kmeans_knn` | 16k → 256k | Tâm k-means INT8 (3 seed ở 64k), khoảng cách 1-NN, trong trần byte |
| A8 | `S2_784only`, `S2_392only` | 32k → full | Dồn toàn bộ ngân sách cho một thang |
| A9 | `s14_S2_gptq4` (+ `s14_Bplus_int8`, `s14_C0_dct4` để kiểm parity) | 16k → full | DINOv2-S/14 |

**Quy tắc chung:**
- **Byte:** mọi arm có trần đều tính *toàn bộ* byte của container (MAGIC + header JSON + mean + scale + trọng số + payload), không nén.
- **Không rò dữ liệu:** μ, Σ, PCA, coreset và k-means chỉ được fit trên token build-normal.
- **Hậu xử lý:** giống hệt `score_multiscale_bank` (bilinear lên 224, blur k = 3 σ = 4, trộn 0.4 / 0.6, mtop1p).

## 3. Thống kê

1. **Tổng hợp chính:** equal-dataset macro `0.5·MVTec-15 + 0.5·VisA-12`.
2. **Kiểm định đã khóa:** paired image-cluster bootstrap 10k, biên ±0.50 pp. Với các cặp có arm GPU, `stage8_dev27_bootstrap.json` dùng đúng hàm `compute_category_bootstrap_vectors` của Stage 7.
3. **CI theo lớp (bổ sung):**
   - Stratified paired class bootstrap **BCa** 10k, gia tốc tính theo Davison–Hinkley 5.28.
   - Stratified **sign-flip** permutation 10k.
   - Số lớp Win / Tie / Loss (vùng chết ±0.50 pp) và lớp tệ nhất.

## 4. Cấu trúc gói (để up lên `SC203_FINAL_MODEL/11_baseline_package_v1/`)

```
README.md · AUDIT_GEMINI.md · checks.json
raw_csv/      dev27_per_class_all_arms.csv · dev27_macro_by_arm.csv · holdouts_per_class_all_arms.csv
              bootstrap_stats_summary.csv · stage8_baselines/ (do cell 9 ghi trên Drive)
tables/       table1_dev27_main · table1b_literature_mvtec15 · table2_holdouts
              table3a_ablation_64k · table3b_inference_audit   (.csv + .md)
figures/      fig1_pareto_hero · fig2_multimetric_2x2 · fig3_perclass_delta_64k
              fig4_forest_cis · fig5_ladder_64k                 (.png + .pdf)
provenance/   stage7_runner_4abbeee_vs_9992eac.diff
scripts/      bản sao tier0_tables_figs.py, stats.py, stage8_baselines.py, cell9_stage8_baselines.py
```

## 5. Cách chạy

**Phần CPU** (local, không cần torch; cần `pandas` và `matplotlib`):

```powershell
py sc203_bplus/baselines/tier0_tables_figs.py
```

**Phần GPU** (Colab, NVIDIA L4 hoặc Tesla T4; ước tính chưa đo: L4 ~1.5 giờ cho B/14 + ~0.4 giờ cho S/14, T4 chậm hơn 2–3 lần):

1. Up `bundle/sc203_colab_bundle_v9_stage8.zip` lên `06_code_bundles/`. Nếu sửa code, chạy lại `py sc203_bplus/build_colab_bundle.py` rồi dán SHA-256 mới vào `EXPECTED_BUNDLE_SHA256` của cell 9 và notebook.
2. Trên Colab chọn *File → Upload notebook* với file `sc203_bplus/notebooks/SC203_Stage8_Baselines_Colab.ipynb`. **Đừng** chọn file `.zip` ở bước này.
3. Chọn runtime L4, hoặc T4 nếu không có L4, rồi chạy.
   - Kết quả L4 ghi vào `raw_csv/stage8_baselines/`; kết quả T4 ghi riêng vào `raw_csv/stage8_baselines_t4/`, theo quy ước tách T4 của Stage 7.
   - Trên T4, runner tự chấm lại FP16 full và S2 @64k/full (`stage8_reference_rows.csv`) để đo độ lệch so với số L4 đã công bố. Script CPU sẽ ghi độ lệch này vào `checks.json` và chú thích của Bảng 1.
   - Các CI bootstrap ghép cặp trong `stage8_dev27_bootstrap.json` luôn so sánh hai arm của **cùng một lần chạy**, nên không bị ảnh hưởng bởi việc đổi GPU.
4. Tải thư mục kết quả từ Drive về `sc203_bplus/results/baseline_package_v1/raw_csv/`, rồi chạy lại phần CPU. Script tự nhận thư mục L4 hay `_t4`.

**Kiểm tra:**
- Chạy `py -m pytest sc203_bplus/tests/test_stage8_baselines.py`.
- Có thể chạy `py -m sc203_bplus.runners.stage8_baselines --smoke` (chạy hết mọi arm trên dữ liệu tổng hợp bằng CPU).
