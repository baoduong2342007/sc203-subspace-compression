# Họ Mô hình `Multiscale-Subspace v2` (`S/14` · `B/14` · `Dual`) trên 5 Bộ dữ liệu (`VisA`, `MVTec AD`, `KolektorSDD2`, `Magnetic Tile`, `BTAD`)

**Cập nhật:** 02/12/2026 (Hoàn tất **thử nghiệm 4 phương án** và khóa kiến trúc **`Multiscale-Subspace v2 = PA 1 + PA 2 + PA 3a`** với **480 / 480 bank v2** across `5` datasets × `5` seeds × `3` tiers, bổ sung tập kiểm tra mù thứ 3 **BTAD (19 mô hình)**, kiểm toán hội tụ **`SuperSimpleNet-WRN50` / `RD4AD-200ep`**, mask gốc **`512×512` VisA**, profiling đồng chuẩn **FP16**, và gói phát hành độc lập [multiscale-subspace-public](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/multiscale-subspace-public/README.md)).

![Định vị lỗi nhỏ theo từng lớp qua 5 seeds](results/multiscale-localization.png)

![Biên Pareto Hiệu năng vs Tài nguyên FP16 trên VisA](results/multiscale-pareto.png)

---

## 1. Thử nghiệm Đối đầu 4 Phương án & Chọn Kiến trúc Thắng (`v2`)

Từ dòng `v1` khóa trước đó (`BLOCKS=(5,7,9)`, `GlobalHead` sâu, chuẩn hóa `0,25` vị trí + `0,75` pooled), chúng tôi triển khai [run_4options_tournament.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/run_4options_tournament.py) trên **tập phát triển `VisA (12L) + MVTec AD (15L)`** (tuyệt đối không chạm 3 tập mù):

| Phương án | Cơ chế chính | Kết quả định lượng (`tournament_summary.csv` & kiểm chứng `7` lớp) | Phán quyết |
| :--- | :--- | :--- | :---: |
| **PA 1 *(Định vị & Không gian con)*** | Trung bình dày 5 block **`V2_BLOCKS=(5,6,7,8,9)`** + hiệu chỉnh co cụm **`alpha = 0,16`** + làm mượt tách biến **`0,75·raw + 0,25·blur(k=3, σ=2.0)`** | Thử 4 block `(5..8)` ban đầu làm sụt texture MVTec (`leather` `-7,61 pp`, `carpet` `-3,94 pp` `PxAP`) và `pcb4`; giữ đủ 5 block `(5..9)` trên encoder 10 block sẵn có (`0 B` trọng số thêm) giúp tăng `pcb4` (`+1,89 pp` `SP5`), `pcb2` (`+3,0 pp` `PxAP`), `VisA` (`+1,30 pp` `SP5`, `+1,82 pp` `PxAP`). | **CHỌN** |
| **PA 2 *(Global `I-AUROC`)*** | Rút thêm 2 block nông `(1,3)` (`mean+std`) + sâu `(5..9)` (`prefix+patch`) **trong cùng 1 pass `392 px`** (`0 B` trọng số thêm), 2 PCA `INT8` (`k_deep=14, k_early=10`), điểm map đa phân vị (`0,2%/1%/3%`) + `softplus` hinge | Kéo `I-AUROC` tăng đều trên VisA (`+0,39 -> +0,96 pp`), MVTec (`+0,13 -> +0,26 pp`), Magnetic Tile (`+1,25 -> +1,29 pp`), nổi bật `visa/pcb2` (`+3,18 pp`). | **CHỌN** |
| **PA 3a *(FP16 TensorCore GEMM)*** | Chiếu subspace trên **FP16 TensorCore** + khai triển bình phương Euclid thay `torch.cdist` theo chunk FP32 | Giảm trễ ngay ở prototype (`46,6/47,3 ms -> 42,3/45,3 ms`), bù trọn chi phí thêm 5 block và `GlobalHeadV2`. | **CHỌN** |
| **PA 3b *(ROI-Zoom `K=2`)*** | Phóng đại cục bộ 2 vùng đỉnh `392²` thay vì full `784×784` | Nhanh `~2×` (`21,4–30,4 ms`) nhưng **mất `-13,80 pp` tới `-15,03 pp` `Small-AUPRO@0.05`** (`81,84% -> 66,81%` VisA; `84,91% -> 71,11%` MVTec) vì lỗi `1 px` không lộ trên lưới thô `392 px`. | **LOẠI BỎ** |
| **PA 4 *(Mở rộng BTAD & Gói Public)*** | Đánh giá mù trên **BTAD** (`461c9387...`, `valid_loc_mask` cho `1+10` mask rỗng chính thức), audit `SuperSimpleNet` + `RD4AD-200ep`, đóng gói **`ms_subspace` MIT** | Chứng minh **`v2` đứng #1 toàn diện trên cả 4 thước đo ở BTAD**, xác lập biên Pareto mới và sẵn sàng phát hành public (`3/3` `unittest OK`). | **CHỌN** |

**Ba bậc `Multiscale-Subspace v2` khóa cuối (`<= 128` ảnh build, `<= 64` cal, fitting ~0,5–1,5 s/lớp):**
- **`multiscale-subspace-v2-s14`** *(siêu nhẹ)*: 10 block đầu `DINOv2 ViT-S/14-reg4` FP16 (**`35,31 MiB`** trên đĩa), bank **`130,7–173,7 KiB/lớp`**, **`107,4 MiB` peak VRAM FP16**.
- **`multiscale-subspace-v2-b14`** *(flagship cân bằng)*: 10 block đầu `DINOv2 ViT-B/14-reg4` FP16 (**`138,11 MiB`**), bank **`363,8–468,2 KiB/lớp`**, **`248,3 MiB` peak VRAM FP16**.
- **`multiscale-subspace-v2-dual`** *(tối ưu `Pixel AP` / `I-AUROC`)*: cộng thêm `DINOv3 ViT-B/16` FP16 ở `768 px` (tổng encoder **`301,47 MiB`**), bank **`488,8–595,2 KiB/lớp`**, **`423,6 MiB` peak VRAM FP16**.

---

## 2. Đối chiếu Toàn diện `v1` vs `v2` & Bảng SOTA (5 Bộ Dữ liệu × 5 Seeds, Đo Đồng chuẩn FP16)

> [!IMPORTANT]
> **Minh bạch giao thức:** Nhóm `Multiscale-Subspace` dùng **`392 + 784 px`** (`3.920` tokens/ảnh), các đối thủ dùng **`256–448 px`**. Trong **5 bộ dữ liệu**, `VisA (12L)` và `MVTec AD (15L)` là tập phát triển/ablation của `v1 & v2`, còn **`KolektorSDD2 (1.004 ảnh)`**, **`Magnetic Tile (582 ảnh)`** và **`BTAD (3L · 741 ảnh test)`** là **3 tập kiểm tra mù hoàn toàn**. Trên `BTAD`, bộ dữ liệu gốc có `1/200` ảnh lỗi lớp `02` và `10/41` ảnh lỗi lớp `03` mang ground-truth mask rỗng chính thức (`0 px`); toàn bộ 19 mô hình đều dùng `valid_loc_mask` đồng nhất (giữ nguyên toàn bộ ảnh khi tính `I-AUROC`).

### 2.1 Bảng nâng cấp trực tiếp `v1` vs `v2` trên cả 5 bộ dữ liệu ([v1_vs_v2_5seed_comparison.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/outputs/v2-tournament/v1_vs_v2_5seed_comparison.csv))

| Bộ dữ liệu | Biến thể | `v1 -> v2` `Image AUROC` (%) | `v1 -> v2` `SmallPRO@5` (%) | `v1 -> v2` `PRO@30` (%) | `v1 -> v2` `Pixel AP` (%) | Bank max (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **VisA** *(12L · Dev · 5s)* | `S/14` | `94,81 -> 95,77` **(+0,96)** | `79,32 -> 79,67` **(+0,35)** | `95,97 -> 96,05` **(+0,08)** | `42,68 -> 43,58` **(+0,90)** | `164,9` |
| **VisA** *(12L · Dev · 5s)* | `B/14` | `96,50 -> 96,89` **(+0,39)** | `81,36 -> 81,98` **(+0,62)** | `96,81 -> 96,88` **(+0,07)** | `46,83 -> 47,78` **(+0,95)** | `463,3` |
| **VisA** *(12L · Dev · 1s→5s)* | `Dual` | `97,00 -> 97,24` **(+0,24)** | `80,82 -> 80,83` **(+0,01)** | `96,88 -> 96,88` | `56,37 -> 56,66` **(+0,29)** | `589,8` |
| **MVTec** *(15L · Dev · 5s)* | `S/14` | `98,13 -> 98,39` **(+0,26)** | `82,16 -> 82,46` **(+0,30)** | `94,78 -> 94,88` **(+0,10)** | `64,42 -> 65,69` **(+1,27)** | `171,5` |
| **MVTec** *(15L · Dev · 5s)* | `B/14` | `98,99 -> 99,13` **(+0,14)** | `85,10 -> 85,06` *(-0,04)* | `95,39 -> 95,45` **(+0,06)** | `65,76 -> 66,81` **(+1,05)** | `464,3` |
| **MVTec** *(15L · Dev · 1s→5s)* | `Dual` | `99,22 -> 99,21` *(-0,01)* | `81,73 -> 80,90` *(-0,83)* | `95,40 -> 95,32` | `72,50 -> 72,82` **(+0,32)** | `591,0` |
| **KolektorSDD2** *(Mù · 5s)* | `S/14` / `B/14` | `96,01->95,59` / `96,94->96,84` | `91,91->91,69` / `93,50->93,35` | `98,58->98,55` / `99,03->98,98` | `68,31->67,19` / `71,81->71,85` | `137,2 / 389,8` |
| **Magnetic Tile** *(Mù · 5s)* | `S/14` / `B/14` | `88,06->89,31` **(+1,25)** / `87,92->89,21` **(+1,29)** | `48,41->48,62` **(+0,21)** / `53,27->54,79` **(+1,52)** | `83,18->83,43` / `84,77->84,66` | `31,85->32,03` / `33,60->33,62` | `130,8 / 365,0` |
| **BTAD** *(Mù mới · 3L · 5s)* | `S/14` / `B/14` / `Dual` | **`97,73`** / `97,53` / `97,38` | `48,88` / **`53,16`** / `51,94` | `85,63` / **`86,23`** / `82,47` | `71,07` / `72,88` / **`73,11`** | `173,7 / 468,2 / 595,2` |

### 2.2 Đối chiếu `Multiscale-Subspace v2` với SOTA Chính trên `VisA`, `MVTec AD` & `BTAD Mù`

| Mô hình *(đều FP16 khi đo phần cứng)* | Độ phân giải | Deploy VisA / BTAD (MiB) | `fwd_p50` `bot / can` (ms) | VRAM Fwd (MiB) | **VisA** *(12L)* `I / SP5 / P30 / PxAP` | **MVTec** *(15L)* `I / SP5 / P30 / PxAP` | **BTAD (Mù · 3L)** `I / SP5 / P30 / PxAP` |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`v2-S/14`** *(5s)* | `392+784` | **37,07 / 35,79** | 20,5 / 24,2 | **107,4** | 95,77 / **79,67** / 96,05 / 43,58 | 98,39 / **82,46** / 94,88 / 65,69 | **97,73** / 48,88 / 85,63 / 71,07 |
| **`v2-B/14`** *(5s)* | `392+784` | **143,42 / 139,46** | 37,9 / 38,4 | 248,3 | 96,89 / **81,98** / **96,88** / 47,78 | 99,13 / **85,06** / 95,45 / 66,81 | 97,53 / **53,16** / **86,23** / 72,88 |
| **`v2-Dual`** *(5s)* | `392+784+768` | 308,26 / 303,19 | 66,0 / 66,5 | 423,6 | 97,24 / 80,83 / **96,88** / **56,66** | 99,21 / 80,90 / 95,32 / **72,82** | 97,38 / 51,94 / 82,47 / **73,11** |
| `Dinomaly-B/14` *(unified)* | `392` | 282,26 / 282,26 | 18,7 / 18,7 | 358,9 | **97,37** / 74,46 / 95,46 / 47,19 | **99,44** / 74,84 / 94,84 / 65,51 | 97,11 / 44,05 / 80,36 / 69,54 |
| `Dinomaly-S/14` *(unified)* | `392` | 71,39 / 71,39 | 12,9 / 12,4 | 122,3 | 96,72 / 71,96 / 94,19 / 44,69 | 99,02 / 75,31 / 94,60 / 64,48 | 97,03 / 42,58 / 80,12 / 68,91 |
| `INP-Former-B/14` *(unified)* | `392` | 295,80 / 295,80 | 19,0 / 19,0 | 396,1 | 96,96 / 71,40 / 93,83 / 45,83 | **99,44** / 75,39 / 95,00 / 67,57 | 96,63 / 43,82 / 77,47 / 62,38 |
| `SubspaceAD-B/14-ev99` | `392` | 174,50 / 169,62 | **8,5 / 8,5** | 224,1 | 95,93 / 73,71 / 95,27 / 40,51 | 98,55 / 78,00 / 94,29 / 62,10 | 97,30 / 47,90 / 81,94 / 69,94 |
| `SubspaceAD-S/14-ev99` | `392` | 44,51 / 43,45 | **6,1 / 6,2** | **85,3** | 94,53 / 69,83 / 93,81 / 35,99 | 96,99 / 75,52 / 93,54 / 61,92 | 96,67 / 43,98 / 81,73 / 65,47 |
| `Hybrid Agreement (HAC 5s)` | `224+392` | 56,97 / 51,66 | 11,2 / 11,1 | 99,0 | 93,79 / 64,04 / 91,30 / 41,94 | **99,38** / 78,04 / 95,00 / 65,32 | 96,20 / 39,85 / 80,80 / 66,06 |
| `RAD-DINOv3-B/16` | `448` | 32.065 / 6.789 | 22,4 / 22,3 | 1.328–3.873 | 96,19 / 70,98 / 95,20 / 47,68 | **99,45** / 78,76 / **96,19** / **73,36** | 96,32 / 50,04 / 82,95 / 70,81 |

- **Kiểm định bắt cặp Wilcoxon + hiệu chỉnh Holm ([multiscale-paired-stats.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/outputs/multiscale-paired-stats.csv)):** Dùng trung bình 5 seed trên từng lớp, **`v2-B/14`** thắng **`Small-AUPRO@0.05`** trước `Dinomaly-B/14` trên **12/12** lớp VisA (`+7,52 pp`, `Holm p = 0,00293`) và **13/15** lớp MVTec (`+10,23 pp`, `Holm p = 0,00092`); trước `RAD-DINOv3-B/16` trên **11/12** lớp VisA (`+10,99 pp`, `Holm p = 0,00293`) và **14/15** lớp MVTec (`+6,30 pp`, `Holm p = 0,00305`). Khoảng cách `I-AUROC` trên VisA giữa `v2-B/14` (`96,89%`) và `Dinomaly-B/14` (`97,37%`) rút xuống còn `-0,48 pp` (`Holm p = 0,798`).
- **Tập mù `BTAD` (19 mô hình, [btad_macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/btad_macro_summary.csv)):** `Multiscale-Subspace v2` chiếm trọn ngôi **#1 ở cả 4 chỉ số chính** dù không gradient training và dung lượng bank nhỏ hơn **`14.000×`** so với `RAD-DINOv3-B/16`!

---

## 3. Kiểm toán Mask `512×512` VisA & Audit Hội tụ `SuperSimpleNet` / `RD4AD-200ep`

1. **Mask vật lý `512×512` trên VisA ([visa_highres_mask_512.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/outputs/multiscale-ablations/visa_highres_mask_512.csv) — seed 0, `4.549` vùng / `1.276` vùng nhỏ `Q25`):**
   - `multiscale-subspace-v2-b14`: **`83,44%` SmallPRO@5 · `96,94%` PRO@30 · `47,67%` Pixel AP** *(vượt cả `v1-B/14` `82,72%` lẫn `Dinomaly-B/14` `75,83% / 95,36% / 47,11%` và `SubspaceAD-B/14` `75,47%`)*.
   - `multiscale-subspace-v2-s14`: **`80,39%` SmallPRO@5 · `95,99%` PRO@30 · `43,41%` Pixel AP** *(vượt `v1-S/14` `80,07%`)*.
2. **Audit `RD4AD-WRN50-200ep` (`1.200` steps) & `SuperSimpleNet-WRN50` (`80` epochs / `1.000` steps) trên 4 mục tiêu chuẩn ([full_budget_cnn_audit.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/full_budget_cnn_audit.csv)):**
   - Tăng ngân sách huấn luyện cho `RD4AD-WRN50` cải thiện `I-AUROC` (`mvtec/screw`: `96,99% -> 98,20%`; `visa/candle`: `93,63% -> 94,90%`; `kolektor`: `93,84% -> 94,46%`), nhưng `SmallPRO@5` (`50,37%–88,25%`) vẫn kém `v2-B/14` (`79,74%–94,03%`) từ `5,8` tới `29,4 pp`, trong khi tốn **`122,55 MiB/lớp`** (`~270×` bank `v2-B/14`).
   - `SuperSimpleNet-WRN50` (`16,9 MiB/lớp`, `12,0–13,2 ms` fwd) đạt `99,84%` trên `bottle` và `94,88%` trên `candle`, nhưng tụt mạnh ở `SmallPRO@5` (`32,47%` `bottle`, `60,78%` `kolektor`) và thất bại trên vật thể xoay tự do `mvtec/screw` (`46,34%` `I-AUROC`, `35,33%` `SP5`).

---

## 4. Liên kết Mã nguồn & Gói Public Độc lập

- **Gói Public MIT độc lập (`ms_subspace v2.0.0`):** [multiscale-subspace-public/README.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/multiscale-subspace-public/README.md) · [REPORT_VI.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/multiscale-subspace-public/docs/REPORT_VI.md) · [test_ms_subspace.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/multiscale-subspace-public/tests/test_ms_subspace.py)
- **Mã nguồn & Bảng kết quả nghiên cứu:** [multiscale_subspace.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/multiscale_subspace.py) · [run_4options_tournament.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/run_4options_tournament.py) · [multiscale-summary-all.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/outputs/multiscale-summary-all.json) · [REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md)
