# Báo cáo Thực nghiệm Đối chứng SOTA (5 Bộ Dữ liệu · 5 Seeds · Đồng chuẩn FP16) & Kiểm toán Công bố

**Dự án:** Hệ thống Phát hiện & Định vị Bất thường Công nghiệp Sub-Megabyte Hybrid & Multiscale-Subspace (`sc203 Scientific Method`)  
**Ngày cập nhật:** 02/12/2026 *(Cập nhật bản **`Multiscale-Subspace v2`** (`480 / 480` banks across `5` datasets × `5` seeds × `3` tiers), bổ sung bộ dữ liệu mù thứ 5 **BTAD (19 mô hình)**, kiểm toán hội tụ **`SuperSimpleNet-WRN50` & `RD4AD-WRN50-200ep`**, mask gốc **`512×512` VisA**, profiling đồng chuẩn **FP16**, và gói phát hành độc lập [multiscale-subspace-public](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/multiscale-subspace-public/README.md))*  
**Phần cứng đo đạc:** NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM) · PyTorch `2.7.1+cu128`  
**Thư mục thực nghiệm:** [sota-competitors-benchmark](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark) · [patchcore-hybrid-agreement](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement) *(thư mục [models](file:///d:/APCS/year%202/sc203%20Scientific%20Method/models) nguyên vẹn 100%, không chỉnh sửa)*

---

## 1. Kết luận Điều hành & So sánh Tổng thể sau Nâng cấp `Multiscale-Subspace v2`

> [!IMPORTANT]
> **Ba điểm chốt sau kiểm chứng toàn diện trên 5 bộ dữ liệu (`VisA`, `MVTec AD`, `KolektorSDD2`, `Magnetic Tile`, `BTAD`):**
> 1. **Về dòng Hybrid cũ (`HAC`, `CFC`, `mix-dino` — `224+392 px`):** Khi đo đồng chuẩn FP16, `SubspaceAD-S14` nhẹ VRAM hơn (`85,1–85,3 MiB` vs `97,3–99,0 MiB`), nhanh hơn (`6,0–6,5 ms` vs `11,1–11,6 ms`), và định vị lỗi nhỏ tốt hơn `HAC` trên VisA. Điểm mạnh đặc thù của `HAC` là giữ `Image AUROC` rất cao trên MVTec (**`99,38%`**) và xử lý biến thiên sáng rộng `Uneven` trên Magnetic Tile (`95,24%`).
> 2. **Về hệ mô hình kế nhiệm — `Multiscale-Subspace v2` (`PA 1 + PA 2 + PA 3a`, giữ nguyên encoder 10 block không cần training):**
>    - **`multiscale-subspace-v2-s14` (siêu nhẹ, `35,31 MiB` encoder FP16, tổng triển khai VisA `37,07 MiB` / BTAD `35,79 MiB`, `107,4 MiB` VRAM):** Nhẹ đĩa hơn cả `SubspaceAD-S14-k48` (`42,48 MiB`), `HAC` (`56,97 MiB`) và `Dinomaly-S14` (`71,39 MiB`), đạt **`79,67 ± 0,15%` Small-AUPRO@0.05** (`95,77%` `I-AUROC`) trên VisA, **`82,46%`** trên MVTec AD, và đứng **#1 `Image AUROC` (`97,73 ± 0,05%`)** trong 19 mô hình trên **BTAD mù**.
>    - **`multiscale-subspace-v2-b14` (flagship cân bằng, `143,42 MiB` VisA / `139,46 MiB` BTAD, `248,3 MiB` VRAM):** Đứng **#1 `Small-AUPRO@0.05`** trên **VisA (`81,98 ± 0,26%` — thắng 12/12 lớp vs `Dinomaly-B/14`, `Holm p = 0,00293`)**, **MVTec AD (`85,06 ± 0,09%` — thắng 14/15 lớp vs `RAD-DINOv3`, `Holm p = 0,00305`)**, **KolektorSDD2 mù (`93,35 ± 0,33%`)**, **Magnetic Tile mù (`54,79 ± 0,42%`)**, và **BTAD mù (`53,16 ± 0,35%` SmallPRO@5 · `86,23%` PRO@30 — vượt `Dinomaly-B/14` `+9,11 pp` và `RAD-DINOv3` `+3,12 pp`)**, đồng thời đẩy `I-AUROC` VisA lên **`96,89%`** (chỉ cách `Dinomaly-B/14` `-0,48 pp`, `Holm p = 0,798`).
>    - **`multiscale-subspace-v2-dual` (`308,26 MiB` VisA, `423,6 MiB` VRAM):** Dẫn đầu `Pixel AP` trên **VisA (`56,66%`, `+9,46 pp` vs `Dinomaly-B/14`)** và **BTAD mù (`73,11%`)**, đạt **`97,24%` `I-AUROC` VisA** và **`99,21%` MVTec**.
> 3. **Giới hạn và trung thực phương pháp luận:**
>    - **Bất đối xứng độ phân giải (`392+784` vs `256`/`392`/`448`):** Phần lớn bước nhảy `Small-AUPRO@0.05` trên VisA bắt nguồn từ cặp độ phân giải `392+784 px`; nhưng `v2` nén bank dưới **`468,2 KiB/lớp`**, tránh sụp đổ PCA trên vật thể xoay (`mvtec/screw`), và vượt `SubspaceAD-B14 @ 392+784` trên MVTec lẫn `I-AUROC`/`Pixel AP`/`PRO@30` VisA.
>    - **Đánh đổi tốc độ & Magnetic Tile `Image AUROC`:** `v2-S/14` (`20,5–24,2 ms`) và `v2-B/14` (`37,9–38,4 ms`) chậm hơn bản đơn thang `392 px` (`6,1–8,5 ms`); trên **Magnetic Tile**, dù `v2` cải thiện `+1,29 pp` lên `89,21–89,31%`, vẫn thấp hơn `95,24%` của `HAC` trên các mẫu lỗi ánh sáng toàn khung `Uneven`.

---

## 2. Giao thức Khóa, Kiểm toán Mask (`224²` & `512²`) và Bộ dữ liệu Mù thứ 5 (`BTAD`)

- **Giao thức khóa nguyên bản:** [frozen_protocol.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/frozen_protocol.json) (SHA-256 `22f175f6524a09e96d1ccde62f8a118f4cf6b6a6617aa8da5c7ffc14f98f279c`) + [frozen_protocol_errata.json](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/frozen_protocol_errata.json).
- **Xác minh mask gốc `512×512` VisA ([visa_highres_mask_512.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/patchcore-hybrid-agreement/outputs/multiscale-ablations/visa_highres_mask_512.csv)):** Trên lưới vật lý `512×512` (seed 0, `4.549` vùng / `1.276` vùng nhỏ), **`multiscale-subspace-v2-b14`** đạt **`83,44%` SmallPRO@5 · `96,94%` PRO@30 · `47,67%` Pixel AP**, vượt cả `v1-B/14` (`82,72%`), `Dinomaly-B/14` (`75,83% / 95,36% / 47,11%`) và `SubspaceAD-B/14` (`75,47%`).
- **Tích hợp bộ dữ liệu mù BTAD (`01, 02, 03`):** Lưu trữ và xác minh [btad.zip](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/data/btad/btad.zip) (SHA-256 `461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a`). Khám phá thực địa `1/200` ảnh lỗi lớp `02` (`0145.png`) và `10/41` ảnh lỗi lớp `03` (`0028.bmp..0037.bmp`) mang GT mask rỗng `0 px` trong kho lưu trữ chính thức; [common.py](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/common.py) áp dụng `valid_loc_mask` đồng nhất cho mọi mô hình khi tính định vị pixel, đồng thời giữ đủ `741` ảnh test khi tính `Image AUROC`.

---

## 3. Bảng Đối chứng Tổng hợp (4 Bộ Dữ liệu Đủ Lớp × Đồng chuẩn FP16)

Tổng hợp từ [mvtec_macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/mvtec_macro_summary.csv), [visa_macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/visa_macro_summary.csv), [btad_macro_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/btad_macro_summary.csv), [kolektor_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/kolektor_summary.csv) và [resource_profile_summary.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/resource_profile_summary.csv) (`0` `NaN`):

| Mô hình *(FP16)* | Độ phân giải | Deploy `MVTec / VisA / BTAD` (MiB) | `fwd_p50` `bot / can` (ms) | VRAM Fwd (MiB) | **MVTec** *(15L)* `I / SP5 / PxAP` | **VisA** *(12L)* `I / SP5 / PxAP` | **BTAD (Mù · 3L)** `I / SP5 / P30 / PxAP` | **Kolektor** `I / SP5 / PxAP` |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **`multiscale-subspace-v2-s14`** *(5s)* | `392+784` | **37,49 / 37,07 / 35,79** | 20,5 / 24,2 | 107,4 | 98,39 / **82,46** / 65,69 | 95,77 / **79,67** / 43,58 | **97,73** / 48,88 / 85,63 / 71,07 | 95,59 / 91,69 / 67,19 |
| `multiscale-subspace-s14` *(v1 · 5s)* | `392+784` | 37,52 / 37,10 / — | 17,3 / 17,9 | 104,3 | 98,13 / 82,16 / 64,42 | 94,81 / 79,32 / 42,68 | — | 96,01 / 91,91 / 68,31 |
| `subspacead-s14-reg-k48` | `392` | 42,58 / 42,48 / 42,20 | **6,0 / 6,5** | **85,1** | 95,14 / 76,04 / 57,05 | 92,44 / 64,77 / 30,33 | 93,56 / 46,72 / 83,41 / 57,42 | 95,28 / 91,03 / 52,36 |
| `subspacead-s14-reg-ev99` | `392` | 45,12 / 44,51 / 43,45 | 6,1 / 6,2 | 85,3 | 96,99 / 75,52 / 61,92 | 94,53 / 69,83 / 35,99 | 96,67 / 43,98 / 81,73 / 65,47 | 95,26 / 88,84 / 56,86 |
| `hybrid-compact-mid` *(5s)* | `224+392` | 54,86 / 53,87 / 50,96 | 10,0 / 9,9 | 97,3 | 98,36 / 78,44 / 63,19 | 90,89 / 60,54 / 41,85 | 95,54 / 40,01 / 82,37 / 61,92 | 96,59 / 89,83 / 57,57 |
| `mix-all` *(5s)* | `224+392` | 56,07 / 54,98 / 51,20 | 10,9 / 10,4 | 98,5 | 98,84 / 77,49 / 64,63 | 93,27 / 59,57 / 40,10 | 95,87 / 39,24 / 80,24 / 65,37 | 97,33 / 91,68 / 64,13 |
| `cg-mix-b+c+d` *(5s)* | `224+392` | 56,13 / 55,05 / 51,20 | 10,4 / 9,8 | 98,5 | 98,63 / 77,73 / 64,56 | 92,22 / 60,56 / 39,24 | 96,06 / 39,60 / 80,32 / 65,16 | 97,15 / 91,48 / 63,52 |
| `mix-dino` *(5s)* | `224+392` | 57,41 / 56,07 / 51,45 | 11,5 / 11,0 | 98,2 | 99,24 / 78,15 / 65,18 | 93,55 / 61,92 / 41,80 | 95,86 / 39,90 / 80,85 / 65,64 | 97,34 / 92,33 / 63,83 |
| `hybrid-agreement-compact` *(5s)* | `224+392` | 58,53 / 56,97 / 51,66 | 11,2 / 11,1 | 99,0 | 99,38 / 78,04 / 65,32 | 93,79 / 64,04 / 41,94 | 96,20 / 39,85 / 80,80 / 66,06 | 97,24 / 91,45 / 63,95 |
| `compact__fine-context` *(5s)* | `224+392` | 58,53 / 56,97 / 51,66 | 11,1 / 11,3 | 99,0 | **99,43** / 78,51 / 65,11 | 93,88 / 63,29 / 42,12 | 95,93 / 39,99 / 81,65 / 65,47 | 97,11 / 91,48 / 62,53 |
| `dinomaly-s14-reg4` *(unified)* | `392` | 71,39 / 71,39 / 71,39 | 12,9 / 12,4 | 122,3 | 99,02 / 75,31 / 64,48 | 96,72 / 71,96 / 44,69 | 97,03 / 42,58 / 80,12 / 68,91 | 97,42 / 86,54 / 65,17 |
| **`multiscale-subspace-v2-b14`** *(5s)* | `392+784` | 144,45 / 143,42 / 139,46 | 37,9 / 38,4 | 248,3 | 99,13 / **85,06** / 66,81 | 96,89 / **81,98** / 47,78 | 97,53 / **53,16** / **86,23** / 72,88 | 96,84 / **93,35** / 71,85 |
| `multiscale-subspace-b14` *(v1 · 5s)* | `392+784` | 144,52 / 143,46 / — | 36,5 / 36,2 | 242,9 | 98,99 / **85,10** / 65,76 | 96,50 / 81,36 / 46,83 | — | 96,94 / **93,50** / 71,81 |
| `anomalydino-b14-reg4-submb` | `392` | 167,60 / 167,11 / 165,64 | 8,5 / 8,4 | 219,4 | 99,07 / 68,01 / 57,84 | 91,46 / 57,04 / 35,56 | 94,36 / 39,65 / 74,98 / 65,47 | 96,72 / 68,83 / 62,15 |
| `subspacead-b14-reg-ev99` | `392` | 177,00 / 174,50 / 169,62 | 8,5 / 8,5 | 224,1 | 98,55 / 78,00 / 62,10 | 95,93 / 73,71 / 40,51 | 97,30 / 47,90 / 81,94 / 69,94 | 96,49 / 90,56 / 65,02 |
| `dinomaly-b14-reg4` *(unified)* | `392` | 282,26 / 282,26 / 282,26 | 18,7 / 18,7 | 358,9 | **99,44** / 74,84 / 65,51 | **97,37** / 74,46 / 47,19 | 97,11 / 44,05 / 80,36 / 69,54 | **97,45** / 82,70 / 68,57 |
| `inp-former-b14-reg4` *(unified)* | `392` | 295,80 / 295,80 / 295,80 | 19,0 / 19,0 | 396,1 | **99,44** / 75,39 / 67,57 | 96,96 / 71,40 / 45,83 | 96,63 / 43,82 / 77,47 / 62,38 | 97,38 / 83,86 / 67,67 |
| **`multiscale-subspace-v2-dual`** *(5s)* | `392+784+768` | 309,66 / 308,26 / 303,19 | 66,0 / 66,5 | 423,6 | 99,21 / 80,90 / **72,82** | 97,24 / 80,83 / **56,66** | 97,38 / 51,94 / 82,47 / **73,11** | 96,27 / 84,90 / **73,83** |
| `multiscale-subspace-dual` *(v1 · s0)* | `392+784+768` | 309,77 / 308,34 / — | 64,8 / 63,9 | 418,0 | 99,22 / 81,73 / 72,50 | 97,00 / 80,82 / 56,37 | — | 96,81 / 86,13 / **76,09** |
| `rd4ad-wrn50` | `256` | 1.885,7 / 1.518,0 / 415,1 | 26,8 / 27,1 | 198,4 | 98,15 / 55,45 / 51,44 | 92,49 / 57,20 / 39,86 | 95,45 / 40,18 / 80,67 / 56,98 | 93,84 / 76,10 / 54,51 |
| `anomalydino-b14-reg4` | `392` | 3.499,1 / 8.120,4 / 1.816,7 | 13,4 / 29,3 | 425,6–1.060 | 99,40 / 71,47 / 59,90 | 93,54 / 60,24 / 39,06 | 95,22 / 42,96 / 76,21 / 66,82 | 97,00 / 71,69 / 65,92 |
| `rad-dinov3-b16` | `448` | 13.533 / 32.065 / 6.789 | 22,4 / 22,3 | 1.328–3.873 | **99,45** / 78,76 / **73,36** | 96,19 / 70,98 / 47,68 | 96,32 / 50,04 / 82,95 / 70,81 | 96,56 / 87,17 / 72,88 |

---

## 4. Audit Hội tụ Đầy đủ CNN (`SuperSimpleNet-WRN50` & `RD4AD-WRN50-200ep`)

Nhằm loại bỏ phản biện về việc `rd4ad-wrn50` (`60` epochs / cap `400` steps trên VisA) bị thiếu bước train, chúng tôi chạy thêm audit đầy đủ ngân sách (`1.000–1.200` steps = full `80–200` epochs trên MVTec) trên **4 mục tiêu chuẩn** ([full_budget_cnn_audit.csv](file:///d:/APCS/year%202/sc203%20Scientific%20Method/test/sota-competitors-benchmark/outputs/full_budget_cnn_audit.csv)):

| Mục tiêu chuẩn | `RD4AD-60ep` `I / SP5` | `RD4AD-200ep` `I / SP5` | `SuperSimpleNet` `I / SP5` | `Dinomaly-B/14` `I / SP5` | **`v2-S/14` *(5s)*** `I / SP5` | **`v2-B/14` *(5s)*** `I / SP5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mvtec / bottle` | 100,00 / 60,00 | 100,00 / 58,77 | 99,84 / 32,47 | 100,00 / 72,89 | **100,00 / 87,31** | **100,00 / 86,76** |
| `mvtec / screw` | 96,99 / 46,70 | **98,20** / 50,37 | 46,34 / 35,33 | 97,03 / **81,44** | 89,99 / 67,18 | 95,26 / **79,74** |
| `kolektor` | 93,84 / 76,10 | 94,46 / 72,76 | 90,22 / 60,78 | **97,45** / 82,70 | 95,59 / 91,69 | 96,84 / **93,35** |
| `visa / candle` | 93,63 / 88,19 | 94,90 / 88,25 | 94,88 / 83,45 | **97,40** / 87,49 | 95,87 / **94,77** | 96,24 / **94,03** |

*(Đo phần cứng FP16 tương ứng: `supersimplenet-wrn50` `fwd = 12,0 / 13,2 ms`, VRAM `196,3 MiB`; `rd4ad-wrn50-200ep` `fwd = 27,1 / 28,2 ms`, VRAM `198,4 MiB`, head/lớp `122,55 MiB`.)*
