# Tổng quan Dự án SC203 (Dành cho người mới & Teammate nhận bàn giao)

> **Cách dùng gói này:** Toàn bộ mã nguồn, hướng dẫn sửa lỗi, báo cáo, bảng kết quả chạy và slide/PDF đã được **gộp sẵn** đúng cấu trúc thư mục gốc (`models/` nằm ngang hàng với `test/`, và `BAO_CAO_TONG_HOP/` + `KET_QUA_CHAY/` đã nằm sẵn trong `test/`). Bạn chỉ cần giải nén file `SC203_GOI_BAN_GIAO_TEAMMATE.zip` này là mở đọc và chạy được ngay (lưu ý: nếu chạy lại thực nghiệm GPU thì cần trỏ đường dẫn tới bộ dữ liệu ảnh gốc vì ảnh nặng và trọng số model đã được lược bỏ để gói gọn nhẹ).

---

## 1. Dự án này làm về cái gì? (Giải thích đơn giản)

Hãy tưởng tượng một dây chuyền nhà máy sản xuất chai lọ, ốc vít, bo mạch điện tử (PCB), gạch nam châm, vải vóc… Camera chụp từng sản phẩm đi qua, và ta cần một hệ thống AI làm **2 việc**:
1. **Phát hiện (Detection):** Sản phẩm này **bình thường hay bị lỗi?**
2. **Định vị (Localization):** Nếu có lỗi, **vết lỗi nằm chính xác ở chỗ nào trên ảnh?** — đặc biệt là **các vết lỗi siêu nhỏ** (vết xước mảnh, lỗ kim, thiếu 1 linh kiện li ti).

**Cái khó của bài toán:**
- Ngoài thực tế, ảnh sản phẩm bình thường thì nhiều, còn kiểu lỗi thì muôn hình vạn trạng và rất hiếm. Vì vậy AI chỉ được học từ **ảnh bình thường**, ghi nhớ lại thế nào là "đẹp chuẩn" vào một cuốn sổ mẫu gọi là **Memory Bank** (bộ nhớ tham chiếu), rồi so ảnh mới với cuốn sổ đó để tìm chỗ lạ.
- Mô hình kinh điển **PatchCore** làm việc này khá tốt, nhưng **cuốn sổ mẫu cực kỳ nặng** (~60 MB cho *mỗi* loại sản phẩm; các mô hình mới hơn như RAD-DINOv3 còn nặng tới **vài GB đến hơn 30 GB** cho một bộ sản phẩm), tốn RAM card đồ họa (VRAM) và chạy chậm.
- Nhưng nếu ép nén cuốn sổ nhỏ lại bằng các cách thông thường, AI thường bị **"mù" với các vết lỗi nhỏ**.

**Mục tiêu cốt lõi của nhóm:** Thiết kế một hệ thống **không cần huấn luyện nặng**, nén bộ nhớ riêng cho mỗi loại sản phẩm xuống **dưới 0,5 MB (sub-megabyte)**, nhưng vẫn **phát hiện và khoanh đúng các vết lỗi nhỏ** ngang hoặc vượt các mô hình hàng đầu hiện nay (SOTA).

---

## 2. Từ điển mini (5 khái niệm để đọc hiểu mọi bảng điểm)

| Thuật ngữ | Hiểu nôm na là gì? |
| :--- | :--- |
| **Encoder** vs **Bank** | **Encoder** là "cặp mắt AI" dùng chung cho mọi sản phẩm (nặng cố định ~35–300 MB). **Bank** là "cuốn sổ ghi nhớ mẫu chuẩn" riêng cho từng loại sản phẩm — càng nhỏ càng dễ triển khai cho nhà máy có hàng trăm mặt hàng. |
| **Image AUROC (`I-AUROC`)** | Độ chính xác khi trả lời *"ảnh này có lỗi hay không?"* (tối đa `100%`, càng cao càng tốt). |
| **SmallPRO@5 (`Small-AUPRO@5%`)** | **Chỉ số trọng tâm của dự án:** khả năng khoanh trúng **25% vết lỗi nhỏ nhất** mà ít báo động giả (càng cao càng tốt). |
| **Pixel AP (`PxAP`)** | Độ sắc nét, khít viền của vùng khoanh lỗi ở từng điểm ảnh. |
| **Tập Dev** vs **Tập Mù (Blind)** | **Tập Dev** là dữ liệu dùng để thử nghiệm và chỉnh thuật toán. **Tập Mù** là "đề thi giấu kín" — không đụng vào khi chỉnh mô hình, chỉ mang ra chấm cuối cùng để chứng minh mô hình không bị học vẹt. |

---

## 3. Hành trình chúng ta đã làm những gì? (4 giai đoạn)

### Giai đoạn 1 — Khảo sát & "mổ xẻ" PatchCore gốc
- Tái lập **PatchCore gốc** của Amazon (~`60,7 MiB`/sản phẩm, `SmallPRO@5` chỉ `62,82%` trên MVTec AD) cùng **~10 biến thể nén/nhẹ** từ các bài báo trước (Anomalib, Lite PatchCore, Mahalanobis, SoftPatch, PatchCore-Lite PQ, AnomalyDINO…).
- Thử nghiệm nhiều cách nén truyền thống (cắt giảm chiều bằng PCA, chia ngân sách bộ nhớ theo tầng).
- **Bài học rút ra:** Nén kiểu cũ (PCA mạnh hoặc lượng tử hóa thô) làm tụt mạnh điểm bắt lỗi nhỏ (PatchCore-Lite PQ chỉ còn `43,23%`). Muốn giữ lỗi nhỏ mà nhẹ, cần lượng tử hóa 4-bit cẩn thận và bảo toàn chi tiết độ phân giải cao.

### Giai đoạn 2 — Thế hệ 1 của nhóm: Dòng `Hybrid Agreement` & `Mix-*` / `CG-Mix`
*Xem chi tiết tại [models/README.md](models/README.md) và [models/docs/BENCHMARKS.md](models/docs/BENCHMARKS.md)*
- **Ý tưởng đột phá:** Ghép **2 cặp mắt bổ trợ nhau** — mạng CNN (`WideResNet50-2`) soi chi tiết nhỏ rất bén + mạng ViT (`DINOv2-S/14`) hiểu ngữ cảnh tổng thể tốt. Nén bộ nhớ xuống chỉ còn **332–583 KiB/sản phẩm** (nhỏ hơn **93× đến 204×** so với PatchCore gốc) bằng lượng tử 4-bit (`INT4`/`UINT4`) + nén bit-plane LZMA không mất dữ liệu + trộn mẫu đại diện (`coreset` + `e-means`).
- **Kết quả nổi bật trên MVTec AD (15 loại sản phẩm):**
  - **Hybrid Agreement Compact (`HAC`):** `99,38%` I-AUROC, `78,04%` SmallPRO@5 (**tăng +15,2 điểm phần trăm** so với PatchCore gốc, trong khi bộ nhớ chỉ bằng ~1%), peak VRAM chỉ ~`99 MiB`.
  - **Hybrid Mid:** Siêu gọn chỉ **`332,7 KiB`/lớp**, vẫn đạt `78,44%` SmallPRO@5.
- Đóng gói hoàn chỉnh bộ 5 mô hình chuẩn (`Hybrid Mid`, `HAC`, `Mix-DINO`, `Mix-All`, `Mix-Fine`) trong thư mục `models/` (giữ nguyên vẹn 100%) và kiểm tra chuyển giao sang 2 bộ dữ liệu mới (**KolektorSDD2** và **Magnetic Tile**), cùng nhánh mở rộng `CG-Mix` (375 lượt chạy 5 seed trên MVTec).

### Giai đoạn 3 — Đối chứng SOTA & Bước ngoặt sang Thế hệ 2: `Multiscale-Subspace v1 → v2`
*Xem chi tiết tại [02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md](test/BAO_CAO_TONG_HOP/02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md) và [03_MULTISCALE_SUBSPACE_V2_CHI_TIET.md](test/BAO_CAO_TONG_HOP/03_MULTISCALE_SUBSPACE_V2_CHI_TIET.md)*
- Đem dòng Hybrid đời 1 đi thi đấu với các đối thủ SOTA mới nhất (`Dinomaly`, `INP-Former`, `SubspaceAD`, `RAD-DINOv3`, `RD4AD`, `SuperSimpleNet`) trên **5 bộ dữ liệu công nghiệp (32 loại sản phẩm)**: **MVTec AD** (15L), **VisA** (12L, nhiều lỗi cực nhỏ), **KolektorSDD2**, **Magnetic Tile**, và **BTAD** (3L — tập mù mới nhất).
- Nhóm phát hiện **điểm yếu của dòng Hybrid đời 1:** khi sang tập khó có nhiều vết lỗi siêu nhỏ như **VisA**, `HAC` bị hụt hơi (`64,04%` SmallPRO@5) và tốn VRAM/chậm hơn `SubspaceAD`.
- Nhóm phát triển thế hệ kế nhiệm **`Multiscale-Subspace v1` → `v2`**:
  - **Không cần huấn luyện bằng gradient** (chỉ mất ~0,5–1,5 giây "đọc" ≤ 128 ảnh bình thường cho mỗi sản phẩm).
  - Nhìn ảnh ở **2 kích thước (`392 + 784 px`)** để không bỏ sót lỗi li ti, sau đó chiếu vào không gian con nén gọn chỉ còn **131–595 KiB/sản phẩm**.
  - Tổ chức **"giải đấu 4 phương án cải tiến"** (`PA 1`, `PA 2`, `PA 3a/3b`, `PA 4`):
    - **Chọn `PA 1` + `PA 2` + `PA 3a` → `v2`:** lấy trung bình dày 5 tầng sâu `(5..9)` + rút thêm 2 tầng nông `(1,3)` để bắt lỗi toàn ảnh + tăng tốc tính toán bằng FP16 TensorCore (không thêm 1 byte trọng số encoder nào).
    - **Loại `PA 3b` (ROI-Zoom):** thử phóng đại cục bộ 2 vùng nghi ngờ để chạy nhanh gấp đôi, nhưng làm sụp giảm mạnh `-13,8` đến `-15,0` điểm `SmallPRO@5` vì lỗi 1 pixel không hiện rõ ở ảnh thô ban đầu.
- Chạy đủ **480/480 bank `v2`** (5 bộ dữ liệu × 5 seed × 3 phiên bản `S/14`, `B/14`, `Dual`), đo hiệu năng phần cứng đồng chuẩn FP16 trên GPU **RTX 5070 Laptop**, kiểm toán lại ở mask độ phân giải cao `512×512`, và đóng gói thành thư viện mã nguồn mở độc lập `test/multiscale-subspace-public/` (giấy phép MIT).

### Giai đoạn 4 — Tự kiểm toán gắt gao & Chuẩn bị sửa lỗi bản cuối *(Hiện tại)*
*Xem [HANDOFF_CHO_TEAMMATE.md](HANDOFF_CHO_TEAMMATE.md), [REVIEW_KET_QUA_VA_BAO_CAO.md](REVIEW_KET_QUA_VA_BAO_CAO.md), và [NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md](NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md)*
- Nhóm đã đóng gói toàn bộ báo cáo (`test/BAO_CAO_TONG_HOP/`) và số liệu (`test/KET_QUA_CHAY/`), đồng thời làm một vòng **kiểm toán độc lập (review phản biện)** toàn bộ code và báo cáo, tìm ra **3 lỗi kỹ thuật trong code đối chứng** và một số điểm cần sửa trong văn bản/biểu đồ để teammate xử lý trước khi nộp/công bố chính thức.

---

## 4. Kết quả hiện tại ra sao? (So sánh trực diện với các đối thủ lớn)

Số liệu đo đồng chuẩn **FP16 trên RTX 5070 Laptop** (lấy từ [02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md](test/BAO_CAO_TONG_HOP/02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md)):

| Mô hình | Cần train nặng? | Độ phân giải | Tổng dung lượng triển khai *(VisA)* | VRAM (MiB) | Thời gian forward (ms) | **MVTec AD** *(15L)* `I / SP5 / PxAP` | **VisA** *(12L)* `I / SP5 / PxAP` | **BTAD (Mù · 3L)** `I / SP5 / P30 / PxAP` |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`v2-S/14`** *(nhóm · siêu nhẹ)* | Không | `392+784` | **37,1 MiB** *(bank ~165 KiB)* | **107,4** | 20,5–24,2 | 98,39 / **82,46** / 65,69 | 95,77 / **79,67** / 43,58 | **97,73** / 48,88 / 85,63 / 71,07 |
| **`v2-B/14`** *(nhóm · chủ lực)* | Không | `392+784` | **143,4 MiB** *(bank ~463 KiB)* | 248,3 | 37,9–38,4 | 99,13 / **85,06** / 66,81 | 96,89 / **81,98** / 47,78 | 97,53 / **53,16** / **86,23** / 72,88 |
| **`v2-Dual`** *(nhóm · nét nhất)* | Không | `392+784+768` | 308,3 MiB *(bank ~590 KiB)* | 423,6 | 66,0–66,5 | 99,21 / 80,90 / **72,82** | 97,24 / 80,83 / **56,66** | 97,38 / 51,94 / 82,47 / **73,11** |
| `HAC` *(nhóm · đời 1)* | Không | `224+392` | 57,0 MiB *(bank ~583 KiB)* | 99,0 | 11,1–11,2 | **99,38** / 78,04 / 65,32 | 93,79 / 64,04 / 41,94 | 96,20 / 39,85 / 80,80 / 66,06 |
| `SubspaceAD-B/14` *(đối thủ)* | Không | `392` | 174,5 MiB | 224,1 | **8,5** | 98,55 / 78,00 / 62,10 | 95,93 / 73,71 / 40,51 | 97,30 / 47,90 / 81,94 / 69,94 |
| `Dinomaly-B/14` *(đối thủ)* | Có | `392` | 282,3 MiB | 358,9 | 18,7 | **99,44** / 74,84 / 65,51 | **97,37** / 74,46 / 47,19 | 97,11 / 44,05 / 80,36 / 69,54 |
| `RAD-DINOv3-B/16` *(đối thủ)* | Không | `448` | **32.065 MiB** *(~32 GB!)* | 1.328–3.873 | 22,3–22,4 | **99,45** / 78,76 / **73,36** | 96,19 / 70,98 / 47,68 | 96,32 / 50,04 / 82,95 / 70,81 |

**Tóm tắt dễ hiểu:**
- **Siêu gọn nhẹ (`v2-S/14`):** Toàn bộ mô hình + bộ nhớ 12 sản phẩm VisA chỉ **37 MiB**, nhưng bắt lỗi nhỏ vượt rất xa các đối thủ ở độ phân giải chuẩn và đạt **I-AUROC cao nhất (`97,73%`) trên tập mù BTAD**.
- **Cân bằng chủ lực (`v2-B/14`):** Dẫn đầu rõ rệt về định vị lỗi nhỏ (`SmallPRO@5`) trên cả MVTec AD (`85,06%`), VisA (`81,98%`, kiểm toán mask gốc `512×512` đạt `83,44%`), KolektorSDD2 (`93,35%`), Magnetic Tile (`54,79%`) và tập mù BTAD (`53,16%`), trong khi bộ nhớ mỗi lớp chỉ `364–468 KiB` và fit xong trong ~1 giây.
- **Độ nét khoanh vùng cao nhất (`v2-Dual`):** Dẫn đầu `Pixel AP` trên VisA (`56,66%`) và BTAD (`73,11%`), chỉ thua nhẹ `RAD-DINOv3` trên MVTec (`72,82%` vs `73,36%`) dù nhẹ hơn hàng trăm lần.
- **Nhược điểm / Đánh đổi:** Vì xử lý ảnh to `784 px`, `v2` **chậm hơn** các mô hình đơn thang `392 px` (~`21–38 ms` so với `6–19 ms` cho bước forward; tổng end-to-end khoảng `53–68 ms` ở bản `B/14`). Ngoài ra, trên **Magnetic Tile** (nơi có lỗi lệch ánh sáng toàn khung `Uneven`), `v2` (`~89,2%` I-AUROC) vẫn thua dòng `HAC` đời 1 (`95,24%`).

---

## 5. Nhìn thẳng vào sự thật: Những lỗi ĐANG CẦN SỬA trước khi chốt bản cuối

Vòng kiểm toán độc lập đã chỉ ra **5 vấn đề cần xử lý** (xem chi tiết tại [REVIEW_KET_QUA_VA_BAO_CAO.md](REVIEW_KET_QUA_VA_BAO_CAO.md), [HANDOFF_CHO_TEAMMATE.md](HANDOFF_CHO_TEAMMATE.md) và [NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md](NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md)):

1. **So sánh khác độ phân giải — cần hạ tông tuyên bố:**
   - Trong bảng tổng hợp ở Mục 4, `v2` nhìn ảnh `392+784 px` còn đối thủ nhìn `256–448 px`. Khi cho `SubspaceAD-B/14` chạy **cùng độ phân giải `392+784`**, `v2-B/14` vẫn thắng 7/8 chỉ số nhưng **thua nhẹ `VisA SmallPRO@5`** (`81,98%` vs `82,53%`).
   - *Claim chuẩn xác nhất:* ở cùng độ phân giải `392+784` và chuẩn FP16, **bank của `v2` nhỏ hơn ~3,5–4×** so với `SubspaceAD` (~`0,4 MiB` vs ~`1,6 MiB`), không cần training, mạnh nhất trên MVTec AD & BTAD, và không sụp đổ trên vật thể xoay như `screw`.
2. **Nghi vấn "chấm nhiễu 1 pixel" trên VisA:**
   - `79,7%` vùng lỗi "nhỏ" ở lưới `224²` (và `57,3%` ở `512²`) chỉ có diện tích đúng **1 pixel**. Cần chạy thêm lọc `area >= 4 px` / `>= 16 px` để kiểm chứng thứ hạng trên VisA.
3. **Minh bạch vai trò Tập Dev / Tập Mù:**
   - Với `v2`, chỉ có **BTAD** là tập mù sạch 100% (`VisA` và `MVTec` là dev; `KolektorSDD2` và `Magnetic Tile` từng dùng ở giai đoạn Hybrid trước đó). Cần chạy bổ sung `v1` trên BTAD để tách rõ đóng góp thật của `v2`.
4. **3 lỗi kỹ thuật trong code đối chứng đã tìm ra nguyên nhân gốc:**
   - **Bug 1 (Giải đấu 4 PA):** Trong `run_4options_tournament.py`, phép lấy mẫu 128 ảnh bị giao tập sai nên baseline `v1` chỉ được dùng **~40–50 ảnh** thay vì 128 ảnh; ngoài ra bản `v2` khóa cuối (5 block, `alpha=0,16`) khác với bản thử trong giải đấu (4 block, `alpha` động).
   - **Bug 2 (Mâu thuẫn tốc độ):** Đo thử nghiệm trước cắt encoder xuống 9 block nên tưởng `v2` nhanh hơn `v1`; thực tế bản cuối dùng 10 block nên đo chuẩn FP16 thì **`v2` chậm hơn `v1` nhẹ**, và cần đưa thêm cột `e2e_p50` vào bảng chính.
   - **Bug 3 (Baseline cần huấn luyện bị cắt ngân sách):** `Dinomaly`/`INP-Former` trên VisA bị giới hạn 300 ảnh/lớp và 3.500 bước; `SuperSimpleNet` bị lỗi cấu hình tự viết khiến tụt thảm trên `mvtec/screw` (`46,34%`). Cần gắn cảnh báo rõ hoặc loại/chạy lại công bằng.
5. **Các lỗi biên tập nhỏ trong báo cáo:**
   - Tách câu ghép `14.000×`, sửa 3 link hỏng, cập nhật biểu đồ Pareto FP16 (đặt `SubspaceAD @ 392+784` ở mốc `~1,6 MiB` FP16 thay vì `~3 MiB` FP32), và bổ sung đầy đủ license của `DINOv3` cùng 4 bộ dữ liệu.

---

## 6. Thứ tự đọc tài liệu khuyên dùng cho Teammate

1. **Tổng quan dễ hiểu (bạn đang đọc):** `00_DOC_TRUOC_TONG_QUAN_CHO_NGUOI_MOI.md`
2. **Hướng dẫn bàn giao & danh sách việc cần sửa:** [HANDOFF_CHO_TEAMMATE.md](HANDOFF_CHO_TEAMMATE.md)
3. **Bản review phản biện chi tiết từng con số & báo cáo:** [REVIEW_KET_QUA_VA_BAO_CAO.md](REVIEW_KET_QUA_VA_BAO_CAO.md)
4. **6 điểm lưu ý kỹ thuật trước khi sửa code/chạy lại GPU:** [NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md](NOTE_GOI_Y_KE_HOACH_CHO_TEAMMATE.md)
5. **Mục lục toàn bộ báo cáo kỹ thuật:** [test/BAO_CAO_TONG_HOP/00_MUC_LUC_BAO_CAO.md](test/BAO_CAO_TONG_HOP/00_MUC_LUC_BAO_CAO.md)
6. **Mục lục toàn bộ bảng số liệu CSV/JSON:** [test/KET_QUA_CHAY/00_MUC_LUC_KET_QUA.md](test/KET_QUA_CHAY/00_MUC_LUC_KET_QUA.md)
7. **Slide thuyết trình & báo cáo PDF các đợt trước:** xem trong thư mục `tai_lieu_pdf/` (ví dụ [slide-final.pdf](tai_lieu_pdf/slide-final.pdf))
8. **Thư viện Hybrid đời 1 (giữ nguyên vẹn):** [models/README.md](models/README.md) · [models/docs/BENCHMARKS.md](models/docs/BENCHMARKS.md)
