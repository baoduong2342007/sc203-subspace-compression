# Đánh Giá Khoa Học, Tính Mới & Khả Năng Viết Paper (SC203 — Nhóm 02)

> **Thực hiện:** Antigravity × ChatGPT Codex (`GPT-6.2-Astra`, tranh luận phản biện 4 vòng).
> **Dữ liệu kiểm tra:** Toàn bộ `SC203_GOI_BAN_GIAO_TEAMMATE` (6 file PDF, 15 báo cáo MD, 5 thư mục code, 2.175 file kết quả) + rà soát các bài báo gần nhất năm 2022–2026.

---

## 1. Kết Luận Nhanh (Đọc Trong 1 Phút)

1. **Mục tiêu của nhóm đúng không?** **Đúng 100%.** Nén bộ nhớ mẫu chuẩn của mô hình không cần huấn luyện (*training-free*) xuống `< 1 MB/lớp` mà vẫn bắt tốt lỗi nhỏ là bài toán thực tế và có giá trị.
2. **Nhóm làm khoa học đã đúng chưa?**
   - **Giai đoạn 1–2 (PatchCore → Hybrid):** Làm **tốt** (có RQ, giả thuyết, kiểm định, và ablation 12 biến thể × 5 seed rất chuẩn).
   - **Giai đoạn 3 (`v2-B/14`):** Hiện mới là **thử nghiệm kỹ thuật**, chưa đạt chuẩn bài báo khoa học vì: thiếu RQ/giả thuyết, chỉnh mô hình sau khi xem tập test (MVTec/VisA), chưa có ablation cho `v2`, so khác độ phân giải, và còn 3 lỗi code.
3. **Có bị trùng bài báo khác (dính liêm chính) không?** **Không**, miễn là **trích dẫn đầy đủ** và **không nhận vơ là "lần đầu tiên"**. Các kỹ thuật nền (`SubspaceAD`, `LocalSubspaceAD`, `Null-Subspace PCA`, `PatchCore-Lite`) đã có người làm; điểm mạnh của nhóm là **nén dưới 500 KiB/lớp và đo đạc thực nghiệm đầy đủ**.
4. **Đã đủ để có Paper chưa?**
   - **Nộp Đồ án SC203:** **Rất mạnh (8,5/10)** — sửa báo cáo 1–2 ngày là nộp đẹp.
   - **Nộp Workshop chuyên ngành:** **Khá chắc (7/10, 65–80%)** sau khi dọn lỗi.
   - **Nộp Hội nghị hạng khá (WACV / BMVC / ICIP):** Hiện chỉ **5–6/10 (20–40%)** — cần làm thêm **2–4 tuần** trên 1 GPU (Lộ trình 2) để lên ngưỡng Accept.
   - **Nộp Top-tier (CVPR / ECCV / NeurIPS):** Chưa đủ (**4/10, 5–10%**).

---

## 2. Câu Hỏi Nghiên Cứu (RQ) & 3 Giả Thuyết (Viết Rõ, Dễ Hiểu)

### Câu hỏi nghiên cứu chính (RQ — mang tính phổ quát)
> **Trong bài toán phát hiện lỗi công nghiệp không cần huấn luyện (*training-free*), cách biểu diễn và nén bộ nhớ tham chiếu của từng loại sản phẩm ảnh hưởng thế nào đến sự đánh đổi giữa dung lượng lưu trữ, độ chính xác phát hiện và khả năng định vị lỗi nhỏ?**

*(Ghi chú: **training-free** nghĩa là không train lại mạng nơ-ron bằng gradient; vẫn có bước `fit` nhanh PCA/K-Means ~1 giây trên ảnh tốt và phải báo rõ thời gian này.)*

### 3 Giả thuyết kiểm chứng được (Hypotheses)

> **Giải thích nhanh 3 khái niệm dùng bên dưới:**
> - **`top-INT8`**: Lấy mô hình đối thủ `SubspaceAD` (lưu các chiều chính của PCA) rồi nén xuống `INT8`.
> - **`minor-INT8`**: Cách `v2` hiện tại đang làm (lưu các chiều phụ có phương sai nhỏ nhất, nén `INT8`).
> - **`adaptive-INT8`**: Cách nâng cấp — với mỗi loại sản phẩm, tự chọn lưu bên nào **ít cột hơn** giữa `top` và `minor`, rồi nén `INT8` (vừa nhẹ nhất, vừa không phải cắt bỏ chiều nào).

| Giả thuyết | Nói đơn giản là kiểm tra điều gì? | Khi nào thì ĐÚNG / SAI? |
| :--- | :--- | :--- |
| **H1 (Nén đủ chiều)** | Tự chọn lưu bên ít cột hơn (`adaptive-INT8`) có giúp **file nhỏ hơn hẳn `top-INT8` và `FP16`** mà **độ chính xác (`AUPRO@0.05`) gần như không tụt** không? | **Đúng** nếu dung lượng giảm rõ và điểm tụt không vượt quá ngưỡng cho phép (chốt trước khi chạy). Phải tách rõ phần nhẹ nhờ `INT8` và phần nhẹ nhờ chọn bên. |
| **H2 (Khi ép dung lượng rất nhỏ)** | Khi bị ép trần byte chặt (`64 / 128 / 256 / 512 KiB`) buộc phải cắt bớt chiều, cách cắt của nhóm kết hợp ảnh đa độ phân giải có **giữ điểm bắt lỗi tốt hơn `top-INT8` ở cùng số byte** không? | **Đúng** nếu thắng `top-INT8` ở cùng ảnh, cùng đặc trưng, cùng số byte. Nếu **hòa hoặc thua**, ghi nhận trung thực là H2 sai (vẫn giữ được H1). |
| **H3 (Chạy trên tập mới tinh)** | Mô hình chốt cuối có **giữ nguyên ưu thế nhẹ + chính xác** trên một bộ dữ liệu chưa từng đụng tới (**MVTec AD 2**) không? | **Đúng** nếu vẫn nhẹ hơn và không tụt quá ngưỡng trên `MVTec AD 2 (private)`. Báo riêng phần đổi ánh sáng (`private-mixed`) để thấy rõ điểm yếu. |

**Thước đo nên dùng:**
- **Chỉ số chính (1 chỉ số duy nhất):** `AUPRO@0.05` trên **toàn bộ vùng lỗi** (dưới trần byte đã khóa, ví dụ `≤ 512 KiB/lớp`).
- **Chỉ số phụ:** `Pixel AP`, `I-AUROC`, `AUPRO@30%`, độ trễ trọn gói `e2e` (từ đọc ảnh đến ra heatmap), `peak VRAM`, thời gian `fit`.
- **Chỉ số chẩn đoán lỗi nhỏ (`Small-AUPRO@0.05`):** Hạ xuống làm bảng phân tích phụ (khóa vùng lỗi từ mask gốc, báo cả 2 kiểu `Q25` và `< 0,5%` diện tích ảnh).

---

## 3. Nhóm Đã Làm Được Gì? (Tóm Gọn 4 Chặng)

1. **Chặng 0 — Khảo sát lỗi của PatchCore cũ** ([SOTA_Limitations_PatchCore.pdf](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/tai_lieu_pdf/SOTA_Limitations_PatchCore.pdf)): Thử 4 bản PatchCore nén trên MVTec AD → thấy giảm RAM máy thường làm phình VRAM hoặc build chậm gấp `4,9×`.
2. **Chặng 1 — Thí nghiệm nén PatchCore chuẩn khoa học** ([SC203...pdf](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/tai_lieu_pdf/SC203___Nén_memory_bank_PatchCore_trên_MVTec_AD.pdf), [KET_QUA_5_SEED.pdf](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/tai_lieu_pdf/KET_QUA_PATCHCORE_5_SEED.pdf)): Chạy đủ 75/75 lượt 5 seed + bootstrap CI. Chứng minh nén `INT8` để lưu thêm patch giúp tăng điểm (`+3,65 pp` @512 KiB), nhưng điểm tối đa vẫn thấp (`45,7–49,3%`) nên nhóm đổi kiến trúc.
3. **Chặng 2 — Đời 1: `Hybrid CNN–ViT` (`models/`)** ([25125009_...pdf](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/tai_lieu_pdf/25125009_25125030_25125053_25125080.pdf), [Kolektor_Transfer.pdf](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/tai_lieu_pdf/PatchCore_KolektorSDD2_Transfer_Report.pdf)):
   - Ghép `WRN50-2` + `DINOv2-S/14` + nén `4-bit` (`UINT4`/`INT4`) + nén `LZMA` tách bit-plane + trộn `e-means`.
   - **Làm rất đẹp:** Có **Ablation 12 biến thể × 5 seed** trên cả MVTec và KolektorSDD2 (chứng minh nén `INT4` giảm `62,1%` dung lượng mà điểm chỉ lệch `-0,005 pp`).
   - Trên MVTec đạt `99,38%` I-AUROC (`HAC`, `583 KiB`), trên Magnetic Tile thắng mạnh lỗi đổi sáng (`95,24%`). **Điểm yếu:** sang tập VisA bị tụt điểm lỗi nhỏ (`64,04%`).
4. **Chặng 3 — Đời 2: `Multiscale-Subspace v1 → v2`** ([02_REPORT_SOTA.md](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/test/BAO_CAO_TONG_HOP/02_REPORT_SO_SANH_SOTA_VA_DANH_GIA_CONG_BO.md), [multiscale_subspace.py](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/test/patchcore-hybrid-agreement/multiscale_subspace.py)):
   - Dùng `DINOv2` ở 2 kích thước ảnh (`392+784 px`) + lưu các chiều phụ PCA (`INT8`) + cụm K-Means.
   - Chạy xong **480/480 bank `v2`** (5 tập × 5 seed × 3 cỡ `S/14`, `B/14`, `Dual`), so sánh **19+ mô hình SOTA** ở FP16, mở thêm tập mù BTAD, đóng gói thư viện `ms-subspace` MIT, và đã tự review soi ra 3 bug code.
   - Số liệu `v2-B/14` (`356–468 KiB/lớp`): VisA `81,98%` SP5 / `96,89%` I-AUROC; MVTec `85,06%` SP5 / `99,13%` I-AUROC; BTAD `53,16%` SP5.

---

## 4. Bảng Kiểm Chi Tiết: ĐÃ LÀM vs. CHƯA LÀM

| Nhóm việc | ✅ Đã làm xong | ❌ Chưa làm / Đang lỗi (Cần làm rõ) |
| :--- | :--- | :--- |
| **1. Giao thức & Chống rò rỉ** | • Khóa SHA-256 cho đủ 32 manifest.<br>• `Search-50` có tách tập held-out chuẩn.<br>• Số liệu tính lại khớp 100% file gốc. | • Ghi rõ MVTec & VisA là tập **dev** của `v2` (vì đã chỉnh tay 4→5 block, `alpha=0,16` sau khi xem kết quả).<br>• Chạy bổ sung `v1` trên BTAD.<br>• Chạy 1 tập mù mới thật sự sạch (**MVTec AD 2**, 8 lớp), khóa code trước khi chấm. |
| **2. Ablation (Thử bỏ từng phần)** | • `Hybrid Mid` đã có ablation 12 biến thể × 5 seed cực chuẩn. | • **`v2` chưa có ablation:** phải chạy bảng `2×2` bật/tắt *(spatial calibration × K-Means context)* trên `v2` (vì ở `v1`, tắt spatial calibration còn ra điểm VisA cao hơn `v2`!).<br>• Tách riêng tác dụng của `INT8`, `blur`, và nhánh `GlobalHeadV2` (blocks `1,3` vs `5..9`).<br>• Bỏ bớt các hằng số cứng không có tác dụng (hiện đang có `15+` hằng số). |
| **3. Sửa 3 bug code & Cài bản nâng cấp** | • Đã tìm đúng nguyên nhân 3 bug trong [HANDOFF_CHO_TEAMMATE.md](file:///F:/APCS2627/HK1/ScientificMethod/LAST_DANCE/SC203_GOI_BAN_GIAO_TEAMMATE/HANDOFF_CHO_TEAMMATE.md).<br>• Đã có gói `ms-subspace` sạch. | • **Sửa Bug 1:** lỗi giao tập `sel_128` trong `run_4options_tournament.py` (làm `v1` chỉ được học ~40–50 ảnh).<br>• **Sửa Bug 2:** bỏ câu "`v2` nhanh hơn `v1`" (đo chuẩn 10 block thì `v2` chậm hơn `v1`).<br>• **Sửa Bug 3:** bỏ hoặc sửa `SuperSimpleNet` (lỗi trên `mvtec/screw` 46,34%); ghi rõ `Dinomaly`/`INP-Former` bị giới hạn 300 ảnh & 3.500 bước.<br>• **Nếu làm Paper (B+):** cài nhánh `adaptive` (`top` + `minor`), viết unit test kiểm tra sai số trước/sau nén `INT8` và kiểm tra SVD có đủ chiều phần bù không. |
| **4. Đối chứng công bằng & Đo tài nguyên** | • Đã chạy trực tiếp `SubspaceAD`, `Dinomaly`, `INP-Former`, `RAD-DINOv3`, `RD4AD`.<br>• Đã đo FP16 3 lượt. | • **Chạy đối chứng bắt buộc:** so `{top, minor, adaptive} × {FP16, INT8}` trên **cùng feature `392+784`** ở 4 mức **`64 / 128 / 256 / 512 KiB`**.<br>• Đưa `SubspaceAD @ 392+784` (`82,53%` VisA SP5, `~1,6 MiB` FP16) vào bảng chính & biểu đồ Pareto.<br>• Đưa độ trễ trọn gói **`e2e_p50`** (`52,7–68,1 ms` cho `v2-B/14`) và điểm thua **`RAD-DINOv3`** (`-6,55 pp` MVTec Pixel AP) lên bảng chính.<br>• Kê khai đủ byte từng phần (mean, basis, scale, tâm cụm, metadata); tách rõ đĩa / RAM / VRAM / backbone dùng chung. |
| **5. Thước đo & Thống kê** | • Đã có Wilcoxon + Holm.<br>• Đã có file audit diện tích vùng nhỏ. | • Sửa vênh định nghĩa `Small-AUPRO` (`slide` ghi `<0,5%`, code tính `Q25`).<br>• Khóa vùng lỗi từ mask gốc rồi tính lại bảng VisA dưới cả `Q25` và `<0,5%` (kèm lọc `≥ 4 px` / `≥ 16 px`, sửa bug chia 0 trong `metrics_ext.py`).<br>• Nêu rõ số phép kiểm định trong họ Holm và nói rõ 5 seed là trên **1 split cố định**.<br>• Nếu làm paper: dùng bootstrap gom cụm theo ảnh. |
| **6. Hình ảnh, Trích dẫn & Tái lập** | • Có biểu đồ Pareto & localization. | • **Xuất hình Heatmap so sánh lỗi khó** (cùng ảnh, cùng thang màu: đúng, bỏ sót, báo nhầm — trên lỗi nhỏ, `screw`, và `Uneven`).<br>• Lập bảng `Nguồn – Commit – Chỉnh sửa – License` (thêm license `DINOv3` và 4 tập dữ liệu).<br>• Sửa 3 link hỏng + các lệch số nhỏ (`14.000×`, min bank, `"0 NaN"`, fit time Dual `2,26 s`, 4 số latency của `HAC`).<br>• Chạy thử tái lập trọn vẹn 1 dòng kết quả từ manifest đến bảng cuối. |

---

## 5. Đánh Giá Tính Mới (Novelty) & Tránh Lỗi Liêm Chính Học Thuật

### 5.1 Bài nào đã làm gì? Nhóm mình khác ở đâu?

| Bài báo đã công bố (Bắt buộc trích dẫn) | Họ đã làm gì? | Nhóm mình khác gì / KHÔNG được nhận vơ gì? |
| :--- | :--- | :--- |
| **PatchCore** (CVPR 2022) · **PatchCore-Lite** (`arXiv:2603.20288`) · **Mahalanobis PatchCore** (`arXiv:2605.27748`) | Memory bank, coreset, nén bank bằng PQ, whitening streaming. | **Không** nhận phát minh coreset/PQ. Phần của nhóm (GĐ 2): ghép CNN+ViT + nén `4-bit` + tách bit-plane `LZMA` + ablation 5 seed. *(Với `e-means` `arXiv:2611.09501`, phải trích nguồn và ghi rõ công thức.)* |
| **SubspaceAD** (CVPR 2026, `arXiv:2602.23013`) | Dùng DINOv2 đóng băng + PCA lưu các chiều chính + tính residual. | **Không** nhận phát minh PCA subspace trên DINOv2. Điểm khác của nhóm: **nén chính bộ nhớ tham chiếu xuống `< 500 KiB`** ở đa độ phân giải. |
| **LocalSubspaceAD** (`arXiv:2611.32424`) | Dùng **K-Means** chia cụm rồi fit **mỗi cụm 1 PCA riêng**. | Phải trích dẫn và chỉ rõ khác biệt: `v2` chỉ dùng **1 bộ chiếu chung** + cộng thêm khoảng cách tới tâm K-Means (nhẹ hơn nhiều). |
| **Null-Subspace PCA** (MDPI Sensors 2025) · **Compressed PCA** (`arXiv:1109.4408`) | Chiếu lên các chiều phương sai nhỏ nhất (*minor/null subspace*) để bắt lỗi. | **Tuyệt đối không** viết *"lần đầu tiên dùng minor subspace cho AD"*. Đẳng thức chọn bên ít cột hơn (`min(k, D-k)`) cũng là toán tuyến tính chuẩn. |
| **PRESS-AD** (`arXiv:2612.03160`, mới đăng 02/12/2026) | Dùng residual whitening nhưng có chỉnh encoder bằng nhãn mask. | Khác rõ: `PRESS-AD` có giám sát/chỉnh mạng, nhóm bạn thuần **training-free**. |
| **Dinomaly** (CVPR 2025) · **INP-Former** (2025) · **RAD-DINOv3** (`arXiv:2601.22763`) | `Dinomaly`/`INP-Former` cần train mạng; `RAD` training-free nhưng bank nặng `1–32 GB`. | Dùng làm đối chứng trực tiếp để nêu bật vị trí của nhóm: **training-free nhưng bank `< 500 KiB`**. |

### 5.2 Đóng góp thật sự của nhóm (Novelty) là gì?
- **Có sẵn ngay hôm nay (Nén hệ thống + Thực nghiệm):** (1) Tổ hợp nén `< 1 MiB/lớp` cho dòng *training-free* (gồm bằng chứng `INT4` giảm `62,1%` dung lượng mà điểm lệch `-0,005 pp` ở Hybrid); (2) Phân tích trung thực cho thấy phần lớn bước nhảy trên VisA đến từ độ phân giải `784 px`, và `v2` giảm được `~3,5–4×` dung lượng so với `SubspaceAD` ở cùng độ phân giải (FP16).
- **Nếu chạy thêm Lộ trình 2 (Có thêm đóng góp phương pháp):** Chứng minh quy tắc chọn phía thích nghi (`adaptive-INT8`) tiết kiệm byte rõ rệt so với `top-INT8` mà vẫn giữ độ chính xác trên tập mù **MVTec AD 2**.

### 5.3 Năm điều cấm kỵ để tuyệt đối an toàn liêm chính học thuật
1. **Không dùng từ "lần đầu tiên" (*first ever*).**
2. **Không lấy số của `v2` để chứng minh cho `adaptive` (B+)** — thuật toán nào dùng số của thuật toán đó.
3. **Mọi dòng baseline phải ghi rõ nguồn số liệu:** lấy từ bài báo gốc, chạy từ repo tác giả, hay tự viết lại (kèm commit và giới hạn train như `300 ảnh / 3.500 bước`).
4. **Không gộp số của 2 model khác nhau vào 1 câu** (sửa ngay câu `14.000×` trong README 05).
5. **Ghi rõ bản quyền & giấy phép** cho mã dùng lại (`DINOv3` không phải MIT) và 4 bộ dữ liệu.

---

## 6. Tóm Tắt 4 Vòng Phản Biện Với Codex (Area Chair)

- **Vòng 1:** Antigravity chỉ ra các lỗi của `v2`. Codex phản bác lại rằng đổi hướng từ GĐ 1 sang GĐ 3 là hợp lý (chỉ sai ở chỗ chỉnh trên test set), yêu cầu chạy bảng `2×2` cho `v2` và khóa vùng lỗi từ mask gốc. Ban đầu Codex chọn viết bài kiểu so sánh thực nghiệm.
- **Vòng 2:** Antigravity đính chính nhóm đã chạy đủ `INP-Former` & `RAD-DINOv3` và phân tích bài so sánh thực nghiệm quá nặng cho 1 GPU 8GB. **Codex đổi phiếu sang Hướng B+ (nén Subspace)**, chọn `AUPRO@0.05` toàn vùng làm chỉ số chính, chọn **MVTec AD 2** làm tập mù, và chỉ ra đối thủ bắt buộc phải vượt là **`top-INT8`**.
- **Vòng 3:** Antigravity đề xuất **`adaptive-INT8` ($\min(k, D-k)$)** để vá lỗi cắt cụt chiều của `v2`. Codex kiểm tra toán học, lưu ý lỗi mất trực chuẩn sau giải lượng tử `INT8`, và chốt giữ **1 model `HAC`** trong bảng chính (đưa ablation Hybrid vào phụ lục).
- **Vòng 4:** Rút gọn RQ về dạng **phổ quát**, đối chiếu trực tiếp `LocalSubspaceAD`, `Null-Subspace PCA`, `PRESS-AD`, và chốt 5 quy tắc liêm chính + bảng Đã làm / Chưa làm.
- **Vòng 5:** Chốt các thí nghiệm **bắt buộc vs. dư thừa** để đảm bảo độ vững (*robustness*) & tổng quát hóa (*generalization*) trên 1 GPU 8GB, và chốt khung **3 Bảng + 2 Hình chính** làm bằng chứng trong paper 8 trang.

---

## 7. Cần Chạy Thêm Gì Để Đảm Bảo Robust & Generalized? *(1 GPU RTX 5070 8GB)*

| Phép thử | Mức ưu tiên | Làm gọn như thế nào? |
| :--- | :---: | :--- |
| **1. Tách cơ chế nén trên `B/14`** *(Chạy đầu tiên)* | **Bắt buộc** | Sửa bug `sel_128`. Lưu sẵn feature `392+784` theo lớp để dùng lại. So `top / minor / adaptive` × `FP16 / INT8` ở 4 trần **`64 / 128 / 256 / 512 KiB`** trên MVTec + VisA. |
| **2. Độ vững theo số ảnh mẫu (`N_build`)** | **Bắt buộc** *(Mốc 32: nên có)* | Với mỗi lớp, tạo **3 cách xáo trộn ngẫu nhiên** tập train tốt, lấy `16 / 64 / 128` ảnh đầu và dùng **đúng các ảnh đó** cho mọi mô hình (giữ tập test cố định). *(Gọi đúng là kiểm tra độ nhạy ảnh mẫu, chỉ gọi "multi-split" nếu đổi cả train/test.)* |
| **3. Tập mù mới & Độ vững ánh sáng** | **Bắt buộc** | Chạy **1 lần duy nhất** trên **MVTec AD 2** (8 lớp) sau khi khóa cứng code & tham số. Báo riêng `private` (thường) và `private-mixed` (đổi ánh sáng). **Lưu ý:** Không tự ý thêm bước chuẩn hóa ánh sáng khi chưa rõ lỗi (dễ xóa luôn vết lỗi thật); chỉ thử tắt spatial cal (`alpha = 0`) trong ablation. |
| **4. Thử thêm backbone khác** | **Nên có `S/14`** *(Bỏ `DINOv3`)* | Nếu còn thời gian, chạy thêm cặp `top-INT8` vs `adaptive-INT8` trên **`DINOv2-S/14`** tại ngân sách chính (báo tỷ lệ lớp chọn phần bù). **Bỏ `DINOv3`** và ma trận 3 backbone vì dư thừa trong đợt này. |
| **5. Kiểm tra xoay ảnh & `v1` trên BTAD** | **Tùy chọn** | Chỉ thử xoay ảnh (xoay cả ảnh + mask, bỏ viền đệm) nếu paper có tuyên bố chịu lệch căn chỉnh. Chỉ chạy `v1` trên BTAD nếu bài giữ tuyên bố "`v2` hơn `v1`". |

---

## 8. Đưa Vào Paper 8 Trang Thì Show Gì Làm Bằng Chứng?

Khung gọn nhất mà Reviewer không bắt bẻ được gồm đúng **3 Bảng chính + 2 Hình chính + Phụ lục**:

| Bằng chứng | Cần có cột / trục nào? | Dùng để chứng minh điều gì? |
| :--- | :--- | :--- |
| **Bảng 1. Kết quả chính** | Tách riêng **Dev** (MVTec, VisA) và **Blind** (MVTec AD 2, BTAD). Gồm **3 nhóm đối chứng**: (1) *Frontier cần train* (`Dinomaly`, `INP-Former`, `RD4AD`); (2) *Frontier training-free* (`RAD-DINOv3`, `AnomalyDINO`, `SubspaceAD` ở `392` và `392+784`, thêm `LocalSubspaceAD` nếu chạy được); (3) *Nén `< 1 MB`* (`PatchCore-Lite PQ`, `HAC`, `top-INT8`, **`B+`**). Cột: độ phân giải, `AUPRO@0.05`, `Pixel AP`, `I-AUROC`, **`KiB/lớp` (trung vị & lớn nhất)**, chênh điểm so với `top-INT8` kèm CI 95%. *(Nếu Abstract có hứa "giữ lỗi nhỏ", **bắt buộc** thêm cột lỗi nhỏ tính trên mask gốc vào đây.)* | Chứng minh **mọi lớp đều vừa trần byte**, đứng ở đâu so với các SOTA mới nhất, và chất lượng giữ vững cả trên tập mù. |
| **Bảng 2. Tách cơ chế nén** | Dòng: `top` / `minor` / `adaptive` × `FP16` / `INT8` (cùng `392+784`, cùng ảnh fit). Cột: số chiều giữ, tỷ lệ lớp chọn phần bù, byte thực (gồm metadata), `AUPRO@0.05`. | Chứng minh bao nhiêu lợi ích đến từ **`INT8`**, bao nhiêu đến từ **chọn phía phổ**. |
| **Bảng 3. Chi phí chạy thực tế** | So các đại diện tiêu biểu: `Dinomaly`, `RAD-DINOv3`, `SubspaceAD` gốc, `top-INT8`, `B+`, `HAC`. Cột: bank trên đĩa, RAM sau nạp, backbone dùng chung, peak VRAM, thời gian `fit/train` (gồm trích feature), độ trễ trọn gói `e2e p50/p95`. | Chứng minh mức nén nhẹ & không cần train thật sự mang lại lợi ích gì trên laptop thực tế. |
| **Hình 1. Chất lượng theo dung lượng** | Trục ngang: `KiB/lớp` thực đo (`64–512 KiB`); trục dọc: `AUPRO@0.05`. 2 khung hình cạnh nhau cho **MVTec** và **VisA**. | Nhìn phát thấy ngay `B+` thắng `top-INT8` và `FP16` ở khoảng dung lượng nào. |
| **Hình 2. Biểu đồ Độ vững** | **Khung A:** số ảnh mẫu (`16 / 64 / 128`) × chênh điểm (vẽ đủ 3 lần lấy mẫu). **Khung B:** điểm từng lớp trên `MVTec AD 2` (`private` vs `private-mixed`). | Chứng minh mô hình không bị "ăn may" theo cách chọn ảnh và không che giấu lớp nào bị sập khi đổi ánh sáng. |

**Đưa vào Phụ lục (Appendix):**
- Bảng Ablation `2×2` *(bật/tắt spatial calibration × K-Means context)* trên `B+`.
- Kết quả trên `DINOv2-S/14` và bảng Ablation 12 biến thể của `Hybrid Mid` (Giai đoạn 2).
- Bảng điểm phân tầng theo kích thước vùng lỗi (cả `Q25` và `< 0,5%` trên mask gốc) + kết quả lọc `≥ 4 px / 16 px`.
- **Hình Heatmap so sánh cùng thang màu:** ít nhất 1 ca bắt đúng lỗi nhỏ, 1 ca bỏ sót (FN), và 1 ca báo nhầm (FP).

---

## 9. Chọn Một Trong Hai Lộ Trình Để Làm Tiếp

### Lộ trình 1: Nộp Đồ án SC203 đạt điểm cao *(1–2 ngày · Không cần chạy GPU)*
- Chốt nguyên **`v2-B/14`** (kèm `HAC` đời 1).
- Bỏ tuyên bố *"SOTA định vị lỗi nhỏ"*, đổi về đúng mục tiêu: *"training-free, nén `< 500 KiB/lớp`, giảm `~3,5–4×` so với `SubspaceAD @ 392+784` (FP16) mà giữ độ chính xác tương đương"*.
- Đưa `SubspaceAD @ 392+784`, độ trễ `e2e_p50`, các điểm thua (`RAD-DINOv3` Pixel AP, Kolektor, Magnetic Tile), bảng từng lớp BTAD, và giải thích rõ 3 bug code + vênh `Q25`/`<0,5%` vào báo cáo.
- Giữ nguyên `models/`, sửa 3 link hỏng, bổ sung license `DINOv3` & 4 bộ dữ liệu.

### Lộ trình 2: Nâng cấp thành Paper quốc tế *(2–4 tuần · 1 GPU RTX 5070 8GB)*
- **Tuần 1:** Sửa bug `sel_128` và `metrics_ext.py`; cài `adaptive-INT8` + test sai số; chạy bảng **`{top, minor, adaptive} × {FP16, INT8}`** ở `64 / 128 / 256 / 512 KiB` trên MVTec + VisA (dùng chung feature `392+784`).
- **Tuần 2:** Chạy ablation `2×2` *(spatial cal × context)* trên `B+`, cắt hằng số thừa, khóa cứng 1 cấu hình duy nhất; chạy `v1` trên BTAD; dọn `SuperSimpleNet` & ghi rõ/chạy lại `Dinomaly`/`INP-Former`.
- **Tuần 3:** Đo đầy đủ `e2e_p50/p95`, VRAM, fit time; xuất hình **Heatmap so sánh lỗi khó**; chạy **1 vòng mù sạch trên MVTec AD 2** (không sửa gì sau khi chấm).
- **Tuần 4:** Viết paper 8 trang + Phụ lục (đủ trích dẫn & license) → nộp **WACV / BMVC / ICIP** (nếu H1/H3 thắng tốt trên MVTec AD 2) hoặc **Workshop** (nếu kết quả thiên về phân tích giới hạn nén).
