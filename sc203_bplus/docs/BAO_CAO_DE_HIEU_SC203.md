# BÁO CÁO TÓM TẮT DỄ HIỂU — DỰ ÁN SC203 (`LUOT_CHAY_4`)

> **Mục tiêu tài liệu:** Giải thích thật đơn giản, dễ hiểu cho mọi người (kể cả chưa nắm sâu toán ma trận) về: **(1)** bài toán đang giải, **(2)** **4 giả thuyết khoa học (`H1, H2, H3, H4`)**, **(3)** cách hoạt động của model/pipeline mới, và **(4)** kết quả thực tế đạt được & ý nghĩa.

---

## 1. Bài toán là gì? (Hiểu nhanh trong 30 giây)

Trong nhà máy, hệ thống AI cần soi ảnh sản phẩm (chai lọ, bo mạch, vải, kim loại...) để **khoanh đúng chỗ bị lỗi** (trầy, nứt, thiếu linh kiện...) mà **chỉ được học từ ảnh hàng tốt (không có ảnh lỗi)**.

Cách làm nền tảng (họ **SubspaceAD / PCA**) hoạt động rất đơn giản:
1. Đưa ảnh qua một mô hình thị giác có sẵn (**DINOv2**, giữ đóng băng không cần train lại) để đổi mỗi ô ảnh nhỏ thành một vector số có **768 chiều**.
2. Dùng phương pháp **PCA** trên tập ảnh hàng tốt để tìm ra "vùng không gian bình thường" (giữ lại **99% thông tin**, gọi là ngưỡng $\tau = 0.99$).
3. Khi kiểm tra ảnh mới: ô nào **lệch ra khỏi vùng bình thường** càng nhiều $\Rightarrow$ ô đó càng có khả năng là **vết lỗi**.

**Vấn đề thực tế:**
- Với DINOv2, để giữ 99% thông tin bình thường cần lưu khoảng **550–630 chiều** cho mỗi thang ảnh $\Rightarrow$ bộ nhớ tham chiếu tốn khoảng **1.700 KiB (~1,7 MB) cho mỗi loại sản phẩm** (ở dạng FP16).
- Nếu nhà máy có hàng trăm/nghìn loại sản phẩm hoặc thiết bị biên có bộ nhớ hạn chế (ví dụ chỉ cho **256 KiB** hoặc **64 KiB/sản phẩm**), cách lưu truyền thống quá cồng kềnh; nếu cố cắt bớt chiều thì chất lượng định vị lỗi bị tụt mạnh.

---

## 2. Model mới & Pipeline hoạt động như thế nào?

Model mới (**`SC203 B+`** dùng 8-bit và bản siêu nén **`v3 DCT-INT4`** dùng 4-bit) dựa trên **3 ý tưởng rất gọn**:

### Ý tưởng 1 — "Lưu phần ít hơn thay vì phần nhiều hơn" (Đối ngẫu không gian bù)
- Một vector có tổng cộng **768 chiều**. Nếu vùng "bình thường" (`top`) đã chiếm tới **600 chiều**, thì phần "không bình thường / phần bù" (`minor`) chỉ còn **168 chiều** ($768 - 600 = 168$).
- Về mặt toán học, thay vì tính *"khoảng cách từ điểm ảnh tới vùng bình thường 600 chiều"*, ta chỉ cần chiếu trực tiếp điểm ảnh lên **phần bù 168 chiều** — **kết quả hai cách giống hệt nhau về mặt toán học**, nhưng số dữ liệu phải lưu **giảm ngay 3–4 lần**!
- Model tự động chọn lưu phía nào ít chiều hơn ($\min(k_{\text{top}}, D - k_{\text{top}})$). Trên thực tế, **100% trường hợp đã thử (152/152)** đều chọn lưu phía `minor`.

### Ý tưởng 2 — Nén thông minh từ 16-bit xuống 8-bit (`B+`) và 4-bit (`v3 DCT-INT4`)
- **Bản chính `B+` (`adaptive-INT8`):** Nén mỗi số từ 16-bit (`FP16`) xuống 8-bit (`INT8`) kèm 1 hệ số tỉ lệ cho mỗi cột $\Rightarrow$ giảm thêm một nửa dung lượng nữa (~250–315 KiB/lớp).
- **Bản siêu nén `v3` (`adaptive-2D-DCT-INT4`):** Muốn nén xuống chỉ còn **~64–150 KiB/lớp** (nhỏ hơn bản gốc hơn **10 lần**), ta nén xuống **4-bit**. Nhưng nén thẳng 4-bit (`Raw-INT4`) sẽ làm méo số rất nặng vì có những giá trị quá lớn. Giải pháp là **xoay ma trận bằng biến đổi 2D-DCT** để dàn đều năng lượng trước khi nén 4-bit, sau đó khi nạp lên GPU thì giải nén và chạy phép **QR** 1 lần (~1–2 ms) để chỉnh các vector vuông góc chuẩn trở lại.

### Ý tưởng 3 — Pipeline gọn nhẹ, không gắn thêm "đầu phụ" rườm rà (`Head-Free`)
```
[Ảnh sản phẩm]
   │
   ├─► Phóng về 2 cỡ: 392×392 (nhìn tổng thể) & 784×784 (soi chi tiết nhỏ)
   ├─► Đi qua DINOv2-B/14 (đóng băng, lấy trung bình 4 tầng giữa: blocks 5, 6, 7, 8)
   ├─► Chiếu lên ma trận phần bù Q đã giải nén + chuẩn hóa QR trên GPU:
   │       điểm lỗi từng ô = || (x - mu) * Q ||^2
   ├─► Phóng bản đồ lỗi lên 224×224 + làm mịn nhẹ (Gaussian blur)
   └─► Trộn 2 cỡ ảnh (40% cỡ 392 + 60% cỡ 784)
           ├─► Bản đồ khoanh vùng lỗi (Pixel Map)
           └─► Điểm lỗi cả ảnh (trung bình top 1% điểm cao nhất)
```

---

## 3. Giải thích rõ 4 Giả thuyết Khoa học (`H1, H2, H3, H4`) & Kết quả

Trước khi chạy thí nghiệm, nhóm **khóa trước toàn bộ tiêu chí chấm điểm** (giống như đăng ký đề cương nghiên cứu để không tự sửa luật sau khi thấy số):
- **Thước đo chính:** **`AUPRO@0.05`** (đo xem khoanh trúng các vùng lỗi tốt cỡ nào khi chỉ cho phép báo nhầm tối đa 5% nền).
- **Kiểm định thống kê:** Chạy lặp lại lấy mẫu ghép cặp (**paired bootstrap 10.000 lần**) với **ngưỡng ý nghĩa thực tế là $\pm 0.50$ điểm phần trăm (pp)**:
  - **THẮNG (`WIN`):** Hơn chắc chắn trên `+0.50 pp` (cả khoảng tin cậy 95% > +0.50).
  - **THUA (`LOSS`):** Kém chắc chắn dưới `−0.50 pp` (cả khoảng tin cậy 95% < −0.50).
  - **TƯƠNG ĐƯƠNG (`EQUIV`):** Chênh lệch nằm gọn trong `[-0.50, +0.50] pp` (coi như không đổi chất lượng).
  - **CHƯA NGÃ NGŨ (`INCONCLUSIVE`):** Khoảng tin cậy vắt qua ranh giới $\pm 0.50$ pp.

---

### Giả thuyết `H1` — Lưu phần bù đủ chiều (`Full-Rank`): Nhẹ hơn nhiều mà chất lượng có giữ nguyên không?
- **Phát biểu dễ hiểu:** Nếu dùng `adaptive-INT8` (lưu đủ phần bù `minor` ở 8-bit) thay cho `top-INT8` (lưu đủ phần chính `top` ở 8-bit) và bản gốc `top-FP16`:
  1. Dung lượng lưu trữ phải **giảm ít nhất 10%**.
  2. Độ chính xác `AUPRO@0.05` **không được tụt quá 0.50 pp**.
- **Kết quả: ĐẠT TUYỆT ĐỐI (`PASS`) trên 100% tập dữ liệu!**
  - **Dung lượng giảm mạnh:** Giảm **64.1%** so với `top-INT8` (và giảm **~82%** so với `top-FP16`: từ ~1.700 KiB xuống chỉ còn **~280–315 KiB**). Trên backbone nhỏ hơn DINOv2-S/14, giảm tới **84.3%** (từ 443.5 KiB xuống **69.8 KiB**).
  - **Độ chính xác gần như không đổi:** Độ lệch so với bản gốc FP16 chỉ từ **−0.007 pp đến −0.031 pp** trên tất cả 6 bộ dữ liệu (nằm gọn trong vùng `TƯƠNG ĐƯƠNG ±0.50 pp`).

---

### Giả thuyết `H2` — Ép vào ngân sách dung lượng cứng (`256 KiB` làm mốc chính, thêm `128 / 64 KiB`): Cách mới có thắng cách cũ không?
- **Phát biểu dễ hiểu:** Khi bị ép trần cứng **tối đa 256 KiB/lớp** (hoặc 128 KiB, 64 KiB), cách truyền thống (`top-INT8`) phải vứt bỏ hơn 70% số chiều, còn cách mới (`B+ INT8`) hầu như không phải cắt (hoặc chỉ cắt rất ít). Liệu `B+` có vượt trội hơn `top-INT8` không?
- **Kết quả: THẮNG ÁP ĐẢO ở hầu hết bộ dữ liệu, nhưng có 1 ngoại lệ rất thú vị trên MVTec AD 2!**

| Bộ dữ liệu | So `B+ INT8` với `top-INT8` tại **256 KiB** | Tại **64 KiB** | Ý nghĩa dễ hiểu |
| :--- | :---: | :---: | :--- |
| **Dev (MVTec AD + VisA, 27 lớp)** | **+1.15 pp — THẮNG** | **+4.95 pp — THẮNG** | `B+` giữ chất lượng sát bản gốc FP16 (`−0.03 pp`), còn `top` tụt mạnh (`−1.18 pp`). |
| **MPDD (6 lớp kim loại — mù mới)** | **+5.56 pp — THẮNG LỚN** | **+14.79 pp — THẮNG LỚN** | Cách cũ sập nặng khi bị ép dung lượng; `B+` vẫn giữ nguyên phong độ bản gốc (`+0.19 pp`). |
| **MVTec LOCO (5 lớp — mù mới)** | **+2.32 pp — THẮNG** | **+8.98 pp — THẮNG LỚN** | Thắng cả lỗi cấu trúc (`+3.69 pp`) lẫn lỗi logic (`+2.50 pp`). |
| **BTAD (3 lớp — kiểm tra lại)** | `−0.33 pp` *(điểm quan sát)* | `−1.27 pp` *(điểm quan sát)* | AUPRO gần ngang nhau, nhưng cách cũ làm **Pixel AP tụt −4.44 đến −10.91 pp**. |
| **MVTec AD 2 `test_public` (8 lớp — mù mới)** | **−2.50 pp — THUA** | **−7.71 pp — THUA** | **Ngoại lệ bất ngờ!** Xem giải mã nguyên nhân ngay bên dưới. |

> **Giải mã dễ hiểu ngoại lệ MVTec AD 2 (Phát hiện đắt giá nhất của Stage 5):**
> Tại sao trên MVTec AD 2, `top@256` cắt mất >70% chiều mà AUPRO@0.05 lại **tăng** cao hơn cả bản gốc không nén (`45.03%` vs `42.94%`)?
> - Nhóm chạy kiểm chứng chính xác ở FP32 và phát hiện: **việc cắt mạnh không gian `top` đã vô tình biến nó thành một bộ dò hoàn toàn khác** (thay vì giữ đúng bản gốc 99%).
> - Bộ dò "bị biến dạng" này tình cờ nhạy hơn với các **vết lỗi siêu nhỏ (`< 0.2%` diện tích ảnh)** — nhóm vùng nhỏ đóng góp tới **+2.078 pp** trên tổng `+2.096 pp` mức tăng AUPRO (vì AUPRO tính trọng số **mọi vùng lỗi bằng nhau bất kể to hay nhỏ**).
> - **Nhưng cái giá phải trả cực đắt ở độ chính xác điểm ảnh (Pixel AP):** `top@256` làm tụt **−2.38 pp Pixel AP** toàn tập — đặc biệt lớp **`fruit_jelly` sập thảm −16.70 pp Pixel AP** (chiếm 88% tổng thiệt hại AP) và tụt luôn cả AUPRO!
> - Trong khi đó, **`B+ @256` làm đúng nhiệm vụ của một bộ nén trung thực:** bám sát hành vi của bản gốc FP16 trên cả AUPRO lẫn Pixel AP (`42.50% / 25.19%` vs gốc `42.94% / 24.96%`).

---

### Giả thuyết `H4` — Nén siêu sâu xuống 4-bit bằng xoay 2D-DCT (`v3`): Có thay thế hoàn toàn được bản gốc FP16 không?
- **Phát biểu dễ hiểu:** Có hai câu hỏi nhỏ trong `H4`:
  1. Ở cùng mức 4-bit, **xoay 2D-DCT trước khi nén (`DCT-INT4`)** có tốt hơn nhiều so với **nén thẳng 4-bit (`Raw-INT4`)** không?
  2. Bản `DCT-INT4` (nhẹ bằng **~1/11 bản gốc FP16**) có đạt chuẩn "không tụt quá 0.50 pp so với FP16" để thay thế luôn bản gốc ở chế độ full-rank không?
- **Kết quả: Trả lời rành mạch cả 2 ý:**
  1. **Xoay 2D-DCT thắng tuyệt đối nén thẳng 4-bit (`Raw-INT4`):** Giảm sai số góc của không gian con **2.4 lần** (`0.473 -> 0.198`), và thắng đậm về AUPRO ở mọi tập — nhất là ở mức siêu chặt **64 KiB**: thắng **+5.63 pp** (Dev), **+6.78 pp** (MPDD), **+6.75 pp** (LOCO All), **+11.42 pp** (LOCO Structural), **+2.67 pp** (AD 2).
  2. **Nhưng ở mức full-rank, 4-bit chưa thay thế hoàn toàn được FP16:** Trên Dev, `DCT-INT4` tụt nhẹ `−0.51 pp` (cận dưới CI = `−0.607 pp`, **trượt nhẹ ngưỡng −0.50 pp** ban đầu), và tụt `−0.84 pp` trên MPDD, `−1.40 pp` trên LOCO Structural.
  3. **Chốt vai trò thực tế (công khai minh bạch trước khi chạy tập mù):** Dùng **`B+ INT8` làm mô hình chính** (cân bằng hoàn hảo ở mức ~256 KiB), còn **`DCT-INT4` làm mô hình phụ chuyên trị kịch bản siêu tiết kiệm 64 KiB** — nơi 4-bit lưu được **gấp đôi số chiều** so với 8-bit (`80` vs `40` cột) và thực tế **đánh bại cả `B+ INT8 @64 KiB` tới +1.86 pp trên MVTec AD 2**!

---

### Giả thuyết `H3` — Kiểm định mù (Blind Generalization): Khóa hết mọi thứ rồi mang sang dữ liệu lạ có còn đúng không?
- **Phát biểu dễ hiểu:** Rất nhiều nghiên cứu chỉ đẹp trên 2 bộ dữ liệu quen thuộc (MVTec AD, VisA) vì vô tình tinh chỉnh theo chúng. Ở `H3`, nhóm **khóa cứng code + tham số bằng mã băm SHA-256** sau Stage 2, rồi mới mở **3 bộ dữ liệu hoàn toàn mới** (`MPDD`, `MVTec LOCO`, `MVTec AD 2`) + kiểm tra lại `BTAD`, chạy **đúng 1 lần duy nhất**.
- **Kết quả:**
  - `H1` (lưu phần bù giữ nguyên độ chính xác & tiết kiệm >64% dung lượng): **Đúng 100%** trên toàn bộ dữ liệu mù.
  - `H2` (thắng `top` ở ngân sách 256 KiB): **Đúng rất mạnh** trên MPDD & MVTec LOCO; **đảo chiều trên MVTec AD 2** và đã tìm ra cơ chế toán học thuyết phục giải thích trọn vẹn.
  - Đã xuất sẵn **4 gói bài nộp chính thức (`58.85 GB`)** có kiểm mã SHA-256 cho tập thi ẩn (`test_private` & `test_private_mixed`) của MVTec AD 2.

---

## 4. Các kiểm chứng phụ quan trọng (Độ bền & Tốc độ thực tế)

| Hạng mục kiểm chứng | Kết quả ngắn gọn |
| :--- | :--- |
| **Đổi sang backbone nhỏ hơn (DINOv2-S/14)** | Giữ nguyên kết luận: `B+ full` chỉ tốn **69.8 KiB** (giảm 84.3% vs FP16 `443.5 KiB`) mà giữ nguyên **71.85% vs 71.86%**; ở 64 KiB thắng `top` **+1.65 pp** (`71.89% vs 70.24%`). |
| **Ít ảnh học (`N_build` = 16, 64, 128 ảnh)** | Ngay cả khi chỉ có **16 ảnh bình thường/lớp**, `B+ full` vẫn trùng khớp `top full` (MVTec `60.67%`, VisA `84.86%`) và `B+@256` vẫn hơn `top@256`. |
| **Tốc độ & VRAM thực trên GPU NVIDIA L4** | Nạp model cho 1 sản phẩm chỉ tốn **2.4–2.7 ms** (trong đó QR chỉ ~0.9–1.7 ms); chạy dự đoán trọn gói **~44–62 ms/ảnh**; tổng peak VRAM ~233–239 MiB (chủ yếu do backbone DINOv2). |
| **Vai trò thực sự của phép QR lúc nạp** | Ablation trên AD 2 cho thấy QR giúp sai số trực chuẩn về ~0 (đảm bảo phép chiếu vuông góc chuẩn về mặt hình học), nhưng **không phải là yếu tố tăng AUPRO** (AUPRO của INT8 gần như không đổi $\le 0.01$ pp khi tắt QR). |

---

## 5. Tóm tắt 1 câu cho người bận rộn

> **Bằng cách lưu phần bù trực giao của PCA thay vì phần chính và nén 8-bit (`B+`), ta giảm ngay 64–84% dung lượng bộ nhớ tham chiếu mà gần như không mất chút độ chính xác nào; khi bị ép trần bộ nhớ (256 KiB), `B+` bám sát bộ dò gốc và vượt trội cách cũ trên đa số miền dữ liệu, đồng thời vạch rõ một phát hiện quan trọng: cắt mạnh không gian chính có thể làm biến dạng bộ dò — vô tình tăng AUPRO ở các chấm lỗi siêu nhỏ trên AD 2 nhưng làm sập mạnh Pixel AP; còn xoay 2D-DCT giúp nén siêu sâu xuống 4-bit (64 KiB) ổn định vượt xa nén 4-bit thông thường.**
