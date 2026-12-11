# BÁO CÁO TÓM TẮT DỄ HIỂU — DỰ ÁN SC203 (`sc203_bplus`)

> [!NOTE]
> **Danh pháp chuẩn & Phân tầng 3 lớp ([`../../MODEL_REGISTRY.md`](../../MODEL_REGISTRY.md)):** Trong hệ thống danh pháp thống nhất `SC203-*`, **`SC203 B+`** mang tên chuẩn **`SC203-INT8`** (`1A [CORE]`), **`SC203 v3` (`C0`)** mang tên chuẩn **`SC203-INT4-RTN`** (`1B [ABLATION]`), và từ Stage 7–8 codec 4-bit đề xuất chính thức được nâng cấp thành **`SC203-INT4` (`S2`)** (`1A [CORE]`).

> [!NOTE]
> **Mốc lịch sử tài liệu (Stage 0–6):** Báo cáo này ghi nhận kết quả và khuyến nghị tính tới hết **Stage 6** (`SC203 B+` & `v3` gốc `2D-DCT-INT4`). Kể từ Stage 7–8, codec khóa chính thức cho nhánh 4-bit đã nâng cấp lên **`S2` (`Left-DCT + Leakage-aware GPTQ Packed INT4`, `+0 byte`)** và bổ sung đối chứng Bảng 8, Stage 8B/8C, `KolektorSDD2` cùng kết quả server chính thức MVTec AD 2 Private. Vui lòng xem số liệu chuẩn mới nhất tại **[`STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md)** và **[`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)**.

> **Mục tiêu tài liệu:** Giải thích đơn giản, dễ hiểu cho mọi thành viên về: **(1)** bài toán đang giải, **(2)** **4 giả thuyết khoa học (`H1–H4`)**, **(3)** cách hoạt động của `SC203 B+`, `v3 DCT-INT4` & lý giải cơ chế từ **Stage 6**, và **(4)** toàn bộ kết quả chuẩn mới nhất sau bản vá căn chỉnh khung MVTec AD (`5e811ba`).

---

## 1. Bài toán là gì? (Hiểu nhanh trong 30 giây)

Trong nhà máy, AI cần soi ảnh sản phẩm (chai lọ, bo mạch, vải, kim loại...) để **khoanh đúng chỗ bị lỗi** (trầy, nứt, thiếu linh kiện...) mà **chỉ được học từ ảnh hàng tốt**.

Pipeline nền tảng (họ **SubspaceAD / PCA**) làm 3 bước:
1. Đưa ảnh qua **DINOv2** (đóng băng, không cần train lại) để biến mỗi ô ảnh thành vector **768 chiều**.
2. Dùng **PCA** trên tập ảnh tốt để tìm "không gian bình thường" giữ lại **99% phương sai** ($\tau = 0.99$).
3. Khi kiểm tra ảnh mới: ô nào **nằm lệch ra ngoài không gian bình thường** nhiều nhất $\Rightarrow$ ô đó có khả năng là **vết lỗi**.

**Vấn đề thực tế:** Với DINOv2, không gian bình thường chiếm khoảng **540–630 chiều** $\Rightarrow$ mỗi loại sản phẩm tốn tới **~1,700 KiB (~1.66 MiB)** ở dạng `FP16`. Khi chạy trên thiết bị biên chỉ cho phép **256 KiB** hoặc **64 KiB/sản phẩm**, cách lưu truyền thống phải cắt bỏ phần lớn số chiều nên chất lượng định vị tụt mạnh.

---

## 2. Cách `SC203 B+` & `v3` giải quyết bài toán

1. **Ý tưởng 1 — "Lưu phần ít hơn thay vì phần nhiều hơn" (Adaptive Complement Duality):**
   - Trong không gian 768 chiều, nếu phần bình thường (`top`) đã chiếm ~600 chiều thì phần bù trực giao (`minor`) chỉ còn **~168 chiều** ($768 - 600 = 168$).
   - Phép chiếu lên phần bù `minor` cho **cùng kết quả toán học chính xác** như tính khoảng cách tới phần `top`, nhưng số cột cần lưu giảm ngay **3–4 lần**. Thực nghiệm trên **152/152** cặp `(lớp × thang)` đều chọn phía `minor` (tức trùng hoàn toàn với quy tắc `always-minor` trong các bộ dữ liệu đã kiểm).
2. **Ý tưởng 2 — Nén thông minh 8-bit (`B+`) và xoay 2D-DCT + 4-bit (`v3`):**
   - **`SC203 B+` (`adaptive-INT8`):** Nén mỗi cột từ 16-bit xuống 8-bit, đưa dung lượng full-rank về **~301–315 KiB** (hoặc nhẹ nhàng vào trần **256 KiB**).
   - **`SC203 v3` (`adaptive-2D-DCT-INT4`):** Muốn ép xuống **64–156 KiB** (giảm hơn **10×** so với `FP16`), ta phải nén xuống **4-bit**. Nếu nén thẳng 4-bit (`Raw-INT4`), vài giá trị cực đại trong một cột sẽ làm hỏng toàn bộ thang lượng tử. Giải pháp: **xoay ma trận bằng biến đổi trực giao 2D-DCT** để dàn đều năng lượng (làm `Peak/L2` giảm từ `0.955` xuống `~0.165`) trước khi đóng gói 4-bit, rồi chạy **QR** 1 lần lúc nạp lên GPU (~1–2 ms).
   - **Phát hiện Stage 6:** Thử nghiệm đối chứng cho thấy phép xoay bên trái dọc trục chiều $D$ (`dct_left`, hoặc thậm chí ma trận trực giao ngẫu nhiên `haar_left`) đóng vai trò quyết định, đạt chất lượng tương đương `2D-DCT` và vượt xa `Raw-INT4` ở mức siêu nén `64 KiB`.
3. **Ý tưởng 3 — Pipeline gọn nhẹ không gắn đầu phụ (`Head-Free`):**
   - Hai cỡ ảnh `392×392` + `784×784` $\rightarrow$ trung bình blocks `5..8` của DINOv2-B/14-reg4 $\rightarrow$ chiếu phần bù `Q` đã chuẩn hóa QR $\rightarrow$ upsample `224×224` + blur nhẹ + trộn `0.4 × M_392 + 0.6 × M_784`.

---

## 3. Kết quả 4 Giả thuyết & Kiểm định Mở rộng (Hậu bản vá `5e811ba`)

> **Thước đo chính:** **`AUPRO@0.05`** (đo khả năng khoanh vùng lỗi khi giới hạn báo nhầm nền $\le 5\%$). Kiểm định **paired bootstrap 10,000 lần** với biên tương đương **$\pm 0.50\text{ pp}$**. *(Số liệu Dev dùng equal-dataset macro `0.5 × MVTec AD + 0.5 × VisA` sau khi vá căn chỉnh center-crop mask cho MVTec AD.)*

### Kết quả chính trên Dev-27 (15 MVTec AD + 12 VisA)
- **`H1` (Full-Rank `B+` vs `top-INT8` / `top-FP16`):** **PASS TUYỆT ĐỐI.**
  - Dung lượng giảm **63.98%** theo equal-macro (**64.10%** theo trung bình 27 lớp) so với `top-INT8` (`307.8 KiB` vs `854.5 KiB`) và **81.90% / 81.97%** so với `top-FP16` (`1700.9 KiB`).
  - Chất lượng Dev Macro giữ nguyên tuyệt đối: **`84.06%`** (`B+`) vs **`84.07%`** (`top-FP16`) — chênh **−0.004 pp** (`[-0.009, +0.001]`, **EQUIVALENT**).
- **`H2` (Dưới ngân sách cứng `256 / 128 / 64 KiB`):** **`B+` THẮNG (`WIN`) ở cả 3 mức trên Dev!**
  - **256 KiB:** `83.93%` vs `83.11%` (**+0.836 pp** boot / `+0.822 pp` CSV, `[+0.611, +1.062]` — **WIN**). So với `top-FP16` gốc (`84.07%`), `B+@256` chỉ lệch `−0.135 pp` (**EQUIV**), còn `top@256` mất `−0.971 pp` (**LOSS**).
  - **128 KiB:** `83.35%` vs `81.36%` (**+2.014 pp** boot / `+1.987 pp` CSV, **WIN**).
  - **64 KiB:** `81.59%` vs `77.75%` (**+3.889 pp** boot / `+3.837 pp` CSV, **WIN**).
- **`H4` (Siêu nén `v3 2D-DCT-INT4`):**
  - Full-rank (~`156.1 KiB`, giảm **90.82%** equal-macro / **90.85%** trung bình 27 lớp so với `FP16`): đạt **`83.66%`**, thắng `Raw-INT4` (**+0.931 pp**, **WIN**) và **EQUIV** với `B+ full` (`−0.409 pp` `[-0.496, -0.324]`); so với `FP16 full` đạt `−0.413 pp` `[-0.501, -0.328]` (**INCONCLUSIVE** do chạm sát biên `−0.50`).
  - **Siêu nén `64 KiB`:** `v3 DCT-INT4` (`82.69%`) **THẮNG (`WIN`) cả `Raw-INT4` (`+5.434 pp` boot / `+5.442 pp` CSV) lẫn `B+ INT8` (`+1.063 pp` boot / `+1.104 pp` CSV, `[+0.690, +1.443]`)!**

### Kết quả trên 3 Tập Mù Mới (Stage 4 Blind, Full-Frame) & BTAD Re-Check

| Bộ dữ liệu | `H1` Full (`B+` vs `FP16`) | `H2 @256 KiB` (`B+` vs `top-INT8`) | `H4 @64 KiB` (`DCT4` vs `Raw4`) | Nhận xét ngắn gọn |
| :--- | :---: | :---: | :---: | :--- |
| **MPDD** *(Blind, 6 lớp)* | −0.014 pp (**EQUIV**) | **+5.556 pp (WIN)** | **+6.775 pp (WIN)** | `B+@256` bám sát gốc (`88.07%` vs `87.88%`), `top@256` tụt còn `82.49%`. |
| **MVTec LOCO** *(Blind, 5 lớp)* | −0.031 pp (**EQUIV**) | **+2.318 pp (WIN)** | **+6.745 pp (WIN)** | Thắng cả nhánh Structural (`+3.690 pp`) và Logical (`+2.502 pp`). |
| **MVTec AD 2 `test_public`** *(Blind, 8 lớp)* | −0.025 pp (**EQUIV**) | **−2.503 pp boot / −2.531 pp CSV (LOSS)** | **+2.669 pp (WIN)** | Ngoại lệ duy nhất: `top@256` tăng `AUPRO@5` ở vùng siêu nhỏ (`<0.2%`) nhưng tụt Pixel AP (`22.58%` vs `25.19%` của `B+@256`), còn `B+@256` trung thành hơn với gốc FP16 (`42.50% / 25.19%` vs `42.94% / 24.96%`). |
| **BTAD** *(Re-check mô tả, 3 lớp, không boot)* | +0.01 pp *(CSV)* | −0.33 pp *(CSV)* | +3.43 pp *(CSV)* | `B+@256` giữ nguyên Pixel AP (`73.12%` vs `73.02%`), còn `top@256` tụt `−4.44 pp` AP so với FP16 (`−4.53 pp` so với `B+@256`). |

### Mở rộng Độ bền & Chi phí Thực tế (Stage 3 & Stage 6)
- **Backbone nhỏ hơn (DINOv2-S/14):** `B+ full` chỉ còn **`69.8 KiB`/lớp** (giảm **84.3%** so với `FP16` `443.5 KiB`) mà giữ nguyên **`81.75%`** so với `81.77%`. Ở `64 KiB`, `B+` vượt `top-INT8` **+1.13 pp** (`81.70% vs 80.57%`).
- **Ít ảnh mẫu (`N_build = 16`):** `B+ full` (`83.07%`) vẫn giữ ngang `top_int8_full` (`83.08%`).
- **Tốc độ trên GPU NVIDIA L4:** Nạp một lớp `B+@256` chỉ mất **~2.54 ms** (trong đó QR ~1.65 ms), chạy suy luận hết **44–58 ms/ảnh**, đỉnh VRAM chỉ **~234 MiB**.
- **Stage 6 (Lý giải `v3`):** Xoay trái $C_D$ (dàn đều theo trục chiều đặc trưng $D=768$) làm `Peak/L2` giảm gần 6× (`0.955 -> ~0.165`) và giảm mạnh sai số dự đoán rò rỉ phổ có dấu từ `0.513` (`Raw-INT4 @64`) xuống `~0.113–0.117`.

---

## 4. Kết luận Ngắn gọn & Vị trí Các Tài liệu Chi tiết
- **Dùng cho thực tế dưới trần `≤ 256 KiB`:** Chọn **`SC203 B+` (`adaptive-INT8`)** — trung thành nhất với detector gốc, giảm 64–84% dung lượng.
- **Dùng cho mức siêu nén `≤ 64–156 KiB`:** Chọn **`SC203 v3` (`adaptive-2D-DCT-INT4`)** — giảm >90% dung lượng và thắng áp đảo `Raw-INT4` lẫn `B+` ở `64 KiB`.
- **Chi tiết chuyên sâu:** Xem [`TONG_KET_SC203_BPLUS_FINAL.md`](TONG_KET_SC203_BPLUS_FINAL.md), [`STAGE6_V3_GEOMETRY_REPORT.md`](STAGE6_V3_GEOMETRY_REPORT.md), cùng danh mục toàn bộ số liệu tại [`../results/MANIFEST.csv`](../results/MANIFEST.csv) và [`../README.md`](../README.md).
