# RÀ SOÁT SC203 (STAGE 0–7) & ĐỀ XUẤT HƯỚNG HẠ TRẦN BỘ NHỚ

> **Ngày:** 07/12/2026 · **Phạm vi:** toàn bộ báo cáo và kết quả trên Drive [`SC203_FINAL_MODEL`](https://drive.google.com/drive/folders/1cpKJ78CwmpLPKRYYzScuE_r3V0bmqAvN), gồm Stage 7 (S2 được chốt ngày 07/12).
> **Cách làm:** Claude đọc báo cáo, sau đó phản biện 2 vòng với Gemini 4 Neon High (qua Antigravity CLI). Mục 5 ghi lại những chỗ hai bên bất đồng.
> **Tiếp nối:** phần "thiếu baseline" ở mục 2 đã được triển khai thành [`results/baseline_package_v1/`](../results/baseline_package_v1/README.md) (Stage 8).

## Kết luận

**Ở 64 KiB, khoảng 80% chất lượng mất đi là do cắt bớt cột (cắt hạng), không phải do lượng tử.** Muốn hạ trần bộ nhớ của mỗi sản phẩm thì phải giữ được nhiều cột hơn trong cùng số byte. Tinh chỉnh INT4 thêm chỉ còn gỡ lại được tối đa 0.18 pp. Trước khi thử hướng mới, nhóm cần một tập blind chưa từng mở và bootstrap theo cả lớp.

| Số liệu chính (Dev-27, AUPRO@0.05) | Giá trị |
| :--- | :---: |
| Mất do cắt hạng @64 KiB | **0.72 pp** |
| Mất do lượng tử INT4 (S2) @64 KiB | 0.18 pp |
| S2 @64 KiB vs `top_fp16_full` | 83.17% vs 84.07% |
| S2 full vs FP16 full | −0.087 pp `[−0.119, −0.056]` |

---

## 1. Phần chất lượng còn mất nằm ở đâu

Mốc so sánh là `top_fp16_full` = **84.07%**. Cột "Mất do cắt hạng" = FP16 full − FP32 cùng số cột. Cột "Mất do lượng tử" = FP32 cùng số cột − S2.

| Ngân sách | S2 | FP32 cùng số cột | Mất do cắt hạng | Mất do lượng tử | Tổng |
| :---: | :---: | :---: | :---: | :---: | :---: |
| full | 83.98 | 84.07 | 0.00 | 0.09 | 0.09 |
| 128 KiB | 83.84 | 83.92 | 0.15 | 0.08 | 0.23 |
| 64 KiB | 83.17 | 83.35 | **0.72 (80%)** | 0.18 | 0.90 |

So sánh các arm ở 64 KiB (Dev-27 AUPRO@0.05, %):

| Arm | AUPRO@5 |
| :--- | ---: |
| FP16 full (mốc) | 84.07 |
| FP32, 80+80 cột | 83.35 |
| **S2 (GPTQ)** | **83.17** |
| S1 (clipping) | 82.90 |
| C0 (2D-DCT) | 82.69 |
| B+ INT8 | 81.59 |
| top INT8 | 77.75 |
| INT4 raw | 77.25 |

- **Các cơ chế đã bão hòa:**
  - Chọn phép xoay: 2D-DCT, xoay trái và Haar ngẫu nhiên cho kết quả tương đương nhau.
  - QR lúc nạp: ảnh hưởng ≤0.01 pp ở INT8.
  - Tinh chỉnh INT4: tối đa chỉ còn 0.18 pp để gỡ lại.
- **Những chỗ còn dư địa:**
  - Chọn giữ cột nào: lấy cột cách đều (strided) cho +0.555 pp ở C0 và +0.75 pp ở B+.
  - Chia ngân sách giữa 2 thang: `spectral_optimal` cho +0.44 pp, nhưng Pixel AP giảm 1.51 pp (55.84 → 54.33).

> **Lưu ý:** cột "FP32 cùng số cột" lấy từ `fp32_matched` của Stage 6, còn S2 lấy từ Stage 7. Hai bên có cùng số cột trên cùng Dev-27, nhưng đến từ hai lần chạy khác nhau.

---

## 2. Sáu điểm yếu của protocol (xếp theo mức nghiêm trọng)

1. **Không còn tập test nào sạch (nghiêm trọng).**
   - Dev-27 đã được dùng để chọn phương án ở Stage 1, 2, 6 và 7.
   - Các tập blind đã mở ở Stage 4. S2 được đánh giá lại trên chính các tập đó (có ghi nhãn `NOT BLIND`), nên **S2 chưa có lần kiểm chứng blind nào**.
   - Cảnh báo thực tế: trên Dev, C0 suýt đạt EQUIV (cận dưới CI là −0.501). Nhưng trên tập blind, C0 bị LOSS ở MPDD (−0.84) và LOCO structural (−1.40).
2. **Bootstrap chỉ lấy mẫu lại ảnh (nghiêm trọng).**
   - 27 lớp bị coi là cố định nên CI rất hẹp: S2 vs FP16 chỉ rộng 0.06 pp.
   - Trong khi đó chênh lệch giữa các lớp lại lớn: strided cho MVTec −0.30 nhưng VisA +1.41; ở AD2, S2@128k là −0.24.
   - Cần bootstrap hai tầng (lấy mẫu lớp, rồi đến ảnh) và báo thêm **phân vị 10% AUPRO theo lớp**.
3. **Thiếu baseline (cao).**
   - Chưa có các baseline sau:
     - chọn cột ngẫu nhiên với cùng số byte;
     - FP16/INT8 nén bằng zstd/LZMA;
     - coreset/PQ trên cùng backbone DINOv2-B/14.
   - Con số PatchCore 70.5% *không hẳn* do cấu hình sai: đó là AUPRO@0.05, còn các bài báo báo AUPRO@0.30 (~93%). Cần báo thêm @0.30 để đối chiếu.
4. **Chỉ báo 3 mức ngân sách (cao).**
   - Nên vẽ đường Pareto ở các mức 16/24/32/48/64/96/128/full KiB.
   - Nên dùng một con số tiêu đề là **`KiB@EQUIV`**: số KiB nhỏ nhất mà vẫn tương đương FP16 full.
5. **Chưa định nghĩa rõ "trần bộ nhớ" (trung bình).**
   - Trần này là dung lượng lưu trữ (flash) hay RAM/VRAM sau khi giải nén? Sau QR, bank `B+@256` chiếm khoảng 1 MiB VRAM.
   - Tiết kiệm vài trăm KiB chỉ có ý nghĩa khi nhiều sản phẩm chạy chung một thiết bị, và kịch bản này cần được định lượng.
6. **Những điểm nhỏ hơn (thấp).**
   - "Adaptive duality" chọn phía minor 152/152 lần, thực chất là luôn lưu minor.
   - S2 chưa được thử với `N_build = 16`.
   - I-AUROC có được báo nhưng không nằm trong cổng quyết định nào.
   - Cổng chọn S2 (Δ ≥ 0.30 và cận dưới Bonferroni > 0) đúng với protocol của Stage 7, nhưng dễ bị nhầm với quy tắc WIN ±0.50.

---

## 3. 12 hướng để giữ thêm cột hoặc tăng chất lượng trên mỗi byte

Các con số "lợi ước tính" được suy ra từ số liệu Dev-27 hiện có, **chưa phải kết quả đo**.

| Mã | Hướng | Lợi @64k | Byte | Chi phí / rủi ro | Trade-off | Ưu tiên |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **A** | Lưu `b = Qᵀμ` thay cho μ (điểm số bằng đúng ‖Qᵀx − b‖²) | +0.05–0.1 pp, lợi lớn hơn ở ≤32k | **−2.7 KiB** (~7 cột INT4) | Gần như bằng 0 | Không có. Do Gemini đề xuất, Claude đã kiểm tra lại đại số | TN 1 |
| **B** | Chẩn đoán năng lượng lỗi theo từng hướng eigen (tỉ lệ lỗi / bình thường theo chỉ số) | Là điều kiện để làm C, D, F | — | Rẻ, chỉ chạy trên MVTec-15 | Cho biết hướng nào thực sự mang tín hiệu | TN 1 |
| **C** | Chọn dải cột theo kết quả chẩn đoán; tách việc chọn τ khỏi việc cắt cột | +0.3–0.6 pp | Không đổi | Không tốn latency; phụ thuộc bộ dữ liệu | Nhắm thẳng vào 80% phần mất. Rủi ro: kết quả lệch giữa MVTec và VisA | TN 2 |
| **D** | Lượng tử dưới 4 bit (NF3, hoặc trộn INT4/INT2) kết hợp S2 để giữ thêm cột | +0.3–0.5 pp | Thêm 33–60% số cột | Giải nén chậm thêm 1–2 ms; rủi ro khi `N_build` nhỏ | Đổi phần độ chính xác dư thừa lấy hạng | TN 3 |
| **E** | Lưu dạng echelon/Grassmann `U = P[I; X]` (pivot RRQR, áp dụng sau khi xoay) | +0.1 pp @64k, hiệu quả rõ ở 128k/full | −10% @64k, −26% @full | S2 phức tạp hơn; rủi ro về điều kiện số | Kết hợp với D có thể đưa full rank xuống ~90–115 KiB | TN 4 |
| **F** | Không gian chết dùng chung cho cả thiết bị; mỗi sản phẩm chỉ lưu phần riêng | Phụ thuộc mức chồng lấn g | Giảm theo g | ~1 MB dùng chung | Ước tính giảm ~2× là quá lạc quan: minor chỉ có ~130–214 chiều nên g ≤ ~130. Phải đo trước | TN 4 |
| **G** | Dictionary chung giữa các sản phẩm (cơ sở chung + hệ số riêng của từng sản phẩm) | +0.2–0.4 pp khi P ≥ 20 | −30–50% khi chia đều | Phức tạp; khó thêm sản phẩm mới | Đổi bộ nhớ toàn hệ thống lấy tính độc lập của từng sản phẩm | Sau |
| **H** | Chia ngân sách lệch giữa 2 thang (20/80, hoặc chỉ dùng 784 + pooling 2×2) | +0.2–0.4 pp AUPRO | Dồn cột cho thang 784 | Latency chỉ giảm ~8–15% | Nếu chỉ dùng 784 thì Pixel AP giảm 1.5 pp (55.84 → 54.33) | Sau |
| **I** | Dead-zone LUT + mã hóa entropy (ANS/Huffman) | ~0 pp | −25–35% trên đĩa | Giải mã chậm thêm 1–3 ms; VRAM không đổi | Chỉ giảm dung lượng lưu trữ, không giảm RAM | Sau |
| **J** | Trọng số Mahalanobis có shrinkage/bandpass, lưu riêng và áp dụng sau QR | Chưa chắc (−0.5 đến +0.4) | +320 B | Có thể khuếch đại không gian chết | Nếu gộp trọng số vào scale cột thì QR sẽ xóa mất | Sau |
| **K** | Lưu mean ở INT8 (nếu không làm A) | +0.05 pp | −1.5 KiB | Không tốn gì | Lợi nhỏ nhưng miễn phí | Sau |
| **L** | DINOv2-S/14 + S2 (~35 KiB ở full) | Thấp hơn B/14 S2 khoảng 1–1.5 pp | Bank giảm còn khoảng ½ | Backbone nhẹ hơn 4×, nhanh hơn 2–3× | Là điểm Pareto về VRAM/latency, không phải về số byte bank | Sau |

**Byte cho mỗi cột (B/14):** INT4 = 386 B, INT8 = 770 B, FP16 = 1536 B.
- Mean ở FP16 cho 2 thang chiếm 3 KiB, tức khoảng 5% ngân sách 64 KiB.
- Ở 64 KiB, INT4 giữ được 80 cột mỗi thang. Full minor có khoảng 189 cột (thang 392) và 214 cột (thang 784).

---

## 4. Thiết lập lại protocol, rồi chạy 4 thí nghiệm theo thứ tự

**Thiết lập lại trước khi chạy:**
- Phát triển trên MVTec-15, kiểm tra một lần trên VisA-12.
- Khóa một tập blind mới: Real-IAD; có thể thêm AD2 private qua server chính thức.
- Dùng bootstrap hai tầng.
- Báo AUPRO@0.05 và AUPRO@0.30, Pixel AP, I-AUROC và phân vị 10% theo lớp.

### Thí nghiệm 1: Đường Pareto, baseline và hai cải tiến miễn phí
- Vẽ đường Pareto từ 16 KiB đến full, tính `KiB@EQUIV` cho B+, C0 và S2.
- Baseline: chọn cột ngẫu nhiên với cùng số byte; FP16/INT8 nén bằng zstd/LZMA.
- Làm mục A (`b = Qᵀμ`) và chẩn đoán B trên MVTec-15.
- *Không có cổng quyết định.* Kết quả chẩn đoán B sẽ quyết định có làm C và F hay không.

### Thí nghiệm 2: Chọn dải cột theo chẩn đoán (C)
- So sánh contiguous, strided và dải chọn theo chẩn đoán ở 32/64/128 KiB.
- Tách τ khỏi việc cắt cột: so sánh "hạ τ + lượng tử mạnh hơn" với "τ = 0.99 + cắt cột".
- **Cổng:** cần đạt đủ các điều kiện sau:
  - Δ AUPRO@0.05 > +0.30 và cận dưới CI > 0 (bootstrap hai tầng);
  - Pixel AP và I-AUROC giảm < 0.30 pp;
  - phân vị 10% theo lớp giảm < 1.0 pp.

### Thí nghiệm 3: Dưới 4 bit để giữ thêm cột (D)
- Chạy NF3 + S2 (thêm 33% cột) và trộn INT4/INT2 + S2.
- Chạy với `N_build = 128` và `N_build = 16`.
- **Cổng:** cần đạt đủ các điều kiện sau:
  - lợi > +0.25 pp ở 64 KiB, hoặc không thua ở 40–48 KiB;
  - tỉ lệ rò năng lượng < 1.2, kể cả khi `N_build = 16`;
  - thời gian nạp < 5 ms.

### Thí nghiệm 4: Echelon (E) hoặc không gian chung (F)
- Chọn **E** nếu mục tiêu là đưa `KiB@EQUIV` xuống dưới 128 KiB.
- Chọn **F** nếu kịch bản thực tế là nhiều sản phẩm chạy trên một thiết bị. Trước đó cần đo mức chồng lấn g giữa các lớp.
- **Cổng cho F:** ở 32 KiB không thua bản tốt nhất ở 64 KiB (cận dưới CI > −0.50 pp). Số byte được tính chia đều cho P = 1, 10, 100 và 1000 sản phẩm.

---

## 5. Năm chỗ Claude đã chỉnh lại Gemini (Gemini đã đồng ý)

| Nhận định ban đầu của Gemini | Đã sửa thành |
| :--- | :--- |
| Eigenvalue nhỏ là nhiễu ước lượng vì `N_build ≤ 128` | Covariance được ước lượng từ 100k–400k patch, không phải từ 128 ảnh. Giả thuyết hợp lý hơn: đó là "không gian chết" của DINOv2 mà ảnh lỗi cũng không kích hoạt. |
| Trọng số Mahalanobis được "gộp vào scale cột nên không tốn byte", lợi +0.4–0.9 pp | QR lúc nạp chuẩn hóa lại các cột nên xóa mất trọng số. Trọng số phải được lưu riêng. Lợi ước tính hạ xuống "chưa chắc". |
| PatchCore bị cấu hình sai | 70.5% là AUPRO@0.05; con số ~93% trong các bài báo là AUPRO@0.30. |
| Chỉ dùng thang 784 thì latency giảm 20% | Thang 392 chỉ có 1/4 số token nên latency giảm ~8–15%, và Pixel AP giảm 1.51 pp. |
| S/14 thắng B/14 ở 64 KiB | S/14 B+ (81.70) chỉ thắng B/14 B+ (81.59); B/14 S2 @64k đạt 83.17. |

Đóng góp đáng kể của Gemini: ý tưởng lưu `b = Qᵀμ` (mục A), danh sách các baseline còn thiếu, và đề xuất khóa Real-IAD làm tập blind mới. Gemini có một nhận định sai: cho rằng nhóm "không báo metric ảnh", trong khi thực tế I-AUROC có trong các bảng.

---

## 6. Nguồn và giới hạn

- Báo cáo trên Drive đã dùng: `TONG_KET_SC203_BPLUS_FINAL.md`, `STAGE6_V3_GEOMETRY_REPORT.md`, `POSTHOC_MECHANISM_AND_QR_REPORT.md`, `09_stage7_v3_optim/dev27/STAGE7_V3_OPTIM_REPORT.md`, `09_stage7_v3_optim/postlock/STAGE7_POSTLOCK_REPORT.md`, `stage7_lock_v2_manifest.json`.
- Code Stage 7 không có trong repo. Cách hiểu S1 và S2 dưới đây là suy ra từ tham số trong manifest:
  - S1: clipping theo cột (α ≈ 0.74).
  - S2: lượng tử kiểu GPTQ, dùng hiệp phương sai build làm Hessian (gamma 0.01, act-order, blocksize 1).
- Các con số "lợi ước tính" ở mục 3 là phỏng đoán dựa trên dữ liệu hiện có, chưa phải kết quả đo.
