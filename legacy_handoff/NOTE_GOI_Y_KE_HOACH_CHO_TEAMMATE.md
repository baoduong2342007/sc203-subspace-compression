# Note Góp ý Kỹ thuật cho Kế hoạch Sửa Lỗi (`SC203`)

Kế hoạch sửa bạn viết rất sát review và `HANDOFF_CHO_TEAMMATE.md`. Trước khi chạy, chỉ cần chỉnh **6 điểm kỹ thuật** dưới đây để khớp đúng mã nguồn hiện tại và tránh bug / lệch số:

---

## 3 điểm quan trọng (tránh bug code và lệch số)

### 1. Mục C.1 (`metrics_ext.py`, `eval_v2_visa_512.py`, `ablate_multiscale_subspace.py`) — Tránh chia cho `0` và ghi đè trộn lẫn CSV
- Trong `cg-mix-experiment/metrics_ext.py` (`ExtendedLocalization.__init__`, quanh dòng 86): **phải lọc `eligible = area[1:] >= min_small_area` trước**, rồi mới tính `np.quantile(area[1:][eligible], 0.25)` và `small = eligible & (area[1:] <= q25)`.
  - *Lý do:* Nếu tính Q25 trên toàn bộ `area[1:]` trước rồi mới loại vùng `< min_small_area`, thì các lớp như `candle`, `macaroni1`, `macaroni2` (vốn có `Q25 = 1 px`) khi chạy `min_small_area = 4` sẽ ra `small_count = 0` và crash chia cho `0`.
- Trong `patchcore-hybrid-agreement/eval_v2_visa_512.py` (dòng 49–55): script này chỉ chạy `v2-s14`/`v2-b14` rồi **ghép đè** vào `visa_highres_mask_512.csv` (vốn chứa sẵn dòng `v1`, `Dinomaly-B/14`, `SubspaceAD-B/14` do `ablate_multiscale_subspace.py` tạo ra). Khi `min_small_area > 0`:
  - Xuất ra tệp CSV riêng (ví dụ `visa_highres_mask_512_min{N}.csv`) để không trộn `v2` đã lọc với đối thủ chưa lọc.
  - Đồng thời truyền `--min-small-area` vào phần audit `512²` của `patchcore-hybrid-agreement/ablate_multiscale_subspace.py` để chạy lại cả `Dinomaly`, `SubspaceAD` và `v1` dưới cùng bộ lọc.

### 2. Mục C.2 (`run_4options_tournament.py`) — Đặt tên, thêm đặc trưng 5 block & xóa cache cũ
- **Đặt tên biến thể mới là `7_v2_final`** (không dùng `6_v2_final` vì đang có sẵn `6_SYNERGY_zoom`, dễ trùng tiền tố `6_`).
- **`extract_all_features()` chưa tính trung bình 5 block `(5..9)`:** Hiện hàm này mới trả về trung bình 3 block `(5,7,9)` (`*_v1`) và 4 block `(5..8)` (`*_v2`), dù cả 5 block `(5,6,7,8,9)` đã nằm trong `ALL_EXTRACT_BLOCKS`. Cần bổ sung nhánh trung bình 5 block (`t392_v2_5blk`, `t784_v2_5blk`, `gd_v2_5blk`) trong `extract_all_features()` cho `7_v2_final`.
- **`0_v1_locked`:** Nên gọi đúng `v1_fit_head` (thay vì `fit_head_v2`) để tái lập khớp hoàn toàn với `benchmark_multiscale_subspace.py`.
- **Checklist chạy GPU (Giai đoạn D):** Nhắc xóa thư mục `outputs/v2-tournament/cache/` trước khi chạy lại `run_4options_tournament.py`, nếu không script sẽ đọc lại cache cũ và bỏ qua bước tính lại.

### 3. Giai đoạn A & B (Biểu đồ Pareto FP16) — Đừng vẽ `SubspaceAD @ 392+784` ở mốc `~3 MiB`
- Con số `~3 MiB` trong README cũ là ước lượng **FP32**. Theo `subspacead_fp16_measured_bytes.json`, 1 thang `392 px` của `SubspaceAD-B/14` trên VisA ở chuẩn **FP16** là `773–849 KiB`, nên 2 thang `392+784` ở **FP16** chỉ khoảng **`~1,6 MiB`** (ứng với tỉ lệ nén **`~3,5–4×`** mà Claim mới ở Giai đoạn B đã nêu).
- Trên biểu đồ Pareto FP16 (`multiscale-pareto.png`), đặt điểm ước lượng của `SubspaceAD-B/14 @ 392+784` tại **`~1,6 MiB`** bằng marker rỗng và chú thích *"ước lượng 2× FP16 từ 392 px, chưa đo trực tiếp"* để khớp 100% với số trong văn bản.

---

## 3 điểm nhỏ cần lưu ý thêm

### 4. Mục C.7 (`models/`) — Giữ nguyên `models/`, không chỉnh sửa
- Báo cáo `02` đang ghi rõ *"thư mục `models` nguyên vẹn 100%, không chỉnh sửa"*. Vì vậy giữ nguyên hoàn toàn `models/` (kể cả `models/THIRD_PARTY_NOTICES.md`), chỉ cập nhật `THIRD_PARTY_NOTICES.md` ở `BAO_CAO_TONG_HOP/` và `patchcore-hybrid-agreement/`.

### 5. Giai đoạn B (Báo cáo `06` — vai trò BTAD đối với dòng Hybrid)
- Với riêng dòng **Hybrid**, **BTAD đúng là tập mù sạch** (được thêm vào đánh giá sau khi `frozen_protocol.json` đã khóa dòng Hybrid). Chỉ có `KolektorSDD2` và `Magnetic Tile` là không mù với Hybrid, nên giữ nguyên cách gọi BTAD là tập mù cho Hybrid ở báo cáo `06`.

### 6. Giai đoạn A (Tự cài Wilcoxon bằng NumPy không có `scipy`)
- Khi tự cài `wilcoxon` bằng NumPy, nhớ:
  1. Loại các cặp có hiệu bằng `0` (`zero_method="wilcox"`).
  2. Dùng xếp hạng trung bình (average rank) khi có các giá trị `|d|` trùng nhau.
- Làm đúng 2 bước này để khớp p-value với `multiscale-paired-stats.csv` (nhất là trên các lớp MVTec có `I-AUROC = 100%`).
