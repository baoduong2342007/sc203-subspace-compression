# Hướng dẫn Bàn giao Mã nguồn & Sửa Lỗi Báo cáo (`SC203 Scientific Method`)

Tài liệu này đi kèm gói `SC203_MA_NGUON_VA_HUONG_DAN_SUA.zip` và bản review độc lập `REVIEW_KET_QUA_VA_BAO_CAO.md` để teammate tiếp tục xử lý mà không cần tốn thêm token dò lại codebase.

---

## 1. Cách giải nén và ghép gói

Gói nén giữ nguyên cấu trúc thư mục tương đối gốc (`models/` nằm ngang hàng với `test/`) để `test/sota-competitors-benchmark/common.py` import đúng mà không cần sửa đường dẫn:

```text
<thu_muc_goc>/
├── models/
│   └── src/patchcore_budget/...
└── test/
    ├── cg-mix-experiment/
    ├── multiscale-subspace-public/
    ├── patchcore-compression/cache/*.json
    ├── patchcore-hybrid-agreement/
    ├── sota-competitors-benchmark/
    ├── BAO_CAO_TONG_HOP/      <-- lấy từ SC203_BAO_CAO_VA_KET_QUA.zip (nếu chưa có)
    └── KET_QUA_CHAY/          <-- lấy từ SC203_BAO_CAO_VA_KET_QUA.zip (nếu chưa có)
```

- Giải nén `SC203_MA_NGUON_VA_HUONG_DAN_SUA.zip` vào một thư mục cha bất kỳ.
- Nếu teammate chưa có thư mục báo cáo & kết quả chạy, giải nén thêm `SC203_BAO_CAO_VA_KET_QUA.zip` sao cho `BAO_CAO_TONG_HOP/` và `KET_QUA_CHAY/` nằm trực tiếp bên trong `test/`.

---

## 2. Những gì đã loại trừ để gói nhẹ

Để giữ gói gọn nhẹ khi gửi cho teammate, các thành phần nặng sau đã được loại trừ:
- Môi trường ảo & cache build: `.venv/`, `__pycache__/`, `.git/`, `.pytest_cache/`, `.torch-cache/`, `.uv-cache/`
- Ảnh dữ liệu thô: các ảnh gốc trong `data/` (MVTec AD, VisA, BTAD, KolektorSDD2, Magnetic Tile)
- Trọng số mô hình, checkpoint và bank nhị phân: `checkpoints/`, `models/encoders*`, các file `.pt`, `.pth`, `.safetensors`, `.npz`, `.npy`, `.ckpt`, `.bin`, `.onnx`, `.zip`, `.tar`, `.gz`
- Toàn bộ thư mục `outputs/` và `results/` (các bảng tổng hợp và file JSON/CSV kết quả đã nằm đầy đủ trong `SC203_BAO_CAO_VA_KET_QUA.zip`).

**Lưu ý:** Toàn bộ **32 tệp `manifest*.json`** khóa chia tập (`15` MVTec + `12` VisA + `3` BTAD + `1` KolektorSDD2 + `1` Magnetic Tile) **ĐÃ được đóng gói đầy đủ** để teammate đối chiếu `manifest_sha256` và tái lập đúng split khi có ảnh gốc.

---

## 3. Bản đồ mã nguồn chính

| Thành phần | Vai trò chính | Tệp quan trọng cần xem |
| :--- | :--- | :--- |
| `test/patchcore-hybrid-agreement/` | Phát triển & benchmark dòng `Multiscale-Subspace v1/v2` và Hybrid | `multiscale_subspace.py`, `benchmark_multiscale_subspace.py`, `run_4options_tournament.py`, `ablate_multiscale_subspace.py`, `eval_v2_visa_512.py`, `search_50.py` |
| `test/sota-competitors-benchmark/` | So sánh SOTA, profiling FP16 đồng chuẩn, audit mask & thống kê | `common.py`, `run_trainable_sota.py`, `run_training_free_sota.py`, `profile_sota.py`, `audit_regions_and_fp16.py`, `analyze_and_report.py`, `frozen_protocol.json`, `frozen_protocol_errata.json` |
| `test/multiscale-subspace-public/` | Gói public MIT (`ms_subspace`) | `pyproject.toml`, `README.md`, `ms_subspace/`, `tests/test_ms_subspace.py`, `docs/`, `assets/` |
| `test/cg-mix-experiment/` | Evaluator 10 thước đo & biến thể `cg-mix` | `metrics_ext.py` (`ExtendedLocalization`), `cg_mix.py` |
| `models/` | Thư viện lõi `patchcore_budget` và kiến trúc Hybrid gốc (giữ nguyên vẹn) | `src/patchcore_budget/datasets.py`, `src/patchcore_budget/io.py` |
| `test/patchcore-compression/cache/` | Manifest chia tập MVTec AD (15 lớp) | `*.json` |

---

## 4. Ba nguyên nhân gốc trong code đã soi sẵn

Khi đối chiếu `REVIEW_KET_QUA_VA_BAO_CAO.md` với mã nguồn, 3 vấn đề khó hiểu nhất ở phần kết quả thực nghiệm đều có nguyên nhân trực tiếp trong code:

1. **Bug 1 (Mục 3.4 — Lệch số giải đấu & cấu hình `v2` cuối khác giải đấu):**
   - Trong `test/patchcore-hybrid-agreement/run_4options_tournament.py` (dòng 597–599):
     ```python
     b_256 = sample_paths(data["splits"]["build"]["paths"], 256, 0)
     b_128_set = set(sample_paths(data["splits"]["build"]["paths"], 128, 0))
     sel_128 = torch.as_tensor([i for i, p in enumerate(b_256) if p in b_128_set], dtype=torch.long)
     ```
     Vì hai lần `rng.choice(..., replace=False)` không lồng nhau, giao `b_256 ∩ b_128_set` trên VisA (`N ≈ 700–900`) chỉ còn **~40–50 ảnh** thay vì 128 ảnh. Điều này kéo tụt điểm baseline `0_v1_locked` trong giải đấu (`80,55` so với `81,58` VisA `SmallPRO@5`; `95,87` so với `96,48` `I-AUROC`), làm phóng đại mức cải thiện của các phương án 256 ảnh.
   - Ngoài ra, giải đấu (`run_4options_tournament.py`) thử **4 block `(5,6,7,8)`**, `tail_cap=256 / ctx=32`, `alpha` động theo `snr_gate`, `blur=0,35`, `k_deep=16 / k_early=12`. Trong khi bản `v2` khóa cuối (`multiscale_subspace.py` và `benchmark_multiscale_subspace.py`) dùng **5 block `(5,6,7,8,9)`**, `tail_cap=224 / ctx=48`, `alpha=0,16` cố định, `blur=0,25`, `k_deep=14 / k_early=10`. Tệp "kiểm chứng 7 lớp" được nhắc trong báo cáo 03 không tồn tại trong code/output.

2. **Bug 2 (Mục 3.8 — Mâu thuẫn độ trễ của PA 3a):**
   - Trong `run_4options_tournament.py` (dòng 500–538, sinh ra `latency_bench.json`), hàm `benchmark_gpu_latency` cắt encoder xuống **9 block** (`enc9.blocks = enc9.blocks[:9]`), nên đo được `46,6 → 42,3 ms`.
   - Bản `v2` khóa cuối trong `multiscale_subspace.py` dùng **10 block** (`V2_BLOCKS = (5..9)`) kèm trích block sớm `(1,3)` và blur. Khi đo đồng chuẩn FP16 ở `test/sota-competitors-benchmark/profile_sota.py` (`resource_profile_summary.csv`), `v2` **chậm hơn `v1`** (`S/14`: `17,3–17,9 → 20,5–24,2 ms`; `B/14`: `35,9–36,7 → 37,8–38,4 ms`), và độ trễ `e2e_p50` (`52,7–68,1 ms` cho `v2-B/14`) chưa được đưa vào các bảng tổng hợp chính.

3. **Bug 3 (Mục 3.9 — Baseline huấn luyện thiếu ngân sách / sụp đổ cấu hình):**
   - Trong `test/sota-competitors-benchmark/run_trainable_sota.py`:
     - `select_unified_build_paths` (dòng 121–135) cắt trần tập train unified VisA cho Dinomaly/INP-Former xuống `max_per_cat=300` (`max_total=3600`) và chỉ chạy `vit_steps=3500` (dòng 903) trên feature cache `bfloat16` không augmentation.
     - `run_supersimplenet_suite` (dòng 603–689) dùng vòng train tự viết tối đa `80` epochs / cap `1.000` steps trên feature cache `bfloat16` với `adapt_cls_features=False`, dẫn tới lỗi nặng trên `mvtec/screw` (`46,34%` I-AUROC).

---

## 5. Checklist sửa theo 2 mức ưu tiên

*(Chi tiết từng con số và vị trí báo cáo xem thêm trong `REVIEW_KET_QUA_VA_BAO_CAO.md` đi kèm trong zip.)*

### Mức 1: Bắt buộc — Chuẩn hóa toàn bộ báo cáo (không cần chạy lại GPU)
- [ ] **Hạ tông & sửa claim chính:** Đổi từ "SOTA về định vị lỗi nhỏ" sang *"bank nhỏ hơn ~3,5–4× ở cùng chuẩn FP16 so với `SubspaceAD @ 392+784` (và nhỏ hơn hàng trăm đến hàng nghìn lần so với RAD/Dinomaly/RD4AD), không cần gradient training, đạt độ chính xác ngang baseline ở cùng độ phân giải và mạnh nhất trên MVTec AD"*.
- [ ] **So sánh cùng độ phân giải (Mục 3.2):** Đưa `SubspaceAD-B/14 @ 392+784` vào bảng chính và biểu đồ Pareto; nêu rõ chỉ số duy nhất thua trong `7/8` là `VisA SmallPRO@5` (`81,98%` vs `82,53%`).
- [ ] **Minh bạch vùng 1 px trên VisA (Mục 3.1):** Nêu rõ `79,7%` vùng nhỏ ở `224²` và `57,3%` ở `512²` là vùng `1 px` (kèm nhận xét độ vững trên MVTec nơi trung vị Q25 là `141 px`).
- [ ] **Sửa vai trò dev/blind (Mục 3.3):** Sửa khớp với `frozen_protocol_errata.json` (`dev = mvtec_ad, kolektor_sdd2`; với v2, VisA + MVTec là dev, Kolektor + Magnetic đã từng dùng trước đó nên chỉ có **BTAD** là tập mù sạch). Tạo file khóa riêng cho `v2` nếu công bố.
- [ ] **Sửa câu chuyện chọn cấu hình & độ trễ (Mục 3.4, 3.8):** Trình bày trung thực việc chỉnh từ 4 block sang 5 block và `alpha = 0,16` sau khi xem hồi quy lớp dev; thêm cột `e2e_p50` và bỏ claim "PA 3a bù trọn chi phí thêm 5 block".
- [ ] **Bổ sung kết quả bất lợi & kiểm định (Mục 3.5, 3.6, 3.7):**
  - Thêm bảng từng lớp BTAD (`01`, `02`, `03`), bỏ claim "sweep #1 cả 4 thước đo" và "#1 Magnetic Tile".
  - Nêu rõ kết quả bất lợi có ý nghĩa thống kê (`v2-B/14` thua `RAD-DINOv3` `-6,55 pp` MVTec Pixel AP, `Holm p = 0,020`), nêu rõ họ kiểm định Holm và ý nghĩa `± sd` 5 seed (cùng manifest, chỉ đổi seed fit bank, so với 1 seed đối thủ).
  - Bỏ dấu nhấn chọn lọc ở bảng Kolektor (nơi `v2` thua `v1` ở cả 3 bậc) và sửa các câu "#1" tính cả `v1`.
- [ ] **Baseline huấn luyện (Mục 3.9):** Bỏ hoặc gắn cảnh báo lỗi cho `SuperSimpleNet` (`mvtec/screw` 46,34%), bỏ diễn giải "thất bại trên vật thể xoay tự do"; bổ sung bảng ngân sách train thật của Dinomaly (`300 img/class`, `3.500 steps`), RD4AD (`60 ep / 400 steps` trên VisA và `200 ep / 1.200 steps`), SuperSimpleNet.
- [ ] **Sửa lỗi phụ, link & license (Mục 3.10–3.13):**
  - Tách câu ghép `14.000×` ở README 05 (`S/14` nhỏ hơn `13.993×` nhưng thua SP5; `B/14` thắng `+3,12 pp` với bank nhỏ hơn `4.907×`).
  - Thống nhất min bank thật sự (`128,3` / `356,0` / `481,2 KiB`), sửa `"0 NaN"` thành `"0 NaN trong các chỉ số đã tính"`, cập nhật thời gian fit Dual (`trung vị 2,26 s`, `max 4,13 s`), số RAD BTAD `6.790,6 MiB`.
  - Sửa 3 link hỏng trong báo cáo `05`, `06`, `14`; thống nhất bảng định nghĩa 4 giá trị latency HAC và sửa nhãn `(3 lớp)` ở báo cáo `07`.
  - Bổ sung `THIRD_PARTY_NOTICES.md`: license riêng của DINOv3, `vit_small_patch14_reg4_dinov2`, và điều khoản sử dụng của 4 bộ dữ liệu VisA, BTAD, KolektorSDD2, Magnetic Tile.

### Mức 2: Khuyến nghị thực nghiệm bổ sung (nếu có máy GPU + data gốc)
1. **Ưu tiên #1 (Mục 3.1):** Sửa/bổ sung bộ lọc diện tích tối thiểu (`area >= 4 px` hoặc `>= 16 px` ở độ phân giải gốc/`512²`) trong `eval_v2_visa_512.py` / `metrics_ext.py` và chạy lại bảng VisA để kiểm tra thứ hạng có còn giữ vững khi bỏ các chấm 1 px hay không.
2. **Ưu tiên #2 (Mục 3.5):** Chạy `v1` trên BTAD (`benchmark_multiscale_subspace.py --dataset btad --version v1 --arch s14/b14 --seed 0 1 2 3 4`) để tách rõ đóng góp thật của `v2` trên tập mù sạch.
3. **Ưu tiên #3 (Mục 3.4):** Sửa bug `sel_128` trong `run_4options_tournament.py` và chạy đúng cấu hình `v2` cuối (`5..9`, `alpha=0,16`, `tail_cap=224/ctx=48`, `blur=0,25`, `k_deep=14/k_early=10`) qua đúng harness giải đấu để có đối chứng nhất quán.
4. **Ưu tiên #4 (Mục 3.9):** Sửa hoặc loại bỏ SuperSimpleNet; nếu đủ thời gian, chạy Dinomaly/RD4AD đúng ngân sách chuẩn của bài gốc trên ít nhất các lớp trọng tâm.
