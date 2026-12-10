# STAGE 7 — NHẬN XÉT KHOA HỌC & BÁO CÁO KIỂM TOÁN ĐỘC LẬP `SC203 v3` (`lock_v2: S2`)

> [!NOTE]
> **Cập nhật hậu Stage 7:** Báo cáo này giữ nguyên nguyên trạng biên bản kiểm toán tại thời điểm chốt Stage 7 (`batch_size=4`, `S2@64k = 83.171%`, unit test Stage 0–7 `38/40`). Sau đó: **(1)** lưu ý diff provenance giữa `4abbeee8...` (`sc203_colab_bundle_v8_t4_l4.zip`) và `9992eac1...` ở Mục 1.2/3.1 đã được **đóng dứt điểm** qua gói đồng hành `11_baseline_package_v1` trên Google Drive (chỉ khác 5 hàm hỗ trợ runtime/T4, không ảnh hưởng thuật toán/metric); **(2)** toàn bộ bảng kết quả cuối của bài báo (`batch_size=8`, `S2@64k = 83.267%`, Bảng 8, Stage 8B/8C, AD 2 Private & kiểm toán `ClassF1`) được tổng hợp tại **[`STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md)** và **[`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)**; danh mục SHA-256 15 artifact Stage 7 lưu tại [`../results/stage7_v3_optim/MANIFEST.csv`](../results/stage7_v3_optim/MANIFEST.csv).

> **Ngày kiểm toán & đồng thẩm định:** 2026-12-07 · **Giao thức:** `sc203-stage7-v3.1-2026-12` · **Phần cứng thực thi:** `NVIDIA L4 (sm_89, tier=L4)` · **Phiên phản biện Codex:** `sc203_plan_bplus_v3_eval_v2` (`gpt-6.2-astra`, `reasoning_effort=high`, 8 lượt).
>
> **Kết quả gốc:** [`STAGE7_V3_OPTIM_REPORT.md`](../results/stage7_v3_optim/dev27/STAGE7_V3_OPTIM_REPORT.md) · [`STAGE7_POSTLOCK_REPORT.md`](../results/stage7_v3_optim/postlock/STAGE7_POSTLOCK_REPORT.md) · [`stage7_lock_v2_manifest.json`](../results/stage7_v3_optim/stage7_lock_v2_manifest.json) · [`stage7_dev27_decision.json`](../results/stage7_v3_optim/dev27/stage7_dev27_decision.json).

---

## 1. Nhận xét & Phán quyết Đồng thẩm định (Antigravity × Codex Co-Review Verdict)

### 1.1. Phán quyết khoa học

**Chốt `S2` (Left-DCT + Leakage-aware GPTQ INT4) làm encoder INT4 chính thức của `SC203 v3` (`lock_v2`), giữ nguyên `B0` (adaptive-INT8 + QR) cho `SC203 B+`.**

- `S2` là ứng viên **duy nhất** vượt toàn bộ **14/14 gate khóa trước** trên Dev-27 (`S1` — per-column MSE clipping — trượt đúng gate hiệu quả chính `+0.30 pp` ở 64 KiB khi đạt `+0.211 pp`).
- Tại ngân sách chính **64 KiB/lớp**, `S2` tăng **`+0.482 pp` AUPRO@5 quan sát** (`+0.488 pp` bootstrap mean) so với `C0` (`lock v1`), với **Bonferroni 97.5% CI `[+0.300, +0.680]`** (kiểm soát FWER $\le 0.05$ cho họ $K=2$), cùng kích thước container `SC3B` (**+0 byte**) và cùng decoder (`"codec": "int4_dct"`). Đồng thời `S2` thắng trực tiếp baseline clipping `S1` ở cả 3 ngân sách (`+0.272 pp` @64k, `+0.186 pp` @128k, `+0.135 pp` @full).
- Tại **full-rank** (`155.74 KiB` unw27 / `156.12 KiB` equal-macro, nhỏ hơn ~11× so với `top_fp16_full`), `S2` đạt **`83.98%`** (chênh `−0.087 pp` so với `top_fp16_full = 84.07%`, CI95 `[-0.119, -0.056]`, lọt gọn biên tương đương $\pm 0.50\text{ pp}$), thu hồi ~79% khoảng hụt INT4 của `C0` (`−0.409 pp` obs / `−0.412 pp` boot). **MAE AUPRO@5 theo lớp so với FP16 giảm 4.4× (`0.6163 → 0.1402 pp`)**, và mức rớt tệ nhất theo lớp giảm 6.6× (`−3.427 pp` ở `visa/pcb3` → `−0.518 pp` ở `visa/pcb4`).
- Về **cơ chế**, tỷ số năng lượng build-normal sau QR ($\mathrm{tr}(Q^\top C_{\text{build}} Q) / \mathrm{tr}(U_m^\top C_{\text{build}} U_m)$) tại `64 KiB` giảm từ `1.7509` (`C1`, cùng phép xoay trái và cùng scale FP16) xuống **`1.1069`** (`S2`) — triệt tiêu khoảng **85.8% phần năng lượng rò vượt nền `1.0`**, trong khi hình học trước QR giữ vững (`min σ_min(W) = 0.8045 ≥ 0.50`, overflow sau bù trước clamp chỉ `0.09%`).
- Hai hạng mục kỹ thuật phụ đều đóng gọn: **`C1` (left-DCT)** tương đương `C0` trong $\pm 0.50\text{ pp}$ ở mọi budget và encode nhanh hơn **`+16.79%`** p50; **`B1` vs `B0`** đóng dứt điểm câu hỏi **D-05** trên Dev-27 ($\Delta \approx 0.000\text{ pp}$, QR chỉ tốn `1.656 ms` cold-load = `0.0084 ms/ảnh` qua 100 ảnh nhưng tắt QR làm `max_orthonorm_err` vọt từ `4.3e-6 → 0.1824`).

### 1.2. Phán quyết toàn vẹn & provenance

- **Toàn vẹn kết quả & đối chứng:** **305/305 cặp AUPRO@5 tham chiếu khớp `0.000000000 pp`** (`189/189` cặp Dev-27 so với Stage 1 và `116/116` cặp Post-lock so với Stage 4); **12/12 file lõi Stage 4** giữ nguyên SHA-256 so với `stage4_lock_manifest.json`; **42/42 artifact** trong [`MANIFEST.csv`](../results/MANIFEST.csv) khớp SHA-256; cả hai chữ ký của `stage7_lock_v2_manifest.json` (`10cbc896...` file sidecar và `2245729e...` nội dung chuẩn hóa) tái tính khớp 100%. Bộ unit test local đạt **38/40 PASS** trên Windows CPU, trong đó **`19/19` test Stage 7 (`test_stage7_v3_optim.py`) và `8/8` test Stage 6 pass hoàn toàn** (2 test còn lại trong `test_sc203_bplus.py` cần `timm`).
- **Lưu ý provenance cần ghi minh bạch (chưa xác minh tái lập byte-for-byte từ checkout hiện tại):**
  - Lượt chạy Colab L4 sinh toàn bộ kết quả trong `results/stage7_v3_optim/` (`preflight.json` lúc `2026-12-07T07:27:47Z`, `stage7_lock_v2_manifest.json` lúc `2026-12-07T08:01:24Z`) thực thi bằng runner SHA-256 **`4abbeee87ad112693fb4a8158e85a0fa0ab6b6719e8b06428db84be50df9939e`** (đóng gói trong `SC203_FINAL_MODEL/06_code_bundles/sc203_colab_bundle_v8_t4_l4.zip` trên Drive).
  - Sau khi hoàn tất Post-lock, nhánh runner trong repo (`sc203_bplus/runners/stage7_v3_optim.py`, `test_stage7_v3_optim.py`, `cell8_stage7_v3_optim.py`, `SC203_Stage7_V3_1_Colab.ipynb`) được dọn gọn sang chế độ **chỉ L4** (`runner_sha256 = 9992eac1c18d2204f39f7f55a6c50bcdac372b04b7bd81f3492af751dfff37ce`, `bundle_sha256 = e4f6416e7656fe6d5edcf88ed52f0785da9ee8fd7a95c9b085d560450cf4622e`).
  - Tại thời điểm kiểm toán, Google Drive API báo `403 rateLimitExceeded` tạm thời nên chưa tải được `v8_t4_l4.zip` về để diff byte-đối-byte hai phiên bản `4abbeee8...` vs `9992eac1...`. Do đó, **giữ nguyên tuyệt đối `stage7_lock_v2_manifest.json` gốc**, ghi rõ cả hai hash và tên bundle v8; khi Drive hết giới hạn nên lưu/diff trực tiếp bản `4abbeee8...` để khép kín hoàn toàn chuỗi tái lập từ checkout hiện tại.

### 1.3. Giới hạn bắt buộc giữ nguyên khi công bố

1. **Nhãn `NOT BLIND` cho Post-lock:** Mọi kết quả trên MPDD, MVTec LOCO và MVTec AD 2 `test_public` đều là *post-lock re-evaluation on previously examined datasets* (đã mở từ Stage 4), tuyệt đối tách khỏi quyết định chọn arm trên Dev-27.
2. **Phân bố lợi ích không đều trên Dev-27:** Tại `64 KiB`, khoảng **92%** mức tăng macro đến từ **VisA (`+0.883 pp`)** so với **MVTec (`+0.080 pp`)**; tỷ lệ thắng từng lớp `S2 > C0` là `16/27` (`full` & `64k`) và `15/27` (`128k`). Luôn trình bày cả hai delta dataset cạnh số macro, và kèm biểu đồ scatter theo lớp (`C0 − FP16` vs `S2 − FP16`).
3. **Kết quả âm thật trên `mvtec_ad2 test_public @128k`:** `S2 − C0 = −0.235 pp` obs (`−0.241 pp` boot, CI95 danh nghĩa `[-0.464, -0.029]`). Không lấy kết quả `full` (như `walnuts`) để biện minh cho thất bại ở `128k` (muốn tách cắt hạng vs lượng tử hóa cần tham chiếu chưa lượng tử hóa đúng hạng `128k`), và không quy chụp các lớp `C0 > FP16` là "ăn may do nhiễu ngẫu nhiên" — chỉ mô tả đúng quan sát là lượng tử hóa đã đổi thứ tự điểm theo hướng có lợi cho AUPRO ở một số lớp.
4. **Trình bày đầy đủ MVTec LOCO:** Khi nêu `LOCO-structural +1.152 pp obs (+1.154 pp boot)` ở `full` (chuyển từ `LOSS` sang biên tương đương FP16), bắt buộc đặt cạnh `LOCO-all (−0.024 pp obs / −0.018 pp boot)` và `LOCO-logical (−0.307 pp obs / −0.303 pp boot, CI chứa 0)`.
5. **Diễn đạt chuẩn xác các con số kỹ thuật:**
   - "Giảm ~86%" là giảm **phần năng lượng vượt nền `1.0`** sau QR, không phải giảm 86% tổng năng lượng hay lỗi định vị.
   - `MAE 0.6163 → 0.1402 pp` là độ trung thực **AUPRO theo lớp** (không đo tương đồng pixel-map), và nhãn tương đương $\pm 0.50\text{ pp}$ áp dụng ở mức **macro** (`visa/pcb4` vẫn hụt `0.518 pp`).
   - Thời gian encode `S2` báo đầy đủ p50 **274–303 ms/lớp** (p95 `292–353 ms`, max `297–412 ms`, chậm hơn ~`56–63×` p50 của `C0` — đánh đổi offline một lần khi build bank). Về suy luận, tuyên bố chuẩn là **cùng container `+0 byte`, cùng decoder, cùng hạng, không thêm phép toán online** (không viết `+0 ms` nếu chưa đo riêng latency suy luận đầu-cuối cho `S2`).
   - **Quy ước `Raw KiB Mean`:** Bảng 1 của `STAGE7_V3_OPTIM_REPORT.md` báo trung bình không trọng số 27 lớp (`unw27`: `1702.37 / 155.74 / 307.02 KiB`), còn quy ước equal-dataset macro của Stage 1 là `1700.85 / 156.12 / 307.78 KiB`.
   - **Tách bạch `obs` vs `boot` trên MPDD `full` vs FP16:** `Δ quan sát = −0.2482 pp` khớp đúng `MAE = 0.2482 pp` (vì `S2_full ≤ top_fp16_full` trên cả 6/6 lớp MPDD), còn `−0.2539 pp` (`−0.254 pp`) là **bootstrap mean** (`shift = −0.0057 pp`).
6. **Quy tắc nộp `mvtec_ad2 test_private` (chỉ nộp 1 lần):** Giữ đúng cấu hình và ngân sách đã cam kết trước khi xem post-lock. Nếu slot nộp là **v3 INT4**, build lại đúng 1 gói **`S2`** tương ứng (giữ 4 gói v1 `58.85 GB` làm bản lưu; không quay về `C0` vì thấy `128k` public âm và không đổi sang `64k` vì thấy `64k` public `+1.068 pp`).

---

## 2. Tham chiếu Bất biến Giao thức Khóa trước (Plan V3.1)

Hai file kế hoạch làm việc tạm (`SC203_OPTIMIZATION_PLAN_BPLUS_V3.md`, SHA-256 `bdb4f5ad0a3304a3f16ef170a42db6e82e6da2b95bc24ad6ae109ae094848417`; và `SC203_OPTIMIZATION_PLAN_BPLUS_V3_1.md`, SHA-256 `0ec1e09f7dd96e159892d5bb278b1282085bd6a6493ea9961f1b47b1c3a530b9`) đã được gỡ khỏi thư mục gốc sau khi Stage 7 hoàn tất. Toàn bộ quy tắc khóa trước của **Plan V3.1** được lưu tóm tắt bất biến dưới đây để kiểm chứng độc lập với [`stage7_dev27_decision.json`](../results/stage7_v3_optim/dev27/stage7_dev27_decision.json):

- **6 arm thử nghiệm (tại `full`, `128 KiB`, `64 KiB`) + tham chiếu `top_fp16_full`:**
  - `C0`: v3 lock v1 (`2D-DCT` + absmax `±7` + QR).
  - `C1`: v3 chỉ DCT trái ($C_D$) + absmax `±7` + QR (arm đơn giản hóa & đối chứng cơ chế).
  - `S1`: `C1` + clipping INT4 chọn theo MSE từng cột trên lưới $\alpha \in \{1.00, 0.95, 0.90, 0.80, 0.70, 0.65, 0.60\}$ với scale ép FP16 (hòa lấy $\alpha$ lớn hơn).
  - `S2`: `C1` + GPTQ nhận thức rò phổ từ hiệp phương sai `C_build` hai lượt ở `float64` (chỉ dùng build-normal tokens), Hessian $H = C_D C_{\text{build}} C_D^\top + \gamma \frac{\mathrm{tr}(C_{\text{build}})}{d} I$ với $\gamma = 0.01$ khóa cứng, thứ tự `actorder` giảm dần theo `diag(H)` (hòa lấy chỉ số DCT nhỏ hơn), nhân tử tam giác trên $R^\top R = H_p^{-1}$, `B = 1` vector hóa ở `float64`, giữ cố định scale FP16 của `C1` và giữ nguyên `"codec": "int4_dct"`.
  - `B0`: B+ lock v1 (`INT8` + QR); `B1`: B+ tắt QR (`use_qr=False`, thuần ablation D-05, không thay `B0`).
- **14 gate promote bắt buộc đồng thời cho `{S1, S2}` trên Dev-27 (`10,000` paired image-cluster bootstrap, họ $K=2$ Bonferroni 97.5% CI `[1.25%, 98.75%]`):**
  1. `Δ Dev-27 AUPRO@5 @64k (arm − C0) ≥ +0.30 pp` (chưa làm tròn) — **`S1: FAIL (+0.211)`**, **`S2: PASS (+0.482)`**.
  2. Cận dưới Bonferroni 97.5% CI của `(arm − C0) @64k > 0` — `S1: +0.027`, **`S2: +0.300` (PASS)**.
  3. `Δ MVTec-15 @64k ≥ −0.20 pp` & `Δ VisA-12 @64k ≥ −0.20 pp` — **`S2: +0.080 / +0.883` (PASS)**.
  4. `Δ Dev-27 @128k ≥ −0.10 pp` — **`S2: +0.277` (PASS)**.
  5. Cận dưới CI95 `full (arm − C0) ≥ −0.10 pp` và `obs full (arm − top_fp16) ≥ −0.50 pp` — **`S2: CI95_low +0.242, obs −0.087` (PASS, đạt nhãn `EQUIVALENT`)**.
  6. `SP5-Q25` và `Pixel AP` ở `64 KiB` giảm `≤ 0.30 pp` so với `C0` — **`S2` thực tế tăng `+0.728` và `+0.497 pp` (PASS)**.
  7. Hình học `min σ_min(W) ≥ 0.50` trên mọi `(lớp × scale × budget)`, `no_rank_deficiency`, `all_finite`, `zero_byte_vs_c1`, `all_under_cap` — **`S2: min σ_min = 0.8045` (PASS 14/14)**.
- **Quy tắc tie-breaker (nếu cả `S1` & `S2` cùng pass):** chỉ chọn `S2` khi `S2 − S1 @64k ≥ +0.10 pp` (thực tế chỉ `S2` pass và `S2 − S1 @64k = +0.271 pp obs / +0.272 pp boot`).

---

## 3. Kiểm toán Độc lập Code, Dataset & Tái tính Số liệu

### 3.1. Kiểm toán Mã nguồn, Hash & Unit Tests

| Hạng mục kiểm toán | Kết quả | Chi tiết xác minh |
| :--- | :---: | :--- |
| Unit tests local (`py -m pytest -v sc203_bplus/tests`) | **38/40 PASS** | **19/19** `test_stage7_v3_optim.py` PASS; **8/8** `test_stage6_v3_geometry.py` PASS; **11/13** `test_sc203_bplus.py` PASS (2 fail đúng như tài liệu do máy local không cài `timm`). |
| Stage 4 locked core (`stage4_lock_manifest.json`) | **12/12 MATCH** | Toàn bộ 12 file lõi trong `stage4_core_verification.core_hashes` trùng SHA-256 100%. |
| Existing [`MANIFEST.csv`](../results/MANIFEST.csv) (Stage 0–6) | **42/42 MATCH** | `0` mismatch SHA-256 trên 42 artifact đã đồng bộ từ Drive. |
| `stage7_lock_v2_manifest.json` integrity | **MATCH** | Sidecar `.sha256` khớp byte file (`10cbc896...`); nội dung chuẩn hóa `manifest_sha256` tái tính khớp (`2245729e...`). |
| Kiểm tra không rò dữ liệu `S2` | **CLEAN** | [`stage7_v3_optim.py`](../runners/stage7_v3_optim.py#L1662-L1668) và [`L2772-L2777`](../runners/stage7_v3_optim.py#L2772-L2777) chỉ truyền `b_toks` (build-normal) vào `compute_build_cov_f64`. |
| Provenance `stage7_runner_sha256` | **CẦN LƯU Ý** | Manifest L4 ghi `4abbeee8...` (`sc203_colab_bundle_v8_t4_l4.zip`); bản local sau dọn chỉ-L4 là `9992eac1...` (`bundle e4f6416e...`). Chưa diff byte-by-byte với Drive v8 do rate-limit 403 tạm thời. |

### 3.2. Kiểm toán Độ phủ Dataset & Bit-Exact Reference Parity (`305/305`)

| Tập dữ liệu | Vai trò & Tiền xử lý | Số lớp | Dòng CSV Stage 7 | Kiểm tra NaN / Cap / `+0 byte` | Đối chứng Bit-Exact vs Stage 1 / Stage 4 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **MVTec AD** | Dev-27 · center-crop mask (`5e811ba`) | 15 | 285 | `0` NaN/Inf · `100%` feasible · `100%` `+0B` | `105/105` cặp vs Stage 1: **`0.000000000 pp`** |
| **VisA** | Dev-27 · full-frame | 12 | 228 | `0` NaN/Inf · max `128k=130,357B`, `64k=65,503B` | `84/84` cặp vs Stage 1: **`0.000000000 pp`** |
| **MPDD** | Post-lock (`NOT BLIND`) · full-frame, 6 manifest SHA-256 khóa | 6 | 42 | `0` NaN/Inf · `min σ_min(W) ≥ 0.8237` | `24/24` cặp vs `stage4_mpdd.csv`: **`0.000000000 pp`** |
| **MVTec LOCO** | Post-lock (`NOT BLIND`) · full-frame (`all`/`struct`/`logic`) | 5 (×3) | 105 | `0` NaN/Inf · `min σ_min(W) ≥ 0.8187` | `60/60` cặp vs `stage4_loco.csv`: **`0.000000000 pp`** |
| **MVTec AD 2** | Post-lock (`NOT BLIND`) · `test_public`, full-frame | 8 | 56 | `0` NaN/Inf · `min σ_min(W) ≥ 0.8170` | `32/32` cặp vs `stage4_ad2_public.csv`: **`0.000000000 pp`** |
| **Tổng cộng** | **5 bộ dữ liệu (trừ BTAD)** | **46 lớp** | **716 dòng** | **Sạch 100%** | **`305/305` cặp khớp `0.000000000 pp`** |

### 3.3. Tái tính Độc lập Độ trung thực theo Lớp (`full` vs `top_fp16_full`) & Phân bố Thắng/Thua

| Tập dữ liệu (Subset) | Số lớp | Win-rate `S2 > C0` (`full / 128k / 64k`) | MAE vs FP16 (`C0 → S2`, pp) | Ca rớt tệ nhất vs FP16 (`C0 → S2`, pp) |
| :--- | :---: | :---: | :---: | :---: |
| **Dev-27** (`MVTec-15 + VisA-12`) | 27 | `16/27` · `15/27` · `16/27` | `0.6163` → **`0.1402`** *(−4.4×)* | `−3.427` (`pcb3`) → **`−0.518`** (`pcb4`) |
| **MPDD** (`all`, post-lock) | 6 | `5/6` · `5/6` · `6/6` | `0.8428` → **`0.2482`** *(−3.4×)* | `−1.656` → **`−0.671`** |
| **MVTec LOCO** (`structural`, post-lock) | 5 | **`5/5` · `5/5` · `5/5`** | `1.3993` → **`0.2470`** *(−5.7×)* | `−2.515` → **`−0.449`** |
| **MVTec LOCO** (`logical`, post-lock) | 5 | `2/5` · `2/5` · `2/5` | `1.5998` → **`0.1171`** *(−13.7×)* | `−2.211` → **`−0.339`** |
| **MVTec AD 2** (`test_public`, post-lock) | 8 | `4/8` · `4/8` · `5/8` | `1.1414` → **`0.1688`** *(−6.8×)* | `−2.786` → **`−0.407`** |

### 3.4. Tách bạch $\Delta$ Quan sát CSV vs Bootstrap Mean (Các contrast chính)

| Phạm vi | Contrast | $\Delta$ quan sát (pp) | Boot Mean (pp) | Shift | 95% CI (pp) | Ghi chú / Bonf 97.5% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Dev-27 | `PROMOTE_64k_S2_vs_C0` | **+0.4819** | **+0.4880** | +0.0061 | `[+0.321, +0.652]` | Bonf 97.5%: **`[+0.300, +0.680]`** (`MVTec +0.080`, `VisA +0.883`) |
| Dev-27 | `PROMOTE_64k_S1_vs_C0` | +0.2112 | +0.2160 | +0.0048 | `[+0.048, +0.382]` | Bonf 97.5%: `[+0.027, +0.408]` (không đạt mốc `+0.30 pp`) |
| Dev-27 | `HEAD2HEAD_64k_S2_vs_S1` | **+0.2707** | **+0.2721** | +0.0014 | `[+0.155, +0.394]` | Thắng rõ ở cả `128k` (`+0.183 obs`) & `full` (`+0.128 obs`) |
| Dev-27 | `GUARD_128k_S2_vs_C0` | +0.2770 | +0.2825 | +0.0055 | `[+0.193, +0.371]` | `S2 83.84%` vượt `B0 @128k` (`83.35%`) |
| Dev-27 | `GUARD_full_S2_vs_C0` | +0.3219 | +0.3255 | +0.0036 | `[+0.242, +0.409]` | `MECH full S2 vs C1 = +0.2951 obs` |
| Dev-27 | `FULL_S2_vs_top_fp16_full` | **−0.0874** | **−0.0869** | +0.0004 | `[-0.119, -0.056]` | **`EQUIVALENT`** (gọn trong `±0.50 pp`) |
| Dev-27 | `ABL_B1_vs_B0` (`full / 128k / 64k`) | −0.0006 / +0.0009 / +0.0002 | −0.0008 / +0.0004 / −0.0007 | ~0 | `[-0.003, +0.002]` | Đóng D-05: QR giữ `orthonorm_err = 4.3e-6` vs `0.1824` |
| Post-lock | `mpdd` `full S2 vs C0` / `vs FP16` | +0.5945 / **−0.2482** | +0.5894 / **−0.2539** | −0.0051 / −0.0057 | `[+0.351, +0.837]` / `[-0.320, -0.190]` | `64k S2 vs C0 = +1.4645 obs (+1.4662 boot)` |
| Post-lock | `loco structural` `full S2 vs C0` / `vs FP16` | +1.1523 / **−0.2470** | +1.1542 / **−0.2459** | +0.0019 / +0.0011 | `[+0.822, +1.509]` / `[-0.343, -0.153]` | `64k S2 vs C0 = +1.5341 obs (+1.5440 boot)` |
| Post-lock | `loco all` / `logical` `full S2 vs C0` | −0.0235 / −0.3072 | −0.0182 / −0.3030 | +0.0052 / +0.0042 | `[-0.288, +0.263]` / `[-0.650, +0.055]` | Bắt buộc báo song hành với `structural` |
| Post-lock | `ad2 public` `full / 128k / 64k S2 vs C0` | +0.2895 / **−0.2347** / +1.0828 | +0.2758 / **−0.2412** / +1.0685 | −0.014 / −0.007 / −0.014 | `[+0.028, +0.520]` / **`[-0.464, -0.029]`** / `[+0.593, +1.537]` | `full vs FP16 = −0.0397 obs (−0.0413 boot, [-0.133, +0.050])` |

- **Phân bố thời gian encode offline của `S2` trên 27 lớp Dev-27 (ms/lớp):**
  - `full`: min `290.41`, p50 **`303.07`**, p95 `352.80`, max `411.79 ms` (`56.1×` p50 của `C0`).
  - `128k`: min `278.64`, p50 **`301.24`**, p95 `328.75`, max `336.66 ms` (`58.8×` p50 của `C0`).
  - `64k`: min `247.49`, p50 **`273.87`**, p95 `291.63`, max `296.65 ms` (`63.1×` p50 của `C0`).

---

## 4. Danh mục SHA-256 Toàn bộ 15 Artifact Stage 7 (`results/stage7_v3_optim/`)

*(Giữ nguyên [`MANIFEST.csv`](../results/MANIFEST.csv) tại 42 artifact đã xác minh đủ `drive_id`; bảng dưới ghi nhận đầy đủ SHA-256 local cho Stage 7 và các `drive_id` đã đọc được từ `SC203_FINAL_MODEL/09_stage7_v3_optim/` trước khi Drive chạm rate-limit.)*

| Đường dẫn tương đối dưới `sc203_bplus/results/` | Kích thước (B) | SHA-256 local | `drive_id` (`09_stage7_v3_optim/`) |
| :--- | ---: | :--- | :--- |
| `stage7_v3_optim/preflight.json` | 2,786 | `7b9f81ca6029f1fb891513d4cd7144f35eb83d72b7f7c53a07000fda0825d83e` | `1rCPqSrWy1KZmYBWJpyDGfY6x8eFma1sQ` |
| `stage7_v3_optim/stage7_lock_v2_manifest.json` | 8,405 | `10cbc8967899a38341190d6e7048cce71c6e65109ca3df280dde8e5ac0b539b1` | `1M98NES1X9IKcB-cNdf1tPbg_ky7fx8fE` |
| `stage7_v3_optim/stage7_lock_v2_manifest.json.sha256` | 95 | `82d7286a6e8ced98fdd9250b3c1557fc721310e21121c8419d2be047c931de79` | `1ediWl8eWNwRgrO3wqHdDZvsLdbyWp26V` |
| `stage7_v3_optim/dev27/STAGE7_V3_OPTIM_REPORT.md` | 9,304 | `9def4869c7133c3711c30c3af1d7f36e01896e3170d58191a6cb5efce94940c0` | `1reEx5I2v1aZv6CIZHYGfNkSnrZvH2iXe` |
| `stage7_v3_optim/dev27/stage7_dev27_bootstrap.json` | 20,325 | `cf3aa673da8e89ecefc86edd183b8c9865b9a331928797c60693f9cda7483105` | `1qWKuMJnUCys8OiBGUecEdcnubJ73OjHm` |
| `stage7_v3_optim/dev27/stage7_dev27_decision.json` | 4,163 | `003fc5fba5c7d746eeb62d5fb29bfb7c5c889d2c420a80a23496fc558bc60a08` | `1Dwv_4DD0KLuybCl2GwjLnUXftMOrPALB` |
| `stage7_v3_optim/dev27/stage7_dev27_encode_latency.csv` | 11,103 | `8b38c806140368539c8ecd713759c566da0027b431c050cba1ec9f5a6ad58a7a` | `18JB3ixa7UlUmseSy_wMcn1uGmbis1bw-` |
| `stage7_v3_optim/dev27/stage7_dev27_latency.csv` | 12,873 | `19e46f251c07a1ac1eb53386bc5309acbb97037126d346aaa901322f674778f3` | `1Y97xDWLxfCZPQUMmVzyuAl1h_rfnRjxl` |
| `stage7_v3_optim/dev27/stage7_dev27_per_cat.csv` | 236,456 | `7fcb267f3892954c44304b429a04bf5450d225600888acfc3be1e93792b30c1e` | `1Cl28zLF8aVZGm6yw9TI1gU0qugFRM_Ss` |
| `stage7_v3_optim/pilot/pilot_per_cat.csv` | 18,552 | `6a1cfd695baeb115b400f54f014dea8b780168811a04a1dcf5eabebba47dcc81` | `pending_drive_id` *(thư mục `1W1UxGj...`)* |
| `stage7_v3_optim/pilot/pilot_summary.json` | 6,886 | `2b95f06a4c00c5bff49b10a5a6dc661d163382e5dfc749d9ff172782e9db855e` | `pending_drive_id` *(thư mục `1W1UxGj...`)* |
| `stage7_v3_optim/postlock/STAGE7_POSTLOCK_REPORT.md` | 5,825 | `e2e8afb113ed55a967ef08a669047fff485b046ce343914f7d31caad7604e16a` | `pending_drive_id` *(thư mục `1BVbmWF...`)* |
| `stage7_v3_optim/postlock/postlock_meta.json` | 732 | `4b18e4ca38ce40dbadc521ef15a109194ecf32a9e5ce53107dbc4ff9e65790d8` | `pending_drive_id` *(thư mục `1BVbmWF...`)* |
| `stage7_v3_optim/postlock/stage7_postlock_bootstrap.json` | 5,503 | `d4944793258002ecafa2929d4c7e156c3c1b5c5a28c0d0b3b71bea3bcbc71175` | `pending_drive_id` *(thư mục `1BVbmWF...`)* |
| `stage7_v3_optim/postlock/stage7_postlock_per_cat.csv` | 37,327 | `fac90bdb2ba5b725c73ac7d1c30b524999e97079cbda1495d4b7b50e4b498f30` | `pending_drive_id` *(thư mục `1BVbmWF...`)* |
