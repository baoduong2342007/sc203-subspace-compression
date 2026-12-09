# Kiểm toán gói baseline bằng Gemini — 2 vòng, đã kiểm chứng

> **Người kiểm toán:** Gemini 4 Neon High (Antigravity CLI `agy --print`, chế độ `plan` chỉ đọc, đọc trực tiếp repo).
> **Người kiểm chứng và sửa:** Claude. Mỗi phát hiện đều được đối chiếu với code, số liệu hoặc test trước khi sửa. Phát hiện nào không đúng sẽ ghi rõ lý do.
> **Ngày:** 07/12/2026.
> **Phạm vi:** `runners/stage8_baselines.py`, `baselines/stats.py`, `baselines/tier0_tables_figs.py`, `tests/test_stage8_baselines.py`, `notebooks/cell9_stage8_baselines.py`, `build_colab_bundle.py`, cùng các bảng do phần CPU sinh ra.

## Tóm tắt

| Vòng | Phát hiện | Có thật | Đã sửa | Bỏ qua |
| :--- | :---: | :---: | :---: | :---: |
| 1 — Code | 10 | 10 (#2, #3 bị thổi phồng chi phí) | 10 | 0 |
| 2 — Số liệu & trình bày | 8 | 8 | 8 | 0 |

Sau khi sửa:
- **15/15** test `test_stage8_baselines.py` pass trong repo.
- Trong bundle v9: 13 test pass, 1 bị bỏ qua có chủ đích vì bundle không chứa CSV kết quả.
- Test Stage 6 và Stage 7 pass **27/27** khi chạy từ bundle.
- Smoke CPU chạy qua 42 cặp method×budget, **0** arm vượt trần, **0** giá trị NaN.

Gemini xác nhận đúng:
- Mọi số trùng với báo cáo của nhóm đều khớp (≤ 0.005 pp).
- Mọi nhãn verdict tuân thủ quy tắc ±0.50 pp.
- Không rò dữ liệu.
- Hậu xử lý khớp từng bit với `score_multiscale_bank`.

## Vòng 1 — Code

| # | Mức | Phát hiện | Kiểm chứng | Xử lý |
| :-: | :-: | :--- | :--- | :--- |
| 1 | High | Ma trận precision Mahalanobis lưu FP16 có thể mất tính xác định dương (PSD) khi số điều kiện lớn | Đúng: sai số làm tròn FP16 tỷ lệ với `max|P|`, có thể vượt `λ_min(P)` | Lưu tam giác trên ở **FP32** (mốc không giới hạn byte, ~2.3 MiB) |
| 2 | High | Chạy LZMA-9e và zstd-19 trên bank kNN hàng chục MB | Đúng về bản chất. Gemini giả định 2.5 triệu token/lớp VisA, nhưng protocol khóa `N_build ≤ 128` nên chỉ ~0.4 triệu token, bank 10% khoảng 77 MB, LZMA ~1 phút/lớp | Không đo nén lossless cho 2 mốc kNN không giới hạn byte |
| 3 | High | Greedy coreset tốn băng thông; bank kNN bị chép lên GPU ở mỗi batch; trùng chỉ số làm coreset nhỏ đi | Đúng (chi phí bị thổi phồng giống #2). Việc chép bank mỗi batch là có thật | Dùng `‖p‖²` tính sẵn với một phép nhân ma–vec; gán `min_d[idx] = −1` để không chọn lại; chép bank lên GPU một lần cho mỗi thang |
| 4 | High | Lỗi mojibake UTF-8 trong `tier0_tables_figs.py` làm Bảng 1b mất 2 dòng PatchCore | **Đúng, do Claude gây ra** khi dùng `Get-Content` / `Set-Content` của PowerShell 5.1 | Giải mã lại cp1252 → UTF-8; thêm test kiểm tra dòng PatchCore 10% |
| 5 | Medium | `top_fp32_matched` báo `under_cap = False` | Đúng: đây là oracle, không bị giới hạn byte | Thêm cờ `uncapped` và cột `capped` |
| 6 | Medium | Dòng S/14 B+ / C0 bị trùng giữa Stage 3 và Stage 8 | Đúng | Kiểm tra parity với số đã công bố, giữ Stage 3 làm bản chuẩn, có test |
| 7 | Medium | CI theo ảnh của k-means chỉ dùng seed 0, còn Δ là trung bình 3 seed | Đúng | Ghi rõ nguồn CI là "seed 0 only; macro Δ = 3-seed mean" |
| 8 | Medium | `--only` ghi đè CSV đầy đủ; JSON ghi không nguyên tử; khóa checkpoint thiếu fingerprint runtime; dùng `/tmp`; gọi `rmtree` trước `gc` | Đúng | Chạy `--only` thì ghi vào `subset/`; `_write_json_atomic`; thêm fingerprint vào khóa; dùng `tempfile`; gọi `gc` trước `rmtree` |
| 9 | Low | Gia tốc BCa phân tầng thiếu hệ số `(n_s−1)/n_s`; khi `denom ≤ 0` thì lặng lẽ quay về percentile | Đúng (Claude tự suy lại: `L_si = w_s(d_si − d̄_s)`) | Viết lại theo Davison–Hinkley eq. 5.28; khi `denom ≤ 0` thì bão hòa; thêm test so với jackknife cổ điển |
| 10 | Low | Thiếu chặn `lam_bar = 0`; hằng 386 B/cột viết cứng; vòng lặp k-means có thể chạy vô hạn; nhãn sai (`diag_gauss`, `lw_minor`, `cell8`) | Đúng | Thêm điều kiện chặn; dùng `bytes_per_column`; giới hạn vòng lặp; sửa nhãn; ghi chú về tương ứng cột sau QR |

## Vòng 2 — Số liệu & trình bày

| # | Mức | Phát hiện | Xử lý |
| :-: | :-: | :--- | :--- |
| 1 | High | Bảng 2 giấu kết quả âm bắt buộc `S2 − C0 @128k` trên AD2 và LOSS H2 @256k trên AD2 | Thêm dòng C0 @128k; chú thích nêu −0.235 pp obs (CI `[−0.464, −0.029]`) và LOSS −2.53 / −2.50 pp |
| 2 | High | Làm tròn 2 chữ số biến CI `−0.5006` của C0 full thành `[−0.50, …]`, trông như EQUIV | CI hiển thị 3 chữ số, verdict quyết định trên số chưa làm tròn (→ INCONCLUSIVE); có test |
| 3 | Medium | Không ghi rõ quy ước byte (unw27 hay equal-macro) | Cột đổi tên thành `Raw KiB (unw27)`; chú thích nêu chênh lệch với TONG_KET |
| 4 | Medium | Cột `Eval tag` gộp blind và recheck | Hiển thị `blind_s4 (BTAD*: recheck)`; chú thích tách rõ |
| 5 | Medium | Bảng 3b thiếu lưu ý về đại lượng ước lượng, quy tắc ±0.50 và cổng promote của Stage 7 | Thêm 4 chú thích (xem chú thích của Bảng 3b) |
| 6 | Medium | Bảng 3a trộn các dòng 128k / full vào "ablation 64 KiB" | Tách 3 nhóm A / B / C; chỉ nhóm A có Δ; bổ sung `N_build = 64` và các dòng few-shot @64k |
| 7 | Low | Bảng 1b trộn phương pháp ngoài với prototype nội bộ; số chữ số thập phân không đều | Thêm cột Provenance; định dạng `.1f` / `.2f`; chú thích về AUPRO@0.30 và mask center-crop |
| 8 | Low | Thiếu Top-INT8 @256k, SP5-Q25, chi phí encode, `S2 vs C0 @full` và `S2 vs S1 @64k` | Đã bổ sung toàn bộ |

## Provenance của runner Stage 7 (đóng điểm mở trong `STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`)

Báo cáo audit Stage 7 của nhóm ghi rằng chưa diff được runner `4abbeee8…` (bundle v8, bản đã sinh toàn bộ kết quả Stage 7) với `9992eac1…` (repo) vì Drive báo lỗi 403. Lần này bundle v8 đã tải được qua connector Drive. SHA-256 của file runner trong bundle v8 khớp đúng `4abbeee87ad1…`.

- So sánh AST giữa hai bản:
  - Cả hai đều có 54 hàm; không có hàm nào chỉ có ở một bên.
  - Chỉ 5 hàm khác nhau, đều liên quan đến runtime / T4: `get_runtime_fingerprint`, `enforce_supported_runtime`, `resolve_stage7_out_dir`, `run_stage7_parity_check`, `main`.
  - Toàn bộ encoder S2 / GPTQ, bootstrap, aggregate và các hàm quyết định **giống hệt**.
- Bản diff đầy đủ: [`provenance/stage7_runner_4abbeee_vs_9992eac.diff`](provenance/stage7_runner_4abbeee_vs_9992eac.diff).

## Phát hiện thêm khi kiểm tra bundle (Claude)

Trong `stage7_lock_v2_manifest.json`, hash của 12 file lõi được tính trên hai dạng đuôi dòng khác nhau:
- 7 file thuộc nhóm "Stage-4 invariant" được khóa ở dạng **LF**.
- 5 file thuộc nhóm "post-5e811ba" được khóa ở dạng **CRLF**.

Nội dung hai dạng giống hệt nhau. Hệ quả: nếu đóng bundle từ một checkout Windows (`core.autocrlf = true`), test `test_stage4_locked_core_files_unchanged` sẽ fail, dù code không đổi.

`build_colab_bundle.py` giờ ghi mỗi file lõi đúng biến thể khớp hash đã khóa. Bundle v9 khớp **12/12** file lõi, và runner Stage 7 trong bundle là `9992eac1…`, khớp `EXPECTED_RUNNER_SHA256` của cell8.
