# TỔNG KẾT NGHIÊN CỨU SC203 — PIPELINE `SC203 B+ / v3` & TOÀN BỘ KẾT QUẢ (STAGE 0 $\rightarrow$ STAGE 6)

> [!NOTE]
> **Mốc lịch sử tài liệu (Stage 0–6):** Báo cáo tổng hợp này bảo toàn đầy đủ kết quả Stage 0 $\rightarrow$ Stage 6 (`B+` & `v3 2D-DCT-INT4`). Để xem nâng cấp **`lock_v2: S2`** (Stage 7), toàn bộ đối chứng Bảng 8 / Stage 8B / Stage 8C, kết quả server MVTec AD 2 Private và kiểm toán `ClassF1`, xem **[`STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md`](STAGE7_V3_OPTIM_REVIEW_AND_AUDIT.md)**, **[`STAGE8_PAPER_CLOSURE_REPORT.md`](STAGE8_PAPER_CLOSURE_REPORT.md)** và **[`AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md`](AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md)**.

> **Phạm vi & Nguồn chuẩn:** Tài liệu tổng hợp toàn diện toàn bộ 7 giai đoạn thực nghiệm của nhánh chính [`sc203_bplus/`](../README.md), phản ánh **100% số liệu chính thức sau bản vá căn chỉnh mask center-crop MVTec AD (`5e811ba`)** và **bổ sung Stage 6 (Post-Blind Dev Mechanism & Rotation Ablation)**. Toàn bộ CSV/JSON và mã SHA-256 nguồn được lập danh mục tại [`../results/MANIFEST.csv`](../results/MANIFEST.csv) và đồng bộ hai chiều với Google Drive `SC203_FINAL_MODEL`.

> [!NOTE]
> **Ghi chú minh bạch về bản vá `5e811ba` (Center-Crop Mask MVTec AD):** Trước commit `5e811ba`, ảnh MVTec AD đi qua `resize 8/7x + center-crop` khi trích xuất DINOv2 trong khi ground-truth mask được resize full-frame, làm lệch tọa độ lỗi MVTec AD (khiến `MVTec top_fp16_full` pre-fix bị ghi nhận thấp giả ở `61.28%`, Dev Macro `73.79%`). Sau bản vá `5e811ba`, toàn bộ Dev (15 MVTec AD + 12 VisA), Stage 2, Stage 3 (`S/14`, `N_build`), Stage 5 Dev fidelity bootstrap và Stage 6 đều chạy trên mask đã căn chỉnh chuẩn (`MVTec top_fp16_full = 81.83%`, Dev Macro `84.07%`). Toàn bộ **Stage 4 Blind (`MPDD`, `MVTec LOCO`, `MVTec AD 2`, `BTAD`)** dùng `full-frame` ngay từ đầu nên **không bị ảnh hưởng và giữ nguyên 100% khóa gốc** (`stage4_lock_manifest.json`). Các bản lưu cũ trước vá (`v1_old`) được tách riêng vào [`../results/legacy_snapshots/`](../results/legacy_snapshots/).

---

## 1. Bức tranh tổng thể: Những gì đã làm (Stage 0 $\rightarrow$ Stage 6)

Câu hỏi nghiên cứu trung tâm: **Khi nén bộ nhớ tham chiếu của bộ dò bất thường không gian con PCA cố định ngưỡng phương sai ($\tau = 0.99$) trên backbone DINOv2 đóng băng, việc chọn phía biểu diễn cơ sở (chính `top` vs bù trực giao `minor`), xoay trực giao phân tán ngoại lai (2D-DCT / Haar), lượng tử hóa (`INT8` / `Packed INT4`) và cắt hạng ảnh hưởng như thế nào đến dung lượng byte thô, độ trung thành với bộ dò gốc và chất lượng định vị bất thường?**

### Lộ trình 7 giai đoạn đã hoàn tất (49 lớp trên 6 bộ dữ liệu công nghiệp)

| Giai đoạn | Mục tiêu & Phạm vi dữ liệu | Artifact nguồn chính ([`../results/MANIFEST.csv`](../results/MANIFEST.csv)) |
| :--- | :--- | :--- |
| **Stage 0 — Khóa giao thức** | Khóa giả thuyết `H1–H4`, metric chính `AUPRO@0.05` (all regions), paired image-cluster bootstrap `10.000` lần (biên tương đương $\pm 0.50\text{ pp}$), phần cứng L4 & 27 Dev manifests SHA-256. | `protocol_v3.json`, `stage0_verified.json` |
| **Stage 1 — Dev Shootout & Re-Audit** | Đánh giá `H1` (full-rank), `H2` (ngân sách cứng `64/128/256/512 KiB`, chính `256 KiB`), `H4` (`Raw-INT4` vs `2D-DCT-INT4`) trên **Dev-27**; vá evaluator đuôi FPR & bản vá `5e811ba` cho MVTec AD. | `stage1_h1_h2.csv`, `stage1_h4_codecs.csv`, `stage1_v1_v2_fixed.csv`, `stage1_bootstrap_verdicts_v2_fixed.json`, [`STAGE1_BOOTSTRAP_REAUDIT.md`](STAGE1_BOOTSTRAP_REAUDIT.md) |
| **Stage 2 — Ablation & Khóa Pre-Blind** | So sánh head-free `blocks 5..8` vs `blocks 5..9`, heads `M0–M5`, đối chứng `v1/v2`, kiểm toán `VisA small-region`; khóa `stage4_lock_manifest.json` (`293cae01...`) trước khi mở Blind. | `stage2_dev_blocks5to9_matched.csv`, `stage2_v2_ablation.csv`, `stage2_v3_ablation_M0_M5.csv`, `stage2_visa_small_audit.csv`, `stage4_lock_manifest.json`, [`STAGE2_CHECKPOINT_REPORT.md`](STAGE2_CHECKPOINT_REPORT.md) |
| **Stage 3 — Robustness & Profiling** | Backbone thứ cấp **DINOv2-S/14** (27 lớp Dev), độ nhạy **`N_build` $\in \{16, 64, 128\} \times 3$ seeds** (1.701 tổ hợp), và profiling nạp/QR/inference/VRAM trên **NVIDIA L4**. | `stage3_s14.csv`, `stage3_nbuild.csv`, `stage3_l4_profile.csv` |
| **Stage 4 — Blind Holdout & AD 2 Submissions** | Đánh giá **1 lần duy nhất** trên 3 holdout mù mới (**MPDD** 6L, **MVTec LOCO AD** 5L All/Struct/Logic, **MVTec AD 2 `test_public`** 8L) + re-check **BTAD** (3L); xuất 4 gói TIFF (`58.85 GB`) cho server chính thức MVTec AD 2. | `stage4_mpdd.csv`, `stage4_loco.csv`, `stage4_ad2_public.csv`, `stage4_btad.csv`, `stage4_blind_bootstrap_verdicts.json`, `stage4_ad2_submissions_sha256.json`, [`STAGE3_STAGE4_FINAL_REPORT.md`](STAGE3_STAGE4_FINAL_REPORT.md) |
| **Stage 5 — Post-Hoc Mechanism & QR Ablation** | Giải mã hiện tượng đảo chiều MVTec AD 2 bằng đối chứng FP32 cùng hạng (`s_0, s_T, s_M`); bootstrap độ trung thành `@256 KiB vs FP16 full`; ablation `use_qr=True/False`. | `posthoc_ad2_mechanism.csv`, `posthoc_ad2_pr_bins.csv`, `posthoc_fidelity_bootstrap_256k.json`, `posthoc_qr_ablation.csv`, [`POSTHOC_MECHANISM_AND_QR_REPORT.md`](POSTHOC_MECHANISM_AND_QR_REPORT.md) |
| **Stage 6 — Post-Blind `v3` Geometry & Leakage** | Tách rạch ròi vai trò xoay trái `C_D` vs xoay phải `C_m` vs đối chứng ngẫu nhiên trực giao `Haar`, kiểm chứng đồng nhất thức rò rỉ phổ có dấu 3 thành phần (`max residual = 7.064e-09`) và thăm dò phân bổ 2 thang / chọn cột strided ở `64/128 KiB`. | `stage6_v3_geometry/*.csv`, `stage6_parity_check.json`, `stage6_bootstrap_verdicts.json`, [`STAGE6_V3_GEOMETRY_REPORT.md`](STAGE6_V3_GEOMETRY_REPORT.md) |

> **Minh bạch điều chỉnh nhánh H4 trước khi mở Blind:** Trong `protocol_v3.json`, ngưỡng đưa INT4 sang Blind là cận dưới CI95 so với FP16 full phải vượt `-0.50 pp`. Kể cả sau `5e811ba`, `adaptive_int4_dct_full` đạt cận dưới **`-0.501 pp`** (`[-0.501, -0.328]`, trượt biên 0.001 pp $\rightarrow$ `INCONCLUSIVE`). Do đó, **trước khi mở holdout**, `stage4_lock_manifest.json` giữ `adaptive-INT8` (`B+`) làm phương pháp chính (`256 KiB` / `full`) và khóa `adaptive-2D-DCT-INT4` (`v3`) làm nhánh siêu nén (`64 KiB` / `full`).

---

## 2. Kiến trúc Pipeline `SC203 B+` & `SC203 v3`

### 2.1. Sơ đồ luồng xử lý (Offline Build $\rightarrow$ Binary Bank `SC3B` $\rightarrow$ Online Inference)

```mermaid
flowchart LR
    subgraph BUILD["1. Offline Build (Chỉ dùng ảnh normal)"]
        I["Ảnh normal (train/good)"] --> PRE["Tiền xử lý 2 thang<br/>392x392 & 784x784"]
        PRE --> VIT["DINOv2-B/14-reg4 đóng băng (FP16)<br/>Trung bình 4 block 5..8 (D=768)"]
        VIT --> PCA["Two-pass Float64 PCA mỗi thang<br/>mu, evals, evecs, k_top (tau=0.99)"]
        PCA --> DUAL["Adaptive Duality<br/>top nếu k_top <= D-k_top else minor"]
        DUAL --> ALLOC["Cấp phát cột theo budget cứng<br/>Equal 50/50 giữa 392 & 784"]
        ALLOC --> CODEC["Mã hóa cơ sở:<br/>B+: per-col INT8<br/>v3: 2D-DCT (C_D U C_m^T) + Packed INT4"]
        CODEC --> BIN["Container nhị phân SC3B<br/>MAGIC + JSON Header + Raw Arrays"]
    end

    subgraph LOAD["2. One-Time Class Load (GPU)"]
        BIN --> DES["Deserialize + Dequant<br/>(v3: chỉ hoàn tác trái C_D^T)"]
        DES --> QR["Reduced QR: U_hat = Q R<br/>Bảo đảm Q^T Q = I_m (FP32)"]
    end

    subgraph INF["3. Online Inference (Head-Free)"]
        T["Ảnh test"] --> VIT2["DINOv2-B/14-reg4 (392 & 784)<br/>blocks 5..8 -> patch tokens x"]
        VIT2 --> SCORE["Residual không triệt tiêu số học<br/>minor: ||(x-mu) Q||^2<br/>top: ||(x-mu) - ((x-mu)Q)Q^T||^2"]
        QR --> SCORE
        SCORE --> UP["Bilinear upsample -> 224x224<br/>Gaussian blur (k=3, sigma=4.0)"]
        UP --> FUSE["Trộn đa thang:<br/>M = 0.4*M_392 + 0.6*M_784"]
        FUSE --> OUT["Pixel map M & Image score mtop1p (top 1%)<br/>(AD 2 nhị phân hóa bằng val_thr_995)"]
    end
```

### 2.2. Chi tiết kỹ thuật cốt lõi (`sc203_bplus/`)

1. **Trích xuất đặc trưng đóng băng (`features.py`, `datasets_extra.py`):**
   - **Backbone chính:** `vit_base_patch14_reg4_dinov2.lvd142m` ($D = 768$, cắt tới block 8, chạy FP16 `eval`; *đính chính metadata:* `stage4_lock_manifest.json` ghi thiếu `_reg4` thành `"vit_base_patch14_dinov2.lvd142m"` — lỗi định danh trong trường mô tả — trong khi `features.py` với SHA-256 `ef78573275...` bất biến từ Stage 0 $\rightarrow$ Blind lock $\rightarrow$ HEAD luôn nạp cứng `BACKBONES["b14"] = "vit_base_patch14_reg4_dinov2.lvd142m"`). Backbone thứ cấp ở Stage 3C là `vit_small_patch14_reg4_dinov2.lvd142m` ($D = 384$).
   - **Hai độ phân giải song song:** `392×392` ($28\times 28 = 784$ patch) và `784×784` ($56\times 56 = 3.136$ patch).
   - **Tiền xử lý khớp mask (`5e811ba`):** `mvtec_ad` dùng `resize 8/7x + center-crop` cho cả ảnh đầu vào lẫn GT mask (kèm fallback phát hiện lỗi siêu nhỏ trước khi crop để không tạo mask giả từ lỗi ngoài khung); 5 tập còn lại (`visa`, `btad`, `mpdd`, `mvtec_loco`, `mvtec_ad2`) dùng `full-frame` bicubic.
   - **Head-free patch embedding:** Trung bình đều 4 tầng trung gian **blocks `[5, 6, 7, 8]`** (`norm=False`).

2. **Two-pass Float64 PCA & Adaptive Complement Duality (`subspace_codec.py`):**
   - Tính $\mu$ và ma trận hiệp phương sai đối xứng hóa $\Sigma = \frac{1}{2}(\hat{\Sigma} + \hat{\Sigma}^\top)$ ở `float64`, phân rã trị riêng `eigh`, chọn $k_{\text{top}}$ nhỏ nhất đạt $\sum_{i=1}^{k_{\text{top}}} \lambda_i / \sum_{i=1}^{D} \lambda_i \ge \tau = 0.99$; hạng bù $k_{\text{minor}} = D - k_{\text{top}}$.
   - Nhờ đồng nhất đại số $\|(I_D - U_{\text{top}} U_{\text{top}}^\top)(x - \mu)\|_2^2 = \|U_{\text{minor}}^\top(x - \mu)\|_2^2$, chọn phía có số cột nhỏ hơn ($\min(k_{\text{top}}, D - k_{\text{top}})$). Trên thực nghiệm phổ DINOv2 phẳng ($k_{\text{top}} \in [449, 638]/768$ trên B/14), **152/152** cặp `(lớp × thang)` đã khảo sát đều chọn phía `minor` (tức đầu ra bộ chọn trùng hoàn toàn với `always-minor`).

3. **Ngân sách byte thô `SC3B` & Codec:**
   - **Byte mỗi cột (`bytes_per_column`):** `fp16` = $2D$ (`1536 B` ở B/14, `768 B` ở S/14); `int8` (`B+`) = $D+2$ (`770 B` / `386 B`); `int4_raw` & `int4_dct` (`v3`) = $\lceil D/2 \rceil + 2$ (`386 B` / `194 B`).
   - **Cấp phát khóa chính:** Sau trừ header/mean, chia đều `50/50` (`allocation_mode="equal"`), lấy cột liên tiếp (`minor_strategy="contiguous"` ở $[D-m, D-1]$, `top` ở $[0, m-1]$).
   - **Xoay 2D-DCT (`v3`) & Mẹo bất biến span:** Mã hóa $V = C_D U_m C_m^\top \rightarrow$ packed signed INT4 $\in [-7, 7]$; lúc nạp GPU chỉ nhân nghịch đảo trái $\hat{U} = C_D^\top \hat{V}$ vì $C_m^\top$ trực giao bảo toàn nguyên vẹn $\text{span}(\hat{U})$ sau QR.

4. **Load-time QR & Scoring:** Chạy reduced QR một lần lúc nạp lớp ($\hat{U} = Q R$) để khôi phục $Q^\top Q = I_m$; tính điểm trực tiếp $\|zQ\|_2^2$ (`minor`) hoặc $\|z - (zQ)Q^\top\|_2^2$ (`top`), upsample bilinear lên `224×224`, Gaussian blur (`k=3, sigma=4.0`), trộn `0.4 * M_392 + 0.6 * M_784`, image score `mtop1p`.

---

## 3. Tổng hợp Toàn bộ Kết quả Thực nghiệm (Hậu bản vá `5e811ba`)

> **Quy ước thống nhất:** Mọi chỉ số Dev (15 MVTec AD + 12 VisA) và Stage 3C S/14 báo theo **equal-dataset macro** (`0.5 × MVTec + 0.5 × VisA`); giá trị trung bình 27 lớp (`unw27`) được chú thích riêng khi đối chiếu % giảm byte. Kiểm định dùng **paired image-cluster bootstrap 10.000 lần**, biên tương đương **$\pm 0.50\text{ pp}$** (`WIN`: $\text{CI}_{\text{low}} > +0.50$; `LOSS`: $\text{CI}_{\text{high}} < -0.50$; `EQUIV`: $\text{CI} \subseteq [-0.50, +0.50]$; còn lại: `INCONCLUSIVE`, xét trước khi làm tròn). Lưu ý rằng $\Delta$ quan sát trực tiếp từ CSV (ngưỡng chính xác trên tập gốc) và `Boot Mean Δ` (trung bình qua 10.000 mẫu resample ảnh trên lưới quantile `512+128+64` trong `metrics.py`) có độ dịch hữu hạn `shift = Boot Mean Δ − Δ CSV` cỡ `0.001–0.05 pp` do thay đổi đồng thời cả mẫu ảnh và lưới ngưỡng trên phiếm hàm phi tuyến AUPRO@0.05.

### 3.1. Stage 1 — Dev Shootout (`H1`, `H2`, `H4`)
*(Nguồn: `stage1_h1_h2.csv`, `stage1_h4_codecs.csv`, `stage1_bootstrap_verdicts_v2_fixed.json`, [`STAGE1_BOOTSTRAP_REAUDIT.md`](STAGE1_BOOTSTRAP_REAUDIT.md))*

| Mô hình (`tag`) | Raw KiB (MVTec / VisA) | $\sin\theta_{\max}$ (MVTec / VisA) | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Macro AUPRO@5** | Dev Pixel AP | Dev I-AUROC | Bootstrap Verdict vs đối chứng (10k, $\pm 0.50\text{ pp}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `top_fp16_full` | 1714.5 / 1687.2 | 0.000 / 0.000 | 81.83% | 86.30% | **84.07%** | 56.02% | 97.43% | Mốc gốc không nén |
| `top_int8_full` | 861.4 / 847.6 | 0.015 / 0.015 | 81.83% | 86.30% | **84.06%** | 56.02% | 97.43% | Mốc INT8 phía `top` *(exact `84.0647%`)* |
| **`adaptive_int8_full` (B+)** | **300.9 / 314.6** | 0.054 / 0.052 | 81.82% | 86.30% | **84.06%** | 56.02% | 97.43% | **H1 PASS:** giảm **63.98%** (`eq`) / **64.10%** (`unw27`) vs `top-INT8`; vs FP16: $\Delta = -0.004\text{ pp}$ `[-0.009, +0.001]` (**EQUIV**) |
| `adaptive_int4_raw_full` | 152.7 / 159.6 | 0.469 / 0.477 | 80.96% | 84.50% | **82.73%** | 54.61% | 97.17% | Méo góc mạnh khi lượng tử 4-bit thẳng |
| **`adaptive_int4_dct_full` (v3)** | **152.7 / 159.6** | **0.198 / 0.199** | 81.60% | 85.72% | **83.66%** | 55.72% | 97.37% | Giảm **90.82%** (`eq`) / **90.85%** (`unw27`) vs FP16; vs Raw4: **+0.931 pp** `[+0.714, +1.151]` (**WIN**); vs B+: **−0.409 pp** `[-0.496, -0.324]` (**EQUIV**); vs FP16: −0.413 pp `[-0.501, -0.328]` (**INCONC**, CI thấp `−0.5006`) |

**Đánh giá theo từng mức ngân sách cứng (Dev-27, `stage1_bootstrap_verdicts_v2_fixed.json` & `posthoc_fidelity_bootstrap_256k.json`):**

| Ngân sách | Contrast (`key_a` vs `key_b`) | Điểm CSV `A / B` (AUPRO@5) | $\Delta$ CSV (pp) | Boot Mean $\Delta$ (pp) | 95% CI (pp) | Verdict ($\pm 0.50\text{ pp}$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **512 KiB** | `H2_512k_adaptive_int8_vs_top_int8` | 84.06% vs 83.82% | +0.241 | +0.248 | `[+0.117, +0.382]` | **EQUIV** |
| **256 KiB** | `H2_256k_adaptive_int8_vs_top_int8` | 83.93% vs 83.11% | +0.822 | **+0.836** | `[+0.611, +1.062]` | **WIN** |
| **256 KiB** | `posthoc_dev_Bplus256_vs_FP16full` | 83.93% vs 84.07% | −0.136 | −0.135 | `[-0.199, -0.071]` | **EQUIV** *(trung thành FP16)* |
| **256 KiB** | `posthoc_dev_top8_256_vs_FP16full` | 83.11% vs 84.07% | −0.958 | −0.971 | `[-1.174, -0.764]` | **LOSS** *(cắt top tụt mạnh)* |
| **256 KiB** | `H4_256k_dct_int4_vs_top_int8` | 83.66% vs 83.11% | +0.549 | +0.558 | `[+0.361, +0.751]` | **INCONCLUSIVE** |
| **128 KiB** | `H2_128k_adaptive_int8_vs_top_int8` | 83.35% vs 81.36% | +1.987 | **+2.014** | `[+1.592, +2.437]` | **WIN** |
| **128 KiB** | `H4_128k_dct_int4_vs_top_int8` | 83.56% vs 81.36% | +2.204 | **+2.212** | `[+1.891, +2.531]` | **WIN** |
| **128 KiB** | `H4_128k_dct_int4_vs_raw_int4` | 83.56% vs 82.17% | +1.394 | **+1.391** | `[+1.125, +1.664]` | **WIN** |
| **64 KiB** | `H2_64k_adaptive_int8_vs_top_int8` | 81.59% vs 77.75% | +3.837 | **+3.889** | `[+3.211, +4.564]` | **WIN** |
| **64 KiB** | `H4_64k_dct_int4_vs_adaptive_int8` | 82.69% vs 81.59% | +1.104 | **+1.063** | `[+0.690, +1.443]` | **WIN** |
| **64 KiB** | `H4_64k_dct_int4_vs_raw_int4` | 82.69% vs 77.25% | +5.442 | **+5.434** | `[+4.900, +5.978]` | **WIN** |

---

### 3.2. Stage 2 — Đối chứng Kiến trúc (`blocks 5..9`, `v1/v2`, `M0–M5` & `VisA small-region`)
*(Nguồn: `stage1_v1_v2_fixed.csv`, `stage2_dev_blocks5to9_matched.csv`, `stage2_v2_ablation.csv`, `stage2_v3_ablation_M0_M5.csv`, `stage2_visa_small_audit.csv`)*

- **Đối chứng `v1 / v2` tiền nhiệm trên cùng chuẩn mask mới (`stage1_v1_v2_fixed.csv`):**
  - `v1_nested128_fixed` (~442.3 / 449.4 KiB): MVTec `82.61%`, VisA `86.55%`, Dev Macro **84.58%**.
  - `v2_nested128_fixed` (~443.7 / 449.6 KiB): MVTec `82.95%`, VisA `86.68%`, Dev Macro **84.82%**.
  - `v2_nested256_fixed` (~443.4 / 449.6 KiB): MVTec `82.90%`, VisA `86.85%`, Dev Macro **84.87%**.
- **Track sạch `blocks 5..9` head-free (`stage2_dev_blocks5to9_matched.csv`):**
  - `b59_top_fp16_full` (`1647.0 KiB`): **84.82%** (MVTec `82.44%`, VisA `87.20%`, Dev I-AUROC `97.79%`).
  - `b59_adaptive_int8_256k` (`253.5 KiB`): **84.70%** (I-AUROC `97.86%`) thắng `b59_top_int8_256k` (`83.78%`, I-AUROC `96.96%`) **+0.913 pp** (observed CSV $\Delta$).
  - `b59_adaptive_int4_dct_256k` (`169.7 KiB`): **84.52%** (I-AUROC `97.83%`).
- **Ablation đầu phụ `v2` & `v3` (`stage2_v2_ablation.csv`, `stage2_v3_ablation_M0_M5.csv`):**
  - Trên `v3` (`blocks 5..8`, `156.1 KiB`), head-free `M5_core_raw_nocal_noctx_blur` đạt **83.66%** (Pixel AP `55.72%`, I-AUROC `97.37%`); tắt blur (`noblur`) giảm nhẹ xuống `83.63%` (`55.39%` AP). Gắn `context head` (`M5_alpha0.0_ctx1`) tăng AUPRO@5 lên `84.30%` nhưng làm dung lượng tăng gần gấp đôi (`288.8 KiB`). Đổi sang `blocks 5..9` + head `alpha=0, ctx=0` (`M5_blocks5to9_alpha0.0_ctx0`) đạt `84.57%` (`169.8 KiB`, exact `84.575%`). Track `blocks 5..8` head-free vẫn được giữ làm chuẩn chính để tách sạch đóng góp của codec nén không gian con.
- **Kiểm toán vùng lỗi nhỏ VisA (`stage2_visa_small_audit.csv`):** Trên 12 lớp VisA (TB `270.1` vùng hợp lệ, `72.8` vùng `small_q25`, `248.9` vùng `small_frac05`), `adaptive_int8_full` khớp sít sao `top_fp16_full` ở cả `small_q25` (**85.03% vs 85.01%**) lẫn `small_frac05` (**87.30% vs 87.30%**).

---

### 3.3. Stage 4 — Kiểm định Ngoài Dev trên 3 Holdout Mù Mới + BTAD Re-Check (Full-Frame)
*(Nguồn: `stage4_mpdd.csv`, `stage4_loco.csv`, `stage4_ad2_public.csv`, `stage4_btad.csv`, `stage4_blind_bootstrap_verdicts.json`, `posthoc_fidelity_bootstrap_256k.json`, [`STAGE3_STAGE4_FINAL_REPORT.md`](STAGE3_STAGE4_FINAL_REPORT.md))*

| Bộ dữ liệu (Số lớp) | `H1` Full (`B+` vs `FP16`)<br/>*boot mean $\Delta$ [CI95]* | `H2` @256 KiB (`B+` vs `top-INT8`)<br/>*CSV $\Delta$ / boot $\Delta$ [CI95]* | Fidelity hậu kiểm @256 (`B+` vs `FP16`)<br/>*CSV $\Delta$ / boot $\Delta$ [CI95]* | `H4` @64 KiB (`DCT4` vs `Raw4`)<br/>*CSV $\Delta$ / boot $\Delta$ [CI95]* | `H4` @64 KiB (`DCT4` vs `B+ INT8`)<br/>*CSV $\Delta$ / boot $\Delta$ [CI95]* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MPDD** *(Blind mới, 6)* | −0.014 `[-0.028, -0.000]` **EQUIV** | `+5.574` / **+5.556** `[+4.792, +6.351]` **WIN** | `+0.184` / +0.185 `[+0.039, +0.331]` **EQUIV** | `+6.819` / **+6.775** `[+5.488, +8.109]` **WIN** | `−0.016` / −0.040 `[-0.888, +0.791]` INCONC |
| **MVTec LOCO All** *(Blind mới, 5)* | −0.031 `[-0.047, -0.014]` **EQUIV** | `+2.317` / **+2.318** `[+1.508, +3.102]` **WIN** | `+0.117` / +0.118 `[+0.008, +0.231]` **EQUIV** | `+6.755` / **+6.745** `[+5.421, +8.051]` **WIN** | `−0.464` / −0.455 `[-1.354, +0.541]` INCONC |
| ↳ *LOCO Structural* | −0.027 `[-0.043, -0.011]` **EQUIV** | `+3.697` / **+3.690** `[+2.963, +4.473]` **WIN** | `+0.213` / +0.217 `[+0.094, +0.336]` **EQUIV** | `+11.431` / **+11.423** `[+9.976, +12.904]` **WIN** | `+0.081` / +0.069 `[-0.753, +0.919]` INCONC |
| ↳ *LOCO Logical* | −0.027 `[-0.048, -0.006]` **EQUIV** | `+2.481` / **+2.502** `[+1.427, +3.573]` **WIN** | `+0.186` / +0.186 `[+0.037, +0.333]` **EQUIV** | `+6.062` / **+6.070** `[+4.338, +7.818]` **WIN** | `−1.207` / −1.215 `[-2.187, -0.228]` INCONC |
| **MVTec AD 2 `test_public`** *(Blind mới, 8)* | −0.025 `[-0.051, -0.000]` **EQUIV** | `−2.531` / **−2.503** `[-3.117, -1.905]` **LOSS** *(shift `+0.0275`)* | `−0.437` / −0.427 `[-0.557, -0.300]` INCONC | `+2.685` / **+2.669** `[+1.778, +3.585]` **WIN** | `+1.860` / **+1.860** `[+1.133, +2.585]` **WIN** |
| **BTAD** *(Re-check mô tả, 3, không boot)* | +0.01 pp *(CSV: 65.38% vs 65.37%)* | −0.33 pp *(CSV: 65.21% vs 65.54%)* | −0.16 pp *(CSV: 65.21% vs 65.37%)* | +3.43 pp *(CSV: 65.26% vs 61.83%)* | +0.30 pp *(CSV: 65.26% vs 64.96%)* |

**Tổng hợp Blind:**
- `H1` đạt **EQUIV** trên cả 3 holdout mù mới (tiết kiệm ~67–69% byte so với `top-INT8` và ~83–84% so với `top-FP16`).
- `H2 @256 KiB`: thắng lớn trên **MPDD** (`+5.556 pp`, `top@256` mất `−5.372 pp` vs FP16) và **MVTec LOCO** (`+2.318 pp`, `top@256` mất `−2.200 pp`), và bám sát FP16 gốc trên cả hai tập (`+0.185 pp` & `+0.118 pp` EQUIV). Ngoại lệ duy nhất là **MVTec AD 2 `test_public`** (`B+@256` đạt `42.50%` AUPRO / `25.19%` Pixel AP so với `top@256` `45.03%` AUPRO / `22.58%` Pixel AP; shift giữa boot `−2.5032` và CSV `−2.5307` là `+0.0275 pp`). Trên BTAD, `top@256` nhỉnh hơn mô tả về AUPRO (`65.54%` vs `65.21%`) nhưng Pixel AP tụt **`−4.53 pp`** so với `B+@256` (`68.59%` vs `73.12%`, tức `−4.44 pp` so với `top_fp16_full` `73.02%`).
- 4 gói submission MVTec AD 2 (`test_private` & `test_private_mixed`, tổng `58.85 GB`) đã khóa SHA-256 trong `stage4_ad2_submissions_sha256.json`.

---

### 3.4. Stage 5 — Giải mã Cơ chế Đảo chiều MVTec AD 2 & QR Ablation
*(Nguồn: `posthoc_ad2_mechanism.csv`, `posthoc_ad2_pr_bins.csv`, `posthoc_qr_ablation.csv`, [`POSTHOC_MECHANISM_AND_QR_REPORT.md`](POSTHOC_MECHANISM_AND_QR_REPORT.md))*

1. **Nguyên nhân đảo chiều `top@256` trên MVTec AD 2 không đến từ nhiễu lượng tử hay QR:** Đối chứng FP32 chính xác tại cùng hạng (`fp32_sT_top256`: `45.03% AUPRO / 22.58% AP`; `fp32_sM_minor256`: `42.52% / 25.22%`) khớp sát `Real INT8+QR` (`45.03% / 22.58%` và `42.50% / 25.19%`).
2. **Cắt phía `top` làm dịch bản chất bộ dò (Detector Shift):** Ở 256 KiB, `top` phải bỏ hơn 70% cột của không gian chính, cộng thêm phổ phương sai trung bình $\Delta_{\text{top}}$ vào điểm bất thường. Khi phân rã đóng góp có trọng số vùng vào $\Delta\text{AUPRO@0.05} = +2.096\text{ pp}$, **99% mức tăng (`+2.078 pp`) đến từ vùng siêu nhỏ `< 0.2%`** (`+0.021 pp` vừa, `−0.003 pp` lớn), trong khi **Pixel AP giảm ròng `−2.379 pp`** (riêng `fruit_jelly` giảm `−16.695 pp` AP và `−3.38 pp` AUPRO; 7 lớp còn lại vẫn giảm TB `−0.334 pp` AP, tập trung ở `0–60% recall`).
3. **Vai trò thực sự của Load-time QR:** Bật `use_qr=True` đưa sai số trực chuẩn $\|Q^\top Q - I\|_F$ về `0.0000` (từ `0.13–0.26` ở INT8 và `0.61–2.20` ở INT4), nhưng `AUPRO@0.05` của INT8 gần như bất biến ($\le 0.01\text{ pp}$), thậm chí `raw-INT4 @64` giảm nhẹ `0.54 pp` (`36.90% -> 36.36%`). Vì vậy QR được diễn giải chính xác là **chuẩn hóa hình học phép chiếu trực giao**, không tuyên bố là thủ thuật tăng AUPRO.

---

### 3.5. Stage 6 — Hình học `v3`, Rò rỉ Phổ Có Dấu & Phân bổ Ngân sách (Post-Blind Dev-27)
*(Nguồn: `stage6_v3_geometry/stage6_main_table_rotation.csv`, `stage6_bootstrap_verdicts.json`, `stage6_m2_leakage_per_cat.csv`, `stage6_supp_table_allocation.csv`, `stage6_parity_check.json`, [`STAGE6_V3_GEOMETRY_REPORT.md`](STAGE6_V3_GEOMETRY_REPORT.md))*

- **Kiểm tra toàn vẹn & đồng nhất thức:** Parity so với Stage 1 khóa trên đủ `54` cặp (27 lớp $\times$ 2 arm `int4_dct_2d` & `int4_raw` full) đạt `byte_mismatches = 0`, `max_aupro_diff_pp = 0.0`. Sai số tối đa của đồng nhất thức rò rỉ phổ có dấu 3 thành phần trên build (`build_identity_residual`) là **`7.064e-09`**.
- **Kết quả chính — Xoay trái $C_D$ gánh gần như toàn bộ hiệu ứng, tương đương đối chứng ngẫu nhiên `Haar` (`stage6_main_table_rotation.csv` & `stage6_bootstrap_verdicts.json`):**

| Budget | Arm | Raw KiB | Peak/L2 Max | RMS $\sin\theta$ | Max $\sin\theta$ | Dev AUPRO@5 | Dev Pixel AP | Ghi chú & So sánh Bootstrap (10k, $\pm 0.50\text{ pp}$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `full` | `fp32_matched` | 1219.4 | 0.9548 | 0.0000 | 0.0000 | **84.07%** | 56.02% | Chuẩn không lượng tử |
| `full` | `int4_raw` | 156.1 | 0.9548 | 0.1730 | 0.4734 | **82.73%** | 54.61% | Có cột outlier cực đại (`Peak/L2 = 0.9548`) |
| `full` | `int4_dct_left` | 156.1 | 0.1690 | 0.1178 | 0.1973 | **83.69%** | 55.52% | Chỉ xoay trái $C_D U_m$ |
| `full` | `int4_dct_right` | 156.1 | 0.2313 | 0.1458 | 0.2575 | **83.49%** | 55.26% | Chỉ xoay phải $U_m C_m^\top$ |
| `full` | `int4_dct_2d` | 156.1 | 0.1695 | 0.1185 | 0.1983 | **83.66%** | 55.72% | vs `dct_left`: **−0.026 pp** `[-0.117, +0.066]` (**EQUIV**); vs `haar_left`: **−0.024 pp** `[-0.117, +0.070]` (**EQUIV**); vs `raw`: **+0.931 pp** (**WIN**) |
| `full` | `int4_haar_left` | 156.1 | 0.1683 | 0.1182 | 0.1967 | **83.69%** | 55.61% | Đối chứng ma trận trực giao ngẫu nhiên Haar (`HAAR_SEED=20306`) |
| `64k` | `fp32_matched` | 486.0 | 0.9548 | 0.0000 | 0.0000 | **83.35%** | 56.61% | Trần FP32 ở số cột `64k` (`80/80`) |
| `64k` | `int4_raw` | 64.0 | 0.9548 | 0.2432 | 0.5104 | **77.25%** | 50.41% | Sụp nặng do rò rỉ phổ (`build_pred_delta` TB `0.513`) |
| `64k` | `int4_dct_left` | 64.0 | 0.1603 | 0.1280 | 0.1868 | **82.62%** | 55.85% | vs `raw`: **+5.366 pp** `[+4.840, +5.888]` (**WIN**); vs `haar_left`: **−0.059 pp** `[-0.257, +0.137]` (**EQUIV**) |
| `64k` | `int4_dct_right` | 64.0 | 0.3329 | 0.2332 | 0.3628 | **79.84%** | 53.21% | vs `raw`: **+2.573 pp** `[+2.084, +3.070]` (**WIN**), kém xa xoay trái |
| `64k` | `int4_dct_2d` | 64.0 | 0.1642 | 0.1304 | 0.1897 | **82.69%** | 55.84% | vs `dct_left`: **+0.068 pp** `[-0.153, +0.294]` (**EQUIV**); vs `haar_left`: **+0.009 pp** `[-0.180, +0.200]` (**EQUIV**); vs `raw`: **+5.434 pp** (**WIN**) |
| `64k` | `int4_haar_left` | 64.0 | 0.1639 | 0.1302 | 0.1900 | **82.68%** | 56.01% | Khẳng định cơ chế đến từ xoay trực giao dàn đều năng lượng theo trục chiều $D$ |

> **Kỷ luật diễn giải Stage 6:** Ở `full`, bootstrap kiểm tra trực tiếp `dct_2d` vs `dct_left` (**EQUIV**) và `dct_2d` vs `haar_left` (**EQUIV**) — không suy diễn bắc cầu cho cặp `dct_left` vs `haar_left` ở `full` (chỉ có kiểm định trực tiếp ở `64k`, cũng **EQUIV**). Trong các biến thể phân bổ ngân sách (`exploratory_dev`), chỉ **`spectral_optimal` (`83.13%`)** và **`strided` (`83.26%`)** có cặp bootstrap trực tiếp với `50/50 contiguous` (`INCONCLUSIVE` ở `64k`, `EQUIV` ở `128k`); còn `fusion_40_60` (`82.89%`) và `rank_proportional` (`82.71%`) là điểm mô tả chưa chạy cặp bootstrap riêng.

**Hai bảng cơ chế Stage 6 bổ sung (`stage6_m1_top_vs_minor_int4_full.csv` & `stage6_m2_truncation_fp32_per_cat.csv`):**

1. **So sánh `top` vs `minor` ở `INT4 Full-Rank` (`stage6_m1_top_vs_minor_int4_full.csv`, `fp32_duality_max_diff = 3.76e-06`):**

| Phía (`side`) | Arm | Raw KiB (Eq) | RMS / Max $\sin\theta$ | Dev AUPRO@5 | Dev Pixel AP | Paired MAE vs FP32 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `minor` | `int4_raw` | 156.1 | 0.1730 / 0.4734 | **82.73%** | 54.61% | 0.7299 |
| `minor` | **`int4_dct_2d`** | **156.1** | 0.1185 / 0.1983 | **83.66%** | 55.72% | 0.2900 |
| `top` | `int4_raw` | 430.2 | 0.0779 / 0.2610 | **82.43%** | 54.65% | 0.8406 |
| `top` | `int4_dct_2d` | **430.2** | 0.0711 / 0.1925 | **83.64%** | 55.73% | 0.2939 |

   *2D-DCT cứu lượng tử 4-bit trên cả phía `top` (`82.43% -> 83.64%`), trong khi `minor` đạt mức điểm tương đương với dung lượng nhỏ hơn **`2.76×`**.*

2. **AUPRO FP32 tại hạng của từng cấu hình INT8 theo ngân sách tham chiếu (`stage6_m2_truncation_fp32_per_cat.csv`, `0/27` lệch số cột vs INT8 tương ứng):**

| Ngân sách tham chiếu (Mean Cols `392/784`) | `fp32_sM_minor` AUPRO@5 (AP) | `fp32_sT_top` AUPRO@5 (AP) | $\Delta$ `minor − top` (pp) |
| :--- | :---: | :---: | :---: |
| **`256k` ref** (`M: 163.1/166.4`, `T: 167.0/167.0`) | **83.94%** (`56.09%`) | **83.11%** (`52.96%`) | **+0.824 pp** |
| **`128k` ref** (`M & T: 82.0/82.0`) | **83.35%** (`56.57%`) | **81.36%** (`50.49%`) | **+1.993 pp** |
| **`64k` ref** (`M & T: 40.0/40.0`) | **81.60%** (`56.03%`) | **77.75%** (`45.00%`) | **+3.850 pp** |

   *Lợi thế của `minor` trên Dev-27 vẫn xuất hiện đầy đủ khi bỏ lượng tử hóa (chạy FP32) và giữ cách phân bổ hạng đã quan sát ở từng cấu hình INT8.*

---

### 3.6. Stage 3 — Robustness (`DINOv2-S/14`, `N_build`) & Profiling Trên NVIDIA L4
*(Nguồn: `stage3_s14.csv`, `stage3_nbuild.csv`, `stage3_l4_profile.csv`)*

- **Backbone thứ cấp DINOv2-S/14 (`stage3_s14.csv`, Equal-Dataset Macro trên Dev-27):**
  - `top_fp16_full` (`443.5 KiB`): **81.77%** AUPRO@0.05 (MVTec `80.08%`, VisA `83.45%`), Pixel AP `52.85%`, I-AUROC `96.36%`.
  - `adaptive_int8_full` (`69.8 KiB`, **giảm 84.3% byte vs FP16** và **68.8% vs `top-INT8`** `224.0 KiB`, 0/27 lớp dùng `top`): **81.75%** AUPRO@0.05 (MVTec `80.07%`, VisA `83.43%`), Pixel AP `52.85%`, I-AUROC `96.36%`.
  - `adaptive_int4_dct_full` (`36.1 KiB`): **81.05%** AUPRO@0.05, Pixel AP `51.94%`, I-AUROC `96.24%`.
  - Tại `64 KiB`: `adaptive_int8_64k` (`62.1 KiB`) đạt **81.70%** vs `top_int8_64k` (`64.0 KiB`) **80.57%** (**+1.13 pp**).
- **Độ nhạy số ảnh dựng bank `N_build` (`stage3_nbuild.csv`, $N \in \{16, 64, 128\} \times 3\text{ seeds}$ = 1.701 tổ hợp, Equal-Dataset Macro):**
  - Ngay tại $N=16$: `B+ full` (`334.1 KiB`) = **83.07%** khớp `top_int8_full` (`828.2 KiB`) = **83.08%**; ở 256 KiB, `B+` vượt `top-INT8` trên cả MVTec (`81.25% vs 80.64%`) và VisA (`84.48% vs 84.37%`).
  - Tại $N=64$: `B+@256` đạt **83.58%** vs `top@256` **82.96%** (**+0.62 pp**); `B+ full` **83.76%**.
  - Tại $N=128$: `B+@256` đạt **83.78%** vs `top@256` **83.04%** (**+0.74 pp**); `B+ full` **83.95%**.
- **Profiling thực thi NVIDIA L4 (`stage3_l4_profile.csv`, `mvtec_ad/bottle` & `visa/candle`):**
  - **Raw disk $\rightarrow$ Q VRAM:** `top_fp16_full` `1595.0 / 1578.5 KiB` $\rightarrow$ `3189 / 3156 KiB`; `B+ INT8 @256` `254.8 KiB` $\rightarrow$ `1008 KiB`; `v3 DCT-INT4 @64` `64.0 KiB` $\rightarrow$ `486 KiB`.
  - **Thời gian nạp 1 lần (total / QR):** `B+ INT8 @256`: **2.54–2.55 ms** (QR `1.65–1.68 ms`); `v3 DCT-INT4 @64`: **2.42–2.71 ms** (QR `0.89–0.92 ms`); `top_fp16_full`: **6.34–6.49 ms**.
  - **Latency end-to-end (p50) & Peak VRAM:** `58.1–62.5 ms` (`bottle`), `43.9–45.7 ms` (`candle`), peak VRAM `233.2–239.2 MiB`, `all_finite = 1` mọi cấu hình.

---

## 4. Nguyên tắc Trình bày Khoa học & Việc Còn lại

### 4.1. Red-Lines (Không tuyên bố quá mức)
- Không gọi `SC203 B+` là *"storage-optimal detector"* tổng quát; phạm vi tối ưu là giữa hai phía biểu diễn (`top` vs `minor`) của cùng projector PCA ngưỡng $\tau = 0.99$.
- Không tuyên bố bộ chọn `adaptive` tự chứng minh giá trị tăng thêm so với `always-minor` vì trên toàn bộ `152/152` cặp `(lớp × thang)` đã kiểm, đầu ra trùng hoàn toàn với `always-minor`.
- Không tuyên bố `2D-DCT` là phép xoay tối ưu duy nhất: Stage 6 chứng minh xoay trái $C_D$ (`dct_left`) và ma trận trực giao ngẫu nhiên `haar_left` đạt hiệu năng tương đương `2D-DCT` ở `INT4`.
- Không gọi full-rank `B+` là *"lossless"* tuyệt đối; chỉ tương đương về **macro AUPRO@0.05** trong biên $\pm 0.50\text{ pp}$.
- Không dùng Pixel AP thay thế endpoint chính AUPRO@0.05 trên AD 2 và không tuyên bố `H2` thắng phổ quát; trình bày AD 2 `LOSS` (`−2.503 pp` boot / `−2.531 pp` CSV) song hành với MPDD & LOCO (`WIN`), ghi rõ BTAD là mô tả `3` lớp chưa chạy bootstrap.
- Không che giấu việc `H4` (`v3 DCT-INT4` full-rank vs `FP16`) đạt cận dưới `−0.5006 pp` trên Dev (`INCONCLUSIVE`); ghi nhận rõ nhánh `64 KiB` / `full` là nhánh siêu nén khóa trước khi mở Blind.

### 4.2. Các nhánh thử nghiệm độc lập ngoài phạm vi repo chính
Các thử nghiệm phụ nhằm giảm False Positive trên VisA (Conditional Calibration `sc203_cal_lab` dừng sau kết quả âm ở Canary-4; `visa_fp_lab` dừng ở Pilot-4; nguyên mẫu `visa_v2_fg_lab`) đã được tách khỏi thư mục làm việc hiện hành để repo tập trung hoàn toàn vào `sc203_bplus/` (mã nguồn và output các nhánh này vẫn được lưu nguyên vẹn trong lịch sử Git `5e811ba` và trên Google Drive `SC203_CAL_LAB`, `SC203_VISA_FP_LAB`).

### 4.3. Đầu việc còn lại (tùy chọn theo mục tiêu)
1. **Phục vụ môn *Scientific Method*:** Dựng 1 slide dòng thời gian khóa giả thuyết $\rightarrow$ Blind $\rightarrow$ sửa lỗi `5e811ba` $\rightarrow$ hậu kiểm Stage 5–6, chỉnh nhãn trục X của `fig2_ad2_mechanism`, và tạo commit/tag Git bản chốt cuối kèm `MANIFEST.csv`.
2. **Nếu mở rộng công bố hội nghị/tạp chí (TMLR / WACV):** Nộp 4 gói `.tar.gz` trên server MVTec AD 2 (`https://benchmark.mvtec.com/submit`) sau khi đối chiếu `stage4_ad2_submissions_sha256.json`, tái xuất figure + bảng LaTeX từ `../results/`, và đối soát đủ `21/21` unit test của `sc203_bplus` trong môi trường có `timm` (local hiện pass `19/21` do thiếu `timm`).
