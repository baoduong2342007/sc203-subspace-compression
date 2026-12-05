# TỔNG KẾT NGHIÊN CỨU SC203 (`LUOT_CHAY_4`) — ĐÃ LÀM GÌ, PIPELINE MODEL MỚI & TOÀN BỘ KẾT QUẢ

> **Phạm vi tài liệu:** Tài liệu tổng hợp toàn diện (đã đối soát chéo nhiều đợt với Codex trên toàn bộ 35 artifact trong `LUOT_CHAY_4/` và mã nguồn `sc203_bplus/`) nhằm ghi nhận đầy đủ: **(1)** lộ trình thực nghiệm đã hoàn thành, **(2)** kiến trúc chi tiết của mô hình/pipeline mới (`SC203 B+` & `v3 2D-DCT Packed-INT4`), **(3)** toàn bộ kết quả định lượng đã chuẩn hóa quy ước, và **(4)** các phát hiện cơ chế, giới hạn trung thực cùng đầu việc còn lại trước khi nộp bài (mục tiêu chính: **TMLR**; hội nghị CV: **WACV**).

---

## 1. Bức tranh tổng thể: Những gì đã làm (Stage 0 $\rightarrow$ Stage 5)

Toàn bộ dự án xoay quanh một câu hỏi nghiên cứu chặt chẽ: **Khi nén bộ nhớ tham chiếu của bộ dò bất thường không gian con PCA cố định ngưỡng phương sai ($\tau = 0.99$) trên backbone DINOv2 đóng băng, việc chọn phía biểu diễn cơ sở (chính vs bù trực giao), lượng tử hóa và cắt hạng ảnh hưởng như thế nào đến dung lượng byte thô, độ trung thành với bộ dò gốc và chất lượng định vị bất thường?**

### Lộ trình 6 giai đoạn đã hoàn tất (49 lớp trên 6 bộ dữ liệu công nghiệp)
| Giai đoạn | Mục tiêu & Dữ liệu | Kỷ luật khoa học & Artifact chính (`LUOT_CHAY_4/`) |
| :--- | :--- | :--- |
| **Stage 0 — Khóa giao thức** | Khóa giả thuyết `H1/H2/H3/H4`, metric chính `AUPRO@0.05` (tất cả vùng), paired image-cluster bootstrap `10.000` lần (biên tương đương $\pm 0.50\text{ pp}$), mã nguồn & manifest 27 lớp Dev. | `protocol_v3.json`, `stage0_verified.json` (NVIDIA L4, 22.03 GiB VRAM, 27 dev manifests SHA-256). |
| **Stage 1 — Dev Shootout & Vá Evaluator** | Đánh giá `H1` (full-rank), `H2` (ngân sách cứng `64/128/256/512 KiB`, chính `256 KiB`), `H4` (Raw-INT4 vs 2D-DCT-INT4) trên **Dev** (MVTec AD 15 + VisA 12 = 27 lớp); phát hiện & vá lỗi cụt đuôi FPR ở bộ bootstrap cũ trước khi mở Blind. | `stage1_h1_h2.csv`, `stage1_h4_codecs.csv`, `stage1_v1_v2_fixed.csv`, `STAGE1_BOOTSTRAP_REAUDIT.md`, `stage1_bootstrap_verdicts_v2_fixed.json`, `fig1_rate_distortion.png`, `fig_codec_angle_error.png`. |
| **Stage 2 — Ablation kiến trúc & Khóa Pre-Blind** | So sánh head-free `blocks 5..8` vs `blocks 5..9`, context/calibration/global heads (`M0–M5`), đối chứng `v1/v2`, kiểm tra `VisA small-region`. Sau khi xem Dev và **trước khi mở Blind**, khóa manifest `stage4_lock_manifest.json` (`293cae01...`). | `STAGE2_CHECKPOINT_REPORT.md`, `stage2_v3_ablation_M0_M5.csv`, `stage2_v2_ablation.csv`, `stage2_dev_blocks5to9_matched.csv`, `stage2_visa_small_audit.csv`, `stage4_lock_manifest_v1_pre_blind.json`, `stage4_lock_manifest.json`. |
| **Stage 3 — Robustness & Profiling hệ thống** | Kiểm tra đa backbone (**DINOv2-S/14**, 27 lớp), độ nhạy số ảnh dựng bank (**`N_build` $\in \{16, 64, 128\} \times 3$ seeds** = 1.701 tổ hợp), và đo thời gian nạp / độ trễ inference / VRAM thực trên **NVIDIA L4**. | `stage3_s14.csv`, `stage3_nbuild.csv`, `stage3_l4_profile.csv`. |
| **Stage 4 — Đánh giá Blind Holdout & Đóng gói AD 2 Private** | Chạy **một lần duy nhất** trên 3 bộ holdout mù mới (**MPDD** 6 lớp, **MVTec LOCO AD** 5 lớp — All/Structural/Logical, **MVTec AD 2 `test_public`** 8 lớp) + re-check **BTAD** (3 lớp); xuất 4 gói submission TIFF (`58.85 GB`) cho server chính thức MVTec AD 2 (`test_private` & `test_private_mixed`). | `STAGE3_STAGE4_FINAL_REPORT.md`, `stage4_mpdd.csv`, `stage4_loco.csv`, `stage4_ad2_public.csv`, `stage4_btad.csv`, `stage4_blind_bootstrap_verdicts.json`, `stage4_ad2_submissions_sha256.json`. |
| **Stage 5 — Post-Hoc Mechanism Audit & QR Ablation** | Giải mã định lượng hiện tượng đảo chiều trên MVTec AD 2 bằng đối chứng FP32 cùng hạng (`s_0`, `s_T`, `s_M`) trên 3 đại lượng khớp kế toán; bootstrap hậu kiểm độ trung thành `B+@256 vs FP16`; ablation `use_qr=True/False` trên AD 2. | `POSTHOC_MECHANISM_AND_QR_REPORT.md`, `posthoc_ad2_mechanism.csv`, `posthoc_ad2_pr_bins.csv`, `posthoc_fidelity_bootstrap_256k.json`, `posthoc_qr_ablation.csv`, `fig2_ad2_mechanism.png`. |

> **Minh bạch thay đổi giao thức trước Blind (H4):** Trong `protocol_v3.json` ban đầu, điều kiện đưa INT4 sang Blind là cận dưới CI95 so với FP16 vượt $-0.50\text{ pp}$. Trên Dev, full-rank `2D-DCT-INT4` đạt cận dưới **$-0.607\text{ pp}$** (trượt cổng full-rank). Do đó, **sau khi xem Dev và trước khi mở holdout**, bản khóa `stage4_lock_manifest_v1_pre_blind.json` giữ `adaptive-INT8` (`B+`) làm phương pháp chính (`256 KiB` / `full`) và khóa `adaptive-2D-DCT-INT4` (`v3`) làm nhánh phụ cho miền siêu nén (`64 KiB` / `full`).

---

## 2. Model mới & Kiến trúc Pipeline chi tiết (`SC203 B+` & `v3 DCT-INT4`)

### 2.1. Tổng quan luồng xử lý (Offline Build $\rightarrow$ Binary Bank `SC3B` $\rightarrow$ Online Inference)

```mermaid
flowchart LR
    subgraph BUILD["1. Offline Build (Chỉ dùng ảnh normal)"]
        I["Ảnh normal (train/good)"] --> PRE["Tiền xử lý đa độ phân giải<br/>392x392 & 784x784"]
        PRE --> VIT["DINOv2-B/14-reg4 đóng băng (FP16)<br/>Trung bình 4 block 5..8 (D=768)"]
        VIT --> PCA["Two-pass Float64 PCA mỗi thang<br/>mu, evals, evecs, k_top (tau=0.99)"]
        PCA --> DUAL["Chọn phía đối ngẫu Adaptive<br/>top nếu k_top <= D-k_top else minor"]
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

### 2.2. Chi tiết kỹ thuật từng bước trong pipeline đã khóa (`sc203_bplus`)

1. **Tiền xử lý & Trích xuất đặc trưng đóng băng (`features.py`):**
   - **Backbone chính:** `vit_base_patch14_reg4_dinov2.lvd142m` (DINOv2 ViT-B/14 có 4 register tokens, chiều $D = 768$, cắt gọn tới block 8 và chạy FP16 ở chế độ `eval`; *lưu ý kỹ thuật:* `stage4_lock_manifest.json` ghi nhãn rút gọn `"vit_base_patch14_dinov2.lvd142m"`, còn mã nguồn thực thi trong `features.py` nạp đúng bản `reg4`). Backbone phụ ở Stage 3C là `vit_small_patch14_reg4_dinov2.lvd142m` ($D = 384$).
   - **Hai độ phân giải song song:** `392×392` ($28\times 28 = 784$ patch) và `784×784` ($56\times 56 = 3.136$ patch).
   - **Tiền xử lý khóa theo tập dữ liệu (`datasets_extra.py`):** `center-crop` (resize lên $\text{round}(\text{side}\cdot 8/7)$ bicubic + center-crop) cho `mvtec_ad`; `full-frame` (resize bicubic trực tiếp) cho 5 tập còn lại (`visa`, `btad`, `mpdd`, `mvtec_loco`, `mvtec_ad2`), chuẩn hóa ImageNet mean/std.
   - **Đặc trưng patch (`head-free`):** Trích 4 tầng trung gian **blocks `[5, 6, 7, 8]`** (`norm=False`), lấy trung bình cộng đều 4 block thành tensor patch $x \in \mathbb{R}^{D}$ cho mỗi thang. Không dùng calibration head, context head hay global descriptor ở pipeline khóa chính.

2. **Khớp phổ PCA chính xác tuyệt đối bằng Float64 hai lượt (`fit_pca_spectrum`):**
   - Lượt 1 tính vector trung bình $\mu \in \mathbb{R}^D$ ở `float64`; lượt 2 tính ma trận hiệp phương sai mẫu đối xứng hóa $\Sigma = \frac{1}{2}(\hat{\Sigma} + \hat{\Sigma}^\top)$ ở `float64` rồi phân rã trị riêng `eigh`.
   - Chọn $k_{\text{top}}$ nhỏ nhất sao cho phương sai tích lũy $\sum_{i=1}^{k_{\text{top}}} \lambda_i / \sum_{i=1}^{D} \lambda_i \ge \tau = 0.99$. Khi đó không gian bù trực giao (minor subspace) có hạng $k_{\text{minor}} = D - k_{\text{top}}$.

3. **Đối ngẫu không gian bù thích nghi (Adaptive Complement Duality):**
   - Với mọi vector đã trừ trung bình $z = x - \mu$, chuẩn bình phương phần dư ngoài không gian chính $U_{\text{top}} \in \mathbb{R}^{D \times k_{\text{top}}}$ **đồng nhất đại số** với chuẩn bình phương hình chiếu lên không gian bù $U_{\text{minor}} \in \mathbb{R}^{D \times (D - k_{\text{top}})}$:
     $$s_0(z) = \|(I_D - U_{\text{top}} U_{\text{top}}^\top) z\|_2^2 = \|U_{\text{minor}}^\top z\|_2^2.$$
   - Quy tắc chọn phía **trước khi cắt hạng**: chọn `top` nếu $k_{\text{top}} \le D - k_{\text{top}}$, ngược lại chọn `minor`. Số cột phải lưu không bao giờ vượt quá $\lfloor D/2 \rfloor$ mỗi thang.
   - **Thực nghiệm trên DINOv2 ($\tau=0.99$):** Phổ đặc trưng rất phẳng ($k_{\text{top}} \approx 540\text{–}630$ trên $D=768$), nên **100% các cấu hình lớp–thang–backbone đã khảo sát — 152/152 trường hợp** (`[49 lớp B/14 + 27 lớp S/14] × 2 thang 392 & 784`) đều chọn phía `minor` ($k_{\text{minor}} \approx 139\text{–}231$ trên B/14), cắt ngay 64–84% số cột ngay cả ở chế độ full-rank.

4. **Cấp phát ngân sách byte thô cứng & Hai phương án Codec (`subspace_codec.py`):**
   - **Đo dung lượng trung thực bằng byte thô không nén (raw serialized bytes):** Container `SC3B` gồm `MAGIC(4B) + HLEN(4B) + JSON Header + raw arrays` (mỗi thang lưu `mu` FP16 + ma trận `basis` + vector `scales` FP16). Nếu tổng byte sau đóng gói vẫn vượt `budget_bytes`, vòng lặp giảm dần từng cột ở thang có số cột lớn nhất để bảo đảm nghiêm ngặt `len(raw_bytes) <= budget_bytes` tới từng byte.
   - **Chi phí lưu trữ chính xác mỗi cột cơ sở (`bytes_per_column`):**

     | Codec | Công thức byte/cột | B/14 ($D=768$) | S/14 ($D=384$) | Ghi chú |
     | :--- | :---: | :---: | :---: | :--- |
     | `fp16` | $2D$ | `1536 B` | `768 B` | Không scale phụ |
     | `int8` (`B+`) | $D + 2$ | `770 B` | `386 B` | `int8` $\in [-127, 127]$ + 1 scale `fp16`/cột |
     | `int4_raw` / `int4_dct` (`v3`) | $\lceil D/2 \rceil + 2$ | `386 B` | `194 B` | `int4` $\in [-7, 7]$ đóng gói 2 hàng/`uint8` + 1 scale `fp16`/cột |

   - **Cấp phát ngân sách (`64 / 128 / 256 / 512 KiB`):** Trừ overhead header/mean cố định, chia đều `50/50` (`allocation_mode="equal"`) cho hai thang `392` và `784`. Với phía `minor`, khi buộc phải cắt bớt cột, giữ $m$ eigenvector có trị riêng **nhỏ nhất liên tiếp ở đuôi phổ** (`minor_strategy="contiguous"`, chỉ số $[D-m, D-1]$); với phía `top`, giữ $m$ eigenvector lớn nhất đầu phổ ($[0, m-1]$).
   - **Phương án chính — `SC203 B+` (`adaptive-INT8`):** Lượng tử hóa đối xứng theo cột về `int8` + scale `fp16`/cột.
   - **Phương án siêu nén — `SC203 v3` (`adaptive-2D-DCT-INT4`):**
     - Xoay trực giao hai phía bằng ma trận DCT-II chuẩn tắc: $V = C_D U_m C_m^\top$ nhằm dàn đều năng lượng & triệt tiêu ngoại lai trước khi lượng tử hóa 4-bit.
     - Lượng tử hóa đối xứng theo cột về `int4` có dấu $\in [-7, 7]$ (dịch sang $[1, 15]$), đóng gói 2 hàng trên 1 byte `uint8` + 1 scale `fp16`/cột.
     - **Mẹo bất biến span lúc nạp:** Chỉ cần nhân nghịch đảo bên trái $\hat{U} = C_D^\top \hat{V}$ (bỏ qua $C_m$ bên phải vì $C_m$ trực giao giữ nguyên hoàn toàn không gian cột $\text{span}(\hat{U})$!).

5. **Tái trực chuẩn QR lúc nạp & Chấm điểm Online (`load_class_bank`, `score_multiscale_bank`):**
   - **Load-time Reduced QR:** Thực hiện 1 lần duy nhất khi nạp class lên GPU: $\hat{U} = Q R$ để đảm bảo $Q^\top Q = I_m$ (tới sai số FP32), tạo phép chiếu trực giao chuẩn lên không gian cột sau giải mã.
   - **Tính điểm residual không triệt tiêu số học:**
     - Nhánh `minor`: $e(z) = \|z Q\|_2^2$ (chỉ 1 phép nhân ma trận mỏng!).
     - Nhánh `top`: $e(z) = \|z - (z Q) Q^\top\|_2^2$ (tránh công thức $\|z\|^2 - \|zQ\|^2$ dễ gây sai số triệt tiêu / âm).
   - **Hậu xử lý cố định:** Nội suy song tuyến tính (bilinear) lên `224×224`, làm mượt Gaussian tách rời (`k=3, sigma=4.0`), trộn đa thang $M = 0.4 M_{392} + 0.6 M_{784}$. Điểm mức ảnh là `mtop1p` (trung bình top 1% pixel cao nhất của $M$). Riêng bản nộp nhị phân cho MVTec AD 2 dùng ngưỡng cố định `val_thr_995` (phân vị 99.5% pixel trên tập `validation/good` của từng lớp $\times$ mô hình).

---

## 3. Tổng hợp Toàn bộ Kết quả Thực nghiệm (`LUOT_CHAY_4`)

> **Quy ước báo cáo nhất quán:** Dev (MVTec AD 15 + VisA 12) và DINOv2-S/14 đều báo theo **equal-dataset macro** (`0.5 × MVTec + 0.5 × VisA`). Kết quả kiểm định thống kê dùng **paired image-cluster bootstrap 10.000 lần** với biên tương đương $\pm 0.50\text{ pp}$ (`WIN`: $\text{CI}_{\text{low}} > +0.50$; `LOSS`: $\text{CI}_{\text{high}} < -0.50$; `EQUIV`: $\text{CI} \subseteq [-0.50, +0.50]$; còn lại là `INCONCLUSIVE`). Trong các bảng dưới đây, giá trị đi kèm `[CI]` là **bootstrap mean $\Delta$** (riêng điểm ước lượng quan sát trực tiếp từ CSV được ghi chú rõ là *observed CSV $\Delta$*).

### 3.1. Dev Shootout — `H1` (Full-Rank), `H2` (Ngân sách cứng) & `H4` (Codec 4-bit)
*(Backbone DINOv2-B/14-reg4, blocks 5..8, head-free; nguồn: `stage1_h1_h2.csv`, `stage1_h4_codecs.csv`, `stage1_bootstrap_verdicts_v2_fixed.json`)*

| Mô hình | Raw KiB TB (MVTec / VisA) | $\sin\theta_{\max}$ | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Macro** | So sánh & Verdict (10k Bootstrap, $\pm 0.50$ pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `top_fp16_full` | 1714.5 / 1687.2 | 0.0003 | 61.28% | 86.30% | **73.79%** | Mốc gốc không nén |
| `top_int8_full` | 861.4 / 847.6 | 0.0148 | 61.27% | 86.30% | **73.79%** | Mốc INT8 phía `top` |
| **`adaptive_int8_full` (B+)** | **300.9 / 314.6** | 0.0526 | 61.26% | 86.30% | **73.78%** | **H1 PASS:** giảm **64.10%** byte vs `top-INT8`; vs FP16: $\Delta = -0.007\text{ pp}$ `[-0.013, -0.001]` (**EQUIV**) |
| `adaptive_int4_raw_full` | 152.7 / 159.6 | 0.4734 | 59.87% | 84.50% | **72.18%** | Méo góc lớn khi lượng tử 4-bit trực tiếp |
| **`adaptive_int4_dct_full` (v3)** | **152.7 / 159.6** | **0.1983** | 60.85% | 85.72% | **73.28%** | Giảm **90.85%** byte vs FP16; vs Raw-INT4: **+1.103 pp** `[+0.882, +1.330]` (**WIN**); vs FP16: −0.512 pp `[-0.607, -0.419]` (**INCONCLUSIVE**, trượt cổng ban đầu) |

**Hiệu quả dưới ngân sách byte thô cứng (Dev Macro AUPRO@0.05, sau vá evaluator):**
- **256 KiB (`H2` chính):** `B+ INT8` vs `top-INT8`: **+1.147 pp** `[+0.890, +1.402]` (**WIN**). Độ trung thành hậu kiểm vs `top-FP16 full`: `B+@256` đạt **−0.029 pp** `[-0.103, +0.042]` (**EQUIV**), trong khi `top-INT8@256` tụt **−1.176 pp** `[-1.404, -0.953]` (**LOSS**).
- **128 KiB:** `B+ INT8` vs `top-INT8`: **+2.775 pp** `[+2.317, +3.225]` (**WIN**); `DCT-INT4` vs `top-INT8`: **+2.560 pp** `[+2.226, +2.891]` (**WIN**); `DCT-INT4` vs `Raw-INT4`: **+1.573 pp** `[+1.302, +1.852]` (**WIN**).
- **64 KiB (siêu nén):** `B+ INT8` vs `top-INT8`: **+4.947 pp** `[+4.211, +5.700]` (**WIN**); `DCT-INT4` vs `Raw-INT4`: **+5.633 pp** `[+5.092, +6.187]` (**WIN**); `DCT-INT4` vs `B+ INT8`: **+0.600 pp** `[+0.191, +1.011]` (INCONCLUSIVE nghiêng dương).

### 3.2. Kiểm định Ngoài Dev — 3 Holdout Mù Mới + BTAD Re-Check (Stage 4)
*(Nguồn: `STAGE3_STAGE4_FINAL_REPORT.md`, `stage4_blind_bootstrap_verdicts.json`, `posthoc_fidelity_bootstrap_256k.json`, `stage4_btad.csv`)*

| Bộ dữ liệu (Số lớp) | `H1` Full (`B+` vs `FP16`)<br/>*boot mean Δ [CI]* | `H2` @256 KiB (`B+` vs `top-INT8`)<br/>*boot mean Δ [CI]* | Fidelity hậu kiểm @256 (`B+` vs `FP16`)<br/>*boot mean Δ [CI]* | `H4` @64 KiB (`DCT4` vs `Raw4`)<br/>*boot mean Δ [CI]* | `H4` @64 KiB (`DCT4` vs `B+ INT8`)<br/>*boot mean Δ [CI]* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MPDD** *(Blind mới, 6)* | −0.014 `[-0.028, 0.000]` **EQUIV** | **+5.556** `[+4.79, +6.35]` **WIN** *(CSV +5.58)* | +0.185 `[+0.04, +0.33]` **EQUIV** | **+6.775** `[+5.49, +8.11]` **WIN** | −0.040 `[-0.89, +0.79]` INCONC |
| **MVTec LOCO All** *(Blind mới, 5)* | −0.031 `[-0.047, -0.014]` **EQUIV** | **+2.318** `[+1.51, +3.10]` **WIN** *(CSV +2.31)* | +0.118 `[+0.01, +0.23]` **EQUIV** | **+6.745** `[+5.42, +8.05]` **WIN** | −0.455 `[-1.35, +0.54]` INCONC |
| ↳ *LOCO Structural* | −0.027 `[-0.043, -0.011]` **EQUIV** | **+3.690** `[+2.96, +4.47]` **WIN** *(CSV +3.69)* | +0.217 `[+0.09, +0.34]` **EQUIV** | **+11.423** `[+9.98, +12.90]` **WIN** | +0.069 `[-0.75, +0.92]` INCONC |
| ↳ *LOCO Logical* | −0.027 `[-0.048, -0.006]` **EQUIV** | **+2.502** `[+1.43, +3.57]` **WIN** *(CSV +2.48)* | +0.186 `[+0.04, +0.33]` **EQUIV** | **+6.070** `[+4.34, +7.82]` **WIN** | −1.215 `[-2.19, -0.23]` INCONC |
| **MVTec AD 2 `test_public`** *(Blind mới, 8)* | −0.025 `[-0.051, 0.000]` **EQUIV** | **−2.503** `[-3.12, -1.91]` **LOSS** *(CSV −2.53)* | −0.427 `[-0.56, -0.30]` INCONC | **+2.669** `[+1.78, +3.59]` **WIN** | **+1.860** `[+1.13, +2.59]` **WIN** |
| **BTAD** *(Re-check đã xem trước, 3)* | +0.01 pp *(CSV observed)* | −0.332 pp *(CSV observed, ko CI)* | −0.16 pp *(CSV observed)* | +3.43 pp *(CSV observed)* | +0.30 pp *(CSV observed)* |

> **Chi tiết BTAD 3 lớp (`stage4_btad.csv` — ΔAUPRO@5 / ΔPixel AP so với `top_fp16_full`):**
> - Lớp `01`: `B+@256` (−0.26 / +0.45), `top@256` (+0.97 / +0.29 — *phản ví dụ*: top hơn cả hai); `B+@64` (−2.24 / −1.14), `top@64` (+3.31 / −0.41).
> - Lớp `02`: `B+@256` (−0.30 / +0.18), `top@256` (**+0.95 / −7.11**); `B+@64` (+1.98 / +3.89), `top@64` (**+4.79 / −8.14** — lặp lại rõ rệt hiện tượng tăng AUPRO nhưng tụt AP).
> - Lớp `03`: `B+@256` (+0.07 / −0.34), `top@256` (−1.42 / −6.49); `B+@64` (−0.95 / −6.21), `top@64` (**−5.52 / −24.18** — kéo mạnh AP macro giảm −10.91 pp).
> - **Tổng hợp 2 cách đếm minh bạch:** Trên 3 holdout mù mới, H2 @256 đạt **2 WIN (MPDD, LOCO) / 1 LOSS (AD 2 public)**; tính cả BTAD re-check theo điểm ước lượng thì B+ thấp hơn top ở 2/4 tập Stage 4, nhưng **bám sát detector FP16 gốc tốt hơn rất nhiều** (MPDD: `top@256` mất −5.37 pp AUPRO; LOCO: mất −2.20 pp; BTAD: mất −4.44 đến −10.91 pp Pixel AP).

### 3.3. Giải mã cơ chế đảo chiều trên MVTec AD 2 (Stage 5 Post-Hoc — Điểm nhấn khoa học)
Tại sao trên **MVTec AD 2 `test_public`**, `top-INT8 @256` lại có `AUPRO@0.05` cao hơn cả `B+@256` lẫn `top-FP16 full` (`45.03%` vs `42.50%` & `42.94%`), trong khi **Pixel AP lại giảm mạnh** (`22.58%` vs `25.19%` & `24.96%`)?

Phân rã trực tiếp ở **FP32 chính xác tại đúng hạng 256 KiB** ($s_T = s_0 + \Delta_{\text{top}}$ và $s_M = s_0 - \Delta_{\text{minor}}$) cho thấy:
1. **Không phải nhiễu lượng tử hóa hay QR:** Đường cong `FP32` khớp sát `Real INT8+QR` tới `0.00–0.02 pp` (`fp32_sT_top256`: `45.03% / 22.58%` vs `real_top_int8_256k`: `45.03% / 22.58%`; `fp32_sM_minor256`: `42.52% / 25.22%` vs `real_adaptive_int8_256k`: `42.50% / 25.19%`).
2. **Cắt phía `top` làm đổi bản chất bộ dò (Detector Shift), còn `B+` bám sát bộ dò gốc:** Ở 256 KiB, `top` buộc phải vứt hơn 70% số cột của không gian chính (~400–450 cột/thang), cộng thêm năng lượng phổ trung bình $\Delta_{\text{top}}$ vào điểm bất thường. Trong khi đó `B+` giữ nguyên 100% số cột `minor` ở thang 392 trên **5/8 lớp** (và cả hai thang trên `can`), chỉ cắt nhẹ ở thang 784.
3. **Hai chỉ số AUPRO@0.05 và Pixel AP bị chi phối bởi những vùng và lớp khác nhau:**
   - **Phân rã đóng góp có trọng số vùng vào $\Delta\text{AUPRO@0.05} = +2.096\text{ pp}$** (khôi phục `All` chính xác tới $<3\times10^{-11}$ pp):
     - Vùng siêu nhỏ (`<0.2%`, 8/8 lớp): **+2.078 pp** (~99% mức tăng!).
     - Vùng vừa (`0.2–1%`, 6/8 lớp): **+0.021 pp**.
     - Vùng lớn (`>=1%`, 7/8 lớp): **−0.003 pp**.
   - **Phân rã Pixel AP ($\Delta\text{AP} = -2.379\text{ pp}$):** Riêng lớp **`fruit_jelly`** giảm **−16.695 pp AP** (và cũng giảm −3.38 pp AUPRO), đóng góp **−2.087 pp (~88% mức giảm AP macro ròng)**; bỏ riêng `fruit_jelly`, 7 lớp còn lại trung bình vẫn giảm **−0.334 pp AP**. Phân tích 10 bin recall cho thấy ~−2.29 pp tổn thất tập trung ở miền `0–60% recall`.

### 3.4. Robustness, Độ nhạy `N_build`, Đối chứng Kiến trúc & Chi phí Hệ thống (Stage 2–3 & 5)
- **Backbone thứ cấp DINOv2-S/14** (`stage3_s14.csv`, 27 lớp Dev, **equal-dataset macro**):
  - `top_fp16_full` (`443.5 KiB`): **71.861%** vs `adaptive_int8_full` (`69.8 KiB`, **giảm 84.3% byte**, 0/27 lớp dùng `top`): **71.851%**.
  - Tại **64 KiB**: `adaptive_int8_64k` đạt **71.885%** vs `top_int8_64k` **70.236%** (**+1.649 pp**). *(Ghi chú: trung bình đều 27 lớp trong báo cáo cũ là `70.574% / 70.564%` và `70.618% / 68.981%`; bản bài báo dùng chuẩn equal-dataset macro để đồng bộ với Dev B/14).*
- **Độ nhạy số ảnh dựng bank `N_build`** (`stage3_nbuild.csv`, $N \in \{16, 64, 128\} \times 3\text{ seeds}$ = 1.701 tổ hợp; 3 seed đo độ nhạy với tập con ảnh bình thường dùng dựng bank, không phải 3 test split độc lập):
  - Macro giữ cùng chiều qua các mức $N$: ngay ở $N=16$, `B+ full` trùng khớp `top-INT8 full` (MVTec `60.67% vs 60.67%`, VisA `84.86% vs 84.87%`); tại 256 KiB, `B+` nhỉnh hơn `top-INT8` **+1.275 pp** trên MVTec và **+0.105 pp** trên VisA.
- **Đối chứng kiến trúc (`blocks 5..8` vs `blocks 5..9` & `v1/v2`):**
  - `stage1_v1_v2_fixed.csv`: Macro MVTec của `v1@128`, `v2@128`, `v2@256` lần lượt là **62.388%**, **62.692%**, **62.803%** (mức ~442–450 KiB).
  - `stage2_dev_blocks5to9_matched.csv`: Khi chạy đồng block `5..9` (head-free), lợi thế của `B+@256` trước `top-INT8@256` vẫn giữ vững (**74.898% vs 73.816%**, **+1.082 pp**), ngang sát `v2_global_full` (**74.885%**) và thấp hơn nhẹ cấu hình `v2 alpha=0 ctx=1` (**75.072%** trong `stage2_v2_ablation.csv`). Track `blocks 5..8` được giữ làm chuẩn chính vì là track so codec đã khóa sạch không bị nhiễu bởi head/context.
- **Chi phí thực thi trên NVIDIA L4** (`stage3_l4_profile.csv`, đo trên `mvtec_ad/bottle` và `visa/candle`):
  - **Dung lượng trên đĩa (raw bank) $\rightarrow$ Q trong VRAM:** `top_fp16_full` `1595.0 / 1578.5 KiB -> 3189 / 3156 KiB`; `B+ INT8 @256` `254.8 KiB -> 1008 KiB`; `v3 DCT-INT4 @64` `64.0 KiB -> 486 KiB`.
  - **Thời gian nạp 1 lần (load total / trong đó QR):** `B+ INT8 @256`: **2.54–2.55 ms** (QR `1.65–1.68 ms`); `v3 DCT-INT4 @64`: **2.42–2.71 ms** (QR `0.89–0.92 ms`); `top_fp16_full`: **6.34–6.49 ms** (QR `4.81–4.87 ms`).
  - **Độ trễ inference end-to-end (p50) & Peak VRAM:** `~58.1–62.5 ms` (`bottle`), `~43.9–45.7 ms` (`candle`), peak VRAM toàn hệ thống `233.2–239.2 MiB` (bị chi phối bởi backbone DINOv2), `all_finite=1` trên mọi cấu hình.
- **Load-Time QR Ablation trên MVTec AD 2** (`posthoc_qr_ablation.csv`):
  - Sai số trực chuẩn $\|Q^\top Q - I\|_F$ giảm về `~0` ở FP32 khi bật QR (từ `0.13–0.26` với INT8 và `0.61–2.20` với INT4).
  - Tuy nhiên, AUPRO@0.05 với INT8 gần như bất biến ($\le 0.01\text{ pp}$), và với `raw-INT4 @64` bật QR còn giảm nhẹ `0.54 pp` (`36.90% -> 36.36%`). Vì vậy QR được định vị đúng thực tế là **bảo đảm hình học phép chiếu trực giao**, không tuyên bố "QR tăng AUPRO".

---

## 4. Các điểm cần lưu ý & Việc còn lại trước khi nộp bài

### 4.1. Những điều KHÔNG được tuyên bố quá mức (Red-Line)
- Không gọi mô hình là *"storage-optimal detector"* tổng quát (vì chưa so sánh trực tiếp với PQ/coreset ngoài họ PCA); chỉ tuyên bố tối ưu số cột giữa hai phía biểu diễn của cùng một projector PCA cố định ngưỡng.
- Không gọi full-rank `B+` là *"lossless"* tuyệt đối (chỉ tương đương về **macro AUPRO@0.05** trong biên $\pm 0.50\text{ pp}$).
- Không dùng Pixel AP để thay thế endpoint chính AUPRO@0.05 sau khi thấy AD 2 thua H2; trình bày trung thực cả H2 WIN (MPDD, LOCO), H2 LOSS (AD 2 public) và giải thích cơ chế phân rã bằng đối chứng FP32.
- Không che giấu việc H4 trượt cổng full-rank trên Dev; ghi rõ phép thử phụ 64 KiB được khóa sau Dev và trước khi mở holdout.

### 4.2. Checklist việc còn lại (KHÔNG cần chạy thêm GPU benchmark)
1. **P0 — Local (0 giây GPU, ~5–10 phút):**
   - Tạo `paper/PAPER_MASTER_NUMBERS.md` làm bảng đối chiếu số liệu chuẩn hóa duy nhất.
   - Tạo `paper/build_tables_figures.py` để tái xuất `fig2_ad2_mechanism_v2.{png,pdf}` (bỏ vạch dọc `57.5%`, rút gọn nhãn trục X Panel (a), ghi chú `−16.70` trên cột `fruit_jelly`, bổ sung đóng góp có trọng số `+2.078 / +0.021 / −0.003` và `n=8/6/7` trong caption) và sinh bảng LaTeX tự động.
2. **P1 — Server MVTec AD 2 & Hình phụ lục tùy chọn:**
   - Kiểm SHA-256 của các archive thực gửi khớp với `stage4_ad2_submissions_sha256.json` + chạy official checker MVTec AD 2, rồi nộp theo thứ tự khóa: **`adaptive_int8_256k` $\rightarrow$ `top_int8_256k`** (2 gói đầu = `29.84 GB`, kiểm cặp H2 cốt lõi trên `private` & `private_mixed`) $\rightarrow$ `adaptive_int4_dct_full` $\rightarrow$ `adaptive_int4_dct_64k`, giữ nguyên `val_thr_995`.
   - Nếu còn cache bản đồ trên Colab, vẽ lại heatmap phụ lục theo chuẩn `score / val_thr_995` kèm contour `1.0` + viền GT; nếu không còn cache thì **loại bỏ** `appendix_heatmaps.png` cũ (do 3 cột quá tối trên thang màu thô).
3. **P2 — Viết bản thảo LaTeX (mục tiêu: TMLR / WACV):**
   - Cấu trúc bản chính gọn sạch: **2 Hình** (`Fig. 1` Rate-Distortion Dev, `Fig. 2` AD 2 Mechanism v2) + **3 Bảng** (`Table 1` Dev Full-rank & Codec, `Table 2` Blind Holdouts + BTAD re-check + Private AD 2, `Table 3` S/14 + `N_build` + L4 Profiling) + **4 mục Appendix**.
