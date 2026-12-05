# Review độc lập: `BAO_CAO_TONG_HOP` và `KET_QUA_CHAY`

**Ngày review:** 02/12/2026
**Đối tượng:** 15 báo cáo Markdown trong `BAO_CAO_TONG_HOP/` và 2.175 tệp kết quả trong `KET_QUA_CHAY/`.
**Cách làm:** tính lại các con số trong báo cáo từ file gốc (`metrics.json` theo từng lớp và seed, CSV theo từng lớp), chạy lại kiểm định thống kê, rồi đối chiếu chéo giữa các báo cáo và với giao thức khóa (`frozen_protocol.json`). Review **không** chạy lại mô hình vì gói không kèm mã nguồn lẫn dữ liệu.

> Mọi đường dẫn trong file này tính từ thư mục cha chứa hai thư mục `BAO_CAO_TONG_HOP/` và `KET_QUA_CHAY/`. Số thập phân viết theo kiểu Việt Nam (dấu phẩy) cho thống nhất với báo cáo gốc.

---

## 0. Kết luận nhanh

1. **Số liệu đúng.** Tôi tính lại được mọi con số chính và tất cả đều khớp với file gốc:
   - bảng macro của VisA, MVTec và BTAD (sai lệch tối đa ~6·10⁻¹⁴);
   - đủ 480/480 bank v2;
   - đủ 271 cấu hình dòng Hybrid;
   - các p-value Wilcoxon và Holm;
   - khoảng tin cậy bootstrap của Search-50.

   Không phát hiện số bịa hay chép sai đáng kể. Chỉ có vài lệch nhỏ (mục 3.11).
2. **Phần diễn giải đang mạnh hơn bằng chứng.** Claim "Multiscale-Subspace v2 là SOTA về định vị lỗi nhỏ" bị suy yếu bởi 4 vấn đề lớn:
   - (a) Trên VisA, *Small-AUPRO@0.05* chủ yếu đếm các vùng mask **rộng đúng 1 pixel**: 79,7% vùng "nhỏ" ở lưới 224² và 57,3% ở lưới 512².
   - (b) Lợi thế đến chủ yếu từ việc chạy ở **độ phân giải 784 px**. Khi cùng độ phân giải 392+784, baseline SubspaceAD-B/14 còn **cao hơn** v2 trên chính chỉ số chủ lực của VisA.
   - (c) VisA và MVTec thực chất là **test set đã dùng để chọn cấu hình**. Cấu hình v2 cuối cùng được sửa **sau** khi xem kết quả test. Vai trò dev/blind trong báo cáo cũng mâu thuẫn với `frozen_protocol.json`.
   - (d) Các claim "#1" trên BTAD (chỉ 3 lớp) và Magnetic Tile (không có đối thủ SOTA nào được chạy) không đủ cơ sở.
3. **Đề xuất.** Giữ nguyên số liệu. Viết lại phần claim theo hướng *"bank nhỏ hơn 6–8 lần mà độ chính xác ngang baseline ở cùng độ phân giải, cộng thêm lợi ích của đa độ phân giải"*. Bổ sung các phân tích ở mục 4 trước khi công bố ra ngoài.

| Khía cạnh | Đánh giá | Lý do chính |
| :--- | :---: | :--- |
| Tính đúng của số liệu | **Tốt** | Tính lại từ file gốc đều khớp. Mỗi lớp có SHA-256 của manifest test, và mọi mô hình dùng chung một manifest. |
| Nhất quán giữa các báo cáo | Khá | Vài lệch nhỏ: dải kích thước bank, tỉ lệ "14.000×", cách nói "0 NaN", nhiều con số độ trễ khác nhau. |
| Thiết kế thực nghiệm, chống rò rỉ | **Yếu** | Chọn cấu hình trên test set. Kiến trúc v2 được sửa sau khi xem test. Vai trò dev/blind bị đảo so với giao thức khóa. |
| Độ vững của claim SOTA | **Yếu – Trung bình** | Chỉ số VisA bị chi phối bởi vùng 1 px. Thua ở cùng độ phân giải. BTAD chỉ có n = 3 lớp. |
| Thống kê | Khá | Wilcoxon bắt cặp theo lớp cộng Holm là hợp lý. Nhưng họ kiểm định (family) không được nêu, và một số kết quả bất lợi không được báo cáo. |
| Khả năng tái lập | **Yếu** | Gói không có mã nguồn, có 3 link hỏng, và kết quả đến từ các repo ngoài. |
| Trình bày giới hạn | Trung bình | Có nêu bất đối xứng độ phân giải và việc dùng lại test MVTec, nhưng bỏ qua điểm v2 thua ở cùng độ phân giải và các lớp mà v2 kém v1. |

---

## 1. Phạm vi và phương pháp

**Những gì đã tính lại từ file gốc:**

- **Toàn bộ `metrics.json` của dòng Multiscale-Subspace** (`KET_QUA_CHAY/03_multiscale_va_hybrid_chi_tiet/multiscale-subspace*/seed*/<lớp>/metrics.json`, 832 tệp):
  - trung bình macro theo lớp cho từng seed, rồi trung bình và độ lệch chuẩn qua 5 seed;
  - dải kích thước bank, thời gian fit, số ảnh test;
  - SHA-256 của manifest và của bank.
- **Bảng macro của VisA, MVTec và BTAD** (`01_bang_tong_hop_chinh/*_macro_summary.csv`), tính lại từ `*_per_category.csv`.
- **Kiểm định Wilcoxon signed-rank chính xác và hiệu chỉnh Holm.** Tôi tự cài đặt lại rồi so với `multiscale-paired-stats.csv`.
- **Dòng Hybrid:**
  - 271 dòng của `all-configurations.csv`, tính lại từ 10.553 dòng của `all-quality.csv`;
  - Search-50, gồm cả held-out và bootstrap 10.000 lượt;
  - Magnetic Tile.
- **Các bảng còn lại:**
  - giải đấu 4 phương án (`tournament_summary.csv`, `tournament_per_category.csv`, `winner_selection.json`);
  - ablation đồng độ phân giải (`ablation_summary.csv`);
  - mask 512² (`visa_highres_mask_512.csv`);
  - audit diện tích vùng nhỏ (`small_region_area_audit.csv`);
  - profile phần cứng FP16 (`resource_profile_summary.csv`).
- **Giao thức và tính toàn vẹn gói:**
  - giao thức khóa và errata (SHA-256 khớp với báo cáo: `22f175f6…`);
  - tệp trùng tên giữa `01_bang_tong_hop_chinh` và các thư mục chi tiết (tất cả giống nhau từng byte; `verification.json` chỉ trùng tên với một tệp khác);
  - link tương đối trong các báo cáo.

**Những gì không kiểm chứng được:**

- Tính đúng của chính mã đánh giá (`metrics_ext.py`, `common.py`), vì gói không chứa mã.
- Việc baseline được cài đặt và huấn luyện có đúng hay không.
- Kết quả `3/3 unittest OK` của gói `ms_subspace`.
- Kết quả "kiểm chứng 7 lớp" nhắc trong báo cáo 03, vì không có tệp tương ứng.

**Bối cảnh:** các kết quả này đến từ các dự án ngoài (`sota-competitors-benchmark`, `patchcore-hybrid-agreement`, `multiscale-subspace-public`). Chúng **không** được sinh bởi bộ chạy `study/` của repo `possible_candidate_for_pathcore`, nên không thể chạy lại từ repo này. Chúng cũng không trả lời câu hỏi nghiên cứu theo protocol v3 của repo, vốn có ngân sách bank 64–512 KiB và tiêu chí không-kém-hơn trong 3 pp so với bank FP32 đầy đủ trên 8 lớp MVTec dev.

---

## 2. Những gì đã kiểm chứng và khớp

| Claim trong báo cáo | Giá trị báo cáo | Tính lại | Kết quả |
| :--- | :---: | :---: | :---: |
| Số bank v2 (5 bộ dữ liệu × 5 seed × 3 bậc) | 480/480 | 160 + 160 + 160 = 480 (32 lớp × 5 seed × 3 bậc) | Khớp |
| v2-B/14 VisA SmallPRO@5 | 81,98 ± 0,26 | 81,98 ± 0,26 | Khớp |
| v2-B/14 VisA I-AUROC | 96,89 ± 0,18 | 96,89 ± 0,19 (chênh do làm tròn) | Khớp |
| v2-B/14 MVTec SmallPRO@5 / I-AUROC | 85,06 ± 0,09 / 99,13 ± 0,10 | 85,06 ± 0,09 / 99,13 ± 0,10 | Khớp |
| v2-B/14 Kolektor / Magnetic SmallPRO@5 | 93,35 ± 0,33 / 54,79 ± 0,42 | 93,35 ± 0,33 / 54,79 ± 0,42 | Khớp |
| v2-B/14 BTAD SmallPRO@5 / PRO@30 | 53,16 ± 0,35 / 86,23 | 53,16 ± 0,35 / 86,23 | Khớp |
| v2-S/14 BTAD I-AUROC | 97,73 ± 0,05 | 97,73 ± 0,05 | Khớp |
| v2-Dual VisA / BTAD Pixel AP | 56,66 / 73,11 | 56,65 / 73,11 | Khớp |
| Thắng 12/12 lớp VisA trước Dinomaly-B/14, +7,52 pp, Holm p = 0,00293 | — | 12/12, +7,52, p = 0,00049, Holm₆ = 0,00293 | Khớp |
| Thắng 13/15 lớp MVTec trước Dinomaly-B/14 (+10,23) và 14/15 trước RAD (+6,30) | — | 13/15, Holm 0,00092 · 14/15, Holm 0,00305 | Khớp |
| v2-Dual Pixel AP VisA +9,46 pp trước Dinomaly-B/14, Holm p = 0,0205 | — | +9,46, Holm₆ = 0,0205 | Khớp |
| I-AUROC VisA chênh −0,48 pp với Dinomaly-B/14, Holm p = 0,798 | — | −0,48, Holm₆ = 0,798 | Khớp |
| BTAD: +9,11 pp trước Dinomaly-B/14 và +3,12 pp trước RAD (SmallPRO@5) | — | 53,16 − 44,05 = 9,11 · 53,16 − 50,04 = 3,12 | Khớp |
| PA 3b ROI-Zoom: SmallPRO@5 giảm −15,03 (VisA) và −13,80 (MVTec) | — | 81,84 → 66,81 · 84,91 → 71,11 | Khớp |
| PA 1: VisA +1,30 pp SmallPRO@5, +1,82 pp Pixel AP (số của giải đấu) | — | 80,55 → 81,84 · 46,32 → 48,15 | Khớp |
| Mask 512² VisA: v2-B/14 đạt 83,44 / 96,94 / 47,67 | — | 83,44 / 96,94 / 47,67 (4.549 vùng, 1.276 vùng nhỏ) | Khớp |
| RD4AD-200ep thua v2-B/14 từ 5,8 đến 29,4 pp SmallPRO@5; head ~270× bank v2-B/14 | — | 5,78 … 29,37 · 122,55 MiB / 0,4518 MiB = 271× | Khớp |
| Độ trễ forward FP16 và VRAM (20,5/24,2 ms · 37,9/38,4 · 66,0/66,5 · 107,4/248,3/423,6 MiB) | — | Khớp với `resource_profile_summary.csv` | Khớp |
| SHA-256 của `frozen_protocol.json` | `22f175f6…` | `22f175f6…` | Khớp |
| HAC 5 seed: 78,03 / 95,00 / 99,38, bank 655,49 KiB, VRAM 114,47 MiB, RAM 2.041,70 MiB | — | Khớp đến 2 chữ số thập phân | Khớp |
| Compact −11,09% bank và −14,24% VRAM; Mix-DINO −13,07%; Mix-All −28,79% | — | Khớp | Khớp |
| Search-50 held-out: +0,044 I-AUROC, +0,499 SmallPRO@5, CI 95% [−0,011; +0,108] và [+0,091; +0,871] | — | Khớp tuyệt đối (bootstrap seed 0) | Khớp |
| Số ảnh test: VisA 2.162, MVTec 1.725, Kolektor 1.004, Magnetic 582, BTAD 741 (loại 1 + 10 mask rỗng khỏi phần định vị) | — | Khớp | Khớp |

**Điểm mạnh nên giữ:**

- **Provenance tốt:**
  - mỗi lớp có SHA-256 của manifest, và **mọi mô hình trong cùng bộ dữ liệu dùng cùng một manifest test** (đã kiểm tra đủ 22, 36 và 19 mô hình);
  - bank được ghi SHA-256 và kích thước byte thật trên đĩa.
- **Đo phần cứng cẩn thận:** profile FP16 đồng chuẩn với 3 lượt đo, ghi riêng độ trễ forward và end-to-end.
- **Kiểm định đúng đơn vị:** bắt cặp theo lớp và có hiệu chỉnh đa so sánh.
- **Search-50 làm đúng cách:** tách tập chọn và tập giữ lại theo loại lỗi, có bootstrap. Đây là cách làm nên mở rộng ra các phần khác.
- **Có tự nêu giới hạn:** báo cáo 06, 07, 08 và 13 nói rõ việc dùng lại test MVTec để chọn cấu hình, và các báo cáo có nêu bất đối xứng độ phân giải.
- **Nhóm đã tạo sẵn bằng chứng:** tệp `small_region_area_audit.csv` có đủ số liệu để phát hiện vấn đề ở mục 3.1, chỉ là chưa rút ra kết luận từ nó.

---

## 3. Các vấn đề phát hiện (xếp theo mức độ)

### 3.1 [Cao] Trên VisA, "Small-AUPRO@0.05" chủ yếu đo các vùng mask rộng 1 pixel

**Bằng chứng** (`KET_QUA_CHAY/01_bang_tong_hop_chinh/small_region_area_audit.csv` và `visa_highres_mask_512.csv`):

| Lưới mask | Số vùng "nhỏ" (≤ Q25) | Vùng 1 px | Vùng ≤ 4 px | Số lớp có ngưỡng Q25 = 1 px |
| :--- | ---: | ---: | ---: | ---: |
| VisA 224² (lưới dùng cho mọi bảng chính) | 1.140 | **909 (79,7%)** | **1.099 (96,4%)** | **6/12** (candle, chewinggum, fryum, macaroni1, macaroni2, pipe_fryum) |
| VisA 512² (bản "kiểm toán mask gốc") | 1.276 | **731 (57,3%)** | **1.055 (82,7%)** | candle, macaroni1, macaroni2 có **100%** vùng nhỏ là 1 px |
| MVTec 224² (để so sánh) | 476 | 9 (1,9%) | 23 (4,8%) | 0/15 (trung vị Q25 = 141 px) |

Thêm hai chi tiết:

- Khi resize mask về 224² bằng nearest-neighbour, VisA **mất 1.305 trên 4.271 thành phần liên thông gốc (30,6%)**.
- Cùng lúc đó, phép resize **tách vụn** thành phần ở 147 ảnh, sinh thêm 584 mảnh không có trong mask gốc.

**Tác động:**

- Kết quả "thắng 12/12 lớp VisA" và "#1 SmallPRO@5 VisA" là trên một chỉ số mà phần lớn đối tượng là các chấm 1 pixel. Nhiều khả năng đó là nhiễu viền annotation hoặc mảnh vụn do resize, không phải "lỗi nhỏ" theo nghĩa công nghiệp.
- Phương pháp nào có heatmap độ phân giải cao hơn hoặc "loang" quanh lỗi lớn đều dễ phủ được các chấm này, nên chỉ số có lợi cho chính thiết kế 392+784 kèm blur của v2.
- Lập luận loại PA 3b ("lỗi 1 px không lộ đỉnh trên lưới thô 392 px") cho thấy nhóm có nhìn thấy hiện tượng, nhưng lại coi đó là lỗi thật.
- Trên MVTec, chỉ số này vẫn có ý nghĩa vì các vùng nhỏ thật sự có diện tích hàng chục đến hàng trăm pixel.

**Đề xuất:**

- Báo cáo thêm Small-AUPRO trên VisA với ngưỡng diện tích tối thiểu, ví dụ loại các vùng dưới 4 hoặc 16 px ở độ phân giải gốc. Hoặc làm sạch mask bằng phép mở hình thái trước khi lấy Q25.
- Kiểm tra xem các vùng 1 px có nằm sát lỗi lớn hay không (tức là mảnh vụn viền).
- Coi MVTec là benchmark chính cho claim "lỗi nhỏ".
- Nêu rõ thành phần vùng nhỏ của VisA ngay trong báo cáo.

### 3.2 [Cao] Lợi thế SmallPRO@5 đến từ độ phân giải; ở cùng độ phân giải, v2 thua trên chỉ số chủ lực của VisA

**Bằng chứng** (`ablation_summary.csv`; dòng `ours_*` là v1 seed 0, dòng v2 lấy từ `v1_vs_v2_5seed_comparison.csv`):

| Bộ dữ liệu | SubspaceAD-B/14 @392 | SubspaceAD-B/14 @392+784 | Ours v1 @392 | Ours v1 @392+784 | **v2-B/14 @392+784 (5 seed)** | Dinomaly-B/14 @392 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA SmallPRO@5 | 73,89 | **82,53** | 71,62 | 81,58 | 81,98 (seed 0: 82,20) | 74,46 |
| MVTec SmallPRO@5 | 77,85 | 83,80 | 79,78 | 85,22 | **85,06** | 74,84 |

Ba điểm rút ra từ bảng:

- Chỉ riêng việc chuyển SubspaceAD từ 392 lên 392+784 đã tăng **+8,64 pp trên VisA** và **+5,95 pp trên MVTec**.
- Ở cùng độ phân giải 392+784, **SubspaceAD-B/14 cao hơn v2-B/14 0,55 pp SmallPRO@5 trên VisA**. Đây chính là chỉ số chủ lực, trên bộ dữ liệu chủ lực.
- Ở 392 px, v1-B/14 (71,62) **thấp hơn** cả Dinomaly-B/14 (74,46) lẫn SubspaceAD-B/14 (73,89) trên VisA. Trên MVTec thì v1 vẫn hơn.

**Cách báo cáo đang trình bày:**

- README (05) viết "*still wins 7/8 metrics*" ở cùng độ phân giải. Câu này đúng, nhưng không nói chỉ số duy nhất bị thua là SmallPRO@5 VisA.
- Báo cáo 02 viết "*vượt SubspaceAD-B14 @ 392+784 trên MVTec lẫn I-AUROC/Pixel AP/PRO@30 VisA*", tức là liệt kê có chọn lọc.
- Biểu đồ Pareto (`assets/multiscale-pareto.png`) không vẽ điểm SubspaceAD-B/14 @392+784. Nếu vẽ, điểm này sẽ nằm **trên** v2-B/14.
- Các đối thủ huấn luyện (Dinomaly, INP-Former, RAD) chưa được chạy ở 784 px.

**Đề xuất:**

- Đổi claim chính thành: "*ở cùng độ phân giải, v2 giữ độ chính xác ngang SubspaceAD (VisA −0,55 pp, MVTec +1,26 pp SmallPRO@5) trong khi bank nhỏ hơn 6–8 lần và ViT được cắt còn 10 block*". Lưu ý con số ~3 MiB của SubspaceAD-B/14 @392+784 chỉ có trong README, không có trong CSV, nên cần bổ sung.
- Thêm SubspaceAD-B/14 @392+784 vào bảng chính và biểu đồ Pareto.
- Nếu muốn giữ claim SOTA, chạy ít nhất Dinomaly-B/14 ở độ phân giải tương đương.

### 3.3 [Cao] Chọn cấu hình trên test set, và vai trò dev/blind mâu thuẫn với giao thức khóa

**Bằng chứng:**

1. **`frozen_protocol.json` (khóa lúc 2026-11-30 08:45 UTC) chỉ khóa dòng Hybrid.** Danh sách `official_models` gồm HAC, mix-dino, cg-mix, mix-all, hybrid-compact-mid và compact__fine-context. **Không có mô hình Multiscale-Subspace nào.** Thế nhưng báo cáo 02 lại trích file này như "Giao thức khóa nguyên bản" cho cả dòng v2.
2. **Errata (`frozen_protocol_errata.json`) ghi rõ vai trò bộ dữ liệu:**
   - `development_datasets: [mvtec_ad, kolektor_sdd2]`;
   - `held_out_blind_dataset: [visa]`.

   Các báo cáo Multiscale (03, 04, 05) lại gọi **VisA + MVTec là dev** và **Kolektor, Magnetic, BTAD là "3 tập mù hoàn toàn"**. Như vậy Kolektor là tập dev của nhóm (dòng Hybrid và audit CNN đều chạy trên Kolektor), chứ không mù.
3. **"Tập phát triển" VisA và MVTec chính là test set chính thức.** Ví dụ lớp candle trong `tournament_per_category.csv` có 282 vùng, trong đó 93 vùng nhỏ, đúng bằng test set dùng ở bảng cuối. Báo cáo 06 và 07 cũng tự ghi "*Các cấu hình đã được so sánh và lựa chọn trên cùng test MVTec AD. Kết quả mang tính thăm dò.*" Vì vậy mọi con số SOTA trên VisA và MVTec mang **thiên lệch lạc quan do chọn trên test**.
4. **Magnetic Tile đã được dùng để chọn cấu hình** cho dòng Hybrid: báo cáo 12 so 26 cấu hình và chọn Mix-Fine là "cân bằng nhất". Ngoài ra, kết quả v1 trên Kolektor và Magnetic đã có trước giải đấu v2. Trong bảng giải đấu của báo cáo 03 và 04, dòng PA 2 còn trích "*Magnetic Tile +1,25 → +1,29 pp*", trong khi `tournament_summary.csv` chỉ có VisA và MVTec. Đó là số của lần chạy cuối, bị đưa vào bảng chọn phương án.

**Tác động:** với v2, chỉ **BTAD** là tập mù sạch. Kolektor và Magnetic chỉ nên gọi là "không dùng trong giải đấu v2", không phải "mù hoàn toàn".

**Đề xuất:**

- Viết lại vai trò bộ dữ liệu cho khớp với errata.
- Tạo một file khóa riêng cho dòng v2 (hash mã nguồn, cấu hình, thời điểm) và nêu rõ nó được khóa trước khi chạy BTAD.
- Gắn nhãn "dev, lạc quan" cho kết quả VisA và MVTec.
- Nếu còn thời gian, đánh giá thêm trên một tập hoàn toàn mới như MVTec AD 2, VisA-like hay Real-IAD.

### 3.4 [Cao] Cấu hình v2 cuối không nằm trong giải đấu; harness giải đấu lệch so với đánh giá cuối

**Bằng chứng** (`winner_selection.json`, `tournament_per_category.csv`):

- **Hai thành phần của v2 cuối không có trong bảng giải đấu:**
  - Bảng chỉ có biến thể 4 block `(5,6,7,8)`, không có biến thể 5 block `(5..9)`.
  - Biến thể thắng (`5_SYNERGY_full`) dùng `alpha` thích nghi theo SNR của từng lớp (0 đến 0,128, trung vị 0). v2 cuối lại dùng `alpha = 0,16` cố định.
- **Biến thể thắng làm nhiều lớp tệ đi so với v1:**
  - leather Pixel AP −7,13 pp;
  - carpet Pixel AP −4,74 pp;
  - pcb4 SmallPRO@5 −7,65 pp;
  - screw I-AUROC −2,85 pp.

  Báo cáo mô tả việc "giữ đủ 5 block" để sửa các lớp này, với kết quả "kiểm chứng 7 lớp". Tệp kiểm chứng 7 lớp không có trong gói. Trong bản v2 cuối, leather, carpet và pcb4 đã hồi phục (5 seed: leather +4,71, carpet +1,50, pcb4 +2,76 so với v1), nhưng **screw vẫn kém v1** (SmallPRO@5 −2,39, I-AUROC −1,08).
- **Số của harness giải đấu không khớp với số đánh giá cuối:**
  - VisA SmallPRO@5 của v1: 80,55 (giải đấu) so với 81,58 (seed 0 cuối);
  - MVTec SmallPRO@5 của v1: 84,97 so với 85,22;
  - VisA I-AUROC của v1: 95,87 so với 96,48;
  - pcb4 SmallPRO@5 của v1: 62,27 so với 56,03 (trung bình 5 seed).

  Mức cải thiện I-AUROC trên VisA là +1,27 pp trong giải đấu, nhưng chỉ còn **+0,38 pp** ở lần chạy 5 seed cuối. Đây là dấu hiệu "lời nguyền người thắng" (winner's curse).
- Các con số "+1,89 pp pcb4" và "+3,0 pp pcb2 Pixel AP" trong báo cáo không truy được về tệp nào trong gói.

**Tác động:** kiến trúc cuối được điều chỉnh sau khi nhìn hồi quy trên từng lớp của test set. Đây là một dạng rò rỉ, và nó làm yếu claim "được chọn bằng giải đấu có kiểm soát".

**Đề xuất:**

- Đưa tệp kiểm chứng 7 lớp vào gói.
- Ghi rõ giao thức của giải đấu: số ảnh build, có dùng cache hay không, chạy seed nào.
- Chạy cấu hình v2 cuối qua đúng harness của giải đấu.
- Mô tả quá trình chọn cấu hình đúng như đã diễn ra.

### 3.5 [Trung bình] v2 không cải thiện nhất quán so với v1; trên Kolektor, v2 kém hơn ở mọi bậc

Theo `v1_vs_v2_5seed_comparison.csv`:

| Bộ dữ liệu / bậc | Δ I-AUROC | Δ SmallPRO@5 | Δ Pixel AP |
| :--- | ---: | ---: | ---: |
| Kolektor S/14 | −0,42 | −0,21 | −1,12 |
| Kolektor B/14 | −0,10 | −0,15 | +0,04 |
| Kolektor Dual | −0,55 | **−1,23** | **−2,26** |
| MVTec B/14 | +0,14 | −0,04 | +1,05 |
| MVTec Dual | −0,01 | **−0,83** | +0,32 |
| Magnetic B/14 | +1,29 | +1,52 | +0,02 |

Thêm vài điểm:

- Trên MVTec, v2-B/14 có SmallPRO@5 thấp hơn v1 ở **7/15 lớp**.
- Bảng 2.1 của báo cáo 03 tô đậm các Δ dương của VisA, nhưng ở dòng Kolektor lại bỏ dấu Δ.
- Claim "v2-B/14 #1 SmallPRO@5 trên MVTec và Kolektor" không đúng nếu tính cả v1: v1 đạt 85,10 > 85,06 và 93,50 > 93,35.
- Bậc Dual so v1 **1 seed** với v2 **5 seed**, tức là không bắt cặp.
- **BTAD không có v1**, nên không thể quy chiến thắng trên BTAD cho các thay đổi của v2.

**Đề xuất:**

- Chạy v1 trên BTAD.
- Kiểm định bắt cặp theo lớp giữa v1 và v2.
- Báo cáo trung thực rằng v2 chủ yếu cải thiện I-AUROC và Pixel AP trên tập dev, còn SmallPRO@5 gần như không đổi.

### 3.6 [Trung bình] Các claim "#1" trên BTAD và Magnetic Tile không đủ cơ sở

**BTAD** chỉ có **3 lớp**, nên không thể làm kiểm định thống kê có ý nghĩa. Giá trị từng lớp lấy từ `btad_per_category.csv` (v2 là trung bình 5 seed, đối thủ là seed 0):

| SmallPRO@5 | Lớp 01 (39 vùng nhỏ) | Lớp 02 (127 vùng nhỏ) | Lớp 03 (10 vùng nhỏ) |
| :--- | ---: | ---: | ---: |
| v2-B/14 | **58,29** | 4,20 | 97,01 |
| RAD-DINOv3-B/16 | 49,14 | 3,55 | **97,45** |
| SubspaceAD-S/14-k48 | 31,94 | **13,67** | 94,53 |

- Thứ hạng macro gần như chỉ do **lớp 01** quyết định.
- Ở lớp 03, RAD hơn v2.
- Ở lớp 02, mọi mô hình đều đạt khoảng 3–14%, nghĩa là chỉ số gần như suy biến.
- Câu "**sweeps #1 on all 4 metrics**" thực ra gộp **3 mô hình khác nhau**: S/14 cho I-AUROC, B/14 cho SmallPRO@5 và PRO@30, Dual cho Pixel AP. Không có mô hình đơn lẻ nào đứng đầu cả 4 chỉ số.

**Magnetic Tile:** **không có đối thủ SOTA nào** được chạy (README để "—"). Vì vậy câu "đứng #1 SmallPRO@5 trên Magnetic Tile mù" ở báo cáo 02 chỉ là so với các mô hình Hybrid của chính nhóm.

### 3.7 [Trung bình] Thống kê: họ kiểm định không được nêu, ý nghĩa của seed bị hiểu sai, và kết quả bất lợi không được báo cáo

- **Họ Holm** gồm 6 đối thủ trong cùng một tổ hợp (mô hình, bộ dữ liệu, chỉ số). File có tổng cộng 288 kiểm định. Các kết quả SmallPRO@5 vẫn có ý nghĩa nếu mở rộng họ lên 24 (4 chỉ số × 6 đối thủ): p VisA nhỏ nhất là 0,00049 × 24 = 0,012. Nhưng báo cáo cần nêu rõ họ kiểm định.
- **Ý nghĩa của "± sd 5 seed":** manifest dữ liệu **giống hệt nhau qua cả 5 seed**, kể cả split build/calibration/test (kiểm tra qua `manifest_sha256`). Seed chỉ đổi phần ngẫu nhiên khi fit bank (`shared_forward_seeds`). Vì vậy độ lệch chuẩn ±0,1–0,4 **không** phản ánh biến thiên do dữ liệu. Ngoài ra, phép so sánh là trung bình 5 seed của nhóm với **1 lần chạy** của đối thủ.
- **Kết quả bất lợi có trong `multiscale-paired-stats.csv` nhưng không được nêu:**
  - MVTec Pixel AP: **RAD-DINOv3 hơn v2-B/14 6,55 pp**, v2 chỉ thắng 2/15 lớp, Holm p = 0,020. Kết quả có ý nghĩa thống kê, nhưng phần "Known failure modes" không nhắc đến.
  - VisA Pixel AP: v2-B/14 so với Dinomaly-B/14 và RAD chênh +0,58 và +0,10 pp, không có ý nghĩa (thắng 6/12 và 5/12 lớp).
  - MVTec I-AUROC: v2-B/14 thua Dinomaly-B/14, RAD và HAC (−0,24 đến −0,33 pp), dù không có ý nghĩa.

### 3.8 [Trung bình] Độ trễ: báo cáo chỉ nêu forward; ở đo đồng chuẩn, v2 chậm hơn v1

Theo `resource_profile_summary.csv`:

**End-to-end p50**, tính từ ảnh đến heatmap:

| Mô hình | p50 (ms) |
| :--- | ---: |
| v2-B/14 | **52,7–68,1** |
| v2-S/14 | 34,2–51,1 |
| Dinomaly-B/14 | 24,3–36,2 |
| SubspaceAD-B/14 | 13,8–25,8 |
| HAC | 20,7–34,2 |

Các bảng báo cáo chỉ dùng `fwd_p50`, nên chi phí thật của v2 bị đánh giá thấp. Họ v2 là họ chậm nhất end-to-end, chỉ sau Dual.

**Claim PA 3a "bù trọn chi phí thêm 5 block"** không đứng được khi đo đồng chuẩn FP16:

| Chỉ số | v1 | v2 | Thay đổi |
| :--- | ---: | ---: | ---: |
| S/14 forward, bottle (ms) | 17,3 | 20,5 | **+18%** |
| S/14 forward, candle (ms) | 17,9 | 24,2 | **+35%** |
| B/14 forward (ms) | 35,9–36,7 | 37,8–38,4 | |
| S/14 end-to-end, bottle (ms) | 45,6 | 51,0 | |

Con số "46,6 → 42,3 ms" mà báo cáo dùng đến từ một harness khác (`latency_bench.json`).

**Phạm vi đo hẹp:** profile chỉ chạy trên 4 lớp với 3 lượt. Với v2-S/14, nửa độ rộng khoảng tin cậy 95% là ±4–6 ms.

### 3.9 [Trung bình] Baseline có dấu hiệu lỗi hoặc thiếu thông tin huấn luyện

- **SuperSimpleNet trên `mvtec/screw` đạt I-AUROC 46,34%, thấp hơn mức ngẫu nhiên.** Gần như chắc chắn đây là lỗi cấu hình hoặc huấn luyện, chứ không phải "thất bại trên vật thể xoay tự do" như báo cáo 03 diễn giải. Ở `bottle`, I-AUROC 99,84% nhưng SmallPRO@5 chỉ 32,47%, cũng đáng nghi. Nên bỏ baseline này hoặc sửa trước khi dùng làm luận cứ.
- **Các JSON của đối thủ huấn luyện** (`trainable_sota/*/*.json`) **không ghi số iteration, epoch, learning rate hay batch size**, chỉ có `build_seconds`. Dinomaly-B/14 unified đạt I-AUROC 97,37% trên VisA, có vẻ thấp hơn số công bố trong bài gốc (nên đối chiếu lại). RD4AD trên VisA dùng 60 epoch, giới hạn 400 step. Cần một bảng ghi rõ ngân sách huấn luyện và so với số công bố.

### 3.10 [Trung bình] Khả năng tái lập

- **Gói không có mã nguồn.** Các tệp được nhắc đến nhưng vắng mặt gồm `multiscale_subspace.py`, `run_4options_tournament.py`, `benchmark_multiscale_subspace.py`, `common.py`, `metrics_ext.py`, `test_ms_subspace.py` và `eval_v2_visa_512.py`. Partner chỉ kiểm tra được tính nhất quán nội bộ.
- **3 link hỏng:**
  - `05_…README_EN.md` → `pyproject.toml`;
  - `06_PATCHCORE_HYBRID_README.md` → `../multiscale-subspace-public/README.md`;
  - `14_PHU_LUC_CAU_HINH.md` → `…/mahalanobis-patchcore/configs/…yaml`.
- **Lệnh tái lập** trong 06 dùng đường dẫn tương đối tới các repo ngoài như `../cg-mix-experiment/.venv` và `../../PatchCore/data`.

### 3.11 [Thấp] Các sai lệch số phụ

| Vị trí | Báo cáo ghi | Thực tế trong dữ liệu |
| :--- | :--- | :--- |
| 05 (README): "*RAD-DINOv3 (+3,12 pp SP5 with ~14,000× smaller banks)*" | Gộp hai con số vào một câu | 14.000× là bank của **S/14** (13.993×). Mức +3,12 pp là của **B/14**, mà bank B/14 chỉ nhỏ hơn **4.907×**. S/14 lại **thua** RAD về SmallPRO@5 (48,88 so với 50,04). |
| 03, 04, 05, 06: dải bank mỗi lớp | S/14 130,7–173,7 (hoặc 131–174, hoặc 128–174); B/14 363,8–468,2 (hoặc 364/365–468); Dual 488,8–595,2 | Min thật sự (ở MVTec): S/14 **128,3**, B/14 **356,0**, Dual **481,2** KiB. Max đúng. Cận dưới có vẻ là min của trung bình theo bộ dữ liệu, không phải min theo bank. |
| 01, 02: "0 NaN toàn hệ thống" | — | Các file macro có 110, 316 và 100 ô trống (cột `*_ms_mean` của mô hình 1 seed, cột `pixel_ap` của baseline cũ). Ô trống này có lý do cấu trúc, nhưng nên nói "0 NaN trong các chỉ số đã tính". |
| 03, 05: "fitting ~0,5–1,5 s/lớp" | — | Đúng cho S/14 và B/14 (trung vị 0,51 và 1,11 s). Dual có trung vị **2,26 s**, tối đa 4,13 s. Thời gian này **không gồm** bước trích đặc trưng (forward được dùng chung). |
| 02: Deploy RAD trên BTAD | 6.789 MiB | 6.790,6 MiB |
| Gói v2-Dual | "sub-megabyte" | Đúng, nhưng 481–595 KiB vượt mốc 512 KiB, nếu so với ngân sách của protocol repo. |

### 3.12 [Thấp] Giấy phép và nguồn dữ liệu

`THIRD_PARTY_NOTICES.md` chỉ nêu DINOv2-S/14, WRN và MVTec AD. Cần rà soát và bổ sung:

- giấy phép riêng của **DINOv3**, được dùng trong v2-Dual và có điều khoản khác MIT;
- `vit_base_patch14_reg4_dinov2` và `vit_small_…_reg4`;
- giấy phép của VisA, BTAD, KolektorSDD2 và Magnetic Tile;
- điều kiện phi thương mại khi phát hành bank fit từ MVTec hoặc Kolektor dưới gói MIT.

### 3.13 [Thấp] Trình bày chưa nhất quán giữa các báo cáo

- **Độ trễ HAC xuất hiện với 4 giá trị:** 11,2 ms (forward FP16, báo cáo 02), 51,12 ms (p50, bảng 07), 113,11 ms (end-to-end, báo cáo 09) và 147,37 ms (báo cáo 10). VRAM cũng có hai giá trị là 99,0 và 114,47 MiB. Các con số này đến từ các harness khác nhau. Nên có một bảng định nghĩa thống nhất.
- **Cột "Phạm vi đo"** trong bảng 07 ghi "(3 lớp)" cho phạm vi profile, trong khi chất lượng được tính trên 15 lớp. Ví dụ dòng 74 (3 lớp) và dòng 198 (15 lớp) có chỉ số chất lượng giống hệt nhau. Cách ghi này dễ gây hiểu nhầm.
- **Báo cáo 06** gọi BTAD là "tập mù" nhưng link sang gói public không tồn tại trong bản đóng gói.

---

## 4. Đề xuất hành động trước khi công bố (theo thứ tự ưu tiên)

1. **Định nghĩa lại Small-AUPRO trên VisA** (mục 3.1): lọc vùng 1–4 px hoặc làm sạch mask, rồi báo cáo lại toàn bộ bảng VisA. Nếu thứ hạng thay đổi, cập nhật claim.
2. **Đưa so sánh cùng độ phân giải lên bảng chính và biểu đồ Pareto** (mục 3.2). Đổi claim từ "SOTA" sang "nén bank 6–8× mà vẫn ngang độ chính xác".
3. **Sửa vai trò bộ dữ liệu cho khớp với `frozen_protocol_errata.json`** (mục 3.3). Gắn nhãn "dev, lạc quan" cho VisA và MVTec. Chỉ gọi BTAD là tập mù sạch.
4. **Bổ sung bằng chứng cho quá trình chọn v2** (mục 3.4): tệp kiểm chứng 7 lớp, giao thức giải đấu, và kết quả của cấu hình cuối trên cùng harness.
5. **Chạy v1 trên BTAD và kiểm định bắt cặp v1 với v2** (mục 3.5). Viết lại các câu "#1" có tính đến v1.
6. **Bỏ hoặc sửa claim "sweep #1" trên BTAD và claim "#1" trên Magnetic Tile** (mục 3.6). Thêm bảng từng lớp của BTAD.
7. **Nêu họ Holm, ý nghĩa của seed, và các kết quả bất lợi** như Pixel AP MVTec so với RAD (mục 3.7).
8. **Thêm cột độ trễ end-to-end** và sửa claim PA 3a (mục 3.8).
9. **Sửa hoặc loại baseline SuperSimpleNet**, và ghi ngân sách huấn luyện của mọi đối thủ (mục 3.9).
10. **Đóng gói mã nguồn**, hoặc ít nhất là commit hash của các repo ngoài, và sửa link hỏng (mục 3.10).
11. **Sửa các sai lệch số phụ ở mục 3.11** và rà soát giấy phép ở mục 3.12.

---

## 5. Nhận xét theo từng báo cáo

| Báo cáo | Số liệu | Vấn đề chính cần sửa |
| :--- | :---: | :--- |
| 00 Mục lục | Đúng | — |
| 01 Kiểm toán công bố SOTA | Khớp | Claim "#1" và "flagship" trên BTAD (3.6). Thiếu kết quả ở cùng độ phân giải (3.2). "0 NaN" (3.11). |
| 02 So sánh SOTA | Khớp | Trích giao thức khóa của dòng Hybrid cho dòng v2 (3.3). "#1" trên Kolektor và Magnetic (3.5, 3.6). Liệt kê chọn lọc phần cùng độ phân giải (3.2). Chỉ nêu độ trễ forward (3.8). |
| 03 Multiscale v2 chi tiết | Khớp | Bảng giải đấu trộn số của lần chạy cuối, có cả Magnetic (3.3). Cấu hình cuối không có trong giải đấu (3.4). Δ của Kolektor không được ghi dấu (3.5). Diễn giải sai về SuperSimpleNet (3.9). |
| 04 Báo cáo public (VI) | Khớp | Giống 03. Thêm "*#1 tuyệt đối trên cả 4 thước đo ở BTAD*" (3.6). |
| 05 README public (EN) | Khớp | Câu "14.000×" (3.11). "7/8 metrics" không nói chỉ số bị thua (3.2). Link `pyproject.toml` hỏng. |
| 06 README Hybrid | Khớp | Đã tự nêu việc chọn cấu hình trên test MVTec, tốt. Link gói public hỏng. |
| 07 Báo cáo tổng hợp Hybrid (271 cấu hình) | Khớp toàn bộ | Đã tự nêu "xếp hạng mang tính thăm dò". Cột phạm vi đo "(3 lớp)" dễ gây nhầm (3.13). |
| 08 Đối chứng Hybrid | Không có số mới | — |
| 09 Compact | Khớp | Độ trễ khác với các báo cáo khác (3.13). |
| 10 Ensemble | Khớp | Đã ghi rõ chỉ 1 seed và mang tính thăm dò. |
| 11 Tối ưu thực thi | Khớp | — |
| 12 Magnetic transfer | Khớp | Cho thấy Magnetic đã được dùng để chọn cấu hình, nên không mù với dòng Hybrid (3.3). |
| 13 Search-50 | Khớp tuyệt đối, kể cả bootstrap | Cách làm tốt nhất trong gói (tách tập chọn và tập giữ lại). Đã nêu khoảng tin cậy I-AUROC chứa 0. |
| 14 Phụ lục cấu hình | Không kiểm chi tiết | 1 link hỏng. |

---

## Phụ lục A. Số liệu tính lại (trích)

**A.1. Trung bình 5 seed tính từ `metrics.json`** (định dạng `mean ± sd`, đơn vị %):

| Lượt chạy | I-AUROC | SmallPRO@5 | PRO@30 | Pixel AP | Bank min–max (KiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v2-B/14 VisA | 96,89 ± 0,19 | 81,98 ± 0,26 | 96,88 ± 0,05 | 47,78 ± 0,27 | 434,0–463,3 |
| v2-B/14 MVTec | 99,13 ± 0,10 | 85,06 ± 0,09 | 95,45 ± 0,02 | 66,81 ± 0,09 | 356,0–464,3 |
| v2-B/14 BTAD | 97,53 ± 0,07 | 53,16 ± 0,35 | 86,23 ± 0,08 | 72,88 ± 0,24 | 451,2–468,2 |
| v2-B/14 Kolektor | 96,84 ± 0,16 | 93,35 ± 0,33 | 98,98 ± 0,03 | 71,85 ± 0,40 | 386,5–389,8 |
| v2-B/14 Magnetic | 89,21 ± 1,15 | 54,79 ± 0,42 | 84,66 ± 0,15 | 33,62 ± 0,41 | 363,3–365,0 |
| v2-S/14 VisA | 95,77 ± 0,17 | 79,68 ± 0,15 | 96,05 ± 0,03 | 43,58 ± 0,24 | 140,1–164,9 |
| v2-S/14 MVTec | 98,39 ± 0,16 | 82,46 ± 0,17 | 94,88 ± 0,03 | 65,69 ± 0,05 | 128,3–171,5 |
| v2-S/14 BTAD | 97,73 ± 0,05 | 48,88 ± 0,22 | 85,63 ± 0,15 | 71,07 ± 0,06 | 148,4–173,7 |
| v2-Dual VisA | 97,24 ± 0,18 | 80,83 ± 0,33 | 96,88 ± 0,04 | 56,65 ± 0,28 | 560,5–589,8 |
| v2-Dual MVTec | 99,21 ± 0,09 | 80,90 ± 0,21 | 95,32 ± 0,05 | 72,82 ± 0,22 | 481,2–591,0 |
| v2-Dual BTAD | 97,38 ± 0,09 | 51,94 ± 0,50 | 82,47 ± 0,42 | 73,11 ± 1,58 | 577,1–595,2 |

**A.2. Wilcoxon chính xác (tự cài đặt lại).** Với SmallPRO@5 và Pixel AP, kết quả khớp `multiscale-paired-stats.csv` đến 5 chữ số. Với I-AUROC trên MVTec, p-value lệch nhẹ (ví dụ 1,000 so với 0,959) do cách xử lý các cặp hòa ở mức 100%. Kết luận không đổi.

**A.3. Tỉ lệ bank so với RAD-DINOv3 trên BTAD:**
- RAD có bank trung bình 2.262.108 KiB mỗi lớp.
- So với v2-S/14 (161,7 KiB): **13.993×**.
- So với v2-B/14 (461,0 KiB): **4.907×**.

## Phụ lục B. Cách partner tự kiểm tra nhanh hai phát hiện quan trọng nhất

Chạy từ thư mục cha chứa `KET_QUA_CHAY/`. Chỉ cần `pandas`.

```python
import pandas as pd

K = "KET_QUA_CHAY/01_bang_tong_hop_chinh"

# Phát hiện 3.1: thành phần "vùng nhỏ"
a = pd.read_csv(f"{K}/small_region_area_audit.csv")
for ds, g in a.groupby("dataset"):
    n = g.small_regions_224.sum()
    print(ds, "small =", n,
          "| 1px =", f"{g.count_1px_224.sum() / n:.1%}",
          "| <=4px =", f"{g.count_le4px_224.sum() / n:.1%}")
v = pd.read_csv(f"{K}/visa_highres_mask_512.csv").drop_duplicates("category")
print("VisA 512: 1px =", f"{v.px1_512.sum() / v.small_regions_512.sum():.1%}")

# Phát hiện 3.2: so sánh cùng độ phân giải
ab = pd.read_csv(f"{K}/ablation_summary.csv")
print(ab[["dataset", "variant", "resolution", "small_aupro_05_pct",
          "pixel_ap_pct", "image_auroc_pct"]].round(2).to_string(index=False))
cmp = pd.read_csv(f"{K}/v1_vs_v2_5seed_comparison.csv")
print(cmp[(cmp.tier == "b14") & (cmp.version == "v2")][
    ["dataset", "small_aupro_05_mean", "pixel_ap_mean", "image_auroc_mean"]])
```

Các kiểm tra còn lại theo cùng một cách:

1. Đọc mọi `metrics.json` dưới `03_multiscale_va_hybrid_chi_tiet/multiscale-subspace*/seed*/*/`.
2. Lấy trung bình theo lớp cho từng seed.
3. Lấy trung bình và độ lệch chuẩn qua các seed.
4. So với `v1_vs_v2_5seed_comparison.csv` và với các bảng trong báo cáo.
