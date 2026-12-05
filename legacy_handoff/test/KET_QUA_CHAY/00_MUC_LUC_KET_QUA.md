# Mục lục Kết quả Chạy (`KET_QUA_CHAY`)

Thư mục này là **bản sao (copy)** toàn bộ tệp kết quả số liệu (`.csv`, `.json`, `.png`, `.log`), đã loại trừ các tệp nhị phân lớn / cache (`.pt`, `.npz`, `.faiss`, `.zip`, `.pkl`, `.npy`, `.bin`, `cache/`).

## Cấu trúc 4 thư mục con

1. **[01_bang_tong_hop_chinh/](01_bang_tong_hop_chinh/)** (30 tệp): Bản sao phẳng tất cả các bảng tổng hợp chính để mở nhanh ngay lập tức:
   - SOTA 5 bộ dữ liệu: `mvtec_macro_summary.csv`, `mvtec_per_category.csv`, `visa_macro_summary.csv`, `visa_per_category.csv`, `btad_macro_summary.csv`, `btad_per_category.csv`, `kolektor_summary.csv`
   - Giải đấu 4 PA & `v1 -> v2`: `v1_vs_v2_5seed_comparison.csv`, `tournament_summary.csv`, `winner_selection.json`, `latency_bench.json`
   - Ablation, `512x512` & CNN Audit: `ablation_summary.csv`, `ablation_per_category.csv`, `visa_highres_mask_512.csv`, `full_budget_cnn_audit.csv`, `multiscale-paired-stats.csv`, `multiscale-summary-all.json`
   - Profiling phần cứng FP16 & giao thức khóa: `resource_profile_summary.csv`, `frozen_protocol.json`, `frozen_protocol_errata.json`, `multiscale-pareto.png`, `multiscale-localization.png`
2. **[02_sota_competitors_chi_tiet/](02_sota_competitors_chi_tiet/)** (723 tệp): Giữ nguyên cây thư mục từ `sota-competitors-benchmark/outputs/` (`training_free_sota`, `trainable_sota`, `multiseed_hybrids`, `profiles`, v.v.).
3. **[03_multiscale_va_hybrid_chi_tiet/](03_multiscale_va_hybrid_chi_tiet/)** (1398 tệp): Giữ nguyên cây thư mục từ `patchcore-hybrid-agreement/outputs/`, gồm toàn bộ `480` tệp `metrics.json`, `leaderboard.csv`, `by-category.csv`, `by-seed.csv` của `v2`, `v1`, `v2-tournament` và `multiscale-ablations`.
4. **[04_hybrid_reports_results/](04_hybrid_reports_results/)** (23 tệp): Bản sao các bảng CSV/JSON/PNG từ `patchcore-hybrid-agreement/reports/results/`.
