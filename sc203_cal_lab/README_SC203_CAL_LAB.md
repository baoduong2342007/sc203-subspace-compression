# `sc203_cal_lab` — Hướng 1: Compact Shrinkage-Reanchored Conditional Calibration

Thư mục thí nghiệm độc lập kiểm chứng **Hướng 1** trên chuẩn Dev của SC203 (**15 MVTec AD + 12 VisA = 27 lớp**), giữ nguyên 100% `sc203_bplus/` và `LUOT_CHAY_4/`, tuyệt đối không chạm vào Blind Holdout (`MPDD, MVTec LOCO AD, MVTec AD 2`).

## Cách chạy trên Google Colab (GPU L4)
1. Upload file `SC203_Cal_Lab.ipynb` lên Google Colab, chọn **Runtime → Change runtime type → L4 GPU**.
2. Chạy **Cell 0**: khi được hỏi, upload `sc203_cal_lab_bundle.zip` (~120–200 KiB). Cell 0 tự động chạy `pytest` và tải/giải nén cả **MVTec AD** và **VisA**.
3. Chạy lần lượt theo 4 tầng:
   - **Cell 1 (Tier 0):** Xác nhận parity `SC203 B+`, đồng nhất `K=1` & `η=0`, và cáp `≤ 256 KiB`.
   - **Cell 2 (Tier 1 — Canary-8):** 3-Way Budget Displacement `256 KiB` + Bậc thang `A0 → A5` + `Shift-Only` trên `pcb2, pcb4, macaroni2, candle` + `carpet, tile, screw, hazelnut`.
   - **Cell 3 (Tier 2 — Full Dev-27):** Đánh giá chính thức 27 lớp (checkpoint từng lớp lên Drive), báo cáo 19 lớp Non-Canary, ngưỡng **R4**, profiling **R6**, và phán quyết **Promotion Gate**.
   - **Cell 4–8 (Tier 3 độc lập):** Chạy rời từng cell (`A2` sweeps, `A3` codec/budget, `R1/R2` seeds & scarcity, `R3` DINOv2-S/14, `R5` 10k bootstrap offline) theo quota GPU.

## Chạy Unit Test trên máy local
```powershell
python -m pytest -v sc203_cal_lab/tests/test_sc203_cal_lab.py
```

## Đóng gói lại Bundle sau khi sửa code
```powershell
python sc203_cal_lab/build_cal_bundle.py
```
