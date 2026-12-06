# === CELL 7 (TÙY CHỌN — STAGE 6): Phân tích Hình học SC203 v3, Spectral Leakage & Phân bổ 2 Scale (Dev-27) ===
# Tận dụng 100% /content/datasets/{mvtec_ad,visa} & /content/work đang mở trên Colab!
# KHÔNG sửa file lõi đã khóa, KHÔNG chạm Stage 4 Blind, lưu riêng vào DRIVE_OUT/stage6_v3_geometry/.
# Lưu ý bố cục Drive (06/12/2026): Thư mục Drive `SC203_FINAL_MODEL` đã được sắp xếp lại thành
# `01_reports`..`08_backups_and_legacy`. Nếu chạy lại Cell 7 về sau, hãy trỏ `DRIVE_OUT` tới
# một thư mục staging phẳng có `stage1_h4_codecs.csv` (từ `03_results/stage1_dev_h1_h2_h4/`)
# và `stage4_lock_manifest.json` (từ `03_results/stage4_blind_eval/`), rồi đồng bộ đầu ra sang `04_stage6_v3_geometry/`.
from hashlib import sha256
from pathlib import Path
import os, shutil, subprocess, sys

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
WORK_DIR = Path("/content/work")
DATASETS_DIR = Path("/content/datasets")
S6_DIR = DRIVE_OUT / "stage6_v3_geometry"
S6_DIR.mkdir(parents=True, exist_ok=True)

assert DRIVE_OUT.is_dir() and (WORK_DIR / "sc203_bplus").is_dir(), "Hãy đảm bảo Cell 1 & Cell 2 đã chạy trong phiên này!"
assert (DATASETS_DIR / "mvtec_ad").is_dir() and (DATASETS_DIR / "visa").is_dir(), "Thiếu dataset trên /content/datasets (chạy lại Cell 2)."

lock_path = DRIVE_OUT / "stage4_lock_manifest.json"
lock_sha_before = sha256(lock_path.read_bytes()).hexdigest()

# 1) Nạp đúng 1 file runner stage6_v3_geometry_ablation.py (~30 KiB) — tự tìm hoặc hỏi upload 1 lần
dst_runner = WORK_DIR / "sc203_bplus" / "runners" / "stage6_v3_geometry_ablation.py"
drive_copy = S6_DIR / "stage6_v3_geometry_ablation.py"
candidates = [
    Path("/content/stage6_v3_geometry_ablation.py"),
    drive_copy,
    DRIVE_OUT / "stage6_v3_geometry_ablation.py",
    dst_runner,
]
src_runner = next((p for p in candidates if p.is_file()), None)
if src_runner is None:
    from google.colab import files
    print("Upload file sc203_bplus/runners/stage6_v3_geometry_ablation.py (~30 KiB) từ máy:")
    uploaded = files.upload()
    for fname in uploaded:
        if fname.endswith("stage6_v3_geometry_ablation.py"):
            src_runner = Path("/content") / fname
            break
assert src_runner is not None and src_runner.is_file(), "Chưa có file stage6_v3_geometry_ablation.py!"

if src_runner.resolve() != dst_runner.resolve():
    shutil.copy2(src_runner, dst_runner)
if src_runner.resolve() != drive_copy.resolve():
    shutil.copy2(src_runner, drive_copy)
print(f"[OK] Installed Stage 6 runner: {dst_runner} (SHA-256={sha256(dst_runner.read_bytes()).hexdigest()[:12]}...)")

# 2) Chạy Stage 6 trên đủ 27 lớp Dev (15 MVTec AD + 12 VisA), checkpoint atomic từng lớp lên Drive
env = dict(os.environ)
env["PYTHONPATH"] = str(WORK_DIR)
subprocess.run(
    [
        sys.executable, "-u", "-m", "sc203_bplus.runners.stage6_v3_geometry_ablation",
        "--drive-out", str(DRIVE_OUT),
        "--datasets-dir", str(DATASETS_DIR),
        "--manifests-dir", str(WORK_DIR / "manifests"),
        "--bootstrap", "10000",
    ],
    cwd=str(WORK_DIR),
    env=env,
    check=True,
)

# 3) Kiểm toán khóa Stage 4 còn nguyên vẹn 100%
lock_sha_after = sha256(lock_path.read_bytes()).hexdigest()
assert lock_sha_after == lock_sha_before, "CẢNH BÁO: stage4_lock_manifest.json đã bị thay đổi!"
print(f"[VERIFY OK] stage4_lock_manifest.json nguyên vẹn 100% (SHA-256={lock_sha_after[:16]}...)")
print("[OUTPUTS] Các file đã xuất trong stage6_v3_geometry/:")
for p in sorted(S6_DIR.iterdir()):
    if p.is_file():
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KiB)")
