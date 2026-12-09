# === CELL 9 (STAGE 8 — BASELINE PACKAGE, NVIDIA L4 hoặc Tesla T4): Baseline cùng đặc trưng cho SC203 (Dev-27) ===
# Strictly additive: chỉ ghi vào DRIVE_OUT/11_baseline_package_v1/raw_csv/stage8_baselines/      (L4)
#                                                               .../raw_csv/stage8_baselines_t4/   (T4, tách riêng)
# Không sửa file lõi trong stage4_lock_manifest.json, không đụng 01_reports..09_stage7_v3_optim.
# Ước tính (chưa đo): L4 ~1.5 h B/14 + ~0.4 h S/14; T4 chậm hơn ~2–3× (~4–5 h tổng). Checkpoint theo
# từng lớp: nếu Colab ngắt phiên, chạy lại cell này là đi tiếp từ lớp chưa xong.
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

# Điền SHA-256 in ra bởi `py sc203_bplus/build_colab_bundle.py` (bundle v9 có runner Stage 8)
EXPECTED_BUNDLE_SHA256 = "2b283079ffb6404e7099edbca7ee315312ec573f5693093b8beff78a1d420e4f"
BUNDLE_NAME_ON_DRIVE = "sc203_colab_bundle_v9_stage8.zip"

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
WORK_DIR = Path(f"/content/work_{EXPECTED_BUNDLE_SHA256[:12]}")
DATASETS_DIR = Path("/content/datasets")
BUNDLE_DIR = DRIVE_OUT / "06_code_bundles"
ALLOWED_GPU_TIERS = ("L4", "T4")   # T4 kết quả được tách sang stage8_baselines_t4 (quy ước như Stage 7)

RUN_TESTS_FIRST = True
RUN_B14 = True        # A1–A8 + A0+ (bắt buộc)
RUN_S14 = True        # A9 DINOv2-S/14 (bắt buộc trong bản 2 giờ)
BOOTSTRAP = 10_000


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


if not DRIVE_OUT.is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)
assert DRIVE_OUT.is_dir(), f"Thiếu thư mục Drive: {DRIVE_OUT}"
assert EXPECTED_BUNDLE_SHA256 != "__FILL_AFTER_BUILD__", "Hãy điền EXPECTED_BUNDLE_SHA256 của bundle v9!"

# 1) Khóa Stage 4 trước khi chạy
lock_candidates = sorted({p.resolve() for p in DRIVE_OUT.rglob("stage4_lock_manifest.json")})
assert lock_candidates, "Không tìm thấy stage4_lock_manifest.json trên Drive"
lock_hashes = {_sha256(p) for p in lock_candidates}
assert len(lock_hashes) == 1, f"Nhiều bản stage4_lock_manifest.json khác SHA-256: {lock_candidates}"
lock_manifest_path = lock_candidates[0]
lock_sha_before = _sha256(lock_manifest_path)
print(f"[LOCK BEFORE] {lock_manifest_path} SHA-256={lock_sha_before}", flush=True)

# 2) Bundle v9 (code lõi + Stage 7 + Stage 8 + baselines) — xác minh SHA-256
bundle_zip = None
for cand in (Path("/content") / BUNDLE_NAME_ON_DRIVE, Path("/content/sc203_colab_bundle.zip"), BUNDLE_DIR / BUNDLE_NAME_ON_DRIVE):
    if cand.is_file() and _sha256(cand) == EXPECTED_BUNDLE_SHA256:
        bundle_zip = cand
        break
if bundle_zip is None:
    from google.colab import files

    print(f"Upload sc203_colab_bundle.zip (SHA-256={EXPECTED_BUNDLE_SHA256}):", flush=True)
    for fname in files.upload():
        cand = Path("/content") / fname
        if _sha256(cand) == EXPECTED_BUNDLE_SHA256:
            bundle_zip = cand
            break
assert bundle_zip is not None, "Chưa có bundle khớp SHA-256!"
drive_bundle = BUNDLE_DIR / BUNDLE_NAME_ON_DRIVE
if not drive_bundle.is_file():
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_zip, drive_bundle)
assert _sha256(drive_bundle) == EXPECTED_BUNDLE_SHA256, f"Từ chối: {drive_bundle} khác SHA-256"
print(f"[BUNDLE VERIFIED] {drive_bundle}", flush=True)

missing = [p for p in ("timm", "huggingface_hub", "zstandard") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

shutil.rmtree(WORK_DIR, ignore_errors=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
with ZipFile(bundle_zip) as zf:
    root = WORK_DIR.resolve()
    for info in zf.infolist():
        if not (root / info.filename).resolve().is_relative_to(root):
            raise ValueError(f"Unsafe zip member: {info.filename}")
    zf.extractall(WORK_DIR)

for mod in [m for m in list(sys.modules) if m == "sc203_bplus" or m.startswith("sc203_bplus.")]:
    del sys.modules[mod]
sys.path = [p for p in sys.path if not str(p).startswith("/content/work")]
sys.path.insert(0, str(WORK_DIR))
env = dict(os.environ, PYTHONPATH=str(WORK_DIR), SC203_STAGE4_LOCK_MANIFEST=str(lock_manifest_path))

from sc203_bplus.datasets_extra import ensure_dataset
from sc203_bplus.runners.stage7_v3_optim import get_runtime_fingerprint, verify_stage4_core_hashes
from sc203_bplus.runners.stage8_baselines import stage8_out_dirname

rt_fp = get_runtime_fingerprint()
# Không dùng enforce_supported_runtime của Stage 7 (repo đã dọn thành chỉ-L4); Stage 8 chấp nhận L4 hoặc T4
assert rt_fp["gpu_tier"] in ALLOWED_GPU_TIERS, (
    f"GPU {rt_fp['gpu_name']} ({rt_fp['gpu_tier']}) không được hỗ trợ — Runtime → Change runtime type → L4 hoặc T4"
)
OUT_DIR = DRIVE_OUT / "11_baseline_package_v1" / "raw_csv" / stage8_out_dirname(rt_fp["gpu_tier"])
if rt_fp["gpu_tier"] != "L4":
    print(f"[CROSS-GPU] Đang chạy trên {rt_fp['gpu_tier']}: kết quả ghi riêng vào {OUT_DIR.name}/ và runner tự chấm lại "
          "FP16 full + S2 @64k/full để đo độ lệch so với số L4 đã công bố (stage8_reference_rows.csv).", flush=True)
core_ver = verify_stage4_core_hashes(lock_manifest_path)
print(f"[RUNTIME OK] {rt_fp['gpu_name']} ({rt_fp['gpu_tier']}) -> {OUT_DIR} | core files {core_ver['n_core_files_verified']}/12 khớp", flush=True)

# 3) Unit tests (Stage 8 smoke + Stage 7) trước khi dùng GPU
if RUN_TESTS_FIRST:
    subprocess.run([sys.executable, "-m", "pytest", "-q", "sc203_bplus/tests/test_stage8_baselines.py",
                    "sc203_bplus/tests/test_stage7_v3_optim.py"], cwd=str(WORK_DIR), env=env, check=True)

# 4) Dataset Dev-27 trên SSD cục bộ
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
for ds in ("mvtec_ad", "visa"):
    if not (DATASETS_DIR / ds / ".EXTRACTED_OK").is_file():
        ensure_dataset(ds, DATASETS_DIR, delete_archive=True)


def _run_stage8(arch: str) -> None:
    cmd = [sys.executable, "-u", "-m", "sc203_bplus.runners.stage8_baselines", "--arch", arch,
           "--drive-out", str(DRIVE_OUT), "--datasets-dir", str(DATASETS_DIR),
           "--manifests-dir", str(WORK_DIR / "manifests"), "--bootstrap", str(BOOTSTRAP)]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(WORK_DIR), env=env, check=True)


# 5) Pass B/14 (A0+, A1–A8, bootstrap ghép cặp) rồi pass S/14 (A9)
if RUN_B14:
    _run_stage8("b14")
if RUN_S14:
    _run_stage8("s14")

# 6) Hậu kiểm: khóa Stage 4 & 12 file lõi nguyên vẹn
assert _sha256(lock_manifest_path) == lock_sha_before, "CẢNH BÁO: stage4_lock_manifest.json đã bị thay đổi!"
verify_stage4_core_hashes(lock_manifest_path)
print(f"\n[VERIFY OK] Kết quả Stage 8 ở {OUT_DIR}", flush=True)
for p in sorted(OUT_DIR.glob("*.csv")) + sorted(OUT_DIR.glob("*.json")):
    print(f"  {p.name}  {p.stat().st_size / 1024:.1f} KiB  SHA-256={_sha256(p)[:16]}...", flush=True)
print(f"Bước tiếp: tải thư mục {OUT_DIR.name}/ về repo (sc203_bplus/results/baseline_package_v1/raw_csv/) "
      "rồi chạy `py sc203_bplus/baselines/tier0_tables_figs.py` — script tự nhận thư mục L4 hoặc _t4 và báo độ lệch GPU.", flush=True)
