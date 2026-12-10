# === CELL 12 (STAGE 9 — S3 / DPLO DIRECT POST-QR LEAKAGE OPTIMIZATION, NVIDIA L4 GPU) ===
# Strictly additive: chỉ ghi vào DRIVE_OUT/12_stage9_dplo/
# Không chạm vào 12 file lõi Stage 4 hay bất kỳ checkpoint/kết quả nào của Stage 0..8C!
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = "e9decd210d0d856aecca4276cd310a5eb95926c1c4ec4a27b8807e67232eb63a"
EXPECTED_RUNNER_SHA256 = "6e3c20d4381c31f6ae5bf05d444f5ac47ffe321cb8ae5a3891b8c65eb2c0be1c"

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
BUNDLE_DIR = DRIVE_OUT / "06_code_bundles"
BUNDLE_NAME = "sc203_colab_bundle_stage9_v2.zip"
WORK_DIR = Path(f"/content/work_s9_{EXPECTED_BUNDLE_SHA256[:12]}")
DATASETS_DIR = Path("/content/datasets")

# === TOGGLES (Chạy tuần tự từng lượt để kiểm soát cổng trước khi mở giai đoạn tiếp theo!) ===
RUN_UNIT_TESTS_AND_9A = True      # 15 unit tests Stage 9 + Stage 9A verify toán học (~25s CPU)
RUN_STAGE9_0_CEILING = True       # Lượt 1: Đo headroom minor_fp32_same_rank @16k/32k/64k/128k trên Dev-27 (~15-20p L4)
RUN_STAGE9B_PILOT = False         # Lượt 2: Pilot8 đủ 4 trục Ablation -> khóa stage9_pilot_lock.json (~25-40p L4)
RUN_STAGE9B_ENABLE_AXIS_D = False # Bật thêm Trục D (projector-preserving) nếu Pilot lõi cần điều chuẩn
RUN_STAGE9C_DEV27 = False         # Lượt 3A: Full Dev-27 equal-byte + 10k paired bootstrap + cổng G1-G8 (~1.5-2.5h L4)
RUN_STAGE9C_CROSS_FAMILY = False  # Lượt 3B: Cross-family CLIP ViT-B/16 + WRN50-2 + low-N_build (~30-45p L4)
RUN_STAGE9E_EXTERNAL = False      # Lượt 4 (chỉ chạy khi Stage 9D verdict == GO): MPDD, LOCO, AD2 public, KolektorSDD2

BATCH_SIZE = 8
BOOTSTRAP_RESAMPLES = 10_000


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _stream_cmd(cmd: list[str], *, cwd: str, env: dict[str, str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _resolve_unique(filename: str, preferred_rels: tuple[str, ...]) -> Path:
    cands: list[Path] = []
    seen: set[Path] = set()
    for rel in preferred_rels:
        p = DRIVE_OUT / rel
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            cands.append(p)
    rdir = DRIVE_OUT / "03_results"
    if rdir.is_dir():
        for p in sorted(rdir.rglob(filename)):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                cands.append(p)
    if not cands:
        raise FileNotFoundError(f"Không tìm thấy {filename} dưới {DRIVE_OUT}")
    hashes = {_sha256(p): p for p in cands}
    if len(hashes) > 1:
        raise RuntimeError(f"Nhiều bản {filename} khác SHA-256: {list(hashes.values())}")
    return cands[0]


# 1) Mount Google Drive & kiểm tra lock manifest Stage 4
if not DRIVE_OUT.is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)
assert DRIVE_OUT.is_dir(), f"Thiếu thư mục Drive: {DRIVE_OUT}"

lock_manifest_path = _resolve_unique(
    "stage4_lock_manifest.json",
    ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
)
print(f"[LOCK BEFORE] {lock_manifest_path} SHA-256={_sha256(lock_manifest_path)}", flush=True)

# 2) Nạp & xác thực đủ 64 ký tự SHA-256 của bundle Stage 9 v1
bundle_zip = BUNDLE_DIR / BUNDLE_NAME
assert bundle_zip.is_file(), f"Thiếu bundle trên Drive: {bundle_zip}"
actual_sha = _sha256(bundle_zip)
assert actual_sha == EXPECTED_BUNDLE_SHA256, (
    f"SHA-256 bundle lệch! Found {actual_sha}, expected {EXPECTED_BUNDLE_SHA256}"
)
print(f"[BUNDLE VERIFIED] {bundle_zip} SHA-256={actual_sha}", flush=True)

# 3) Cài phụ thuộc thiếu & giải nén sạch
req_pkgs = ("timm", "huggingface_hub", "zstandard", "tifffile", "matplotlib")
missing_pkgs = [pkg for pkg in req_pkgs if importlib.util.find_spec(pkg) is None]
if missing_pkgs:
    print(f"[PIP] Installing: {missing_pkgs}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=True)

shutil.rmtree(WORK_DIR, ignore_errors=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
with ZipFile(bundle_zip, "r") as zf:
    out_res = WORK_DIR.resolve()
    for info in zf.infolist():
        target = (out_res / info.filename).resolve()
        if not target.is_relative_to(out_res):
            raise ValueError(f"Unsafe zip member: {info.filename}")
    zf.extractall(WORK_DIR)

runner_path = WORK_DIR / "sc203_bplus" / "runners" / "stage9_dplo_suite.py"
assert runner_path.is_file() and _sha256(runner_path) == EXPECTED_RUNNER_SHA256, "Runner Stage 9 SHA-256 lệch!"

for mod_name in [m for m in list(sys.modules) if m == "sc203_bplus" or m.startswith("sc203_bplus.")]:
    del sys.modules[mod_name]
sys.path = [p for p in sys.path if not str(p).startswith("/content/work")]
sys.path.insert(0, str(WORK_DIR))
os.environ["PYTHONPATH"] = str(WORK_DIR)

from sc203_bplus.datasets_extra import ensure_dataset
from sc203_bplus.runners.stage7_v3_optim import (
    enforce_supported_runtime,
    get_runtime_fingerprint,
    verify_stage4_core_hashes,
)

rt_fp = get_runtime_fingerprint()
enforce_supported_runtime(rt_fp)
print(f"[RUNTIME OK] GPU={rt_fp['gpu_name']} ({rt_fp['gpu_tier']}/{rt_fp['compute_capability']})", flush=True)

core_ver = verify_stage4_core_hashes(lock_manifest_path)
print(f"[CORE VERIFIED] {core_ver['n_core_files_verified']}/12 file lõi khớp 100%", flush=True)

env = dict(os.environ)
env["PYTHONPATH"] = str(WORK_DIR)
env["SC203_STAGE4_LOCK_MANIFEST"] = str(lock_manifest_path)

# 4) Chạy unit tests & Stage 9A verify trên CPU trước khi đụng GPU
if RUN_UNIT_TESTS_AND_9A:
    _stream_cmd(
        [sys.executable, "-m", "pytest", "-v", "sc203_bplus/tests/test_stage9_dplo.py"],
        cwd=str(WORK_DIR), env=env,
    )
    _stream_cmd(
        [sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite", "--mode", "stage9a_verify", "--drive-out", str(DRIVE_OUT)],
        cwd=str(WORK_DIR), env=env,
    )

# 5) Chuẩn bị datasets trên SSD cục bộ (/content/datasets)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
if RUN_STAGE9_0_CEILING or RUN_STAGE9B_PILOT or RUN_STAGE9C_DEV27 or RUN_STAGE9C_CROSS_FAMILY:
    for ds_dev in ("mvtec_ad", "visa"):
        if not (DATASETS_DIR / ds_dev / ".EXTRACTED_OK").is_file():
            ensure_dataset(ds_dev, DATASETS_DIR, delete_archive=True)

if RUN_STAGE9E_EXTERNAL:
    for ds_ext in ("mpdd", "mvtec_loco", "mvtec_ad2"):
        if not (DATASETS_DIR / ds_ext / ".EXTRACTED_OK").is_file():
            ensure_dataset(ds_ext, DATASETS_DIR, delete_archive=True)

common = [
    "--drive-out", str(DRIVE_OUT),
    "--data-root", str(DATASETS_DIR),
    "--manifests-root", str(WORK_DIR / "manifests"),
    "--batch-size", str(BATCH_SIZE),
]

# 6) Thực thi các giai đoạn Stage 9 theo toggles
S9_DIR = DRIVE_OUT / "12_stage9_dplo"

if RUN_STAGE9_0_CEILING:
    _stream_cmd(
        [sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite", "--mode", "stage9_0_ceiling", *common],
        cwd=str(WORK_DIR), env=env,
    )
    s90_p = S9_DIR / "stage9_0_ceiling" / "stage9_0_headroom_summary.json"
    print("\n=== STAGE 9-0 HEADROOM SUMMARY ===", flush=True)
    print(s90_p.read_text(encoding="utf-8"), flush=True)

if RUN_STAGE9B_PILOT:
    cmd = [sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite", "--mode", "stage9b_pilot", *common]
    if RUN_STAGE9B_ENABLE_AXIS_D:
        cmd.append("--enable-axis-d")
    _stream_cmd(cmd, cwd=str(WORK_DIR), env=env)
    lock_p = S9_DIR / "stage9b_pilot" / "stage9_pilot_lock.json"
    print("\n=== STAGE 9B PILOT LOCK ===", flush=True)
    print(lock_p.read_text(encoding="utf-8"), flush=True)

if RUN_STAGE9C_DEV27:
    _stream_cmd(
        [
            sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite",
            "--mode", "stage9c_dev27", *common, "--n-bootstrap", str(BOOTSTRAP_RESAMPLES),
        ],
        cwd=str(WORK_DIR), env=env,
    )
    v_p = S9_DIR / "stage9c_dev27" / "stage9d_gate_verdicts.json"
    print("\n=== STAGE 9D GATE VERDICTS ===", flush=True)
    print(v_p.read_text(encoding="utf-8"), flush=True)

if RUN_STAGE9C_CROSS_FAMILY:
    _stream_cmd(
        [sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite", "--mode", "stage9c_cross_family", *common],
        cwd=str(WORK_DIR), env=env,
    )

if RUN_STAGE9E_EXTERNAL:
    _stream_cmd(
        [sys.executable, "-u", "-m", "sc203_bplus.runners.stage9_dplo_suite", "--mode", "stage9e_external", *common],
        cwd=str(WORK_DIR), env=env,
    )
