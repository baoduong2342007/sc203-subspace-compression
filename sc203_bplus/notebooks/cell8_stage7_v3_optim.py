# === CELL 8 (STAGE 7 — PLAN V3.1, NVIDIA L4 GPU): Tối ưu SC203 B+ & v3 (Dev-27 + Post-Lock) ===
# Strictly additive: ghi vào DRIVE_OUT/09_stage7_v3_optim/
# Không sửa file lõi trong stage4_lock_manifest.json, không đụng 01_reports..08_backups_and_legacy.
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = "e4f6416e7656fe6d5edcf88ed52f0785da9ee8fd7a95c9b085d560450cf4622e"
EXPECTED_RUNNER_SHA256 = "9992eac1c18d2204f39f7f55a6c50bcdac372b04b7bd81f3492af751dfff37ce"

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
WORK_DIR = Path(f"/content/work_{EXPECTED_BUNDLE_SHA256[:12]}")
DATASETS_DIR = Path("/content/datasets")
BUNDLE_DIR = DRIVE_OUT / "06_code_bundles"

# Toggles điều phối rõ ràng theo Plan V3.1:
RUN_LOCAL_TESTS_FIRST = True
RUN_PILOT = True
RUN_DEV27 = True
RUN_POSTLOCK = False  # Chỉ bật True SAU KHI kiểm tra stage7_lock_v2_manifest.json!

# Chỉ dùng khi Pilot dừng ở trạng thái `review_required` và bạn đã kiểm tra pilot_summary.json:
ALLOW_PILOT_ENERGY_REGRESSION = False
PILOT_OVERRIDE_REASON = ""
EXPECTED_PILOT_SHA256 = ""


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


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
        raise FileNotFoundError(f"Không tìm thấy {filename} dưới {DRIVE_OUT} hoặc {rdir}")
    hashes = {_sha256(p): p for p in cands}
    if len(hashes) > 1:
        msg = ", ".join(f"{p} ({h[:12]})" for h, p in hashes.items())
        raise RuntimeError(f"Phát hiện nhiều bản {filename} khác SHA-256 — dừng để tránh đọc nhầm: {msg}")
    return cands[0]


if not DRIVE_OUT.is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)
assert DRIVE_OUT.is_dir(), f"Thiếu thư mục Drive: {DRIVE_OUT}"

# 1) Tìm & xác minh SHA-256 stage4_lock_manifest.json TRƯỚC khi chạy
lock_manifest_path = _resolve_unique(
    "stage4_lock_manifest.json",
    ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
)
lock_sha_before = _sha256(lock_manifest_path)
print(f"[LOCK BEFORE] {lock_manifest_path} SHA-256={lock_sha_before}", flush=True)

# 2) Nạp & xác thực đúng 64 ký tự SHA-256 của bundle (`sc203_colab_bundle.zip`)
zip_candidates = [
    Path("/content/sc203_colab_bundle.zip"),
    BUNDLE_DIR / "sc203_colab_bundle.zip",
]
bundle_zip = None
for cand in zip_candidates:
    if cand.is_file():
        dig = _sha256(cand)
        if dig == EXPECTED_BUNDLE_SHA256:
            bundle_zip = cand
            break
        print(f"[SKIP MISMATCHED ZIP] {cand} SHA-256={dig[:16]}... != {EXPECTED_BUNDLE_SHA256[:16]}...", flush=True)

if bundle_zip is None:
    from google.colab import files

    print(f"Upload sc203_colab_bundle.zip (SHA-256={EXPECTED_BUNDLE_SHA256}) từ máy:", flush=True)
    uploaded = files.upload()
    for fname in uploaded:
        cand = Path("/content") / fname
        if cand.is_file() and _sha256(cand) == EXPECTED_BUNDLE_SHA256:
            bundle_zip = cand
            break

assert bundle_zip is not None and bundle_zip.is_file(), (
    f"Chưa có bundle khớp đúng SHA-256={EXPECTED_BUNDLE_SHA256}!"
)

BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
drive_bundle = BUNDLE_DIR / "sc203_colab_bundle_stage7_l4.zip"
if drive_bundle.is_file():
    existing_drive_sha = _sha256(drive_bundle)
    if existing_drive_sha != EXPECTED_BUNDLE_SHA256:
        raise RuntimeError(
            f"Từ chối ghi đè {drive_bundle}: đã tồn tại file khác SHA-256 ({existing_drive_sha})!"
        )
elif bundle_zip.resolve() != drive_bundle.resolve():
    tmp_drive_zip = drive_bundle.with_suffix(".zip.tmp")
    shutil.copy2(bundle_zip, tmp_drive_zip)
    if _sha256(tmp_drive_zip) != EXPECTED_BUNDLE_SHA256:
        tmp_drive_zip.unlink(missing_ok=True)
        raise IOError(f"Read-back SHA-256 mismatch khi lưu bundle lên Drive: {drive_bundle}")
    tmp_drive_zip.replace(drive_bundle)
assert _sha256(drive_bundle) == EXPECTED_BUNDLE_SHA256
print(f"[BUNDLE VERIFIED] {drive_bundle} SHA-256={EXPECTED_BUNDLE_SHA256}", flush=True)

# 3) Cài đặt phụ thuộc nếu thiếu & giải nén sạch vào WORK_DIR gắn với SHA bundle
missing_pkgs = [pkg for pkg in ("timm", "huggingface_hub") if importlib.util.find_spec(pkg) is None]
if missing_pkgs:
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

runner_path = WORK_DIR / "sc203_bplus" / "runners" / "stage7_v3_optim.py"
assert runner_path.is_file(), f"Thiếu {runner_path} trong bundle!"
assert _sha256(runner_path) == EXPECTED_RUNNER_SHA256, (
    f"Runner SHA-256 lệch: {_sha256(runner_path)} != {EXPECTED_RUNNER_SHA256}"
)

# Xóa mọi module sc203_bplus cũ trong kernel (nếu có) để buộc nạp từ WORK_DIR mới
for mod_name in [m for m in list(sys.modules) if m == "sc203_bplus" or m.startswith("sc203_bplus.")]:
    del sys.modules[mod_name]
sys.path = [p for p in sys.path if not str(p).startswith("/content/work")]
sys.path.insert(0, str(WORK_DIR))
os.environ["PYTHONPATH"] = str(WORK_DIR)

import sc203_bplus.runners.stage7_v3_optim as s7_mod
from sc203_bplus.datasets_extra import ensure_dataset
from sc203_bplus.runners.stage7_v3_optim import (
    enforce_supported_runtime,
    get_runtime_fingerprint,
    resolve_stage7_out_dir,
    verify_stage4_core_hashes,
)

assert Path(s7_mod.__file__).resolve() == runner_path.resolve(), (
    f"Kernel đang trỏ nhầm module: {s7_mod.__file__} != {runner_path}"
)
rt_fp = get_runtime_fingerprint()
enforce_supported_runtime(rt_fp)
S7_DIR = resolve_stage7_out_dir(DRIVE_OUT, rt_fp)
S7_DIR.mkdir(parents=True, exist_ok=True)
print(
    f"[RUNTIME OK] GPU={rt_fp['gpu_name']} ({rt_fp['gpu_tier']}/{rt_fp['compute_capability']}) -> out={S7_DIR}",
    flush=True,
)
print(f"[RUNNER VERIFIED] {runner_path} SHA-256={EXPECTED_RUNNER_SHA256}", flush=True)

core_ver = verify_stage4_core_hashes(lock_manifest_path)
print(
    f"[CORE VERIFIED] {core_ver['n_core_files_verified']}/12 file khớp "
    f"({core_ver['n_stage4_invariant_matched']} Stage-4 invariant + {core_ver['n_post_5e811ba_matched']} post-5e811ba)",
    flush=True,
)

env = dict(os.environ)
env["PYTHONPATH"] = str(WORK_DIR)
env["SC203_STAGE4_LOCK_MANIFEST"] = str(lock_manifest_path)

# 4) Unit tests trên Colab (27 tests Stage 7 + Stage 6 trước khi đụng GPU)
if RUN_LOCAL_TESTS_FIRST:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "sc203_bplus/tests/test_stage7_v3_optim.py",
            "sc203_bplus/tests/test_stage6_v3_geometry.py",
        ],
        cwd=str(WORK_DIR),
        env=env,
        check=True,
    )

# 5) Kiểm tra độc lập từng dataset trên SSD cục bộ /content/datasets
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
for ds_dev in ("mvtec_ad", "visa"):
    if not (DATASETS_DIR / ds_dev / ".EXTRACTED_OK").is_file():
        ensure_dataset(ds_dev, DATASETS_DIR, delete_archive=True)


def _pilot_override_flags(include_sha: bool = False) -> list[str]:
    if not ALLOW_PILOT_ENERGY_REGRESSION:
        return []
    flags = ["--allow-pilot-energy-regression", "--pilot-override-reason", PILOT_OVERRIDE_REASON]
    if include_sha and EXPECTED_PILOT_SHA256:
        flags.extend(["--expected-pilot-sha256", EXPECTED_PILOT_SHA256])
    return flags


def _run_stage7(mode: str, extra_args: list[str] | None = None) -> None:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "sc203_bplus.runners.stage7_v3_optim",
        "--mode",
        mode,
        "--drive-out",
        str(DRIVE_OUT),
        "--datasets-dir",
        str(DATASETS_DIR),
        "--manifests-dir",
        str(WORK_DIR / "manifests"),
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(WORK_DIR), env=env, check=True)


# 6) Preflight -> Pilot 2 lớp (bottle, candle) -> Dev-27 -> (tùy chọn) Post-lock
_run_stage7("preflight")

if RUN_PILOT:
    _run_stage7("pilot", ["--bootstrap", "10000", *_pilot_override_flags(include_sha=False)])
    pilot_summary = json.loads((S7_DIR / "pilot" / "pilot_summary.json").read_text(encoding="utf-8"))
    assert pilot_summary.get("passed") is True, f"Pilot not passed: {pilot_summary}"

if RUN_DEV27:
    _run_stage7("dev27", ["--bootstrap", "10000", *_pilot_override_flags(include_sha=True)])
    manifest_v2 = S7_DIR / "stage7_lock_v2_manifest.json"
    print(f"[MANIFEST V2] {manifest_v2} SHA-256={_sha256(manifest_v2)}", flush=True)

if RUN_POSTLOCK:
    manifest_v2 = S7_DIR / "stage7_lock_v2_manifest.json"
    assert manifest_v2.is_file(), "Chưa có stage7_lock_v2_manifest.json để chạy postlock!"
    for ds_ext in ("mpdd", "mvtec_loco", "mvtec_ad2"):
        if not (DATASETS_DIR / ds_ext / ".EXTRACTED_OK").is_file():
            ensure_dataset(ds_ext, DATASETS_DIR, delete_archive=True)
    _run_stage7("postlock", ["--manifest", str(manifest_v2), "--bootstrap", "10000"])

# 7) Kiểm toán hậu chạy: khóa Stage 4 & 12 file lõi còn nguyên vẹn 100%
lock_sha_after = _sha256(lock_manifest_path)
assert lock_sha_after == lock_sha_before, "CẢNH BÁO: stage4_lock_manifest.json đã bị thay đổi!"
verify_stage4_core_hashes(lock_manifest_path)
print(f"\n[VERIFY OK] stage4_lock_manifest.json & 12 file lõi nguyên vẹn 100% (SHA-256={lock_sha_after})", flush=True)
