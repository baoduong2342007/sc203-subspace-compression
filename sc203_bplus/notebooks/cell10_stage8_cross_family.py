# === CELL 10 (STAGE 8B — CROSS-FAMILY BACKBONES & DINOv2 BLOCK-GROUP ABLATION, NVIDIA L4 GPU) ===
# Strictly additive: chỉ ghi vào DRIVE_OUT/10_stage8_paper_closure/session2_cross_family_and_blocks/
# Không chạm vào Cell 9, checkpoints/session1_2, 01_reports..09_stage7_v3_optim, hay 12 file lõi!
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = "e0067e4820c9ef5242425c4994efa839862305e1a1eb98cc845db4907f88d398"
EXPECTED_RUNNER_SHA256 = "530b4fe7e9ea864f05612fefee012c866cb2bbc1047c2667d65c090b960b4d90"

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
WORK_DIR = Path(f"/content/work_s8b_{EXPECTED_BUNDLE_SHA256[:12]}")
DATASETS_DIR = Path("/content/datasets")
BUNDLE_DIR = DRIVE_OUT / "06_code_bundles"

# === TOGGLES (Chạy độc lập hoặc nối tiếp ngay sau khi Cell 9 xong!) ===
RUN_STAGE8B_TESTS_FIRST = True    # 46 unit tests (Stage 6/7/8/8B) trên CPU (~6s)
RUN_CROSS_FAMILY = True           # WideResNet-50-2 (CNN, D=1536) + CLIP ViT-B/16 (D=768) trên Dev-27 (~15-20p)
RUN_DINO_BLOCKS = True            # DINOv2-B/14 single-pass: early(1..4) vs mid(5..8) vs late(8..11) + parity gate (~25-35p)

BOOTSTRAP_RESAMPLES = 10000


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _stream_cmd(cmd: list[str], *, cwd: str, env: dict[str, str]) -> None:
    """Stream subprocess output line-by-line directly into Colab cell output."""
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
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


if not DRIVE_OUT.is_dir():
    from google.colab import drive

    drive.mount("/content/drive", force_remount=False)
assert DRIVE_OUT.is_dir(), f"Thiếu thư mục Drive: {DRIVE_OUT}"

# 1) Xác minh stage4_lock_manifest.json TRƯỚC khi chạy
lock_manifest_path = _resolve_unique(
    "stage4_lock_manifest.json",
    ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
)
lock_sha_before = _sha256(lock_manifest_path)
print(f"[LOCK BEFORE] {lock_manifest_path} SHA-256={lock_sha_before}", flush=True)

# 2) Nạp & xác thực đủ 64 ký tự SHA-256 của bundle Stage 8 v3
zip_candidates = [
    Path("/content/sc203_colab_bundle.zip"),
    BUNDLE_DIR / "sc203_colab_bundle_stage8_v3.zip",
    BUNDLE_DIR / "sc203_colab_bundle.zip",
]
bundle_zip = None
for cand in zip_candidates:
    if cand.is_file():
        dig = _sha256(cand)
        if dig == EXPECTED_BUNDLE_SHA256:
            bundle_zip = cand
            break
        print(f"[SKIP MISMATCHED ZIP] {cand} ({dig[:16]}... != {EXPECTED_BUNDLE_SHA256[:16]}...)", flush=True)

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
drive_bundle = BUNDLE_DIR / "sc203_colab_bundle_stage8_v3.zip"
if drive_bundle.is_file():
    if _sha256(drive_bundle) != EXPECTED_BUNDLE_SHA256:
        raise RuntimeError(f"Từ chối ghi đè {drive_bundle} (khác SHA-256)!")
elif bundle_zip.resolve() != drive_bundle.resolve():
    tmp_z = drive_bundle.with_suffix(".zip.tmp")
    shutil.copy2(bundle_zip, tmp_z)
    assert _sha256(tmp_z) == EXPECTED_BUNDLE_SHA256
    tmp_z.replace(drive_bundle)
print(f"[BUNDLE VERIFIED] {drive_bundle} SHA-256={EXPECTED_BUNDLE_SHA256}", flush=True)

# 3) Cài phụ thuộc & giải nén sạch vào WORK_DIR riêng biệt (không đụng Cell 9)
req_pkgs = ("timm", "huggingface_hub", "zstandard")
missing_pkgs = [pkg for pkg in req_pkgs if importlib.util.find_spec(pkg) is None]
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

runner_path = WORK_DIR / "sc203_bplus" / "runners" / "stage8_cross_family.py"
assert runner_path.is_file() and _sha256(runner_path) == EXPECTED_RUNNER_SHA256, "Runner 8B SHA-256 lệch!"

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

# 4) Chạy toàn bộ 46 unit tests trước khi đụng GPU
if RUN_STAGE8B_TESTS_FIRST:
    _stream_cmd(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "sc203_bplus/tests/test_stage8_cross_family.py",
            "sc203_bplus/tests/test_stage8_paper_closure.py",
            "sc203_bplus/tests/test_stage7_v3_optim.py",
            "sc203_bplus/tests/test_stage6_v3_geometry.py",
        ],
        cwd=str(WORK_DIR),
        env=env,
    )

# 5) Tái sử dụng hoặc tải Dev-27 datasets trên /content/datasets
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
if RUN_CROSS_FAMILY or RUN_DINO_BLOCKS:
    for ds_dev in ("mvtec_ad", "visa"):
        if not (DATASETS_DIR / ds_dev / ".EXTRACTED_OK").is_file():
            ensure_dataset(ds_dev, DATASETS_DIR, delete_archive=True)


def _run_stage8b(mode: str) -> None:
    _stream_cmd(
        [
            sys.executable,
            "-u",
            "-m",
            "sc203_bplus.runners.stage8_cross_family",
            "--mode",
            mode,
            "--drive-out",
            str(DRIVE_OUT),
            "--datasets-dir",
            str(DATASETS_DIR),
            "--manifests-dir",
            str(WORK_DIR / "manifests"),
            "--bootstrap",
            str(BOOTSTRAP_RESAMPLES),
        ],
        cwd=str(WORK_DIR),
        env=env,
    )


if RUN_CROSS_FAMILY:
    _run_stage8b("cross_family")

if RUN_DINO_BLOCKS:
    _run_stage8b("dino_blocks")

# 6) Kiểm toán hậu chạy: Stage 4 lock & 12 file lõi nguyên vẹn 100%
lock_sha_after = _sha256(lock_manifest_path)
assert lock_sha_after == lock_sha_before, "CẢNH BÁO: stage4_lock_manifest.json bị thay đổi!"
verify_stage4_core_hashes(lock_manifest_path)
print(f"\n[STAGE 8B COMPLETE & VERIFIED] stage4_lock={lock_sha_after}", flush=True)
