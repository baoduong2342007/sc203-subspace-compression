# === CELL 11 (STAGE 8C PATCH, NVIDIA L4 GPU): Tight Binary-Search RP-PCA + External top_fp16 Small-AUPRO Ref ===
# Strictly additive: chỉ ghi vào DRIVE_OUT/10_stage8_paper_closure/session5_stage8c_patch/
# Không chạm vào Cell 9/10, session0..4, 01_reports..09_stage7_v3_optim, hay 12 file lõi!
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = "a580bdef9a72bf55b2c1f510ec1f97b762737ca5e1672d9705ff08590d74191a"
EXPECTED_RUNNER_SHA256 = "6b9c9f3fca43e602b3913d4ddfd4f40409d5156133f1df0928816dec96c6a6dc"

DRIVE_OUT = Path("/content/drive/MyDrive/SC203_FINAL_MODEL")
WORK_DIR = Path(f"/content/work_s8c_{EXPECTED_BUNDLE_SHA256[:12]}")
DATASETS_DIR = Path("/content/datasets")
BUNDLE_DIR = DRIVE_OUT / "06_code_bundles"
BUNDLE_NAME = "sc203_colab_bundle_stage8c_v7.zip"

# === TOGGLES (Dev-27 đã XONG 100% trên Drive -> tự động skip, chạy thẳng Kolektor ~3p + External ~15-20p!) ===
RUN_STAGE8C_TESTS_FIRST = True   # 52 unit tests (Stage 6/7/8/8B/8C) trên CPU (~6s)
RUN_DEV27_RP_PCA = True          # Tự skip nếu đã có stage8c_dev27_summary.json trên Drive
RUN_KOLEKTOR_RP_PCA = True       # KolektorSDD2 Tight RP-PCA + S2_64k vs top_fp16 Small-AUPRO (~3p)
RUN_EXTERNAL_PATCH = True        # MPDD + LOCO + AD2 public single-pass: top_fp16 Small-AUPRO + Tight RP-PCA (~15-20p)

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

# 2) Nạp & xác thực đủ 64 ký tự SHA-256 của bundle Stage 8C v5
zip_candidates = [
    BUNDLE_DIR / BUNDLE_NAME,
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
        print(f"[SKIP MISMATCHED ZIP] {cand} ({dig[:16]}... != {EXPECTED_BUNDLE_SHA256[:16]}...)", flush=True)

if bundle_zip is None:
    from google.colab import files

    print(f"Upload {BUNDLE_NAME} (SHA-256={EXPECTED_BUNDLE_SHA256}) từ máy:", flush=True)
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
drive_bundle = BUNDLE_DIR / BUNDLE_NAME
if drive_bundle.is_file():
    if _sha256(drive_bundle) != EXPECTED_BUNDLE_SHA256:
        raise RuntimeError(f"Từ chối ghi đè {drive_bundle} (khác SHA-256)!")
elif bundle_zip.resolve() != drive_bundle.resolve():
    tmp_z = drive_bundle.with_suffix(".zip.tmp")
    shutil.copy2(bundle_zip, tmp_z)
    assert _sha256(tmp_z) == EXPECTED_BUNDLE_SHA256
    tmp_z.replace(drive_bundle)
print(f"[BUNDLE VERIFIED] {drive_bundle} SHA-256={EXPECTED_BUNDLE_SHA256}", flush=True)

# 3) Cài phụ thuộc & giải nén sạch vào WORK_DIR riêng biệt (không đụng Cell 9/10)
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

runner_path = WORK_DIR / "sc203_bplus" / "runners" / "stage8c_patch.py"
assert runner_path.is_file() and _sha256(runner_path) == EXPECTED_RUNNER_SHA256, "Runner 8C SHA-256 lệch!"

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

# 4) Chạy toàn bộ 51 unit tests trước khi đụng GPU
if RUN_STAGE8C_TESTS_FIRST:
    _stream_cmd(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "sc203_bplus/tests/test_stage8c_patch.py",
            "sc203_bplus/tests/test_stage8_cross_family.py",
            "sc203_bplus/tests/test_stage8_paper_closure.py",
            "sc203_bplus/tests/test_stage7_v3_optim.py",
            "sc203_bplus/tests/test_stage6_v3_geometry.py",
        ],
        cwd=str(WORK_DIR),
        env=env,
    )

# 5) Chỉ tải MVTec AD / VisA nếu chưa đủ 27/27 checkpoint Dev-27 trên Drive (tránh tải thừa!)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
if RUN_DEV27_RP_PCA:
    dev27_ckpt_dir = DRIVE_OUT / "10_stage8_paper_closure" / "checkpoints" / "session5_stage8c_dev27"
    n_done = len(list(dev27_ckpt_dir.glob("s8c_dev27__*.DONE"))) if dev27_ckpt_dir.is_dir() else 0
    if n_done >= 27:
        print(f"[SKIP DEV-27 DOWNLOAD] Đã có đủ {n_done}/27 checkpoint trên Drive — RESUME thẳng vào bootstrap + BCa!", flush=True)
    else:
        for ds_dev in ("mvtec_ad", "visa"):
            if not (DATASETS_DIR / ds_dev / ".EXTRACTED_OK").is_file():
                ensure_dataset(ds_dev, DATASETS_DIR, delete_archive=True)


def _run_stage8c(mode: str) -> None:
    _stream_cmd(
        [
            sys.executable,
            "-u",
            "-m",
            "sc203_bplus.runners.stage8c_patch",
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


if RUN_DEV27_RP_PCA:
    dev27_done_file = DRIVE_OUT / "10_stage8_paper_closure" / "session5_stage8c_patch" / "stage8c_dev27_summary.json"
    if dev27_done_file.is_file():
        print(f"[DEV-27 ALREADY COMPLETE] Đã có {dev27_done_file.name} trên Drive — bỏ qua Dev-27, chạy thẳng Kolektor & External!", flush=True)
    else:
        _run_stage8c("dev27_rp_pca")

if RUN_KOLEKTOR_RP_PCA:
    _run_stage8c("kolektor_rp_pca")

if RUN_EXTERNAL_PATCH:
    _run_stage8c("external_patch")

# 6) Kiểm toán hậu chạy: Stage 4 lock & 12 file lõi nguyên vẹn 100%
lock_sha_after = _sha256(lock_manifest_path)
assert lock_sha_after == lock_sha_before, "CẢNH BÁO: stage4_lock_manifest.json bị thay đổi!"
verify_stage4_core_hashes(lock_manifest_path)
print(f"\n[STAGE 8C PATCH COMPLETE & VERIFIED] stage4_lock={lock_sha_after}", flush=True)
