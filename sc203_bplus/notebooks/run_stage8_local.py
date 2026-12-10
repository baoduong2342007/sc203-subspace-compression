"""Chạy Stage 8 baseline package cục bộ trên Windows GPU (RTX 5050 / 8 GB VRAM, Blackwell sm_120).

Điều phối thuần Python theo đúng luồng của notebooks/cell9_stage8_baselines.py:
  1. Preflight kiểm tra torch, CUDA, hỗ trợ sm_120, timm và dung lượng ổ đĩa.
  2. Đóng gói bundle bằng build_colab_bundle.build_bundle() để 12 file lõi có đúng byte đã khóa.
  3. Giải nén an toàn (chống path traversal) vào <work-dir>/work_<sha12> và xác minh 12 mã băm lõi.
  4. Chạy pytest (trừ khi truyền --skip-tests) và đảm bảo bộ dữ liệu MVTec AD + VisA đã giải nén.
  5. Chạy stage8_baselines từ bản giải nén với --low-vram, ghi trực tiếp vào repo (raw_csv/stage8_baselines_<label>/).
  6. Hậu kiểm stage4_lock_manifest.json + 12 file lõi, rồi chạy lại tier0_tables_figs.py để dựng bảng & hình.

Cách dùng:
  py sc203_bplus/notebooks/run_stage8_local.py
  py sc203_bplus/notebooks/run_stage8_local.py --arch both --datasets-dir D:\\sc203_datasets --work-dir D:\\sc203_work
  py sc203_bplus/notebooks/run_stage8_local.py --only mvtec_ad/bottle visa/candle --arms mean_only top_S2 --skip-tests
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator
from zipfile import ZipFile

PKG_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_DIR.parent
LOCK_MANIFEST = PKG_DIR / "results" / "stage4_lock_manifest.json"
DEFAULT_DATASETS_DIR = Path(r"D:\sc203_datasets")
DEFAULT_WORK_DIR = Path(r"D:\sc203_work")
MIN_DATASETS_FREE_GB = 15.0
MIN_DATASETS_READY_FREE_GB = 1.0
MIN_WORK_FREE_GB = 5.0

_GPU_NOISE_WORDS = frozenset({
    "nvidia",
    "geforce",
    "laptop",
    "gpu",
    "desktop",
    "mobile",
    "tesla",
    "quadro",
    "graphics",
})


def _ensure_repo_on_sys_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _format_elapsed(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins, rem = divmod(seconds, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m {rem:.1f}s"
    hrs, mins = divmod(mins, 60.0)
    return f"{int(hrs)}h {int(mins)}m {rem:.0f}s"


@contextmanager
def timed_step(name: str) -> Iterator[None]:
    print(f"\n=== [BƯỚC] {name} ===", flush=True)
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"[XONG] {name} ({_format_elapsed(dt)})", flush=True)


def gpu_label_from_name(name: str | None) -> str:
    """Derive a clean folder label from a CUDA device name (e.g. 'NVIDIA GeForce RTX 5050 Laptop GPU' -> 'rtx5050')."""
    if not name:
        return "other"
    tokens = re.findall(r"[a-z0-9_]+", name.lower())
    kept = [tok for tok in tokens if tok not in _GPU_NOISE_WORDS]
    label = re.sub(r"[^a-z0-9_]+", "", "".join(kept))
    return label or "other"


def _existing_ancestor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _check_disk_space(path: Path, min_gb: float, label: str) -> float:
    anchor = _existing_ancestor(path)
    if not anchor.exists():
        raise RuntimeError(
            f"Ổ đĩa hoặc thư mục gốc không tồn tại cho {label} ({path}). "
            "Hãy kiểm tra lại tham số --datasets-dir / --work-dir."
        )
    free_gb = shutil.disk_usage(anchor).free / (1024 ** 3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"Không đủ dung lượng trống cho {label} ({path}, ổ {anchor}): "
            f"còn {free_gb:.2f} GiB, cần tối thiểu {min_gb:.1f} GiB."
        )
    return free_gb


def preflight(datasets_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Check torch, CUDA, sm_120 support, timm, and free disk space with clear Vietnamese messages."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Không import được PyTorch (torch). Hãy cài bản PyTorch hỗ trợ CUDA 12.8+ cho RTX 5050 (sm_120):\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"PyTorch ({torch.__version__}, CUDA={torch.version.cuda}) không nhận thấy GPU CUDA "
            "(torch.cuda.is_available() == False). Hãy kiểm tra driver NVIDIA và cài PyTorch bản CUDA 12.8+:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )

    gpu_name = str(torch.cuda.get_device_name(0))
    maj, minr = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{maj}{minr}"
    arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
    if "sm_120" not in arch_list:
        raise RuntimeError(
            f"Bản PyTorch hiện tại ({torch.__version__}, CUDA={torch.version.cuda}) không hỗ trợ sm_120 "
            f"(Blackwell / RTX 5050; GPU hiện tại: {gpu_name} {cc_str}, arch_list={arch_list}). "
            "Vui lòng cài PyTorch bản CUDA 12.8+:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )

    if importlib.util.find_spec("timm") is None:
        raise RuntimeError(
            "Không tìm thấy thư viện 'timm' (cần để tải backbone DINOv2). Hãy cài bằng:\n"
            "  pip install timm huggingface_hub"
        )

    datasets_ready = all((datasets_dir / ds / ".EXTRACTED_OK").is_file() for ds in ("mvtec_ad", "visa"))
    min_ds_gb = MIN_DATASETS_READY_FREE_GB if datasets_ready else MIN_DATASETS_FREE_GB
    ds_free_gb = _check_disk_space(datasets_dir, min_ds_gb, "datasets-dir")
    work_free_gb = _check_disk_space(work_dir, MIN_WORK_FREE_GB, "work-dir")
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024 ** 3)

    return {
        "gpu_name": gpu_name,
        "compute_capability": cc_str,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "vram_gb": vram_gb,
        "datasets_free_gb": ds_free_gb,
        "work_free_gb": work_free_gb,
    }


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a bundle zip into dest_dir, rejecting any path-traversal member."""
    shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    with ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe zip member (path traversal): {info.filename}")
        zf.extractall(dest_dir)
    return dest_dir


def make_subprocess_env(extracted_dir: Path, lock_manifest: Path, tmp_dir: Path) -> dict[str, str]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return dict(
        os.environ,
        PYTHONPATH=str(extracted_dir),
        SC203_STAGE4_LOCK_MANIFEST=str(lock_manifest),
        TMP=str(tmp_dir),
        TEMP=str(tmp_dir),
    )


def verify_extracted_core_hashes(extracted_dir: Path, lock_manifest: Path, env: dict[str, str]) -> dict[str, Any]:
    """Run stage7's verify_stage4_core_hashes inside the extracted bundle copy."""
    code = (
        "import json, sys; from pathlib import Path; "
        "from sc203_bplus.runners.stage7_v3_optim import get_runtime_fingerprint, verify_stage4_core_hashes; "
        "ver = verify_stage4_core_hashes(Path(sys.argv[1])); "
        "rt = get_runtime_fingerprint(); "
        "print(json.dumps({'n_core_files_verified': ver['n_core_files_verified'], 'all_matched': ver['all_matched'], 'runtime': rt}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(lock_manifest)],
        cwd=str(extracted_dir),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def resolve_arch_runs(arch: str, raw_arms: list[str] | None) -> list[tuple[str, list[str] | None]]:
    """Split --arch {b14,s14,both} and optional --arms into ordered (arch, arms) passes."""
    if raw_arms is None:
        return [("b14", None), ("s14", None)] if arch == "both" else [(arch, None)]

    _ensure_repo_on_sys_path()
    from sc203_bplus.runners.stage8_baselines import B14_ARMS, S14_ARMS, parse_arms

    if arch in ("b14", "s14"):
        parsed = sorted(parse_arms(raw_arms, arch=arch) or set())
        return [(arch, parsed)]

    flat: list[str] = []
    for item in raw_arms:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                flat.append(part)
    all_valid = (*B14_ARMS, *S14_ARMS)
    if not flat:
        raise ValueError(f"--arms cần ít nhất một arm hợp lệ. Danh sách hợp lệ: {', '.join(all_valid)}")
    bad = sorted(set(flat) - set(all_valid))
    if bad:
        raise ValueError(f"Arm không hợp lệ: {', '.join(bad)}. Danh sách hợp lệ: {', '.join(all_valid)}")
    b14_sel = [a for a in B14_ARMS if a in set(flat)]
    s14_sel = [a for a in S14_ARMS if a in set(flat)]
    runs: list[tuple[str, list[str] | None]] = []
    if b14_sel:
        runs.append(("b14", b14_sel))
    if s14_sel:
        runs.append(("s14", s14_sel))
    return runs


def build_runner_cmd(
    args: argparse.Namespace,
    paths: dict[str, Path],
    *,
    arch: str | None = None,
    arms: list[str] | None = None,
    python_exe: str | None = None,
) -> list[str]:
    """Build the subprocess command line for sc203_bplus.runners.stage8_baselines."""
    run_arch = arch or args.arch
    datasets_dir = paths.get("datasets_dir", Path(args.datasets_dir))
    cmd = [
        python_exe or sys.executable,
        "-u",
        "-m",
        "sc203_bplus.runners.stage8_baselines",
        "--arch",
        run_arch,
        "--datasets-dir",
        str(datasets_dir),
        "--manifests-dir",
        str(paths["manifests_dir"]),
        "--out-dir",
        str(paths["out_dir"]),
        "--allow-unsupported-device",
        "--low-vram",
        "--bootstrap",
        str(args.bootstrap),
    ]
    gpu_label = getattr(args, "gpu_label", None)
    if gpu_label:
        cmd += ["--gpu-label", str(gpu_label)]
    extract_batch = getattr(args, "extract_batch", None)
    if extract_batch is not None:
        cmd += ["--extract-batch", str(extract_batch)]
    only = getattr(args, "only", None)
    if only:
        cmd += ["--only", *list(only)]
    use_arms = arms if arms is not None else getattr(args, "arms", None)
    if use_arms:
        cmd += ["--arms", *list(use_arms)]
    return cmd


def ensure_dev27_datasets(datasets_dir: Path, extracted_dir: Path, env: dict[str, str]) -> None:
    """Download/extract mvtec_ad and visa via datasets_extra.ensure_dataset if '.EXTRACTED_OK' is missing."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    for ds in ("mvtec_ad", "visa"):
        sentinel = datasets_dir / ds / ".EXTRACTED_OK"
        if sentinel.is_file():
            print(f"[DATASET OK] {ds} đã sẵn sàng tại {datasets_dir / ds}", flush=True)
            continue
        print(f"[DATASET] Đang tải & giải nén {ds} vào {datasets_dir}...", flush=True)
        code = (
            "import sys; from pathlib import Path; "
            "from sc203_bplus.datasets_extra import ensure_dataset; "
            "ensure_dataset(sys.argv[1], Path(sys.argv[2]), delete_archive=True)"
        )
        subprocess.run(
            [sys.executable, "-u", "-c", code, ds, str(datasets_dir)],
            cwd=str(extracted_dir),
            env=env,
            check=True,
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Chạy Stage 8 baseline package cục bộ trên Windows GPU (8 GB VRAM).")
    ap.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR, help=r"Thư mục chứa dataset (mặc định D:\sc203_datasets)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help=r"Thư mục làm việc/scratch (mặc định D:\sc203_work)")
    ap.add_argument("--arch", choices=("b14", "s14", "both"), default="b14", help="Backbone cần chạy: b14, s14 hoặc both")
    ap.add_argument("--bootstrap", type=int, default=10_000, help="Số lần resample bootstrap ghép cặp (mặc định 10000)")
    ap.add_argument("--only", nargs="*", default=None, help="Tập con lớp để kiểm thử nhanh, vd: mvtec_ad/bottle visa/candle")
    ap.add_argument("--arms", nargs="+", default=None, help="Tập con method id cần chạy (mặc định: tất cả)")
    ap.add_argument("--skip-tests", action="store_true", help="Bỏ qua bước pytest trước khi chạy GPU")
    ap.add_argument("--no-tier0", action="store_true", help="Không chạy lại tier0_tables_figs.py sau khi hoàn tất")
    ap.add_argument("--gpu-label", type=str, default=None, help="Nhãn thư mục GPU (mặc định suy từ tên GPU, vd: rtx5050)")
    ap.add_argument("--extract-batch", type=int, default=None, help="Ghi đè batch_size trích đặc trưng (mặc định --low-vram dùng 2)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()

    with timed_step("Preflight (PyTorch / CUDA / sm_120 / timm / ổ đĩa)"):
        pf = preflight(args.datasets_dir, args.work_dir)
        if not LOCK_MANIFEST.is_file():
            raise FileNotFoundError(f"Thiếu file khóa Stage 4: {LOCK_MANIFEST}")
        lock_sha_before = _file_sha256(LOCK_MANIFEST)
        arch_runs = resolve_arch_runs(args.arch, args.arms)
        if not args.gpu_label:
            args.gpu_label = gpu_label_from_name(pf["gpu_name"])
        print(
            f"[PREFLIGHT OK] GPU={pf['gpu_name']} ({pf['compute_capability']}, {pf['vram_gb']:.1f} GiB VRAM) | "
            f"torch={pf['torch_version']} CUDA={pf['cuda_version']} | label={args.gpu_label} | "
            f"trống: datasets={pf['datasets_free_gb']:.1f} GiB, work={pf['work_free_gb']:.1f} GiB",
            flush=True,
        )

    _ensure_repo_on_sys_path()
    from sc203_bplus.build_colab_bundle import build_bundle
    from sc203_bplus.runners.stage8_baselines import stage8_out_dirname

    with timed_step("Đóng gói & giải nén bundle (byte-exact locked core)"):
        bundle_zip = build_bundle(profile="stage8-baselines")
        bundle_sha = _file_sha256(bundle_zip)
        extracted_dir = args.work_dir / f"work_{bundle_sha[:12]}"
        safe_extract_zip(bundle_zip, extracted_dir)
        env = make_subprocess_env(extracted_dir, LOCK_MANIFEST, args.work_dir / "tmp")
        ver_before = verify_extracted_core_hashes(extracted_dir, LOCK_MANIFEST, env)
        rt = ver_before["runtime"]
        out_dirname = stage8_out_dirname(rt["gpu_tier"], args.gpu_label)
        out_dir = PKG_DIR / "results" / "baseline_package_v1" / "raw_csv" / out_dirname
        print(
            f"[CORE OK] {ver_before['n_core_files_verified']}/12 file lõi khớp SHA-256 | "
            f"extracted={extracted_dir} | out_dir={out_dir}",
            flush=True,
        )

    if not args.skip_tests:
        with timed_step("Chạy unit tests trong bản giải nén (Stage 8 + Stage 7)"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "sc203_bplus/tests/test_stage8_baselines.py",
                    "sc203_bplus/tests/test_stage7_v3_optim.py",
                ],
                cwd=str(extracted_dir),
                env=env,
                check=True,
            )

    with timed_step("Kiểm tra / chuẩn bị dữ liệu Dev-27 (MVTec AD + VisA)"):
        ensure_dev27_datasets(args.datasets_dir, extracted_dir, env)

    paths = {
        "datasets_dir": args.datasets_dir,
        "manifests_dir": extracted_dir / "manifests",
        "out_dir": out_dir,
    }
    for run_arch, run_arms in arch_runs:
        with timed_step(f"Chạy Stage 8 baselines (arch={run_arch})"):
            cmd = build_runner_cmd(args, paths, arch=run_arch, arms=run_arms)
            print(f">>> Running: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(extracted_dir), env=env, check=True)

    with timed_step("Hậu kiểm stage4_lock_manifest.json & 12 file lõi"):
        if _file_sha256(LOCK_MANIFEST) != lock_sha_before:
            raise RuntimeError("CẢNH BÁO: stage4_lock_manifest.json đã bị thay đổi trong lúc chạy!")
        ver_after = verify_extracted_core_hashes(extracted_dir, LOCK_MANIFEST, env)
        print(f"[VERIFY OK] {ver_after['n_core_files_verified']}/12 file lõi nguyên vẹn | kết quả tại {out_dir}", flush=True)
        if out_dir.is_dir():
            for p in sorted(out_dir.glob("*.csv")) + sorted(out_dir.glob("*.json")):
                print(f"  {p.name}  {p.stat().st_size / 1024:.1f} KiB  SHA-256={_file_sha256(p)[:16]}...", flush=True)

    if not args.no_tier0:
        with timed_step("Dựng lại bảng & hình Tier-0 tại repo"):
            from sc203_bplus.baselines import tier0_tables_figs

            tier0_tables_figs.main(["--stage8-dir", str(out_dir)])

    print(f"\n[HOÀN TẤT] Tổng thời gian: {_format_elapsed(time.perf_counter() - t_total)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
