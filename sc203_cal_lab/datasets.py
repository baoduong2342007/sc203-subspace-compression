"""Dataset downloaders (MVTec AD + VisA), locked manifest loader, and zero-leakage split helpers."""

from __future__ import annotations

from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import MVTEC_CATEGORIES, VISA_CATEGORIES

DATASET_SOURCES = {
    "mvtec_ad": {
        "primary_url": "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
        "fallback_hf_repo": "ProgrammerGnome/MVTecAD",
        "fallback_hf_file": "mvtec_anomaly_detection.tar.xz",
        "archive_name": "mvtec_anomaly_detection.tar.xz",
        "categories": MVTEC_CATEGORIES,
        "preprocessing": "center-crop",
    },
    "visa": {
        "primary_url": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
        "sha256": "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
        "archive_name": "VisA_20220922.tar",
        "categories": VISA_CATEGORIES,
        "preprocessing": "full-frame",
    },
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def download_file_resumable(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Download file via curl with resume + optional SHA-256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_sha256 is None or file_sha256(dest) == expected_sha256:
            return dest
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(
        ["curl", "-fL", "--retry", "4", "--retry-delay", "3", "-C", "-", "--connect-timeout", "30", "-o", str(tmp), url],
        check=True,
    )
    if expected_sha256 is not None:
        actual = file_sha256(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    tmp.replace(dest)
    return dest


def safe_extract_archive(archive: Path, out_dir: Path) -> None:
    """Safely extract .zip / .tar / .tar.gz / .tar.xz with path-traversal protection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_res = out_dir.resolve()
    name = archive.name.lower()
    if name.endswith(".zip"):
        with ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                target = (out_res / info.filename).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe zip member: {info.filename}")
            zf.extractall(out_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                target = (out_res / member.name).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe tar member: {member.name}")
            tf.extractall(out_dir)


def ensure_dataset(
    name: str,
    datasets_root: Path,
    *,
    drive_archive_dir: Path | None = None,
    delete_archive: bool = True,
) -> Path:
    """Ensure dataset is extracted under `datasets_root/<name>`, checking Drive cache before downloading."""
    if name not in DATASET_SOURCES:
        raise ValueError(f"Unsupported Dev dataset: {name}. Allowed: {tuple(DATASET_SOURCES.keys())}")
    spec = DATASET_SOURCES[name]
    ds_dir = datasets_root / name
    sentinel = ds_dir / ".EXTRACTED_OK"
    if sentinel.exists():
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    archive_name = spec["archive_name"]

    # Check optional Drive archive directory first
    if drive_archive_dir is not None:
        drive_cand = drive_archive_dir / archive_name
        if drive_cand.exists():
            safe_extract_archive(drive_cand, ds_dir)
            sentinel.write_text("ok\n", encoding="utf-8")
            return ds_dir

    archive = datasets_root / archive_name
    local_delete = delete_archive
    try:
        download_file_resumable(spec["primary_url"], archive, spec.get("sha256"))
    except Exception:
        if "fallback_hf_repo" not in spec:
            raise
        from huggingface_hub import hf_hub_download
        dl = hf_hub_download(
            repo_id=spec["fallback_hf_repo"],
            filename=spec["fallback_hf_file"],
            repo_type="dataset",
        )
        archive = Path(dl)
        local_delete = False  # never delete HF hub cache

    safe_extract_archive(archive, ds_dir)
    if local_delete and archive.exists():
        archive.unlink()
    sentinel.write_text("ok\n", encoding="utf-8")
    return ds_dir


def _resize_mask_with_fallback(mask_path: Path, size_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Load binary mask, resize with NEAREST + tiny-defect coverage fallback, matching SC203."""
    h, w = size_hw
    with Image.open(mask_path) as m_img:
        raw_arr = np.asarray(m_img.convert("L")) > 0
        orig_frac = float(raw_arr.mean())
        resized = np.asarray(m_img.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 0
    if raw_arr.any() and not resized.any():
        pixels = np.zeros((h, w), dtype=bool)
        ys, xs = np.nonzero(raw_arr)
        pixels[ys * h // raw_arr.shape[0], xs * w // raw_arr.shape[1]] = True
        resized = pixels
    return resized, orig_frac


def load_locked_manifest_split(
    manifest_path: Path,
    raw_root: Path,
    *,
    mask_size: tuple[int, int] = (224, 224),
) -> dict:
    """Load locked SC203 manifest preserving exact SHA-256 and build/calibration/test splits."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = sha256(manifest_path.read_bytes()).hexdigest()
    records = doc["records"]
    ds_name = str(doc.get("dataset", "unknown"))

    # Build a fast path resolver cache for nested extracted roots
    nested_root: Path | None = None
    if records:
        first_rel = records[0]["path"]
        if not (raw_root / first_rel).exists():
            tail = Path(first_rel).name
            posix_rel = Path(first_rel).as_posix()
            for cand in raw_root.rglob(tail):
                if cand.as_posix().endswith(posix_rel):
                    nested_root = Path(cand.as_posix()[: -len(posix_rel)].rstrip("/"))
                    break

    def _resolve(rel: str) -> Path:
        p = raw_root / rel
        if p.exists():
            return p
        if nested_root is not None:
            p2 = nested_root / rel
            if p2.exists():
                return p2
        parts = Path(rel).parts
        for cand in raw_root.rglob(parts[-1]):
            if cand.as_posix().endswith(Path(rel).as_posix()):
                return cand
        raise FileNotFoundError(f"Could not resolve {rel} under {raw_root}")

    splits: dict[str, dict] = {}
    for split_name in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split_name]
        splits[split_name] = {
            "paths": [_resolve(r["path"]) for r in sub],
            "ids": [r["image_id"] for r in sub],
            "records": sub,
        }

    test_recs = splits["test"]["records"]
    labels = np.asarray([int(r.get("label", 0)) for r in test_recs], dtype=np.int64)
    masks = np.zeros((len(test_recs), mask_size[0], mask_size[1]), dtype=bool)
    orig_mask_paths: list[Path | None] = [None] * len(test_recs)

    for idx, r in enumerate(test_recs):
        if labels[idx] == 1 and r.get("mask"):
            mp = _resolve(r["mask"])
            orig_mask_paths[idx] = mp
            masks[idx], _ = _resize_mask_with_fallback(mp, mask_size)

    return {
        "dataset": ds_name,
        "category": str(doc["category"]),
        "preprocessing": DATASET_SOURCES[ds_name]["preprocessing"] if ds_name in DATASET_SOURCES else "full-frame",
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
        "orig_mask_paths": orig_mask_paths,
    }


def make_resplit_indices(
    n_build: int,
    n_cal: int,
    *,
    split_seed: int,
    cal_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic secondary 80/20 re-split over combined normal pool `[0 .. n_build + n_cal - 1]` (R1)."""
    n_total = int(n_build) + int(n_cal)
    if n_total < 2:
        raise ValueError("Need at least 2 normal images to re-split")
    if cal_fraction is None:
        cal_count = int(n_cal)
    else:
        cal_count = int(round(n_total * float(cal_fraction)))
    cal_count = min(n_total - 1, max(1, cal_count))
    perm = np.random.default_rng(int(split_seed)).permutation(n_total)
    cal_idx = np.sort(perm[:cal_count])
    build_idx = np.sort(perm[cal_count:])
    return build_idx, cal_idx


def make_nested_subsets(
    n_total: int,
    sizes: tuple[int, ...],
    *,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    """Nested deterministic image-level subsets for R2 scarcity (deduplicated, sorted indices)."""
    perm = np.random.default_rng(int(seed)).permutation(int(n_total))
    out: dict[int, np.ndarray] = {}
    for s in sorted(set(int(x) for x in sizes)):
        if s <= 0:
            raise ValueError(f"Subset size must be positive, got {s}")
        if s <= n_total:
            out[s] = np.sort(perm[:s])
    return out


def split_cal_fit_and_threshold(
    n_cal: int,
    *,
    fit_fraction: float = 0.60,
    seed: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent deterministic image-level split within locked `calibration` for R4 deployment thresholding.

    Strictly disjoint: `cal_fit` fits route statistics; `cal_threshold` estimates the conformal threshold.
    """
    n = int(n_cal)
    if n < 2:
        return np.arange(n, dtype=np.int64), np.zeros(0, dtype=np.int64)
    n_fit = min(n - 1, max(1, int(round(n * float(fit_fraction)))))
    perm = np.random.default_rng(int(seed)).permutation(n)
    fit_idx = np.sort(perm[:n_fit])
    thr_idx = np.sort(perm[n_fit:])
    return fit_idx, thr_idx
