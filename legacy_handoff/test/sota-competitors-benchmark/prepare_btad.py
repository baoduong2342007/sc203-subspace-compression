"""Download, verify (SHA-256), and build locked frozen manifests + 224x224 mask caches for BTAD."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from common import (
    ROOT,
    load_manifest,
    save_json,
    start_device,
)
from metrics_ext import ExtendedLocalization
from patchcore_budget.datasets import resolve_dataset_path, validate_manifest
from patchcore_budget.io import sha256

BTAD_URL = "https://avires.dimi.uniud.it/papers/btad/btad.zip"
BTAD_ZIP_SHA256 = "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a"
BTAD_CATEGORIES = ("01", "02", "03")
BTAD_DIR = ROOT / "data" / "btad"
IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg"}


def download_btad_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        with zip_path.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        if digest == BTAD_ZIP_SHA256:
            print(f"Found verified {zip_path} (SHA-256 ok)", flush=True)
            return
        print(f"Checksum mismatch on {zip_path} ({digest}), re-downloading...", flush=True)
        zip_path.unlink()

    tmp_path = zip_path.with_suffix(".zip.part")
    t0 = perf_counter()
    print(f"Downloading {BTAD_URL} -> {zip_path} ...", flush=True)
    subprocess.run(
        ["curl.exe", "-L", "--fail", "--retry", "3", "-C", "-", "--connect-timeout", "30", "-o", str(tmp_path), BTAD_URL],
        check=True,
    )
    with tmp_path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != BTAD_ZIP_SHA256:
        raise ValueError(f"BTAD zip SHA-256 mismatch: {digest} != {BTAD_ZIP_SHA256}")
    tmp_path.replace(zip_path)
    print(f"Downloaded & verified BTAD in {perf_counter() - t0:.1f}s", flush=True)


def extract_btad_zip(zip_path: Path, raw_root: Path) -> Path:
    ds_root = raw_root / "BTech_Dataset_transformed"
    if (ds_root / "01").is_dir() and (ds_root / "02").is_dir() and (ds_root / "03").is_dir():
        print(f"Found extracted BTAD at {ds_root}", flush=True)
        return ds_root
    raw_root.mkdir(parents=True, exist_ok=True)
    raw_res = raw_root.resolve()
    with ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (raw_res / info.filename).resolve()
            if not target.is_relative_to(raw_res):
                raise ValueError(f"Unsafe zip member: {info.filename}")
        zf.extractall(raw_root)
    if not (ds_root / "01").is_dir():
        # Check if extracted without top folder
        if (raw_root / "01").is_dir():
            return raw_root
        raise FileNotFoundError(f"Could not locate BTAD categories under {raw_root}")
    return ds_root


def build_manifests_and_caches(ds_root: Path, raw_root: Path) -> None:
    raw_res = raw_root.resolve()
    for cat in BTAD_CATEGORIES:
        manifest_path = BTAD_DIR / "manifests" / f"{cat}.json"
        npz_path = BTAD_DIR / "cache" / cat / "test.npz"
        if manifest_path.exists() and npz_path.exists():
            continue

        cat_dir = ds_root / cat
        train_imgs = sorted(p for p in (cat_dir / "train" / "ok").iterdir() if p.suffix.lower() in IMG_EXTS)
        test_ok = sorted(p for p in (cat_dir / "test" / "ok").iterdir() if p.suffix.lower() in IMG_EXTS)
        test_ko = sorted(p for p in (cat_dir / "test" / "ko").iterdir() if p.suffix.lower() in IMG_EXTS)
        gt_by_stem = {
            p.stem: p for p in (cat_dir / "ground_truth" / "ko").iterdir() if p.suffix.lower() in IMG_EXTS
        }

        n_train = len(train_imgs)
        cal_count = min(n_train - 1, max(1, int(round(n_train * 0.20))))
        cal_idx = set(np.random.default_rng(42).permutation(n_train)[:cal_count].tolist())

        records = []
        for idx, p in enumerate(train_imgs):
            rel = p.resolve().relative_to(raw_res).as_posix()
            records.append({
                "image_id": rel,
                "path": rel,
                "split": "calibration" if idx in cal_idx else "build",
            })

        test_items = [(0, p, None) for p in test_ok] + [(1, p, gt_by_stem[p.stem]) for p in test_ko]
        labels = np.zeros(len(test_items), dtype=np.int64)
        masks = np.zeros((len(test_items), 224, 224), dtype=bool)
        test_ids = []
        fallback = 0
        zero_gt = 0
        for idx, (lbl, img_p, mask_p) in enumerate(test_items):
            img_rel = img_p.resolve().relative_to(raw_res).as_posix()
            labels[idx] = lbl
            test_ids.append(img_rel)
            mask_rel = None
            if lbl:
                mask_rel = mask_p.resolve().relative_to(raw_res).as_posix()
                with Image.open(mask_p) as m_img:
                    raw_arr = np.asarray(m_img.convert("L")) > 0
                    resized = np.asarray(m_img.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0
                if not resized.any():
                    if not raw_arr.any():
                        zero_gt += 1
                    else:
                        pixels = np.zeros((224, 224), dtype=bool)
                        ys, xs = np.nonzero(raw_arr)
                        pixels[ys * 224 // raw_arr.shape[0], xs * 224 // raw_arr.shape[1]] = True
                        resized = pixels
                        fallback += 1
                masks[idx] = resized
            records.append({
                "image_id": img_rel,
                "path": img_rel,
                "split": "test",
                "label": lbl,
                "mask": mask_rel,
            })

        doc = {
            "schema_version": 1,
            "dataset": "btad",
            "category": cat,
            "split_seed": 42,
            "calibration_fraction": 0.20,
            "coverage_fallback_masks": fallback,
            "zero_gt_masks": zero_gt,
            "records": records,
        }
        validate_manifest(doc)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, labels=labels, masks=masks, image_ids=np.asarray(test_ids))
        tmp_npz.replace(npz_path)
        save_json(manifest_path, doc)
        print(
            f"[BTAD cache] cat={cat} | build={n_train - cal_count:3d} | cal={cal_count:3d} "
            f"| test={len(test_items):3d} (bad={int(labels.sum()):3d}) | fallback={fallback} | zero_gt={zero_gt}",
            flush=True,
        )


def verify_btad() -> None:
    device = start_device()
    summary = {}
    for cat in BTAD_CATEGORIES:
        mpath = BTAD_DIR / "manifests" / f"{cat}.json"
        doc = load_manifest(mpath)
        fp = sha256(mpath)
        with np.load(BTAD_DIR / "cache" / cat / "test.npz", allow_pickle=False) as z:
            masks = z["masks"].astype(bool)
            labels = z["labels"].astype(np.int64)
        valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
        ev = ExtendedLocalization(masks[valid_loc]).on_device(device)
        summary[cat] = {
            "manifest_sha256": fp,
            "build": sum(1 for r in doc["records"] if r["split"] == "build"),
            "calibration": sum(1 for r in doc["records"] if r["split"] == "calibration"),
            "test": len(labels),
            "test_anomalous": int(labels.sum()),
            "valid_loc_test": int(valid_loc.sum()),
            "regions": ev.region_count,
            "small_regions": ev.small_count,
        }
        print(f"  Verified BTAD {cat}: {summary[cat]}", flush=True)
    save_json(BTAD_DIR / "manifest_summary.json", summary)


def main():
    zip_path = BTAD_DIR / "btad.zip"
    raw_root = BTAD_DIR / "raw"
    download_btad_zip(zip_path)
    ds_root = extract_btad_zip(zip_path, raw_root)
    build_manifests_and_caches(ds_root, raw_root)
    verify_btad()


if __name__ == "__main__":
    main()
