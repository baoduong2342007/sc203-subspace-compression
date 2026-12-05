"""Lock frozen experimental protocol and prepare official VisA 1cls splits & 224x224 mask caches."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
from PIL import Image
import requests

from common import (
    CG_MIX_DIR,
    HYBRID_DIR,
    ROOT,
    VISA_CATEGORIES,
    VISA_DIR,
    load_visa_split,
    save_json,
    start_device,
)
from metrics_ext import ExtendedLocalization
from patchcore_budget.datasets import validate_manifest
from patchcore_budget.io import sha256

VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_TAR_SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"


def lock_frozen_protocol() -> Path:
    dest = ROOT / "frozen_protocol.json"
    if dest.exists():
        print(f"Protocol already locked at {dest}", flush=True)
        return dest

    code_files = {
        "cg_mix.py": CG_MIX_DIR / "cg_mix.py",
        "advanced.py": HYBRID_DIR / "src" / "advanced" / "advanced.py",
        "benchmark_ensemble.py": HYBRID_DIR / "benchmark_ensemble.py",
        "foundation_heads.py": HYBRID_DIR / "foundation_heads.py",
        "search_50.py": HYBRID_DIR / "search_50.py",
    }
    doc = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Frozen zero-tuning protocol prior to VisA 12-class download/evaluation and 5-seed synchronization",
        "seeds": [0, 1, 2, 3, 4],
        "official_models": {
            "flagship_primary": ["hybrid-agreement-compact", "mix-dino"],
            "ultra_compact_flagship": ["cg-mix-b+c+d"],
            "companions": ["mix-all", "hybrid-compact-mid"],
            "policy_search_ablation": ["compact__fine-context"],
        },
        "preprocessing": {
            "mvtec_ad": "center_crop_views (WRN: resize 256 -> crop 224; DINO: resize 448 -> crop 392)",
            "kolektor_sdd2": "full_frame_views (WRN: resize 224x224; DINO: resize 392x392)",
            "visa": "full_frame_views (WRN: resize 224x224; DINO: resize 392x392)",
        },
        "split_protocol": {
            "calibration_fraction": 0.20,
            "calibration_split_seed": 0,
            "mask_size": [224, 224],
            "small_area_threshold": 0.005,
        },
        "algorithm_sha256": {name: sha256(p) for name, p in code_files.items()},
    }
    save_json(dest, doc)
    print(f"Locked frozen protocol at {dest}", flush=True)
    return dest


def download_visa_tar(tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    if tar_path.exists():
        with tar_path.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        if digest == VISA_TAR_SHA256:
            print(f"Found verified {tar_path} (SHA-256 ok)", flush=True)
            return
        print(f"Existing {tar_path} checksum mismatch ({digest}), re-downloading...", flush=True)
        tar_path.unlink()

    tmp_path = tar_path.with_suffix(".tar.part")
    existing = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    t0 = perf_counter()
    with requests.get(VISA_URL, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            tmp_path.unlink(missing_ok=True)
            existing = 0
            resp_full = requests.get(VISA_URL, stream=True, timeout=60)
            resp_full.raise_for_status()
            resp = resp_full
        elif existing > 0 and resp.status_code != 206:
            existing = 0
            tmp_path.unlink(missing_ok=True)
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0)) + existing
        mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
        downloaded = existing if mode == "ab" else 0
        last_report = downloaded
        with tmp_path.open(mode) as out:
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 100 * 1024 * 1024:
                    elapsed = max(perf_counter() - t0, 1e-6)
                    speed = (downloaded - existing) / 1048576.0 / elapsed
                    pct = (100.0 * downloaded / total) if total else 0.0
                    print(
                        f"  downloaded {downloaded / 1048576:.1f} / {total / 1048576:.1f} MiB "
                        f"({pct:.1f}%, {speed:.1f} MiB/s)",
                        flush=True,
                    )
                    last_report = downloaded

    with tmp_path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != VISA_TAR_SHA256:
        raise ValueError(f"VisA tar SHA-256 mismatch: {digest} != {VISA_TAR_SHA256}")
    tmp_path.replace(tar_path)
    print(f"Downloaded & verified {tar_path} in {perf_counter() - t0:.1f}s", flush=True)


def extract_visa_tar(tar_path: Path, raw_root: Path) -> Path:
    split_csv_candidates = list(raw_root.glob("**/split_csv/1cls.csv")) if raw_root.exists() else []
    if split_csv_candidates:
        print(f"Found extracted VisA at {split_csv_candidates[0].parent.parent}", flush=True)
        return split_csv_candidates[0]

    raw_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {tar_path} -> {raw_root} ...", flush=True)
    raw_resolved = raw_root.resolve()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            target = (raw_resolved / member.name).resolve()
            if not target.is_relative_to(raw_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tf.extractall(raw_root)
    split_csv_candidates = list(raw_root.glob("**/split_csv/1cls.csv"))
    if not split_csv_candidates:
        raise FileNotFoundError(f"Could not locate split_csv/1cls.csv under {raw_root}")
    return split_csv_candidates[0]


def build_manifests_and_caches(split_csv: Path, raw_root: Path) -> None:
    dataset_base = split_csv.parent.parent  # Folder containing Data folders referenced in 1cls.csv
    rows_by_cat: dict[str, list[tuple[str, str, str, str]]] = {c: [] for c in VISA_CATEGORIES}
    with split_csv.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if [h.strip() for h in header] != ["object", "split", "label", "image", "mask"]:
            raise ValueError(f"Unexpected 1cls.csv header: {header}")
        for cat, split, label, image_rel, mask_rel in reader:
            if cat not in rows_by_cat:
                raise ValueError(f"Unexpected VisA category: {cat}")
            rows_by_cat[cat].append((split.strip(), label.strip(), image_rel.strip(), mask_rel.strip()))

    for cat in VISA_CATEGORIES:
        manifest_path = VISA_DIR / "manifests" / f"{cat}.json"
        npz_path = VISA_DIR / "cache" / cat / "test.npz"
        if manifest_path.exists() and npz_path.exists():
            continue

        cat_rows = rows_by_cat[cat]
        train_rows = sorted(
            [r for r in cat_rows if r[0] == "train"],
            key=lambda x: x[2],
        )
        if not all(r[1] == "normal" for r in train_rows):
            raise ValueError(f"Unexpected non-normal sample in VisA train split for {cat}")
        test_rows = sorted(
            [r for r in cat_rows if r[0] == "test"],
            key=lambda x: (0 if x[1] == "normal" else 1, x[2]),
        )

        n_train = len(train_rows)
        cal_count = min(n_train - 1, max(1, int(round(n_train * 0.20))))
        cal_idx = set(np.random.default_rng(0).permutation(n_train)[:cal_count].tolist())

        records = []
        for idx, (_, _, img_rel, _) in enumerate(train_rows):
            img_abs = (dataset_base / img_rel).resolve()
            rel_posix = img_abs.relative_to(raw_root.resolve()).as_posix()
            records.append({
                "image_id": rel_posix,
                "path": rel_posix,
                "split": "calibration" if idx in cal_idx else "build",
            })

        labels = np.zeros(len(test_rows), dtype=np.int64)
        masks = np.zeros((len(test_rows), 224, 224), dtype=bool)
        test_ids = []
        fallback_count = 0
        for idx, (_, label_str, img_rel, mask_rel) in enumerate(test_rows):
            img_abs = (dataset_base / img_rel).resolve()
            img_posix = img_abs.relative_to(raw_root.resolve()).as_posix()
            is_def = 1 if label_str != "normal" else 0
            labels[idx] = is_def
            test_ids.append(img_posix)
            mask_posix = None
            if is_def:
                if not mask_rel:
                    raise ValueError(f"Missing mask for anomalous test sample {img_rel}")
                mask_abs = (dataset_base / mask_rel).resolve()
                mask_posix = mask_abs.relative_to(raw_root.resolve()).as_posix()
                with Image.open(mask_abs) as m_img:
                    raw_arr = np.asarray(m_img.convert("L")) > 0
                    resized = np.asarray(m_img.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0
                if not resized.any():
                    if not raw_arr.any():
                        raise ValueError(f"All-zero VisA ground truth mask: {mask_abs}")
                    pixels = np.zeros((224, 224), dtype=bool)
                    ys, xs = np.nonzero(raw_arr)
                    pixels[ys * 224 // raw_arr.shape[0], xs * 224 // raw_arr.shape[1]] = True
                    resized = pixels
                    fallback_count += 1
                masks[idx] = resized
            records.append({
                "image_id": img_posix,
                "path": img_posix,
                "split": "test",
                "label": is_def,
                "mask": mask_posix,
            })

        doc = {
            "schema_version": 1,
            "dataset": "visa",
            "category": cat,
            "split_csv": split_csv.relative_to(raw_root.resolve()).as_posix(),
            "split_seed": 0,
            "calibration_fraction": 0.20,
            "coverage_fallback_masks": fallback_count,
            "records": records,
        }
        validate_manifest(doc)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, labels=labels, masks=masks, image_ids=np.asarray(test_ids))
        tmp_npz.replace(npz_path)
        save_json(manifest_path, doc)
        print(
            f"[VisA cache] {cat:11s} | build={n_train - cal_count:3d} | cal={cal_count:3d} "
            f"| test={len(test_rows):4d} (bad={int(labels.sum()):3d}) | fallback={fallback_count}",
            flush=True,
        )


def verify_all_splits() -> None:
    device = start_device()
    tot_b = tot_c = tot_t = tot_bad = tot_reg = tot_small = 0
    for cat in VISA_CATEGORIES:
        sp = load_visa_split(cat)
        ev = ExtendedLocalization(sp["masks"]).on_device(device)
        nb = len(sp["splits"]["build"]["paths"])
        nc = len(sp["splits"]["calibration"]["paths"])
        nt = len(sp["labels"])
        nbad = int(sp["labels"].sum())
        tot_b += nb
        tot_c += nc
        tot_t += nt
        tot_bad += nbad
        tot_reg += ev.region_count
        tot_small += ev.small_count
        print(
            f"  verified {cat:11s}: sha={sp['manifest_sha256'][:10]} build={nb:3d} cal={nc:3d} "
            f"test={nt:4d} (bad={nbad:3d}) regions={ev.region_count:3d} small={ev.small_count:3d}",
            flush=True,
        )
    print(
        f"VisA TOTAL (12 classes): build={tot_b}, cal={tot_c}, test={tot_t} (bad={tot_bad}), "
        f"regions={tot_reg}, small_regions={tot_small}",
        flush=True,
    )


def main():
    lock_frozen_protocol()
    tar_path = VISA_DIR / "VisA_20220922.tar"
    raw_root = VISA_DIR / "raw"
    download_visa_tar(tar_path)
    split_csv = extract_visa_tar(tar_path, raw_root)
    build_manifests_and_caches(split_csv, raw_root)
    verify_all_splits()


if __name__ == "__main__":
    main()
