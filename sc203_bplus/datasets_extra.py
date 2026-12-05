"""Dataset downloaders (all 6 HTTP-200 verified sources), manifest verifiers, and MVTec AD 2 TIFF exporter."""

from __future__ import annotations

from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_GEOMETRY_BY_PREPROCESSING = {
    "full-frame": "full-frame-v1",
    "center-crop": "center-crop-v1",
}


def expected_mask_geometry(dataset: str) -> str:
    """Return canonical mask geometry tag for a dataset (e.g. 'center-crop-v1' for mvtec_ad)."""
    pp = DATASET_SOURCES[dataset]["preprocessing"] if dataset in DATASET_SOURCES else "full-frame"
    return MASK_GEOMETRY_BY_PREPROCESSING[pp]


def validate_npz_mask_geometry(z, dataset: str, path: Path) -> None:
    """Reject stale pre-patch MVTec AD `.npz` caches while keeping legacy full-frame VisA/blind caches valid."""
    expected = expected_mask_geometry(dataset)
    actual = str(z["mask_geometry"].item()) if "mask_geometry" in z else None
    if expected == "center-crop-v1":
        if actual != expected:
            raise ValueError(
                f"Stale or untagged MVTec AD cache {path}: mask_geometry={actual!r}, expected {expected!r}. "
                "Re-run Stage 1 (with patched MVTec center-crop masks) before running bootstrap/re-audit."
            )
        if "valid_loc" not in z and "labels" not in z:
            raise ValueError(
                f"Missing valid_loc/labels metadata in {path} for {dataset}; re-generate cache."
            )
    elif actual is not None and actual != expected:
        raise ValueError(
            f"Unexpected mask_geometry in {path} for {dataset}: got {actual!r}, expected {expected!r}."
        )

# Verified HTTP-200 direct download URLs (tested 2026-12-04)
DATASET_SOURCES = {
    "mvtec_ad": {
        "primary_url": "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
        "fallback_hf_repo": "ProgrammerGnome/MVTecAD",
        "fallback_hf_file": "mvtec_anomaly_detection.tar.xz",
        "archive_name": "mvtec_anomaly_detection.tar.xz",
        "categories": (
            "bottle", "cable", "capsule", "carpet", "grid",
            "hazelnut", "leather", "metal_nut", "pill", "screw",
            "tile", "toothbrush", "transistor", "wood", "zipper",
        ),
        "preprocessing": "center-crop",
    },
    "visa": {
        "primary_url": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
        "sha256": "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
        "archive_name": "VisA_20220922.tar",
        "categories": (
            "candle", "capsules", "cashew", "chewinggum",
            "fryum", "macaroni1", "macaroni2", "pcb1",
            "pcb2", "pcb3", "pcb4", "pipe_fryum",
        ),
        "preprocessing": "full-frame",
    },
    "btad": {
        "primary_url": "https://avires.dimi.uniud.it/papers/btad/btad.zip",
        "sha256": "461c9387e515bfed41ecaae07c50cf6b10def647b36c9e31d239ab2736b10d2a",
        "archive_name": "btad.zip",
        "categories": ("01", "02", "03"),
        "preprocessing": "full-frame",
    },
    "mpdd": {
        "primary_url": "https://huggingface.co/datasets/meksamiao/mpdd/resolve/main/MPDD.zip",
        "fallback_hf_repo": "meksamiao/mpdd",
        "fallback_hf_file": "MPDD.zip",
        "archive_name": "MPDD.zip",
        "categories": (
            "bracket_black", "bracket_brown", "bracket_white",
            "connector", "metal_plate", "tubes",
        ),
        "preprocessing": "full-frame",
    },
    "mvtec_loco": {
        "hf_snapshot_repo": "Rafa612/mvtec_loco",
        "categories": (
            "breakfast_box", "juice_bottle", "pushpins",
            "screw_bag", "splicing_connectors",
        ),
        "preprocessing": "full-frame",
    },
    "mvtec_ad2": {
        "primary_url": "https://www.mydrive.ch/shares/163625/c79a666796c298c4cfd41eb727860759/download/466712769-1743429042/mvtec_ad_2.tar.gz",
        "archive_name": "mvtec_ad_2.tar.gz",
        "categories": (
            "can", "fabric", "fruit_jelly", "rice",
            "sheet_metal", "vial", "wallplugs", "walnuts",
        ),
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
    """Extract .zip / .tar / .tar.gz / .tar.xz safely (path traversal guarded)."""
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


def ensure_dataset(name: str, datasets_root: Path, *, delete_archive: bool = True) -> Path:
    """Download and extract dataset into datasets_root/<name> if not already present."""
    spec = DATASET_SOURCES[name]
    ds_dir = datasets_root / name
    sentinel = ds_dir / ".EXTRACTED_OK"
    if sentinel.exists():
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    if "hf_snapshot_repo" in spec:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=spec["hf_snapshot_repo"],
            repo_type="dataset",
            local_dir=str(ds_dir),
        )
        sentinel.write_text("ok\n", encoding="utf-8")
        return ds_dir

    archive = datasets_root / spec["archive_name"]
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
        delete_archive = False  # don't delete HF cache

    safe_extract_archive(archive, ds_dir)
    if delete_archive and archive.exists():
        archive.unlink()
    sentinel.write_text("ok\n", encoding="utf-8")
    return ds_dir


def preprocess_pil_image(
    im: Image.Image,
    size_hw: tuple[int, int],
    preprocessing: str = "full-frame",
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Apply exact deterministic spatial geometry matching `features.build_transform`."""
    h, w = int(size_hw[0]), int(size_hw[1])
    if preprocessing == "full-frame":
        return im.resize((w, h), resample)
    if preprocessing == "center-crop":
        res_h = round(h * 8 / 7)
        res_w = round(w * 8 / 7)
        resized = im.resize((res_w, res_h), resample)
        top = int(round((res_h - h) / 2.0))
        left = int(round((res_w - w) / 2.0))
        return resized.crop((left, top, left + w, top + h))
    raise ValueError(f"Unknown preprocessing: {preprocessing}")


def _resize_mask_with_fallback(
    mask_path: Path,
    size_hw: tuple[int, int],
    *,
    preprocessing: str = "full-frame",
) -> tuple[np.ndarray, float, bool]:
    """Load binary mask, apply exact image spatial geometry + pre-crop tiny-defect fallback.

    For `center-crop`, resizes to `round(size * 8/7)`, applies the tiny-defect coverage
    fallback in that pre-crop frame, and ONLY THEN applies `CenterCrop(size_hw)` so
    out-of-crop border defects remain empty instead of being resurrected inside the crop.

    Returns `(mask_bool, orig_area_frac, was_clipped_by_crop)`.
    """
    if preprocessing not in ("full-frame", "center-crop"):
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    h, w = int(size_hw[0]), int(size_hw[1])
    with Image.open(mask_path) as m_img:
        gray = m_img.convert("L")
        raw_arr = np.asarray(gray) > 0
        orig_frac = float(raw_arr.mean())
        if preprocessing == "full-frame":
            resized = np.asarray(gray.resize((w, h), Image.Resampling.NEAREST)) > 0
            if raw_arr.any() and not resized.any():
                pixels = np.zeros((h, w), dtype=bool)
                ys, xs = np.nonzero(raw_arr)
                pixels[ys * h // raw_arr.shape[0], xs * w // raw_arr.shape[1]] = True
                resized = pixels
            return resized, orig_frac, False

        res_h = round(h * 8 / 7)
        res_w = round(w * 8 / 7)
        resized_pre = np.asarray(gray.resize((res_w, res_h), Image.Resampling.NEAREST)) > 0
        if raw_arr.any() and not resized_pre.any():
            pixels = np.zeros((res_h, res_w), dtype=bool)
            ys, xs = np.nonzero(raw_arr)
            pixels[ys * res_h // raw_arr.shape[0], xs * res_w // raw_arr.shape[1]] = True
            resized_pre = pixels
        top = int(round((res_h - h) / 2.0))
        left = int(round((res_w - w) / 2.0))
        cropped = np.ascontiguousarray(resized_pre[top : top + h, left : left + w])
        clipped = bool(int(resized_pre.sum()) > int(cropped.sum()))
        return cropped, orig_frac, clipped


def load_locked_manifest_split(
    manifest_path: Path,
    raw_root: Path,
    *,
    mask_size: tuple[int, int] = (224, 224),
    preprocessing: str | None = None,
) -> dict:
    """Load an existing locked SC203 manifest (MVTec AD, VisA, BTAD) preserving exact SHA-256 & split."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = sha256(manifest_path.read_bytes()).hexdigest()
    records = doc["records"]
    ds_name = str(doc.get("dataset", "unknown"))
    pp = (
        preprocessing
        if preprocessing is not None
        else (DATASET_SOURCES[ds_name]["preprocessing"] if ds_name in DATASET_SOURCES else "full-frame")
    )
    if pp not in ("full-frame", "center-crop"):
        raise ValueError(f"Unknown preprocessing: {pp}")

    def _resolve(rel: str) -> Path:
        p = raw_root / rel
        if p.exists():
            return p
        # Handle nested root directories created by different extractors (e.g., VisA_20220922/ or BTech_Dataset_transformed/)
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
    n_defect_with_mask = 0
    n_defect_missing_mask = 0
    n_emptied_by_crop = 0
    n_clipped_by_crop = 0

    for idx, r in enumerate(test_recs):
        if labels[idx] == 1:
            if r.get("mask"):
                mp = _resolve(r["mask"])
                orig_mask_paths[idx] = mp
                m_arr, orig_frac, clipped = _resize_mask_with_fallback(mp, mask_size, preprocessing=pp)
                masks[idx] = m_arr
                n_defect_with_mask += 1
                if clipped:
                    n_clipped_by_crop += 1
                if orig_frac > 0.0 and not m_arr.any():
                    n_emptied_by_crop += 1
            else:
                n_defect_missing_mask += 1

    valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))

    return {
        "dataset": ds_name,
        "category": doc["category"],
        "preprocessing": pp,
        "mask_geometry": MASK_GEOMETRY_BY_PREPROCESSING[pp],
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
        "valid_loc": valid_loc,
        "mask_crop_audit": {
            "preprocessing": pp,
            "n_defect_with_mask": n_defect_with_mask,
            "n_defect_missing_mask": n_defect_missing_mask,
            "n_clipped_by_crop": n_clipped_by_crop,
            "n_emptied_by_crop": n_emptied_by_crop,
        },
        "orig_mask_paths": orig_mask_paths,
    }


def _find_category_dir(root: Path, category: str) -> Path:
    if (root / category).is_dir():
        return root / category
    for cand in root.rglob(category):
        if cand.is_dir() and (cand / "train").is_dir():
            return cand
    raise FileNotFoundError(f"Category {category} not found under {root}")


def load_mpdd_split(
    mpdd_root: Path,
    category: str,
    manifest_dir: Path,
    *,
    mask_size: tuple[int, int] = (224, 224),
    cal_fraction: float = 0.20,
    split_seed: int = 0,
) -> dict:
    """Create (once) and load locked manifest for MPDD (6 metal parts categories)."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifest_dir / f"{category}.json"
    cat_dir = _find_category_dir(mpdd_root, category)
    base_root = cat_dir.parent

    if not mpath.exists():
        train_imgs = sorted(p for p in (cat_dir / "train" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
        n_train = len(train_imgs)
        cal_count = min(n_train - 1, max(1, int(round(n_train * cal_fraction))))
        cal_idx = set(np.random.default_rng(split_seed).permutation(n_train)[:cal_count].tolist())
        records = []
        for idx, p in enumerate(train_imgs):
            rel = p.relative_to(base_root).as_posix()
            records.append({"image_id": rel, "path": rel, "split": "calibration" if idx in cal_idx else "build"})

        test_root = cat_dir / "test"
        gt_root = cat_dir / "ground_truth"
        for defect_dir in sorted(d for d in test_root.iterdir() if d.is_dir()):
            is_def = 0 if defect_dir.name == "good" else 1
            for img_p in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
                rel = img_p.relative_to(base_root).as_posix()
                mask_rel = None
                if is_def:
                    cand = gt_root / defect_dir.name / f"{img_p.stem}_mask.png"
                    if not cand.exists():
                        cand = gt_root / defect_dir.name / img_p.name
                    mask_rel = cand.relative_to(base_root).as_posix()
                records.append({"image_id": rel, "path": rel, "split": "test", "label": is_def, "mask": mask_rel})

        doc = {
            "schema_version": 1,
            "dataset": "mpdd",
            "category": category,
            "split_seed": split_seed,
            "calibration_fraction": cal_fraction,
            "records": records,
        }
        mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    return load_locked_manifest_split(mpath, base_root, mask_size=mask_size)


def load_mvtec_loco_split(
    loco_root: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (224, 224),
) -> dict:
    """Load MVTec LOCO AD keeping official train/validation/test split and structural vs logical defect tags."""
    cat_dir = _find_category_dir(loco_root, category)
    train_paths = sorted(p for p in (cat_dir / "train" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
    val_paths = sorted(p for p in (cat_dir / "validation" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)

    test_paths: list[Path] = []
    labels_list: list[int] = []
    defect_types: list[str] = []
    masks_list: list[np.ndarray] = []

    n_missing_gt_folders = 0
    for sub_name in ("good", "structural_anomalies", "logical_anomalies"):
        sub_dir = cat_dir / "test" / sub_name
        if not sub_dir.is_dir():
            continue
        is_def = 0 if sub_name == "good" else 1
        for img_p in sorted(p for p in sub_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            test_paths.append(img_p)
            labels_list.append(is_def)
            defect_types.append(sub_name)
            if is_def:
                # LOCO ground truth stores one or more mask PNGs per defect folder gt/<sub_name>/<stem>/*.png
                gt_folder = cat_dir / "ground_truth" / sub_name / img_p.stem
                union_mask = np.zeros(mask_size, dtype=bool)
                if gt_folder.is_dir():
                    for mp in sorted(p for p in gt_folder.iterdir() if p.suffix.lower() in IMG_EXTS):
                        rm, _, _ = _resize_mask_with_fallback(mp, mask_size, preprocessing="full-frame")
                        union_mask |= rm
                else:
                    n_missing_gt_folders += 1
                masks_list.append(union_mask)
            else:
                masks_list.append(np.zeros(mask_size, dtype=bool))

    labels_arr = np.asarray(labels_list, dtype=np.int64)
    masks_arr = np.stack(masks_list, axis=0)
    valid_loc = ~((labels_arr == 1) & (~masks_arr.reshape(len(labels_arr), -1).any(axis=1)))

    return {
        "dataset": "mvtec_loco",
        "category": category,
        "preprocessing": "full-frame",
        "mask_geometry": MASK_GEOMETRY_BY_PREPROCESSING["full-frame"],
        "n_missing_gt_folders": n_missing_gt_folders,
        "splits": {
            "build": {"paths": train_paths, "ids": [p.name for p in train_paths]},
            "calibration": {"paths": val_paths, "ids": [p.name for p in val_paths]},
            "test": {"paths": test_paths, "ids": [f"{dt}/{p.name}" for dt, p in zip(defect_types, test_paths)]},
        },
        "labels": labels_arr,
        "masks": masks_arr,
        "valid_loc": valid_loc,
        "defect_types": defect_types,
    }


def load_mvtec_ad2_split(
    ad2_root: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (224, 224),
) -> dict:
    """Load MVTec AD 2 official train/validation/test_public/test_private/test_private_mixed paths."""
    cat_dir = _find_category_dir(ad2_root, category)
    train_paths = sorted(p for p in (cat_dir / "train" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
    val_paths = sorted(p for p in (cat_dir / "validation" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)

    pub_good = sorted(p for p in (cat_dir / "test_public" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
    pub_bad = sorted(p for p in (cat_dir / "test_public" / "bad").iterdir() if p.suffix.lower() in IMG_EXTS)
    gt_bad_dir = cat_dir / "test_public" / "ground_truth" / "bad"

    pub_paths = pub_good + pub_bad
    pub_labels = np.asarray([0] * len(pub_good) + [1] * len(pub_bad), dtype=np.int64)
    pub_masks = np.zeros((len(pub_paths), mask_size[0], mask_size[1]), dtype=bool)
    for idx, img_p in enumerate(pub_bad):
        cand = gt_bad_dir / f"{img_p.stem}_mask.png"
        if not cand.exists():
            cand = gt_bad_dir / img_p.name
        pub_masks[len(pub_good) + idx], _, _ = _resize_mask_with_fallback(cand, mask_size, preprocessing="full-frame")

    priv_paths = sorted(p for p in (cat_dir / "test_private").rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS) if (cat_dir / "test_private").is_dir() else []
    priv_mixed_paths = sorted(p for p in (cat_dir / "test_private_mixed").rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS) if (cat_dir / "test_private_mixed").is_dir() else []
    valid_loc = ~((pub_labels == 1) & (~pub_masks.reshape(len(pub_labels), -1).any(axis=1)))

    return {
        "dataset": "mvtec_ad2",
        "category": category,
        "preprocessing": "full-frame",
        "splits": {
            "build": {"paths": train_paths},
            "calibration": {"paths": val_paths},
            "test_public": {"paths": pub_paths},
            "test_private": {"paths": priv_paths},
            "test_private_mixed": {"paths": priv_mixed_paths},
        },
        "labels": pub_labels,
        "masks": pub_masks,
        "valid_loc": valid_loc,
    }


def export_mvtec_ad2_tiff_maps(
    anomaly_maps: np.ndarray,
    image_paths: list[Path],
    out_dir: Path,
    *,
    binarize_threshold: float | None = None,
    bin_out_dir: Path | None = None,
) -> list[Path]:
    """Export MVTec AD 2 continuous float16 TIFF anomaly maps (and optional uint8 binary masks) at original image size."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    if binarize_threshold is not None and bin_out_dir is not None:
        bin_out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for amap, img_p in zip(anomaly_maps, image_paths, strict=True):
        with Image.open(img_p) as orig:
            orig_w, orig_h = orig.size
        # Resize continuous map back to exact original image dimensions
        t = torch.as_tensor(amap, dtype=torch.float32)[None, None]
        up = torch.nn.functional.interpolate(t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0].numpy()
        tiff_path = out_dir / f"{img_p.stem}.tiff"
        try:
            import tifffile
            tifffile.imwrite(str(tiff_path), up.astype(np.float16))
        except ImportError:
            Image.fromarray(up.astype(np.float32), mode="F").save(tiff_path)
        written.append(tiff_path)

        if binarize_threshold is not None and bin_out_dir is not None:
            bmask = ((up >= binarize_threshold).astype(np.uint8) * 255)
            Image.fromarray(bmask, mode="L").save(bin_out_dir / f"{img_p.stem}.png")
    return written
