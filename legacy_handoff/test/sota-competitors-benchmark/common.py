"""Shared paths, locked dataset loaders, and 10-metric evaluator for SOTA benchmarks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
TEST_ROOT = ROOT.parent
MODELS_DIR = TEST_ROOT.parent / "models"
CG_MIX_DIR = TEST_ROOT / "cg-mix-experiment"
HYBRID_DIR = TEST_ROOT / "patchcore-hybrid-agreement"

MVTEC_DATA = CG_MIX_DIR / "data" / "mvtec_ad"
MVTEC_CACHE = TEST_ROOT / "patchcore-compression" / "cache"
KOLEKTOR_DIR = HYBRID_DIR / "data" / "kolektor-sdd2"
VISA_DIR = ROOT / "data" / "visa"
BTAD_DIR = ROOT / "data" / "btad"
ENCODERS_DIR = HYBRID_DIR / "models" / "encoders"
ANOMALIB_DEPS = TEST_ROOT / "patchcore-compression" / "PatchCore-All" / ".anomalib-deps"
HF_COMPAT = TEST_ROOT / "patchcore-compression" / "PatchCore-All" / ".hf-compat"
TORCH_CACHE = TEST_ROOT / ".torch-cache"

CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)

VISA_CATEGORIES = (
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2", "pcb1",
    "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

BTAD_CATEGORIES = ("01", "02", "03")

EXPECTED_KOLEKTOR_MANIFEST_SHA256 = "5075a5757a5db1bebfff03f71c288880714d16d93c5f4d7367c2f6ee0e7d13b1"


def setup_project_paths() -> None:
    """Add cg-mix-experiment and models/src to sys.path without modifying models/."""
    os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE))
    for path in (
        CG_MIX_DIR,
        MODELS_DIR,
        MODELS_DIR / "src",
        MODELS_DIR / "src" / "models",
        MODELS_DIR / "src" / "core",
        MODELS_DIR / "src" / "comparison",
        MODELS_DIR / "src" / "advanced",
        MODELS_DIR / "src" / "patchcore_budget",
    ):
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


def setup_anomalib_paths() -> None:
    """Add .hf-compat and .anomalib-deps to sys.path cleanly."""
    setup_project_paths()
    for path in (ANOMALIB_DEPS, HF_COMPAT):
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


setup_project_paths()

from metrics_ext import ExtendedLocalization, binary_auroc_and_ap  # noqa: E402
from patchcore_budget.datasets import load_manifest, resolve_dataset_path  # noqa: E402
from patchcore_budget.io import sha256  # noqa: E402


def start_device() -> torch.device:
    """Initialize deterministic CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SOTA benchmark.")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device("cuda:0")


def load_mvtec_split(category: str) -> dict:
    """Load locked MVTec AD build/calibration/test paths, SHA-256, labels, and 224x224 masks."""
    manifest_path = MVTEC_CACHE / f"{category}.json"
    manifest = load_manifest(manifest_path)
    fingerprint = sha256(manifest_path)
    records = manifest["records"]
    splits = {}
    for split in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split]
        splits[split] = {
            "paths": [resolve_dataset_path(MVTEC_DATA, r["path"]) for r in sub],
            "ids": [r["image_id"] for r in sub],
        }
    with np.load(MVTEC_CACHE / category / "test.npz", allow_pickle=False) as test_npz:
        labels = test_npz["labels"].astype(np.int64)
        masks = test_npz["masks"].astype(bool)
        npz_ids = test_npz["image_ids"].tolist()
        if npz_ids != splits["test"]["ids"]:
            raise ValueError(f"Mask cache image ordering differs for {category}")
    return {
        "category": category,
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
        "valid_loc_mask": ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1))),
    }


def load_kolektor_split() -> dict:
    """Load locked KolektorSDD2 split (256 build, 64 calibration, 1004 test) and 224x224 masks."""
    manifest_path = KOLEKTOR_DIR / "manifest.json"
    fingerprint = sha256(manifest_path)
    if fingerprint != EXPECTED_KOLEKTOR_MANIFEST_SHA256:
        raise ValueError(
            f"KolektorSDD2 manifest SHA-256 mismatch: {fingerprint} != {EXPECTED_KOLEKTOR_MANIFEST_SHA256}"
        )
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = metadata["records"]
    splits = {}
    for split in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split]
        splits[split] = {
            "paths": [KOLEKTOR_DIR / r["path"] for r in sub],
            "ids": [r["image_id"] for r in sub],
        }
    test_records = [r for r in records if r["split"] == "test"]
    labels = np.asarray([int(r["label"]) for r in test_records], dtype=np.int64)
    masks = np.zeros((len(test_records), 224, 224), dtype=bool)
    for idx, row in enumerate(test_records):
        if row["label"]:
            with Image.open(KOLEKTOR_DIR / row["mask"]) as img:
                arr = np.asarray(img.convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 0
            if not arr.any():
                raise ValueError(f"Empty KolektorSDD2 mask after resize: {row['mask']}")
            masks[idx] = arr
    if len(splits["build"]["paths"]) != 256 or len(labels) != 1004:
        raise ValueError("Unexpected KolektorSDD2 split counts")
    return {
        "category": "kolektor",
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
    }


def load_visa_split(category: str) -> dict:
    """Load locked VisA 1cls build/calibration/test paths, SHA-256, labels, and 224x224 masks."""
    manifest_path = VISA_DIR / "manifests" / f"{category}.json"
    manifest = load_manifest(manifest_path)
    fingerprint = sha256(manifest_path)
    raw_root = VISA_DIR / "raw"
    records = manifest["records"]
    splits = {}
    for split in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split]
        splits[split] = {
            "paths": [resolve_dataset_path(raw_root, r["path"]) for r in sub],
            "ids": [r["image_id"] for r in sub],
        }
    with np.load(VISA_DIR / "cache" / category / "test.npz", allow_pickle=False) as test_npz:
        labels = test_npz["labels"].astype(np.int64)
        masks = test_npz["masks"].astype(bool)
        npz_ids = test_npz["image_ids"].tolist()
        if npz_ids != splits["test"]["ids"]:
            raise ValueError(f"VisA mask cache image ordering differs for {category}")
    return {
        "category": category,
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
        "valid_loc_mask": ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1))),
    }


def load_btad_split(category: str) -> dict:
    """Load locked BTAD build/calibration/test paths, SHA-256, labels, and 224x224 masks."""
    manifest_path = BTAD_DIR / "manifests" / f"{category}.json"
    manifest = load_manifest(manifest_path)
    fingerprint = sha256(manifest_path)
    raw_root = BTAD_DIR / "raw"
    records = manifest["records"]
    splits = {}
    for split in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split]
        splits[split] = {
            "paths": [resolve_dataset_path(raw_root, r["path"]) for r in sub],
            "ids": [r["image_id"] for r in sub],
        }
    with np.load(BTAD_DIR / "cache" / category / "test.npz", allow_pickle=False) as test_npz:
        labels = test_npz["labels"].astype(np.int64)
        masks = test_npz["masks"].astype(bool)
        npz_ids = test_npz["image_ids"].tolist()
        if npz_ids != splits["test"]["ids"]:
            raise ValueError(f"BTAD mask cache image ordering differs for {category}")
    return {
        "category": category,
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
        "valid_loc_mask": ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1))),
    }


def evaluate_predictions(
    labels: np.ndarray,
    masks: np.ndarray,
    img_scores: np.ndarray | torch.Tensor,
    anomaly_maps: np.ndarray | torch.Tensor,
    device: torch.device,
    evaluator: ExtendedLocalization | None = None,
) -> dict[str, float | int]:
    """Compute exact 10-metric quality suite on (224, 224) anomaly maps."""
    scores_np = (
        img_scores.detach().cpu().numpy() if isinstance(img_scores, torch.Tensor) else np.asarray(img_scores)
    ).astype(np.float64).ravel()
    if isinstance(anomaly_maps, torch.Tensor):
        maps_t = anomaly_maps.detach().to(device=device, dtype=torch.float32)
    else:
        maps_t = torch.as_tensor(anomaly_maps, device=device, dtype=torch.float32)
    if maps_t.ndim == 4 and maps_t.shape[1] == 1:
        maps_t = maps_t.squeeze(1)
    if maps_t.ndim != 3:
        raise ValueError(f"Expected 3D anomaly maps (N, H, W), got {tuple(maps_t.shape)}")
    if maps_t.shape[-2:] != (224, 224):
        maps_t = F.interpolate(
            maps_t.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False
        ).squeeze(1)

    if not np.isfinite(scores_np).all() or not torch.isfinite(maps_t).all():
        raise ValueError("Non-finite anomaly scores or maps detected!")

    img_auroc, img_ap = binary_auroc_and_ap(labels, scores_np)
    valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
    if not valid_loc.all():
        ev = ExtendedLocalization(masks[valid_loc]).on_device(device)
        loc = ev.evaluate_device(maps_t[torch.as_tensor(valid_loc, device=maps_t.device)])
    else:
        ev = evaluator if evaluator is not None else ExtendedLocalization(masks).on_device(device)
        loc = ev.evaluate_device(maps_t)
    return {
        "image_auroc": float(img_auroc),
        "image_ap": float(img_ap),
        **loc,
    }


def save_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
