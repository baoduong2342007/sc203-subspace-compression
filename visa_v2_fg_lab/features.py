"""Streaming multi-scale DINOv2 feature extraction, aspect-preserving grids, and VisA data loading."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import subprocess
import tarfile
from typing import Iterable

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
VISA_CATEGORIES = (
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2", "pcb1",
    "pcb2", "pcb3", "pcb4", "pipe_fryum",
)
PILOT_CATEGORIES = ("macaroni2", "pcb2", "pcb4", "candle")

BACKBONES = {
    "b14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "s14": "vit_small_patch14_reg4_dinov2.lvd142m",
}

VALID_NORM_MODES = ("raw", "block_ln", "block_ln_l2")
VALID_GEOM_MODES = ("square", "aspect")


@dataclass(frozen=True)
class FeatureSpec:
    """Explicit feature extraction specification used as deterministic cache key."""

    arch: str = "b14"
    blocks: tuple[int, ...] = (5, 6, 7, 8)
    base_grids: tuple[int, ...] = (28, 56)       # 28->392px, 56->784px
    geom_mode: str = "square"                    # square | aspect
    norm_mode: str = "raw"                       # raw | block_ln | block_ln_l2
    patch_size: int = 14

    def __post_init__(self) -> None:
        if self.arch not in BACKBONES:
            raise ValueError(f"Unknown arch: {self.arch}")
        if self.geom_mode not in VALID_GEOM_MODES:
            raise ValueError(f"Unknown geom_mode: {self.geom_mode}")
        if self.norm_mode not in VALID_NORM_MODES:
            raise ValueError(f"Unknown norm_mode: {self.norm_mode}")
        if not self.blocks:
            raise ValueError("blocks must be nonempty")

    def cache_key(self, split_sha256: str) -> str:
        blk = "-".join(str(b) for b in self.blocks)
        grd = "x".join(str(g) for g in self.base_grids)
        return f"{self.arch}_b{blk}_g{grd}_{self.geom_mode}_{self.norm_mode}_{split_sha256[:12]}"


def compute_grid_hw(orig_w: int, orig_h: int, base_grid: int, geom_mode: str) -> tuple[int, int]:
    """Return patch grid (g_h, g_w) preserving aspect ratio at matched patch count when geom_mode='aspect'."""
    if geom_mode == "square":
        return int(base_grid), int(base_grid)
    if geom_mode != "aspect":
        raise ValueError(f"Unknown geom_mode: {geom_mode}")
    aspect = max(float(orig_w), 1.0) / max(float(orig_h), 1.0)
    g_h = max(8, int(round(math.sqrt((base_grid * base_grid) / aspect))))
    g_w = max(8, int(round(aspect * g_h)))
    return g_h, g_w


def infer_category_grid_hws(
    sample_image_path: Path,
    base_grids: tuple[int, ...],
    geom_mode: str,
) -> list[tuple[int, int]]:
    """Determine (g_h, g_w) per scale from the category's native image aspect ratio."""
    with Image.open(sample_image_path) as im:
        orig_w, orig_h = im.size
    return [compute_grid_hw(orig_w, orig_h, g, geom_mode) for g in base_grids]


def build_resize_transform(height: int, width: int):
    """Exact full-frame bicubic transform to (height, width) + ImageNet normalization."""
    from torchvision.transforms.v2 import Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage
    return Compose([
        ToImage(),
        Resize((height, width), interpolation=InterpolationMode.BICUBIC, antialias=True),
        ToDtype(torch.float32, scale=True),
        Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_dinov2_encoder(arch: str, device: torch.device, *, max_block: int = 9):
    """Load frozen pretrained DINOv2-reg4 backbone truncated cleanly to max_block + 1 blocks in FP16."""
    import timm
    model = timm.create_model(BACKBONES[arch], pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    return model.eval().requires_grad_(False).half().to(device)


def aggregate_block_tokens(block_tensors: list[torch.Tensor], norm_mode: str) -> torch.Tensor:
    """Aggregate intermediate DINOv2 spatial patch tokens under the chosen normalization mode.

    Each entry in `block_tensors` has shape `(B, N_patches, D)`.
    Returns float32 tensor of shape `(B, N_patches, D)`.
    """
    if norm_mode == "raw":
        return sum(t.float() for t in block_tensors) / float(len(block_tensors))
    if norm_mode == "block_ln":
        dim = int(block_tensors[0].shape[-1])
        return sum(F.layer_norm(t.float(), (dim,), eps=1e-5) for t in block_tensors) / float(len(block_tensors))
    if norm_mode == "block_ln_l2":
        dim = int(block_tensors[0].shape[-1])
        avg = sum(F.layer_norm(t.float(), (dim,), eps=1e-5) for t in block_tensors) / float(len(block_tensors))
        return F.normalize(avg, dim=-1, eps=1e-12)
    raise ValueError(f"Unknown norm_mode: {norm_mode}")


def neighborhood_mean_grid(tokens_4d: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Valid-neighbor spatial mean over `(N, H_p, W_p, D)` for context-only routing (no zero-pad dilution)."""
    if kernel_size <= 1:
        return tokens_4d
    pad = kernel_size // 2
    # (N, H, W, D) -> (N, D, H, W)
    x = tokens_4d.permute(0, 3, 1, 2).contiguous()
    y = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad, count_include_pad=False)
    return y.permute(0, 2, 3, 1).contiguous()


def _load_rgb_transformed(path: Path, tf) -> torch.Tensor:
    with Image.open(path) as im:
        return tf(im.convert("RGB"))


def _iter_single_scale_batches(
    paths: list[Path],
    height: int,
    width: int,
    *,
    batch_size: int = 4,
    workers: int = 4,
) -> Iterable[torch.Tensor]:
    tf = build_resize_transform(height, width)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            imgs = list(pool.map(lambda p: _load_rgb_transformed(p, tf), chunk))
            yield torch.stack(imgs, dim=0)


@torch.no_grad()
def extract_scale_tokens_memmap(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    grid_hw: tuple[int, int],
    blocks: tuple[int, ...] = (5, 6, 7, 8),
    norm_mode: str = "raw",
    patch_size: int = 14,
    batch_size: int = 4,
    memmap_path: Path | None = None,
) -> np.ndarray | np.memmap:
    """Stream-extract `(N, H_p, W_p, D)` FP16 patch tokens to a disk-backed memmap (or RAM ndarray).

    Moves each batch off GPU immediately so peak VRAM and CPU RAM stay small on Colab T4/L4.
    """
    g_h, g_w = int(grid_hw[0]), int(grid_hw[1])
    img_h, img_w = g_h * patch_size, g_w * patch_size
    n_total = len(paths)
    if n_total == 0:
        raise ValueError("paths must be nonempty")

    out_arr: np.ndarray | np.memmap | None = None
    offset = 0
    for batch_cpu in _iter_single_scale_batches(paths, img_h, img_w, batch_size=batch_size):
        bsz = int(batch_cpu.shape[0])
        x = batch_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
        levels = encoder.forward_intermediates(
            x,
            indices=list(blocks),
            norm=False,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        agg = aggregate_block_tokens(levels, norm_mode)
        dim = int(agg.shape[-1])
        if agg.shape[1] != g_h * g_w:
            raise ValueError(
                f"Expected {g_h * g_w} spatial tokens for grid {(g_h, g_w)}, got {agg.shape[1]}"
            )
        arr_fp16 = agg.reshape(bsz, g_h, g_w, dim).half().cpu().numpy()
        if out_arr is None:
            shape = (n_total, g_h, g_w, dim)
            if memmap_path is not None:
                memmap_path.parent.mkdir(parents=True, exist_ok=True)
                out_arr = np.memmap(memmap_path, dtype=np.float16, mode="w+", shape=shape)
            else:
                out_arr = np.empty(shape, dtype=np.float16)
        out_arr[offset : offset + bsz] = arr_fp16
        offset += bsz
        del x, levels, agg

    assert out_arr is not None
    if isinstance(out_arr, np.memmap):
        out_arr.flush()
    return out_arr


def ensure_visa_dataset(datasets_root: Path, *, delete_archive: bool = True) -> Path:
    """Download and extract official VisA dataset if not already present."""
    ds_dir = datasets_root / "visa"
    sentinel = ds_dir / ".EXTRACTED_OK"
    if sentinel.exists():
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    archive = datasets_root / "VisA_20220922.tar"
    if not archive.exists() or file_sha256(archive) != VISA_SHA256:
        tmp = archive.with_suffix(".tar.part")
        subprocess.run(
            ["curl", "-fL", "--retry", "4", "--retry-delay", "3", "-C", "-", "--connect-timeout", "30", "-o", str(tmp), VISA_URL],
            check=True,
        )
        actual = file_sha256(tmp)
        if actual != VISA_SHA256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"VisA SHA-256 mismatch: {actual} != {VISA_SHA256}")
        tmp.replace(archive)

    out_res = ds_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (out_res / member.name).resolve()
            if not target.is_relative_to(out_res):
                raise ValueError(f"Unsafe tar member: {member.name}")
        tf.extractall(ds_dir)

    if delete_archive and archive.exists():
        archive.unlink()
    sentinel.write_text("ok\n", encoding="utf-8")
    return ds_dir


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _resize_mask_with_fallback(mask_path: Path, size_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Load binary mask, resize with NEAREST + tiny-defect coverage fallback."""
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


def load_visa_manifest_split(
    manifest_path: Path,
    visa_root: Path,
    *,
    mask_size: tuple[int, int] = (224, 224),
) -> dict:
    """Load locked VisA split manifest ensuring strict image-level build/cal/test disjointness."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = sha256(manifest_path.read_bytes()).hexdigest()
    records = doc["records"]

    def _resolve(rel: str) -> Path:
        p = visa_root / rel
        if p.exists():
            return p
        for cand in visa_root.rglob(Path(rel).name):
            if cand.as_posix().endswith(Path(rel).as_posix()):
                return cand
        raise FileNotFoundError(f"Could not resolve {rel} under {visa_root}")

    splits: dict[str, dict] = {}
    seen_ids: dict[str, set[str]] = {}
    for split_name in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split_name]
        ids = [str(r["image_id"]) for r in sub]
        seen_ids[split_name] = set(ids)
        splits[split_name] = {
            "paths": [_resolve(r["path"]) for r in sub],
            "ids": ids,
            "records": sub,
        }

    # Strict disjointness guard (zero leakage between build, calibration, and test)
    if seen_ids["build"] & seen_ids["calibration"]:
        raise ValueError(f"Leakage between build and calibration in {manifest_path.name}")
    if seen_ids["build"] & seen_ids["test"]:
        raise ValueError(f"Leakage between build and test in {manifest_path.name}")
    if seen_ids["calibration"] & seen_ids["test"]:
        raise ValueError(f"Leakage between calibration and test in {manifest_path.name}")

    test_recs = splits["test"]["records"]
    labels = np.asarray([int(r.get("label", 0)) for r in test_recs], dtype=np.int64)
    masks = np.zeros((len(test_recs), mask_size[0], mask_size[1]), dtype=bool)
    for idx, r in enumerate(test_recs):
        if labels[idx] == 1 and r.get("mask"):
            mp = _resolve(r["mask"])
            masks[idx], _ = _resize_mask_with_fallback(mp, mask_size)

    return {
        "dataset": doc.get("dataset", "visa"),
        "category": doc["category"],
        "manifest_sha256": fingerprint,
        "splits": splits,
        "labels": labels,
        "masks": masks,
    }
