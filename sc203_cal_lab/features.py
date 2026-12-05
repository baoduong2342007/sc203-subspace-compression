"""Multi-scale DINOv2-reg4 feature extraction and deterministic disk-backed FP16 cache.

Matches `sc203_bplus/features.py` exactly (`blocks 5..8`, `392` & `784`, `center-crop` for MVTec AD,
`full-frame` for VisA) so `SC203 B+` baseline achieves exact parity with `LUOT_CHAY_4`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "b14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "s14": "vit_small_patch14_reg4_dinov2.lvd142m",
}

SIZES = (392, 784)
DEFAULT_BLOCKS = (5, 6, 7, 8)


@dataclass(frozen=True)
class FeatureCacheKey:
    arch: str = "b14"
    blocks: tuple[int, ...] = DEFAULT_BLOCKS
    sizes: tuple[int, ...] = SIZES
    preprocessing: str = "full-frame"
    manifest_sha256: str = ""

    def folder_name(self, dataset: str, category: str) -> str:
        blk = "-".join(str(b) for b in self.blocks)
        sz = "x".join(str(s) for s in self.sizes)
        return f"{dataset}__{category}__{self.arch}_b{blk}_s{sz}_{self.preprocessing}_{self.manifest_sha256[:12]}"


def build_transform(side: int, preprocessing: str):
    """Exact deterministic preprocessing matching frozen SC203 protocol."""
    from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

    if preprocessing == "center-crop":
        resize_side = round(side * 8 / 7)
        ops = [
            ToImage(),
            Resize((resize_side, resize_side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            CenterCrop((side, side)),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    elif preprocessing == "full-frame":
        ops = [
            ToImage(),
            Resize((side, side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return Compose(ops)


def load_dinov2_encoder(arch: str, device: torch.device, *, max_block: int = 8):
    """Load frozen pretrained timm DINOv2-reg4 truncated cleanly to max_block + 1 blocks in FP16."""
    import timm

    if arch not in BACKBONES:
        raise ValueError(f"Unknown arch: {arch}. Valid: {tuple(BACKBONES.keys())}")
    model = timm.create_model(BACKBONES[arch], pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    return model.eval().requires_grad_(False).half().to(device)


def _load_views_pair(path: Path, tf392, tf784) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return tf392(rgb), tf784(rgb)


def _iter_batches(
    paths: list[Path],
    preprocessing: str,
    sizes: tuple[int, int] = SIZES,
    batch_size: int = 8,
    workers: int = 4,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    tf0 = build_transform(sizes[0], preprocessing)
    tf1 = build_transform(sizes[1], preprocessing)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            pairs = list(pool.map(lambda p: _load_views_pair(p, tf0, tf1), chunk))
            b0 = torch.stack([x[0] for x in pairs], dim=0)
            b1 = torch.stack([x[1] for x in pairs], dim=0)
            yield b0, b1


@torch.no_grad()
def extract_multiscale_tokens(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
    sizes: tuple[int, int] = SIZES,
    batch_size: int = 8,
    workers: int = 4,
    out_dir: Path | None = None,
    prefix: str = "split",
) -> dict[str, np.ndarray]:
    """Extract averaged intermediate DINOv2 patch tokens `(N, P, D)` in FP16 for both scales.

    When `out_dir` is provided, writes disk-backed `.npy` memmaps to keep peak CPU RAM low on Colab.
    """
    n_imgs = len(paths)
    if n_imgs == 0:
        raise ValueError("Cannot extract features for empty image list")
    block_list = list(blocks)
    n_blocks = float(len(block_list))

    arrays: dict[str, np.ndarray] = {}
    cursor = 0
    for b0, b1 in _iter_batches(paths, preprocessing, sizes=sizes, batch_size=batch_size, workers=workers):
        bsz = int(b0.shape[0])
        for scale_sz, batch_img in ((sizes[0], b0), (sizes[1], b1)):
            key = f"s{scale_sz}"
            x = batch_img.to(device=device, dtype=torch.float16, non_blocking=True)
            feats = encoder.forward_intermediates(
                x,
                indices=block_list,
                return_prefix_tokens=False,
                norm=False,
                output_fmt="NLC",
                intermediates_only=True,
            )
            avg = (sum(t.float() for t in feats) / n_blocks).to(torch.float16).cpu().numpy()
            if key not in arrays:
                shape = (n_imgs, int(avg.shape[1]), int(avg.shape[2]))
                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    mm = np.lib.format.open_memmap(
                        out_dir / f"{prefix}_{key}.npy", mode="w+", dtype=np.float16, shape=shape
                    )
                    arrays[key] = mm
                else:
                    arrays[key] = np.empty(shape, dtype=np.float16)
            arrays[key][cursor : cursor + bsz] = avg
        cursor += bsz

    if out_dir is not None:
        for arr in arrays.values():
            if hasattr(arr, "flush"):
                arr.flush()
    return arrays


def ensure_category_feature_cache(
    split_data: dict,
    encoder: torch.nn.Module | None,
    device: torch.device,
    cache_root: Path,
    *,
    arch: str = "b14",
    blocks: tuple[int, ...] = DEFAULT_BLOCKS,
    sizes: tuple[int, int] = SIZES,
    batch_size: int = 8,
    workers: int = 4,
) -> dict:
    """Return read-only disk-backed FP16 token memmaps for `build`, `calibration`, and `test`.

    If cache already exists with matching metadata & SHA-256 key, loads instantly without running encoder.
    """
    key = FeatureCacheKey(
        arch=arch,
        blocks=blocks,
        sizes=sizes,
        preprocessing=split_data["preprocessing"],
        manifest_sha256=split_data["manifest_sha256"],
    )
    cat_dir = cache_root / key.folder_name(split_data["dataset"], split_data["category"])
    meta_path = cat_dir / "meta.json"

    expected_splits = ("build", "calibration", "test")
    expected_files = [cat_dir / f"{sp}_s{sz}.npy" for sp in expected_splits for sz in sizes]

    if meta_path.exists() and all(p.exists() for p in expected_files):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("arch") == arch
            and tuple(meta.get("blocks", ())) == tuple(blocks)
            and tuple(meta.get("sizes", ())) == tuple(sizes)
            and meta.get("preprocessing") == split_data["preprocessing"]
            and meta.get("manifest_sha256") == split_data["manifest_sha256"]
        ):
            out = {"cache_dir": cat_dir, "meta": meta}
            for sp in expected_splits:
                out[sp] = [
                    np.load(cat_dir / f"{sp}_s{sz}.npy", mmap_mode="r") for sz in sizes
                ]
            return out

    if encoder is None:
        raise RuntimeError(
            f"Feature cache miss at {cat_dir} and no encoder was provided. Load DINOv2 encoder first."
        )

    cat_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for sp in expected_splits:
        paths = split_data["splits"][sp]["paths"]
        counts[sp] = len(paths)
        extract_multiscale_tokens(
            paths,
            encoder,
            device,
            split_data["preprocessing"],
            blocks=blocks,
            sizes=sizes,
            batch_size=batch_size,
            workers=workers,
            out_dir=cat_dir,
            prefix=sp,
        )

    meta = {
        "dataset": split_data["dataset"],
        "category": split_data["category"],
        "arch": arch,
        "backbone": BACKBONES[arch],
        "blocks": list(blocks),
        "sizes": list(sizes),
        "preprocessing": split_data["preprocessing"],
        "manifest_sha256": split_data["manifest_sha256"],
        "counts": counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    out = {"cache_dir": cat_dir, "meta": meta}
    for sp in expected_splits:
        out[sp] = [np.load(cat_dir / f"{sp}_s{sz}.npy", mmap_mode="r") for sz in sizes]
    return out
