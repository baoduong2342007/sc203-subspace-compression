"""Single-pass multi-resolution DINOv2 feature extractor shared across v1, v2, SubspaceAD, B+, and v3."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import timm
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "b14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "s14": "vit_small_patch14_reg4_dinov2.lvd142m",
}

SIZES = (392, 784)
ALL_392_BLOCKS = (1, 3, 5, 6, 7, 8, 9)
ALL_784_BLOCKS = (5, 6, 7, 8, 9)

# 0-indexed block groups derived from the single-pass extraction
IDX_392_EARLY = (0, 1)           # blocks (1, 3)
IDX_392_V1 = (2, 4, 6)           # blocks (5, 7, 9)
IDX_392_SUB = (2, 3, 4, 5)       # blocks (5, 6, 7, 8)
IDX_392_V2 = (2, 3, 4, 5, 6)     # blocks (5, 6, 7, 8, 9)

IDX_784_V1 = (0, 2, 4)           # blocks (5, 7, 9)
IDX_784_SUB = (0, 1, 2, 3)       # blocks (5, 6, 7, 8)
IDX_784_V2 = (0, 1, 2, 3, 4)     # blocks (5, 6, 7, 8, 9)


def build_transform(side: int, preprocessing: str):
    """Exact deterministic preprocessing matching frozen SC203 protocol."""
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


def load_dinov2_encoder(arch: str, device: torch.device, *, max_block: int = 9):
    """Load pretrained timm DINOv2 ViT truncated cleanly to max_block + 1 blocks in FP16."""
    backbone_name = BACKBONES[arch]
    model = timm.create_model(backbone_name, pretrained=True, dynamic_img_size=True)
    model.blocks = model.blocks[: max_block + 1]
    return model.eval().requires_grad_(False).half().to(device)


def _global_descriptor(prefix: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        F.normalize(prefix.float(), dim=-1),
        F.normalize(tokens.float().mean(1), dim=-1),
    ], dim=-1)


def _early_descriptor(early_tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        F.normalize(early_tokens.float().mean(1), dim=-1),
        F.normalize(early_tokens.float().std(1), dim=-1),
    ], dim=-1)


def _load_views_pair(path: Path, tf392, tf784) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return tf392(rgb), tf784(rgb)


def _iter_batches(paths: list[Path], preprocessing: str, batch_size: int = 8, workers: int = 4) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            pairs = list(pool.map(lambda p: _load_views_pair(p, tf392, tf784), chunk))
            b392 = torch.stack([x[0] for x in pairs], dim=0)
            b784 = torch.stack([x[1] for x in pairs], dim=0)
            yield b392, b784


@torch.no_grad()
def extract_single_pass_features(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 8,
    include_v1_v2: bool = True,
    memmap_dir: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Extract all token groups in ONE backbone pass per image on GPU, stored as CPU float16.

    When memmap_dir is provided, large 3D token tensors are written directly to disk-backed
    float16 numpy memmaps so peak CPU RAM stays < 1.5 GB even on Colab T4 (12.67 GB RAM).
    """
    keys = ["sub_392", "sub_784", "gd_sub"]
    if include_v1_v2:
        keys.extend(["v1_392", "v1_784", "gd_v1", "v2_392", "v2_784", "gd_v2", "early_desc"])

    n_total = len(paths)
    out_lists: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    memmaps: dict[str, np.memmap] = {}
    if memmap_dir is not None:
        memmap_dir.mkdir(parents=True, exist_ok=True)

    idx392 = list(ALL_392_BLOCKS) if include_v1_v2 else [5, 6, 7, 8]
    idx784 = list(ALL_784_BLOCKS) if include_v1_v2 else [5, 6, 7, 8]

    offset = 0
    for b392, b784 in _iter_batches(paths, preprocessing, batch_size=batch_size):
        bsz = int(b392.shape[0])
        x392 = b392.to(device=device, dtype=torch.float16, non_blocking=True)
        levels392 = encoder.forward_intermediates(
            x392,
            indices=idx392,
            norm=False,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
            return_prefix_tokens=True,
        )
        toks392 = [t[0].float() for t in levels392]
        prefs392 = [F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in levels392]

        batch_tensors: dict[str, torch.Tensor] = {}
        if include_v1_v2:
            sub392 = sum(toks392[i] for i in IDX_392_SUB) / len(IDX_392_SUB)
            psub = sum(prefs392[i] for i in IDX_392_SUB) / len(IDX_392_SUB)
            v1_392 = sum(toks392[i] for i in IDX_392_V1) / len(IDX_392_V1)
            pv1 = sum(prefs392[i] for i in IDX_392_V1) / len(IDX_392_V1)
            v2_392 = sum(toks392[i] for i in IDX_392_V2) / len(IDX_392_V2)
            pv2 = sum(prefs392[i] for i in IDX_392_V2) / len(IDX_392_V2)
            early = 0.5 * (toks392[0] + toks392[1])

            batch_tensors["v1_392"] = v1_392.half().cpu()
            batch_tensors["gd_v1"] = _global_descriptor(pv1, v1_392).half().cpu()
            batch_tensors["v2_392"] = v2_392.half().cpu()
            batch_tensors["gd_v2"] = _global_descriptor(pv2, v2_392).half().cpu()
            batch_tensors["early_desc"] = _early_descriptor(early).half().cpu()
        else:
            sub392 = sum(toks392) / len(toks392)
            psub = sum(prefs392) / len(prefs392)

        batch_tensors["sub_392"] = sub392.half().cpu()
        batch_tensors["gd_sub"] = _global_descriptor(psub, sub392).half().cpu()

        x784 = b784.to(device=device, dtype=torch.float16, non_blocking=True)
        levels784 = encoder.forward_intermediates(
            x784,
            indices=idx784,
            norm=False,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        toks784 = [t.float() for t in levels784]
        if include_v1_v2:
            batch_tensors["sub_784"] = (sum(toks784[i] for i in IDX_784_SUB) / len(IDX_784_SUB)).half().cpu()
            batch_tensors["v1_784"] = (sum(toks784[i] for i in IDX_784_V1) / len(IDX_784_V1)).half().cpu()
            batch_tensors["v2_784"] = (sum(toks784[i] for i in IDX_784_V2) / len(IDX_784_V2)).half().cpu()
        else:
            batch_tensors["sub_784"] = (sum(toks784) / len(toks784)).half().cpu()

        for k, t in batch_tensors.items():
            if memmap_dir is not None and t.ndim == 3:
                if k not in memmaps:
                    mm_path = memmap_dir / f"{k}.fp16"
                    memmaps[k] = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=(n_total, *t.shape[1:]))
                memmaps[k][offset : offset + bsz] = t.numpy()
            else:
                out_lists[k].append(t)
        offset += bsz

    result: dict[str, torch.Tensor] = {}
    for k in keys:
        if k in memmaps:
            memmaps[k].flush()
            result[k] = torch.from_numpy(memmaps[k])
        else:
            result[k] = torch.cat(out_lists[k], dim=0)
    return result
