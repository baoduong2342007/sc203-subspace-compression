"""Run 2025-2026 training-free foundation SOTA models under the locked SC203 protocol."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import lzma
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import timm
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

from common import (
    BTAD_CATEGORIES,
    CATEGORIES,
    ROOT,
    VISA_CATEGORIES,
    evaluate_predictions,
    load_btad_split,
    load_kolektor_split,
    load_mvtec_split,
    load_visa_split,
    save_json,
    setup_anomalib_paths,
    start_device,
)

setup_anomalib_paths()

from anomalib.models.image.rad.torch_model import RadModel  # noqa: E402
from metrics_ext import ExtendedLocalization  # noqa: E402

OUT_DIR = ROOT / "outputs" / "training_free_sota"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_transform(resize_hw: tuple[int, int], crop_hw: tuple[int, int] | None):
    ops = [
        ToImage(),
        Resize(resize_hw, interpolation=InterpolationMode.BICUBIC, antialias=True),
    ]
    if crop_hw is not None:
        ops.append(CenterCrop(crop_hw))
    ops.extend([
        ToDtype(torch.float32, scale=True),
        Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return Compose(ops)


def load_image_batches(paths: list[Path], transform, batch_size: int):
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        imgs = []
        for p in chunk:
            with Image.open(p) as im:
                imgs.append(transform(im.convert("RGB")))
        yield torch.stack(imgs, dim=0)


def gaussian_blur_cv2_style(maps_t: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    """Apply exact 2D Gaussian blur on GPU matching SubspaceAD (k=3, sigma=4) or AnomalyDINO."""
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps_t.device, dtype=torch.float64)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = (kernel_1d / kernel_1d.sum()).float()
    x = maps_t.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel_1d.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel_1d.view(1, 1, -1, 1))
    return x.squeeze(1)


def mtop1p_score(maps_t: torch.Tensor, frac: float = 0.01) -> torch.Tensor:
    flat = maps_t.flatten(1)
    k = max(1, int(round(flat.shape[1] * frac)))
    return flat.topk(k, dim=1).values.mean(dim=1)


def extract_dinov2_tokens(
    paths: list[Path],
    backbone,
    transform,
    layers: list[int],
    agg_method: str,
    device: torch.device,
    *,
    norm: bool = False,
    l2_normalize: bool = False,
    batch_size: int = 16,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Extract patch tokens (N_imgs, L, C) on CPU float32 using timm forward_intermediates."""
    num_prefix = getattr(backbone, "num_prefix_tokens", 1)
    chunks = []
    grid = None
    for batch in load_image_batches(paths, transform, batch_size):
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, intermediates = backbone.forward_intermediates(
                batch,
                indices=layers,
                norm=norm,
                output_fmt="NLC",
                intermediates_only=False,
            )
        # timm output_fmt='NLC' returns (B, N_total, C) or (B, C, H, W) depending on version; handle both.
        layer_feats = []
        for feat in intermediates:
            if feat.ndim == 4:
                b, c, h, w = feat.shape
                grid = (h, w)
                feat = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
            else:
                n_tok = feat.shape[1]
                side_sq = int(round(n_tok ** 0.5))
                if side_sq * side_sq == n_tok:
                    side = side_sq
                else:
                    feat = feat[:, num_prefix:, :]
                    side = int(round(feat.shape[1] ** 0.5))
                grid = (side, side)
            layer_feats.append(feat.float())
        if agg_method == "mean":
            fused = torch.stack(layer_feats, dim=0).mean(dim=0)
        elif agg_method == "concat":
            fused = torch.cat(layer_feats, dim=-1)
        elif agg_method == "last":
            fused = layer_feats[-1]
        else:
            raise ValueError(f"Unknown agg_method={agg_method}")
        if l2_normalize:
            fused = F.normalize(fused, dim=-1)
        chunks.append(fused.cpu())
    return torch.cat(chunks, dim=0), grid


def fit_subspacead_pca(tokens: torch.Tensor, ev_ratio: float | None, k_cap: int | None, device: torch.device):
    """Exact two-pass float64 GPU covariance PCA matching CLendering/SubspaceAD."""
    flat = tokens.reshape(-1, tokens.shape[-1])
    total_tokens, dim = flat.shape
    mu = torch.zeros(dim, dtype=torch.float64, device=device)
    for chunk in flat.split(16384):
        mu += chunk.to(device=device, dtype=torch.float64).sum(dim=0)
    mu /= total_tokens

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    for chunk in flat.split(16384):
        centered = chunk.to(device=device, dtype=torch.float64) - mu
        cov += centered.T @ centered
    cov /= max(total_tokens - 1, 1)

    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]

    if k_cap is not None:
        k = min(int(k_cap), dim)
    else:
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-12)
        k = int(torch.searchsorted(cum, torch.tensor([ev_ratio], dtype=torch.float64, device=device)).item()) + 1
        k = min(k, dim)

    components = evecs[:, :k].float().contiguous()
    mu_f = mu.float().contiguous()
    return mu_f, components, k


def score_subspacead(
    tokens: torch.Tensor,
    grid: tuple[int, int],
    mu: torch.Tensor,
    components: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reconstruction residual maps (N, 224, 224) and mtop1p image scores."""
    n_imgs, n_patches, dim = tokens.shape
    h_p, w_p = grid
    maps = []
    for batch in tokens.split(32):
        x = batch.to(device=device, dtype=torch.float32).reshape(-1, dim)
        x0 = x - mu
        z = x0 @ components
        recon = (z @ components.T) + mu
        err = (x - recon).square().sum(dim=1).reshape(len(batch), h_p, w_p)
        err_224 = F.interpolate(err.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
        err_224 = gaussian_blur_cv2_style(err_224, k_size=3, sigma=4.0)
        maps.append(err_224.cpu())
    all_maps = torch.cat(maps, dim=0).to(device)
    scores = mtop1p_score(all_maps, frac=0.01)
    return scores, all_maps


def serialized_npz_bytes(arrays: dict[str, np.ndarray], compressed: bool = True) -> int:
    buf = BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return len(buf.getvalue())


def run_subspacead_family(
    dataset_name: str,
    split: dict,
    device: torch.device,
    evaluator: ExtendedLocalization,
    backbones_cache: dict,
    only_models: set[str] | None = None,
) -> list[dict]:
    category = split["category"]
    is_mvtec = dataset_name == "mvtec_ad"
    resize_hw = (448, 448) if is_mvtec else (392, 392)
    crop_hw = (392, 392) if is_mvtec else None
    transform = make_transform(resize_hw, crop_hw)
    layers = [5, 6, 7, 8]  # Middle 4 blocks of 12-layer ViT (-7,-6,-5,-4)

    configs = [
        ("subspacead-s14-reg-ev99", "vit_small_patch14_reg4_dinov2.lvd142m", 0.99, None, False),
        ("subspacead-s14-reg-k48", "vit_small_patch14_reg4_dinov2.lvd142m", None, 48, True),
        ("subspacead-b14-reg-ev99", "vit_base_patch14_reg4_dinov2.lvd142m", 0.99, None, False),
    ]

    # Cache extracted tokens per backbone within this category
    tokens_cache = {}
    rows = []
    for model_name, timm_name, ev_ratio, k_cap, fp16_store in configs:
        if only_models and model_name not in only_models:
            continue
        dest = OUT_DIR / dataset_name / model_name / f"{category}.json"
        if dest.exists():
            rows.append(json.loads(dest.read_text(encoding="utf-8")))
            continue

        if timm_name not in backbones_cache:
            m = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval().to(device)
            bb_bytes = sum(p.numel() * 2 for p in m.parameters())  # FP16 equivalent backbone footprint
            backbones_cache[timm_name] = (m, bb_bytes)
        backbone, bb_bytes = backbones_cache[timm_name]

        t0 = perf_counter()
        if timm_name not in tokens_cache:
            build_tok, grid = extract_dinov2_tokens(
                split["splits"]["build"]["paths"], backbone, transform, layers, "mean", device, norm=False
            )
            test_tok, _ = extract_dinov2_tokens(
                split["splits"]["test"]["paths"], backbone, transform, layers, "mean", device, norm=False
            )
            tokens_cache[timm_name] = (build_tok, test_tok, grid, perf_counter() - t0)
            extract_time = tokens_cache[timm_name][3]
        else:
            build_tok, test_tok, grid, extract_time = tokens_cache[timm_name]

        t_fit0 = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        mu, comp, k_sel = fit_subspacead_pca(build_tok, ev_ratio, k_cap, device)
        if fp16_store:
            mu_eval = mu.half().float()
            comp_eval = comp.half().float()
            art_bytes = serialized_npz_bytes(
                {"mu": mu.cpu().numpy().astype(np.float16), "components": comp.cpu().numpy().astype(np.float16)},
                compressed=True,
            )
        else:
            mu_eval = mu
            comp_eval = comp
            art_bytes = serialized_npz_bytes(
                {"mu": mu.cpu().numpy().astype(np.float32), "components": comp.cpu().numpy().astype(np.float32)},
                compressed=True,
            )
        build_seconds = extract_time + (perf_counter() - t_fit0)
        build_vram = int(torch.cuda.max_memory_allocated(device))

        scores, maps = score_subspacead(test_tok, grid, mu_eval, comp_eval, device)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": model_name,
            "category": category,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "pca_k": k_sel,
            "artifact_bytes": art_bytes,
            "backbone_bytes": bb_bytes,
            "build_seconds": build_seconds,
            "build_vram_peak_bytes": build_vram,
            **metrics,
        }
        save_json(dest, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {model_name:24s} | {category:10s} | k={k_sel:3d} "
            f"| I-AUROC={100*row['image_auroc']:.2f}% | SmallPRO@5={100*row['small_aupro_05']:.2f}% "
            f"| PRO@30={100*row['aupro_30']:.2f}% | KiB={art_bytes/1024:.1f}",
            flush=True,
        )
        del scores, maps
    tokens_cache.clear()
    torch.cuda.empty_cache()
    return rows


def pack_int4_cosine_bank(bank_fp: torch.Tensor) -> tuple[torch.Tensor, bytes]:
    """Quantize normalized vectors to signed INT4 [-7, 7] and compress with LZMA."""
    peak = bank_fp.abs().amax(dim=0).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(bank_fp / peak), -7, 7)
    decoded = F.normalize(q * peak, dim=-1)
    u = (q + 7).to(torch.uint8).cpu().numpy()
    packed = np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))
    buf = BytesIO()
    np.savez(buf, packed=packed, scale=peak.cpu().numpy().astype(np.float32))
    xz = lzma.compress(buf.getvalue())
    return decoded, xz


def farthest_first_coreset(pool: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    n = len(pool)
    if k >= n:
        return torch.arange(n, device=pool.device)
    pool_u = F.normalize(pool.float(), dim=-1)
    first = int(np.random.default_rng(seed).integers(n))
    chosen = [first]
    r = (1.0 - (pool_u @ pool_u[first])).clamp_min_(0.0)
    r[first] = -torch.inf
    for _ in range(k - 1):
        idx = int(torch.argmax(r).item())
        chosen.append(idx)
        d = (1.0 - (pool_u @ pool_u[idx])).clamp_min_(0.0)
        r = torch.minimum(r, d)
        r[idx] = -torch.inf
    return torch.tensor(chosen, device=pool.device, dtype=torch.long)


def run_anomalydino_b14(
    dataset_name: str,
    split: dict,
    device: torch.device,
    evaluator: ExtendedLocalization,
    backbones_cache: dict,
    only_models: set[str] | None = None,
) -> list[dict]:
    category = split["category"]
    is_mvtec = dataset_name == "mvtec_ad"
    transform = make_transform((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
    timm_name = "vit_base_patch14_reg4_dinov2.lvd142m"
    targets = ("anomalydino-b14-reg4", "anomalydino-b14-reg4-submb")
    if only_models and not (only_models & set(targets)):
        return []

    dest_full = OUT_DIR / dataset_name / "anomalydino-b14-reg4" / f"{category}.json"
    dest_sub = OUT_DIR / dataset_name / "anomalydino-b14-reg4-submb" / f"{category}.json"
    if dest_full.exists() and dest_sub.exists():
        return [json.loads(dest_full.read_text(encoding="utf-8")), json.loads(dest_sub.read_text(encoding="utf-8"))]

    if timm_name not in backbones_cache:
        m = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval().to(device)
        bb_bytes = sum(p.numel() * 2 for p in m.parameters())
        backbones_cache[timm_name] = (m, bb_bytes)
    backbone, bb_bytes = backbones_cache[timm_name]

    t0 = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    build_tok, grid = extract_dinov2_tokens(
        split["splits"]["build"]["paths"], backbone, transform, [11], "last", device, norm=True, l2_normalize=True
    )
    t_extract = perf_counter() - t0
    test_tok, _ = extract_dinov2_tokens(
        split["splits"]["test"]["paths"], backbone, transform, [11], "last", device, norm=True, l2_normalize=True
    )

    h_p, w_p = grid
    bank_fp16 = build_tok.reshape(-1, build_tok.shape[-1]).half().to(device)

    def eval_bank(bank_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bank_u = F.normalize(bank_tensor.float(), dim=-1).half()
        maps_parts = []
        for batch in test_tok.split(16):
            q = batch.to(device=device, dtype=torch.float16).reshape(-1, bank_u.shape[-1])
            best = torch.full((len(q),), -1.0, device=device, dtype=torch.float32)
            for chunk in bank_u.split(16384):
                sim = (q @ chunk.T).amax(dim=1).float()
                best = torch.maximum(best, sim)
            dist = (1.0 - best).clamp_min_(0.0).reshape(len(batch), h_p, w_p)
            m224 = F.interpolate(dist.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
            m224 = gaussian_blur_cv2_style(m224, k_size=3, sigma=4.0)
            maps_parts.append(m224.cpu())
        all_maps = torch.cat(maps_parts, dim=0).to(device)
        return mtop1p_score(all_maps, frac=0.01), all_maps

    rows = []
    if (not only_models or "anomalydino-b14-reg4" in only_models) and not dest_full.exists():
        art_bytes = bank_fp16.numel() * 2
        build_vram = int(torch.cuda.max_memory_allocated(device))
        scores, maps = eval_bank(bank_fp16)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": "anomalydino-b14-reg4",
            "category": category,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": int(art_bytes),
            "backbone_bytes": bb_bytes,
            "build_seconds": t_extract,
            "build_vram_peak_bytes": build_vram,
            **metrics,
        }
        save_json(dest_full, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {'anomalydino-b14-reg4':24s} | {category:10s} "
            f"| I-AUROC={100*row['image_auroc']:.2f}% | SmallPRO@5={100*row['small_aupro_05']:.2f}% "
            f"| PRO@30={100*row['aupro_30']:.2f}% | KiB={art_bytes/1024:.1f}",
            flush=True,
        )
        del scores, maps
    elif dest_full.exists():
        rows.append(json.loads(dest_full.read_text(encoding="utf-8")))

    if (not only_models or "anomalydino-b14-reg4-submb" in only_models) and not dest_sub.exists():
        t_sub0 = perf_counter()
        rng = np.random.default_rng(0)
        flat_cpu = build_tok.reshape(-1, build_tok.shape[-1])
        pool_idx = torch.as_tensor(
            np.sort(rng.choice(len(flat_cpu), min(len(flat_cpu), 16384), replace=False)), dtype=torch.long
        )
        pool = flat_cpu[pool_idx].to(device)
        sel = farthest_first_coreset(pool, min(len(pool), 512), seed=0)
        decoded_sub, xz_bytes = pack_int4_cosine_bank(pool[sel])
        sub_build_s = t_extract + (perf_counter() - t_sub0)
        scores, maps = eval_bank(decoded_sub)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": "anomalydino-b14-reg4-submb",
            "category": category,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": len(xz_bytes),
            "backbone_bytes": bb_bytes,
            "build_seconds": sub_build_s,
            "build_vram_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
            **metrics,
        }
        save_json(dest_sub, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {'anomalydino-b14-reg4-sub':24s} | {category:10s} "
            f"| I-AUROC={100*row['image_auroc']:.2f}% | SmallPRO@5={100*row['small_aupro_05']:.2f}% "
            f"| PRO@30={100*row['aupro_30']:.2f}% | KiB={len(xz_bytes)/1024:.1f}",
            flush=True,
        )
        del scores, maps
    elif dest_sub.exists():
        rows.append(json.loads(dest_sub.read_text(encoding="utf-8")))

    del bank_fp16, build_tok, test_tok
    torch.cuda.empty_cache()
    return rows


def run_rad(
    dataset_name: str,
    split: dict,
    device: torch.device,
    evaluator: ExtendedLocalization,
    rad_backbone_holder: dict,
) -> dict:
    category = split["category"]
    dest = OUT_DIR / dataset_name / "rad-dinov3-b16" / f"{category}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))

    is_mvtec = dataset_name == "mvtec_ad"
    transform = make_transform((512, 512) if is_mvtec else (448, 448), (448, 448) if is_mvtec else None)

    if "model" not in rad_backbone_holder:
        rad = RadModel(
            backbone="vit_base_patch16_dinov3",
            pre_trained=True,
            layers=[3, 6, 9, 11],
            k_image=150,
            use_positional_bank=True,
            pos_radius=1,
            max_ratio=0.01,
            bank_dtype=torch.float16,
        ).to(device)
        bb_bytes = sum(p.numel() * 2 for p in rad.feature_extractor.parameters())
        rad_backbone_holder["model"] = rad
        rad_backbone_holder["bb_bytes"] = bb_bytes
    rad: RadModel = rad_backbone_holder["model"]
    bb_bytes = rad_backbone_holder["bb_bytes"]

    # Reset buffers for new category
    rad.cls_banks = torch.empty(0, device=device)
    rad.patch_banks = torch.empty(0, device=device)
    rad.bank_grid = torch.zeros(2, dtype=torch.long, device=device)
    rad._cls_store = [[] for _ in rad.layers]
    rad._patch_store = [[] for _ in rad.layers]
    rad._train_grid = None
    rad.k_image = min(150, len(split["splits"]["build"]["paths"]))

    t0 = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    rad.train()
    with torch.no_grad():
        for batch in load_image_batches(split["splits"]["build"]["paths"], transform, batch_size=16):
            batch = batch.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = rad(batch)
        rad.build_memory_bank()
    build_seconds = perf_counter() - t0
    build_vram = int(torch.cuda.max_memory_allocated(device))
    art_bytes = int(rad.cls_banks.numel() * rad.cls_banks.element_size() + rad.patch_banks.numel() * rad.patch_banks.element_size())

    rad.eval()
    all_scores, all_maps = [], []
    bs_eval = 8 if len(split["splits"]["build"]["paths"]) > 400 else 16
    with torch.no_grad():
        for batch in load_image_batches(split["splits"]["test"]["paths"], transform, batch_size=bs_eval):
            batch = batch.to(device, non_blocking=True)
            out = rad(batch)
            all_scores.append(out.pred_score.detach().cpu())
            m224 = F.interpolate(out.anomaly_map.detach().float(), size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
            all_maps.append(m224.cpu())

    scores = torch.cat(all_scores, dim=0)
    maps = torch.cat(all_maps, dim=0)
    metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
    row = {
        "dataset": dataset_name,
        "model": "rad-dinov3-b16",
        "category": category,
        "seed": 0,
        "manifest_sha256": split["manifest_sha256"],
        "test_images": len(split["labels"]),
        "artifact_bytes": art_bytes,
        "backbone_bytes": bb_bytes,
        "build_seconds": build_seconds,
        "build_vram_peak_bytes": build_vram,
        **metrics,
    }
    save_json(dest, row)
    print(
        f"[{dataset_name}] {'rad-dinov3-b16':24s} | {category:10s} "
        f"| I-AUROC={100*row['image_auroc']:.2f}% | SmallPRO@5={100*row['small_aupro_05']:.2f}% "
        f"| PRO@30={100*row['aupro_30']:.2f}% | MiB={art_bytes/(1024*1024):.1f}",
        flush=True,
    )
    rad.cls_banks = torch.empty(0, device=device)
    rad.patch_banks = torch.empty(0, device=device)
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("mvtec_ad", "kolektor_sdd2", "visa", "btad"), default=["mvtec_ad", "kolektor_sdd2"])
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    only = set(args.models) if args.models else None

    device = start_device()
    backbones_cache = {}
    rad_holder = {}

    with torch.inference_mode():
        for ds in args.datasets:
            if args.categories:
                cats = args.categories
            elif ds == "mvtec_ad":
                cats = list(CATEGORIES)
            elif ds == "visa":
                cats = list(VISA_CATEGORIES)
            elif ds == "btad":
                cats = list(BTAD_CATEGORIES)
            else:
                cats = ["kolektor"]
            for cat in cats:
                split = (
                    load_mvtec_split(cat) if ds == "mvtec_ad"
                    else (load_visa_split(cat) if ds == "visa"
                          else (load_btad_split(cat) if ds == "btad" else load_kolektor_split()))
                )
                evaluator = ExtendedLocalization(split["masks"]).on_device(device)
                run_subspacead_family(ds, split, device, evaluator, backbones_cache, only)
                run_anomalydino_b14(ds, split, device, evaluator, backbones_cache, only)
                if not only or "rad-dinov3-b16" in only:
                    run_rad(ds, split, device, evaluator, rad_holder)
                del evaluator
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
