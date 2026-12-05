"""Core CG-Mix 4-bit PatchCore quantization, coreset selection, packing, and diagnostics."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import dataclass
from io import BytesIO
import json
import lzma
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT.parent.parent / "models"
for folder in ("", "src", "src/models", "src/core", "src/comparison", "src/advanced"):
    path_str = str(MODELS_DIR / folder if folder else MODELS_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from advanced import (  # noqa: E402
    DENSE,
    GRIDS,
    HEADS,
    IMAGE,
    RECIPES,
    Predictor,
    compact_wrn_embeddings,
    encode_dino,
    encode_tensors,
    moments,
)
from cluster_centroids import fit_centroids  # noqa: E402
from compression import Bank  # noqa: E402
from experiment import Scorer, start_device  # noqa: E402
from fast_inference import ordered_prefetch  # noqa: E402
from optimize_banks import repack_npz, write_member  # noqa: E402
from raw_scores import CosineBank, batches, full_frame_views, views  # noqa: E402
from score_tuning import calibrate  # noqa: E402


@dataclass(frozen=True)
class HeadSpec:
    name: str
    K: int
    R: int
    M: int
    unsigned: bool
    metric: str
    dim: int
    grid: int


HEAD_SPECS = {
    "fine": HeadSpec("fine", K=128, R=384, M=512, unsigned=True, metric="euclidean", dim=512, grid=56),
    "coarse": HeadSpec("coarse", K=128, R=384, M=512, unsigned=True, metric="euclidean", dim=512, grid=28),
    "mid": HeadSpec("mid", K=256, R=512, M=768, unsigned=False, metric="cosine", dim=384, grid=28),
    "deep": HeadSpec("deep", K=256, R=512, M=768, unsigned=False, metric="cosine", dim=384, grid=28),
}

CONFIGS = ("B", "B+C", "B+D", "B+C+D", "T")
RECIPE_NAME = "hybrid-agreement"
MAX_BUILD_IMAGES = 48
MAX_POOL_PATCHES = 8192


def compute_scale(pool: torch.Tensor, unsigned: bool) -> torch.Tensor:
    """Per-channel quantization scale from pool max/absmax, floored at 1e-8."""
    levels = 15.0 if unsigned else 7.0
    if unsigned:
        peak = pool.amax(dim=0)
    else:
        peak = pool.abs().amax(dim=0)
    return torch.clamp_min(peak.float() / levels, 1e-8)


def quantize_pack(rows: torch.Tensor, scale: torch.Tensor, unsigned: bool) -> tuple[np.ndarray, torch.Tensor]:
    """Quantize FP rows to 4-bit packed uint8 and return (packed_np, decoded_fp32)."""
    min_code, max_code = (0, 15) if unsigned else (-7, 7)
    offset = 0 if unsigned else -7
    scaled = rows.float() / scale
    q = torch.clamp(torch.round(scaled), min_code, max_code)
    u = (q - offset).to(torch.uint8).cpu().numpy()
    packed = u[:, 0::2] | (u[:, 1::2] << 4)
    decoded = q * scale
    if not unsigned:
        decoded = F.normalize(decoded, dim=-1)
    return np.ascontiguousarray(packed), decoded


def quantize_decode(rows: torch.Tensor, scale: torch.Tensor, unsigned: bool) -> torch.Tensor:
    """Return decoded 4-bit representation Q(v) matching inference decoding."""
    min_code, max_code = (0, 15) if unsigned else (-7, 7)
    q = torch.clamp(torch.round(rows.float() / scale), min_code, max_code)
    decoded = q * scale
    if not unsigned:
        decoded = F.normalize(decoded, dim=-1)
    return decoded


def pairwise_distance(query: torch.Tensor, refs: torch.Tensor, metric: str) -> torch.Tensor:
    """Compute (N, K) distances from FP query rows to reference rows."""
    if metric == "euclidean":
        return torch.cdist(query.float(), refs.float(), p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    if metric == "cosine":
        q_unit = F.normalize(query.float(), dim=-1)
        r_unit = F.normalize(refs.float(), dim=-1)
        return (1.0 - (q_unit @ r_unit.T)).clamp_min_(0.0)
    raise ValueError(f"Unknown metric: {metric}")


def vector_distance(query: torch.Tensor, ref: torch.Tensor, metric: str, query_norm: torch.Tensor | None = None) -> torch.Tensor:
    """Compute (N,) distances from FP query rows (or pre-normalized) to a single 1-D ref."""
    if metric == "euclidean":
        return (query.float() - ref.float()).square().sum(dim=1).sqrt()
    if metric == "cosine":
        # Assumes query is already unit-normalized when query_norm is not needed
        r_unit = F.normalize(ref.float(), dim=0)
        return (1.0 - (query @ r_unit)).clamp_min_(0.0)
    raise ValueError(f"Unknown metric: {metric}")


def select_coreset(
    pool: torch.Tensor,
    centroids_fp: torch.Tensor | None,
    R: int,
    seed: int,
    config: str,
    scale: torch.Tensor,
    unsigned: bool,
    metric: str,
    *,
    return_trace: bool = False,
) -> tuple[np.ndarray, dict | None]:
    """Select R patch indices from pool according to config (B, B+C, B+D, B+C+D, T, coreset_fp, coreset_q)."""
    n = len(pool)
    if R == 0:
        return np.empty(0, dtype=np.int64), ({} if return_trace else None)
    if R > n:
        raise ValueError(f"Cannot select R={R} patches from pool of size {n}")

    query_space = pool.float() if metric == "euclidean" else F.normalize(pool.float(), dim=-1)
    q_norm = query_space.square().sum(dim=1) if metric == "euclidean" else None
    use_q = config in ("B+D", "B+C+D", "coreset_q")
    use_c = config in ("B+C", "B+C+D", "T")

    if use_c:
        if centroids_fp is None or len(centroids_fp) == 0:
            raise ValueError(f"Config {config} requires centroids")
        reps = quantize_decode(centroids_fp, scale, unsigned) if use_q else centroids_fp.float()
        # Chunked min distance to avoid huge (N, K) memory if K is large
        r = torch.full((n,), torch.inf, device=pool.device, dtype=torch.float32)
        for chunk in reps.split(512):
            d_chunk = pairwise_distance(query_space, chunk, metric).amin(dim=1)
            r = torch.minimum(r, d_chunk)
        if config == "T":
            r_cpu = r.cpu().numpy()
            order = np.argsort(-r_cpu, kind="stable")[:R].astype(np.int64)
            trace = {"initial_r": r_cpu} if return_trace else None
            return order, trace
        chosen = []
        remaining = R
    else:
        first_idx = int(np.random.default_rng(seed).integers(n))
        v0 = quantize_decode(pool[first_idx : first_idx + 1], scale, unsigned)[0] if use_q else pool[first_idx].float()
        r = vector_distance(query_space, v0, metric, q_norm)
        r[first_idx] = -torch.inf
        chosen = [first_idx]
        remaining = R - 1

    trace_residuals = [r.clone()] if return_trace else None

    for _ in range(remaining):
        max_val = r.max()
        # Smallest pool ID on exact ties
        idx = int((r == max_val).nonzero(as_tuple=False)[0].item())
        chosen.append(idx)
        v = quantize_decode(pool[idx : idx + 1], scale, unsigned)[0] if use_q else pool[idx].float()
        d = vector_distance(query_space, v, metric, q_norm)
        r = torch.minimum(r, d)
        r[chosen] = -torch.inf
        if return_trace:
            trace_residuals.append(r.clone())

    trace = {"residuals": trace_residuals} if return_trace else None
    return np.asarray(chosen, dtype=np.int64), trace


def feature_views(inputs: tuple[torch.Tensor, torch.Tensor], encoder: tuple, device: torch.device) -> dict[str, torch.Tensor]:
    """Extract 4-head features for a batch of (low, high) image tensors."""
    low, high = inputs
    wrn, dino = encoder
    fine, coarse = compact_wrn_embeddings(encode_tensors(low, wrn, device, True))
    mid, deep = encode_dino(high, dino, device)
    return {"fine": fine, "coarse": coarse, "mid": mid, "deep": deep}


def build_normal_pool(
    build_paths: list[Path],
    build_ids: list[str],
    encoder: tuple,
    device: torch.device,
    seed: int,
    *,
    preprocess=views,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Sample up to 48 build images and 8,192 patches per head, recording IDs and coordinates."""
    rng = np.random.default_rng(seed)
    img_indices = np.sort(rng.choice(len(build_paths), min(MAX_BUILD_IMAGES, len(build_paths)), replace=False))
    sampled_paths = [build_paths[i] for i in img_indices]
    sampled_ids = [build_ids[i] for i in img_indices]

    pools = {head: [] for head in HEADS}
    coords = {head: [] for head in HEADS}
    generator = torch.Generator(device=device).manual_seed(seed)

    def prepare(batch):
        lows, highs = zip(*(preprocess(path) for path in batch), strict=True)
        return torch.stack(lows), torch.stack(highs)

    img_cursor = 0
    for inputs in ordered_prefetch(batches(sampled_paths, 4), prepare, workers=3):
        b = len(inputs[0])
        batch_ids = sampled_ids[img_cursor : img_cursor + b]
        img_cursor += b
        cap = (MAX_POOL_PATCHES * b + len(sampled_paths) - 1) // len(sampled_paths)
        feats = feature_views(inputs, encoder, device)
        for head in HEADS:
            rows = feats[head]
            side = HEAD_SPECS[head].grid
            per_img = side * side
            order = torch.randperm(len(rows), device=device, generator=generator)[:cap]
            pools[head].append(rows.index_select(0, order))
            order_cpu = order.cpu().numpy()
            for flat_idx in order_cpu.tolist():
                local_img = flat_idx // per_img
                rem = flat_idx % per_img
                y = rem // side
                x = rem % side
                coords[head].append((batch_ids[local_img], y, x))

    out_pools = {head: torch.cat(pools[head])[:MAX_POOL_PATCHES] for head in HEADS}
    out_coords = {head: coords[head][:MAX_POOL_PATCHES] for head in HEADS}
    metadata = {
        "seed": seed,
        "num_build_images_total": len(build_paths),
        "num_build_images_sampled": len(sampled_paths),
        "sampled_image_ids": sampled_ids,
        "patch_coords": {
            head: [{"image_id": cid, "y": cy, "x": cx} for cid, cy, cx in out_coords[head]]
            for head in HEADS
        },
    }
    return out_pools, metadata


def extract_split_features(
    paths: list[Path],
    encoder: tuple,
    device: torch.device,
    *,
    preprocess=views,
) -> dict[str, torch.Tensor]:
    """Extract 4-head features for a split (calibration or test), kept on CPU in float16."""
    collected = {head: [] for head in HEADS}

    def prepare(batch):
        lows, highs = zip(*(preprocess(path) for path in batch), strict=True)
        return torch.stack(lows), torch.stack(highs)

    for inputs in ordered_prefetch(batches(paths, 4), prepare, workers=3):
        feats = feature_views(inputs, encoder, device)
        for head in HEADS:
            collected[head].append(feats[head].half().cpu())
    return {head: torch.cat(collected[head], dim=0) for head in HEADS}


def pack_head_bank(
    head: str,
    centroids_fp: torch.Tensor | None,
    selected_patches: torch.Tensor | None,
    scale: torch.Tensor,
    unsigned: bool,
    cal_features: torch.Tensor | None,
    device: torch.device,
) -> tuple[bytes, bytes, int]:
    """Pack [centroids; patches] into 4-bit NPZ and LZMA channel-major .npz.xz.

    Returns (raw_npz_bytes, compressed_xz_bytes, duplicate_code_count).
    """
    parts = []
    if centroids_fp is not None and len(centroids_fp) > 0:
        parts.append(centroids_fp.float())
    if selected_patches is not None and len(selected_patches) > 0:
        parts.append(selected_patches.float())
    if not parts:
        raise ValueError(f"Empty bank for head {head}")
    full_fp = torch.cat(parts, dim=0)
    packed_np, _ = quantize_pack(full_fp, scale, unsigned)
    dup_count = int(len(packed_np) - len(np.unique(packed_np, axis=0)))

    scale_np = scale.cpu().numpy().astype(np.float32)
    empty_f32 = np.empty(0, dtype=np.float32)
    empty_f32_2d = np.empty((0, 0), dtype=np.float32)
    empty_f16_2d = np.empty((0, 1), dtype=np.float16)
    bank_obj = Bank(packed_np, empty_f32, empty_f32_2d, scale_np, empty_f16_2d, unsigned=unsigned)
    raw_npz = bank_obj.serialize()

    if head == "coarse" and cal_features is not None:
        scorer = Scorer(raw_npz, IMAGE, device, (28, 28))
        cal_raw = score_head_batched(scorer, "coarse", cal_features, device)
        center, cal_scale = calibrate(cal_raw)
        moments_t = torch.stack((center, cal_scale)).reshape(1, 2, 28, 28)
        moments_t = F.avg_pool2d(moments_t, 2, 2)[0]
        with np.load(BytesIO(raw_npz), allow_pickle=False) as arrays:
            fields = dict(arrays)
        fields["cal_center"] = moments_t[0].cpu().numpy().astype(np.float16)
        fields["cal_scale"] = moments_t[1].cpu().numpy().astype(np.float16)
        buf = BytesIO()
        np.savez(buf, **fields)
        raw_npz = buf.getvalue()

    xz_bytes = repack_npz(raw_npz)
    return raw_npz, xz_bytes, dup_count


def score_head_batched(scorer, head: str, features_cpu_or_gpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Compute raw per-image patch scores (N_img, P) for one head in bounded VRAM chunks."""
    side = HEAD_SPECS[head].grid
    per_img = side * side
    n_imgs = len(features_cpu_or_gpu) // per_img
    chunk_imgs = 16
    parts = []
    for start_img in range(0, n_imgs, chunk_imgs):
        end_img = min(n_imgs, start_img + chunk_imgs)
        sl = features_cpu_or_gpu[start_img * per_img : end_img * per_img].to(device=device, dtype=torch.float32)
        if head in ("fine", "coarse"):
            parts.append(scorer.raw(sl))
        else:
            parts.append(scorer.scores(sl))
    return torch.cat(parts, dim=0)


def assemble_zip_archive(
    head_xz: dict[str, bytes],
    head_raw_npz: dict[str, bytes],
    cal_features: dict[str, torch.Tensor],
    device: torch.device,
    *,
    preprocessing: str | None = None,
) -> tuple[bytes, dict[str, torch.Tensor]]:
    """Build the 4-head .zip archive matching Predictor('hybrid-agreement')."""
    recipe = RECIPES[RECIPE_NAME]
    scorers = {}
    cal_raw = {}
    for head in HEADS:
        if head in ("fine", "coarse"):
            variant = DENSE if head == "fine" else IMAGE
            scorers[head] = Scorer(head_raw_npz[head], variant, device, (GRIDS[head], GRIDS[head]))
        else:
            scorers[head] = CosineBank(head_raw_npz[head], device, npz=True)
        cal_raw[head] = score_head_batched(scorers[head], head, cal_features[head], device)

    stats = moments(cal_raw, recipe, scorers)
    normal_buf = BytesIO()
    np.savez_compressed(normal_buf, **stats)

    recipe_meta = {"method": RECIPE_NAME}
    if preprocessing is not None:
        recipe_meta["preprocessing"] = preprocessing

    out_buf = BytesIO()
    with ZipFile(out_buf, "w") as archive:
        for head in HEADS:
            write_member(archive, f"{head}.npz.xz", head_xz[head], ZIP_STORED)
        write_member(archive, "normal.npz", normal_buf.getvalue(), ZIP_STORED)
        write_member(archive, "recipe.json", json.dumps(recipe_meta).encode("utf-8"), ZIP_STORED)
    return out_buf.getvalue(), cal_raw


def build_fp32_full_pool_scorers(pools: dict[str, torch.Tensor], cal_features: dict[str, torch.Tensor], device: torch.device):
    """Create FP32 full-pool reference scorers and calibration moments without quantization."""
    recipe = RECIPES[RECIPE_NAME]
    empty_f32 = np.empty(0, dtype=np.float32)
    empty_f32_2d = np.empty((0, 0), dtype=np.float32)
    empty_f16_2d = np.empty((0, 1), dtype=np.float16)

    raw_npz = {}
    scorers = {}
    cal_raw = {}
    for head in HEADS:
        spec = HEAD_SPECS[head]
        pool_np = pools[head].float().cpu().numpy().astype(np.float32)
        bank_obj = Bank(pool_np, empty_f32, empty_f32_2d, empty_f32, empty_f16_2d, unsigned=False)
        npz_bytes = bank_obj.serialize()
        if head == "coarse":
            tmp_scorer = Scorer(npz_bytes, IMAGE, device, (28, 28))
            cal_c = score_head_batched(tmp_scorer, "coarse", cal_features["coarse"], device)
            center, cal_scale = calibrate(cal_c)
            moments_t = F.avg_pool2d(torch.stack((center, cal_scale)).reshape(1, 2, 28, 28), 2, 2)[0]
            with np.load(BytesIO(npz_bytes), allow_pickle=False) as arrays:
                fields = dict(arrays)
            fields["cal_center"] = moments_t[0].cpu().numpy().astype(np.float16)
            fields["cal_scale"] = moments_t[1].cpu().numpy().astype(np.float16)
            buf = BytesIO()
            np.savez(buf, **fields)
            npz_bytes = buf.getvalue()
        raw_npz[head] = npz_bytes
        if head in ("fine", "coarse"):
            scorers[head] = Scorer(npz_bytes, DENSE if head == "fine" else IMAGE, device, (spec.grid, spec.grid))
        else:
            scorers[head] = CosineBank(npz_bytes, device, npz=True)
        cal_raw[head] = score_head_batched(scorers[head], head, cal_features[head], device)

    stats = moments(cal_raw, recipe, scorers)
    normal_buf = BytesIO()
    np.savez_compressed(normal_buf, **stats)

    out_buf = BytesIO()
    with ZipFile(out_buf, "w") as archive:
        for head in HEADS:
            if head in ("fine", "coarse"):
                write_member(archive, f"{head}.bank", raw_npz[head], ZIP_STORED)
            else:
                inner_buf = BytesIO()
                with ZipFile(inner_buf, "w") as inner:
                    write_member(inner, "bank.npz", raw_npz[head], ZIP_STORED)
                write_member(archive, f"{head}.bank", inner_buf.getvalue(), ZIP_STORED)
        write_member(archive, "normal.npz", normal_buf.getvalue(), ZIP_STORED)
        write_member(archive, "recipe.json", json.dumps({"method": RECIPE_NAME}).encode("utf-8"), ZIP_STORED)
    return out_buf.getvalue(), cal_raw


def compute_pool_coverage(pool: torch.Tensor, decoded_bank: torch.Tensor, metric: str) -> dict[str, float]:
    """Measure coverage radius (max and Q95) of pool patches to the decoded bank."""
    query = pool.float() if metric == "euclidean" else F.normalize(pool.float(), dim=-1)
    refs = decoded_bank.float() if metric == "euclidean" else F.normalize(decoded_bank.float(), dim=-1)
    best = torch.full((len(query),), torch.inf, device=query.device, dtype=torch.float32)
    for chunk in refs.split(512):
        d = pairwise_distance(query, chunk, metric).amin(dim=1)
        best = torch.minimum(best, d)
    return {
        "pool_cov_max": float(best.max().item()),
        "pool_cov_q95": float(torch.quantile(best, 0.95).item()),
        "pool_cov_mean": float(best.mean().item()),
    }
